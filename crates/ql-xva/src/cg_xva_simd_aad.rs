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
    BermudanSettlement, CamAmcCubeError, CamVanillaSwap, XccyLegKind, nearest_time_index,
};
use crate::cg_xva_checkpoint::{
    CgXvaParPullback, CgXvaParQuoteSensitivities, CgXvaPass1State, PropagatorVolJacobians,
    compute_propagator_vol_jacobians, lookup_ir_reset_state, run_cg_xva_pass1,
    try_pullback_report_gradients_to_par_quotes,
};
use crate::cg_xva_sensi::{
    CgXvaConfig, CgXvaEngine, CgXvaGradientBundle, CgXvaMarketInputs, CgXvaTradeSpec,
    CgXvaValuation, MvaDimMode, time_in_interval, time_tol,
};
use ql_ad::{CONST_IDX, F64x8, SimdAdjointAccumulator, SimdAdjointResult, SimdTapeScope, TapeVar8};
use ql_curves::YieldTermStructure;
use ql_models::{CrossAssetModel, CrossAssetStepPropagator, IrLgm1fParametrization};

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

struct SimdTapeInputHandles {
    zero_rates: Vec<Vec<TapeVar8>>,
    fx_spots: Vec<TapeVar8>,
    ir_vols: Vec<TapeVar8>,
    fx_vols: Vec<TapeVar8>,
    cpty_hazard_rates: Vec<TapeVar8>,
    own_hazard_rates: Vec<TapeVar8>,
    funding_borrow_spread: TapeVar8,
    funding_lend_spread: TapeVar8,
    im_funding_spread: TapeVar8,
}

fn register_simd_tape_inputs(market: &CgXvaMarketInputs<f64>) -> SimdTapeInputHandles {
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
        ir_vols: market
            .ir_vols
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect(),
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
    }
}

/// Continuously-compounded linear-zero curve over 8-lane [`TapeVar8`], matching
/// [`ql_curves::ZeroCurve`] (including linear extrapolation outside endpoints).
struct SimdZeroCurve {
    times: Vec<f64>,
    zero_rates: Vec<TapeVar8>,
}

impl SimdZeroCurve {
    #[inline]
    fn zero_rate(&self, t: f64) -> TapeVar8 {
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
    fn discount_factor(&self, t: f64) -> TapeVar8 {
        if t == 0.0 {
            TapeVar8::one()
        } else {
            (-self.zero_rate(t) * t).exp()
        }
    }
}

/// Piecewise-constant hazard curve over 8-lane [`TapeVar8`], matching
/// [`crate::cg_xva_sensi::CgXvaHazardCurveSpec::survival_probability`].
struct SimdHazardCurve {
    pillar_times: Vec<f64>,
    hazard_rates: Vec<TapeVar8>,
}

impl SimdHazardCurve {
    fn survival_probability(&self, t: f64) -> TapeVar8 {
        let len = self.pillar_times.len().min(self.hazard_rates.len());
        if !t.is_finite() || t <= 0.0 || len == 0 {
            return TapeVar8::one();
        }
        let (mut cum, mut prev, last_idx) = (TapeVar8::zero(), 0.0, len - 1);
        for (j, (&pillar, &rate)) in self
            .pillar_times
            .iter()
            .zip(&self.hazard_rates)
            .take(len)
            .enumerate()
        {
            let upper = if j == last_idx { t } else { t.min(pillar) };
            if upper > prev {
                cum += rate * (upper - prev);
            }
            prev = pillar;
            if t <= pillar {
                break;
            }
        }
        (-cum).exp()
    }
}

/// Prefix-recorded cache of $P_c(0, t)$ across every simulation, exposure, exercise,
/// start, and payment time so curve interpolation & exponentiation are recorded once
/// before [`SimdTapeScope::set_mark`].
struct SimdDiscountCache {
    times: Vec<f64>,
    dfs: Vec<Vec<TapeVar8>>,
}

impl SimdDiscountCache {
    fn build(
        curves: &[SimdZeroCurve],
        pass1: &CgXvaPass1State,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Self {
        let mut times = Vec::with_capacity(pass1.grid.times.len() + exposure_times.len() + 32);
        let push = |buf: &mut Vec<f64>, t: f64| buf.push(if t == 0.0 { 0.0 } else { t });
        push(&mut times, 0.0);
        pass1.grid.times.iter().for_each(|&t| push(&mut times, t));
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
            }
        }
        for pol in &pass1.berm_policies {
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
    fn get(&self, curves: &[SimdZeroCurve], ccy_idx: usize, t: f64) -> TapeVar8 {
        let key = if t == 0.0 { 0.0 } else { t };
        match self.times.binary_search_by(|a| a.total_cmp(&key)) {
            Ok(idx) => self.dfs[ccy_idx][idx],
            Err(_) => curves[ccy_idx].discount_factor(key),
        }
    }
}

/// Prefix-recorded cache of $\zeta_c(t) = (\sigma^{\mathrm{IR}}_c)^2 \tilde{\zeta}_c(t)$
/// so LGM1F bond convexity and numeraire volatility dependencies are recorded once
/// before [`SimdTapeScope::set_mark`].
struct SimdZetaCache {
    times: Vec<f64>,
    unit_ir: Vec<IrLgm1fParametrization<f64>>,
    ir_vol_sq: Vec<TapeVar8>,
    zetas: Vec<Vec<TapeVar8>>,
}

impl SimdZetaCache {
    fn build(
        market: &CgXvaMarketInputs<f64>,
        ir_vols_8: &[TapeVar8],
        times: &[f64],
    ) -> Result<Self, CamAmcCubeError> {
        let n_ccy = market.zero_curves.len();
        let mut unit_ir = Vec::with_capacity(n_ccy);
        let mut ir_vol_sq = Vec::with_capacity(n_ccy);
        let mut zetas = Vec::with_capacity(n_ccy);
        for c in 0..n_ccy {
            let u = IrLgm1fParametrization::from_hull_white_constant(market.ir_reversions[c], 1.0)?;
            let sq = ir_vols_8[c] * ir_vols_8[c];
            let row = times
                .iter()
                .map(|&t| {
                    if t <= 0.0 {
                        TapeVar8::zero()
                    } else {
                        sq * u.zeta(t)
                    }
                })
                .collect();
            unit_ir.push(u);
            ir_vol_sq.push(sq);
            zetas.push(row);
        }
        Ok(Self {
            times: times.to_vec(),
            unit_ir,
            ir_vol_sq,
            zetas,
        })
    }

    #[inline]
    fn get(&self, ccy_idx: usize, t: f64) -> TapeVar8 {
        if t <= 0.0 {
            return TapeVar8::zero();
        }
        let key = if t == 0.0 { 0.0 } else { t };
        match self.times.binary_search_by(|a| a.total_cmp(&key)) {
            Ok(idx) => self.zetas[ccy_idx][idx],
            Err(_) => self.ir_vol_sq[ccy_idx] * self.unit_ir[ccy_idx].zeta(key),
        }
    }
}

/// Exact Gaussian transition step over 8-lane [`TapeVar8`] mirroring
/// [`ql_models::CrossAssetStep`]. Curve-dependent FX carry drifts and vol-dependent
/// drifts/Cholesky diffusion factors carry active prefix `TapeVar8` nodes; IR transition
/// matrices $A_k$ remain pure `f64` constants.
struct SimdCrossAssetStep {
    state_dim: usize,
    active_rank: usize,
    a_matrix: Vec<f64>,
    drift: Vec<TapeVar8>,
    diffusion_sqrt: Vec<TapeVar8>,
}

impl SimdCrossAssetStep {
    #[inline]
    fn advance(&self, curr: &[TapeVar8], draws: &[TapeVar8], next: &mut [TapeVar8]) {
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

struct SimdCrossAssetPropagator {
    steps: Vec<SimdCrossAssetStep>,
}

impl SimdCrossAssetPropagator {
    fn from_f64_propagator(
        prop_f64: &CrossAssetStepPropagator<f64>,
        pass1: &CgXvaPass1State,
        curves_8: &[SimdZeroCurve],
        df_cache: &SimdDiscountCache,
        vol_deltas: &[TapeVar8],
        vol_jacs: &PropagatorVolJacobians,
    ) -> Self {
        let n_ccy = pass1.cam_f64.num_currencies();
        let n_vol = vol_jacs.n_vol;
        let mut steps = Vec::with_capacity(prop_f64.num_steps());
        for (k, step_f64) in prop_f64.steps().iter().enumerate() {
            let (s, t) = (pass1.grid.times[k], pass1.grid.times[k + 1]);
            let d = step_f64.state_dim;
            let mut drift: Vec<TapeVar8> = step_f64
                .drift
                .iter()
                .map(|&v| TapeVar8::from_f64(v))
                .collect();
            if n_ccy > 1 {
                let dom_ratio_8 = df_cache.get(curves_8, 0, s) / df_cache.get(curves_8, 0, t);
                let dom_ratio_f =
                    pass1.curves_f64[0].discount_factor(s) / pass1.curves_f64[0].discount_factor(t);
                for j in 0..(n_ccy - 1) {
                    let ccy = j + 1;
                    let p_fx = pass1.cam_f64.fx_state_idx(j);
                    let carry_8 = (dom_ratio_8
                        * (df_cache.get(curves_8, ccy, t) / df_cache.get(curves_8, ccy, s)))
                    .ln();
                    let carry_f = (dom_ratio_f
                        * (pass1.curves_f64[ccy].discount_factor(t)
                            / pass1.curves_f64[ccy].discount_factor(s)))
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
    fn step(&self, k: usize) -> &SimdCrossAssetStep {
        &self.steps[k]
    }
}

// ---------------------------------------------------------------------------
// 8-Lane SIMD Trade Valuation Context under Q^{N_0}
// ---------------------------------------------------------------------------

struct SimdPricingCtx<'a> {
    cam: &'a CrossAssetModel<f64>,
    curves: &'a [SimdZeroCurve],
    df_cache: &'a SimdDiscountCache,
    zeta_cache: &'a SimdZetaCache,
}

impl SimdPricingCtx<'_> {
    #[inline]
    fn discount_bond(&self, ccy_idx: usize, t: f64, big_t: f64, z_t: TapeVar8) -> TapeVar8 {
        if (big_t - t).abs() <= 1e-15 {
            return TapeVar8::one();
        }
        let ir = &self.cam.ir[ccy_idx];
        let (ht, h_big_t) = (ir.h(t), ir.h(big_t));
        let dh = h_big_t - ht;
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
    fn fx_spot(&self, state: &[TapeVar8], ccy_idx: usize) -> TapeVar8 {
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
        mut z_at_reset: impl FnMut(f64) -> Option<TapeVar8>,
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
        let p_last = self.discount_bond(ccy_idx, t_m, t_last, z_now);
        let head = if s_first >= t_m - time_tol(t_m) {
            self.discount_bond(ccy_idx, t_m, s_first.max(t_m), z_now)
        } else {
            let z_reset = z_at_reset(s_first).unwrap_or(z_now);
            let p_reset = self.discount_bond(ccy_idx, s_first, t_first, z_reset);
            self.discount_bond(ccy_idx, t_m, t_first, z_now) / p_reset
        };
        let mut pv = head - p_last;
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

    fn eval_vanilla_swap(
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

    fn eval_trade(
        &self,
        trade: &CgXvaTradeSpec,
        t_m: f64,
        state: &[TapeVar8],
        mut z_at_reset: impl FnMut(usize, f64) -> Option<TapeVar8>,
    ) -> TapeVar8 {
        match trade {
            CgXvaTradeSpec::VanillaSwap(s) => self.eval_vanilla_swap(s, t_m, state, z_at_reset),
            CgXvaTradeSpec::FxForward(f) => {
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
            CgXvaTradeSpec::ConstNotionalXccy(x) => {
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
                    |ts| z_at_reset(0, ts),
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
                    |ts| z_at_reset(x.foreign_ccy_idx, ts),
                );
                let diff = s_fx * for_pv - dom_pv;
                if x.receive_foreign_leg { diff } else { -diff }
            }
            CgXvaTradeSpec::BermudanSwaption(_) => TapeVar8::zero(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn eval_vanilla_swap_cashflows_in_interval(
        &self,
        s: &CamVanillaSwap<f64>,
        t_lo: f64,
        t_hi: f64,
        sim_grid: &[f64],
        states: &[TapeVar8],
        numeraires: &[TapeVar8],
        n0_hi: TapeVar8,
    ) -> TapeVar8 {
        if t_hi <= t_lo + time_tol(t_hi.max(t_lo)) {
            return TapeVar8::zero();
        }
        let dim = self.cam.state_dim();
        let mut total = TapeVar8::zero();
        for (j, (&tp, &tau)) in s.payment_times.iter().zip(&s.accruals).enumerate() {
            if !time_in_interval(tp, t_lo, t_hi) {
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
            let p_reset = self.discount_bond(s.ccy_idx, s_j, tp, z_reset);
            let cf_float = TapeVar8::one() / p_reset - TapeVar8::one();
            let cf_fixed = TapeVar8::from_f64(s.fixed_rate * tau);
            let cf_ccy = (if s.is_payer {
                cf_float - cf_fixed
            } else {
                cf_fixed - cf_float
            }) * s.notional;
            let cf_dom = cf_ccy * self.fx_spot(state_tp, s.ccy_idx);
            if tp < t_hi - time_tol(t_hi) {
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
        t_lo: f64,
        t_hi: f64,
        sim_grid: &[f64],
        states: &[TapeVar8],
        numeraires: &[TapeVar8],
        n0_hi: TapeVar8,
    ) -> TapeVar8 {
        let dim = self.cam.state_dim();
        let mut total = TapeVar8::zero();
        let last_idx = payment_times.len().checked_sub(1);

        if exchange_initial
            && time_in_interval(start_time, t_lo, t_hi)
            && let Some(pk) = nearest_time_index(sim_grid, start_time)
        {
            let state_tp = &states[pk * dim..(pk + 1) * dim];
            let cf_dom = self.fx_spot(state_tp, ccy_idx) * (-notional);
            if start_time < t_hi - time_tol(t_hi) {
                total += cf_dom * (n0_hi / numeraires[pk]);
            } else {
                total += cf_dom;
            }
        }

        for (j, (&tp, &tau)) in payment_times.iter().zip(accruals).enumerate() {
            if !time_in_interval(tp, t_lo, t_hi) {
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
                    let p_reset = self.discount_bond(ccy_idx, s_j, tp, z_reset);
                    (TapeVar8::one() / p_reset - TapeVar8::one()) + spread * tau
                }
            };
            if exchange_final && Some(j) == last_idx {
                unit_cf += TapeVar8::one();
            }
            let cf_dom = unit_cf * notional * self.fx_spot(state_tp, ccy_idx);
            if tp < t_hi - time_tol(t_hi) {
                total += cf_dom * (n0_hi / numeraires[pk]);
            } else {
                total += cf_dom;
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_trade_cashflows_in_interval(
        &self,
        trade: &CgXvaTradeSpec,
        t_lo: f64,
        t_hi: f64,
        sim_grid: &[f64],
        states: &[TapeVar8],
        numeraires: &[TapeVar8],
        n0_hi: TapeVar8,
    ) -> TapeVar8 {
        if t_hi <= t_lo + time_tol(t_hi.max(t_lo)) {
            return TapeVar8::zero();
        }
        let dim = self.cam.state_dim();
        match trade {
            CgXvaTradeSpec::VanillaSwap(s) => self.eval_vanilla_swap_cashflows_in_interval(
                s, t_lo, t_hi, sim_grid, states, numeraires, n0_hi,
            ),
            CgXvaTradeSpec::FxForward(f) => {
                if !time_in_interval(f.maturity, t_lo, t_hi) {
                    return TapeVar8::zero();
                }
                let Some(pk) = nearest_time_index(sim_grid, f.maturity) else {
                    return TapeVar8::zero();
                };
                let state_tp = &states[pk * dim..(pk + 1) * dim];
                let s_fx = self.fx_spot(state_tp, f.foreign_ccy_idx);
                let raw = s_fx * f.foreign_notional - f.domestic_notional;
                let cf_dom = if f.receive_foreign { raw } else { -raw };
                if f.maturity < t_hi - time_tol(t_hi) {
                    cf_dom * (n0_hi / numeraires[pk])
                } else {
                    cf_dom
                }
            }
            CgXvaTradeSpec::ConstNotionalXccy(x) => {
                let dom_cf = self.eval_xccy_leg_cashflows_in_interval(
                    0,
                    x.domestic_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.domestic_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    t_lo,
                    t_hi,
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
                    t_lo,
                    t_hi,
                    sim_grid,
                    states,
                    numeraires,
                    n0_hi,
                );
                let diff = for_cf - dom_cf;
                if x.receive_foreign_leg { diff } else { -diff }
            }
            CgXvaTradeSpec::BermudanSwaption(_) => TapeVar8::zero(),
        }
    }
}

#[inline]
fn eval_numeraire_simd(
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

struct ChunkSweepCtx {
    chunk_base_len: usize,
    mark: usize,
    base_path: usize,
    valid_lanes: usize,
    n_paths: usize,
    active_seed: F64x8,
}

#[allow(clippy::too_many_arguments)]
fn propagate_chunk_metric(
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

fn extract_gradient_bundle_from_simd(
    adj: &SimdAdjointResult,
    handles: &SimdTapeInputHandles,
) -> Result<CgXvaGradientBundle, CamAmcCubeError> {
    let grad = |v: TapeVar8| adj.reduce_lanes_to_f64(v.idx);
    let d_zero_rates: Vec<Vec<f64>> = handles
        .zero_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_fx_spots: Vec<f64> = handles.fx_spots.iter().map(|&v| grad(v)).collect();
    let d_ir_vols: Vec<f64> = handles.ir_vols.iter().map(|&v| grad(v)).collect();
    let d_fx_vols: Vec<f64> = handles.fx_vols.iter().map(|&v| grad(v)).collect();
    let d_cpty_hazard_rates: Vec<f64> =
        handles.cpty_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_own_hazard_rates: Vec<f64> = handles.own_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_funding_borrow_spread = grad(handles.funding_borrow_spread);
    let d_funding_lend_spread = grad(handles.funding_lend_spread);
    let d_im_funding_spread = grad(handles.im_funding_spread);

    let all_finite = d_zero_rates.iter().flatten().all(|x| x.is_finite())
        && d_fx_spots.iter().all(|x| x.is_finite())
        && d_ir_vols.iter().all(|x| x.is_finite())
        && d_fx_vols.iter().all(|x| x.is_finite())
        && d_cpty_hazard_rates.iter().all(|x| x.is_finite())
        && d_own_hazard_rates.iter().all(|x| x.is_finite())
        && d_funding_borrow_spread.is_finite()
        && d_funding_lend_spread.is_finite()
        && d_im_funding_spread.is_finite();
    if !all_finite {
        return Err(CamAmcCubeError::NonFiniteValue(
            "non-finite AAD gradient in 8-lane SIMD CG XVA sensitivity sweep".into(),
        ));
    }

    Ok(CgXvaGradientBundle {
        d_zero_rates,
        d_fx_spots,
        d_ir_vols,
        d_fx_vols,
        d_cpty_hazard_rates,
        d_own_hazard_rates,
        d_funding_borrow_spread,
        d_funding_lend_spread,
        d_im_funding_spread,
    })
}

type SimdPass2Output = (
    CgXvaGradientBundle,
    CgXvaGradientBundle,
    CgXvaGradientBundle,
    usize,
    usize,
);

fn run_pass2_simd(
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    n_paths: usize,
    n_simd_chunks: usize,
    pass1: &CgXvaPass1State,
    vol_jacs: &PropagatorVolJacobians,
) -> Result<SimdPass2Output, CamAmcCubeError> {
    let (n_sim, nt) = (pass1.grid.times.len(), exposure_times.len());
    let (state_dim, z0_idx) = (pass1.cam_f64.state_dim(), pass1.cam_f64.ir_state_idx(0));

    // 1. Prefix recording: market/vol inputs, curves, discount & zeta caches, hazards, step propagator, t0 MtM.
    let handles = register_simd_tape_inputs(market);
    let curves_8: Vec<SimdZeroCurve> = market
        .zero_curves
        .iter()
        .zip(&handles.zero_rates)
        .map(|(spec, vars)| SimdZeroCurve {
            times: spec.pillar_times.clone(),
            zero_rates: vars.clone(),
        })
        .collect();
    let cpty_hazard_8 = SimdHazardCurve {
        pillar_times: market.cpty_hazard.pillar_times.clone(),
        hazard_rates: handles.cpty_hazard_rates.clone(),
    };
    let own_hazard_8 = SimdHazardCurve {
        pillar_times: market.own_hazard.pillar_times.clone(),
        hazard_rates: handles.own_hazard_rates.clone(),
    };
    let df_cache = SimdDiscountCache::build(&curves_8, pass1, trades, exposure_times);
    let zeta_cache = SimdZetaCache::build(market, &handles.ir_vols, &df_cache.times)?;
    let pricing = SimdPricingCtx {
        cam: &pass1.cam_f64,
        curves: &curves_8,
        df_cache: &df_cache,
        zeta_cache: &zeta_cache,
    };

    let mut x0_8 = vec![TapeVar8::zero(); state_dim];
    for (j, &fx_spot) in handles.fx_spots.iter().enumerate() {
        x0_8[pass1.cam_f64.fx_state_idx(j)] = fx_spot.ln();
    }
    let mut vol_deltas = Vec::with_capacity(vol_jacs.n_vol);
    for (c, &v_8) in handles.ir_vols.iter().enumerate() {
        vol_deltas.push(v_8 - TapeVar8::from_f64(market.ir_vols[c]));
    }
    for (f, &v_8) in handles.fx_vols.iter().enumerate() {
        vol_deltas.push(v_8 - TapeVar8::from_f64(market.fx_vols[f]));
    }
    let prop_8 = pass1.grid.propagator.as_ref().map(|prop_f64| {
        SimdCrossAssetPropagator::from_f64_propagator(
            prop_f64,
            pass1,
            &curves_8,
            &df_cache,
            &vol_deltas,
            vol_jacs,
        )
    });

    let df0_8: Vec<_> = exposure_times
        .iter()
        .map(|&t| df_cache.get(&curves_8, 0, t))
        .collect();
    let sc_8: Vec<_> = exposure_times
        .iter()
        .map(|&t| cpty_hazard_8.survival_probability(t))
        .collect();
    let sb_8: Vec<_> = exposure_times
        .iter()
        .map(|&t| own_hazard_8.survival_probability(t))
        .collect();
    let mut t0_analyt_8 = TapeVar8::zero();
    for tr in trades {
        t0_analyt_8 += pricing.eval_trade(tr, 0.0, &x0_8, |_, _| Some(TapeVar8::zero()));
    }

    let h0_sim: Vec<f64> = pass1
        .grid
        .times
        .iter()
        .map(|&t| pass1.cam_f64.ir[0].h(t))
        .collect();
    let half_h2_z0_sim: Vec<TapeVar8> = pass1
        .grid
        .times
        .iter()
        .zip(&h0_sim)
        .map(|(&t, &ht)| zeta_cache.get(0, t) * (0.5 * ht * ht))
        .collect();
    let df0_sim: Vec<_> = pass1
        .grid
        .times
        .iter()
        .map(|&t| df_cache.get(&curves_8, 0, t))
        .collect();

    let mut step_offsets = Vec::with_capacity(pass1.grid.step_ranks.len());
    let mut running_off = 0usize;
    for &rank in &pass1.grid.step_ranks {
        step_offsets.push(running_off);
        running_off += rank;
    }

    // 2. Prefix checkpoint mark and three SimdAdjointAccumulator buffers.
    SimdTapeScope::set_mark();
    let prefix_tape_ops = SimdTapeScope::with_active(|tape| tape.mark());
    let mut peak_tape_ops = prefix_tape_ops;

    let (mut acc_cva, mut acc_tot, mut acc_t0) = (
        SimdAdjointAccumulator::new(),
        SimdAdjointAccumulator::new(),
        SimdAdjointAccumulator::new(),
    );
    SimdTapeScope::with_active(|tape| {
        acc_cva.reset_for_mark(tape);
        acc_tot.reset_for_mark(tape);
        acc_t0.reset_for_mark(tape);
    });

    // 3. Stream paths in 8-path SIMD chunks with rewind_to_mark() after each chunk.
    let (mut states_chunk, mut num_chunk) = (
        vec![TapeVar8::zero(); n_sim * state_dim],
        vec![TapeVar8::one(); n_sim],
    );
    let (mut curr_8, mut next_8, mut z_8) = (
        vec![TapeVar8::zero(); state_dim],
        vec![TapeVar8::zero(); state_dim],
        vec![TapeVar8::zero(); pass1.grid.max_rank],
    );
    let (mut v_chunk, mut cf_chunk, mut n0_chunk) = (
        vec![TapeVar8::zero(); nt],
        vec![TapeVar8::zero(); nt],
        vec![TapeVar8::one(); nt],
    );
    let (mut seeds_cva, mut seeds_tot, mut seeds_t0) = (Vec::new(), Vec::new(), Vec::new());

    for b in 0..n_simd_chunks {
        let base_path = b * CG_XVA_SIMD_LANES;
        let valid_lanes = (n_paths - base_path).min(CG_XVA_SIMD_LANES);
        let mut active_seed_arr = [0.0_f64; CG_XVA_SIMD_LANES];
        active_seed_arr[..valid_lanes].fill(1.0);
        let active_seed = F64x8::from_array(active_seed_arr);

        states_chunk[..state_dim].copy_from_slice(&x0_8);
        num_chunk[0] = TapeVar8::one();
        if let Some(prop) = &prop_8 {
            curr_8.copy_from_slice(&x0_8);
            for (k, &rank) in pass1.grid.step_ranks.iter().enumerate() {
                let step_off = step_offsets[k];
                for (r, z_slot) in z_8.iter_mut().enumerate().take(rank) {
                    let mut lanes = [0.0_f64; CG_XVA_SIMD_LANES];
                    for (lane, lane_slot) in lanes.iter_mut().enumerate().take(valid_lanes) {
                        *lane_slot = pass1.grid.draws
                            [(base_path + lane) * pass1.grid.total_dim + step_off + r];
                    }
                    *z_slot = TapeVar8::from_simd(F64x8::from_array(lanes));
                }
                prop.step(k).advance(&curr_8, &z_8[..rank], &mut next_8);
                states_chunk[(k + 1) * state_dim..(k + 2) * state_dim].copy_from_slice(&next_8);
                num_chunk[k + 1] = eval_numeraire_simd(
                    h0_sim[k + 1],
                    half_h2_z0_sim[k + 1],
                    df0_sim[k + 1],
                    pass1.grid.times[k + 1],
                    next_8[z0_idx],
                );
                std::mem::swap(&mut curr_8, &mut next_8);
            }
        }

        let reset_state = |ccy, ts| {
            lookup_ir_reset_state(
                &pass1.grid.times,
                &states_chunk,
                state_dim,
                &pass1.cam_f64,
                ccy,
                ts,
            )
        };
        let mut prev_t_chunk = 0.0_f64;
        for (m, (&t_m, &sim_k)) in exposure_times
            .iter()
            .zip(&pass1.grid.exp_to_sim)
            .enumerate()
        {
            let dt = t_m - prev_t_chunk;
            let n0_m = num_chunk[sim_k];
            n0_chunk[m] = n0_m;
            let st = &states_chunk[sim_k * state_dim..(sim_k + 1) * state_dim];
            let mut v = TapeVar8::zero();
            let mut cf = TapeVar8::zero();
            for tr in trades {
                v += pricing.eval_trade(tr, t_m, st, reset_state);
                if dt > 0.0 {
                    cf += pricing.eval_trade_cashflows_in_interval(
                        tr,
                        prev_t_chunk,
                        t_m,
                        &pass1.grid.times,
                        &states_chunk,
                        &num_chunk,
                        n0_m,
                    );
                }
            }
            if t_m > time_tol(0.0) {
                for pol in &pass1.berm_policies {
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
                            let swap_j =
                                pricing.eval_vanilla_swap(&pol.ex_swaps[j], t_m, st, reset_state);
                            v += cond_mask.select_ge_zero(swap_j, TapeVar8::zero());
                            if dt > 0.0 {
                                let cf_j = pricing.eval_vanilla_swap_cashflows_in_interval(
                                    &pol.ex_swaps[j],
                                    prev_t_chunk.max(pol.ex_times[j]),
                                    t_m,
                                    &pass1.grid.times,
                                    &states_chunk,
                                    &num_chunk,
                                    n0_m,
                                );
                                cf += cond_mask.select_ge_zero(cf_j, TapeVar8::zero());
                            }
                        }
                    }
                }
            }
            v_chunk[m] = v;
            cf_chunk[m] = cf;
            prev_t_chunk = t_m;
        }

        seeds_cva.clear();
        seeds_tot.clear();
        seeds_t0.clear();
        for (bi, pol) in pass1.berm_policies.iter().enumerate() {
            for j in 0..pol.ex_times.len() {
                let (mut wc_arr, mut wt_arr, mut w0_arr) = (
                    [0.0_f64; CG_XVA_SIMD_LANES],
                    [0.0_f64; CG_XVA_SIMD_LANES],
                    [0.0_f64; CG_XVA_SIMD_LANES],
                );
                let (mut any_c, mut any_t, mut any_0) = (false, false, false);
                for lane in 0..valid_lanes {
                    let idx = j * n_paths + base_path + lane;
                    let (wc, wt, w0) = (
                        pass1.omega_cva[bi][idx],
                        pass1.omega_tot[bi][idx],
                        pass1.omega_t0[bi][idx],
                    );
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

        let chunk_base_len = SimdTapeScope::with_active(|tape| tape.len());
        peak_tape_ops = peak_tape_ops.max(chunk_base_len);
        let sweep_ctx = ChunkSweepCtx {
            chunk_base_len,
            mark: prefix_tape_ops,
            base_path,
            valid_lanes,
            n_paths,
            active_seed,
        };

        propagate_chunk_metric(
            &mut acc_cva,
            &sweep_ctx,
            &mut peak_tape_ops,
            &v_chunk,
            &cf_chunk,
            &n0_chunk,
            &states_chunk,
            &pass1.grid.exp_to_sim,
            state_dim,
            Some((&pass1.alpha_cva, &pass1.beta_cva)),
            None,
            None,
            &seeds_cva,
        )?;
        propagate_chunk_metric(
            &mut acc_tot,
            &sweep_ctx,
            &mut peak_tape_ops,
            &v_chunk,
            &cf_chunk,
            &n0_chunk,
            &states_chunk,
            &pass1.grid.exp_to_sim,
            state_dim,
            Some((&pass1.alpha_tot, &pass1.beta_tot)),
            Some(&pass1.cf_tot),
            (!pass1.gamma_state_tot.is_empty()).then_some(pass1.gamma_state_tot.as_slice()),
            &seeds_tot,
        )?;
        if !seeds_t0.is_empty() {
            propagate_chunk_metric(
                &mut acc_t0,
                &sweep_ctx,
                &mut peak_tape_ops,
                &v_chunk,
                &cf_chunk,
                &n0_chunk,
                &states_chunk,
                &pass1.grid.exp_to_sim,
                state_dim,
                None,
                None,
                None,
                &seeds_t0,
            )?;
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
            seed_prefix(&mut acc_cva, sc_8[m], pass1.d_sc_cva[m])?;
            seed_prefix(&mut acc_cva, sb_8[m], pass1.d_sb_cva[m])?;
            seed_prefix(&mut acc_tot, df0_8[m], pass1.d_df0_tot[m])?;
            seed_prefix(&mut acc_tot, sc_8[m], pass1.d_sc_tot[m])?;
            seed_prefix(&mut acc_tot, sb_8[m], pass1.d_sb_tot[m])?;
        }
        seed_prefix(
            &mut acc_tot,
            handles.funding_borrow_spread,
            pass1.d_borrow_tot,
        )?;
        seed_prefix(&mut acc_tot, handles.funding_lend_spread, pass1.d_lend_tot)?;
        seed_prefix(&mut acc_tot, handles.im_funding_spread, pass1.d_im_tot)?;
        seed_prefix(&mut acc_t0, t0_analyt_8, 1.0)?;

        acc_cva.propagate_mark_to_start(tape);
        acc_tot.propagate_mark_to_start(tape);
        acc_t0.propagate_mark_to_start(tape);
        Ok(())
    })?;

    let (res_cva, res_tot, res_t0) = (
        acc_cva.into_result(),
        acc_tot.into_result(),
        acc_t0.into_result(),
    );
    Ok((
        extract_gradient_bundle_from_simd(&res_cva, &handles)?,
        extract_gradient_bundle_from_simd(&res_tot, &handles)?,
        extract_gradient_bundle_from_simd(&res_t0, &handles)?,
        prefix_tape_ops,
        peak_tape_ops,
    ))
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
    SimdTapeScope::rollback_on_err(|| {
        let pass1 = run_cg_xva_pass1(config, market, trades, exposure_times, pullback)?;
        let vol_jacs = compute_propagator_vol_jacobians(market, &pass1.grid.times)?;
        let n_paths = config.n_paths;
        let n_simd_chunks = n_paths.div_ceil(CG_XVA_SIMD_LANES);

        let guard = SimdTapeScope::guard();
        let pass2 = SimdTapeScope::rollback_on_err(|| {
            run_pass2_simd(
                market,
                trades,
                exposure_times,
                n_paths,
                n_simd_chunks,
                &pass1,
                &vol_jacs,
            )
        });
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        let (cva_gradients, total_xva_gradients, t0_mtm_gradients, prefix_tape_ops, peak_tape_ops) =
            pass2?;

        let mut report = CgXvaSimdAadSensitivityReport {
            valuation: pass1.valuation,
            cva_gradients,
            total_xva_gradients,
            t0_mtm_gradients,
            par_quote_sensitivities: None,
            diagnostics: CgXvaSimdAadDiagnostics {
                simd_lanes: CG_XVA_SIMD_LANES,
                n_simd_chunks,
                prefix_tape_ops,
                peak_tape_ops,
            },
        };
        if let Some(pb) = pullback {
            report.par_quote_sensitivities = Some(report.try_pullback_to_par_quotes(market, pb)?);
        }
        Ok(report)
    })
}
