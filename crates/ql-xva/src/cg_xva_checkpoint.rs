//! Two-Pass Prefix-Marked $O(1\text{-Path})$ Checkpointed Computation-Graph XVA Engine,
//! Danskin Bermudan Swaption Pass-2 Adjoint Streaming, and `IftSystemSensitivity`
//! Par-Quote Pullback.

use crate::cam_amc_cube::{BermudanSettlement, CamAmcCubeError, nearest_time_index};
use crate::cg_xva_extensions::{
    CgXvaExtendedCheckpointedReport, CgXvaMarketExtensions, CgXvaParSwaptionVegaReport,
    CgXvaSwaptionVegaParCurrencySpec, TradeEvalPrecomp, VolParamLayout, build_curves_and_cam_ext,
    build_curves_and_cam_ext_with_flat_vols, build_tv_extensions, compute_prefix_vol_jacobians_ext,
    extract_extended_gradient_bundle_from_adjoints, register_extended_tape_inputs,
    try_convert_ir_par_swaption_vegas_ext, try_convert_legacy_ir_par_swaption_vegas,
};
use crate::cg_xva_sensi::{
    CgSimulationGrid, CgXvaConfig, CgXvaGradientBundle, CgXvaMarketInputs, CgXvaTradeSpec,
    CgXvaValuation, FittedBermudanPolicy, MvaDimMode, Q_99, build_tv_market, eval_trade_at_ext,
    eval_trade_cashflows_in_interval_ext, eval_vanilla_swap_at,
    eval_vanilla_swap_cashflows_in_interval, fit_conditional_dim_regression_f64,
    fit_single_bermudan_policy, safe_pos_sqrt, time_in_interval, time_tol, validate_cg_inputs_ext,
};
use crate::cube::path_buffer;
use ql_ad::{ArenaTape, CONST_IDX, IftSystemSensitivity, Real, TapeScope, TapeVar};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_models::{CrossAssetModel, CrossAssetStepPropagator};

// ---------------------------------------------------------------------------
// IftSystemSensitivity Par-Quote Pullback
// ---------------------------------------------------------------------------

/// Coordinate basis of the pillar parameter vector $\theta$ in [`ql_ad::IftSystemSensitivity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgXvaIftCoordinateMode {
    /// Concatenated continuously-compounded zero-rate pillars across all model currencies.
    ZeroRates,
    /// Concatenated discount-factor pillars $D_{c,j} = e^{-z_{c,j} t_{c,j}}$
    /// (matching [`ql_curves::MultiCurveSystem::sensitivity`]).
    DiscountFactors,
    /// Stacked `[zero_rates (flattened), fx_spots, cpty_hazard_rates, own_hazard_rates]`.
    FullMarketZeroFxHazard,
    /// Stacked `[discount_factors (flattened), fx_spots, cpty_hazard_rates, own_hazard_rates]`.
    FullMarketDfFxHazard,
}

/// Optional [`ql_ad::IftSystemSensitivity`] par-quote pullback descriptor.
#[derive(Clone, Copy, Debug)]
pub struct CgXvaParPullback<'a> {
    pub sensitivity: &'a IftSystemSensitivity,
    pub mode: CgXvaIftCoordinateMode,
}

impl<'a> CgXvaParPullback<'a> {
    pub fn zero_rates(sensitivity: &'a IftSystemSensitivity) -> Self {
        Self {
            sensitivity,
            mode: CgXvaIftCoordinateMode::ZeroRates,
        }
    }

    pub fn discount_factors(sensitivity: &'a IftSystemSensitivity) -> Self {
        Self {
            sensitivity,
            mode: CgXvaIftCoordinateMode::DiscountFactors,
        }
    }

    pub fn full_market_zero_fx_hazard(sensitivity: &'a IftSystemSensitivity) -> Self {
        Self {
            sensitivity,
            mode: CgXvaIftCoordinateMode::FullMarketZeroFxHazard,
        }
    }

    pub fn full_market_df_fx_hazard(sensitivity: &'a IftSystemSensitivity) -> Self {
        Self {
            sensitivity,
            mode: CgXvaIftCoordinateMode::FullMarketDfFxHazard,
        }
    }
}

/// Par-quote sensitivities obtained via [`ql_ad::IftSystemSensitivity::vjp`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaParQuoteSensitivities {
    pub d_cva_d_par_quotes: Vec<f64>,
    pub d_total_xva_d_par_quotes: Vec<f64>,
    pub d_t0_mtm_d_par_quotes: Vec<f64>,
}

impl CgXvaParQuoteSensitivities {
    pub fn cva_par_dv01_1bp(&self) -> Vec<f64> {
        self.d_cva_d_par_quotes.iter().map(|&g| g * 1e-4).collect()
    }

    pub fn total_xva_par_dv01_1bp(&self) -> Vec<f64> {
        self.d_total_xva_d_par_quotes
            .iter()
            .map(|&g| g * 1e-4)
            .collect()
    }

    pub fn t0_mtm_par_dv01_1bp(&self) -> Vec<f64> {
        self.d_t0_mtm_d_par_quotes
            .iter()
            .map(|&g| g * 1e-4)
            .collect()
    }
}

pub(crate) fn validate_pullback(
    market: &CgXvaMarketInputs<f64>,
    pullback: CgXvaParPullback<'_>,
) -> Result<(), CamAmcCubeError> {
    let n_zero: usize = market.zero_curves.iter().map(|c| c.zero_rates.len()).sum();
    let expected = match pullback.mode {
        CgXvaIftCoordinateMode::ZeroRates | CgXvaIftCoordinateMode::DiscountFactors => n_zero,
        CgXvaIftCoordinateMode::FullMarketZeroFxHazard
        | CgXvaIftCoordinateMode::FullMarketDfFxHazard => {
            n_zero
                + market.fx_spots.len()
                + market.cpty_hazard.hazard_rates.len()
                + market.own_hazard.hazard_rates.len()
        }
    };
    let s = pullback.sensitivity;
    if s.j_theta.nrows() != s.j_theta.ncols()
        || s.j_theta.nrows() != s.j_q.nrows()
        || s.j_theta.nrows() != expected
    {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "IftSystemSensitivity shape ({}x{}, {}x{}) does not match expected pillar dim {expected} for {:?}",
            s.j_theta.nrows(),
            s.j_theta.ncols(),
            s.j_q.nrows(),
            s.j_q.ncols(),
            pullback.mode
        )));
    }
    if s.j_theta.iter().any(|x| !x.is_finite()) || s.j_q.iter().any(|x| !x.is_finite()) {
        return Err(CamAmcCubeError::NonFiniteValue(
            "IftSystemSensitivity contains non-finite Jacobian entries".into(),
        ));
    }
    Ok(())
}

/// Maps a [`CgXvaGradientBundle`] from zero/FX/hazard pillars into calibrated par-quote
/// sensitivities via [`ql_ad::IftSystemSensitivity::vjp`].
pub fn try_pullback_cg_xva_gradients_to_par_quotes(
    gradients: &CgXvaGradientBundle,
    market: &CgXvaMarketInputs<f64>,
    pullback: CgXvaParPullback<'_>,
) -> Result<Vec<f64>, CamAmcCubeError> {
    validate_pullback(market, pullback)?;
    if gradients.d_zero_rates.len() != market.zero_curves.len()
        || gradients
            .d_zero_rates
            .iter()
            .zip(&market.zero_curves)
            .any(|(g, c)| {
                g.len() != c.zero_rates.len() || c.pillar_times.len() != c.zero_rates.len()
            })
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "gradient zero-rate structure does not match market curves".into(),
        ));
    }
    let use_df = matches!(
        pullback.mode,
        CgXvaIftCoordinateMode::DiscountFactors | CgXvaIftCoordinateMode::FullMarketDfFxHazard
    );
    let mut pillar_adj = Vec::with_capacity(pullback.sensitivity.j_theta.nrows());
    for (g_row, curve) in gradients.d_zero_rates.iter().zip(&market.zero_curves) {
        for ((&gz, &z), &t) in g_row.iter().zip(&curve.zero_rates).zip(&curve.pillar_times) {
            if !gz.is_finite() || !z.is_finite() || !t.is_finite() {
                return Err(CamAmcCubeError::NonFiniteValue(
                    "non-finite zero-rate gradient or curve pillar in par-quote pullback".into(),
                ));
            }
            if use_df {
                if t <= 0.0 {
                    return Err(CamAmcCubeError::InvalidConfiguration(
                        "discount-factor par pullback requires strictly positive pillar times"
                            .into(),
                    ));
                }
                // D = exp(-z * t) => dz/dD = -1 / (t * D) = -exp(z * t) / t.
                pillar_adj.push(-gz * (z * t).exp() / t);
            } else {
                pillar_adj.push(gz);
            }
        }
    }
    if matches!(
        pullback.mode,
        CgXvaIftCoordinateMode::FullMarketZeroFxHazard
            | CgXvaIftCoordinateMode::FullMarketDfFxHazard
    ) {
        if gradients.d_fx_spots.len() != market.fx_spots.len()
            || gradients.d_cpty_hazard_rates.len() != market.cpty_hazard.hazard_rates.len()
            || gradients.d_own_hazard_rates.len() != market.own_hazard.hazard_rates.len()
        {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "gradient FX/hazard lengths do not match market inputs".into(),
            ));
        }
        pillar_adj.extend_from_slice(&gradients.d_fx_spots);
        pillar_adj.extend_from_slice(&gradients.d_cpty_hazard_rates);
        pillar_adj.extend_from_slice(&gradients.d_own_hazard_rates);
    }
    let par = pullback.sensitivity.vjp(&pillar_adj);
    if par.iter().any(|x| !x.is_finite()) {
        return Err(CamAmcCubeError::NonFiniteValue(
            "non-finite par-quote sensitivity returned by IftSystemSensitivity::vjp".into(),
        ));
    }
    Ok(par)
}

pub(crate) fn try_pullback_report_gradients_to_par_quotes(
    cva_gradients: &CgXvaGradientBundle,
    total_xva_gradients: &CgXvaGradientBundle,
    t0_mtm_gradients: &CgXvaGradientBundle,
    market: &CgXvaMarketInputs<f64>,
    pullback: CgXvaParPullback<'_>,
) -> Result<CgXvaParQuoteSensitivities, CamAmcCubeError> {
    let pb = |g| try_pullback_cg_xva_gradients_to_par_quotes(g, market, pullback);
    Ok(CgXvaParQuoteSensitivities {
        d_cva_d_par_quotes: pb(cva_gradients)?,
        d_total_xva_d_par_quotes: pb(total_xva_gradients)?,
        d_t0_mtm_d_par_quotes: pb(t0_mtm_gradients)?,
    })
}

/// Looks up any state coordinate `state_idx` at time `ts` in a flattened simulation state
/// slice strided by `step_stride` per simulation time step.
#[inline]
pub(crate) fn lookup_state_at_time<S: Copy>(
    sim_grid: &[f64],
    states: &[S],
    step_stride: usize,
    state_idx: usize,
    ts: f64,
) -> Option<S> {
    nearest_time_index(sim_grid, ts).map(|rk| states[rk * step_stride + state_idx])
}

/// Looks up the IR factor state for currency `ccy` at reset time `ts` in a flattened
/// simulation state slice strided by `step_stride` per simulation time step.
#[inline]
pub(crate) fn lookup_ir_reset_state<S: Copy, M: Real>(
    sim_grid: &[f64],
    states: &[S],
    step_stride: usize,
    cam: &CrossAssetModel<M>,
    ccy: usize,
    ts: f64,
) -> Option<S> {
    lookup_state_at_time(sim_grid, states, step_stride, cam.ir_state_idx(ccy), ts)
}

// ---------------------------------------------------------------------------
// Two-Pass Prefix-Marked O(1-Path) Checkpointed CG-XVA Sensitivity Engine
// ---------------------------------------------------------------------------

/// Complete valuation, AAD gradients, optional par-quote sensitivities, and tape diagnostics
/// returned by [`try_compute_cg_xva_checkpointed_aad_greeks`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaCheckpointedSensitivityReport {
    pub valuation: CgXvaValuation<f64>,
    pub cva_gradients: CgXvaGradientBundle,
    pub total_xva_gradients: CgXvaGradientBundle,
    pub t0_mtm_gradients: CgXvaGradientBundle,
    pub par_quote_sensitivities: Option<CgXvaParQuoteSensitivities>,
    /// Tape nodes recorded in the reusable curve/credit/propagator prefix before `set_mark()`.
    pub prefix_tape_nodes: usize,
    /// Peak `ArenaTape::len()` reached while streaming single paths ($O(N_{\text{prefix}} + N_{\text{steps}})$).
    pub peak_tape_nodes: usize,
}

impl CgXvaCheckpointedSensitivityReport {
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
    /// [`ql_models::LgmSwaptionVegaParConverter`]. Rejects `pillars.len() != 1` with
    /// [`CamAmcCubeError::InvalidConfiguration`].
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

/// Exact prefix Jacobians of [`CrossAssetStepPropagator`] step drifts and Cholesky
/// diffusion factors with respect to all active model volatility parameters, computed once
/// per sensitivity sweep via `Dual<1>` so both scalar checkpointed and 8-lane SIMD AAD
/// prefix tapes remain compact and independent of quadrature node count.
pub(crate) struct PropagatorVolJacobians {
    /// Total active volatility parameter count across IR (LGM alphas or HW sigmas), FX, Inf, Cr.
    pub(crate) n_vol: usize,
    /// `[step][vol_idx * state_dim + row]`: $\partial m_{k, r} / \partial \sigma_v$.
    pub(crate) d_drift: Vec<Vec<f64>>,
    /// `[step][vol_idx * (state_dim * state_dim) + row * state_dim + col]`: $\partial L_{k, r, c} / \partial \sigma_v$.
    pub(crate) d_l: Vec<Vec<f64>>,
}

struct PrefixLinearizedStepTv {
    state_dim: usize,
    active_rank: usize,
    a_matrix: Vec<f64>,
    drift: Vec<TapeVar<f64>>,
    diffusion_sqrt: Vec<TapeVar<f64>>,
}

impl PrefixLinearizedStepTv {
    #[inline]
    fn advance(&self, curr: &[TapeVar<f64>], draws: &[f64], next: &mut [TapeVar<f64>]) {
        let d = self.state_dim;
        let cols = self.active_rank.min(draws.len());
        let acc_add = |acc: TapeVar<f64>, term: TapeVar<f64>| {
            if acc.idx == CONST_IDX {
                term
            } else {
                acc + term
            }
        };
        for (r, next_slot) in next.iter_mut().enumerate().take(d) {
            let row_off = r * d;
            let (mut active_acc, mut const_acc) = if self.drift[r].idx == CONST_IDX {
                (TapeVar::zero(), self.drift[r].val())
            } else {
                (self.drift[r], 0.0)
            };
            for (c, &s) in curr.iter().enumerate().take(d) {
                let a_rc = self.a_matrix[row_off + c];
                if a_rc != 0.0 {
                    if s.idx == CONST_IDX {
                        const_acc += s.val() * a_rc;
                    } else if a_rc == 1.0 {
                        active_acc = acc_add(active_acc, s);
                    } else {
                        active_acc = acc_add(active_acc, s * TapeVar::from_f64(a_rc));
                    }
                }
            }
            for (c, &z) in draws.iter().enumerate().take(cols) {
                let l_rc = self.diffusion_sqrt[row_off + c];
                if l_rc.idx != CONST_IDX {
                    if z != 0.0 {
                        active_acc = acc_add(active_acc, l_rc * TapeVar::from_f64(z));
                    }
                } else if l_rc.val() != 0.0 {
                    const_acc += l_rc.val() * z;
                }
            }
            *next_slot = if active_acc.idx == CONST_IDX {
                TapeVar::from_f64(const_acc)
            } else if const_acc == 0.0 {
                active_acc
            } else {
                active_acc + TapeVar::from_f64(const_acc)
            };
        }
    }
}

struct PrefixLinearizedPropagatorTv {
    steps: Vec<PrefixLinearizedStepTv>,
}

impl PrefixLinearizedPropagatorTv {
    #[allow(clippy::too_many_arguments)]
    fn build(
        prop_f64: &CrossAssetStepPropagator<f64>,
        cam_f64: &CrossAssetModel<f64>,
        curves_f64: &[ZeroCurve<f64>],
        curves_tv: &[ZeroCurve<TapeVar<f64>>],
        sim_grid: &[f64],
        vol_deltas: &[TapeVar<f64>],
        vol_jacs: &PropagatorVolJacobians,
    ) -> Self {
        let n_ccy = cam_f64.num_currencies();
        let n_vol = vol_jacs.n_vol;
        let mut steps = Vec::with_capacity(prop_f64.num_steps());
        for (k, step_f64) in prop_f64.steps().iter().enumerate() {
            let (s, t) = (sim_grid[k], sim_grid[k + 1]);
            let d = step_f64.state_dim;
            let mut drift: Vec<TapeVar<f64>> = step_f64
                .drift
                .iter()
                .map(|&v| TapeVar::from_f64(v))
                .collect();
            if n_ccy > 1 {
                let dom_ratio_tv =
                    curves_tv[0].discount_factor(s) / curves_tv[0].discount_factor(t);
                let dom_ratio_f =
                    curves_f64[0].discount_factor(s) / curves_f64[0].discount_factor(t);
                for j in 0..(n_ccy - 1) {
                    let ccy = j + 1;
                    let p_fx = cam_f64.fx_state_idx(j);
                    let carry_tv = (dom_ratio_tv
                        * (curves_tv[ccy].discount_factor(t) / curves_tv[ccy].discount_factor(s)))
                    .ln();
                    let carry_f = (dom_ratio_f
                        * (curves_f64[ccy].discount_factor(t)
                            / curves_f64[ccy].discount_factor(s)))
                    .ln();
                    drift[p_fx] = carry_tv + TapeVar::from_f64(step_f64.drift[p_fx] - carry_f);
                }
            }
            for r in 0..d {
                let mut acc = drift[r];
                for v in 0..n_vol {
                    let dv = vol_jacs.d_drift[k][v * d + r];
                    if dv != 0.0 {
                        acc += vol_deltas[v] * TapeVar::from_f64(dv);
                    }
                }
                drift[r] = acc;
            }
            let mut diffusion_sqrt: Vec<TapeVar<f64>> = step_f64
                .diffusion_sqrt
                .iter()
                .map(|&v| TapeVar::from_f64(v))
                .collect();
            for r in 0..d {
                for c in 0..step_f64.active_rank {
                    let idx = r * d + c;
                    let mut acc = diffusion_sqrt[idx];
                    for v in 0..n_vol {
                        let dl = vol_jacs.d_l[k][v * d * d + idx];
                        if dl != 0.0 {
                            acc += vol_deltas[v] * TapeVar::from_f64(dl);
                        }
                    }
                    diffusion_sqrt[idx] = acc;
                }
            }
            steps.push(PrefixLinearizedStepTv {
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
    fn step(&self, k: usize) -> &PrefixLinearizedStepTv {
        &self.steps[k]
    }
}

#[allow(clippy::too_many_arguments)]
fn propagate_path_metric(
    tape: &ArenaTape<f64>,
    len: usize,
    mark: usize,
    p: usize,
    n_paths: usize,
    v_path: &[TapeVar<f64>],
    cf_path: &[TapeVar<f64>],
    n0_path: &[TapeVar<f64>],
    states_p: &[TapeVar<f64>],
    exp_to_sim: &[usize],
    state_dim: usize,
    alpha: Option<&[f64]>,
    cf_cot: Option<&[f64]>,
    beta: Option<&[f64]>,
    gamma_state: Option<&[f64]>,
    berm_seeds: &[(TapeVar<f64>, f64)],
    adj_buf: &mut [f64],
    prefix_adj: &mut [f64],
) {
    let mut seeded = false;
    adj_buf[..len].fill(0.0);
    if let (Some(al), Some(be)) = (alpha, beta) {
        for m in 0..v_path.len() {
            let a = al[m * n_paths + p];
            if a != 0.0 && v_path[m].idx != CONST_IDX {
                adj_buf[v_path[m].idx as usize] += a;
                seeded = true;
            }
            let b = be[m * n_paths + p];
            if b != 0.0 && n0_path[m].idx != CONST_IDX {
                adj_buf[n0_path[m].idx as usize] += b;
                seeded = true;
            }
        }
    }
    if let Some(cf_w) = cf_cot {
        for (m, &cf_var) in cf_path.iter().enumerate() {
            let c = cf_w[m * n_paths + p];
            if c != 0.0 && cf_var.idx != CONST_IDX {
                adj_buf[cf_var.idx as usize] += c;
                seeded = true;
            }
        }
    }
    if let Some(gs) = gamma_state
        && !gs.is_empty()
    {
        for (m, &sim_k) in exp_to_sim.iter().enumerate() {
            let g_off = (m * n_paths + p) * state_dim;
            let s_off = sim_k * state_dim;
            for d in 0..state_dim {
                let g = gs[g_off + d];
                if g != 0.0 && states_p[s_off + d].idx != CONST_IDX {
                    adj_buf[states_p[s_off + d].idx as usize] += g;
                    seeded = true;
                }
            }
        }
    }
    for &(y_ex, w) in berm_seeds {
        if w != 0.0 && y_ex.idx != CONST_IDX {
            adj_buf[y_ex.idx as usize] += w;
            seeded = true;
        }
    }
    if seeded {
        tape.propagate_to_mark(&mut adj_buf[..len]);
        for (dst, &src) in prefix_adj.iter_mut().zip(&adj_buf[..mark]) {
            *dst += src;
        }
    }
}

/// Computes exact `cva`, `total_xva`, and `t0_mtm` sensitivities via the two-pass
/// prefix-marked $O(1\text{-path})$ checkpointed reverse-mode AAD engine.
pub fn try_compute_cg_xva_checkpointed_aad_greeks(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaCheckpointedSensitivityReport, CamAmcCubeError> {
    try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
        config,
        market,
        trades,
        exposure_times,
        None,
    )
}

/// Pure-`f64` Pass-1 valuation, stopping times, and exact scalar exposure/exercise cotangents
/// shared between the scalar and 8-lane SIMD prefix-checkpointed reverse-mode AAD engines.
pub(crate) struct CgXvaPass1State {
    pub(crate) curves_f64: Vec<ZeroCurve<f64>>,
    pub(crate) cam_f64: CrossAssetModel<f64>,
    pub(crate) layout: VolParamLayout,
    pub(crate) grid: CgSimulationGrid<f64>,
    pub(crate) berm_policies: Vec<FittedBermudanPolicy>,
    pub(crate) valuation: CgXvaValuation<f64>,
    pub(crate) alpha_cva: Vec<f64>,
    pub(crate) beta_cva: Vec<f64>,
    pub(crate) alpha_tot: Vec<f64>,
    pub(crate) cf_tot: Vec<f64>,
    pub(crate) beta_tot: Vec<f64>,
    pub(crate) gamma_state_tot: Vec<f64>,
    pub(crate) d_df0_tot: Vec<f64>,
    pub(crate) d_sc_cva: Vec<f64>,
    pub(crate) d_sb_cva: Vec<f64>,
    pub(crate) d_sc_tot: Vec<f64>,
    pub(crate) d_sb_tot: Vec<f64>,
    pub(crate) d_borrow_tot: f64,
    pub(crate) d_lend_tot: f64,
    pub(crate) d_im_tot: f64,
    pub(crate) omega_cva: Vec<Vec<f64>>,
    pub(crate) omega_tot: Vec<Vec<f64>>,
    pub(crate) omega_t0: Vec<Vec<f64>>,
}

/// Runs Pass 1 in pure `f64` with optional [`CgXvaMarketExtensions`]: validates inputs,
/// simulates CAM paths, fits Bermudan LSMC Danskin policies, computes XVA metrics, and
/// assembles exact scalar cotangents (including the exact MVA mean-variance pullback `mean_mva_g`).
pub(crate) struct BermudanFoldedOmegas {
    pub(crate) cva: Vec<Vec<f64>>,
    pub(crate) tot: Vec<Vec<f64>>,
    pub(crate) t0: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_bermudan_cotangents_f64(
    berm_policies: &[FittedBermudanPolicy],
    exposure_times: &[f64],
    exp_to_sim: &[usize],
    n_paths: usize,
    n0_all: &[f64],
    t0_berm_cva: f64,
    t0_berm_tot: f64,
    alpha_cva: &[f64],
    alpha_tot: &[f64],
    cf_cva: Option<&[f64]>,
    cf_tot: &[f64],
    cf_date_cva: Option<&[f64]>,
    cf_date_tot: Option<&[f64]>,
    beta_cva: &mut [f64],
    beta_tot: &mut [f64],
) -> BermudanFoldedOmegas {
    let inv_np = 1.0 / n_paths as f64;
    let (mut omega_cva, mut omega_tot, mut omega_t0) = (
        Vec::with_capacity(berm_policies.len()),
        Vec::with_capacity(berm_policies.len()),
        Vec::with_capacity(berm_policies.len()),
    );
    for pol in berm_policies {
        let n_ex = pol.ex_times.len();
        let (mut wc, mut wt, mut w0) = (
            vec![0.0; n_ex * n_paths],
            vec![0.0; n_ex * n_paths],
            vec![0.0; n_ex * n_paths],
        );
        let t0_wc = t0_berm_cva * inv_np;
        let t0_wt = t0_berm_tot * inv_np;
        for (p, &tau) in pol.tau_star.iter().enumerate() {
            if let Some(j_star) = tau {
                let idx = j_star * n_paths + p;
                w0[idx] = inv_np;
                wc[idx] += t0_wc;
                wt[idx] += t0_wt;
            }
        }
        if matches!(pol.settlement, BermudanSettlement::CashSettled) {
            let mut prev_t_cf = 0.0_f64;
            for (m, &t_m) in exposure_times.iter().enumerate() {
                let tol = time_tol(t_m);
                let t_dlo = (t_m > 32.0 * tol).then_some(t_m - 16.0 * tol);
                for p in 0..n_paths {
                    let Some(j_star) = pol.tau_star[p] else {
                        continue;
                    };
                    let t_ex = pol.ex_times[j_star];
                    let in_int = t_m > prev_t_cf && time_in_interval(t_ex, prev_t_cf, t_m);
                    let in_dt = t_dlo.is_some_and(|lo| time_in_interval(t_ex, lo, t_m));
                    let idx = m * n_paths + p;
                    let intr = pol.intrinsic_def_f64[j_star * n_paths + p];
                    let n0_m = n0_all[idx];
                    let gc = if in_int {
                        cf_cva.map_or(0.0, |v| v[idx])
                    } else {
                        0.0
                    } + if in_dt {
                        cf_date_cva.map_or(0.0, |v| v[idx])
                    } else {
                        0.0
                    };
                    let gt = if in_int { cf_tot[idx] } else { 0.0 }
                        + if in_dt {
                            cf_date_tot.map_or(0.0, |v| v[idx])
                        } else {
                            0.0
                        };
                    if gc != 0.0 {
                        wc[j_star * n_paths + p] += gc * n0_m;
                        beta_cva[idx] += gc * intr;
                    }
                    if gt != 0.0 {
                        wt[j_star * n_paths + p] += gt * n0_m;
                        beta_tot[idx] += gt * intr;
                    }
                }
                prev_t_cf = t_m;
            }
        }
        for (m, &sim_k) in exp_to_sim.iter().enumerate() {
            let (Some(proj), Some(ts), Some(u_hat)) = (
                pol.exp_projections[m].as_ref(),
                pol.exp_tail_stop[m].as_ref(),
                pol.exp_u_hat[m].as_ref(),
            ) else {
                continue;
            };
            let (mut gc, mut gt, mut any_c, mut any_t) =
                (vec![0.0; n_paths], vec![0.0; n_paths], false, false);
            for p in 0..n_paths {
                let exercised = pol.tau_star[p].is_some_and(|j| pol.ex_sim_indices[j] <= sim_k);
                if !exercised && u_hat[p] > 0.0 {
                    let (ac, at, n0) = (
                        alpha_cva[m * n_paths + p],
                        alpha_tot[m * n_paths + p],
                        n0_all[m * n_paths + p],
                    );
                    if ac != 0.0 {
                        beta_cva[m * n_paths + p] += ac * u_hat[p];
                        gc[p] = ac * n0;
                        any_c = true;
                    }
                    if at != 0.0 {
                        beta_tot[m * n_paths + p] += at * u_hat[p];
                        gt[p] = at * n0;
                        any_t = true;
                    }
                }
            }
            if any_c {
                for (p, (&opt_j, &wp)) in ts.iter().zip(&proj.project(&gc)).enumerate() {
                    if let Some(j) = opt_j {
                        wc[j * n_paths + p] += wp;
                    }
                }
            }
            if any_t {
                for (p, (&opt_j, &wp)) in ts.iter().zip(&proj.project(&gt)).enumerate() {
                    if let Some(j) = opt_j {
                        wt[j * n_paths + p] += wp;
                    }
                }
            }
        }
        omega_cva.push(wc);
        omega_tot.push(wt);
        omega_t0.push(w0);
    }
    BermudanFoldedOmegas {
        cva: omega_cva,
        tot: omega_tot,
        t0: omega_t0,
    }
}

pub(crate) fn run_cg_xva_pass1_ext(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaPass1State, CamAmcCubeError> {
    validate_cg_inputs_ext(config, market, extensions, trades, exposure_times)?;
    if let Some(pb) = pullback {
        validate_pullback(market, pb)?;
    }

    // Pass 1 (pure f64): simulate paths, fit Bermudan LSMC, compute XVA & adjoint weights.
    let layout = VolParamLayout::build(market, extensions);
    let (curves_f64, inf_curves_f64, cam_f64) = build_curves_and_cam_ext(market, extensions)?;
    let precomp_f64 = TradeEvalPrecomp::build(
        &cam_f64,
        &inf_curves_f64,
        extensions,
        trades,
        exposure_times,
    )?;
    let grid = CgSimulationGrid::new(config, trades, exposure_times, &cam_f64, &curves_f64)?;
    let sim_grid = &grid.times;
    let exp_to_sim = &grid.exp_to_sim;
    let (n_sim, n_paths, nt) = (sim_grid.len(), config.n_paths, exposure_times.len());
    let (state_dim, x0_f64, z0_idx) = (
        cam_f64.state_dim(),
        cam_f64.initial_state(),
        cam_f64.ir_state_idx(0),
    );
    let has_bermudan = trades
        .iter()
        .any(|t| matches!(t, CgXvaTradeSpec::BermudanSwaption(_)));

    let is_cond_dim = matches!(config.dim_mode, MvaDimMode::ConditionalRegression { .. });
    let mut v_all = path_buffer(nt, n_paths, 1, 0.0)?;
    let mut cf_all = path_buffer(nt, n_paths, 1, 0.0)?;
    let mut n0_all = path_buffer(nt, n_paths, 1, 1.0)?;
    let mut exp_states = if is_cond_dim {
        path_buffer(nt, n_paths, state_dim, 0.0)?
    } else {
        Vec::new()
    };
    let mut t0_mtm = 0.0_f64;
    for (ti, tr) in trades.iter().enumerate() {
        t0_mtm += eval_trade_at_ext(
            &cam_f64,
            &curves_f64,
            tr,
            &precomp_f64.entries[ti],
            0,
            0.0,
            &x0_f64,
            |idx, _| Some(x0_f64[idx]),
        );
    }

    let mut berm_policies = Vec::new();
    if has_bermudan {
        let (states_f64, numeraires_f64) = grid.simulate(&cam_f64, &curves_f64, &x0_f64)?;
        for (idx, tr) in trades.iter().enumerate() {
            if let CgXvaTradeSpec::BermudanSwaption(b) = tr {
                let (pol, bt0, bgrid) = fit_single_bermudan_policy(
                    idx,
                    b,
                    &cam_f64,
                    &curves_f64,
                    sim_grid,
                    exposure_times,
                    exp_to_sim,
                    n_paths,
                    &states_f64,
                    &numeraires_f64,
                )?;
                t0_mtm += bt0;
                for (dst, &src) in v_all.iter_mut().zip(&bgrid) {
                    *dst += src;
                }
                berm_policies.push(pol);
            }
        }
        let mut prev_t_loop = 0.0_f64;
        for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
            let dt = t_m - prev_t_loop;
            for p in 0..n_paths {
                let n0_m = numeraires_f64[sim_k * n_paths + p];
                n0_all[m * n_paths + p] = n0_m;
                let st = &states_f64[(sim_k * n_paths + p) * state_dim..][..state_dim];
                if is_cond_dim {
                    let dst_off = (m * n_paths + p) * state_dim;
                    exp_states[dst_off..dst_off + state_dim].copy_from_slice(st);
                }
                let state_at = |idx, ts| {
                    lookup_state_at_time(
                        sim_grid,
                        &states_f64[p * state_dim..],
                        n_paths * state_dim,
                        idx,
                        ts,
                    )
                };
                for (ti, tr) in trades.iter().enumerate() {
                    v_all[m * n_paths + p] += eval_trade_at_ext(
                        &cam_f64,
                        &curves_f64,
                        tr,
                        &precomp_f64.entries[ti],
                        m + 1,
                        t_m,
                        st,
                        state_at,
                    );
                    if dt > 0.0 {
                        cf_all[m * n_paths + p] += eval_trade_cashflows_in_interval_ext(
                            &cam_f64,
                            &curves_f64,
                            tr,
                            &precomp_f64.entries[ti],
                            prev_t_loop,
                            t_m,
                            sim_grid,
                            &states_f64[p * state_dim..],
                            n_paths * state_dim,
                            &numeraires_f64[p..],
                            n_paths,
                            n0_m,
                        );
                    }
                }
                if dt > 0.0 {
                    for pol in &berm_policies {
                        if let Some(j_star) =
                            pol.tau_star[p].filter(|&j| pol.ex_sim_indices[j] <= sim_k)
                        {
                            let t_ex = pol.ex_times[j_star];
                            match pol.settlement {
                                BermudanSettlement::Physical => {
                                    cf_all[m * n_paths + p] +=
                                        eval_vanilla_swap_cashflows_in_interval(
                                            &cam_f64,
                                            &curves_f64,
                                            &pol.ex_swaps[j_star],
                                            prev_t_loop.max(t_ex),
                                            t_m,
                                            sim_grid,
                                            &states_f64[p * state_dim..],
                                            n_paths * state_dim,
                                            &numeraires_f64[p..],
                                            n_paths,
                                            n0_m,
                                        );
                                }
                                BermudanSettlement::CashSettled => {
                                    if time_in_interval(t_ex, prev_t_loop, t_m) {
                                        cf_all[m * n_paths + p] +=
                                            pol.intrinsic_def_f64[j_star * n_paths + p] * n0_m;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            prev_t_loop = t_m;
        }
    } else {
        let (mut states_p, mut num_p) = (vec![0.0; n_sim * state_dim], vec![1.0; n_sim]);
        let (mut curr, mut next, mut z_buf) = (
            vec![0.0; state_dim],
            vec![0.0; state_dim],
            vec![0.0; grid.max_rank],
        );
        for p in 0..n_paths {
            states_p[..state_dim].copy_from_slice(&x0_f64);
            num_p[0] = 1.0;
            if let Some(prop) = &grid.propagator {
                curr.copy_from_slice(&x0_f64);
                let mut cursor = p * grid.total_dim;
                for (k, &rank) in grid.step_ranks.iter().enumerate() {
                    z_buf[..rank].copy_from_slice(&grid.draws[cursor..cursor + rank]);
                    cursor += rank;
                    prop.step(k).advance(&curr, &z_buf[..rank], &mut next);
                    states_p[(k + 1) * state_dim..(k + 2) * state_dim].copy_from_slice(&next);
                    num_p[k + 1] =
                        cam_f64.ir[0].numeraire(&curves_f64[0], sim_grid[k + 1], next[z0_idx]);
                    std::mem::swap(&mut curr, &mut next);
                }
            }
            let state_at = |idx, ts| lookup_state_at_time(sim_grid, &states_p, state_dim, idx, ts);
            let mut prev_t_loop = 0.0_f64;
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
                let dt = t_m - prev_t_loop;
                let n0_m = num_p[sim_k];
                n0_all[m * n_paths + p] = n0_m;
                let st = &states_p[sim_k * state_dim..(sim_k + 1) * state_dim];
                if is_cond_dim {
                    let dst_off = (m * n_paths + p) * state_dim;
                    exp_states[dst_off..dst_off + state_dim].copy_from_slice(st);
                }
                let mut v = 0.0;
                let mut cf = 0.0;
                for (ti, tr) in trades.iter().enumerate() {
                    v += eval_trade_at_ext(
                        &cam_f64,
                        &curves_f64,
                        tr,
                        &precomp_f64.entries[ti],
                        m + 1,
                        t_m,
                        st,
                        state_at,
                    );
                    if dt > 0.0 {
                        cf += eval_trade_cashflows_in_interval_ext(
                            &cam_f64,
                            &curves_f64,
                            tr,
                            &precomp_f64.entries[ti],
                            prev_t_loop,
                            t_m,
                            sim_grid,
                            &states_p,
                            state_dim,
                            &num_p,
                            1,
                            n0_m,
                        );
                    }
                }
                v_all[m * n_paths + p] = v;
                cf_all[m * n_paths + p] = cf;
                prev_t_loop = t_m;
            }
        }
    }

    // Cross-sectional valuation + exact scalar path-step adjoint weights (alpha, cf_tot, beta, gamma_state).
    let inv_np = 1.0 / n_paths as f64;
    let (mut discounted_epe, mut discounted_ene, mut dynamic_im_profile) = (
        Vec::with_capacity(nt),
        Vec::with_capacity(nt),
        Vec::with_capacity(nt),
    );
    let (mut alpha_cva, mut beta_cva) = (vec![0.0; nt * n_paths], vec![0.0; nt * n_paths]);
    let (mut alpha_tot, mut cf_tot, mut beta_tot) = (
        vec![0.0; nt * n_paths],
        vec![0.0; nt * n_paths],
        vec![0.0; nt * n_paths],
    );
    let mut gamma_state_tot = if is_cond_dim {
        vec![0.0; nt * n_paths * state_dim]
    } else {
        Vec::new()
    };
    let (mut d_df0_tot, mut d_sc_cva, mut d_sb_cva, mut d_sc_tot, mut d_sb_tot) = (
        vec![0.0; nt],
        vec![0.0; nt],
        vec![0.0; nt],
        vec![0.0; nt],
        vec![0.0; nt],
    );
    let (mut d_borrow_tot, mut d_lend_tot, mut d_im_tot) = (0.0, 0.0, 0.0);
    let (mut t0_berm_cva, mut t0_berm_tot) = (0.0, 0.0);
    let (mut cva, mut dva, mut fca, mut fba, mut mva) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sc_prev, mut sb_prev, mut prev_t) = (1.0, 1.0, 0.0);
    let mut dv_buf = vec![0.0; n_paths];

    for (m, &t_m) in exposure_times.iter().enumerate() {
        let dt = t_m - prev_t;
        let (mut sum_pos, mut sum_neg, mut sum_dv) = (0.0, 0.0, 0.0);
        for p in 0..n_paths {
            let v = v_all[m * n_paths + p];
            let cf = cf_all[m * n_paths + p];
            let v_prev = if m == 0 {
                t0_mtm
            } else {
                v_all[(m - 1) * n_paths + p]
            };
            let n0 = n0_all[m * n_paths + p];
            let dv = v + cf - v_prev;
            dv_buf[p] = dv;
            sum_dv += dv;
            let exp = market.csa_threshold.map_or(v, |h| v.clamp(-h, h));
            if exp > 0.0 {
                sum_pos += exp / n0;
            } else if exp < 0.0 {
                sum_neg -= exp / n0;
            }
        }
        let (epe_m, ene_m) = (sum_pos * inv_np, sum_neg * inv_np);
        discounted_epe.push(epe_m);
        discounted_ene.push(ene_m);

        let sc_curr = market.cpty_hazard.survival_probability(t_m);
        let sb_curr = market.own_hazard.survival_probability(t_m);

        let mut dim_m = 0.0;
        if dt > 0.0 {
            let df0 = curves_f64[0].discount_factor(t_m);
            let w_cva = market.lgd_counterparty * sb_prev * (sc_prev - sc_curr);
            let w_dva = market.lgd_own * sc_prev * (sb_prev - sb_curr);
            let w_fca = market.funding_borrow_spread * sc_curr * sb_curr * dt;
            let w_fba = market.funding_lend_spread * sc_curr * sb_curr * dt;
            cva += w_cva * epe_m;
            dva += w_dva * ene_m;
            fca += w_fca * epe_m;
            fba += w_fba * ene_m;

            let mva_disc_im_m = if config.mpor_years > 0.0 {
                let dim_scale = Q_99 * (config.mpor_years / dt).sqrt();
                match config.dim_mode {
                    MvaDimMode::UnconditionalGaussian => {
                        let mean_dv = sum_dv * inv_np;
                        let var_dv =
                            dv_buf.iter().map(|&dv| (dv - mean_dv).powi(2)).sum::<f64>() * inv_np;
                        let sigma_dv = safe_pos_sqrt(var_dv);
                        dim_m = dim_scale * sigma_dv;
                        let w_mva = market.im_funding_spread * df0 * sc_curr * sb_curr * dt;
                        d_df0_tot[m] += market.im_funding_spread * dim_m * sc_curr * sb_curr * dt;
                        let mva_coeff = if sigma_dv > 0.0 {
                            w_mva * dim_scale * inv_np / sigma_dv
                        } else {
                            0.0
                        };
                        if mva_coeff != 0.0 {
                            let mean_mva_g = dv_buf
                                .iter()
                                .map(|&dv| mva_coeff * (dv - mean_dv))
                                .sum::<f64>()
                                * inv_np;
                            for (p, &dv) in dv_buf.iter().enumerate() {
                                let g = mva_coeff * (dv - mean_dv) - mean_mva_g;
                                alpha_tot[m * n_paths + p] += g;
                                cf_tot[m * n_paths + p] += g;
                                if m > 0 && exp_to_sim[m - 1] != 0 {
                                    alpha_tot[(m - 1) * n_paths + p] -= g;
                                }
                            }
                        }
                        dim_m * df0
                    }
                    MvaDimMode::ConditionalRegression {
                        regression_degree,
                        basis_kind,
                        ridge_lambda,
                    } => {
                        let w_mva_nodf = market.im_funding_spread * sc_curr * sb_curr * dt;
                        let states_m =
                            &exp_states[m * n_paths * state_dim..(m + 1) * n_paths * state_dim];
                        let n0_m = &n0_all[m * n_paths..(m + 1) * n_paths];
                        let reg = fit_conditional_dim_regression_f64(
                            states_m,
                            n_paths,
                            state_dim,
                            &dv_buf,
                            n0_m,
                            dim_scale,
                            w_mva_nodf,
                            regression_degree,
                            basis_kind,
                            ridge_lambda,
                        )?;
                        dim_m = reg.mean_im;
                        for p in 0..n_paths {
                            let g = reg.d_dv[p];
                            alpha_tot[m * n_paths + p] += g;
                            cf_tot[m * n_paths + p] += g;
                            if m > 0 && exp_to_sim[m - 1] != 0 {
                                alpha_tot[(m - 1) * n_paths + p] -= g;
                            }
                            beta_tot[m * n_paths + p] += reg.d_n0[p];
                        }
                        let dst_off = m * n_paths * state_dim;
                        gamma_state_tot[dst_off..dst_off + n_paths * state_dim]
                            .copy_from_slice(&reg.d_state);
                        reg.disc_eim
                    }
                }
            } else {
                0.0
            };

            mva += market.im_funding_spread * mva_disc_im_m * sc_curr * sb_curr * dt;

            if m > 0 {
                d_sc_cva[m - 1] += market.lgd_counterparty * sb_prev * epe_m;
                d_sb_cva[m - 1] += market.lgd_counterparty * (sc_prev - sc_curr) * epe_m;
                d_sc_tot[m - 1] += market.lgd_counterparty * sb_prev * epe_m
                    - market.lgd_own * (sb_prev - sb_curr) * ene_m;
                d_sb_tot[m - 1] += market.lgd_counterparty * (sc_prev - sc_curr) * epe_m
                    - market.lgd_own * sc_prev * ene_m;
            }
            d_sc_cva[m] -= market.lgd_counterparty * sb_prev * epe_m;
            d_sc_tot[m] += -market.lgd_counterparty * sb_prev * epe_m
                + market.funding_borrow_spread * sb_curr * dt * epe_m
                - market.funding_lend_spread * sb_curr * dt * ene_m
                + market.im_funding_spread * mva_disc_im_m * sb_curr * dt;
            d_sb_tot[m] += market.lgd_own * sc_prev * ene_m
                + market.funding_borrow_spread * sc_curr * dt * epe_m
                - market.funding_lend_spread * sc_curr * dt * ene_m
                + market.im_funding_spread * mva_disc_im_m * sc_curr * dt;
            d_borrow_tot += sc_curr * sb_curr * dt * epe_m;
            d_lend_tot -= sc_curr * sb_curr * dt * ene_m;
            d_im_tot += mva_disc_im_m * sc_curr * sb_curr * dt;

            let (w_tot_pos, w_tot_neg) = (w_cva + w_fca, -w_dva - w_fba);
            let is_t0_bucket = t_m <= time_tol(0.0);
            for p in 0..n_paths {
                let (v, n0) = (v_all[m * n_paths + p], n0_all[m * n_paths + p]);
                let inv_n0 = inv_np / n0;
                let (exp, d_exp_dv) = match market.csa_threshold {
                    Some(h) if v > h => (h, 0.0),
                    Some(h) if v < -h => (-h, 0.0),
                    _ => (v, 1.0),
                };
                if exp > 0.0 {
                    let da_cva = w_cva * d_exp_dv * inv_n0;
                    let da_tot = w_tot_pos * d_exp_dv * inv_n0;
                    alpha_cva[m * n_paths + p] += da_cva;
                    beta_cva[m * n_paths + p] -= w_cva * (exp / n0) * inv_n0;
                    alpha_tot[m * n_paths + p] += da_tot;
                    beta_tot[m * n_paths + p] -= w_tot_pos * (exp / n0) * inv_n0;
                    if is_t0_bucket {
                        t0_berm_cva += da_cva;
                        t0_berm_tot += da_tot;
                    }
                } else if exp < 0.0 {
                    let da_tot = -w_tot_neg * d_exp_dv * inv_n0;
                    alpha_tot[m * n_paths + p] += da_tot;
                    beta_tot[m * n_paths + p] += w_tot_neg * (exp / n0) * inv_n0;
                    if is_t0_bucket {
                        t0_berm_tot += da_tot;
                    }
                }
            }
        }
        dynamic_im_profile.push(dim_m);
        sc_prev = sc_curr;
        sb_prev = sb_curr;
        prev_t = t_m;
    }

    let total_xva = cva - dva + fca - fba + mva;
    if !total_xva.is_finite() || !cva.is_finite() || !mva.is_finite() {
        return Err(CamAmcCubeError::NonFiniteValue(
            "checkpointed CG XVA valuation produced non-finite values".into(),
        ));
    }

    // Fold pre-exercise Bermudan continuation adjoints and cash-settled exercise cashflow
    // adjoints into exercise payoff weights via Pi_m.
    let folded = fold_bermudan_cotangents_f64(
        &berm_policies,
        exposure_times,
        exp_to_sim,
        n_paths,
        &n0_all,
        t0_berm_cva,
        t0_berm_tot,
        &alpha_cva,
        &alpha_tot,
        None,
        &cf_tot,
        None,
        None,
        &mut beta_cva,
        &mut beta_tot,
    );
    let (omega_cva, omega_tot, omega_t0) = (folded.cva, folded.tot, folded.t0);

    Ok(CgXvaPass1State {
        curves_f64,
        cam_f64,
        layout,
        grid,
        berm_policies,
        valuation: CgXvaValuation {
            exposure_times: exposure_times.to_vec(),
            discounted_epe,
            discounted_ene,
            dynamic_im_profile,
            t0_mtm,
            cva,
            dva,
            fca,
            fba,
            mva,
            total_xva,
        },
        alpha_cva,
        beta_cva,
        alpha_tot,
        cf_tot,
        beta_tot,
        gamma_state_tot,
        d_df0_tot,
        d_sc_cva,
        d_sb_cva,
        d_sc_tot,
        d_sb_tot,
        d_borrow_tot,
        d_lend_tot,
        d_im_tot,
        omega_cva,
        omega_tot,
        omega_t0,
    })
}

/// Computes two-pass prefix-marked $O(1\text{-path})$ checkpointed CG-XVA sensitivities
/// with optional [`ql_ad::IftSystemSensitivity`] par-quote pullback.
///
/// Wraps execution in [`TapeScope::rollback_on_err`] and isolates Pass 2 inside a scoped
/// [`ql_ad::TapeGuard`], guaranteeing zero tape leaks on both success and error.
pub fn try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaCheckpointedSensitivityReport, CamAmcCubeError> {
    let ext_report = try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
        config,
        market,
        &CgXvaMarketExtensions::default(),
        trades,
        exposure_times,
        pullback,
    )?;
    Ok(CgXvaCheckpointedSensitivityReport {
        valuation: ext_report.valuation,
        cva_gradients: ext_report.cva_gradients.base,
        total_xva_gradients: ext_report.total_xva_gradients.base,
        t0_mtm_gradients: ext_report.t0_mtm_gradients.base,
        par_quote_sensitivities: ext_report.par_quote_sensitivities,
        prefix_tape_nodes: ext_report.prefix_tape_nodes,
        peak_tape_nodes: ext_report.peak_tape_nodes,
    })
}

/// Computes two-pass prefix-marked $O(1\text{-path})$ checkpointed CG-XVA sensitivities with
/// optional [`CgXvaMarketExtensions`], [`ql_ad::IftSystemSensitivity`] par-quote pullback,
/// and [`ql_models::LgmSwaptionVegaParConverter`] par swaption vegas.
pub fn try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaExtendedCheckpointedReport, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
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
        let (n_sim, n_paths, nt) = (pass1.grid.times.len(), config.n_paths, exposure_times.len());
        let (state_dim, z0_idx) = (pass1.cam_f64.state_dim(), pass1.cam_f64.ir_state_idx(0));
        let CgXvaPass1State {
            curves_f64,
            cam_f64,
            layout,
            grid:
                CgSimulationGrid {
                    times: sim_grid,
                    exp_to_sim,
                    propagator: prop_f64,
                    step_ranks,
                    total_dim,
                    max_rank,
                    draws,
                    ..
                },
            berm_policies,
            valuation,
            alpha_cva,
            beta_cva,
            alpha_tot,
            cf_tot,
            beta_tot,
            gamma_state_tot,
            d_df0_tot,
            d_sc_cva,
            d_sb_cva,
            d_sc_tot,
            d_sb_tot,
            d_borrow_tot,
            d_lend_tot,
            d_im_tot,
            omega_cva,
            omega_tot,
            omega_t0,
        } = pass1;

        // Pass 2 (TapeVar): prefix + set_mark() + 1-path streaming + rewind_to_mark() + mark-to-start.
        let guard = TapeScope::guard();
        let pass2 = (|| -> Result<_, CamAmcCubeError> {
            let handles = register_extended_tape_inputs(market, extensions);
            let tv_market = build_tv_market(market, &handles.base);
            let tv_ext = build_tv_extensions(extensions, &handles);
            let flat_vols = handles.flat_vol_vars();
            let (curves_tv, inf_curves_tv, cam_tv) =
                build_curves_and_cam_ext_with_flat_vols(&tv_market, &tv_ext, &layout, &flat_vols)?;
            let vol_deltas = handles.flat_vol_deltas(&layout);
            let prop_tv = prop_f64.as_ref().map(|pf| {
                PrefixLinearizedPropagatorTv::build(
                    pf,
                    &cam_f64,
                    &curves_f64,
                    &curves_tv,
                    &sim_grid,
                    &vol_deltas,
                    &prefix_jacs.prop,
                )
            });
            let cr_hazards_tv: Vec<_> = tv_ext
                .credit_factors
                .iter()
                .map(|c| c.hazard_curve.clone())
                .collect();
            let precomp_tv =
                prefix_jacs.build_tv_precomp(trades, &inf_curves_tv, &cr_hazards_tv, &vol_deltas);
            let x0_tv = cam_tv.initial_state();
            let df0_tv: Vec<_> = exposure_times
                .iter()
                .map(|&t| curves_tv[0].discount_factor(t))
                .collect();
            let sc_tv: Vec<_> = exposure_times
                .iter()
                .map(|&t| tv_market.cpty_hazard.survival_probability(t))
                .collect();
            let sb_tv: Vec<_> = exposure_times
                .iter()
                .map(|&t| tv_market.own_hazard.survival_probability(t))
                .collect();
            let mut t0_analyt_tv = TapeVar::zero();
            for (ti, tr) in trades.iter().enumerate() {
                t0_analyt_tv += eval_trade_at_ext(
                    &cam_tv,
                    &curves_tv,
                    tr,
                    &precomp_tv.entries[ti],
                    0,
                    0.0,
                    &x0_tv,
                    |idx, _| Some(x0_tv[idx]),
                );
            }

            let mark = TapeScope::with_active(|tape| {
                tape.set_mark();
                tape.mark()
            });
            let mut peak_tape_nodes = mark;
            let (mut padj_cva, mut padj_tot, mut padj_t0) =
                (vec![0.0; mark], vec![0.0; mark], vec![0.0; mark]);
            let mut adj_buf = Vec::new();
            let (mut states_p, mut num_p) = (
                vec![TapeVar::zero(); n_sim * state_dim],
                vec![TapeVar::one(); n_sim],
            );
            let (mut curr_tv, mut next_tv) = (
                vec![TapeVar::zero(); state_dim],
                vec![TapeVar::zero(); state_dim],
            );
            let mut z_f64 = vec![0.0_f64; max_rank];
            let (mut v_path, mut cf_path, mut n0_path) = (
                vec![TapeVar::zero(); nt],
                vec![TapeVar::zero(); nt],
                vec![TapeVar::one(); nt],
            );
            let (mut seeds_cva, mut seeds_tot, mut seeds_t0) = (Vec::new(), Vec::new(), Vec::new());

            for p in 0..n_paths {
                states_p[..state_dim].copy_from_slice(&x0_tv);
                num_p[0] = TapeVar::one();
                if let Some(prop) = &prop_tv {
                    curr_tv.copy_from_slice(&x0_tv);
                    let mut cursor = p * total_dim;
                    for (k, &rank) in step_ranks.iter().enumerate() {
                        z_f64[..rank].copy_from_slice(&draws[cursor..cursor + rank]);
                        cursor += rank;
                        prop.step(k).advance(&curr_tv, &z_f64[..rank], &mut next_tv);
                        states_p[(k + 1) * state_dim..(k + 2) * state_dim]
                            .copy_from_slice(&next_tv);
                        num_p[k + 1] =
                            cam_tv.ir[0].numeraire(&curves_tv[0], sim_grid[k + 1], next_tv[z0_idx]);
                        std::mem::swap(&mut curr_tv, &mut next_tv);
                    }
                }
                let state_at =
                    |idx, ts| lookup_state_at_time(&sim_grid, &states_p, state_dim, idx, ts);
                let reset_state = |ccy, ts| {
                    lookup_ir_reset_state(&sim_grid, &states_p, state_dim, &cam_tv, ccy, ts)
                };
                let mut prev_t_path = 0.0_f64;
                for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(&exp_to_sim).enumerate() {
                    let dt = t_m - prev_t_path;
                    let n0_m = num_p[sim_k];
                    n0_path[m] = n0_m;
                    let st = &states_p[sim_k * state_dim..(sim_k + 1) * state_dim];
                    let mut v = TapeVar::zero();
                    let mut cf = TapeVar::zero();
                    for (ti, tr) in trades.iter().enumerate() {
                        v += eval_trade_at_ext(
                            &cam_tv,
                            &curves_tv,
                            tr,
                            &precomp_tv.entries[ti],
                            m + 1,
                            t_m,
                            st,
                            state_at,
                        );
                        if dt > 0.0 {
                            cf += eval_trade_cashflows_in_interval_ext(
                                &cam_tv,
                                &curves_tv,
                                tr,
                                &precomp_tv.entries[ti],
                                prev_t_path,
                                t_m,
                                &sim_grid,
                                &states_p,
                                state_dim,
                                &num_p,
                                1,
                                n0_m,
                            );
                        }
                    }
                    if t_m > time_tol(0.0) {
                        for pol in &berm_policies {
                            if matches!(pol.settlement, BermudanSettlement::Physical)
                                && let Some(j_star) =
                                    pol.tau_star[p].filter(|&j| pol.ex_sim_indices[j] <= sim_k)
                            {
                                v += eval_vanilla_swap_at(
                                    &cam_tv,
                                    &curves_tv,
                                    &pol.ex_swaps[j_star],
                                    t_m,
                                    st,
                                    reset_state,
                                );
                                if dt > 0.0 {
                                    cf += eval_vanilla_swap_cashflows_in_interval(
                                        &cam_tv,
                                        &curves_tv,
                                        &pol.ex_swaps[j_star],
                                        prev_t_path.max(pol.ex_times[j_star]),
                                        t_m,
                                        &sim_grid,
                                        &states_p,
                                        state_dim,
                                        &num_p,
                                        1,
                                        n0_m,
                                    );
                                }
                            }
                        }
                    }
                    v_path[m] = v;
                    cf_path[m] = cf;
                    prev_t_path = t_m;
                }

                seeds_cva.clear();
                seeds_tot.clear();
                seeds_t0.clear();
                for (bi, pol) in berm_policies.iter().enumerate() {
                    for j in 0..pol.ex_times.len() {
                        let (wc, wt, w0) = (
                            omega_cva[bi][j * n_paths + p],
                            omega_tot[bi][j * n_paths + p],
                            omega_t0[bi][j * n_paths + p],
                        );
                        if wc != 0.0 || wt != 0.0 || w0 != 0.0 {
                            let sk = pol.ex_sim_indices[j];
                            let pv = eval_vanilla_swap_at(
                                &cam_tv,
                                &curves_tv,
                                &pol.ex_swaps[j],
                                pol.ex_times[j],
                                &states_p[sk * state_dim..(sk + 1) * state_dim],
                                |_, _| None,
                            );
                            let y_ex = pv / num_p[sk];
                            if wc != 0.0 {
                                seeds_cva.push((y_ex, wc));
                            }
                            if wt != 0.0 {
                                seeds_tot.push((y_ex, wt));
                            }
                            if w0 != 0.0 {
                                seeds_t0.push((y_ex, w0));
                            }
                        }
                    }
                }

                TapeScope::with_active(|tape| {
                    let len = tape.len();
                    peak_tape_nodes = peak_tape_nodes.max(len);
                    if adj_buf.len() < len {
                        adj_buf.resize(len, 0.0);
                    }
                    propagate_path_metric(
                        tape,
                        len,
                        mark,
                        p,
                        n_paths,
                        &v_path,
                        &cf_path,
                        &n0_path,
                        &states_p,
                        &exp_to_sim,
                        state_dim,
                        Some(&alpha_cva),
                        None,
                        Some(&beta_cva),
                        None,
                        &seeds_cva,
                        &mut adj_buf,
                        &mut padj_cva,
                    );
                    propagate_path_metric(
                        tape,
                        len,
                        mark,
                        p,
                        n_paths,
                        &v_path,
                        &cf_path,
                        &n0_path,
                        &states_p,
                        &exp_to_sim,
                        state_dim,
                        Some(&alpha_tot),
                        Some(&cf_tot),
                        Some(&beta_tot),
                        (!gamma_state_tot.is_empty()).then_some(gamma_state_tot.as_slice()),
                        &seeds_tot,
                        &mut adj_buf,
                        &mut padj_tot,
                    );
                    if !seeds_t0.is_empty() {
                        propagate_path_metric(
                            tape,
                            len,
                            mark,
                            p,
                            n_paths,
                            &v_path,
                            &cf_path,
                            &n0_path,
                            &states_p,
                            &exp_to_sim,
                            state_dim,
                            None,
                            None,
                            None,
                            None,
                            &seeds_t0,
                            &mut adj_buf,
                            &mut padj_t0,
                        );
                    }
                    tape.rewind_to_mark();
                });
            }

            let add_p = |buf: &mut [f64], v: TapeVar<f64>, w: f64| {
                if w != 0.0 && v.idx != CONST_IDX {
                    buf[v.idx as usize] += w;
                }
            };
            for m in 0..nt {
                add_p(&mut padj_cva, sc_tv[m], d_sc_cva[m]);
                add_p(&mut padj_cva, sb_tv[m], d_sb_cva[m]);
                add_p(&mut padj_tot, df0_tv[m], d_df0_tot[m]);
                add_p(&mut padj_tot, sc_tv[m], d_sc_tot[m]);
                add_p(&mut padj_tot, sb_tv[m], d_sb_tot[m]);
            }
            add_p(
                &mut padj_tot,
                handles.base.funding_borrow_spread,
                d_borrow_tot,
            );
            add_p(&mut padj_tot, handles.base.funding_lend_spread, d_lend_tot);
            add_p(&mut padj_tot, handles.base.im_funding_spread, d_im_tot);
            add_p(&mut padj_t0, t0_analyt_tv, 1.0);

            TapeScope::with_active(|tape| {
                tape.propagate_mark_to_start(&mut padj_cva);
                tape.propagate_mark_to_start(&mut padj_tot);
                tape.propagate_mark_to_start(&mut padj_t0);
            });

            Ok((
                extract_extended_gradient_bundle_from_adjoints(&padj_cva, &handles)?,
                extract_extended_gradient_bundle_from_adjoints(&padj_tot, &handles)?,
                extract_extended_gradient_bundle_from_adjoints(&padj_t0, &handles)?,
                mark,
                peak_tape_nodes,
            ))
        })();

        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        let (
            cva_gradients,
            total_xva_gradients,
            t0_mtm_gradients,
            prefix_tape_nodes,
            peak_tape_nodes,
        ) = pass2?;

        let mut report = CgXvaExtendedCheckpointedReport {
            valuation,
            cva_gradients,
            total_xva_gradients,
            t0_mtm_gradients,
            par_quote_sensitivities: None,
            par_swaption_vegas: None,
            prefix_tape_nodes,
            peak_tape_nodes,
        };
        if let Some(pb) = pullback {
            report.par_quote_sensitivities = Some(report.try_pullback_to_par_quotes(market, pb)?);
        }
        if !extensions.swaption_vega_par_specs.is_empty() {
            report.par_swaption_vegas = Some(try_convert_ir_par_swaption_vegas_ext(
                market,
                extensions,
                &report.cva_gradients,
                &report.total_xva_gradients,
                &report.t0_mtm_gradients,
                &extensions.swaption_vega_par_specs,
            )?);
        }
        Ok(report)
    })
}
