//! Two-Pass Prefix-Marked $O(1\text{-Path})$ Checkpointed Computation-Graph XVA Engine,
//! Danskin Bermudan Swaption Pass-2 Adjoint Streaming, and `IftSystemSensitivity`
//! Par-Quote Pullback.

use crate::cam_amc_cube::{BermudanSettlement, CamAmcCubeError};
use crate::cg_xva_sensi::{
    CgXvaConfig, CgXvaGradientBundle, CgXvaMarketInputs, CgXvaTradeSpec, CgXvaValuation,
    FittedBermudanPolicy, Q_99, build_curves_and_cam, build_sim_grid, build_tv_market,
    eval_trade_at, eval_vanilla_swap_at, extract_gradient_bundle_from_adjoints, find_time_idx,
    fit_single_bermudan_policy, pregenerate_normal_draws, register_tape_inputs, safe_pos_sqrt,
    simulate_all_paths_f64, time_tol, validate_cg_inputs,
};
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
    find_time_idx(sim_grid, ts)
        .ok()
        .map(|rk| states[rk * step_stride + cam.ir_state_idx(ccy)])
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
}

#[allow(clippy::too_many_arguments)]
fn propagate_path_metric(
    tape: &ArenaTape<f64>,
    len: usize,
    mark: usize,
    p: usize,
    n_paths: usize,
    v_path: &[TapeVar<f64>],
    n0_path: &[TapeVar<f64>],
    alpha: Option<&[f64]>,
    beta: Option<&[f64]>,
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
    pub(crate) sim_grid: Vec<f64>,
    pub(crate) exp_to_sim: Vec<usize>,
    pub(crate) prop_f64: Option<CrossAssetStepPropagator<f64>>,
    pub(crate) step_ranks: Vec<usize>,
    pub(crate) total_dim: usize,
    pub(crate) max_rank: usize,
    pub(crate) draws: Vec<f64>,
    pub(crate) berm_policies: Vec<FittedBermudanPolicy>,
    pub(crate) valuation: CgXvaValuation<f64>,
    pub(crate) alpha_cva: Vec<f64>,
    pub(crate) beta_cva: Vec<f64>,
    pub(crate) alpha_tot: Vec<f64>,
    pub(crate) beta_tot: Vec<f64>,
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

/// Runs Pass 1 in pure `f64`: validates inputs, simulates CAM paths, fits Bermudan LSMC
/// Danskin policies, computes XVA metrics, and assembles exact scalar cotangents (including
/// the exact MVA mean-variance pullback `mean_mva_g`).
pub(crate) fn run_cg_xva_pass1(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaPass1State, CamAmcCubeError> {
    validate_cg_inputs(config, market, trades, exposure_times)?;
    if let Some(pb) = pullback {
        validate_pullback(market, pb)?;
    }

    // Pass 1 (pure f64): simulate paths, fit Bermudan LSMC, compute XVA & adjoint weights.
    let (curves_f64, cam_f64) = build_curves_and_cam(market)?;
    let sim_grid = build_sim_grid(trades, exposure_times);
    let exp_to_sim: Vec<usize> = exposure_times
        .iter()
        .map(|&t| find_time_idx(&sim_grid, t))
        .collect::<Result<_, _>>()?;
    let refs_f64: Vec<&dyn YieldTermStructure<f64>> = curves_f64
        .iter()
        .map(|c| c as &dyn YieldTermStructure<f64>)
        .collect();
    let prop_f64 = (sim_grid.len() >= 2)
        .then(|| CrossAssetStepPropagator::new(&cam_f64, &refs_f64, &sim_grid))
        .transpose()?;
    let (n_sim, n_paths, nt) = (sim_grid.len(), config.n_paths, exposure_times.len());
    let (state_dim, x0_f64, z0_idx) = (
        cam_f64.state_dim(),
        cam_f64.initial_state(),
        cam_f64.ir_state_idx(0),
    );
    let has_bermudan = trades
        .iter()
        .any(|t| matches!(t, CgXvaTradeSpec::BermudanSwaption(_)));

    let step_ranks: Vec<usize> = prop_f64.as_ref().map_or_else(Vec::new, |p| {
        p.steps().iter().map(|s| s.active_rank).collect()
    });
    let total_dim: usize = step_ranks.iter().sum();
    let max_rank = step_ranks.iter().copied().max().unwrap_or(0);
    let draws = if prop_f64.is_some() {
        pregenerate_normal_draws(&step_ranks, n_paths, config.seed, config.path_generator)?
    } else {
        Vec::new()
    };

    let mut v_all = vec![0.0_f64; nt * n_paths];
    let mut n0_all = vec![1.0_f64; nt * n_paths];
    let mut t0_mtm = 0.0_f64;
    for tr in trades {
        t0_mtm += eval_trade_at(&cam_f64, &curves_f64, tr, 0.0, &x0_f64, |_, _| Some(0.0));
    }

    let mut berm_policies = Vec::new();
    if has_bermudan {
        let (states_f64, numeraires_f64) = simulate_all_paths_f64(
            &cam_f64,
            &curves_f64,
            prop_f64.as_ref(),
            &sim_grid,
            &step_ranks,
            total_dim,
            max_rank,
            &draws,
            n_paths,
        );
        for (idx, tr) in trades.iter().enumerate() {
            if let CgXvaTradeSpec::BermudanSwaption(b) = tr {
                let (pol, bt0, bgrid) = fit_single_bermudan_policy(
                    idx,
                    b,
                    &cam_f64,
                    &curves_f64,
                    &sim_grid,
                    exposure_times,
                    &exp_to_sim,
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
        for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(&exp_to_sim).enumerate() {
            for p in 0..n_paths {
                n0_all[m * n_paths + p] = numeraires_f64[sim_k * n_paths + p];
                let st = &states_f64[(sim_k * n_paths + p) * state_dim..][..state_dim];
                let reset_state = |ccy, ts| {
                    lookup_ir_reset_state(
                        &sim_grid,
                        &states_f64[p * state_dim..],
                        n_paths * state_dim,
                        &cam_f64,
                        ccy,
                        ts,
                    )
                };
                for tr in trades {
                    v_all[m * n_paths + p] +=
                        eval_trade_at(&cam_f64, &curves_f64, tr, t_m, st, reset_state);
                }
            }
        }
    } else {
        let (mut states_p, mut num_p) = (vec![0.0; n_sim * state_dim], vec![1.0; n_sim]);
        let (mut curr, mut next, mut z_buf) = (
            vec![0.0; state_dim],
            vec![0.0; state_dim],
            vec![0.0; max_rank],
        );
        for p in 0..n_paths {
            states_p[..state_dim].copy_from_slice(&x0_f64);
            num_p[0] = 1.0;
            if let Some(prop) = &prop_f64 {
                curr.copy_from_slice(&x0_f64);
                let mut cursor = p * total_dim;
                for (k, &rank) in step_ranks.iter().enumerate() {
                    z_buf[..rank].copy_from_slice(&draws[cursor..cursor + rank]);
                    cursor += rank;
                    prop.step(k).advance(&curr, &z_buf[..rank], &mut next);
                    states_p[(k + 1) * state_dim..(k + 2) * state_dim].copy_from_slice(&next);
                    num_p[k + 1] =
                        cam_f64.ir[0].numeraire(&curves_f64[0], sim_grid[k + 1], next[z0_idx]);
                    std::mem::swap(&mut curr, &mut next);
                }
            }
            let reset_state =
                |ccy, ts| lookup_ir_reset_state(&sim_grid, &states_p, state_dim, &cam_f64, ccy, ts);
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(&exp_to_sim).enumerate() {
                n0_all[m * n_paths + p] = num_p[sim_k];
                let st = &states_p[sim_k * state_dim..(sim_k + 1) * state_dim];
                let mut v = 0.0;
                for tr in trades {
                    v += eval_trade_at(&cam_f64, &curves_f64, tr, t_m, st, reset_state);
                }
                v_all[m * n_paths + p] = v;
            }
        }
    }

    // Cross-sectional valuation + exact scalar path-step adjoint weights (alpha, beta).
    let inv_np = 1.0 / n_paths as f64;
    let (mut discounted_epe, mut discounted_ene, mut dynamic_im_profile) = (
        Vec::with_capacity(nt),
        Vec::with_capacity(nt),
        Vec::with_capacity(nt),
    );
    let (mut alpha_cva, mut beta_cva) = (vec![0.0; nt * n_paths], vec![0.0; nt * n_paths]);
    let (mut alpha_tot, mut beta_tot) = (vec![0.0; nt * n_paths], vec![0.0; nt * n_paths]);
    let (mut d_df0_tot, mut d_sc_cva, mut d_sb_cva, mut d_sc_tot, mut d_sb_tot) = (
        vec![0.0; nt],
        vec![0.0; nt],
        vec![0.0; nt],
        vec![0.0; nt],
        vec![0.0; nt],
    );
    let (mut d_borrow_tot, mut d_lend_tot, mut d_im_tot) = (0.0, 0.0, 0.0);
    let (mut cva, mut dva, mut fca, mut fba, mut mva) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sc_prev, mut sb_prev, mut prev_t) = (1.0, 1.0, 0.0);
    let mut dv_buf = vec![0.0; n_paths];

    for (m, &t_m) in exposure_times.iter().enumerate() {
        let dt = t_m - prev_t;
        let (mut sum_pos, mut sum_neg, mut sum_dv) = (0.0, 0.0, 0.0);
        for p in 0..n_paths {
            let v = v_all[m * n_paths + p];
            let v_prev = if m == 0 {
                t0_mtm
            } else {
                v_all[(m - 1) * n_paths + p]
            };
            let n0 = n0_all[m * n_paths + p];
            let dv = v - v_prev;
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

        let (dim_m, mean_dv, sigma_dv, dim_scale) = if dt > 0.0 && config.mpor_years > 0.0 {
            let mean = sum_dv * inv_np;
            let var = dv_buf.iter().map(|&dv| (dv - mean).powi(2)).sum::<f64>() * inv_np;
            let sig = safe_pos_sqrt(var);
            let sc = Q_99 * (config.mpor_years / dt).sqrt();
            (sc * sig, mean, sig, sc)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        dynamic_im_profile.push(dim_m);

        let sc_curr = market.cpty_hazard.survival_probability(t_m);
        let sb_curr = market.own_hazard.survival_probability(t_m);
        if dt > 0.0 {
            let df0 = curves_f64[0].discount_factor(t_m);
            let w_cva = market.lgd_counterparty * sb_prev * (sc_prev - sc_curr);
            let w_dva = market.lgd_own * sc_prev * (sb_prev - sb_curr);
            let w_fca = market.funding_borrow_spread * sc_curr * sb_curr * dt;
            let w_fba = market.funding_lend_spread * sc_curr * sb_curr * dt;
            let w_mva = market.im_funding_spread * df0 * sc_curr * sb_curr * dt;
            cva += w_cva * epe_m;
            dva += w_dva * ene_m;
            fca += w_fca * epe_m;
            fba += w_fba * ene_m;
            mva += w_mva * dim_m;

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
                + market.im_funding_spread * dim_m * df0 * sb_curr * dt;
            d_sb_tot[m] += market.lgd_own * sc_prev * ene_m
                + market.funding_borrow_spread * sc_curr * dt * epe_m
                - market.funding_lend_spread * sc_curr * dt * ene_m
                + market.im_funding_spread * dim_m * df0 * sc_curr * dt;
            d_df0_tot[m] += market.im_funding_spread * dim_m * sc_curr * sb_curr * dt;
            d_borrow_tot += sc_curr * sb_curr * dt * epe_m;
            d_lend_tot -= sc_curr * sb_curr * dt * ene_m;
            d_im_tot += dim_m * df0 * sc_curr * sb_curr * dt;

            let (w_tot_pos, w_tot_neg) = (w_cva + w_fca, -w_dva - w_fba);
            let mva_coeff = if sigma_dv > 0.0 {
                w_mva * dim_scale * inv_np / sigma_dv
            } else {
                0.0
            };
            let mean_mva_g = if mva_coeff != 0.0 {
                dv_buf
                    .iter()
                    .map(|&dv| mva_coeff * (dv - mean_dv))
                    .sum::<f64>()
                    * inv_np
            } else {
                0.0
            };
            for p in 0..n_paths {
                let (v, n0) = (v_all[m * n_paths + p], n0_all[m * n_paths + p]);
                let inv_n0 = inv_np / n0;
                let (exp, d_exp_dv) = match market.csa_threshold {
                    Some(h) if v > h => (h, 0.0),
                    Some(h) if v < -h => (-h, 0.0),
                    _ => (v, 1.0),
                };
                if exp > 0.0 {
                    alpha_cva[m * n_paths + p] += w_cva * d_exp_dv * inv_n0;
                    beta_cva[m * n_paths + p] -= w_cva * (exp / n0) * inv_n0;
                    alpha_tot[m * n_paths + p] += w_tot_pos * d_exp_dv * inv_n0;
                    beta_tot[m * n_paths + p] -= w_tot_pos * (exp / n0) * inv_n0;
                } else if exp < 0.0 {
                    alpha_tot[m * n_paths + p] -= w_tot_neg * d_exp_dv * inv_n0;
                    beta_tot[m * n_paths + p] += w_tot_neg * (exp / n0) * inv_n0;
                }
                if mva_coeff != 0.0 {
                    let g = mva_coeff * (dv_buf[p] - mean_dv) - mean_mva_g;
                    alpha_tot[m * n_paths + p] += g;
                    if m > 0 {
                        alpha_tot[(m - 1) * n_paths + p] -= g;
                    }
                }
            }
        }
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

    // Fold pre-exercise Bermudan continuation adjoints into exercise payoff weights via Pi_m.
    let (mut omega_cva, mut omega_tot, mut omega_t0) = (
        Vec::with_capacity(berm_policies.len()),
        Vec::with_capacity(berm_policies.len()),
        Vec::with_capacity(berm_policies.len()),
    );
    for pol in &berm_policies {
        let n_ex = pol.ex_times.len();
        let (mut wc, mut wt, mut w0) = (
            vec![0.0; n_ex * n_paths],
            vec![0.0; n_ex * n_paths],
            vec![0.0; n_ex * n_paths],
        );
        for (p, &tau) in pol.tau_star.iter().enumerate() {
            if let Some(j_star) = tau {
                w0[j_star * n_paths + p] = inv_np;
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

    Ok(CgXvaPass1State {
        curves_f64,
        cam_f64,
        sim_grid,
        exp_to_sim,
        prop_f64,
        step_ranks,
        total_dim,
        max_rank,
        draws,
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
        beta_tot,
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
    TapeScope::rollback_on_err(|| {
        let pass1 = run_cg_xva_pass1(config, market, trades, exposure_times, pullback)?;
        let (n_sim, n_paths, nt) = (pass1.sim_grid.len(), config.n_paths, exposure_times.len());
        let (state_dim, z0_idx) = (pass1.cam_f64.state_dim(), pass1.cam_f64.ir_state_idx(0));
        let CgXvaPass1State {
            sim_grid,
            exp_to_sim,
            step_ranks,
            total_dim,
            max_rank,
            draws,
            berm_policies,
            valuation,
            alpha_cva,
            beta_cva,
            alpha_tot,
            beta_tot,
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
            ..
        } = pass1;

        // Pass 2 (TapeVar): prefix + set_mark() + 1-path streaming + rewind_to_mark() + mark-to-start.
        let guard = TapeScope::guard();
        let pass2 = (|| -> Result<_, CamAmcCubeError> {
            let handles = register_tape_inputs(market);
            let tv_market = build_tv_market(market, &handles);
            let (curves_tv, cam_tv) = build_curves_and_cam(&tv_market)?;
            let refs_tv: Vec<&dyn YieldTermStructure<TapeVar<f64>>> = curves_tv
                .iter()
                .map(|c| c as &dyn YieldTermStructure<TapeVar<f64>>)
                .collect();
            let prop_tv = (sim_grid.len() >= 2)
                .then(|| CrossAssetStepPropagator::new(&cam_tv, &refs_tv, &sim_grid))
                .transpose()?;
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
            for tr in trades {
                t0_analyt_tv += eval_trade_at(&cam_tv, &curves_tv, tr, 0.0, &x0_tv, |_, _| {
                    Some(TapeVar::zero())
                });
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
            let (mut curr_tv, mut next_tv, mut z_tv) = (
                vec![TapeVar::zero(); state_dim],
                vec![TapeVar::zero(); state_dim],
                vec![TapeVar::zero(); max_rank],
            );
            let (mut v_path, mut n0_path) = (vec![TapeVar::zero(); nt], vec![TapeVar::one(); nt]);
            let (mut seeds_cva, mut seeds_tot, mut seeds_t0) = (Vec::new(), Vec::new(), Vec::new());

            for p in 0..n_paths {
                states_p[..state_dim].copy_from_slice(&x0_tv);
                num_p[0] = TapeVar::one();
                if let Some(prop) = &prop_tv {
                    curr_tv.copy_from_slice(&x0_tv);
                    let mut cursor = p * total_dim;
                    for (k, &rank) in step_ranks.iter().enumerate() {
                        for r in 0..rank {
                            z_tv[r] = TapeVar::from_f64(draws[cursor + r]);
                        }
                        cursor += rank;
                        prop.step(k).advance(&curr_tv, &z_tv[..rank], &mut next_tv);
                        states_p[(k + 1) * state_dim..(k + 2) * state_dim]
                            .copy_from_slice(&next_tv);
                        num_p[k + 1] =
                            cam_tv.ir[0].numeraire(&curves_tv[0], sim_grid[k + 1], next_tv[z0_idx]);
                        std::mem::swap(&mut curr_tv, &mut next_tv);
                    }
                }
                let reset_state = |ccy, ts| {
                    lookup_ir_reset_state(&sim_grid, &states_p, state_dim, &cam_tv, ccy, ts)
                };
                for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(&exp_to_sim).enumerate() {
                    n0_path[m] = num_p[sim_k];
                    let st = &states_p[sim_k * state_dim..(sim_k + 1) * state_dim];
                    let mut v = TapeVar::zero();
                    for tr in trades {
                        v += eval_trade_at(&cam_tv, &curves_tv, tr, t_m, st, reset_state);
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
                            }
                        }
                    }
                    v_path[m] = v;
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
                        &n0_path,
                        Some(&alpha_cva),
                        Some(&beta_cva),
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
                        &n0_path,
                        Some(&alpha_tot),
                        Some(&beta_tot),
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
                            &n0_path,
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
            add_p(&mut padj_tot, handles.funding_borrow_spread, d_borrow_tot);
            add_p(&mut padj_tot, handles.funding_lend_spread, d_lend_tot);
            add_p(&mut padj_tot, handles.im_funding_spread, d_im_tot);
            add_p(&mut padj_t0, t0_analyt_tv, 1.0);

            TapeScope::with_active(|tape| {
                tape.propagate_mark_to_start(&mut padj_cva);
                tape.propagate_mark_to_start(&mut padj_tot);
                tape.propagate_mark_to_start(&mut padj_t0);
            });

            Ok((
                extract_gradient_bundle_from_adjoints(&padj_cva, &handles)?,
                extract_gradient_bundle_from_adjoints(&padj_tot, &handles)?,
                extract_gradient_bundle_from_adjoints(&padj_t0, &handles)?,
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

        let mut report = CgXvaCheckpointedSensitivityReport {
            valuation,
            cva_gradients,
            total_xva_gradients,
            t0_mtm_gradients,
            par_quote_sensitivities: None,
            prefix_tape_nodes,
            peak_tape_nodes,
        };
        if let Some(pb) = pullback {
            report.par_quote_sensitivities = Some(report.try_pullback_to_par_quotes(market, pb)?);
        }
        Ok(report)
    })
}
