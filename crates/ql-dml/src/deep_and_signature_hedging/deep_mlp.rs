//! Semi-recurrent Deep Hedging MLP policy architecture via 8-lane `ArenaTape<F64x8>`.

use super::{
    DeepHedgingError, FrictionConfig, HedgingEvaluationReport, HedgingPathBatch, HedgingPayoff,
    IndifferenceBaselineMode, LelandBenchmarkReport, OceRiskMeasure, ProportionalCostBasis,
    compute_leland_benchmark, dim_err, evaluate_bsm_delta_hedge_benchmark_with_baseline,
    evaluate_hedging_strategy, evaluate_oce_risk_and_weights, invalid, smooth_abs_val_d1_d2,
    solve_optimal_smooth_cvar_w,
};
use core::simd::Simd;
use core::simd::prelude::SimdFloat;
use ql_ad::{F64x8, SimdTapeScope, TapeVar8};
use ql_math::{PhiloxRng, ProjectedLbfgsConfig, minimize_lbfgsb};

/// Hidden-layer activation for [`DeepHedgingMlp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum MlpActivation {
    #[default]
    Tanh,
    /// Overflow-safe SiLU $x \cdot \frac{1}{2}(1 + \tanh(x / 2))$.
    Silu,
}

/// Training optimizer for [`DeepHedgingMlpEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum DeepHedgingOptimizer {
    Adam {
        learning_rate: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        epochs: usize,
        grad_clip: f64,
    },
    Lbfgs {
        max_iterations: usize,
        memory: usize,
        grad_tol: f64,
    },
    AdamThenLbfgs {
        adam_epochs: usize,
        learning_rate: f64,
        lbfgs_max_iterations: usize,
        lbfgs_memory: usize,
        grad_tol: f64,
    },
}

impl Default for DeepHedgingOptimizer {
    fn default() -> Self {
        Self::AdamThenLbfgs {
            adam_epochs: 35,
            learning_rate: 1.5e-2,
            lbfgs_max_iterations: 80,
            lbfgs_memory: 12,
            grad_tol: 1e-6,
        }
    }
}

/// Configuration for [`DeepHedgingMlpEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct DeepHedgingMlpConfig {
    pub hidden_dims: Vec<usize>,
    pub activation: MlpActivation,
    /// If `true`, residual trade increments $\tilde{\delta}_k = \delta_{k-1} + f_\theta(\dots, \delta_{k-1})$.
    pub residual_trade_mode: bool,
    pub risk_measure: OceRiskMeasure,
    pub friction: FrictionConfig,
    pub baseline_mode: IndifferenceBaselineMode,
    pub weight_decay: f64,
    pub optimizer: DeepHedgingOptimizer,
    pub reference_strike: Option<f64>,
    pub seed: u64,
}

impl DeepHedgingMlpConfig {
    pub fn default_for_assets(
        asset_dim: usize,
        risk_measure: OceRiskMeasure,
        friction: FrictionConfig,
    ) -> Self {
        let width = (16 * asset_dim.max(1)).min(64);
        Self {
            hidden_dims: vec![width, width],
            activation: MlpActivation::Tanh,
            residual_trade_mode: true,
            risk_measure,
            friction,
            baseline_mode: IndifferenceBaselineMode::ZeroHedge,
            weight_decay: 1e-5,
            optimizer: DeepHedgingOptimizer::default(),
            reference_strike: None,
            seed: 42,
        }
    }

    pub fn validate(&self, asset_dim: usize) -> Result<(), DeepHedgingError> {
        self.risk_measure.validate()?;
        self.friction.validate(asset_dim)?;
        if self.hidden_dims.is_empty() || self.hidden_dims.contains(&0) {
            return Err(invalid(
                "hidden_dims must be non-empty with all widths >= 1",
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(invalid("weight_decay must be finite and >= 0"));
        }
        if let Some(k) = self.reference_strike
            && (!k.is_finite() || k <= 0.0)
        {
            return Err(invalid("reference_strike must be finite and > 0"));
        }
        match self.optimizer {
            DeepHedgingOptimizer::Adam {
                learning_rate,
                beta1,
                beta2,
                eps,
                epochs,
                grad_clip,
            } if !learning_rate.is_finite()
                || learning_rate <= 0.0
                || !(0.0..1.0).contains(&beta1)
                || !(0.0..1.0).contains(&beta2)
                || !eps.is_finite()
                || eps <= 0.0
                || epochs == 0
                || !grad_clip.is_finite()
                || grad_clip <= 0.0 =>
            {
                return Err(invalid("invalid Adam hyperparameters"));
            }
            DeepHedgingOptimizer::Lbfgs {
                max_iterations,
                memory,
                grad_tol,
            } if max_iterations == 0 || memory == 0 || !grad_tol.is_finite() || grad_tol <= 0.0 => {
                return Err(invalid("invalid L-BFGS hyperparameters"));
            }
            DeepHedgingOptimizer::AdamThenLbfgs {
                adam_epochs,
                learning_rate,
                lbfgs_max_iterations,
                lbfgs_memory,
                grad_tol,
            } if adam_epochs == 0
                || !learning_rate.is_finite()
                || learning_rate <= 0.0
                || lbfgs_max_iterations == 0
                || lbfgs_memory == 0
                || !grad_tol.is_finite()
                || grad_tol <= 0.0 =>
            {
                return Err(invalid("invalid AdamThenLbfgs hyperparameters"));
            }
            _ => {}
        }
        Ok(())
    }
}

#[inline]
fn apply_act_f64(x: f64, act: MlpActivation) -> f64 {
    match act {
        MlpActivation::Tanh => x.tanh(),
        MlpActivation::Silu => x * 0.5 * (1.0 + (0.5 * x).tanh()),
    }
}

#[inline]
fn apply_act_simd8(x: TapeVar8, act: MlpActivation) -> TapeVar8 {
    match act {
        MlpActivation::Tanh => x.tanh(),
        MlpActivation::Silu => x * ((x * 0.5).tanh() + 1.0) * 0.5,
    }
}

#[inline]
fn smooth_abs_simd8(u: TapeVar8, eps: f64) -> TapeVar8 {
    let eps_v = F64x8::splat(eps);
    let scale = u.val().abs().simd_max(eps_v);
    let us = u / scale;
    let es = eps_v / scale;
    let rs = (us * us + es * es).sqrt();
    u * (us / (rs + es))
}

/// Semi-recurrent Deep Hedging MLP $(t_k/T, \ln(S_{t_k}/S_0), \ln(S_{t_k}/K_{\text{ref}}), \delta_{k-1}) \mapsto \delta_k$.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepHedgingMlp {
    pub asset_dim: usize,
    pub layer_dims: Vec<usize>,
    pub params: Vec<f64>,
    pub oce_shift_w: f64,
    pub spot_anchor: Vec<f64>,
    pub reference_strikes: Vec<f64>,
    pub activation: MlpActivation,
    pub residual_trade_mode: bool,
    pub position_limits: Option<Vec<f64>>,
}

impl DeepHedgingMlp {
    #[allow(clippy::too_many_arguments)]
    pub fn new_initialized(
        asset_dim: usize,
        hidden_dims: &[usize],
        spot_anchor: Vec<f64>,
        reference_strikes: Vec<f64>,
        activation: MlpActivation,
        residual_trade_mode: bool,
        position_limits: Option<Vec<f64>>,
        seed: u64,
    ) -> Result<Self, DeepHedgingError> {
        if asset_dim == 0
            || hidden_dims.is_empty()
            || hidden_dims.contains(&0)
            || spot_anchor.len() != asset_dim
            || reference_strikes.len() != asset_dim
            || spot_anchor.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || reference_strikes
                .iter()
                .any(|&k| !k.is_finite() || k <= 0.0)
        {
            return Err(invalid(
                "invalid DeepHedgingMlp initialization dimensions or anchors",
            ));
        }
        if let Some(lims) = &position_limits {
            if lims.len() != asset_dim {
                return Err(dim_err(
                    asset_dim,
                    lims.len(),
                    "DeepHedgingMlp::position_limits",
                ));
            }
            if lims.iter().any(|&b| !b.is_finite() || b <= 0.0) {
                return Err(invalid(
                    "DeepHedgingMlp position_limits must be finite and > 0",
                ));
            }
        }
        let mut layer_dims = Vec::with_capacity(hidden_dims.len() + 2);
        layer_dims.push(1 + 3 * asset_dim);
        layer_dims.extend_from_slice(hidden_dims);
        layer_dims.push(asset_dim);

        let rng = PhiloxRng::new(seed);
        let mut params = Vec::new();
        let n_layers = layer_dims.len() - 1;
        let mut draw_ctr = 0u64;
        for l in 0..n_layers {
            let (fi, fo) = (layer_dims[l], layer_dims[l + 1]);
            let scale = if l + 1 == n_layers {
                0.05 / (fi as f64).sqrt()
            } else {
                (2.0 / ((fi + fo) as f64)).sqrt()
            };
            let n_w = fo * fi;
            let mut idx = 0usize;
            while idx < n_w {
                for &g in &rng.normal4(draw_ctr, l as u32) {
                    if idx < n_w {
                        params.push(g * scale);
                        idx += 1;
                    }
                }
                draw_ctr += 1;
            }
            params.extend(std::iter::repeat_n(0.0, fo));
        }
        Ok(Self {
            asset_dim,
            layer_dims,
            params,
            oce_shift_w: 0.0,
            spot_anchor,
            reference_strikes,
            activation,
            residual_trade_mode,
            position_limits,
        })
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    pub fn forward_step_with_params(
        &self,
        params: &[f64],
        tau: f64,
        spots_k: &[f64],
        prev_delta: &[f64],
    ) -> Result<Vec<f64>, DeepHedgingError> {
        let d = self.asset_dim;
        if params.len() != self.params.len() {
            return Err(dim_err(self.params.len(), params.len(), "MLP params"));
        }
        if !tau.is_finite() || params.iter().any(|p| !p.is_finite()) {
            return Err(DeepHedgingError::NonFinite("MLP step tau or params"));
        }
        if spots_k.len() != d || prev_delta.len() != d {
            return Err(dim_err(d, spots_k.len(), "MLP step state"));
        }
        let mut h = Vec::with_capacity(1 + 3 * d);
        h.push(tau);
        for i in 0..d {
            if !spots_k[i].is_finite() || spots_k[i] <= 0.0 || !prev_delta[i].is_finite() {
                return Err(invalid("spots_k must be finite > 0 and prev_delta finite"));
            }
            h.push((spots_k[i] / self.spot_anchor[i]).ln());
            h.push((spots_k[i] / self.reference_strikes[i]).ln());
            h.push(prev_delta[i]);
        }
        let n_layers = self.layer_dims.len() - 1;
        let mut cur = 0usize;
        for l in 0..n_layers {
            let (fi, fo) = (self.layer_dims[l], self.layer_dims[l + 1]);
            let (w_off, b_off) = (cur, cur + fo * fi);
            cur = b_off + fo;
            let last = l + 1 == n_layers;
            let mut next = Vec::with_capacity(fo);
            for r in 0..fo {
                let mut acc = params[b_off + r];
                for c in 0..fi {
                    acc += params[w_off + r * fi + c] * h[c];
                }
                next.push(if last {
                    acc
                } else {
                    apply_act_f64(acc, self.activation)
                });
            }
            h = next;
        }
        for i in 0..d {
            let raw = if self.residual_trade_mode {
                prev_delta[i] + h[i]
            } else {
                h[i]
            };
            h[i] = match &self.position_limits {
                Some(lims) => lims[i] * (raw / lims[i]).tanh(),
                None => raw,
            };
        }
        Ok(h)
    }

    pub fn forward_step(
        &self,
        tau: f64,
        spots_k: &[f64],
        prev_delta: &[f64],
    ) -> Result<Vec<f64>, DeepHedgingError> {
        self.forward_step_with_params(&self.params, tau, spots_k, prev_delta)
    }

    pub fn predict_path_hedges(
        &self,
        times: &[f64],
        path_spots: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
        if times.len() < 2 || path_spots.len() != times.len() {
            return Err(invalid(
                "times and path_spots must have matching length >= 2",
            ));
        }
        let m = times.len() - 1;
        let (t0, span) = (times[0], (times[m] - times[0]).max(1e-12));
        let mut prev = vec![0.0_f64; self.asset_dim];
        let mut hedges = Vec::with_capacity(m);
        for k in 0..m {
            let dk = self.forward_step((times[k] - t0) / span, &path_spots[k], &prev)?;
            prev.copy_from_slice(&dk);
            hedges.push(dk);
        }
        Ok(hedges)
    }

    /// Fallible 8-lane SIMD forward rollout over 8 paths on the **active** `SimdTapeScope`,
    /// returning the 8-lane terminal discounted hedging loss $L_T \in \text{TapeVar8}$.
    /// Wrapped in [`SimdTapeScope::rollback_on_err`] for zero leaked SIMD tape ops on error.
    #[allow(clippy::too_many_arguments)]
    pub fn try_forward_simd8_chunk(
        &self,
        param_vars: &[TapeVar8],
        norm_times: &[f64],
        dfs: &[f64],
        spots_chunk: &[&[Vec<f64>]; 8],
        ds_chunk: &[&[Vec<f64>]; 8],
        disc_payoffs_chunk: [f64; 8],
        friction: &FrictionConfig,
    ) -> Result<TapeVar8, DeepHedgingError> {
        SimdTapeScope::rollback_on_err(|| {
            let d = self.asset_dim;
            friction.validate(d)?;
            if param_vars.len() != self.params.len() {
                return Err(dim_err(
                    self.params.len(),
                    param_vars.len(),
                    "try_forward_simd8_chunk param_vars",
                ));
            }
            if param_vars.iter().any(|p| !p.all_lanes_finite()) {
                return Err(DeepHedgingError::NonFinite("TapeVar8 MLP parameters"));
            }
            if norm_times.len() < 2 || dfs.len() != norm_times.len() {
                return Err(invalid("norm_times and dfs must have matching length >= 2"));
            }
            if norm_times.iter().any(|t| !t.is_finite())
                || dfs.iter().any(|&df| !df.is_finite() || df < 0.0)
            {
                return Err(DeepHedgingError::NonFinite("norm_times or dfs"));
            }
            let m = norm_times.len() - 1;
            if disc_payoffs_chunk.iter().any(|v| !v.is_finite()) {
                return Err(DeepHedgingError::NonFinite("disc_payoffs_chunk"));
            }
            for lane in 0..8 {
                if spots_chunk[lane].len() != m + 1 || ds_chunk[lane].len() != m {
                    return Err(dim_err(m, ds_chunk[lane].len(), "SIMD8 chunk steps"));
                }
            }

            let n_layers = self.layer_dims.len() - 1;
            let (has_quad, eps) = (friction.has_quadratic(), friction.smoothing_eps);
            let mut loss = TapeVar8::from_array(disc_payoffs_chunk);
            let mut prev_delta = vec![TapeVar8::zero(); d];
            let mut h_in = Vec::with_capacity(1 + 3 * d);

            for k in 0..=m {
                if k == m && !friction.terminal_liquidation {
                    continue;
                }
                let mut s_k_lanes = Vec::with_capacity(d);
                let mut ds_k_lanes = Vec::with_capacity(d);
                if k < m {
                    h_in.clear();
                    h_in.push(TapeVar8::from_f64(norm_times[k]));
                }
                for i in 0..d {
                    let (mut s_arr, mut ds_arr, mut lr_arr, mut mn_arr) =
                        ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
                    for lane in 0..8 {
                        if spots_chunk[lane][k].len() != d
                            || (k < m && ds_chunk[lane][k].len() != d)
                        {
                            return Err(dim_err(
                                d,
                                spots_chunk[lane][k].len(),
                                "SIMD8 chunk asset_dim",
                            ));
                        }
                        let sv = spots_chunk[lane][k][i];
                        if !sv.is_finite() || sv <= 0.0 {
                            return Err(DeepHedgingError::NonFinite("SIMD8 chunk spot"));
                        }
                        s_arr[lane] = sv;
                        if k < m {
                            let dsv = ds_chunk[lane][k][i];
                            if !dsv.is_finite() {
                                return Err(DeepHedgingError::NonFinite("SIMD8 chunk ds"));
                            }
                            ds_arr[lane] = dsv;
                            lr_arr[lane] = (sv / self.spot_anchor[i]).ln();
                            mn_arr[lane] = (sv / self.reference_strikes[i]).ln();
                        }
                    }
                    s_k_lanes.push(F64x8::from_array(s_arr));
                    if k < m {
                        ds_k_lanes.push(F64x8::from_array(ds_arr));
                        h_in.push(TapeVar8::from_array(lr_arr));
                        h_in.push(TapeVar8::from_array(mn_arr));
                        h_in.push(prev_delta[i]);
                    }
                }

                let delta_k: Vec<TapeVar8> = if k < m {
                    let mut h_curr = h_in.clone();
                    let mut cur = 0usize;
                    for l in 0..n_layers {
                        let (fi, fo) = (self.layer_dims[l], self.layer_dims[l + 1]);
                        let (w_off, b_off) = (cur, cur + fo * fi);
                        cur = b_off + fo;
                        let last = l + 1 == n_layers;
                        let mut next = Vec::with_capacity(fo);
                        for r in 0..fo {
                            let mut acc = param_vars[b_off + r];
                            for c in 0..fi {
                                acc += param_vars[w_off + r * fi + c] * h_curr[c];
                            }
                            next.push(if last {
                                acc
                            } else {
                                apply_act_simd8(acc, self.activation)
                            });
                        }
                        h_curr = next;
                    }
                    (0..d)
                        .map(|i| {
                            let raw = if self.residual_trade_mode {
                                prev_delta[i] + h_curr[i]
                            } else {
                                h_curr[i]
                            };
                            match &self.position_limits {
                                Some(lims) => (raw / lims[i]).tanh() * lims[i],
                                None => raw,
                            }
                        })
                        .collect()
                } else {
                    vec![TapeVar8::zero(); d]
                };

                let df_k = dfs[k];
                let mut trade_k = Vec::with_capacity(d);
                for i in 0..d {
                    if k < m {
                        loss -= delta_k[i] * ds_k_lanes[i];
                    }
                    let du = delta_k[i] - prev_delta[i];
                    let c_base = friction.proportional_costs[i];
                    if c_base > 0.0 {
                        let c_vec = match friction.cost_basis {
                            ProportionalCostBasis::Notional => {
                                s_k_lanes[i] * Simd::splat(df_k * c_base)
                            }
                            ProportionalCostBasis::PerShare => Simd::splat(df_k * c_base),
                        };
                        loss += smooth_abs_simd8(du, eps) * c_vec;
                    }
                    trade_k.push(du);
                }
                if has_quad {
                    for i in 0..d {
                        for j in 0..d {
                            let qij = 0.5 * df_k * friction.quadratic_impact[i][j];
                            if qij != 0.0 {
                                loss += trade_k[i] * trade_k[j] * qij;
                            }
                        }
                    }
                }
                if k < m {
                    prev_delta = delta_k;
                }
            }

            if !loss.all_lanes_finite() {
                return Err(DeepHedgingError::NonFinite("SIMD8 chunk terminal loss"));
            }
            Ok(loss)
        })
    }

    pub fn evaluate(
        &self,
        eval_paths: &HedgingPathBatch,
        payoffs: &[f64],
        friction: &FrictionConfig,
        risk_measure: OceRiskMeasure,
        baseline_risk: f64,
    ) -> Result<HedgingEvaluationReport, DeepHedgingError> {
        let (n_paths, _, d) = eval_paths.validate()?;
        if d != self.asset_dim {
            return Err(dim_err(
                self.asset_dim,
                d,
                "DeepHedgingMlp::evaluate asset_dim",
            ));
        }
        let mut hedges = Vec::with_capacity(n_paths);
        for p in 0..n_paths {
            hedges.push(self.predict_path_hedges(&eval_paths.times, &eval_paths.spots[p])?);
        }
        evaluate_hedging_strategy(
            eval_paths,
            payoffs,
            &hedges,
            friction,
            risk_measure,
            baseline_risk,
        )
    }
}

/// Full training & out-of-sample report for [`DeepHedgingMlpEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct DeepHedgingMlpReport {
    pub model: DeepHedgingMlp,
    pub train_objective: f64,
    pub train_loss_history: Vec<f64>,
    pub evaluation: HedgingEvaluationReport,
    pub bsm_delta_benchmark: Option<HedgingEvaluationReport>,
    pub leland_benchmark: Option<LelandBenchmarkReport>,
}

struct MlpTrainingContext<'a> {
    template: &'a DeepHedgingMlp,
    batch: &'a HedgingPathBatch,
    norm_times: Vec<f64>,
    dfs: Vec<f64>,
    ds: Vec<Vec<Vec<f64>>>,
    disc_payoffs: Vec<f64>,
    config: &'a DeepHedgingMlpConfig,
}

impl<'a> MlpTrainingContext<'a> {
    fn new(
        template: &'a DeepHedgingMlp,
        batch: &'a HedgingPathBatch,
        payoffs: &[f64],
        config: &'a DeepHedgingMlpConfig,
    ) -> Result<Self, DeepHedgingError> {
        let (n_paths, m, _) = batch.validate()?;
        if payoffs.len() != n_paths {
            return Err(dim_err(
                n_paths,
                payoffs.len(),
                "MlpTrainingContext payoffs",
            ));
        }
        if payoffs.iter().any(|z| !z.is_finite()) {
            return Err(DeepHedgingError::NonFinite("payoffs"));
        }
        let (t0, span) = (batch.times[0], (batch.times[m] - batch.times[0]).max(1e-12));
        let norm_times = batch.times.iter().map(|&t| (t - t0) / span).collect();
        let (dfs, ds) = batch.discounted_increments_and_dfs();
        let disc_payoffs: Vec<f64> = payoffs.iter().map(|&z| dfs[m] * z).collect();
        if disc_payoffs.iter().any(|z| !z.is_finite()) {
            return Err(DeepHedgingError::NonFinite("payoffs"));
        }
        Ok(Self {
            template,
            batch,
            norm_times,
            dfs,
            ds,
            disc_payoffs,
            config,
        })
    }

    #[inline]
    fn has_cvar_w(&self) -> bool {
        matches!(self.config.risk_measure, OceRiskMeasure::SmoothCvar { .. })
    }

    fn eval_primal_losses(&self, params: &[f64]) -> Result<Vec<f64>, DeepHedgingError> {
        let (n_paths, m, d) = (
            self.batch.spots.len(),
            self.batch.times.len() - 1,
            self.template.asset_dim,
        );
        let fric = &self.config.friction;
        let (has_quad, eps) = (fric.has_quadratic(), fric.smoothing_eps);
        let mut losses = Vec::with_capacity(n_paths);
        let (mut prev, mut trade) = (vec![0.0_f64; d], vec![0.0_f64; d]);

        for p in 0..n_paths {
            prev.fill(0.0);
            let mut loss_p = self.disc_payoffs[p];
            for k in 0..=m {
                if k == m && !fric.terminal_liquidation {
                    continue;
                }
                let dk = if k < m {
                    self.template.forward_step_with_params(
                        params,
                        self.norm_times[k],
                        &self.batch.spots[p][k],
                        &prev,
                    )?
                } else {
                    vec![0.0; d]
                };
                for i in 0..d {
                    if k < m {
                        loss_p -= dk[i] * self.ds[p][k][i];
                    }
                    let du = dk[i] - prev[i];
                    trade[i] = du;
                    let c_sc = fric.prop_scale(i, self.batch.spots[p][k][i], self.dfs[k]);
                    if c_sc > 0.0 {
                        loss_p += c_sc * smooth_abs_val_d1_d2(du, eps).0;
                    }
                    if k < m {
                        prev[i] = dk[i];
                    }
                }
                if has_quad {
                    let q_term: f64 = (0..d)
                        .map(|i| {
                            (0..d)
                                .map(|j| trade[i] * fric.quadratic_impact[i][j] * trade[j])
                                .sum::<f64>()
                        })
                        .sum();
                    loss_p += 0.5 * self.dfs[k] * q_term;
                }
            }
            if !loss_p.is_finite() {
                return Err(DeepHedgingError::NonFinite("MLP primal loss"));
            }
            losses.push(loss_p);
        }
        Ok(losses)
    }

    fn eval_objective_and_seeds(
        &self,
        x: &[f64],
    ) -> Result<(f64, Vec<f64>, f64), DeepHedgingError> {
        let p_dim = self.template.param_count();
        let params = &x[..p_dim];
        let fixed_w = self.has_cvar_w().then(|| x[p_dim]);
        let losses = self.eval_primal_losses(params)?;
        let (risk_val, _, path_seeds, d_obj_dw) =
            evaluate_oce_risk_and_weights(&losses, self.config.risk_measure, fixed_w)?;
        let wd = self.config.weight_decay;
        let total_obj = risk_val + 0.5 * wd * params.iter().map(|&v| v * v).sum::<f64>();
        if !total_obj.is_finite() {
            return Err(DeepHedgingError::NonFinite("MLP training objective"));
        }
        Ok((total_obj, path_seeds, d_obj_dw))
    }

    fn eval_objective_only(&self, x: &[f64]) -> Result<f64, DeepHedgingError> {
        Ok(self.eval_objective_and_seeds(x)?.0)
    }

    fn eval_obj_and_grad_simd8(&self, x: &[f64]) -> Result<(f64, Vec<f64>), DeepHedgingError> {
        let p_dim = self.template.param_count();
        let params = &x[..p_dim];
        let (total_obj, path_seeds, d_obj_dw) = self.eval_objective_and_seeds(x)?;
        let wd = self.config.weight_decay;

        let (n_paths, m) = (self.batch.spots.len(), self.batch.times.len() - 1);
        let _guard = SimdTapeScope::guard_with_capacity(
            p_dim + m * (3 * p_dim + 32 * self.template.asset_dim),
        );
        let param_vars: Vec<TapeVar8> = params
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect();
        SimdTapeScope::set_mark();

        for chunk_idx in 0..n_paths.div_ceil(8) {
            let base = chunk_idx * 8;
            let (mut lane_ids, mut pay_arr, mut seed_arr) = ([0usize; 8], [0.0; 8], [0.0; 8]);
            for lane in 0..8 {
                let p = base + lane;
                if p < n_paths {
                    lane_ids[lane] = p;
                    pay_arr[lane] = self.disc_payoffs[p];
                    seed_arr[lane] = path_seeds[p];
                } else {
                    lane_ids[lane] = n_paths - 1;
                    pay_arr[lane] = self.disc_payoffs[n_paths - 1];
                }
            }
            let spots_c: [&[Vec<f64>]; 8] =
                core::array::from_fn(|l| self.batch.spots[lane_ids[l]].as_slice());
            let ds_c: [&[Vec<f64>]; 8] = core::array::from_fn(|l| self.ds[lane_ids[l]].as_slice());
            let loss_var = self.template.try_forward_simd8_chunk(
                &param_vars,
                &self.norm_times,
                &self.dfs,
                &spots_c,
                &ds_c,
                pay_arr,
                &self.config.friction,
            )?;
            SimdTapeScope::try_propagate_to_mark_with_seed(loss_var, F64x8::from_array(seed_arr))
                .map_err(|e| DeepHedgingError::OptimizationFailed(e.to_string()))?;
            SimdTapeScope::rewind_to_mark();
        }
        SimdTapeScope::propagate_mark_to_start();

        let mut grad = Vec::with_capacity(p_dim + usize::from(self.has_cvar_w()));
        for (j, pv) in param_vars.iter().enumerate() {
            let gj = SimdTapeScope::reduce_lanes_to_f64(pv.idx) + wd * params[j];
            if !gj.is_finite() {
                return Err(DeepHedgingError::NonFinite("SIMD8 MLP gradient"));
            }
            grad.push(gj);
        }
        if self.has_cvar_w() {
            grad.push(d_obj_dw);
        }
        Ok((total_obj, grad))
    }
}

/// Semi-recurrent Deep Hedging MLP engine powered by 8-lane `ArenaTape<F64x8>`.
pub struct DeepHedgingMlpEngine;

impl DeepHedgingMlpEngine {
    pub fn evaluate_objective_and_gradient_simd8(
        model: &DeepHedgingMlp,
        batch: &HedgingPathBatch,
        payoffs: &[f64],
        config: &DeepHedgingMlpConfig,
    ) -> Result<(f64, Vec<f64>), DeepHedgingError> {
        let (_, _, d) = batch.validate()?;
        if model.asset_dim != d {
            return Err(dim_err(
                model.asset_dim,
                d,
                "evaluate_objective_and_gradient_simd8 asset_dim",
            ));
        }
        config.validate(d)?;
        let ctx = MlpTrainingContext::new(model, batch, payoffs, config)?;
        let mut x = model.params.clone();
        if ctx.has_cvar_w() {
            x.push(model.oce_shift_w);
        }
        ctx.eval_obj_and_grad_simd8(&x)
    }

    pub fn train_with_payoffs(
        train_paths: &HedgingPathBatch,
        payoffs: &[f64],
        config: &DeepHedgingMlpConfig,
    ) -> Result<(DeepHedgingMlp, Vec<f64>), DeepHedgingError> {
        let (_, _, d) = train_paths.validate()?;
        config.validate(d)?;
        let spot_anchor = train_paths.spots[0][0].clone();
        let ref_strikes = match config.reference_strike {
            Some(k) => vec![k; d],
            None => spot_anchor.clone(),
        };
        let mut model = DeepHedgingMlp::new_initialized(
            d,
            &config.hidden_dims,
            spot_anchor,
            ref_strikes,
            config.activation,
            config.residual_trade_mode,
            config.friction.position_limits.clone(),
            config.seed,
        )?;
        let ctx = MlpTrainingContext::new(&model, train_paths, payoffs, config)?;
        let mut x = model.params.clone();
        if let OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta,
        } = config.risk_measure
        {
            let init_l = ctx.eval_primal_losses(&model.params)?;
            x.push(solve_optimal_smooth_cvar_w(&init_l, alpha, smoothing_eta));
        }
        let dim = x.len();
        let mut hist = Vec::new();

        let run_adam = |xv: &mut Vec<f64>,
                        lr: f64,
                        b1: f64,
                        b2: f64,
                        eps: f64,
                        epochs: usize,
                        clip: f64,
                        h: &mut Vec<f64>|
         -> Result<(), DeepHedgingError> {
            let (mut mv, mut vv, mut best_obj, mut best_x) =
                (vec![0.0; dim], vec![0.0; dim], f64::INFINITY, xv.clone());
            let (mut b1p, mut b2p) = (1.0_f64, 1.0_f64);
            for ep in 0..epochs {
                let (obj, mut g) = ctx.eval_obj_and_grad_simd8(xv)?;
                h.push(obj);
                if obj.is_finite() && obj < best_obj {
                    best_obj = obj;
                    best_x.copy_from_slice(xv);
                }
                let gn = g.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if gn > clip && gn > 0.0 {
                    let sc = clip / gn;
                    for v in &mut g {
                        *v *= sc;
                    }
                }
                b1p *= b1;
                b2p *= b2;
                let lr_t = lr
                    * (0.1
                        + 0.45
                            * (1.0 + (std::f64::consts::PI * (ep as f64) / (epochs as f64)).cos()));
                for j in 0..dim {
                    mv[j] = b1 * mv[j] + (1.0 - b1) * g[j];
                    vv[j] = b2 * vv[j] + (1.0 - b2) * g[j] * g[j];
                    xv[j] -= lr_t * (mv[j] / (1.0 - b1p)) / ((vv[j] / (1.0 - b2p)).sqrt() + eps);
                }
            }
            let end_obj = ctx.eval_objective_only(xv)?;
            if best_obj < end_obj {
                xv.copy_from_slice(&best_x);
                h.push(best_obj);
            } else {
                h.push(end_obj);
            }
            Ok(())
        };

        let run_lbfgs = |xv: &mut Vec<f64>,
                         max_it: usize,
                         mem: usize,
                         gtol: f64,
                         h: &mut Vec<f64>|
         -> Result<(), DeepHedgingError> {
            let init_obj = ctx.eval_objective_only(xv)?;
            let mut best_obj = init_obj;
            let mut best_x = xv.clone();
            if h.last().copied() != Some(init_obj) {
                h.push(init_obj);
            }
            let lcfg = ProjectedLbfgsConfig {
                lower: vec![f64::NEG_INFINITY; dim],
                upper: vec![f64::INFINITY; dim],
                memory: mem,
                projected_gradient_tol: gtol,
                relative_f_tol: 1e-13,
                max_iterations: max_it,
                max_line_search: 30,
                armijo_c1: 1e-4,
                wolfe_c2: 0.9,
            };
            match minimize_lbfgsb(xv, &lcfg, |pt| {
                let (obj, g) = ctx
                    .eval_obj_and_grad_simd8(pt)
                    .map_err(|e| ql_math::ProjectedLbfgsError::Callback(e.to_string()))?;
                if obj.is_finite() && pt.iter().all(|v| v.is_finite()) && obj < best_obj {
                    best_obj = obj;
                    best_x.copy_from_slice(pt);
                    h.push(obj);
                }
                Ok((obj, g))
            }) {
                Ok(sol) => {
                    if sol.objective.is_finite()
                        && sol.solution.iter().all(|v| v.is_finite())
                        && sol.objective <= best_obj
                    {
                        *xv = sol.solution;
                        if sol.objective < best_obj {
                            h.push(sol.objective);
                        }
                    } else {
                        xv.copy_from_slice(&best_x);
                    }
                    Ok(())
                }
                Err(ql_math::ProjectedLbfgsError::LineSearchFailed) => {
                    xv.copy_from_slice(&best_x);
                    Ok(())
                }
                Err(e) => Err(DeepHedgingError::OptimizationFailed(e.to_string())),
            }
        };

        match config.optimizer {
            DeepHedgingOptimizer::Adam {
                learning_rate,
                beta1,
                beta2,
                eps,
                epochs,
                grad_clip,
            } => {
                run_adam(
                    &mut x,
                    learning_rate,
                    beta1,
                    beta2,
                    eps,
                    epochs,
                    grad_clip,
                    &mut hist,
                )?;
            }
            DeepHedgingOptimizer::Lbfgs {
                max_iterations,
                memory,
                grad_tol,
            } => {
                run_lbfgs(&mut x, max_iterations, memory, grad_tol, &mut hist)?;
            }
            DeepHedgingOptimizer::AdamThenLbfgs {
                adam_epochs,
                learning_rate,
                lbfgs_max_iterations,
                lbfgs_memory,
                grad_tol,
            } => {
                run_adam(
                    &mut x,
                    learning_rate,
                    0.9,
                    0.999,
                    1e-8,
                    adam_epochs,
                    10.0,
                    &mut hist,
                )?;
                run_lbfgs(
                    &mut x,
                    lbfgs_max_iterations,
                    lbfgs_memory,
                    grad_tol,
                    &mut hist,
                )?;
            }
        }

        let p_dim = model.param_count();
        let final_shift_w = if ctx.has_cvar_w() {
            x[p_dim]
        } else {
            evaluate_oce_risk_and_weights(
                &ctx.eval_primal_losses(&x[..p_dim])?,
                config.risk_measure,
                None,
            )?
            .1
        };
        drop(ctx);
        model.params.copy_from_slice(&x[..p_dim]);
        model.oce_shift_w = final_shift_w;
        Ok((model, hist))
    }

    pub fn train_and_evaluate(
        train_paths: &HedgingPathBatch,
        eval_paths: &HedgingPathBatch,
        payoff: &HedgingPayoff,
        config: &DeepHedgingMlpConfig,
    ) -> Result<DeepHedgingMlpReport, DeepHedgingError> {
        let mut cfg = config.clone();
        if cfg.reference_strike.is_none() && payoff.reference_strike() > 0.0 {
            cfg.reference_strike = Some(payoff.reference_strike());
        }
        let (train_z, eval_z) = (
            train_paths.evaluate_payoff(payoff)?,
            eval_paths.evaluate_payoff(payoff)?,
        );
        let (model, train_loss_history) = Self::train_with_payoffs(train_paths, &train_z, &cfg)?;
        let baseline_risk = match cfg.baseline_mode {
            IndifferenceBaselineMode::ZeroHedge => cfg.risk_measure.zero_wealth_risk(),
            IndifferenceBaselineMode::OptimalTrading => {
                let (tz, ez) = (
                    vec![0.0; train_paths.spots.len()],
                    vec![0.0; eval_paths.spots.len()],
                );
                let (bm, _) = Self::train_with_payoffs(train_paths, &tz, &cfg)?;
                bm.evaluate(eval_paths, &ez, &cfg.friction, cfg.risk_measure, 0.0)?
                    .hedged_risk
            }
        };
        let evaluation = model.evaluate(
            eval_paths,
            &eval_z,
            &cfg.friction,
            cfg.risk_measure,
            baseline_risk,
        )?;
        let train_objective = {
            let ctx = MlpTrainingContext::new(&model, train_paths, &train_z, &cfg)?;
            let mut x = model.params.clone();
            if ctx.has_cvar_w() {
                x.push(model.oce_shift_w);
            }
            ctx.eval_objective_only(&x)?
        };
        Ok(DeepHedgingMlpReport {
            train_objective,
            model,
            train_loss_history,
            evaluation,
            bsm_delta_benchmark: None,
            leland_benchmark: None,
        })
    }

    pub fn train_and_evaluate_with_bsm_benchmark(
        train_paths: &HedgingPathBatch,
        eval_paths: &HedgingPathBatch,
        payoff: &HedgingPayoff,
        bsm_vol: f64,
        config: &DeepHedgingMlpConfig,
    ) -> Result<DeepHedgingMlpReport, DeepHedgingError> {
        let (strike, is_call) = match *payoff {
            HedgingPayoff::EuropeanCall {
                strike,
                asset_index: 0,
            } => (strike, true),
            HedgingPayoff::EuropeanPut {
                strike,
                asset_index: 0,
            } => (strike, false),
            _ => {
                return Err(invalid(
                    "BSM/Leland benchmark requires single-asset EuropeanCall/Put on asset 0",
                ));
            }
        };
        let mut rep = Self::train_and_evaluate(train_paths, eval_paths, payoff, config)?;
        let bsm_bench = evaluate_bsm_delta_hedge_benchmark_with_baseline(
            eval_paths,
            strike,
            bsm_vol,
            is_call,
            &config.friction,
            config.risk_measure,
            rep.evaluation.baseline_risk,
        )?;
        let s0 = eval_paths.spots[0][0][0];
        let m = eval_paths.times.len() - 1;
        let c_eff = match config.friction.cost_basis {
            ProportionalCostBasis::Notional => config.friction.proportional_costs[0],
            ProportionalCostBasis::PerShare => config.friction.proportional_costs[0] / s0,
        };
        let g_eff = match config.risk_measure {
            OceRiskMeasure::Entropic { risk_aversion } => risk_aversion,
            OceRiskMeasure::QuadraticMse { variance_weight } => variance_weight,
            OceRiskMeasure::SmoothCvar { .. } => 1.0,
        };
        rep.bsm_delta_benchmark = Some(bsm_bench);
        rep.leland_benchmark = Some(compute_leland_benchmark(
            s0,
            strike,
            eval_paths.risk_free_rate,
            eval_paths.dividend_yields[0],
            bsm_vol,
            eval_paths.times[m] - eval_paths.times[0],
            m,
            is_call,
            c_eff,
            g_eff,
        )?);
        Ok(rep)
    }
}
