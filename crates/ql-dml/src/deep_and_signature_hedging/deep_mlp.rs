//! Semi-recurrent Deep Hedging MLP policy architecture via 8-lane `ArenaTape<F64x8>`.

use super::{
    DeepHedgingError, FrictionConfig, HedgingEvaluationReport, HedgingPathBatch, HedgingPayoff,
    IndifferenceBaselineMode, LelandBenchmarkReport, OceRiskMeasure, ProportionalCostBasis,
    compute_leland_benchmark, dim_err, evaluate_bsm_delta_hedge_benchmark_with_baseline,
    evaluate_hedging_strategy_with_excess_baseline, evaluate_oce_risk_and_weights, invalid,
    sigmoid_and_tail_real, smooth_abs_val_d1_d2, validate_prediction_path,
};
use core::simd::Simd;
use core::simd::prelude::SimdFloat;
use ql_ad::{F64x8, SimdTapeScope, TapeVar8};
use ql_math::{PhiloxRng, ProjectedLbfgsConfig, minimize_lbfgsb, scaled_math::log_ratio};

/// Hidden-layer activation for [`DeepHedgingMlp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum MlpActivation {
    #[default]
    Tanh,
    /// SiLU $x \cdot \operatorname{sigmoid}(x)$.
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
        let width = 16 * asset_dim.clamp(1, 4);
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
        MlpActivation::Silu => x * sigmoid_and_tail_real(x).0,
    }
}

#[inline]
fn apply_act_simd8(x: TapeVar8, act: MlpActivation) -> TapeVar8 {
    match act {
        MlpActivation::Tanh => x.tanh(),
        MlpActivation::Silu => {
            let e = (-x.abs()).exp();
            x * (x.select_ge_zero(TapeVar8::one(), e) / (1. + e))
        }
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
        let mut layer_dims = Vec::with_capacity(hidden_dims.len() + 2);
        layer_dims.push(Self::input_dim(asset_dim)?);
        layer_dims.extend_from_slice(hidden_dims);
        layer_dims.push(asset_dim);

        let mut model = Self {
            asset_dim,
            layer_dims,
            params: Vec::new(),
            oce_shift_w: 0.0,
            spot_anchor,
            reference_strikes,
            activation,
            residual_trade_mode,
            position_limits,
        };
        let count = model.expected_param_count()?;
        model
            .params
            .try_reserve_exact(count)
            .map_err(|_| invalid("MLP allocation too large"))?;
        let layer_dims = &model.layer_dims;
        let params = &mut model.params;
        let rng = PhiloxRng::new(seed);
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
        Ok(model)
    }

    fn input_dim(asset_dim: usize) -> Result<usize, DeepHedgingError> {
        asset_dim
            .checked_mul(3)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("MLP input size overflow"))
    }

    fn expected_param_count(&self) -> Result<usize, DeepHedgingError> {
        let asset_dim = self.asset_dim;
        if asset_dim == 0
            || self.layer_dims.len() < 3
            || self.layer_dims.contains(&0)
            || self.spot_anchor.len() != asset_dim
            || self.reference_strikes.len() != asset_dim
            || self.spot_anchor.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || self
                .reference_strikes
                .iter()
                .any(|&k| !k.is_finite() || k <= 0.0)
        {
            return Err(invalid("invalid DeepHedgingMlp dimensions or anchors"));
        }
        if let Some(lims) = &self.position_limits {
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
        if self.layer_dims[0] != Self::input_dim(asset_dim)?
            || self.layer_dims.last() != Some(&asset_dim)
        {
            return Err(invalid("MLP input or output width mismatch"));
        }
        self.layer_dims
            .windows(2)
            .try_fold(0usize, |total, dims| {
                let count = dims[0].checked_add(1)?.checked_mul(dims[1])?;
                total.checked_add(count)
            })
            .ok_or_else(|| invalid("MLP parameter count overflow"))
    }

    fn validate_params(&self, n: usize) -> Result<(), DeepHedgingError> {
        let expected = self.expected_param_count()?;
        if expected != self.params.len() {
            return Err(dim_err(expected, self.params.len(), "MLP params"));
        }
        if n != expected {
            return Err(dim_err(expected, n, "MLP supplied params"));
        }
        Ok(())
    }

    fn forward_layers<T>(
        &self,
        mut h: Vec<T>,
        params: &[T],
        activate: fn(T, MlpActivation) -> T,
    ) -> Vec<T>
    where
        T: Copy + std::ops::AddAssign + std::ops::Mul<Output = T>,
    {
        let mut offset = 0;
        for (i, dims) in self.layer_dims.windows(2).enumerate() {
            let (inputs, outputs) = (dims[0], dims[1]);
            let bias = offset + inputs * outputs;
            let last = i + 2 == self.layer_dims.len();
            let mut next = Vec::with_capacity(outputs);
            for row in 0..outputs {
                let mut acc = params[bias + row];
                for col in 0..inputs {
                    acc += params[offset + row * inputs + col] * h[col];
                }
                next.push(if last {
                    acc
                } else {
                    activate(acc, self.activation)
                });
            }
            offset = bias + outputs;
            h = next;
        }
        h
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
        self.validate_params(params.len())?;
        if !tau.is_finite() || params.iter().any(|p| !p.is_finite()) {
            return Err(DeepHedgingError::NonFinite("MLP step tau or params"));
        }
        if spots_k.len() != d {
            return Err(dim_err(d, spots_k.len(), "MLP step state"));
        }
        if prev_delta.len() != d {
            return Err(dim_err(d, prev_delta.len(), "MLP previous hedge"));
        }
        let mut h = Vec::with_capacity(1 + 3 * d);
        h.push(tau);
        for i in 0..d {
            if !spots_k[i].is_finite() || spots_k[i] <= 0.0 || !prev_delta[i].is_finite() {
                return Err(invalid("spots_k must be finite > 0 and prev_delta finite"));
            }
            h.push(log_ratio(spots_k[i], self.spot_anchor[i]));
            h.push(log_ratio(spots_k[i], self.reference_strikes[i]));
            h.push(prev_delta[i]);
        }
        let mut h = self.forward_layers(h, params, apply_act_f64);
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
        if h.iter().any(|v| !v.is_finite()) {
            return Err(DeepHedgingError::NonFinite("MLP hedge"));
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
        validate_prediction_path(times, path_spots, self.asset_dim)?;
        let m = times.len() - 1;
        let (t0, span) = (times[0], times[m] - times[0]);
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
            self.validate_params(param_vars.len())?;
            if param_vars.iter().any(|p| !p.all_lanes_finite()) {
                return Err(DeepHedgingError::NonFinite("TapeVar8 MLP parameters"));
            }
            if norm_times.len() < 2 || dfs.len() != norm_times.len() {
                return Err(invalid("norm_times and dfs must have matching length >= 2"));
            }
            if dfs.iter().any(|&df| !df.is_finite() || df < 0.0) {
                return Err(DeepHedgingError::NonFinite("dfs"));
            }
            let m = norm_times.len() - 1;
            if disc_payoffs_chunk.iter().any(|v| !v.is_finite()) {
                return Err(DeepHedgingError::NonFinite("disc_payoffs_chunk"));
            }
            for lane in 0..8 {
                validate_prediction_path(norm_times, spots_chunk[lane], d)?;
                if ds_chunk[lane].len() != m {
                    return Err(dim_err(m, ds_chunk[lane].len(), "SIMD8 chunk steps"));
                }
                for row in ds_chunk[lane] {
                    if row.len() != d {
                        return Err(dim_err(d, row.len(), "SIMD8 chunk asset_dim"));
                    }
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err(DeepHedgingError::NonFinite("SIMD8 chunk ds"));
                    }
                }
            }

            let (has_quad, eps) = (friction.has_quadratic(), friction.smoothing_eps);
            let mut loss = TapeVar8::from_array(disc_payoffs_chunk);
            let mut prev_delta = vec![TapeVar8::zero(); d];

            for k in 0..=m {
                if k == m && !friction.terminal_liquidation {
                    continue;
                }
                let mut s_k_lanes = Vec::with_capacity(d);
                let mut ds_k_lanes = Vec::with_capacity(d);
                let mut h_in = Vec::with_capacity(1 + 3 * d);
                if k < m {
                    h_in.push(TapeVar8::from_f64(norm_times[k]));
                }
                for i in 0..d {
                    let (mut s_arr, mut ds_arr, mut lr_arr, mut mn_arr) =
                        ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
                    for lane in 0..8 {
                        let sv = spots_chunk[lane][k][i];
                        s_arr[lane] = sv;
                        if k < m {
                            ds_arr[lane] = ds_chunk[lane][k][i];
                            lr_arr[lane] = log_ratio(sv, self.spot_anchor[i]);
                            mn_arr[lane] = log_ratio(sv, self.reference_strikes[i]);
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
                    let h_curr = self.forward_layers(h_in, param_vars, apply_act_simd8);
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
                    if d == 1 {
                        let amount = trade_k[0]
                            * (trade_k[0] * (df_k * friction.quadratic_impact[0][0]))
                            * 0.5;
                        loss += amount;
                    } else {
                        // The SIMD tape is first order. Record the value and Q u
                        // from the same contraction, even on a near-null spread.
                        let mut costs = [0.0; 8];
                        let mut slopes = vec![[0.0; 8]; d];
                        let mut row = vec![0.0; d];
                        let mut grad = vec![0.0; d];
                        for lane in 0..8 {
                            for i in 0..d {
                                row[i] = trade_k[i].val()[lane];
                            }
                            friction.accrue_impact(&row, df_k, &mut costs[lane], &mut grad)?;
                            for i in 0..d {
                                slopes[i][lane] = grad[i];
                            }
                        }
                        loss += TapeVar8::from_array(costs);
                        for (x, g) in trade_k.iter().zip(slopes) {
                            loss += (*x - x.val()) * F64x8::from_array(g);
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
        self.evaluate_with_excess_baseline(
            eval_paths,
            payoffs,
            friction,
            risk_measure,
            baseline_risk,
            None,
        )
    }

    fn evaluate_with_excess_baseline(
        &self,
        eval_paths: &HedgingPathBatch,
        payoffs: &[f64],
        friction: &FrictionConfig,
        risk_measure: OceRiskMeasure,
        baseline_risk: f64,
        excess_baseline_risk: Option<f64>,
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
        evaluate_hedging_strategy_with_excess_baseline(
            eval_paths,
            payoffs,
            &hedges,
            friction,
            risk_measure,
            baseline_risk,
            excess_baseline_risk,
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
        let (t0, span) = (batch.times[0], batch.times[m] - batch.times[0]);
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
                    fric.accrue_impact(&trade, self.dfs[k], &mut loss_p, &mut [])?;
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
        let total_obj = risk_val + params.iter().map(|&v| (wd * v) * (0.5 * v)).sum::<f64>();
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
        if ctx.has_cvar_w() {
            let losses = ctx.eval_primal_losses(&model.params)?;
            x.push(evaluate_oce_risk_and_weights(&losses, config.risk_measure, None)?.1);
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
                crate::regression::clip_gradient(&mut g, clip);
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
        Ok(Self::train_and_evaluate_with_baseline(train_paths, eval_paths, payoff, config)?.0)
    }

    fn train_and_evaluate_with_baseline(
        train_paths: &HedgingPathBatch,
        eval_paths: &HedgingPathBatch,
        payoff: &HedgingPayoff,
        config: &DeepHedgingMlpConfig,
    ) -> Result<(DeepHedgingMlpReport, f64), DeepHedgingError> {
        let mut cfg = config.clone();
        if cfg.reference_strike.is_none() && payoff.reference_strike() > 0.0 {
            cfg.reference_strike = Some(payoff.reference_strike());
        }
        let (train_z, eval_z) = (
            train_paths.evaluate_payoff(payoff)?,
            eval_paths.evaluate_payoff(payoff)?,
        );
        let (model, train_loss_history) = Self::train_with_payoffs(train_paths, &train_z, &cfg)?;
        let (baseline_risk, excess_baseline_risk) = match cfg.baseline_mode {
            IndifferenceBaselineMode::ZeroHedge => (cfg.risk_measure.zero_wealth_risk(), 0.0),
            IndifferenceBaselineMode::OptimalTrading => {
                let (tz, ez) = (
                    vec![0.0; train_paths.spots.len()],
                    vec![0.0; eval_paths.spots.len()],
                );
                let (bm, _) = Self::train_with_payoffs(train_paths, &tz, &cfg)?;
                let base_rep = bm.evaluate(
                    eval_paths,
                    &ez,
                    &cfg.friction,
                    cfg.risk_measure,
                    cfg.risk_measure.zero_wealth_risk(),
                )?;
                (base_rep.hedged_risk, base_rep.indifference_price)
            }
        };
        let evaluation = model.evaluate_with_excess_baseline(
            eval_paths,
            &eval_z,
            &cfg.friction,
            cfg.risk_measure,
            baseline_risk,
            Some(excess_baseline_risk),
        )?;
        let train_objective = {
            let ctx = MlpTrainingContext::new(&model, train_paths, &train_z, &cfg)?;
            let mut x = model.params.clone();
            if ctx.has_cvar_w() {
                x.push(model.oce_shift_w);
            }
            ctx.eval_objective_only(&x)?
        };
        Ok((
            DeepHedgingMlpReport {
                train_objective,
                model,
                train_loss_history,
                evaluation,
                bsm_delta_benchmark: None,
                leland_benchmark: None,
            },
            excess_baseline_risk,
        ))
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
        let (mut rep, excess_baseline) =
            Self::train_and_evaluate_with_baseline(train_paths, eval_paths, payoff, config)?;
        let bsm_bench = evaluate_bsm_delta_hedge_benchmark_with_baseline(
            eval_paths,
            strike,
            bsm_vol,
            is_call,
            &config.friction,
            config.risk_measure,
            (rep.evaluation.baseline_risk, excess_baseline),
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
