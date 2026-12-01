//! Virtual Power Plant (`QuantLib::VanillaVPPOption`) valuation engines:
//! - [`VppSpec`]: Thermal power plant physical & operational constraints (`heat_rate`, `p_min`, `p_max`,
//!   `t_min_up`, `t_min_down`, `start_up_fuel`, `start_up_fixed_cost`, `carbon_price`, `efficiency`,
//!   ramp limits, start limits, and initial operational state `(is_on, hours_in_state)`).
//! - [`price_vpp_intrinsic_dp`]: Exact backward dynamic programming across hourly forward curves
//!   (`QuantLib::DynProgVPPIntrinsicValueEngine`), with optimal dispatch reconstruction.
//! - [`price_vpp_kluge_stochastic`]: Stochastic backward induction on `(X_t, Y_t, U_t)` operational
//!   state lattice via 3D Hundsdorfer–Verwer ADI PIDE (`QuantLib::FdSimpleKlugeExtOUVPPEngine`)
//!   or Longstaff–Schwartz regression Monte Carlo.

use nalgebra::{DMatrix, DVector};
use ql_math::solve_tridiagonal;

use crate::CommodityError;
use crate::fd_ext_ou_jump::{
    FdSchemeConfig, FdmSpatialOp, Stencil1D, Tridiag1D, build_exp_jump_1d_mesher,
    build_ou_1d_mesher, build_spike_integro_matrix, eval_shape_schedule, interpolate_3d_cubic,
    rollback_slices,
};
use crate::power_spike_processes::{ExtendedOuParams, KlugeExtOuParams};

/// Thermal Virtual Power Plant (`VanillaVPPOption`) contract and physical operating constraints.
#[derive(Clone, Debug, PartialEq)]
pub struct VppSpec {
    /// Base fuel units required per MWh of power generated (effective heat rate is `heat_rate / efficiency`).
    pub heat_rate: f64,
    /// Minimum stable output (MW) while running.
    pub p_min: f64,
    /// Nameplate maximum output (MW) while running.
    pub p_max: f64,
    /// Minimum contiguous running hours once started (`>= 1`).
    pub t_min_up: usize,
    /// Minimum contiguous off hours once shut down (`>= 1`).
    pub t_min_down: usize,
    /// Fuel consumed per startup event (fuel units).
    pub start_up_fuel: f64,
    /// Fixed startup cost per startup event (currency units).
    pub start_up_fixed_cost: f64,
    /// Carbon / variable fuel add-on cost per unit of fuel burned (`QuantLib::fuelCostAddon`).
    pub carbon_price: f64,
    /// Thermal efficiency multiplier (`> 0`, default `1.0`; effective heat rate = `heat_rate / efficiency`).
    pub efficiency: f64,
    /// Optional maximum output change (MW/hour) between consecutive running hours.
    pub max_ramp_rate: Option<f64>,
    /// Optional cap on total number of startups over the contract horizon (`QuantLib::nStarts`).
    pub max_starts: Option<usize>,
    /// Initial operational state `(is_on, hours_in_state)` at `t = 0`, or `None` for free initial
    /// state maximization (`QuantLib::FdmVPPStepCondition::maxValue`).
    pub initial_state: Option<(bool, usize)>,
}

impl VppSpec {
    pub fn new(
        heat_rate: f64,
        p_min: f64,
        p_max: f64,
        t_min_up: usize,
        t_min_down: usize,
        start_up_fuel: f64,
        start_up_fixed_cost: f64,
    ) -> Self {
        Self {
            heat_rate,
            p_min,
            p_max,
            t_min_up,
            t_min_down,
            start_up_fuel,
            start_up_fixed_cost,
            carbon_price: 0.0,
            efficiency: 1.0,
            max_ramp_rate: None,
            max_starts: None,
            initial_state: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_efficiency(
        efficiency: f64,
        p_min: f64,
        p_max: f64,
        t_min_up: usize,
        t_min_down: usize,
        start_up_fuel: f64,
        start_up_fixed_cost: f64,
        carbon_price: f64,
    ) -> Self {
        Self {
            heat_rate: 1.0,
            p_min,
            p_max,
            t_min_up,
            t_min_down,
            start_up_fuel,
            start_up_fixed_cost,
            carbon_price,
            efficiency,
            max_ramp_rate: None,
            max_starts: None,
            initial_state: None,
        }
    }

    pub fn validate(&self) -> Result<(), CommodityError> {
        if ![
            self.heat_rate,
            self.p_min,
            self.p_max,
            self.start_up_fuel,
            self.start_up_fixed_cost,
            self.carbon_price,
            self.efficiency,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CommodityError::InvalidInput(
                "VppSpec numeric fields must be finite".into(),
            ));
        }
        if self.heat_rate <= 0.0 || self.efficiency <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "VppSpec heat_rate and efficiency must be strictly positive".into(),
            ));
        }
        if self.p_min < 0.0 || self.p_max <= 0.0 || self.p_min > self.p_max {
            return Err(CommodityError::InvalidInput(
                "VppSpec requires 0 <= p_min <= p_max and p_max > 0".into(),
            ));
        }
        if self.t_min_up == 0 || self.t_min_down == 0 {
            return Err(CommodityError::InvalidInput(
                "VppSpec requires t_min_up >= 1 and t_min_down >= 1".into(),
            ));
        }
        if self.start_up_fuel < 0.0 || self.start_up_fixed_cost < 0.0 || self.carbon_price < 0.0 {
            return Err(CommodityError::InvalidInput(
                "VppSpec startup and carbon costs must be >= 0".into(),
            ));
        }
        if let Some(ramp) = self.max_ramp_rate
            && (!ramp.is_finite() || ramp <= 0.0)
        {
            return Err(CommodityError::InvalidInput(
                "VppSpec max_ramp_rate when set must be > 0 and finite".into(),
            ));
        }
        if let Some((_, hrs)) = self.initial_state
            && hrs == 0
        {
            return Err(CommodityError::InvalidInput(
                "VppSpec initial_state hours_in_state must be >= 1".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn effective_heat_rate(&self) -> f64 {
        self.heat_rate / self.efficiency
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VppAction {
    StayOff {
        next_state: usize,
    },
    ShutDown {
        next_state: usize,
    },
    Run {
        level_idx: usize,
        is_startup: bool,
        next_state: usize,
    },
}

/// Prebuilt discrete operational state machine for [`VppSpec`], generalizing
/// `QuantLib::FdmVPPStartLimitStepCondition` to optional ramp limits and initial states.
#[derive(Clone, Debug)]
struct VppStateMachine {
    eff_heat_rate: f64,
    carbon_price: f64,
    start_up_fuel: f64,
    start_up_fixed_cost: f64,
    t_min_up: usize,
    t_min_down: usize,
    power_levels: Vec<f64>,
    n_base: usize,
    starts_blocks: usize,
    n_states: usize,
    transitions: Vec<Vec<VppAction>>,
    state_labels: Vec<(bool, usize)>,
}

impl VppStateMachine {
    fn build(spec: &VppSpec) -> Self {
        let eff_heat_rate = spec.effective_heat_rate();
        let ramp_constrained = spec
            .max_ramp_rate
            .is_some_and(|r| r < (spec.p_max - spec.p_min) - 1e-12);

        let power_levels: Vec<f64> = if let Some(ramp) = spec.max_ramp_rate
            && ramp_constrained
        {
            let span = spec.p_max - spec.p_min;
            let steps = ((span / ramp).ceil() as usize).clamp(1, 32);
            (0..=steps)
                .map(|k| spec.p_min + span * (k as f64) / (steps as f64))
                .collect()
        } else {
            vec![spec.p_min, spec.p_max]
        };

        let n_levels = power_levels.len();
        let t_up = spec.t_min_up;
        let t_down = spec.t_min_down;
        let n_base = n_levels * t_up + t_down;
        let starts_blocks = spec.max_starts.map_or(1, |ms| ms + 1);
        let n_states = n_base * starts_blocks;

        let mut transitions = vec![Vec::new(); n_states];
        let mut state_labels = vec![(false, 1usize); n_states];

        for b in 0..starts_blocks {
            let block_off = b * n_base;
            // ON states: index = block_off + l * t_up + u, where u in 0..t_up means (u + 1) hours ON
            for l in 0..n_levels {
                for u in 0..t_up {
                    let s_idx = block_off + l * t_up + u;
                    state_labels[s_idx] = (true, u + 1);
                    let mut acts = Vec::with_capacity(n_levels + 1);
                    // Shutdown allowed once u + 1 >= t_up (i.e. u == t_up - 1), and if ramp_constrained from l == 0
                    if u == t_up - 1 && (!ramp_constrained || l == 0) {
                        let next_off_0 = block_off + n_levels * t_up;
                        acts.push(VppAction::ShutDown {
                            next_state: next_off_0,
                        });
                    }
                    let u_next = (u + 1).min(t_up - 1);
                    for l_next in 0..n_levels {
                        if let Some(ramp) = spec.max_ramp_rate
                            && ramp_constrained
                            && (power_levels[l_next] - power_levels[l]).abs() > ramp + 1e-9
                        {
                            continue;
                        }
                        acts.push(VppAction::Run {
                            level_idx: l_next,
                            is_startup: false,
                            next_state: block_off + l_next * t_up + u_next,
                        });
                    }
                    transitions[s_idx] = acts;
                }
            }

            // OFF states: index = block_off + n_levels * t_up + d, where d in 0..t_down means (d + 1) hours OFF
            for d in 0..t_down {
                let s_idx = block_off + n_levels * t_up + d;
                state_labels[s_idx] = (false, d + 1);
                let d_next = (d + 1).min(t_down - 1);
                let mut acts = vec![VppAction::StayOff {
                    next_state: block_off + n_levels * t_up + d_next,
                }];

                let can_start = d == t_down - 1 && (spec.max_starts.is_none() || b >= 1);
                if can_start {
                    let next_block = if spec.max_starts.is_some() { b - 1 } else { 0 };
                    let next_block_off = next_block * n_base;
                    for l_next in 0..n_levels {
                        if ramp_constrained && l_next > 0 {
                            continue;
                        }
                        acts.push(VppAction::Run {
                            level_idx: l_next,
                            is_startup: true,
                            next_state: next_block_off + l_next * t_up,
                        });
                    }
                }
                transitions[s_idx] = acts;
            }
        }

        Self {
            eff_heat_rate,
            carbon_price: spec.carbon_price,
            start_up_fuel: spec.start_up_fuel,
            start_up_fixed_cost: spec.start_up_fixed_cost,
            t_min_up: t_up,
            t_min_down: t_down,
            power_levels,
            n_base,
            starts_blocks,
            n_states,
            transitions,
            state_labels,
        }
    }

    #[inline]
    fn action_cashflow(&self, act: VppAction, power_price: f64, gas_price: f64) -> f64 {
        match act {
            VppAction::StayOff { .. } | VppAction::ShutDown { .. } => 0.0,
            VppAction::Run {
                level_idx,
                is_startup,
                ..
            } => {
                let p_mw = self.power_levels[level_idx];
                let margin = power_price - self.eff_heat_rate * (gas_price + self.carbon_price);
                let mut cf = p_mw * margin;
                if is_startup {
                    cf -= self.start_up_fixed_cost
                        + (gas_price + self.carbon_price) * self.start_up_fuel;
                }
                cf
            }
        }
    }

    #[inline]
    fn bellman_step(
        &self,
        power_price: f64,
        gas_price: f64,
        cont: &[f64],
        out: &mut [f64],
        best_actions: Option<&mut [VppAction]>,
    ) {
        let mut actions_out = best_actions;
        for s in 0..self.n_states {
            let mut best_val = f64::NEG_INFINITY;
            let mut best_act = self.transitions[s][0];
            for &act in &self.transitions[s] {
                let next_s = match act {
                    VppAction::StayOff { next_state }
                    | VppAction::ShutDown { next_state }
                    | VppAction::Run { next_state, .. } => next_state,
                };
                let cand = self.action_cashflow(act, power_price, gas_price) + cont[next_s];
                if cand > best_val {
                    best_val = cand;
                    best_act = act;
                }
            }
            out[s] = best_val;
            if let Some(ref mut ao) = actions_out {
                ao[s] = best_act;
            }
        }
    }

    /// Selects the value and representative state index at `t = 0` according to `spec.initial_state`.
    fn extract_initial_value(
        &self,
        state_values: &[f64],
        initial_state: Option<(bool, usize)>,
    ) -> (f64, usize) {
        let top_block_off = (self.starts_blocks - 1) * self.n_base;
        let n_levels = self.power_levels.len();
        match initial_state {
            None => {
                let mut best_idx = 0usize;
                let mut best_val = f64::NEG_INFINITY;
                for (i, &v) in state_values.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = i;
                    }
                }
                (best_val, best_idx)
            }
            Some((false, hrs)) => {
                let d = hrs.clamp(1, self.t_min_down) - 1;
                let idx = top_block_off + n_levels * self.t_min_up + d;
                (state_values[idx], idx)
            }
            Some((true, hrs)) => {
                let u = hrs.clamp(1, self.t_min_up) - 1;
                // Choose level 0 (`p_min`) when ramp-constrained, or max across levels (identical when unconstrained).
                let idx = top_block_off + u;
                let mut best_idx = idx;
                let mut best_val = state_values[idx];
                for l in 1..n_levels {
                    let cand_idx = top_block_off + l * self.t_min_up + u;
                    if state_values[cand_idx] > best_val {
                        best_val = state_values[cand_idx];
                        best_idx = cand_idx;
                    }
                }
                (best_val, best_idx)
            }
        }
    }
}

/// Output of [`price_vpp_intrinsic_dp`] (`QuantLib::DynProgVPPIntrinsicValueEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct VppIntrinsicResult {
    /// Present value of optimal dispatch under `spec.initial_state` (or `max_state_value` if `None`).
    pub value: f64,
    /// Maximum intrinsic value across all initial operational states (`QuantLib::maxValue`).
    pub max_state_value: f64,
    /// Undiscounted total cashflow along the optimal dispatch trajectory.
    pub expected_cashflow: f64,
    /// Optimal hourly power output (MW) for `t = 0..N`.
    pub dispatch_mw: Vec<f64>,
    /// Undiscounted net hourly cashflows (including startup costs) for `t = 0..N`.
    pub hourly_cashflows: Vec<f64>,
    /// Initial operational state `(is_on, hours_in_state)` selected at `t = 0`.
    pub selected_initial_state: (bool, usize),
    /// Value at `t = 0` for every discrete operational state in the lattice.
    pub state_values_at_t0: Vec<f64>,
    /// Number of plant startups executed along the optimal schedule.
    pub n_starts_used: usize,
    /// Number of running hours along the optimal schedule.
    pub running_hours: usize,
}

/// Exact backward dynamic programming VPP intrinsic valuation (`QuantLib::DynProgVPPIntrinsicValueEngine`)
/// across hourly forward curves `(power_fwd[t], gas_fwd[t])`, with continuous `discount_rate`
/// (`dt = 1 / 8760` per hour; set `discount_rate = 0.0` for undiscounted QuantLib intrinsic value).
pub fn price_vpp_intrinsic_dp(
    spec: &VppSpec,
    power_fwd: &[f64],
    gas_fwd: &[f64],
    discount_rate: f64,
) -> Result<VppIntrinsicResult, CommodityError> {
    spec.validate()?;
    if power_fwd.is_empty()
        || power_fwd.len() != gas_fwd.len()
        || !discount_rate.is_finite()
        || power_fwd.iter().any(|p| !p.is_finite())
        || gas_fwd.iter().any(|g| !g.is_finite())
    {
        return Err(CommodityError::InvalidInput(
            "price_vpp_intrinsic_dp requires non-empty equal-length finite power_fwd, gas_fwd, and discount_rate".into(),
        ));
    }

    let n_hours = power_fwd.len();
    let machine = VppStateMachine::build(spec);
    let n_states = machine.n_states;
    let dt_hour = 1.0 / (365.0 * 24.0);
    let step_df = (-discount_rate * dt_hour).exp();

    let mut cont = vec![0.0; n_states];
    let mut cur = vec![0.0; n_states];
    let default_act = VppAction::StayOff { next_state: 0 };
    let mut policy = vec![vec![default_act; n_states]; n_hours];

    for t in (0..n_hours).rev() {
        machine.bellman_step(
            power_fwd[t],
            gas_fwd[t],
            &cont,
            &mut cur,
            Some(&mut policy[t]),
        );
        if discount_rate != 0.0 {
            for v in &mut cur {
                *v *= step_df;
            }
        }
        std::mem::swap(&mut cont, &mut cur);
    }

    let (max_state_value, _) = machine.extract_initial_value(&cont, None);
    let (value, start_idx) = machine.extract_initial_value(&cont, spec.initial_state);
    let selected_initial_state = machine.state_labels[start_idx];

    let mut dispatch_mw = Vec::with_capacity(n_hours);
    let mut hourly_cashflows = Vec::with_capacity(n_hours);
    let mut expected_cashflow = 0.0;
    let mut n_starts_used = 0usize;
    let mut running_hours = 0usize;
    let mut s = start_idx;

    for t in 0..n_hours {
        let act = policy[t][s];
        let cf = machine.action_cashflow(act, power_fwd[t], gas_fwd[t]);
        hourly_cashflows.push(cf);
        expected_cashflow += cf;
        match act {
            VppAction::StayOff { next_state } | VppAction::ShutDown { next_state } => {
                dispatch_mw.push(0.0);
                s = next_state;
            }
            VppAction::Run {
                level_idx,
                is_startup,
                next_state,
            } => {
                dispatch_mw.push(machine.power_levels[level_idx]);
                running_hours += 1;
                if is_startup {
                    n_starts_used += 1;
                }
                s = next_state;
            }
        }
    }

    Ok(VppIntrinsicResult {
        value,
        max_state_value,
        expected_cashflow,
        dispatch_mw,
        hourly_cashflows,
        selected_initial_state,
        state_values_at_t0: cont,
        n_starts_used,
        running_hours,
    })
}

/// Numerical method for [`price_vpp_kluge_stochastic`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VppStochasticMethod {
    /// 3D `(X, Y, G)` Hundsdorfer–Verwer ADI PIDE across all operational states
    /// (`QuantLib::FdSimpleKlugeExtOUVPPEngine`).
    FdKlugePide {
        t_substeps_per_hour: usize,
        x_grid: usize,
        y_grid: usize,
        g_grid: usize,
        scheme: FdSchemeConfig,
    },
    /// Longstaff–Schwartz regression Monte Carlo across `(X_t, Y_t, U_t)` operational states.
    RegressionMc {
        n_calibration_paths: usize,
        n_pricing_paths: usize,
        polynomial_order: usize,
        seed: u64,
    },
}

impl Default for VppStochasticMethod {
    fn default() -> Self {
        Self::FdKlugePide {
            t_substeps_per_hour: 1,
            x_grid: 25,
            y_grid: 11,
            g_grid: 10,
            scheme: FdSchemeConfig::hundsdorfer(),
        }
    }
}

/// Pre-calibrated `(time, log_shape)` schedules `(power_shape, gas_shape)`.
pub type VppCustomShapePair = (Vec<(f64, f64)>, Vec<(f64, f64)>);

/// Configuration for [`price_vpp_kluge_stochastic`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VppKlugeGridConfig {
    pub method: VppStochasticMethod,
    /// Optional explicit exercise times (years); defaults to `(1..=N)` hours `(i + 1) / 8760`.
    /// Passing `(0..N)` hours `i / 8760` reproduces `QuantLib::SwingExercise(today, today + d, 3600)` exactly.
    pub custom_exercise_times: Option<Vec<f64>>,
    /// Optional pre-calibrated `(time, log_shape)` schedules `(power_shape, gas_shape)`.
    pub custom_shapes: Option<VppCustomShapePair>,
}

/// Output of [`price_vpp_kluge_stochastic`].
#[derive(Clone, Debug, PartialEq)]
pub struct VppStochasticResult {
    /// Stochastic VPP value (intrinsic + extrinsic spike & spark-spread optionality).
    pub total_value: f64,
    /// Deterministic intrinsic value on the same forward curves and [`VppSpec`].
    pub intrinsic_value: f64,
    /// Extrinsic optionality value `total_value - intrinsic_value` (`>= 0`).
    pub extrinsic_value: f64,
    /// Value at `(X_0, Y_0, U_0)` for every discrete operational state at `t = 0`.
    pub state_values_at_t0: Vec<f64>,
}

/// 3D spatial PIDE + cross-derivative operator on `(X, Y, G)` (`QuantLib::FdmKlugeExtOUOp`).
struct KlugeExtOu3dOp {
    nx: usize,
    ny: usize,
    ng: usize,
    x_loc: Vec<f64>,
    g_loc: Vec<f64>,
    x_stencil: Stencil1D,
    g_stencil: Stencil1D,
    ou_x: ExtendedOuParams,
    ou_g: ExtendedOuParams,
    discount_rate: f64,
    corr_coeff: f64,
    op_x: Tridiag1D,
    op_y: Tridiag1D,
    op_g: Tridiag1D,
    integro_y: Vec<f64>,
    has_jumps: bool,
}

impl KlugeExtOu3dOp {
    fn new(
        x_loc: Vec<f64>,
        y_loc: &[f64],
        g_loc: Vec<f64>,
        model: &KlugeExtOuParams,
        discount_rate: f64,
    ) -> Self {
        let nx = x_loc.len();
        let ny = y_loc.len();
        let ng = g_loc.len();
        let x_stencil = Stencil1D::from_locations(&x_loc);
        let y_stencil = Stencil1D::from_locations(y_loc);
        let g_stencil = Stencil1D::from_locations(&g_loc);
        let ou_x = model.power.ou_params();
        let ou_g = model.gas;

        // Note: discount_rate `-r * V` sits exclusively on direction 0 (`op_x`), matching `FdmKlugeExtOUOp`.
        let op_x = Tridiag1D::from_ou(&x_loc, &x_stencil, &ou_x, 0.0, discount_rate);
        let op_y = Tridiag1D::from_spike_decay(y_loc, &y_stencil, model.power.beta);
        let op_g = Tridiag1D::from_ou(&g_loc, &g_stencil, &ou_g, 0.0, 0.0);
        let integro_y =
            build_spike_integro_matrix(y_loc, model.power.jump_intensity, model.power.eta, 16);
        let corr_coeff = model.rho * model.power.sigma * model.gas.sigma;

        Self {
            nx,
            ny,
            ng,
            x_loc,
            g_loc,
            x_stencil,
            g_stencil,
            ou_x,
            ou_g,
            discount_rate,
            corr_coeff,
            op_x,
            op_y,
            op_g,
            integro_y,
            has_jumps: model.power.jump_intensity > 0.0,
        }
    }

    /// Applies `corr_coeff * (D_x^(1) \otimes D_g^(1)) u` and adds into `out`.
    fn add_mixed_correlation(&self, u: &[f64], out: &mut [f64]) {
        if self.corr_coeff == 0.0 {
            return;
        }
        let nx = self.nx;
        let ny = self.ny;
        let ng = self.ng;
        let slab = nx * ny;
        let mut du_dx = vec![0.0; nx * ng];

        for iy in 0..ny {
            // 1. First derivative along X for each ig
            for ig in 0..ng {
                let base = iy * nx + ig * slab;
                let row_u = &u[base..base + nx];
                let dst = &mut du_dx[ig * nx..(ig + 1) * nx];
                dst[0] = self.x_stencil.dx_diag[0] * row_u[0] + self.x_stencil.dx_up[0] * row_u[1];
                for ix in 1..nx - 1 {
                    dst[ix] = self.x_stencil.dx_low[ix] * row_u[ix - 1]
                        + self.x_stencil.dx_diag[ix] * row_u[ix]
                        + self.x_stencil.dx_up[ix] * row_u[ix + 1];
                }
                dst[nx - 1] = self.x_stencil.dx_low[nx - 1] * row_u[nx - 2]
                    + self.x_stencil.dx_diag[nx - 1] * row_u[nx - 1];
            }
            // 2. First derivative along G scaled by corr_coeff
            let c = self.corr_coeff;
            for ix in 0..nx {
                out[iy * nx + ix] += c
                    * (self.g_stencil.dx_diag[0] * du_dx[ix]
                        + self.g_stencil.dx_up[0] * du_dx[nx + ix]);
                for ig in 1..ng - 1 {
                    let dg = self.g_stencil.dx_low[ig] * du_dx[(ig - 1) * nx + ix]
                        + self.g_stencil.dx_diag[ig] * du_dx[ig * nx + ix]
                        + self.g_stencil.dx_up[ig] * du_dx[(ig + 1) * nx + ix];
                    out[ig * slab + iy * nx + ix] += c * dg;
                }
                let last = ng - 1;
                let dg_last = self.g_stencil.dx_low[last] * du_dx[(last - 1) * nx + ix]
                    + self.g_stencil.dx_diag[last] * du_dx[last * nx + ix];
                out[last * slab + iy * nx + ix] += c * dg_last;
            }
        }
    }
}

impl FdmSpatialOp for KlugeExtOu3dOp {
    fn num_directions(&self) -> usize {
        3
    }

    fn set_time(&mut self, t1: f64, t2: f64) {
        let t_mid = 0.5 * (t1 + t2);
        self.op_x = Tridiag1D::from_ou(
            &self.x_loc,
            &self.x_stencil,
            &self.ou_x,
            t_mid,
            self.discount_rate,
        );
        self.op_g = Tridiag1D::from_ou(&self.g_loc, &self.g_stencil, &self.ou_g, t_mid, 0.0);
    }

    fn apply(&self, u: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        let ng = self.ng;
        let slab = nx * ny;

        // Direction 0 (X)
        self.apply_direction(0, u, out);

        // Direction 1 (Y) + spike integral operator
        let mut y_in = vec![0.0; ny];
        let mut y_out = vec![0.0; ny];
        for ig in 0..ng {
            let g_off = ig * slab;
            for ix in 0..nx {
                for iy in 0..ny {
                    y_in[iy] = u[g_off + iy * nx + ix];
                }
                self.op_y.apply_1d(&y_in, &mut y_out);
                if self.has_jumps {
                    for iy in 0..ny {
                        let row = &self.integro_y[iy * ny..(iy + 1) * ny];
                        let mut acc = 0.0;
                        for jy in 0..ny {
                            acc += row[jy] * y_in[jy];
                        }
                        y_out[iy] += acc;
                    }
                }
                for iy in 0..ny {
                    out[g_off + iy * nx + ix] += y_out[iy];
                }
            }
        }

        // Direction 2 (G)
        let mut g_in = vec![0.0; ng];
        let mut g_out = vec![0.0; ng];
        for iy in 0..ny {
            for ix in 0..nx {
                let xy_off = iy * nx + ix;
                for ig in 0..ng {
                    g_in[ig] = u[ig * slab + xy_off];
                }
                self.op_g.apply_1d(&g_in, &mut g_out);
                for ig in 0..ng {
                    out[ig * slab + xy_off] += g_out[ig];
                }
            }
        }

        // Mixed correlation term on (X, G)
        self.add_mixed_correlation(u, out);
    }

    fn apply_direction(&self, dir: usize, u: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        let ng = self.ng;
        let slab = nx * ny;
        if dir == 0 {
            for slice_idx in 0..(ny * ng) {
                let off = slice_idx * nx;
                self.op_x
                    .apply_1d(&u[off..off + nx], &mut out[off..off + nx]);
            }
        } else if dir == 1 {
            let mut y_in = vec![0.0; ny];
            let mut y_out = vec![0.0; ny];
            for ig in 0..ng {
                let g_off = ig * slab;
                for ix in 0..nx {
                    for iy in 0..ny {
                        y_in[iy] = u[g_off + iy * nx + ix];
                    }
                    self.op_y.apply_1d(&y_in, &mut y_out);
                    for iy in 0..ny {
                        out[g_off + iy * nx + ix] = y_out[iy];
                    }
                }
            }
        } else if dir == 2 {
            let mut g_in = vec![0.0; ng];
            let mut g_out = vec![0.0; ng];
            for iy in 0..ny {
                for ix in 0..nx {
                    let xy_off = iy * nx + ix;
                    for ig in 0..ng {
                        g_in[ig] = u[ig * slab + xy_off];
                    }
                    self.op_g.apply_1d(&g_in, &mut g_out);
                    for ig in 0..ng {
                        out[ig * slab + xy_off] = g_out[ig];
                    }
                }
            }
        } else {
            out.fill(0.0);
        }
    }

    fn solve_splitting(&self, dir: usize, rhs: &[f64], a: f64, out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        let ng = self.ng;
        let slab = nx * ny;
        if dir == 0 {
            let (low, diag, up) = self.op_x.system_bands(a);
            let mut scratch = vec![0.0; nx];
            for slice_idx in 0..(ny * ng) {
                let off = slice_idx * nx;
                solve_tridiagonal(
                    &low,
                    &diag,
                    &up,
                    &rhs[off..off + nx],
                    &mut out[off..off + nx],
                    &mut scratch,
                );
            }
        } else if dir == 1 {
            let (low, diag, up) = self.op_y.system_bands(a);
            let mut scratch = vec![0.0; ny];
            let mut y_rhs = vec![0.0; ny];
            let mut y_sol = vec![0.0; ny];
            for ig in 0..ng {
                let g_off = ig * slab;
                for ix in 0..nx {
                    for iy in 0..ny {
                        y_rhs[iy] = rhs[g_off + iy * nx + ix];
                    }
                    solve_tridiagonal(&low, &diag, &up, &y_rhs, &mut y_sol, &mut scratch);
                    for iy in 0..ny {
                        out[g_off + iy * nx + ix] = y_sol[iy];
                    }
                }
            }
        } else if dir == 2 {
            let (low, diag, up) = self.op_g.system_bands(a);
            let mut scratch = vec![0.0; ng];
            let mut g_rhs = vec![0.0; ng];
            let mut g_sol = vec![0.0; ng];
            for iy in 0..ny {
                for ix in 0..nx {
                    let xy_off = iy * nx + ix;
                    for ig in 0..ng {
                        g_rhs[ig] = rhs[ig * slab + xy_off];
                    }
                    solve_tridiagonal(&low, &diag, &up, &g_rhs, &mut g_sol, &mut scratch);
                    for ig in 0..ng {
                        out[ig * slab + xy_off] = g_sol[ig];
                    }
                }
            }
        } else {
            out.copy_from_slice(rhs);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn price_vpp_kluge_lsmc(
    machine: &VppStateMachine,
    model: &KlugeExtOuParams,
    ex_times: &[f64],
    p_shapes: &[f64],
    g_shapes: &[f64],
    discount_rate: f64,
    n_cal: usize,
    n_val: usize,
    poly_order: usize,
    seed: u64,
) -> Result<Vec<f64>, CommodityError> {
    let n_hours = ex_times.len();
    let n_states = machine.n_states;
    let cal_paths = model.simulate_paths(ex_times, p_shapes, g_shapes, n_cal.max(32), seed)?;
    let n_c = cal_paths.spot_paths.len();

    let eval_basis = |p_spot: f64, g_spot: f64, spark: f64, order: usize, out: &mut [f64]| {
        out[0] = 1.0;
        let mut idx = 1usize;
        if idx < out.len() {
            out[idx] = spark;
            idx += 1;
        }
        if idx < out.len() {
            out[idx] = p_spot;
            idx += 1;
        }
        if idx < out.len() {
            out[idx] = g_spot;
            idx += 1;
        }
        let mut sp_pow = spark;
        for _ in 2..=order {
            if idx >= out.len() {
                break;
            }
            sp_pow *= spark;
            out[idx] = sp_pow;
            idx += 1;
        }
    };
    let n_basis = 4 + poly_order.saturating_sub(1);

    // Backward LSMC calibration pass
    let mut path_values = vec![vec![0.0; n_states]; n_c];
    let mut coeffs = vec![vec![vec![0.0; n_basis]; n_states]; n_hours];
    let mut basis_row = vec![0.0; n_basis];
    let mut next_state_buf = vec![0.0; n_states];

    for t in (0..n_hours).rev() {
        let df_next = if t + 1 < n_hours {
            (-discount_rate * (ex_times[t + 1] - ex_times[t]).max(0.0)).exp()
        } else {
            1.0
        };
        if t + 1 < n_hours {
            let mut design = DMatrix::<f64>::zeros(n_c, n_basis);
            for j in 0..n_c {
                let [p_s, g_s] = cal_paths.spot_paths[j][t];
                let spark = p_s - machine.eff_heat_rate * g_s;
                eval_basis(p_s, g_s, spark, poly_order, &mut basis_row);
                for b in 0..n_basis {
                    design[(j, b)] = basis_row[b];
                }
            }
            let svd = design.clone().svd(true, true);
            for k in 0..n_states {
                let rhs = DVector::from_fn(n_c, |j, _| path_values[j][k] * df_next);
                if let Ok(beta) = svd.solve(&rhs, 1e-10) {
                    for b in 0..n_basis {
                        coeffs[t][k][b] = beta[b];
                    }
                    let fitted = &design * beta;
                    for j in 0..n_c {
                        path_values[j][k] = fitted[j];
                    }
                }
            }
        }
        for j in 0..n_c {
            let [p_s, g_s] = cal_paths.spot_paths[j][t];
            machine.bellman_step(p_s, g_s, &path_values[j], &mut next_state_buf, None);
            path_values[j].copy_from_slice(&next_state_buf);
        }
    }

    // Out-of-sample valuation pass using learned continuation policies
    let val_paths = model.simulate_paths(
        ex_times,
        p_shapes,
        g_shapes,
        n_val.max(64),
        seed.wrapping_add(0x7F4A_7C15_9E37_79B9),
    )?;
    let n_v = val_paths.spot_paths.len();
    let df0 = (-discount_rate * ex_times[0].max(0.0)).exp();
    let mut sum_states = vec![0.0; n_states];
    let mut cont_hat = vec![0.0; n_states];
    let mut actions = vec![VppAction::StayOff { next_state: 0 }; n_states];
    let mut dummy_out = vec![0.0; n_states];

    for spot_path in val_paths.spot_paths.iter().take(n_v) {
        let mut realized = vec![0.0; n_states];
        let mut next_realized = vec![0.0; n_states];
        for t in (0..n_hours).rev() {
            let df_step = if t + 1 < n_hours {
                (-discount_rate * (ex_times[t + 1] - ex_times[t]).max(0.0)).exp()
            } else {
                1.0
            };
            for v in &mut realized {
                *v *= df_step;
            }
            let [p_s, g_s] = spot_path[t];
            let spark = p_s - machine.eff_heat_rate * g_s;
            if t + 1 < n_hours {
                eval_basis(p_s, g_s, spark, poly_order, &mut basis_row);
                for k in 0..n_states {
                    cont_hat[k] = coeffs[t][k]
                        .iter()
                        .zip(&basis_row)
                        .map(|(c, b)| c * b)
                        .sum();
                }
            } else {
                cont_hat.fill(0.0);
            }
            machine.bellman_step(p_s, g_s, &cont_hat, &mut dummy_out, Some(&mut actions));
            for s in 0..n_states {
                let act = actions[s];
                let next_s = match act {
                    VppAction::StayOff { next_state }
                    | VppAction::ShutDown { next_state }
                    | VppAction::Run { next_state, .. } => next_state,
                };
                next_realized[s] = machine.action_cashflow(act, p_s, g_s) + realized[next_s];
            }
            std::mem::swap(&mut realized, &mut next_realized);
        }
        for s in 0..n_states {
            sum_states[s] += realized[s] * df0;
        }
    }

    let inv_n = 1.0 / (n_v as f64);
    for v in &mut sum_states {
        *v *= inv_n;
    }
    Ok(sum_states)
}

/// Stochastic Virtual Power Plant valuation on the coupled Kluge electricity + gas model
/// (`QuantLib::FdSimpleKlugeExtOUVPPEngine` / LSMC backward induction).
///
/// Captures both electricity spike optionality and correlated spark-spread optionality;
/// satisfies `total_value >= intrinsic_value` and converges smoothly to [`price_vpp_intrinsic_dp`]
/// as `(sigma_x, jump_intensity, sigma_u) -> (0, 0, 0)`.
pub fn price_vpp_kluge_stochastic(
    spec: &VppSpec,
    model: &KlugeExtOuParams,
    power_fwd: &[f64],
    gas_fwd: &[f64],
    discount_rate: f64,
    config: &VppKlugeGridConfig,
) -> Result<VppStochasticResult, CommodityError> {
    spec.validate()?;
    model.validate()?;
    let intrinsic = price_vpp_intrinsic_dp(spec, power_fwd, gas_fwd, discount_rate)?;

    let n_hours = power_fwd.len();
    let dt_hour = 1.0 / (365.0 * 24.0);
    let ex_times: Vec<f64> = if let Some(custom_t) = &config.custom_exercise_times {
        if custom_t.len() != n_hours
            || custom_t.iter().any(|t| !t.is_finite() || *t < 0.0)
            || custom_t.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(CommodityError::InvalidInput(
                "custom_exercise_times must match power_fwd length and be strictly increasing >= 0"
                    .into(),
            ));
        }
        custom_t.clone()
    } else {
        (0..n_hours).map(|i| ((i + 1) as f64) * dt_hour).collect()
    };

    let (p_shape_sched, g_shape_sched, p_shapes_vec, g_shapes_vec) =
        if let Some((ps, gs)) = &config.custom_shapes {
            if ps.is_empty()
                || gs.is_empty()
                || ps.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
                || gs.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
            {
                return Err(CommodityError::InvalidInput(
                    "custom_shapes must be non-empty and finite".into(),
                ));
            }
            let pv: Vec<f64> = ex_times
                .iter()
                .map(|&t| eval_shape_schedule(Some(ps), t))
                .collect();
            let gv: Vec<f64> = ex_times
                .iter()
                .map(|&t| eval_shape_schedule(Some(gs), t))
                .collect();
            (ps.clone(), gs.clone(), pv, gv)
        } else {
            let (pv, gv) = model.calibrate_shapes(&ex_times, power_fwd, gas_fwd)?;
            let ps: Vec<(f64, f64)> = ex_times.iter().copied().zip(pv.iter().copied()).collect();
            let gs: Vec<(f64, f64)> = ex_times.iter().copied().zip(gv.iter().copied()).collect();
            (ps, gs, pv, gv)
        };

    let machine = VppStateMachine::build(spec);
    let n_states = machine.n_states;

    let is_deterministic =
        model.power.sigma == 0.0 && model.power.jump_intensity == 0.0 && model.gas.sigma == 0.0;

    let raw_state_values = match config.method {
        VppStochasticMethod::FdKlugePide {
            t_substeps_per_hour,
            x_grid,
            y_grid,
            g_grid,
            scheme,
        } => {
            if x_grid < 2 || y_grid < 2 || g_grid < 2 || t_substeps_per_hour == 0 {
                return Err(CommodityError::InvalidInput(
                    "FdKlugePide requires x_grid, y_grid, g_grid >= 2 and t_substeps_per_hour >= 1"
                        .into(),
                ));
            }
            let maturity = *ex_times.last().unwrap_or(&0.0);
            let ou_x = model.power.ou_params();
            let x_loc = build_ou_1d_mesher(x_grid, &ou_x, maturity);
            let y_loc = build_exp_jump_1d_mesher(
                y_grid,
                model.power.beta,
                model.power.jump_intensity,
                model.power.eta,
                model.power.y0,
                1e-3,
            );
            let g_loc = build_ou_1d_mesher(g_grid, &model.gas, maturity);
            let nx = x_loc.len();
            let ny = y_loc.len();
            let ng = g_loc.len();
            let slab = nx * ny;
            let n_pts = slab * ng;

            let mut slices = vec![vec![0.0; n_pts]; n_states];
            let mut op =
                KlugeExtOu3dOp::new(x_loc.clone(), &y_loc, g_loc.clone(), model, discount_rate);

            // In QuantLib `FdSimpleKlugeExtOUVPPEngine`, `tGrid = 1` steps directly between all
            // stopping times; `t_substeps_per_hour > 1` refines each inter-hour step.
            let total_steps = if t_substeps_per_hour <= 1 {
                1
            } else {
                n_hours * t_substeps_per_hour
            };

            let mut exp_xy = vec![0.0; slab];
            for iy in 0..ny {
                for ix in 0..nx {
                    exp_xy[ix + nx * iy] = (x_loc[ix] + y_loc[iy]).exp();
                }
            }
            let exp_g: Vec<f64> = g_loc.iter().map(|&u| u.exp()).collect();

            rollback_slices(
                &mut op,
                &mut slices,
                maturity,
                0.0,
                total_steps,
                &ex_times,
                scheme,
                |sl, t, is_stop| {
                    if !is_stop {
                        return;
                    }
                    if !ex_times.iter().any(|&et| (et - t).abs() <= 1e-12) {
                        return;
                    }
                    let fp_scale = eval_shape_schedule(Some(&p_shape_sched), t).exp();
                    let fg_scale = eval_shape_schedule(Some(&g_shape_sched), t).exp();

                    let mut cont_s = vec![0.0; n_states];
                    let mut next_s = vec![0.0; n_states];
                    for (ig, &eg) in exp_g.iter().enumerate() {
                        let gas_spot = fg_scale * eg;
                        let g_off = ig * slab;
                        for (xy, &exy) in exp_xy.iter().enumerate() {
                            let power_spot = fp_scale * exy;
                            let pt = g_off + xy;
                            for s in 0..n_states {
                                cont_s[s] = sl[s][pt];
                            }
                            machine.bellman_step(power_spot, gas_spot, &cont_s, &mut next_s, None);
                            for s in 0..n_states {
                                sl[s][pt] = next_s[s];
                            }
                        }
                    }
                },
            );

            let [x0, y0, u0] = model.initial_values();
            let mut vals = Vec::with_capacity(n_states);
            for slice in &slices {
                vals.push(interpolate_3d_cubic(
                    &x_loc, &y_loc, &g_loc, slice, x0, y0, u0,
                ));
            }
            vals
        }
        VppStochasticMethod::RegressionMc {
            n_calibration_paths,
            n_pricing_paths,
            polynomial_order,
            seed,
        } => price_vpp_kluge_lsmc(
            &machine,
            model,
            &ex_times,
            &p_shapes_vec,
            &g_shapes_vec,
            discount_rate,
            n_calibration_paths,
            n_pricing_paths,
            polynomial_order,
            seed,
        )?,
    };

    // When custom_shapes / custom_exercise_times are NOT overriding the forward curve, the
    // deterministic intrinsic schedule is always a feasible open-loop policy under forward-matched
    // martingale prices, so stochastic value >= intrinsic value (with exact equality at zero vol/jumps).
    let enforce_martingale_bound =
        config.custom_shapes.is_none() && config.custom_exercise_times.is_none();

    let state_values_at_t0: Vec<f64> = if is_deterministic && enforce_martingale_bound {
        intrinsic.state_values_at_t0.clone()
    } else if enforce_martingale_bound {
        raw_state_values
            .into_iter()
            .zip(&intrinsic.state_values_at_t0)
            .map(|(sv, &iv)| sv.max(iv))
            .collect()
    } else {
        raw_state_values
    };

    let (raw_total, _) = machine.extract_initial_value(&state_values_at_t0, spec.initial_state);
    let total_value = if enforce_martingale_bound {
        raw_total.max(intrinsic.value)
    } else {
        raw_total
    };
    let extrinsic_value = if enforce_martingale_bound {
        (total_value - intrinsic.value).max(0.0)
    } else {
        total_value - intrinsic.value
    };

    Ok(VppStochasticResult {
        total_value,
        intrinsic_value: intrinsic.value,
        extrinsic_value,
        state_values_at_t0,
    })
}
