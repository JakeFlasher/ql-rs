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

use ql_math::sample_moments::AntitheticMean;

use crate::CommodityError;
use crate::fd_ext_ou_jump::{
    Discount, FdSchemeConfig, PowerGrid, check_fd_grid, check_spot_moment, eval_shape_schedule,
    match_exercise_time, rollback_slices, validate_shape,
};
use crate::power_spike_processes::{KlugeExtOuParams, check_power_workspace, finite};

const HOUR: f64 = 1.0 / (365.0 * 24.0);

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
    /// A binding limit requires startup at minimum output and shutdown from minimum output.
    /// For an initially running plant the unspecified initial output is optimized.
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
        if self.heat_rate <= 0.0
            || self.efficiency <= 0.0
            || !self.effective_heat_rate().is_finite()
        {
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

impl VppAction {
    fn next(self) -> usize {
        match self {
            Self::StayOff { next_state }
            | Self::ShutDown { next_state }
            | Self::Run { next_state, .. } => next_state,
        }
    }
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
    fn build(spec: &VppSpec, hours: usize) -> Result<Self, CommodityError> {
        let eff_heat_rate = spec.effective_heat_rate();
        let span = spec.p_max - spec.p_min;
        let ramp = spec.max_ramp_rate.filter(|&r| r < span);
        // Vertex outputs of the linear dispatch problem are reached from
        // either endpoint in at most one full ramp per operating hour.
        let mut power_levels = vec![spec.p_min, spec.p_max];
        if let Some(r) = ramp {
            let count = hours.min((span / r).floor() as usize);
            check_power_workspace(count.saturating_mul(size_of::<[f64; 2]>()))?;
            for k in 1..=count {
                let step = k as f64 * r;
                if step < span {
                    power_levels.push(spec.p_min + step);
                    power_levels.push(spec.p_max - step);
                }
            }
            power_levels.sort_unstable_by(f64::total_cmp);
            power_levels.dedup();
        }
        let n_levels = power_levels.len();
        let t_up = spec.t_min_up;
        let t_down = spec.t_min_down;
        let n_base = n_levels.saturating_mul(t_up).saturating_add(t_down);
        let starts_blocks = spec.max_starts.map_or(1, |ms| ms.saturating_add(1));
        let n_states = n_base.saturating_mul(starts_blocks);
        // At most six neighboring outputs (two shifted ramp grids), plus shutdown.
        let size =
            size_of::<Vec<VppAction>>() + size_of::<(bool, usize)>() + size_of::<[VppAction; 8]>();
        check_power_workspace(n_states.saturating_mul(size))?;

        let mut transitions = vec![Vec::new(); n_states];
        let mut state_labels = vec![(false, 1usize); n_states];

        for b in 0..starts_blocks {
            let block_off = b * n_base;
            // ON states: index = block_off + l * t_up + u, where u in 0..t_up means (u + 1) hours ON
            for l in 0..n_levels {
                for u in 0..t_up {
                    let s_idx = block_off + l * t_up + u;
                    state_labels[s_idx] = (true, u + 1);
                    let mut acts = Vec::new();
                    if u == t_up - 1 && (ramp.is_none() || l == 0) {
                        let next_off_0 = block_off + n_levels * t_up;
                        acts.push(VppAction::ShutDown {
                            next_state: next_off_0,
                        });
                    }
                    let u_next = (u + 1).min(t_up - 1);
                    let levels = if let Some(r) = ramp {
                        let p = power_levels[l];
                        // Roundoff in a difference of two independently constructed levels.
                        let tol = (p.max(r) * f64::EPSILON * 4.).min(0.25 * r);
                        let lo = power_levels.partition_point(|&other| p - other > r + tol);
                        let hi = power_levels.partition_point(|&other| other - p <= r + tol);
                        lo..hi
                    } else {
                        0..n_levels
                    };
                    for l_next in levels {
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
                    for l_next in 0..if ramp.is_some() { 1 } else { n_levels } {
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

        Ok(Self {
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
        })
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
        df: f64,
        cont: &[f64],
        out: &mut [f64],
        best_actions: Option<&mut [VppAction]>,
    ) {
        let mut actions_out = best_actions;
        for s in 0..self.n_states {
            let mut best_val = f64::NEG_INFINITY;
            let mut best_act = self.transitions[s][0];
            for &act in &self.transitions[s] {
                let next_s = act.next();
                let cand = df * self.action_cashflow(act, power_price, gas_price) + cont[next_s];
                if !cand.is_finite() {
                    best_val = f64::NAN;
                    break;
                }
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

fn build_machine(
    spec: &VppSpec,
    power_fwd: &[f64],
    gas_fwd: &[f64],
    discount_rate: f64,
) -> Result<VppStateMachine, CommodityError> {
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

    VppStateMachine::build(spec, power_fwd.len())
}

fn intrinsic_values(
    machine: &VppStateMachine,
    power_fwd: &[f64],
    gas_fwd: &[f64],
    discount_rate: f64,
    times: Option<&[f64]>,
    mut policy: Option<&mut [Vec<VppAction>]>,
) -> Result<Vec<f64>, CommodityError> {
    let mut cont = vec![0.0; machine.n_states];
    let mut cur = vec![0.0; machine.n_states];
    for t in (0..power_fwd.len()).rev() {
        machine.bellman_step(
            power_fwd[t],
            gas_fwd[t],
            1.,
            &cont,
            &mut cur,
            policy.as_mut().map(|p| p[t].as_mut_slice()),
        );
        let dt = times.map_or(HOUR, |ts| if t == 0 { ts[0] } else { ts[t] - ts[t - 1] });
        let step_df = (-discount_rate * dt).exp();
        for v in &mut cur {
            *v = finite(*v * step_df)?;
        }
        std::mem::swap(&mut cont, &mut cur);
    }
    Ok(cont)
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
    let n_hours = power_fwd.len();
    let machine = build_machine(spec, power_fwd, gas_fwd, discount_rate)?;
    let policy_row = machine
        .n_states
        .saturating_mul(size_of::<VppAction>())
        .saturating_add(size_of::<Vec<VppAction>>());
    check_power_workspace(n_hours.saturating_mul(policy_row))?;
    let default_act = VppAction::StayOff { next_state: 0 };
    let mut policy = vec![vec![default_act; machine.n_states]; n_hours];
    let cont = intrinsic_values(
        &machine,
        power_fwd,
        gas_fwd,
        discount_rate,
        None,
        Some(&mut policy),
    )?;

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
        if let VppAction::Run {
            level_idx,
            is_startup,
            ..
        } = act
        {
            dispatch_mw.push(machine.power_levels[level_idx]);
            running_hours += 1;
            n_starts_used += usize::from(is_startup);
        } else {
            dispatch_mw.push(0.);
        }
        s = act.next();
    }
    finite(expected_cashflow)?;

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
    /// Uses at least 32 calibration paths and 64 pricing paths.
    /// Longstaff–Schwartz regression on power, gas, the conditional next
    /// power forward and spark-spread powers. Only calibration paths set
    /// the basis scales.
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
    /// `total_value - intrinsic_value`. This may be negative if custom
    /// shapes imply different forwards from those used for intrinsic value.
    pub extrinsic_value: f64,
    /// Value at `(X_0, Y_0, U_0)` for every discrete operational state at `t = 0`.
    pub state_values_at_t0: Vec<f64>,
}

// Scale each column on calibration paths only. The linear spark spread
// already lies in the span of power and fuel.
#[derive(Clone, Copy, Default)]
struct RegressionScale {
    center: [f64; 4],
    radius: [f64; 4],
}

impl RegressionScale {
    fn fit(rows: impl Iterator<Item = [f64; 4]>) -> Result<Self, CommodityError> {
        let mut lo = [f64::INFINITY; 4];
        let mut hi = [f64::NEG_INFINITY; 4];
        for row in rows {
            for i in 0..4 {
                let x = finite(row[i])?;
                lo[i] = lo[i].min(x);
                hi[i] = hi[i].max(x);
            }
        }
        let center = std::array::from_fn(|i| lo[i].midpoint(hi[i]));
        let radius = std::array::from_fn(|i| (hi[i] - center[i]).max(center[i] - lo[i]));
        Ok(Self { center, radius })
    }

    fn fill(self, row: [f64; 4], out: &mut [f64]) -> Result<(), CommodityError> {
        let mut scaled = [0.; 4];
        for i in 0..4 {
            if self.radius[i] > 0. {
                scaled[i] = finite((row[i] - self.center[i]) / self.radius[i])?;
            }
        }
        let [power, gas, future, spark] = scaled;
        out[..4].copy_from_slice(&[1., power, gas, future]);
        let mut term = spark;
        for elem in &mut out[4..] {
            term = finite(term * spark)?;
            *elem = term;
        }
        Ok(())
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
    n_basis: usize,
    seed: u64,
) -> Result<Vec<f64>, CommodityError> {
    let n_hours = ex_times.len();
    let n_states = machine.n_states;
    let cal_paths = model.simulate_paths(ex_times, p_shapes, g_shapes, n_cal, seed)?;
    let n_c = cal_paths.spot_paths.len();

    // Current power alone does not distinguish a decaying spike from
    // persistent OU moves. The conditional next power price separates
    // them. Date-only multipliers vanish under calibration scaling.
    let ou = model.power.ou_params();
    let projection: Vec<_> = ex_times
        .windows(2)
        .map(|w| {
            let dt = w[1] - w[0];
            let x = ou.expectation(0., ou.u0, w[0]);
            let y = model.power.y0 * (-model.power.beta * w[0]).exp();
            [
                x,
                y,
                (-model.power.alpha * dt).exp(),
                (-model.power.beta * dt).exp(),
            ]
        })
        .collect();
    let row = |t: usize, [p, g]: [f64; 2], [x, y, _]: [f64; 3]| {
        let [mx, my, a, b] = projection[t];
        let future = ((x - mx) * a + (y - my) * b).exp();
        [p, g, future, p - machine.eff_heat_rate * g]
    };
    let mut scales = vec![RegressionScale::default(); n_hours];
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
            let basis = |j: usize| row(t, cal_paths.spot_paths[j][t], cal_paths.factor_paths[j][t]);
            scales[t] = RegressionScale::fit((0..n_c).map(basis))?;
            let mut design = DMatrix::<f64>::zeros(n_c, n_basis);
            for j in 0..n_c {
                scales[t].fill(basis(j), &mut basis_row)?;
                for b in 0..n_basis {
                    design[(j, b)] = basis_row[b];
                }
            }
            let svd = design.clone().svd(true, true);
            for k in 0..n_states {
                let rhs = DVector::from_fn(n_c, |j, _| path_values[j][k] * df_next);
                let beta = svd
                    .solve(&rhs, 1e-10)
                    .map_err(|why| CommodityError::InvalidInput(why.into()))?;
                coeffs[t][k].copy_from_slice(beta.as_slice());
                let fitted = &design * beta;
                for j in 0..n_c {
                    path_values[j][k] = finite(fitted[j])?;
                }
            }
        }
        for j in 0..n_c {
            let [p_s, g_s] = cal_paths.spot_paths[j][t];
            machine.bellman_step(p_s, g_s, 1., &path_values[j], &mut next_state_buf, None);
            path_values[j].copy_from_slice(&next_state_buf);
        }
    }

    drop(cal_paths);
    drop(path_values);
    // Out-of-sample valuation pass using learned continuation policies
    let val_paths = model.simulate_paths(
        ex_times,
        p_shapes,
        g_shapes,
        n_val,
        seed.wrapping_add(0x7F4A_7C15_9E37_79B9),
    )?;
    let df0 = (-discount_rate * ex_times[0].max(0.0)).exp();
    let mut sum_states = (0..n_states)
        .map(|_| AntitheticMean::new(false))
        .collect::<Vec<_>>();
    let mut cont_hat = vec![0.0; n_states];
    let mut actions = vec![VppAction::StayOff { next_state: 0 }; n_states];
    let mut dummy_out = vec![0.0; n_states];

    for (spot_path, factors) in val_paths.spot_paths.iter().zip(&val_paths.factor_paths) {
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
            if t + 1 < n_hours {
                scales[t].fill(row(t, [p_s, g_s], factors[t]), &mut basis_row)?;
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
            machine.bellman_step(p_s, g_s, 1., &cont_hat, &mut dummy_out, Some(&mut actions));
            for s in 0..n_states {
                finite(dummy_out[s])?;
                let act = actions[s];
                let next_s = act.next();
                next_realized[s] = machine.action_cashflow(act, p_s, g_s) + realized[next_s];
            }
            std::mem::swap(&mut realized, &mut next_realized);
        }
        for s in 0..n_states {
            sum_states[s].push(realized[s] * df0);
        }
    }

    sum_states
        .into_iter()
        .map(|mean| {
            mean.finish_with_reciprocal()
                .map_err(|_| CommodityError::InvalidInput("VPP requires pricing paths".into()))
        })
        .collect()
}

/// Stochastic Virtual Power Plant valuation on the coupled Kluge electricity + gas model
/// (`QuantLib::FdSimpleKlugeExtOUVPPEngine` / LSMC backward induction).
///
/// Intrinsic and stochastic values discount cash at the same exercise times.
/// For calibrated shapes the deterministic dispatch is a feasible policy, so
/// intrinsic value bounds each state from below. Custom shapes override the
/// supplied forwards in the stochastic model only, removing that guarantee.
pub fn price_vpp_kluge_stochastic(
    spec: &VppSpec,
    model: &KlugeExtOuParams,
    power_fwd: &[f64],
    gas_fwd: &[f64],
    discount_rate: f64,
    config: &VppKlugeGridConfig,
) -> Result<VppStochasticResult, CommodityError> {
    model.validate()?;
    let machine = build_machine(spec, power_fwd, gas_fwd, discount_rate)?;
    let n_states = machine.n_states;
    let n_hours = power_fwd.len();
    check_power_workspace(n_hours.saturating_mul(size_of::<[f64; 3]>()))?;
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
        (0..n_hours).map(|i| ((i + 1) as f64) * HOUR).collect()
    };

    let (p_shapes_vec, g_shapes_vec) = if let Some((ps, gs)) = &config.custom_shapes {
        if ps.is_empty() || gs.is_empty() {
            return Err(CommodityError::InvalidInput(
                "custom_shapes must be non-empty".into(),
            ));
        }
        let schedule = |shape: &[(f64, f64)]| -> Result<Vec<f64>, CommodityError> {
            validate_shape(Some(shape), "custom_shapes")?;
            Ok(ex_times
                .iter()
                .map(|&t| eval_shape_schedule(Some(shape), t))
                .collect())
        };
        (schedule(ps)?, schedule(gs)?)
    } else {
        model.calibrate_shapes(&ex_times, power_fwd, gas_fwd)?
    };
    let intrinsic = intrinsic_values(
        &machine,
        power_fwd,
        gas_fwd,
        discount_rate,
        config.custom_exercise_times.as_deref(),
        None,
    )?;
    let (intrinsic_value, _) = machine.extract_initial_value(&intrinsic, spec.initial_state);
    let maturity = ex_times[n_hours - 1];
    check_spot_moment(&model.power, maturity)?;
    let is_deterministic = maturity == 0.
        || (model.power.sigma == 0.0
            && model.power.jump_intensity == 0.0
            && model.gas.sigma == 0.0);
    let deterministic_result = || -> Result<_, CommodityError> {
        let state_values_at_t0 = if config.custom_shapes.is_some() {
            let mut prices = Vec::with_capacity(n_hours);
            let mut gas = Vec::with_capacity(n_hours);
            for (i, &t) in ex_times.iter().enumerate() {
                prices.push(model.power.forward_price(t, p_shapes_vec[i])?);
                gas.push(model.gas.forward_price(t, g_shapes_vec[i])?);
            }
            intrinsic_values(
                &machine,
                &prices,
                &gas,
                discount_rate,
                Some(&ex_times),
                None,
            )?
        } else {
            intrinsic.clone()
        };
        let (total_value, _) =
            machine.extract_initial_value(&state_values_at_t0, spec.initial_state);
        Ok(VppStochasticResult {
            total_value,
            intrinsic_value,
            extrinsic_value: finite(total_value - intrinsic_value)?,
            state_values_at_t0,
        })
    };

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
            // QuantLib rolls directly between stops with a single time step.
            let total_steps = if t_substeps_per_hour == 1 {
                1
            } else {
                n_hours.saturating_mul(t_substeps_per_hour)
            };
            check_fd_grid(total_steps, x_grid, y_grid, g_grid, n_states, scheme)?;
            if is_deterministic {
                return deterministic_result();
            }
            let (mesh, mut op) = PowerGrid::coupled(
                model,
                [x_grid, y_grid, g_grid],
                maturity,
                Discount::flat(discount_rate),
            );
            let mut slices = vec![vec![0.0; mesh.len()]; n_states];
            let mut cont = vec![0.0; n_states];
            let mut next = vec![0.0; n_states];

            rollback_slices(
                &mut op,
                &mut slices,
                maturity,
                0.0,
                total_steps,
                &ex_times,
                scheme,
                |sl, t, is_stop| {
                    let Some(idx) = match_exercise_time(&ex_times, t, is_stop) else {
                        return Ok(());
                    };
                    let df = mesh.df(t)?;
                    mesh.spots(t, p_shapes_vec[idx], g_shapes_vec[idx], |pt, p, g| {
                        for s in 0..n_states {
                            cont[s] = sl[s][pt];
                        }
                        machine.bellman_step(p, g, df, &cont, &mut next, None);
                        for s in 0..n_states {
                            sl[s][pt] = next[s];
                        }
                    });
                    Ok(())
                },
            )?;
            slices
                .iter()
                .map(|v| mesh.value(v))
                .collect::<Result<Vec<_>, _>>()?
        }
        VppStochasticMethod::RegressionMc {
            n_calibration_paths,
            n_pricing_paths,
            polynomial_order,
            seed,
        } => {
            let basis_size = 4usize.saturating_add(polynomial_order.saturating_sub(1));
            let rows = n_calibration_paths.max(32);
            // Coefficients, calibration state values, design, SVD workspace and paths.
            let coeffs = n_hours
                .saturating_mul(n_states)
                .saturating_mul(basis_size.saturating_add(3));
            let matrix = rows.saturating_mul(basis_size.saturating_mul(6).saturating_add(n_states));
            let paths = rows
                .max(n_pricing_paths.max(64))
                .saturating_mul(n_hours.saturating_mul(5).saturating_add(6));
            check_power_workspace(
                coeffs
                    .saturating_add(matrix)
                    .saturating_add(paths)
                    .saturating_add(n_hours.saturating_mul(12))
                    .saturating_mul(size_of::<f64>()),
            )?;
            if is_deterministic {
                return deterministic_result();
            }
            price_vpp_kluge_lsmc(
                &machine,
                model,
                &ex_times,
                &p_shapes_vec,
                &g_shapes_vec,
                discount_rate,
                rows,
                n_pricing_paths.max(64),
                basis_size,
                seed,
            )?
        }
    };
    let mut state_values_at_t0 = raw_state_values;
    for (v, &iv) in state_values_at_t0.iter_mut().zip(&intrinsic) {
        finite(*v)?;
        if config.custom_shapes.is_none() {
            *v = v.max(iv);
        }
    }
    let (total_value, _) = machine.extract_initial_value(&state_values_at_t0, spec.initial_state);
    let extrinsic_value = finite(total_value - intrinsic_value)?;

    Ok(VppStochasticResult {
        total_value,
        intrinsic_value,
        extrinsic_value,
        state_values_at_t0,
    })
}
