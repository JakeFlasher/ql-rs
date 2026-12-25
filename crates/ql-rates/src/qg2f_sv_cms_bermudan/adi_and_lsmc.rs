//! 3D $(x_1, x_2, V)$ Hundsdorfer-Verwer ADI PDE solver and 6-state
//! $(x_1, x_2, y_{11}, y_{12}, y_{22}, V)$ 8-lane SIMD (`F64x8` / `TapeVar8`)
//! smooth-QE Monte Carlo, 2-pass out-of-sample LSMC, and Andersen-Broadie
//! martingale dual upper-bound engines for [`Qg2fSvModel`].

use super::{DualCurveSwapLegs, Qg2fSvError, Qg2fSvModel, checked_df, validate_swap_schedule};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::solve_tridiagonal;

// ---------------------------------------------------------------------------
// 1. Product Specifications & Configuration Structs (with Explicit Safety Caps)
// ---------------------------------------------------------------------------

/// Configuration for the 3D `(x_1, x_2, V)` Hundsdorfer-Verwer ADI PDE solver with
/// analytical $2 \times 2$ Lyapunov closure $\bar Y(t)$, Rannacher damping, and
/// explicit grid/work safety caps.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvAdiConfig {
    /// Spatial nodes in factor `x_1` (odd recommended so `x_1 = 0` is an exact node).
    pub n_x1: usize,
    /// Spatial nodes in factor `x_2` (odd recommended so `x_2 = 0` is an exact node).
    pub n_x2: usize,
    /// Spatial nodes in CIR variance `V`.
    pub n_v: usize,
    /// Backward time steps per year.
    pub time_steps_per_year: usize,
    /// Minimum total time steps across the pricing horizon.
    pub min_time_steps: usize,
    /// Number of Rannacher implicit-Euler half-steps at terminal maturity and each obstacle date.
    pub rannacher_steps: usize,
    /// Half-width of the `x_1`-grid in terminal standard deviations.
    pub x1_std_width: f64,
    /// Half-width of the `x_2`-grid in terminal standard deviations.
    pub x2_std_width: f64,
    /// Relative sinh clustering parameter in `x_1` and `x_2` around `0`.
    pub x_clustering: f64,
    /// Absolute sinh clustering parameter in `V` around `V_0`.
    pub v_clustering: f64,
    /// Hundsdorfer-Verwer implicit parameter `theta` (default `0.5 + sqrt(3)/6`).
    pub hv_theta: f64,
    /// Hundsdorfer-Verwer corrector weight `mu` (default `0.5`).
    pub hv_mu: f64,
    /// Hard cap on total 3D spatial grid nodes `n_x1 * n_x2 * n_v`.
    pub max_grid_nodes: usize,
    /// Hard cap on total backward time steps.
    pub max_time_steps: usize,
    /// Hard cap on total space-time work `n_x1 * n_x2 * n_v * n_time_steps`.
    pub max_work_ops: usize,
}

impl Default for Qg2fSvAdiConfig {
    fn default() -> Self {
        Self {
            n_x1: 25,
            n_x2: 21,
            n_v: 13,
            time_steps_per_year: 16,
            min_time_steps: 16,
            rannacher_steps: 2,
            x1_std_width: 5.5,
            x2_std_width: 5.5,
            x_clustering: 0.30,
            v_clustering: 0.40,
            hv_theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            hv_mu: 0.5,
            max_grid_nodes: 250_000,
            max_time_steps: 2_000,
            max_work_ops: 50_000_000,
        }
    }
}

impl Qg2fSvAdiConfig {
    fn validate(&self) -> Result<usize, Qg2fSvError> {
        if self.n_x1 < 5
            || self.n_x2 < 5
            || self.n_v < 5
            || self.time_steps_per_year == 0
            || self.min_time_steps == 0
            || !self.x1_std_width.is_finite()
            || self.x1_std_width <= 1.0
            || !self.x2_std_width.is_finite()
            || self.x2_std_width <= 1.0
            || !self.x_clustering.is_finite()
            || self.x_clustering <= 0.0
            || !self.v_clustering.is_finite()
            || self.v_clustering <= 0.0
            || !self.hv_theta.is_finite()
            || self.hv_theta <= 0.0
            || self.hv_theta > 1.0
            || !self.hv_mu.is_finite()
            || !(0.0..=1.0).contains(&self.hv_mu)
            || self.max_grid_nodes == 0
            || self.max_time_steps == 0
            || self.max_work_ops == 0
        {
            return Err(Qg2fSvError::InvalidParameter("invalid Qg2fSvAdiConfig"));
        }
        let nodes = self
            .n_x1
            .checked_mul(self.n_x2)
            .and_then(|v| v.checked_mul(self.n_v))
            .ok_or_else(|| Qg2fSvError::WorkLimitExceeded("3D grid node count overflow".into()))?;
        if nodes > self.max_grid_nodes {
            return Err(Qg2fSvError::WorkLimitExceeded(format!(
                "3D ADI grid nodes ({nodes}) exceed max_grid_nodes ({})",
                self.max_grid_nodes
            )));
        }
        Ok(nodes)
    }

    fn check_work(&self, nodes: usize, n_steps: usize) -> Result<(), Qg2fSvError> {
        if n_steps > self.max_time_steps {
            return Err(Qg2fSvError::WorkLimitExceeded(format!(
                "3D ADI time steps ({n_steps}) exceed max_time_steps ({})",
                self.max_time_steps
            )));
        }
        let work = nodes.checked_mul(n_steps).ok_or_else(|| {
            Qg2fSvError::WorkLimitExceeded("3D ADI space-time work overflow".into())
        })?;
        if work > self.max_work_ops {
            return Err(Qg2fSvError::WorkLimitExceeded(format!(
                "3D ADI space-time work ({work}) exceeds max_work_ops ({})",
                self.max_work_ops
            )));
        }
        Ok(())
    }
}

/// Specification for a single-rate CMS or CMS-spread coupon/caplet/floorlet
/// paying at `payment_time >= fixing_time` on `Z = gearing_1 * S_1 - gearing_2 * S_2 + margin`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvCmsSpreadSpec<T: Real = f64> {
    pub notional: T,
    pub fixing_time: f64,
    pub payment_time: f64,
    pub accrual_factor: f64,
    pub swap_times_1: Vec<f64>,
    pub swap_times_2: Option<Vec<f64>>,
    pub gearing_1: T,
    pub gearing_2: T,
    pub margin: T,
    pub strike: T,
    pub is_cap: bool,
}

impl<T: Real> Qg2fSvCmsSpreadSpec<T> {
    /// Convenience constructor for a single-rate CMS coupon / caplet / floorlet.
    pub fn single_rate(
        notional: T,
        fixing_time: f64,
        payment_time: f64,
        accrual_factor: f64,
        swap_times: Vec<f64>,
        strike: T,
        is_cap: bool,
    ) -> Self {
        Self {
            notional,
            fixing_time,
            payment_time,
            accrual_factor,
            swap_times_1: swap_times,
            swap_times_2: None,
            gearing_1: T::one(),
            gearing_2: T::zero(),
            margin: T::zero(),
            strike,
            is_cap,
        }
    }

    /// Convenience constructor for a CMS-spread (`S_1 - S_2`) coupon / caplet / floorlet.
    #[allow(clippy::too_many_arguments)]
    pub fn spread(
        notional: T,
        fixing_time: f64,
        payment_time: f64,
        accrual_factor: f64,
        swap_times_1: Vec<f64>,
        swap_times_2: Vec<f64>,
        strike: T,
        is_cap: bool,
    ) -> Self {
        Self {
            notional,
            fixing_time,
            payment_time,
            accrual_factor,
            swap_times_1,
            swap_times_2: Some(swap_times_2),
            gearing_1: T::one(),
            gearing_2: T::one(),
            margin: T::zero(),
            strike,
            is_cap,
        }
    }

    pub(super) fn validate(&self) -> Result<(), Qg2fSvError> {
        if ![
            self.notional,
            self.gearing_1,
            self.gearing_2,
            self.margin,
            self.strike,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || self.notional.val() <= 0.0
            || !self.fixing_time.is_finite()
            || self.fixing_time <= 0.0
            || !self.payment_time.is_finite()
            || self.payment_time < self.fixing_time - 1e-12
            || !self.accrual_factor.is_finite()
            || self.accrual_factor <= 0.0
        {
            return Err(Qg2fSvError::InvalidParameter(
                "invalid Qg2fSvCmsSpreadSpec inputs",
            ));
        }
        validate_swap_schedule(self.fixing_time, &self.swap_times_1)?;
        if let Some(ref st2) = self.swap_times_2 {
            validate_swap_schedule(self.fixing_time, st2)?;
        }
        Ok(())
    }
}

/// Valuation report from [`price_qg2f_sv_cms_spread_adi`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvCmsSpreadAdiReport<T: Real = f64> {
    pub forward_swap_rate_1: T,
    pub forward_swap_rate_2: Option<T>,
    pub cms_expected_rate_1: T,
    pub cms_expected_rate_2: Option<T>,
    pub convexity_adjustment_1: T,
    pub convexity_adjustment_2: Option<T>,
    pub cms_coupon_pv: T,
    pub option_pv: T,
    pub caplet_pv: T,
    pub floorlet_pv: T,
    pub discount_factor_pay: T,
}

/// One exercise right for a co-terminal or mid-curve Bermudan swaption.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvBermudanExercise<T: Real = f64> {
    pub exercise_time: f64,
    pub swap_times: Vec<f64>,
    pub strike: T,
}

/// Specification for a 2F+SV Co-Terminal or Mid-Curve Bermudan Swaption.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvBermudanSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub exercises: Vec<Qg2fSvBermudanExercise<T>>,
    pub is_payer: bool,
}

impl<T: Real> Qg2fSvBermudanSwaptionSpec<T> {
    /// Builds a co-terminal Bermudan swaption from exercise times and a single swap schedule.
    pub fn co_terminal(
        notional: T,
        exercise_times: &[f64],
        swap_times: &[f64],
        strike: T,
        is_payer: bool,
    ) -> Result<Self, Qg2fSvError> {
        if exercise_times.is_empty()
            || exercise_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || exercise_times.windows(2).any(|w| w[1] <= w[0])
            || swap_times.len() < 2
            || swap_times.iter().any(|t| !t.is_finite())
            || swap_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(Qg2fSvError::InvalidSchedule(
                "invalid co-terminal Bermudan exercise or swap schedule",
            ));
        }
        let mut exercises = Vec::with_capacity(exercise_times.len());
        for &te in exercise_times {
            let start = swap_times.iter().position(|&ts| ts >= te - 1e-12).ok_or(
                Qg2fSvError::InvalidSchedule("exercise time occurs after final swap date"),
            )?;
            if start + 1 >= swap_times.len() {
                return Err(Qg2fSvError::InvalidSchedule(
                    "exercise time leaves no remaining swap accrual period",
                ));
            }
            exercises.push(Qg2fSvBermudanExercise {
                exercise_time: te,
                swap_times: swap_times[start..].to_vec(),
                strike,
            });
        }
        Ok(Self {
            notional,
            exercises,
            is_payer,
        })
    }

    /// Builds a general or mid-curve Bermudan swaption where each exercise date enters its own swap schedule.
    pub fn mid_curve(
        notional: T,
        exercises: Vec<Qg2fSvBermudanExercise<T>>,
        is_payer: bool,
    ) -> Self {
        Self {
            notional,
            exercises,
            is_payer,
        }
    }

    pub(super) fn validate(&self) -> Result<(), Qg2fSvError> {
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || self.exercises.is_empty()
        {
            return Err(Qg2fSvError::InvalidParameter(
                "invalid Qg2fSvBermudanSwaptionSpec notional or empty exercises",
            ));
        }
        for ex in &self.exercises {
            if !ex.exercise_time.is_finite()
                || ex.exercise_time <= 0.0
                || !ex.strike.all_lanes_finite()
            {
                return Err(Qg2fSvError::InvalidSchedule(
                    "invalid exercise time or strike in Bermudan swaption",
                ));
            }
            validate_swap_schedule(ex.exercise_time, &ex.swap_times)?;
        }
        if self
            .exercises
            .windows(2)
            .any(|w| w[1].exercise_time <= w[0].exercise_time)
        {
            return Err(Qg2fSvError::InvalidSchedule(
                "Bermudan exercise times must be strictly increasing",
            ));
        }
        Ok(())
    }
}

/// Valuation report from [`price_qg2f_sv_bermudan_swaption_adi`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvBermudanAdiReport<T: Real = f64> {
    pub price: T,
    pub n_x1: usize,
    pub n_x2: usize,
    pub n_v: usize,
    pub n_time_steps: usize,
}

/// Single coupon period of a Bermudan Callable CMS Steepener:
/// net rate $\operatorname{clamp}(\alpha_{\mathrm{mem}} C_{k-1} + g_1 S_1 - g_2 S_2 + m, f, c) - r_{\mathrm{fix}}$.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvSteepenerCoupon<T: Real = f64> {
    pub fixing_time: f64,
    pub payment_time: f64,
    pub accrual_factor: f64,
    pub swap_times_1: Vec<f64>,
    pub swap_times_2: Vec<f64>,
    pub gearing_1: T,
    pub gearing_2: T,
    pub margin: T,
    pub floor: T,
    pub cap: T,
    pub fixed_rate: T,
}

/// Specification for a Bermudan Callable CMS Steepener with optional snowball/memory feature.
///
/// At each call index `k_l` in `call_indices` (call date `coupons[k_l].fixing_time`), the
/// option holder may exercise into (or cancel) the remaining steepener swap tail `k >= k_l`.
/// Setting `memory_weight == 0` disables snowball path-dependence and enables 3D HV-ADI pricing.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvBermudanSteepenerSpec<T: Real = f64> {
    pub notional: T,
    pub coupons: Vec<Qg2fSvSteepenerCoupon<T>>,
    /// Strictly increasing indices into `coupons` specifying Bermudan call dates.
    pub call_indices: Vec<usize>,
    /// Memory/snowball weight `alpha_mem in [0, 1]` (`0` = standard non-memory steepener).
    pub memory_weight: T,
    /// Initial running coupon `C_{-1}` used when `memory_weight > 0`.
    pub initial_coupon_rate: T,
    /// Sign of the Bermudan option: `true` = option on receiving steepener coupons (`+net`),
    /// `false` = option on paying steepener coupons (`-net`).
    pub is_receiver_of_steepener: bool,
}

impl<T: Real> Qg2fSvBermudanSteepenerSpec<T> {
    pub(super) fn validate(&self) -> Result<(), Qg2fSvError> {
        if ![self.notional, self.memory_weight, self.initial_coupon_rate]
            .iter()
            .all(Real::all_lanes_finite)
            || self.notional.val() <= 0.0
            || self.memory_weight.val() < 0.0
            || self.memory_weight.val() > 1.0
            || self.coupons.is_empty()
            || self.call_indices.is_empty()
        {
            return Err(Qg2fSvError::InvalidParameter(
                "invalid Qg2fSvBermudanSteepenerSpec",
            ));
        }
        for c in &self.coupons {
            if ![
                c.gearing_1,
                c.gearing_2,
                c.margin,
                c.floor,
                c.cap,
                c.fixed_rate,
            ]
            .iter()
            .all(Real::all_lanes_finite)
                || c.floor.val() > c.cap.val()
                || !c.fixing_time.is_finite()
                || c.fixing_time <= 0.0
                || !c.payment_time.is_finite()
                || c.payment_time < c.fixing_time - 1e-12
                || !c.accrual_factor.is_finite()
                || c.accrual_factor <= 0.0
            {
                return Err(Qg2fSvError::InvalidParameter(
                    "invalid coupon in Qg2fSvBermudanSteepenerSpec",
                ));
            }
            validate_swap_schedule(c.fixing_time, &c.swap_times_1)?;
            validate_swap_schedule(c.fixing_time, &c.swap_times_2)?;
        }
        if self
            .coupons
            .windows(2)
            .any(|w| w[1].fixing_time <= w[0].fixing_time)
        {
            return Err(Qg2fSvError::InvalidSchedule(
                "steepener coupon fixing_times must be strictly increasing",
            ));
        }
        if self.call_indices.iter().any(|&i| i >= self.coupons.len())
            || self.call_indices.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(Qg2fSvError::InvalidSchedule(
                "steepener call_indices must be strictly increasing and in bounds",
            ));
        }
        Ok(())
    }
}

/// Valuation report from [`price_qg2f_sv_bermudan_steepener_adi`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvSteepenerAdiReport<T: Real = f64> {
    pub non_callable_pv: T,
    pub bermudan_option_pv: T,
    pub callable_pv: T,
    pub n_x1: usize,
    pub n_x2: usize,
    pub n_v: usize,
    pub n_time_steps: usize,
}

// ---------------------------------------------------------------------------
// 2. 3D (x_1, x_2, V) Hundsdorfer-Verwer ADI PDE Solver
// ---------------------------------------------------------------------------

struct NonUniformGrid1D {
    nodes: Vec<f64>,
    d1_lo: Vec<f64>,
    d1_di: Vec<f64>,
    d1_up: Vec<f64>,
    d2_lo: Vec<f64>,
    d2_di: Vec<f64>,
    d2_up: Vec<f64>,
}

impl NonUniformGrid1D {
    fn singleton(val: f64) -> Self {
        Self {
            nodes: vec![val],
            d1_lo: vec![0.0],
            d1_di: vec![0.0],
            d1_up: vec![0.0],
            d2_lo: vec![0.0],
            d2_di: vec![0.0],
            d2_up: vec![0.0],
        }
    }

    fn from_nodes(nodes: Vec<f64>) -> Self {
        let n = nodes.len();
        if n <= 1 {
            return Self::singleton(nodes.first().copied().unwrap_or(0.0));
        }
        let mut d1_lo = vec![0.0; n];
        let mut d1_di = vec![0.0; n];
        let mut d1_up = vec![0.0; n];
        let mut d2_lo = vec![0.0; n];
        let mut d2_di = vec![0.0; n];
        let mut d2_up = vec![0.0; n];

        let h0 = nodes[1] - nodes[0];
        d1_di[0] = -1.0 / h0;
        d1_up[0] = 1.0 / h0;

        let hn = nodes[n - 1] - nodes[n - 2];
        d1_lo[n - 1] = -1.0 / hn;
        d1_di[n - 1] = 1.0 / hn;

        for i in 1..n - 1 {
            let hm = nodes[i] - nodes[i - 1];
            let hp = nodes[i + 1] - nodes[i];
            let zm = hm * (hm + hp);
            let z0 = hm * hp;
            let zp = hp * (hm + hp);
            d1_lo[i] = -hp / zm;
            d1_di[i] = (hp - hm) / z0;
            d1_up[i] = hm / zp;
            d2_lo[i] = 2.0 / zm;
            d2_di[i] = -2.0 / z0;
            d2_up[i] = 2.0 / zp;
        }
        Self {
            nodes,
            d1_lo,
            d1_di,
            d1_up,
            d2_lo,
            d2_di,
            d2_up,
        }
    }

    fn build_sinh_x(n_x: usize, x_max: f64, rel_clustering: f64) -> Self {
        let c = (rel_clustering * x_max).max(1e-6);
        let xi_max = (x_max / c).asinh();
        let mut nodes = Vec::with_capacity(n_x);
        for i in 0..n_x {
            let frac = -1.0 + 2.0 * (i as f64) / (n_x - 1) as f64;
            let val = if n_x % 2 == 1 && i == n_x / 2 {
                0.0
            } else {
                c * (frac * xi_max).sinh()
            };
            nodes.push(val);
        }
        Self::from_nodes(nodes)
    }

    fn build_sinh_v(n_v: usize, v_center: f64, v_max: f64, clustering: f64) -> Self {
        let c = clustering.max(1e-4);
        let eta_min = ((0.0 - v_center) / c).asinh();
        let eta_max = ((v_max - v_center) / c).asinh();
        let mut nodes = Vec::with_capacity(n_v);
        for j in 0..n_v {
            let frac = j as f64 / (n_v - 1) as f64;
            let val = if j == 0 {
                0.0
            } else if j + 1 == n_v {
                v_max
            } else {
                let eta = eta_min + frac * (eta_max - eta_min);
                (v_center + c * eta.sinh()).max(0.0)
            };
            nodes.push(val);
        }
        Self::from_nodes(nodes)
    }
}

fn interp_weights_1d_ad<T: Real>(nodes: &[f64], target: T) -> Vec<(usize, T)> {
    let n = nodes.len();
    if n == 1 {
        return vec![(0, T::one())];
    }
    if n == 2 {
        let w1 = (target - nodes[0]) / (nodes[1] - nodes[0]);
        return vec![(0, T::one() - w1), (1, w1)];
    }
    let t_val = target.val();
    let idx = nodes.partition_point(|&v| v <= t_val).saturating_sub(1);
    let i0 = if idx == 0 {
        0
    } else if idx + 2 >= n {
        n - 3
    } else if (t_val - nodes[idx]).abs() <= (nodes[idx + 1] - t_val).abs() {
        idx - 1
    } else {
        idx
    };
    let x0 = nodes[i0];
    let x1 = nodes[i0 + 1];
    let x2 = nodes[i0 + 2];
    let l0 = ((target - x1) * (target - x2)) / ((x0 - x1) * (x0 - x2));
    let l1 = ((target - x0) * (target - x2)) / ((x1 - x0) * (x1 - x2));
    let l2 = ((target - x0) * (target - x1)) / ((x2 - x0) * (x2 - x1));
    vec![(i0, l0), (i0 + 1, l1), (i0 + 2, l2)]
}

struct TridiagLine<T: Real> {
    lo: Vec<T>,
    di: Vec<T>,
    up: Vec<T>,
}

struct AdiWorkspace<T: Real> {
    a0_u: Vec<T>,
    a1_u: Vec<T>,
    a2_u: Vec<T>,
    a3_u: Vec<T>,
    y0: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
    y3: Vec<T>,
    rhs: Vec<T>,
    diff: Vec<T>,
    a0_d: Vec<T>,
    a1_d: Vec<T>,
    a2_d: Vec<T>,
    a3_d: Vec<T>,
}

impl<T: Real> AdiWorkspace<T> {
    fn new(n: usize) -> Self {
        Self {
            a0_u: vec![T::zero(); n],
            a1_u: vec![T::zero(); n],
            a2_u: vec![T::zero(); n],
            a3_u: vec![T::zero(); n],
            y0: vec![T::zero(); n],
            y1: vec![T::zero(); n],
            y2: vec![T::zero(); n],
            y3: vec![T::zero(); n],
            rhs: vec![T::zero(); n],
            diff: vec![T::zero(); n],
            a0_d: vec![T::zero(); n],
            a1_d: vec![T::zero(); n],
            a2_d: vec![T::zero(); n],
            a3_d: vec![T::zero(); n],
        }
    }
}

struct StepOperators3D<T: Real> {
    /// Flattened `(iv * nx2 + i2)` tridiagonal `x_1` lines (length `nv * nx2` when `nx1 > 1`).
    a1_lines: Vec<TridiagLine<T>>,
    /// Flattened `(iv * nx1 + i1)` tridiagonal `x_2` lines (length `nv * nx1` when `nx2 > 1`).
    a2_lines: Vec<TridiagLine<T>>,
    /// Local volatilities `Sigma_1(i1, i2)` and `Sigma_2(i1, i2)` flattened as `i2 * nx1 + i1`.
    loc_vol_1: Vec<T>,
    loc_vol_2: Vec<T>,
}

struct Qg2fSvAdiSolver<T: Real> {
    x1_grid: NonUniformGrid1D,
    x2_grid: NonUniformGrid1D,
    v_grid: NonUniformGrid1D,
    a3: TridiagLine<T>,
    hv_theta: f64,
    hv_mu: f64,
    rannacher_steps: usize,
}

impl<T: Real> Qg2fSvAdiSolver<T> {
    fn new(
        model: &Qg2fSvModel<T>,
        horizon: f64,
        cfg: &Qg2fSvAdiConfig,
    ) -> Result<Self, Qg2fSvError> {
        let y_h = model.lyapunov_y_bar(horizon);
        let th_v = model.theta_v.val();
        let eps_v = model.epsilon_v.val();
        let v0 = model.v0.val();
        let quantize = |raw: f64| -> f64 { 2.0_f64.powf((raw.log2() * 4.0).round() * 0.25) };
        let kurt_boost = (1.0 + 0.5 * eps_v * eps_v / th_v.max(0.25)).sqrt();

        let sigma_1_inactive = model
            .pillars
            .iter()
            .all(|p| p.sigma_1.val() == 0.0 && !p.sigma_1.has_nonzero_derivative_lanes());
        let sigma_2_inactive = model
            .pillars
            .iter()
            .all(|p| p.sigma_2.val() == 0.0 && !p.sigma_2.has_nonzero_derivative_lanes());
        let sv_inactive = eps_v == 0.0
            && (v0 - 1.0).abs() <= 1e-15
            && !model.epsilon_v.has_nonzero_derivative_lanes()
            && !model.v0.has_nonzero_derivative_lanes();

        let x1_grid = if sigma_1_inactive {
            NonUniformGrid1D::singleton(0.0)
        } else {
            let sig1 = y_h[0].val().max(1e-12).sqrt();
            let x1_max = quantize((cfg.x1_std_width * sig1 * kurt_boost).max(0.02));
            NonUniformGrid1D::build_sinh_x(cfg.n_x1, x1_max, cfg.x_clustering)
        };

        let x2_grid = if sigma_2_inactive {
            NonUniformGrid1D::singleton(0.0)
        } else {
            let sig2 = y_h[2].val().max(1e-12).sqrt();
            let x2_max = quantize((cfg.x2_std_width * sig2 * kurt_boost).max(0.02));
            NonUniformGrid1D::build_sinh_x(cfg.n_x2, x2_max, cfg.x_clustering)
        };

        let v_grid = if sv_inactive {
            NonUniformGrid1D::singleton(1.0)
        } else {
            let v_var_h = if th_v > 1e-8 {
                eps_v * eps_v * (1.0 - (-2.0 * th_v * horizon).exp()) / (2.0 * th_v)
            } else {
                eps_v * eps_v * horizon
            };
            let v_max = quantize(
                (v0 + 6.0 * v_var_h.sqrt() + 2.0 * eps_v * eps_v / th_v.max(0.25))
                    .clamp(3.0 * v0.max(1.0), 25.0_f64.max(4.0 * v0)),
            );
            let v_center = quantize(v0.max(0.05)).min(0.5 * v_max);
            NonUniformGrid1D::build_sinh_v(
                cfg.n_v,
                v_center,
                v_max,
                cfg.v_clustering * (v_max / 5.0).max(1.0),
            )
        };

        let nv = v_grid.nodes.len();
        let mut a3_lo = vec![T::zero(); nv];
        let mut a3_di = vec![T::zero(); nv];
        let mut a3_up = vec![T::zero(); nv];
        if nv > 1 {
            let eps2 = model.epsilon_v * model.epsilon_v;
            let h0 = v_grid.nodes[1] - v_grid.nodes[0];
            a3_di[0] = -model.theta_v / h0;
            a3_up[0] = model.theta_v / h0;
            for j in 1..nv - 1 {
                let vj = v_grid.nodes[j];
                let drift = model.theta_v * (1.0 - vj);
                let diff = eps2 * (0.5 * vj);
                let hm = v_grid.nodes[j] - v_grid.nodes[j - 1];
                let hp = v_grid.nodes[j + 1] - v_grid.nodes[j];
                let h_eff = 0.5 * (hm + hp);
                if diff.val() <= 0.5 * drift.val().abs() * h_eff {
                    if drift.val() >= 0.0 {
                        a3_lo[j] = diff * v_grid.d2_lo[j];
                        a3_di[j] = diff * v_grid.d2_di[j] - drift / hp;
                        a3_up[j] = diff * v_grid.d2_up[j] + drift / hp;
                    } else {
                        a3_lo[j] = diff * v_grid.d2_lo[j] - drift / hm;
                        a3_di[j] = diff * v_grid.d2_di[j] + drift / hm;
                        a3_up[j] = diff * v_grid.d2_up[j];
                    }
                } else {
                    a3_lo[j] = drift * v_grid.d1_lo[j] + diff * v_grid.d2_lo[j];
                    a3_di[j] = drift * v_grid.d1_di[j] + diff * v_grid.d2_di[j];
                    a3_up[j] = drift * v_grid.d1_up[j] + diff * v_grid.d2_up[j];
                }
            }
            let hn = v_grid.nodes[nv - 1] - v_grid.nodes[nv - 2];
            let drift_top = model.theta_v * (1.0 - v_grid.nodes[nv - 1]);
            a3_lo[nv - 1] = -drift_top / hn;
            a3_di[nv - 1] = drift_top / hn;
        }

        Ok(Self {
            x1_grid,
            x2_grid,
            v_grid,
            a3: TridiagLine {
                lo: a3_lo,
                di: a3_di,
                up: a3_up,
            },
            hv_theta: cfg.hv_theta,
            hv_mu: cfg.hv_mu,
            rannacher_steps: cfg.rannacher_steps,
        })
    }

    #[inline]
    fn nx1(&self) -> usize {
        self.x1_grid.nodes.len()
    }
    #[inline]
    fn nx2(&self) -> usize {
        self.x2_grid.nodes.len()
    }
    #[inline]
    fn nv(&self) -> usize {
        self.v_grid.nodes.len()
    }
    #[inline]
    fn total_nodes(&self) -> usize {
        self.nx1() * self.nx2() * self.nv()
    }
    #[inline]
    fn idx(&self, i1: usize, i2: usize, iv: usize) -> usize {
        (iv * self.nx2() + i2) * self.nx1() + i1
    }

    fn build_step_operators(&self, model: &Qg2fSvModel<T>, t_mid: f64) -> StepOperators3D<T> {
        let nx1 = self.nx1();
        let nx2 = self.nx2();
        let nv = self.nv();
        let p = model.pillar_at(t_mid);
        let y_bar = model.lyapunov_y_bar(t_mid);
        let y_row1 = y_bar[0] + y_bar[1];
        let y_row2 = y_bar[1] + y_bar[2];

        let mut loc_vol_1 = vec![T::zero(); nx1 * nx2];
        let mut loc_vol_2 = vec![T::zero(); nx1 * nx2];
        let mut loc_var_1 = vec![T::zero(); nx1 * nx2];
        let mut loc_var_2 = vec![T::zero(); nx1 * nx2];
        for (i2, &x2) in self.x2_grid.nodes.iter().enumerate() {
            for (i1, &x1) in self.x1_grid.nodes.iter().enumerate() {
                let lin1 = T::one() + p.b_11 * x1 + p.b_12 * x2;
                let lv1 = if lin1.val() > 0.0 {
                    p.sigma_1 * lin1
                } else {
                    T::zero()
                };
                let lin2 = T::one() + p.b_21 * x1 + p.b_22 * x2;
                let lv2 = if lin2.val() > 0.0 {
                    p.sigma_2 * lin2
                } else {
                    T::zero()
                };
                let pos = i2 * nx1 + i1;
                loc_vol_1[pos] = lv1;
                loc_vol_2[pos] = lv2;
                loc_var_1[pos] = lv1 * lv1;
                loc_var_2[pos] = lv2 * lv2;
            }
        }

        let mut a1_lines = Vec::new();
        if nx1 > 1 {
            a1_lines.reserve(nv * nx2);
            for &vj in &self.v_grid.nodes {
                for i2 in 0..nx2 {
                    let mut lo = vec![T::zero(); nx1];
                    let mut di = vec![T::zero(); nx1];
                    let mut up = vec![T::zero(); nx1];

                    let x0 = self.x1_grid.nodes[0];
                    let dr0 = y_row1 - model.kappa_1 * x0;
                    di[0] = dr0 * self.x1_grid.d1_di[0] - x0;
                    up[0] = dr0 * self.x1_grid.d1_up[0];

                    for i1 in 1..nx1 - 1 {
                        let xi = self.x1_grid.nodes[i1];
                        let drift = y_row1 - model.kappa_1 * xi;
                        let diff = loc_var_1[i2 * nx1 + i1] * (0.5 * vj);
                        let hm = xi - self.x1_grid.nodes[i1 - 1];
                        let hp = self.x1_grid.nodes[i1 + 1] - xi;
                        let h_eff = 0.5 * (hm + hp);
                        if diff.val() <= 0.5 * drift.val().abs() * h_eff {
                            if drift.val() >= 0.0 {
                                lo[i1] = diff * self.x1_grid.d2_lo[i1];
                                di[i1] = diff * self.x1_grid.d2_di[i1] - drift / hp - xi;
                                up[i1] = diff * self.x1_grid.d2_up[i1] + drift / hp;
                            } else {
                                lo[i1] = diff * self.x1_grid.d2_lo[i1] - drift / hm;
                                di[i1] = diff * self.x1_grid.d2_di[i1] + drift / hm - xi;
                                up[i1] = diff * self.x1_grid.d2_up[i1];
                            }
                        } else {
                            lo[i1] = drift * self.x1_grid.d1_lo[i1] + diff * self.x1_grid.d2_lo[i1];
                            di[i1] =
                                drift * self.x1_grid.d1_di[i1] + diff * self.x1_grid.d2_di[i1] - xi;
                            up[i1] = drift * self.x1_grid.d1_up[i1] + diff * self.x1_grid.d2_up[i1];
                        }
                    }

                    let xn = self.x1_grid.nodes[nx1 - 1];
                    let drn = y_row1 - model.kappa_1 * xn;
                    lo[nx1 - 1] = drn * self.x1_grid.d1_lo[nx1 - 1];
                    di[nx1 - 1] = drn * self.x1_grid.d1_di[nx1 - 1] - xn;

                    a1_lines.push(TridiagLine { lo, di, up });
                }
            }
        }

        let mut a2_lines = Vec::new();
        if nx2 > 1 {
            a2_lines.reserve(nv * nx1);
            for &vj in &self.v_grid.nodes {
                for i1 in 0..nx1 {
                    let mut lo = vec![T::zero(); nx2];
                    let mut di = vec![T::zero(); nx2];
                    let mut up = vec![T::zero(); nx2];

                    let x0 = self.x2_grid.nodes[0];
                    let dr0 = y_row2 - model.kappa_2 * x0;
                    di[0] = dr0 * self.x2_grid.d1_di[0] - x0;
                    up[0] = dr0 * self.x2_grid.d1_up[0];

                    for i2 in 1..nx2 - 1 {
                        let xi = self.x2_grid.nodes[i2];
                        let drift = y_row2 - model.kappa_2 * xi;
                        let diff = loc_var_2[i2 * nx1 + i1] * (0.5 * vj);
                        let hm = xi - self.x2_grid.nodes[i2 - 1];
                        let hp = self.x2_grid.nodes[i2 + 1] - xi;
                        let h_eff = 0.5 * (hm + hp);
                        if diff.val() <= 0.5 * drift.val().abs() * h_eff {
                            if drift.val() >= 0.0 {
                                lo[i2] = diff * self.x2_grid.d2_lo[i2];
                                di[i2] = diff * self.x2_grid.d2_di[i2] - drift / hp - xi;
                                up[i2] = diff * self.x2_grid.d2_up[i2] + drift / hp;
                            } else {
                                lo[i2] = diff * self.x2_grid.d2_lo[i2] - drift / hm;
                                di[i2] = diff * self.x2_grid.d2_di[i2] + drift / hm - xi;
                                up[i2] = diff * self.x2_grid.d2_up[i2];
                            }
                        } else {
                            lo[i2] = drift * self.x2_grid.d1_lo[i2] + diff * self.x2_grid.d2_lo[i2];
                            di[i2] =
                                drift * self.x2_grid.d1_di[i2] + diff * self.x2_grid.d2_di[i2] - xi;
                            up[i2] = drift * self.x2_grid.d1_up[i2] + diff * self.x2_grid.d2_up[i2];
                        }
                    }

                    let xn = self.x2_grid.nodes[nx2 - 1];
                    let drn = y_row2 - model.kappa_2 * xn;
                    lo[nx2 - 1] = drn * self.x2_grid.d1_lo[nx2 - 1];
                    di[nx2 - 1] = drn * self.x2_grid.d1_di[nx2 - 1] - xn;

                    a2_lines.push(TridiagLine { lo, di, up });
                }
            }
        }

        StepOperators3D {
            a1_lines,
            a2_lines,
            loc_vol_1,
            loc_vol_2,
        }
    }

    fn apply_a1(&self, ops: &StepOperators3D<T>, u: &[T], out: &mut [T]) {
        let nx1 = self.nx1();
        if nx1 <= 1 {
            out.fill(T::zero());
            return;
        }
        let nx2 = self.nx2();
        let nv = self.nv();
        for iv in 0..nv {
            for i2 in 0..nx2 {
                let op = &ops.a1_lines[iv * nx2 + i2];
                let base = (iv * nx2 + i2) * nx1;
                out[base] = op.di[0] * u[base] + op.up[0] * u[base + 1];
                for i1 in 1..nx1 - 1 {
                    out[base + i1] = op.lo[i1] * u[base + i1 - 1]
                        + op.di[i1] * u[base + i1]
                        + op.up[i1] * u[base + i1 + 1];
                }
                out[base + nx1 - 1] =
                    op.lo[nx1 - 1] * u[base + nx1 - 2] + op.di[nx1 - 1] * u[base + nx1 - 1];
            }
        }
    }

    fn apply_a2(&self, ops: &StepOperators3D<T>, u: &[T], out: &mut [T]) {
        let nx2 = self.nx2();
        if nx2 <= 1 {
            out.fill(T::zero());
            return;
        }
        let nx1 = self.nx1();
        let nv = self.nv();
        for iv in 0..nv {
            let slab = iv * nx2 * nx1;
            for i1 in 0..nx1 {
                let op = &ops.a2_lines[iv * nx1 + i1];
                out[slab + i1] = op.di[0] * u[slab + i1] + op.up[0] * u[slab + nx1 + i1];
                for i2 in 1..nx2 - 1 {
                    let pos = slab + i2 * nx1 + i1;
                    out[pos] =
                        op.lo[i2] * u[pos - nx1] + op.di[i2] * u[pos] + op.up[i2] * u[pos + nx1];
                }
                let last = slab + (nx2 - 1) * nx1 + i1;
                out[last] = op.lo[nx2 - 1] * u[last - nx1] + op.di[nx2 - 1] * u[last];
            }
        }
    }

    fn apply_a3(&self, u: &[T], out: &mut [T]) {
        let nv = self.nv();
        if nv <= 1 {
            out.fill(T::zero());
            return;
        }
        let plane = self.nx1() * self.nx2();
        for p in 0..plane {
            out[p] = self.a3.di[0] * u[p] + self.a3.up[0] * u[plane + p];
        }
        for iv in 1..nv - 1 {
            let base = iv * plane;
            let lo = self.a3.lo[iv];
            let di = self.a3.di[iv];
            let up = self.a3.up[iv];
            for p in 0..plane {
                out[base + p] =
                    lo * u[base - plane + p] + di * u[base + p] + up * u[base + plane + p];
            }
        }
        let top = (nv - 1) * plane;
        let lo_n = self.a3.lo[nv - 1];
        let di_n = self.a3.di[nv - 1];
        for p in 0..plane {
            out[top + p] = lo_n * u[top - plane + p] + di_n * u[top + p];
        }
    }

    fn apply_a0(&self, model: &Qg2fSvModel<T>, ops: &StepOperators3D<T>, u: &[T], out: &mut [T]) {
        let nx1 = self.nx1();
        let nx2 = self.nx2();
        let nv = self.nv();
        let plane = nx1 * nx2;
        out.fill(T::zero());

        // 1. Mixed derivative rho_12 * V * Sigma_1 * Sigma_2 * d^2 u / (dx1 dx2).
        if nx1 >= 3
            && nx2 >= 3
            && (model.rho_12.val().abs() > 1e-18 || model.rho_12.has_nonzero_derivative_lanes())
        {
            for iv in 0..nv {
                let r12_v = model.rho_12 * self.v_grid.nodes[iv];
                let slab = iv * plane;
                for i2 in 1..nx2 - 1 {
                    let d2_lo = self.x2_grid.d1_lo[i2];
                    let d2_di = self.x2_grid.d1_di[i2];
                    let d2_up = self.x2_grid.d1_up[i2];
                    let row_m = slab + (i2 - 1) * nx1;
                    let row_0 = slab + i2 * nx1;
                    let row_p = slab + (i2 + 1) * nx1;
                    for i1 in 1..nx1 - 1 {
                        let d1_lo = self.x1_grid.d1_lo[i1];
                        let d1_di = self.x1_grid.d1_di[i1];
                        let d1_up = self.x1_grid.d1_up[i1];
                        let du_m = u[row_m + i1 - 1] * d1_lo
                            + u[row_m + i1] * d1_di
                            + u[row_m + i1 + 1] * d1_up;
                        let du_0 = u[row_0 + i1 - 1] * d1_lo
                            + u[row_0 + i1] * d1_di
                            + u[row_0 + i1 + 1] * d1_up;
                        let du_p = u[row_p + i1 - 1] * d1_lo
                            + u[row_p + i1] * d1_di
                            + u[row_p + i1 + 1] * d1_up;
                        let lp = i2 * nx1 + i1;
                        let coeff = r12_v * ops.loc_vol_1[lp] * ops.loc_vol_2[lp];
                        out[row_0 + i1] += coeff * (du_m * d2_lo + du_0 * d2_di + du_p * d2_up);
                    }
                }
            }
        }

        // 2. Mixed derivative rho_1v * eps_v * V * Sigma_1 * d^2 u / (dx1 dV).
        let r1v_eps = model.rho_1v * model.epsilon_v;
        if nx1 >= 3
            && nv >= 3
            && (r1v_eps.val().abs() > 1e-18 || r1v_eps.has_nonzero_derivative_lanes())
        {
            for iv in 1..nv - 1 {
                let dv_lo = self.v_grid.d1_lo[iv];
                let dv_di = self.v_grid.d1_di[iv];
                let dv_up = self.v_grid.d1_up[iv];
                let r1v_eps_v = r1v_eps * self.v_grid.nodes[iv];
                for i2 in 0..nx2 {
                    let row_m = ((iv - 1) * nx2 + i2) * nx1;
                    let row_0 = (iv * nx2 + i2) * nx1;
                    let row_p = ((iv + 1) * nx2 + i2) * nx1;
                    for i1 in 1..nx1 - 1 {
                        let d1_lo = self.x1_grid.d1_lo[i1];
                        let d1_di = self.x1_grid.d1_di[i1];
                        let d1_up = self.x1_grid.d1_up[i1];
                        let du_m = u[row_m + i1 - 1] * d1_lo
                            + u[row_m + i1] * d1_di
                            + u[row_m + i1 + 1] * d1_up;
                        let du_0 = u[row_0 + i1 - 1] * d1_lo
                            + u[row_0 + i1] * d1_di
                            + u[row_0 + i1 + 1] * d1_up;
                        let du_p = u[row_p + i1 - 1] * d1_lo
                            + u[row_p + i1] * d1_di
                            + u[row_p + i1 + 1] * d1_up;
                        let coeff = r1v_eps_v * ops.loc_vol_1[i2 * nx1 + i1];
                        out[row_0 + i1] += coeff * (du_m * dv_lo + du_0 * dv_di + du_p * dv_up);
                    }
                }
            }
        }

        // 3. Mixed derivative rho_2v * eps_v * V * Sigma_2 * d^2 u / (dx2 dV).
        let r2v_eps = model.rho_2v * model.epsilon_v;
        if nx2 >= 3
            && nv >= 3
            && (r2v_eps.val().abs() > 1e-18 || r2v_eps.has_nonzero_derivative_lanes())
        {
            for iv in 1..nv - 1 {
                let dv_lo = self.v_grid.d1_lo[iv];
                let dv_di = self.v_grid.d1_di[iv];
                let dv_up = self.v_grid.d1_up[iv];
                let r2v_eps_v = r2v_eps * self.v_grid.nodes[iv];
                let slab_m = (iv - 1) * plane;
                let slab_0 = iv * plane;
                let slab_p = (iv + 1) * plane;
                for i2 in 1..nx2 - 1 {
                    let d2_lo = self.x2_grid.d1_lo[i2];
                    let d2_di = self.x2_grid.d1_di[i2];
                    let d2_up = self.x2_grid.d1_up[i2];
                    for i1 in 0..nx1 {
                        let c_m = slab_m + i2 * nx1 + i1;
                        let c_0 = slab_0 + i2 * nx1 + i1;
                        let c_p = slab_p + i2 * nx1 + i1;
                        let du_m = u[c_m - nx1] * d2_lo + u[c_m] * d2_di + u[c_m + nx1] * d2_up;
                        let du_0 = u[c_0 - nx1] * d2_lo + u[c_0] * d2_di + u[c_0 + nx1] * d2_up;
                        let du_p = u[c_p - nx1] * d2_lo + u[c_p] * d2_di + u[c_p + nx1] * d2_up;
                        let coeff = r2v_eps_v * ops.loc_vol_2[i2 * nx1 + i1];
                        out[c_0] += coeff * (du_m * dv_lo + du_0 * dv_di + du_p * dv_up);
                    }
                }
            }
        }
    }

    fn solve_x1_sweeps(&self, ops: &StepOperators3D<T>, alpha: f64, rhs: &[T], out: &mut [T]) {
        let nx1 = self.nx1();
        if nx1 <= 1 {
            out.copy_from_slice(rhs);
            return;
        }
        let nx2 = self.nx2();
        let nv = self.nv();
        let mut sub = vec![T::zero(); nx1 - 1];
        let mut diag = vec![T::zero(); nx1];
        let mut sup = vec![T::zero(); nx1 - 1];
        let mut scratch = vec![T::zero(); nx1];
        for iv in 0..nv {
            for i2 in 0..nx2 {
                let op = &ops.a1_lines[iv * nx2 + i2];
                for i1 in 0..nx1 {
                    diag[i1] = T::one() - op.di[i1] * alpha;
                }
                for i1 in 0..nx1 - 1 {
                    sup[i1] = -op.up[i1] * alpha;
                    sub[i1] = -op.lo[i1 + 1] * alpha;
                }
                let base = (iv * nx2 + i2) * nx1;
                solve_tridiagonal(
                    &sub,
                    &diag,
                    &sup,
                    &rhs[base..base + nx1],
                    &mut out[base..base + nx1],
                    &mut scratch,
                );
            }
        }
    }

    fn solve_x2_sweeps(&self, ops: &StepOperators3D<T>, alpha: f64, rhs: &[T], out: &mut [T]) {
        let nx2 = self.nx2();
        if nx2 <= 1 {
            out.copy_from_slice(rhs);
            return;
        }
        let nx1 = self.nx1();
        let nv = self.nv();
        let mut sub = vec![T::zero(); nx2 - 1];
        let mut diag = vec![T::zero(); nx2];
        let mut sup = vec![T::zero(); nx2 - 1];
        let mut col_rhs = vec![T::zero(); nx2];
        let mut col_out = vec![T::zero(); nx2];
        let mut scratch = vec![T::zero(); nx2];
        for iv in 0..nv {
            let slab = iv * nx2 * nx1;
            for i1 in 0..nx1 {
                let op = &ops.a2_lines[iv * nx1 + i1];
                for i2 in 0..nx2 {
                    diag[i2] = T::one() - op.di[i2] * alpha;
                    col_rhs[i2] = rhs[slab + i2 * nx1 + i1];
                }
                for i2 in 0..nx2 - 1 {
                    sup[i2] = -op.up[i2] * alpha;
                    sub[i2] = -op.lo[i2 + 1] * alpha;
                }
                solve_tridiagonal(&sub, &diag, &sup, &col_rhs, &mut col_out, &mut scratch);
                for i2 in 0..nx2 {
                    out[slab + i2 * nx1 + i1] = col_out[i2];
                }
            }
        }
    }

    fn solve_v_sweeps(&self, alpha: f64, rhs: &[T], out: &mut [T]) {
        let nv = self.nv();
        if nv <= 1 {
            out.copy_from_slice(rhs);
            return;
        }
        let plane = self.nx1() * self.nx2();
        let mut sub = vec![T::zero(); nv - 1];
        let mut diag = vec![T::zero(); nv];
        let mut sup = vec![T::zero(); nv - 1];
        for j in 0..nv {
            diag[j] = T::one() - self.a3.di[j] * alpha;
        }
        for j in 0..nv - 1 {
            sup[j] = -self.a3.up[j] * alpha;
            sub[j] = -self.a3.lo[j + 1] * alpha;
        }
        let mut col_rhs = vec![T::zero(); nv];
        let mut col_out = vec![T::zero(); nv];
        let mut scratch = vec![T::zero(); nv];
        for p in 0..plane {
            for iv in 0..nv {
                col_rhs[iv] = rhs[iv * plane + p];
            }
            solve_tridiagonal(&sub, &diag, &sup, &col_rhs, &mut col_out, &mut scratch);
            for iv in 0..nv {
                out[iv * plane + p] = col_out[iv];
            }
        }
    }

    fn step_rannacher(
        &self,
        model: &Qg2fSvModel<T>,
        t_mid: f64,
        dt: f64,
        u: &mut [T],
        ws: &mut AdiWorkspace<T>,
    ) {
        let n = u.len();
        let ops = self.build_step_operators(model, t_mid);
        self.apply_a0(model, &ops, u, &mut ws.a0_u);
        self.apply_a1(&ops, u, &mut ws.a1_u);
        self.apply_a2(&ops, u, &mut ws.a2_u);
        self.apply_a3(u, &mut ws.a3_u);

        for k in 0..n {
            ws.rhs[k] = u[k] + (ws.a0_u[k] + ws.a2_u[k] + ws.a3_u[k]) * dt;
        }
        self.solve_x1_sweeps(&ops, dt, &ws.rhs, &mut ws.y1);
        for k in 0..n {
            ws.rhs[k] = ws.y1[k] - ws.a2_u[k] * dt;
        }
        self.solve_x2_sweeps(&ops, dt, &ws.rhs, &mut ws.y2);
        for k in 0..n {
            ws.rhs[k] = ws.y2[k] - ws.a3_u[k] * dt;
        }
        self.solve_v_sweeps(dt, &ws.rhs, u);
    }

    fn step_hv(
        &self,
        model: &Qg2fSvModel<T>,
        t_mid: f64,
        dt: f64,
        u: &mut [T],
        ws: &mut AdiWorkspace<T>,
    ) {
        let n = u.len();
        let ops = self.build_step_operators(model, t_mid);
        self.apply_a0(model, &ops, u, &mut ws.a0_u);
        self.apply_a1(&ops, u, &mut ws.a1_u);
        self.apply_a2(&ops, u, &mut ws.a2_u);
        self.apply_a3(u, &mut ws.a3_u);

        let th_dt = self.hv_theta * dt;
        for k in 0..n {
            ws.y0[k] = u[k] + (ws.a0_u[k] + ws.a1_u[k] + ws.a2_u[k] + ws.a3_u[k]) * dt;
            ws.rhs[k] = ws.y0[k] - ws.a1_u[k] * th_dt;
        }
        self.solve_x1_sweeps(&ops, th_dt, &ws.rhs, &mut ws.y1);
        for k in 0..n {
            ws.rhs[k] = ws.y1[k] - ws.a2_u[k] * th_dt;
        }
        self.solve_x2_sweeps(&ops, th_dt, &ws.rhs, &mut ws.y2);
        for k in 0..n {
            ws.rhs[k] = ws.y2[k] - ws.a3_u[k] * th_dt;
        }
        self.solve_v_sweeps(th_dt, &ws.rhs, &mut ws.y3);

        // Corrector stage (mu = 0.5).
        for k in 0..n {
            ws.diff[k] = ws.y3[k] - u[k];
        }
        self.apply_a0(model, &ops, &ws.diff, &mut ws.a0_d);
        self.apply_a1(&ops, &ws.diff, &mut ws.a1_d);
        self.apply_a2(&ops, &ws.diff, &mut ws.a2_d);
        self.apply_a3(&ws.diff, &mut ws.a3_d);

        let mu_dt = self.hv_mu * dt;
        for k in 0..n {
            let y0_t = ws.y0[k] + (ws.a0_d[k] + ws.a1_d[k] + ws.a2_d[k] + ws.a3_d[k]) * mu_dt;
            ws.rhs[k] = y0_t - (ws.a1_u[k] + ws.a1_d[k]) * th_dt;
        }
        self.solve_x1_sweeps(&ops, th_dt, &ws.rhs, &mut ws.y1);
        for k in 0..n {
            ws.rhs[k] = ws.y1[k] - (ws.a2_u[k] + ws.a2_d[k]) * th_dt;
        }
        self.solve_x2_sweeps(&ops, th_dt, &ws.rhs, &mut ws.y2);
        for k in 0..n {
            ws.rhs[k] = ws.y2[k] - (ws.a3_u[k] + ws.a3_d[k]) * th_dt;
        }
        self.solve_v_sweeps(th_dt, &ws.rhs, u);
    }

    fn advance_step(
        &self,
        model: &Qg2fSvModel<T>,
        t0: f64,
        t1: f64,
        damping_left: &mut usize,
        u: &mut [T],
        ws: &mut AdiWorkspace<T>,
    ) {
        let dt = t1 - t0;
        if dt <= 1e-14 {
            return;
        }
        if *damping_left > 0 {
            let half = 0.5 * dt;
            self.step_rannacher(model, t1 - 0.5 * half, half, u, ws);
            self.step_rannacher(model, t0 + 0.5 * half, half, u, ws);
            *damping_left -= 1;
        } else {
            self.step_hv(model, 0.5 * (t0 + t1), dt, u, ws);
        }
    }

    fn evolve_european(
        &self,
        model: &Qg2fSvModel<T>,
        time_grid: &[f64],
        u: &mut [T],
        ws: &mut AdiWorkspace<T>,
    ) {
        let mut damping_left = self.rannacher_steps;
        for step in (0..time_grid.len() - 1).rev() {
            self.advance_step(
                model,
                time_grid[step],
                time_grid[step + 1],
                &mut damping_left,
                u,
                ws,
            );
        }
    }

    fn eval_at_origin(&self, u: &[T], v0: T) -> T {
        let wx1 = interp_weights_1d_ad(&self.x1_grid.nodes, T::zero());
        let wx2 = interp_weights_1d_ad(&self.x2_grid.nodes, T::zero());
        let wv = interp_weights_1d_ad(&self.v_grid.nodes, v0);
        let mut acc = T::zero();
        for &(iv, w3) in &wv {
            for &(i2, w2) in &wx2 {
                let w23 = w2 * w3;
                for &(i1, w1) in &wx1 {
                    acc += u[self.idx(i1, i2, iv)] * (w1 * w23);
                }
            }
        }
        acc
    }
}

pub(super) fn build_time_grid(
    end_time: f64,
    mandatory: &[f64],
    steps_per_year: usize,
    min_steps: usize,
) -> Vec<f64> {
    let mut knots = Vec::with_capacity(mandatory.len() + 2);
    knots.push(0.0);
    for &t in mandatory {
        if t.is_finite() && t > 1e-12 && t < end_time - 1e-12 {
            knots.push(t);
        }
    }
    knots.push(end_time);
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * end_time.max(1.0));

    let target_steps = ((end_time * steps_per_year as f64).ceil() as usize).max(min_steps);
    let dt_max = end_time / target_steps as f64;
    let mut grid = Vec::with_capacity(target_steps + knots.len() + 1);
    grid.push(0.0);
    for w in knots.windows(2) {
        let span = w[1] - w[0];
        if span <= 1e-14 {
            continue;
        }
        let n_sub = ((span / dt_max) - 1e-11).ceil().max(1.0) as usize;
        let sub_dt = span / n_sub as f64;
        for s in 1..n_sub {
            grid.push(w[0] + s as f64 * sub_dt);
        }
        grid.push(w[1]);
    }
    grid
}

/// Evaluates curve-deflated dual-curve swap floating-leg & annuity at `(t, x1, x2, y_bar)`.
fn eval_deflated_swap_parts<T: Real>(
    legs: &DualCurveSwapLegs<T>,
    g_nodes: &[[T; 2]],
    base_exp: &[T],
    x1: f64,
    x2: f64,
) -> (T, T) {
    let mut float_pv = T::zero();
    let mut ann_pv = T::zero();
    for k in 0..g_nodes.len() {
        let [g1, g2] = g_nodes[k];
        let pt = legs.p0_d[k] * base_exp[k] * (-(g1 * x1 + g2 * x2)).exp();
        float_pv += legs.float_coeffs[k] * pt;
        if legs.annuity_weights[k] > 0.0 {
            ann_pv += pt * legs.annuity_weights[k];
        }
    }
    (float_pv, ann_pv)
}

fn precompute_swap_g_and_exp<T: Real>(
    model: &Qg2fSvModel<T>,
    t: f64,
    swap_times: &[f64],
    y_bar: [T; 3],
) -> (Vec<[T; 2]>, Vec<T>) {
    let mut g_nodes = Vec::with_capacity(swap_times.len());
    let mut base_exp = Vec::with_capacity(swap_times.len());
    for &tk in swap_times {
        let [g1, g2] = model.g_factors(t, tk);
        let quad = g1 * g1 * y_bar[0] + g1 * g2 * y_bar[1] * 2.0 + g2 * g2 * y_bar[2];
        g_nodes.push([g1, g2]);
        base_exp.push((-quad * 0.5).exp());
    }
    (g_nodes, base_exp)
}

/// Prices a live forward-smile single-rate CMS or CMS-spread coupon/caplet/floorlet
/// under [`Qg2fSvModel`] via the 3D `(x_1, x_2, V)` Hundsdorfer-Verwer ADI PDE solver
/// with analytical Lyapunov closure $\bar Y(t)$ and payment-bond martingale normalization,
/// generically over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).
pub fn price_qg2f_sv_cms_spread_adi<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvCmsSpreadSpec<T>,
    cfg: &Qg2fSvAdiConfig,
) -> Result<Qg2fSvCmsSpreadAdiReport<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        let req_nodes = cfg.validate()?;

        let tf = spec.fixing_time;
        let tp = spec.payment_time;
        let p0_tp = checked_df(discount_curve, tp, "CMS ADI payment df")?;
        let zero_x = [T::zero(), T::zero()];
        let zero_y = [T::zero(), T::zero(), T::zero()];
        let (s0_1, _) = model.swap_rate_and_annuity(
            discount_curve,
            forward_curve,
            0.0,
            &spec.swap_times_1,
            zero_x,
            zero_y,
        )?;
        let s0_2 = if let Some(ref st2) = spec.swap_times_2 {
            Some(
                model
                    .swap_rate_and_annuity(discount_curve, forward_curve, 0.0, st2, zero_x, zero_y)?
                    .0,
            )
        } else {
            None
        };

        let mut mandatory: Vec<f64> = model
            .pillars
            .iter()
            .map(|p| p.time)
            .filter(|&t| t < tf)
            .collect();
        mandatory.push(tf);
        let time_grid =
            build_time_grid(tf, &mandatory, cfg.time_steps_per_year, cfg.min_time_steps);
        cfg.check_work(req_nodes, time_grid.len() - 1)?;

        let solver = Qg2fSvAdiSolver::new(model, tf, cfg)?;
        let n_tot = solver.total_nodes();
        let mut ws = AdiWorkspace::new(n_tot);

        let y_tf = model.lyapunov_y_bar(tf);
        let [gp1, gp2] = model.g_factors(tf, tp);
        let quad_pay = gp1 * gp1 * y_tf[0] + gp1 * gp2 * y_tf[1] * 2.0 + gp2 * gp2 * y_tf[2];
        let pay_base = p0_tp * (-quad_pay * 0.5).exp();

        let legs1 = DualCurveSwapLegs::build(discount_curve, forward_curve, &spec.swap_times_1)?;
        let (g1_nodes, exp1) = precompute_swap_g_and_exp(model, tf, &spec.swap_times_1, y_tf);
        let legs2_pack = if let Some(ref st2) = spec.swap_times_2 {
            let l2 = DualCurveSwapLegs::build(discount_curve, forward_curve, st2)?;
            let (g2, e2) = precompute_swap_g_and_exp(model, tf, st2, y_tf);
            Some((l2, g2, e2))
        } else {
            None
        };

        let mut u_bond = vec![T::zero(); n_tot];
        let mut u_s1 = vec![T::zero(); n_tot];
        let mut u_s2 = spec.swap_times_2.as_ref().map(|_| vec![T::zero(); n_tot]);
        let mut u_cap = vec![T::zero(); n_tot];
        let mut u_flr = vec![T::zero(); n_tot];

        let nx1 = solver.nx1();
        let nx2 = solver.nx2();
        let nv = solver.nv();
        for i2 in 0..nx2 {
            let x2 = solver.x2_grid.nodes[i2];
            for i1 in 0..nx1 {
                let x1 = solver.x1_grid.nodes[i1];
                let p_pay = pay_base * (-(gp1 * x1 + gp2 * x2)).exp();
                let (fl1, ann1) = eval_deflated_swap_parts(&legs1, &g1_nodes, &exp1, x1, x2);
                let r1 = fl1 / ann1;
                let r2 = legs2_pack.as_ref().map(|(l2, g2, e2)| {
                    let (fl2, ann2) = eval_deflated_swap_parts(l2, g2, e2, x1, x2);
                    fl2 / ann2
                });
                let idx_rate = match r2 {
                    Some(v2) => spec.gearing_1 * r1 - spec.gearing_2 * v2 + spec.margin,
                    None => spec.gearing_1 * r1 + spec.margin,
                };
                let cap_pay = p_pay * (idx_rate - spec.strike).max_val(T::zero());
                let flr_pay = p_pay * (spec.strike - idx_rate).max_val(T::zero());
                for iv in 0..nv {
                    let k = solver.idx(i1, i2, iv);
                    u_bond[k] = p_pay;
                    u_s1[k] = p_pay * r1;
                    if let (Some(buf2), Some(v2)) = (u_s2.as_mut(), r2) {
                        buf2[k] = p_pay * v2;
                    }
                    u_cap[k] = cap_pay;
                    u_flr[k] = flr_pay;
                }
            }
        }

        solver.evolve_european(model, &time_grid, &mut u_bond, &mut ws);
        solver.evolve_european(model, &time_grid, &mut u_s1, &mut ws);
        if let Some(buf2) = u_s2.as_mut() {
            solver.evolve_european(model, &time_grid, buf2, &mut ws);
        }
        solver.evolve_european(model, &time_grid, &mut u_cap, &mut ws);
        solver.evolve_european(model, &time_grid, &mut u_flr, &mut ws);

        let v0 = model.v0;
        let pde_bond = solver.eval_at_origin(&u_bond, v0);
        if !pde_bond.all_lanes_finite() || pde_bond.val() <= 1e-15 {
            return Err(Qg2fSvError::NumericalFailure(
                "degenerate payment bond PV in 3D ADI CMS solver".into(),
            ));
        }
        let norm_scale = p0_tp / pde_bond;
        let cms_e1 = solver.eval_at_origin(&u_s1, v0) / pde_bond;
        let cms_e2 = u_s2
            .as_ref()
            .map(|buf2| solver.eval_at_origin(buf2, v0) / pde_bond);
        let ca1 = cms_e1 - s0_1;
        let ca2 = cms_e2.zip(s0_2).map(|(e2, f2)| e2 - f2);
        let expected_index = match cms_e2 {
            Some(e2) => spec.gearing_1 * cms_e1 - spec.gearing_2 * e2 + spec.margin,
            None => spec.gearing_1 * cms_e1 + spec.margin,
        };
        let scale = spec.notional * spec.accrual_factor;
        let cms_coupon_pv = scale * p0_tp * expected_index;
        let caplet_pv = scale * solver.eval_at_origin(&u_cap, v0) * norm_scale;
        let floorlet_pv = scale * solver.eval_at_origin(&u_flr, v0) * norm_scale;
        let option_pv = if spec.is_cap { caplet_pv } else { floorlet_pv };

        if ![cms_e1, ca1, cms_coupon_pv, caplet_pv, floorlet_pv]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite output in price_qg2f_sv_cms_spread_adi".into(),
            ));
        }

        Ok(Qg2fSvCmsSpreadAdiReport {
            forward_swap_rate_1: s0_1,
            forward_swap_rate_2: s0_2,
            cms_expected_rate_1: cms_e1,
            cms_expected_rate_2: cms_e2,
            convexity_adjustment_1: ca1,
            convexity_adjustment_2: ca2,
            cms_coupon_pv,
            option_pv,
            caplet_pv,
            floorlet_pv,
            discount_factor_pay: p0_tp,
        })
    })
}

/// Prices a 2F+SV co-terminal or mid-curve Bermudan swaption via the 3D `(x_1, x_2, V)`
/// Hundsdorfer-Verwer ADI PDE solver generically over `T: Real`.
pub fn price_qg2f_sv_bermudan_swaption_adi<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvBermudanSwaptionSpec<T>,
    cfg: &Qg2fSvAdiConfig,
) -> Result<Qg2fSvBermudanAdiReport<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        let req_nodes = cfg.validate()?;

        let horizon = spec.exercises.last().unwrap().exercise_time;
        let mut mandatory: Vec<f64> = spec.exercises.iter().map(|e| e.exercise_time).collect();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(
            horizon,
            &mandatory,
            cfg.time_steps_per_year,
            cfg.min_time_steps,
        );
        cfg.check_work(req_nodes, time_grid.len() - 1)?;

        let solver = Qg2fSvAdiSolver::new(model, horizon, cfg)?;
        let nx1 = solver.nx1();
        let nx2 = solver.nx2();
        let nv = solver.nv();
        let n_tot = solver.total_nodes();
        let mut ws = AdiWorkspace::new(n_tot);
        let mut u = vec![T::zero(); n_tot];

        let mut ex_at_step: Vec<Option<usize>> = vec![None; time_grid.len()];
        for (ex_idx, ex) in spec.exercises.iter().enumerate() {
            let g_idx = time_grid
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (*a - ex.exercise_time)
                        .abs()
                        .total_cmp(&(*b - ex.exercise_time).abs())
                })
                .map(|(idx, _)| idx)
                .unwrap();
            ex_at_step[g_idx] = Some(ex_idx);
        }

        let eval_ex_plane = |ex_idx: usize| -> Result<Vec<T>, Qg2fSvError> {
            let ex = &spec.exercises[ex_idx];
            let legs = DualCurveSwapLegs::build(discount_curve, forward_curve, &ex.swap_times)?;
            let y_ex = model.lyapunov_y_bar(ex.exercise_time);
            let (g_nodes, base_exp) =
                precompute_swap_g_and_exp(model, ex.exercise_time, &ex.swap_times, y_ex);
            let mut plane = vec![T::zero(); nx1 * nx2];
            for i2 in 0..nx2 {
                let x2 = solver.x2_grid.nodes[i2];
                for i1 in 0..nx1 {
                    let x1 = solver.x1_grid.nodes[i1];
                    let (fl, ann) = eval_deflated_swap_parts(&legs, &g_nodes, &base_exp, x1, x2);
                    let raw = fl - ex.strike * ann;
                    let signed = if spec.is_payer { raw } else { -raw };
                    plane[i2 * nx1 + i1] = spec.notional * signed.max_val(T::zero());
                }
            }
            Ok(plane)
        };

        let last_ex = spec.exercises.len() - 1;
        let last_plane = eval_ex_plane(last_ex)?;
        for iv in 0..nv {
            for i2 in 0..nx2 {
                for i1 in 0..nx1 {
                    u[solver.idx(i1, i2, iv)] = last_plane[i2 * nx1 + i1];
                }
            }
        }

        let mut damping_left = solver.rannacher_steps;
        for step in (0..time_grid.len() - 1).rev() {
            solver.advance_step(
                model,
                time_grid[step],
                time_grid[step + 1],
                &mut damping_left,
                &mut u,
                &mut ws,
            );
            if let Some(ex_idx) = ex_at_step[step]
                && ex_idx < last_ex
            {
                let plane = eval_ex_plane(ex_idx)?;
                for iv in 0..nv {
                    for i2 in 0..nx2 {
                        for i1 in 0..nx1 {
                            let idx = solver.idx(i1, i2, iv);
                            u[idx] = u[idx].max_val(plane[i2 * nx1 + i1]);
                        }
                    }
                }
                damping_left = solver.rannacher_steps;
            }
        }

        let price = solver.eval_at_origin(&u, model.v0);
        if !price.all_lanes_finite() {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite 3D ADI Bermudan swaption price".into(),
            ));
        }
        Ok(Qg2fSvBermudanAdiReport {
            price,
            n_x1: nx1,
            n_x2: nx2,
            n_v: nv,
            n_time_steps: time_grid.len() - 1,
        })
    })
}

/// Prices a non-snowball (`memory_weight == 0`) Bermudan Callable CMS Steepener via
/// the 3D `(x_1, x_2, V)` Hundsdorfer-Verwer ADI PDE solver generically over `T: Real`.
pub fn price_qg2f_sv_bermudan_steepener_adi<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvBermudanSteepenerSpec<T>,
    cfg: &Qg2fSvAdiConfig,
) -> Result<Qg2fSvSteepenerAdiReport<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        if spec.memory_weight.val() > 0.0 || spec.memory_weight.has_nonzero_derivative_lanes() {
            return Err(Qg2fSvError::InvalidParameter(
                "3D ADI steepener requires memory_weight == 0; use QE-MC LSMC for snowball/memory steepeners",
            ));
        }
        let req_nodes = cfg.validate()?;

        let horizon = spec.coupons.last().unwrap().fixing_time;
        let mut mandatory: Vec<f64> = spec.coupons.iter().map(|c| c.fixing_time).collect();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(
            horizon,
            &mandatory,
            cfg.time_steps_per_year,
            cfg.min_time_steps,
        );
        cfg.check_work(req_nodes, time_grid.len() - 1)?;

        let solver = Qg2fSvAdiSolver::new(model, horizon, cfg)?;
        let nx1 = solver.nx1();
        let nx2 = solver.nx2();
        let nv = solver.nv();
        let n_tot = solver.total_nodes();
        let mut ws = AdiWorkspace::new(n_tot);
        let mut u_tail = vec![T::zero(); n_tot];
        let mut u_opt = vec![T::zero(); n_tot];

        let mut coupon_at_step: Vec<Option<usize>> = vec![None; time_grid.len()];
        for (c_idx, c) in spec.coupons.iter().enumerate() {
            let g_idx = time_grid
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (*a - c.fixing_time)
                        .abs()
                        .total_cmp(&(*b - c.fixing_time).abs())
                })
                .map(|(idx, _)| idx)
                .unwrap();
            coupon_at_step[g_idx] = Some(c_idx);
        }
        let mut is_call_coupon = vec![false; spec.coupons.len()];
        for &ci in &spec.call_indices {
            is_call_coupon[ci] = true;
        }

        let omega = if spec.is_receiver_of_steepener {
            1.0
        } else {
            -1.0
        };
        let eval_coupon_plane = |c_idx: usize| -> Result<Vec<T>, Qg2fSvError> {
            let c = &spec.coupons[c_idx];
            let tf = c.fixing_time;
            let tp = c.payment_time;
            let p0_tp = checked_df(discount_curve, tp, "steepener ADI payment df")?;
            let y_tf = model.lyapunov_y_bar(tf);
            let [gp1, gp2] = model.g_factors(tf, tp);
            let quad_pay = gp1 * gp1 * y_tf[0] + gp1 * gp2 * y_tf[1] * 2.0 + gp2 * gp2 * y_tf[2];
            let pay_base = p0_tp * (-quad_pay * 0.5).exp();

            let l1 = DualCurveSwapLegs::build(discount_curve, forward_curve, &c.swap_times_1)?;
            let (g1, e1) = precompute_swap_g_and_exp(model, tf, &c.swap_times_1, y_tf);
            let l2 = DualCurveSwapLegs::build(discount_curve, forward_curve, &c.swap_times_2)?;
            let (g2, e2) = precompute_swap_g_and_exp(model, tf, &c.swap_times_2, y_tf);

            let scale = spec.notional * (c.accrual_factor * omega);
            let mut plane = vec![T::zero(); nx1 * nx2];
            for i2 in 0..nx2 {
                let x2 = solver.x2_grid.nodes[i2];
                for i1 in 0..nx1 {
                    let x1 = solver.x1_grid.nodes[i1];
                    let p_pay = pay_base * (-(gp1 * x1 + gp2 * x2)).exp();
                    let (fl1, ann1) = eval_deflated_swap_parts(&l1, &g1, &e1, x1, x2);
                    let (fl2, ann2) = eval_deflated_swap_parts(&l2, &g2, &e2, x1, x2);
                    let spread = c.gearing_1 * (fl1 / ann1) - c.gearing_2 * (fl2 / ann2) + c.margin;
                    let collared = spread.max_val(c.floor).min_val(c.cap);
                    plane[i2 * nx1 + i1] = scale * (collared - c.fixed_rate) * p_pay;
                }
            }
            Ok(plane)
        };

        // Terminal fixing step (last coupon).
        let last_step = time_grid.len() - 1;
        if let Some(c_idx) = coupon_at_step[last_step] {
            let plane = eval_coupon_plane(c_idx)?;
            for iv in 0..nv {
                for i2 in 0..nx2 {
                    for i1 in 0..nx1 {
                        let k = solver.idx(i1, i2, iv);
                        let cf = plane[i2 * nx1 + i1];
                        u_tail[k] = cf;
                        if is_call_coupon[c_idx] {
                            u_opt[k] = cf.max_val(T::zero());
                        }
                    }
                }
            }
        }

        let mut damp_tail = solver.rannacher_steps;
        let mut damp_opt = solver.rannacher_steps;
        for step in (0..last_step).rev() {
            let t0 = time_grid[step];
            let t1 = time_grid[step + 1];
            solver.advance_step(model, t0, t1, &mut damp_tail, &mut u_tail, &mut ws);
            solver.advance_step(model, t0, t1, &mut damp_opt, &mut u_opt, &mut ws);

            if let Some(c_idx) = coupon_at_step[step] {
                let plane = eval_coupon_plane(c_idx)?;
                for iv in 0..nv {
                    for i2 in 0..nx2 {
                        for i1 in 0..nx1 {
                            let k = solver.idx(i1, i2, iv);
                            u_tail[k] += plane[i2 * nx1 + i1];
                            if is_call_coupon[c_idx] {
                                u_opt[k] = u_opt[k].max_val(u_tail[k]);
                            }
                        }
                    }
                }
                damp_tail = solver.rannacher_steps;
                if is_call_coupon[c_idx] {
                    damp_opt = solver.rannacher_steps;
                }
            }
        }

        let non_callable_pv = solver.eval_at_origin(&u_tail, model.v0);
        let bermudan_option_pv = solver.eval_at_origin(&u_opt, model.v0);
        let callable_pv = non_callable_pv - bermudan_option_pv;
        if ![non_callable_pv, bermudan_option_pv, callable_pv]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite output in price_qg2f_sv_bermudan_steepener_adi".into(),
            ));
        }

        Ok(Qg2fSvSteepenerAdiReport {
            non_callable_pv,
            bermudan_option_pv,
            callable_pv,
            n_x1: nx1,
            n_x2: nx2,
            n_v: nv,
            n_time_steps: last_step,
        })
    })
}
