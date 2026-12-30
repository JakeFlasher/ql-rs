//! Coupled `(y, v; Z)` Reset ADI-PIDE solver (Windcliff–Forsyth–Vetzal 2006) for
//! Globally Floored/Capped Cliquets, Reverse Cliquets, and Napoleons under 2D Bates
//! and Kou Double-Exponential SVJ dynamics, plus a companion generic `<T: Real>`
//! Andersen QE + Merton/Kou Jump Monte Carlo verification oracle.

use super::rollback::{Boundary, Rollback};
use super::{
    MAX_SVJ_GRID_NODES, MAX_SVJ_WORK_UNITS, PchipExtrap, PchipScratch, SvjAdiConfig,
    SvjAdiStepper2D, SvjBarrierSpec, SvjJumpLaw, SvjPideError, SvjPideParams, SvjRebateTiming,
    build_anchored_sinh_grid, build_backward_schedule, build_variance_grid, compute_svj_half_width,
    interp_1d_spline,
};
use crate::adi::{deterministic_vanilla, intrinsic};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::brownian_bridge::corridor_cell_log_survival;
use ql_math::sample_moments::{AntitheticMean, AntitheticStats};
use ql_math::{PhiloxRng, try_incomplete_gamma_pq_f64};
use ql_models::HestonQeMoments;

/// Per-period local return floor/cap bounds for a Globally Floored/Capped Cliquet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CliquetPeriodBounds<T: Real = f64> {
    pub local_floor: Option<T>,
    pub local_cap: Option<T>,
}

impl<T: Real> CliquetPeriodBounds<T> {
    #[inline]
    pub fn bounded(local_floor: T, local_cap: T) -> Self {
        Self {
            local_floor: Some(local_floor),
            local_cap: Some(local_cap),
        }
    }

    #[inline]
    pub fn unbounded() -> Self {
        Self {
            local_floor: None,
            local_cap: None,
        }
    }

    #[inline]
    pub fn clip(&self, r: T) -> T {
        let mut x = r;
        if let Some(lo) = self.local_floor {
            x = x.max_val(lo);
        }
        if let Some(hi) = self.local_cap {
            x = x.min_val(hi);
        }
        x
    }
}

/// Payoff family for the coupled `(y, v; Z)` reset SVJ ADI-PIDE solver.
#[derive(Clone, Debug, PartialEq)]
pub enum SvjCliquetContract<T: Real = f64> {
    /// Globally floored/capped cliquet:
    /// $$\text{Payoff} = N \cdot \mathrm{clip}\!\left(\sum_{m=1}^M \mathrm{clip}(R_m, l_m, c_m),\; G_{\min},\; G_{\max}\right).$$
    GlobalFlooredCapped {
        period_bounds: Vec<CliquetPeriodBounds<T>>,
        global_floor: Option<T>,
        global_cap: Option<T>,
    },
    /// Reverse cliquet:
    /// $$\text{Payoff} = N \cdot \max\!\left(G_{\min},\; C_{\text{coupon}} + \sum_{m=1}^M \min(0, R_m)\right).$$
    ReverseCliquet { coupon: T, global_floor: T },
    /// Napoleon:
    /// $$\text{Payoff} = N \cdot \max\!\left(G_{\min},\; C_{\text{coupon}} + \min_{1 \le m \le M} R_m\right).$$
    Napoleon { coupon: T, global_floor: T },
}

/// Full specification of a multi-period reset Cliquet, Reverse Cliquet, or Napoleon.
#[derive(Clone, Debug, PartialEq)]
pub struct SvjCliquetSpec<T: Real = f64> {
    /// Strictly increasing positive reset dates $0 < t_1 < t_2 < \dots < t_M = T$.
    pub reset_times: Vec<f64>,
    pub notional: T,
    pub contract: SvjCliquetContract<T>,
}

impl<T: Real> SvjCliquetSpec<T> {
    /// Convenience constructor for a uniformly bounded Globally Floored/Capped Cliquet.
    pub fn global_floored_capped_uniform(
        reset_times: Vec<f64>,
        notional: T,
        local_floor: Option<T>,
        local_cap: Option<T>,
        global_floor: Option<T>,
        global_cap: Option<T>,
    ) -> Result<Self, SvjPideError> {
        let m = reset_times.len();
        let spec = Self {
            reset_times,
            notional,
            contract: SvjCliquetContract::GlobalFlooredCapped {
                period_bounds: vec![
                    CliquetPeriodBounds {
                        local_floor,
                        local_cap,
                    };
                    m
                ],
                global_floor,
                global_cap,
            },
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Convenience constructor for a Reverse Cliquet.
    pub fn reverse_cliquet(
        reset_times: Vec<f64>,
        notional: T,
        coupon: T,
        global_floor: T,
    ) -> Result<Self, SvjPideError> {
        let spec = Self {
            reset_times,
            notional,
            contract: SvjCliquetContract::ReverseCliquet {
                coupon,
                global_floor,
            },
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Convenience constructor for a Napoleon option.
    pub fn napoleon(
        reset_times: Vec<f64>,
        notional: T,
        coupon: T,
        global_floor: T,
    ) -> Result<Self, SvjPideError> {
        let spec = Self {
            reset_times,
            notional,
            contract: SvjCliquetContract::Napoleon {
                coupon,
                global_floor,
            },
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), SvjPideError> {
        if self.reset_times.is_empty() {
            return Err(SvjPideError::InvalidParameters(
                "cliquet reset_times must be non-empty",
            ));
        }
        if self.reset_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || self.reset_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(SvjPideError::InvalidParameters(
                "cliquet reset_times must be finite, positive, and strictly increasing",
            ));
        }
        if !self.notional.all_lanes_finite() || self.notional.val() <= 0.0 {
            return Err(SvjPideError::InvalidParameters(
                "cliquet notional must be positive and finite",
            ));
        }
        match &self.contract {
            SvjCliquetContract::GlobalFlooredCapped {
                period_bounds,
                global_floor,
                global_cap,
            } => {
                if period_bounds.len() != self.reset_times.len() {
                    return Err(SvjPideError::InvalidParameters(
                        "period_bounds length must equal reset_times length",
                    ));
                }
                for pb in period_bounds {
                    if let Some(lo) = pb.local_floor
                        && !lo.all_lanes_finite()
                    {
                        return Err(SvjPideError::InvalidParameters(
                            "non-finite cliquet local_floor",
                        ));
                    }
                    if let Some(hi) = pb.local_cap
                        && !hi.all_lanes_finite()
                    {
                        return Err(SvjPideError::InvalidParameters(
                            "non-finite cliquet local_cap",
                        ));
                    }
                    if let (Some(lo), Some(hi)) = (pb.local_floor, pb.local_cap)
                        && lo.val() > hi.val()
                    {
                        return Err(SvjPideError::InvalidParameters(
                            "cliquet local_floor must be <= local_cap",
                        ));
                    }
                }
                if let Some(gf) = global_floor
                    && !gf.all_lanes_finite()
                {
                    return Err(SvjPideError::InvalidParameters(
                        "non-finite cliquet global_floor",
                    ));
                }
                if let Some(gc) = global_cap
                    && !gc.all_lanes_finite()
                {
                    return Err(SvjPideError::InvalidParameters(
                        "non-finite cliquet global_cap",
                    ));
                }
                if let (Some(gf), Some(gc)) = (global_floor, global_cap)
                    && gf.val() > gc.val()
                {
                    return Err(SvjPideError::InvalidParameters(
                        "cliquet global_floor must be <= global_cap",
                    ));
                }
            }
            SvjCliquetContract::ReverseCliquet {
                coupon,
                global_floor,
            }
            | SvjCliquetContract::Napoleon {
                coupon,
                global_floor,
            } => {
                if !coupon.all_lanes_finite() || !global_floor.all_lanes_finite() {
                    return Err(SvjPideError::InvalidParameters(
                        "non-finite Reverse Cliquet / Napoleon coupon or global_floor",
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn expiry(&self) -> f64 {
        *self.reset_times.last().unwrap_or(&0.0)
    }

    fn deterministic_price(&self, p: &SvjPideParams<T>) -> Result<T, SvjPideError> {
        let mut start = 0.;
        let mut z = T::zero();
        for (i, &end) in self.reset_times.iter().enumerate() {
            let ret = ((p.r - p.q) * (end - start)).exp_m1();
            z = apply_reset_transition(self, i + 1, z, ret);
            start = end;
        }
        let price = (-p.r * start).exp() * self.terminal_payoff(z);
        if !price.all_lanes_finite() {
            return Err(SvjPideError::NonFiniteResult(
                "non-finite deterministic cliquet price",
            ));
        }
        Ok(price)
    }

    /// Evaluate terminal payoff $P(Z_M)$ at maturity $t_M = T$.
    #[inline]
    pub fn terminal_payoff(&self, z_final: T) -> T {
        let raw = match &self.contract {
            SvjCliquetContract::GlobalFlooredCapped {
                global_floor,
                global_cap,
                ..
            } => {
                let mut x = z_final;
                if let Some(gf) = global_floor {
                    x = x.max_val(*gf);
                }
                if let Some(gc) = global_cap {
                    x = x.min_val(*gc);
                }
                x
            }
            SvjCliquetContract::ReverseCliquet {
                coupon,
                global_floor,
            }
            | SvjCliquetContract::Napoleon {
                coupon,
                global_floor,
            } => (*coupon + z_final).max_val(*global_floor),
        };
        self.notional * raw
    }
}

/// Configuration for the coupled `(y, v; Z)` reset SVJ ADI-PIDE Cliquet & Napoleon solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjCliquetConfig {
    /// 2D `(y, v)` ADI-PIDE configuration (`adi.nt` is the number of time steps per reset period).
    pub adi: SvjAdiConfig,
    /// Number of path-dependent state grid slices $N_Z$ (`>= 5`).
    pub nz: usize,
}

impl Default for SvjCliquetConfig {
    fn default() -> Self {
        Self {
            adi: SvjAdiConfig {
                nx: 75,
                nv: 25,
                nt: 24,
                x_concentration: 0.14,
                ..SvjAdiConfig::default()
            },
            nz: 41,
        }
    }
}

impl SvjCliquetConfig {
    pub fn validate(&self, n_periods: usize) -> Result<(), SvjPideError> {
        if self.nz < 5 || self.nz > 2_000 {
            return Err(SvjPideError::InvalidGrid("cliquet nz must lie in 5..=2000"));
        }
        self.adi.validate_with_slices(self.nz, n_periods.max(1))
    }
}

/// Pricing report from the coupled `(y, v; Z)` SVJ ADI-PIDE Cliquet / Napoleon solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjCliquetReport<T: Real = f64> {
    pub price: T,
    pub periods: usize,
    pub nz: usize,
    pub jump_iterations: usize,
}

/// Coupled `(y, v; Z)` Reset ADI-PIDE engine (Windcliff–Forsyth–Vetzal 2006)
/// for Globally Floored/Capped Cliquets, Reverse Cliquets, and Napoleons under 2D SVJ.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SvjCliquetEngine {
    pub config: SvjCliquetConfig,
}

impl SvjCliquetEngine {
    pub fn new(config: SvjCliquetConfig) -> Result<Self, SvjPideError> {
        config.validate(1)?;
        Ok(Self { config })
    }

    /// Price a Globally Floored/Capped Cliquet, Reverse Cliquet, or Napoleon via coupled
    /// `(y, v; Z)` reset 2D SVJ ADI-PIDE with shared directional Thomas LU factorizations
    /// and monotone PCHIP reset interpolation.
    pub fn price<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjCliquetSpec<T>,
    ) -> Result<SvjCliquetReport<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            let params = &*params.for_rollback()?;
            spec.validate()?;
            let m_periods = spec.reset_times.len();
            self.config.validate(m_periods)?;
            if params.deterministic() {
                return Ok(SvjCliquetReport {
                    price: spec.deterministic_price(params)?,
                    periods: m_periods,
                    nz: self.config.nz,
                    jump_iterations: 0,
                });
            }

            let total_t = spec.expiry();
            let max_dt = spec
                .reset_times
                .iter()
                .enumerate()
                .map(|(idx, &t)| {
                    if idx == 0 {
                        t
                    } else {
                        t - spec.reset_times[idx - 1]
                    }
                })
                .fold(0.0_f64, f64::max);

            // Build period log-return y-grid anchored exactly at y = 0.0, sized for the
            // per-period horizon so reset kinks around y = 0 are densely resolved.
            let y_hw = compute_period_y_half_width(params, max_dt, self.config.adi.x_half_width);
            let y_conc = self
                .config
                .adi
                .x_concentration
                .min(0.18 * max_dt.sqrt().clamp(0.45, 1.5));
            let gy =
                build_anchored_sinh_grid(self.config.adi.nx, -y_hw, y_hw, 0.0, y_conc, Some(0.0))?;
            let gv = build_variance_grid(
                self.config.adi.nv,
                params,
                total_t,
                self.config.adi.v_concentration,
            )?;
            let ny = gy.nodes.len();
            let nv = gv.nodes.len();
            let n2d = ny * nv;

            // Locate exact y = 0.0 node index.
            let y0_idx = gy
                .nodes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(i, _)| i)
                .unwrap();

            let mut stepper = SvjAdiStepper2D::new(gy, gv, self.config.adi.use_upwinding);

            // Precompute period simple returns R(y_i) = exp(y_i) - 1.
            let ret_y: Vec<T> = stepper
                .gx
                .nodes
                .iter()
                .map(|&y| T::from_f64(y.exp_m1()))
                .collect();
            let y_max_exp = stepper.gx.nodes[ny - 1].exp();

            let nz = self.config.nz;
            let mut pchip_z = PchipScratch::<T>::new(nz);
            let mut z_col_tmp = vec![T::zero(); nz];
            // Continuation surface W_m(v_j, Z_q) = V(t_m^+, y = 0, v_j, Z_q), stored as [q * nv + j].
            let mut next_z_grid: Vec<f64> = Vec::new();
            let mut next_w: Vec<T> = Vec::new();
            let mut next_extrap = (PchipExtrap::Flat, PchipExtrap::Flat);

            let mut rollback = Rollback::new(params, &self.config.adi, n2d, spec.notional.val());

            // Backward induction over periods m = M, M-1, ..., 1 (1-based index `period`).
            for period in (1..=m_periods).rev() {
                let t_end = spec.reset_times[period - 1];
                let t_start = if period == 1 {
                    0.0
                } else {
                    spec.reset_times[period - 2]
                };
                let dt_per = t_end - t_start;
                let is_last_period = period == m_periods;

                // Determine active Z-slices for state Z_{period - 1} entering this period.
                let (cur_z_grid, cur_extrap) = if period == 1 {
                    (vec![0.0_f64], (PchipExtrap::Flat, PchipExtrap::Flat))
                } else {
                    build_z_grid(spec, params, period - 1, nz)?
                };
                let n_slices = cur_z_grid.len();

                // Right-wing linear-in-exp(y) slope B_R(0) at t_end^- (nonzero only when
                // right wing is unbounded linear in e^y).
                let b_right_0 = right_wing_linear_slope(spec, period, params.r, total_t - t_end);

                // Initialize all `n_slices` 2D (y, v) slices at t_end^- via exact reset collapse:
                //   V(t_end^-, y_i, v_j, Z_q) = W_period(v_j, Z_q (+) c_period(R(y_i))).
                let mut slices = vec![vec![T::zero(); n2d]; n_slices];
                if is_last_period {
                    for (q, &zq_f) in cur_z_grid.iter().enumerate() {
                        let zq = T::from_f64(zq_f);
                        for (i, &ri) in ret_y.iter().enumerate() {
                            let z_after = apply_reset_transition(spec, period, zq, ri);
                            let pay = spec.terminal_payoff(z_after);
                            for j in 0..nv {
                                slices[q][i * nv + j] = pay;
                            }
                        }
                    }
                } else {
                    let prev_nz = next_z_grid.len();
                    for j in 0..nv {
                        for q_next in 0..prev_nz {
                            z_col_tmp[q_next] = next_w[q_next * nv + j];
                        }
                        pchip_z.fit(&next_z_grid, &z_col_tmp[..prev_nz]);
                        for (q, &zq_f) in cur_z_grid.iter().enumerate() {
                            let zq = T::from_f64(zq_f);
                            for (i, &ri) in ret_y.iter().enumerate() {
                                let z_after = apply_reset_transition(spec, period, zq, ri);
                                slices[q][i * nv + j] = pchip_z.eval(
                                    &next_z_grid,
                                    &z_col_tmp[..prev_nz],
                                    z_after,
                                    next_extrap.0,
                                    next_extrap.1,
                                );
                            }
                        }
                    }
                }

                // Time schedule over backward local period time tau in [0, dt_per],
                // aligned to any piecewise-constant intensity knots inside (t_start, t_end).
                let knot_local_phys: Vec<f64> = params
                    .intensity
                    .knot_times()
                    .iter()
                    .filter(|&&tk| tk > t_start && tk < t_end)
                    .map(|&tk| tk - t_start)
                    .collect();
                let schedule = build_backward_schedule(
                    T::from_f64(dt_per),
                    self.config.adi.nt,
                    self.config.adi.rannacher_steps,
                    &knot_local_phys,
                    &[],
                    n2d.saturating_mul(n_slices),
                )?;

                let has_b_right =
                    b_right_0.val() != 0.0 || b_right_0.has_nonzero_derivative_lanes();

                for step in &schedule {
                    let br_start = if has_b_right {
                        b_right_0 * (-params.q * step.tau_start).exp()
                    } else {
                        T::zero()
                    };
                    let br_end = if has_b_right {
                        b_right_0 * (-params.q * step.tau_end).exp()
                    } else {
                        T::zero()
                    };
                    rollback.advance(
                        &mut stepper,
                        step,
                        T::from_f64(t_end),
                        Boundary::Reset {
                            right: y_max_exp,
                            start_slope: br_start,
                            end_slope: br_end,
                        },
                        &mut slices,
                        None,
                    )?;
                }

                // Extract W_{period - 1}(v_j, Z_q) = V(t_start^+, y = 0, v_j, Z_q).
                if period == 1 {
                    let slice0 = &slices[0];
                    if slice0.iter().any(|x| !x.all_lanes_finite()) {
                        return Err(SvjPideError::NonFiniteResult(
                            "non-finite cliquet period-1 slice",
                        ));
                    }
                    // y = 0 is exact node y0_idx; interpolate smoothly in v at v0 via C^2 natural cubic spline.
                    let row = y0_idx * nv;
                    let price =
                        interp_1d_spline(&stepper.gv.nodes, &slice0[row..row + nv], params.v0);
                    if !price.all_lanes_finite() {
                        return Err(SvjPideError::NonFiniteResult("non-finite cliquet price"));
                    }
                    return Ok(SvjCliquetReport {
                        price,
                        periods: m_periods,
                        nz,
                        jump_iterations: rollback.iterations,
                    });
                } else {
                    next_w.resize(n_slices * nv, T::zero());
                    let row = y0_idx * nv;
                    for (q, slice_q) in slices.iter().enumerate() {
                        for j in 0..nv {
                            let val = slice_q[row + j];
                            if !val.all_lanes_finite() {
                                return Err(SvjPideError::NonFiniteResult(
                                    "non-finite cliquet reset surface",
                                ));
                            }
                            next_w[q * nv + j] = val;
                        }
                    }
                    next_z_grid = cur_z_grid;
                    next_extrap = cur_extrap;
                }
            }

            unreachable!("reset_times validated non-empty")
        })
    }
}

/// Apply the single-period state transition $Z_{\text{after}} = Z_{\text{before}} \oplus c_m(R_m)$
/// for 1-based `period`.
#[inline]
fn apply_reset_transition<T: Real>(
    spec: &SvjCliquetSpec<T>,
    period: usize,
    z_before: T,
    period_return: T,
) -> T {
    match &spec.contract {
        SvjCliquetContract::GlobalFlooredCapped { period_bounds, .. } => {
            z_before + period_bounds[period - 1].clip(period_return)
        }
        SvjCliquetContract::ReverseCliquet { .. } => z_before + period_return.min_val(T::zero()),
        SvjCliquetContract::Napoleon { .. } => {
            if period == 1 {
                period_return
            } else {
                z_before.min_val(period_return)
            }
        }
    }
}

/// Right-wing linear-in-$e^y$ asymptotic coefficient $B_R(0)$ at $t_m^-$ (zero for bounded payoffs).
fn right_wing_linear_slope<T: Real>(
    spec: &SvjCliquetSpec<T>,
    period: usize,
    r: T,
    remaining_to_maturity: f64,
) -> T {
    let df_rem = (-r * remaining_to_maturity).exp();
    match &spec.contract {
        SvjCliquetContract::GlobalFlooredCapped {
            period_bounds,
            global_cap,
            ..
        } => {
            if period_bounds[period - 1].local_cap.is_none() && global_cap.is_none() {
                spec.notional * df_rem
            } else {
                T::zero()
            }
        }
        SvjCliquetContract::ReverseCliquet { .. } => T::zero(),
        SvjCliquetContract::Napoleon { .. } => {
            if spec.reset_times.len() == 1 {
                spec.notional * df_rem
            } else {
                T::zero()
            }
        }
    }
}

/// Build an exact active $Z$-grid for state $Z_k$ ($k = \text{completed\_periods} \ge 1$)
/// sized from the actual completed period durations $\Delta t_0, \dots, \Delta t_{k-1}$,
/// together with left/right extrapolation policies.
fn build_z_grid<T: Real>(
    spec: &SvjCliquetSpec<T>,
    params: &SvjPideParams<T>,
    completed_periods: usize,
    nz: usize,
) -> Result<(Vec<f64>, (PchipExtrap, PchipExtrap)), SvjPideError> {
    let m_total = spec.reset_times.len();
    let mean_v = params.v0.val().max(params.theta.val()).max(0.04);
    let jump_v = params.intensity.max_primal(spec.expiry()) * params.jump_law.second_moment_f64();
    let carry_abs = (params.r.val() - params.q.val()).abs();
    let period_dt = |j: usize| -> f64 {
        let prev = if j == 0 { 0.0 } else { spec.reset_times[j - 1] };
        (spec.reset_times[j] - prev).max(0.02)
    };
    let period_sigma = |j: usize| -> f64 {
        let dt_j = period_dt(j);
        ((mean_v + jump_v) * dt_j).sqrt().max(0.12) + carry_abs * dt_j
    };

    match &spec.contract {
        SvjCliquetContract::GlobalFlooredCapped {
            period_bounds,
            global_floor,
            global_cap,
        } => {
            let mut z_min_reach = 0.0_f64;
            let mut z_max_reach = 0.0_f64;
            let mut has_unbounded_up = false;
            for (j, pb) in period_bounds[..completed_periods].iter().enumerate() {
                let mut lo = pb.local_floor.map(|v| v.val().max(-1.0)).unwrap_or(-1.0);
                if let Some(hi) = pb.local_cap {
                    lo = lo.min(hi.val());
                    z_max_reach += hi.val();
                } else {
                    has_unbounded_up = true;
                    z_max_reach += (4.5 * period_sigma(j)).exp_m1().clamp(1.0, 5.0);
                }
                z_min_reach += lo;
            }
            let mut fut_min = 0.0_f64;
            let mut fut_max = 0.0_f64;
            let mut fut_unbounded_up = false;
            for pb in &period_bounds[completed_periods..m_total] {
                let mut f_lo = pb.local_floor.map(|v| v.val().max(-1.0)).unwrap_or(-1.0);
                if let Some(hi) = pb.local_cap {
                    f_lo = f_lo.min(hi.val());
                    fut_max += hi.val();
                } else {
                    fut_unbounded_up = true;
                }
                fut_min += f_lo;
            }
            let z_lo = if let Some(gf) = global_floor {
                if !fut_unbounded_up {
                    let cutoff = gf.val() - fut_max;
                    let pad = 0.05 * (z_max_reach - z_min_reach).abs().max(0.1);
                    z_min_reach.max(cutoff - pad)
                } else {
                    z_min_reach
                }
            } else {
                z_min_reach
            };
            let cap_cutoff = global_cap.map(|gc| gc.val() - fut_min);
            let z_hi = if let Some(cutoff) = cap_cutoff {
                let pad = 0.05 * (z_max_reach - z_min_reach).abs().max(0.1);
                if has_unbounded_up {
                    if cutoff + pad <= z_max_reach * 2.5 {
                        cutoff + pad
                    } else {
                        z_max_reach
                    }
                } else {
                    z_max_reach.min(cutoff + pad)
                }
            } else {
                z_max_reach
            };
            let (lo, hi) = if z_hi <= z_lo + 1e-9 {
                let mid = 0.5 * (z_lo + z_hi);
                (mid - 0.05, mid + 0.05)
            } else {
                let q_lo = ((z_lo - 1e-3) * 20.0).floor() * 0.05;
                let q_hi = ((z_hi + 1e-3) * 20.0).ceil() * 0.05;
                (q_lo, q_hi)
            };
            let left_ex = if global_floor.is_some() {
                PchipExtrap::Flat
            } else {
                PchipExtrap::Linear
            };
            let right_ex = if !has_unbounded_up || cap_cutoff.is_some_and(|cut| hi >= cut) {
                PchipExtrap::Flat
            } else {
                PchipExtrap::Linear
            };
            Ok((linspace(lo, hi, nz), (left_ex, right_ex)))
        }
        SvjCliquetContract::ReverseCliquet {
            coupon,
            global_floor,
        } => {
            let reach_lo = -(completed_periods as f64);
            let kink = global_floor.val() - coupon.val();
            let pad = 0.06 * kink.abs().max(0.1);
            let raw_lo = reach_lo.max(kink - pad).min(-0.02);
            let lo = ((raw_lo - 1e-3) * 20.0).floor() * 0.05;
            let hi = 0.0_f64;
            Ok((linspace(lo, hi, nz), (PchipExtrap::Flat, PchipExtrap::Flat)))
        }
        SvjCliquetContract::Napoleon {
            coupon,
            global_floor,
        } => {
            let max_sigma_per = (0..completed_periods)
                .map(period_sigma)
                .fold(0.12_f64, f64::max);
            let kink = global_floor.val() - coupon.val();
            let pad = 0.06 * kink.abs().max(0.1);
            let raw_lo = (-1.0_f64).max(kink - pad).min(-0.05);
            let lo = ((raw_lo - 1e-3) * 20.0).floor() * 0.05;
            let raw_hi = (3.5 * max_sigma_per)
                .exp_m1()
                .clamp(0.45, 2.5)
                .max(kink + pad.max(0.5));
            let hi = ((raw_hi + 1e-3) * 10.0).ceil() * 0.1;
            let focus =
                ((kink * 20.0).round() * 0.05).clamp(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo));
            let c = 0.25 * (hi - lo).max(0.2);
            let g = build_anchored_sinh_grid(nz, lo, hi, focus, c, None)?;
            Ok((g.nodes, (PchipExtrap::Flat, PchipExtrap::Flat)))
        }
    }
}

fn compute_period_y_half_width<T: Real>(
    params: &SvjPideParams<T>,
    dt_period: f64,
    explicit: Option<f64>,
) -> f64 {
    compute_svj_half_width(
        params, dt_period, explicit, 0.02, 0.10, 4.0, 1.5, 1.75, 5.5, 0.25,
    )
}

fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![lo];
    }
    let step = (hi - lo) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| lo + step * i as f64).collect();
    v[0] = lo;
    v[n - 1] = hi;
    v
}

// ============================================================================
// Companion <T: Real> Andersen QE + Merton/Kou Jump Monte Carlo Oracle
// ============================================================================

/// Configuration for the companion Andersen (2008) QE + Merton/Kou Jump MC oracle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjMcConfig {
    /// Total draws, including a final singleton for an odd antithetic count.
    pub n_paths: usize,
    pub steps_per_year: usize,
    pub seed: u64,
    pub antithetic: bool,
}

impl Default for SvjMcConfig {
    fn default() -> Self {
        Self {
            n_paths: 40_000,
            steps_per_year: 120,
            seed: 0x5EED_C110_2026_u64,
            antithetic: true,
        }
    }
}

impl SvjMcConfig {
    pub fn validate(&self) -> Result<(), SvjPideError> {
        if self.n_paths < 2 || self.n_paths > 5_000_000 {
            return Err(SvjPideError::InvalidParameters(
                "MC n_paths must lie in 2..=5_000_000",
            ));
        }
        if self.steps_per_year < 4 || self.steps_per_year > 5_000 {
            return Err(SvjPideError::InvalidParameters(
                "MC steps_per_year must lie in 4..=5_000",
            ));
        }
        Ok(())
    }
}

// The deterministic intensity grid is shared by all paths. The work bound
// also keeps step indices in the first of the four disjoint Philox ranges.
#[derive(Default)]
struct JumpGrid<T> {
    // Poisson mean and compensated log carry for each physical step.
    steps: Vec<(T, T)>,
    compensator: Option<T>,
    active_zero: Vec<(u32, T)>,
    expected_jumps: f64,
}

impl<T: Real> JumpGrid<T> {
    fn append(
        &mut self,
        config: &SvjMcConfig,
        params: &SvjPideParams<T>,
        start: f64,
        duration: T,
        minimum_steps: usize,
    ) -> Result<(T, std::ops::Range<usize>), SvjPideError> {
        let n =
            ((duration.val() * config.steps_per_year as f64).ceil() as usize).max(minimum_steps);
        let first = self.steps.len();
        let end = first.saturating_add(n);
        let cap = MAX_SVJ_GRID_NODES.min(MAX_SVJ_WORK_UNITS / config.n_paths);
        if end > cap {
            return Err(SvjPideError::WorkCapExceeded {
                requested: end,
                cap,
            });
        }
        let dt = duration / n as f64;
        let base = T::from_f64(start);
        for i in 0..n {
            let rate = params
                .intensity
                .step_average(base + dt * i as f64, base + dt * (i + 1) as f64);
            let mu = rate * dt;
            if !mu.all_lanes_finite() || mu.val() < 0. {
                return Err(SvjPideError::InvalidParameters("invalid Poisson step mean"));
            }
            if mu.val() == 0. && mu.has_nonzero_derivative_lanes() {
                self.active_zero.push(((first + i) as u32, mu));
            }
            // A passive zero does not require the jump's exponential moment.
            let adjustment = if rate.val() == 0. && !rate.has_nonzero_derivative_lanes() {
                T::zero()
            } else {
                rate * *self
                    .compensator
                    .get_or_insert_with(|| params.jump_law.jump_compensator())
            };
            let drift = (params.r - params.q - adjustment) * dt;
            if !drift.all_lanes_finite() {
                return Err(SvjPideError::NonFiniteResult(
                    "invalid compensated SVJ drift",
                ));
            }
            self.expected_jumps += mu.val();
            self.steps.push((mu, drift));
        }
        let passes = if self.active_zero.is_empty() { 1 } else { 3 };
        let work = end
            .saturating_add(self.expected_jumps.ceil() as usize)
            .saturating_mul(config.n_paths)
            .saturating_mul(passes);
        if work > MAX_SVJ_WORK_UNITS {
            return Err(SvjPideError::WorkCapExceeded {
                requested: work,
                cap: MAX_SVJ_WORK_UNITS,
            });
        }
        Ok((dt, first..end))
    }
}

/// Monte Carlo estimate and standard error from [`SvjQeJumpMcOracle`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjMcEstimate<T: Real = f64> {
    pub price: T,
    pub std_error: f64,
    pub n_paths: usize,
}

/// Companion generic `<T: Real>` Andersen (2008) Quadratic-Exponential (QE) Heston +
/// Compound Poisson Merton/Kou Jump Monte Carlo oracle for independent verification
/// of SVJ European, Barrier (with Brownian-bridge diffusion hit + jump-overshoot
/// rebates), Cliquet, Reverse Cliquet, and Napoleon PIDE prices.
/// The work estimate includes time steps, expected jumps, and two extra path
/// evaluations for first- and second-order AD at zero intensity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SvjQeJumpMcOracle {
    pub config: SvjMcConfig,
}

impl SvjQeJumpMcOracle {
    pub fn new(config: SvjMcConfig) -> Result<Self, SvjPideError> {
        config.validate()?;
        Ok(Self { config })
    }

    fn known<T: Real>(&self, price: T) -> Result<SvjMcEstimate<T>, SvjPideError> {
        if !price.all_lanes_finite() {
            return Err(SvjPideError::NonFiniteResult("non-finite SVJ MC estimate"));
        }
        Ok(SvjMcEstimate {
            price,
            std_error: 0.,
            n_paths: self.config.n_paths,
        })
    }

    /// Price a European call or put via QE + Merton/Kou Jump MC.
    pub fn price_european<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        strike: T,
        expiry: T,
        is_call: bool,
    ) -> Result<SvjMcEstimate<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            if !strike.all_lanes_finite()
                || !expiry.all_lanes_finite()
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(SvjPideError::InvalidParameters(
                    "invalid strike or expiry in SVJ MC",
                ));
            }
            if expiry.val() == 0.0 {
                return self.known(intrinsic(params.spot, strike, is_call));
            }
            let mut grid = JumpGrid::default();
            let (dt, steps) = grid.append(&self.config, params, 0., expiry, 8)?;
            if params.deterministic() {
                return self.known(deterministic_vanilla(
                    (params.spot, strike, params.r, params.q, expiry),
                    is_call,
                    false,
                ));
            }
            let moments = HestonQeMoments::new(params.kappa, dt);
            let df_t = (-params.r * expiry).exp();
            let rng = PhiloxRng::new(self.config.seed);

            self.run_mc_samples(&grid, |sample_idx, anti, forced| {
                let mut x = params.spot.ln();
                let mut v = params.v0;
                let mut log_lr = T::zero();
                for s in steps.clone() {
                    let (mu, drift) = grid.steps[s];
                    let (dx_diff, v_next, _, _) =
                        qe_step(params, v, moments, drift, &rng, sample_idx, s as u32, anti);
                    let (jumps, step_lr) = sample_jumps(
                        &params.jump_law,
                        mu,
                        &rng,
                        sample_idx,
                        s as u32,
                        anti,
                        forced,
                    )?;
                    log_lr += step_lr;
                    x += dx_diff + jumps.fold(T::zero(), |a, b| a + b);
                    v = v_next;
                }
                let spot_t = x.exp();
                let pay = if is_call {
                    (spot_t - strike).max_val(T::zero())
                } else {
                    (strike - spot_t).max_val(T::zero())
                };
                Ok(df_t * pay * log_lr.exp())
            })
        })
    }

    /// Price a single or double barrier option (with `RebateAtHit` or `RebateAtExpiry`,
    /// Brownian-bridge continuous diffusion monitoring, and exact jump-overshoot detection)
    /// via QE + Merton/Kou Jump MC.
    ///
    /// Bridges use the simulated variance clock with jumps at step midpoints.
    /// Hit-time discounting uses the midpoint of the crossed subinterval.
    /// Pathwise derivatives freeze the sampled crossing decisions.
    pub fn price_barrier<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
    ) -> Result<SvjMcEstimate<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            spec.validate()?;

            let is_ki = spec.knock_in();
            if spec.touched(params.spot.val()) {
                if is_ki {
                    return self.price_european(params, spec.strike, spec.expiry, spec.is_call);
                } else {
                    return self.known(spec.hit_rebate(params.r, T::zero()));
                }
            }
            if spec.expiry.val() == 0.0 {
                return self.known(if is_ki {
                    spec.rebate
                } else {
                    intrinsic(params.spot, spec.strike, spec.is_call)
                });
            }

            let ln_l = spec.lower_barrier.map(f64::ln);
            let ln_u = spec.upper_barrier.map(f64::ln);
            let mut grid = JumpGrid::default();
            let (dt, steps) = grid.append(&self.config, params, 0., spec.expiry, 16)?;
            if params.deterministic() {
                return self.known(spec.deterministic_price(params)?.0);
            }
            let moments = HestonQeMoments::new(params.kappa, dt);
            let df_t = (-params.r * spec.expiry).exp();
            let rng = PhiloxRng::new(self.config.seed);

            self.run_mc_samples(&grid, |sample_idx, anti, forced| {
                let mut x = params.spot.ln();
                let mut v = params.v0;
                let mut hit = false;
                let mut hit_time = spec.expiry;
                let mut log_lr = T::zero();

                for s in steps.clone() {
                    let (mu, drift) = grid.steps[s];
                    let (dx_diff, v_next, var_step, z_mid) =
                        qe_step(params, v, moments, drift, &rng, sample_idx, s as u32, anti);
                    let (jumps, step_lr) = sample_jumps(
                        &params.jump_law,
                        mu,
                        &rng,
                        sample_idx,
                        s as u32,
                        anti,
                        forced,
                    )?;
                    log_lr += step_lr;
                    let u_aux = rng.uniform4(
                        sample_idx.wrapping_mul(2).wrapping_add(u64::from(anti)),
                        (s as u32).wrapping_add(0x4000_0000),
                    );
                    let t0 = dt * s as f64;
                    let t1 = dt * (s + 1) as f64;

                    if jumps.len() == 0 {
                        let x_next = x + dx_diff;
                        if !hit
                            && check_diffusive_hit(
                                x.val(),
                                x_next.val(),
                                var_step,
                                ln_l,
                                ln_u,
                                u_aux[0],
                                u_aux[1],
                            )
                        {
                            hit = true;
                            hit_time = (t0 + t1) * 0.5;
                        }
                        x = x_next;
                    } else {
                        // Conditional midpoint in variance time. The two halves
                        // must sum to the original stock draw, even with no jump size.
                        let bridge = z_mid * var_step.sqrt() * 0.5;
                        let x_mid = x + (dx_diff * 0.5 + bridge);
                        if !hit
                            && check_diffusive_hit(
                                x.val(),
                                x_mid.val(),
                                0.5 * var_step,
                                ln_l,
                                ln_u,
                                u_aux[0],
                                u_aux[1],
                            )
                        {
                            hit = true;
                            hit_time = t0 + dt * 0.25;
                        }
                        let mut x_cur = x_mid;
                        for dj in jumps {
                            x_cur += dj;
                            if !hit && is_outside(x_cur.val(), ln_l, ln_u) {
                                hit = true;
                                hit_time = (t0 + t1) * 0.5;
                            }
                        }
                        let x_next = x_cur + (dx_diff * 0.5 - bridge);
                        if !hit
                            && check_diffusive_hit(
                                x_cur.val(),
                                x_next.val(),
                                0.5 * var_step,
                                ln_l,
                                ln_u,
                                u_aux[2],
                                u_aux[3],
                            )
                        {
                            hit = true;
                            hit_time = t0 + dt * 0.75;
                        }
                        x = x_next;
                    }
                    v = v_next;
                    if hit && !is_ki {
                        break;
                    }
                }

                let raw_pv = if is_ki {
                    if hit {
                        let spot_t = x.exp();
                        let pay = if spec.is_call {
                            (spot_t - spec.strike).max_val(T::zero())
                        } else {
                            (spec.strike - spot_t).max_val(T::zero())
                        };
                        df_t * pay
                    } else {
                        df_t * spec.rebate
                    }
                } else if hit {
                    match spec.rebate_timing {
                        SvjRebateTiming::RebateAtHit => (-params.r * hit_time).exp() * spec.rebate,
                        SvjRebateTiming::RebateAtExpiry => df_t * spec.rebate,
                    }
                } else {
                    let spot_t = x.exp();
                    let pay = if spec.is_call {
                        (spot_t - spec.strike).max_val(T::zero())
                    } else {
                        (spec.strike - spot_t).max_val(T::zero())
                    };
                    df_t * pay
                };
                Ok(raw_pv * log_lr.exp())
            })
        })
    }

    /// Price a Globally Floored/Capped Cliquet, Reverse Cliquet, or Napoleon via QE + Jump MC.
    pub fn price_cliquet<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjCliquetSpec<T>,
    ) -> Result<SvjMcEstimate<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            spec.validate()?;

            let total_t = spec.expiry();
            let df_t = (-params.r * total_t).exp();
            let rng = PhiloxRng::new(self.config.seed);

            let mut grid = JumpGrid::default();
            let mut periods = Vec::new();
            let mut prev_t = 0.;
            for &t_end in &spec.reset_times {
                let (dt, steps) =
                    grid.append(&self.config, params, prev_t, T::from_f64(t_end - prev_t), 4)?;
                periods.push((HestonQeMoments::new(params.kappa, dt), steps));
                prev_t = t_end;
            }
            if params.deterministic() {
                return self.known(spec.deterministic_price(params)?);
            }

            self.run_mc_samples(&grid, |sample_idx, anti, forced| {
                let mut v = params.v0;
                let mut z_state = T::zero();
                let mut log_lr = T::zero();

                for (p_idx, &(moments, ref steps)) in periods.iter().enumerate() {
                    let mut y_per = T::zero();
                    for s in steps.clone() {
                        let (mu, drift) = grid.steps[s];
                        let (dy_diff, v_next, _, _) =
                            qe_step(params, v, moments, drift, &rng, sample_idx, s as u32, anti);
                        let (jumps, step_lr) = sample_jumps(
                            &params.jump_law,
                            mu,
                            &rng,
                            sample_idx,
                            s as u32,
                            anti,
                            forced,
                        )?;
                        log_lr += step_lr;
                        y_per += dy_diff + jumps.fold(T::zero(), |a, b| a + b);
                        v = v_next;
                    }
                    let ret = y_per.exp_m1();
                    z_state = apply_reset_transition(spec, p_idx + 1, z_state, ret);
                }

                Ok(df_t * spec.terminal_payoff(z_state) * log_lr.exp())
            })
        })
    }

    fn run_mc_samples<T: Real, F>(
        &self,
        grid: &JumpGrid<T>,
        eval_path: F,
    ) -> Result<SvjMcEstimate<T>, SvjPideError>
    where
        F: Fn(u64, bool, &[u32]) -> Result<T, SvjPideError>,
    {
        let rng = PhiloxRng::new(self.config.seed);
        let path = |idx, anti| -> Result<T, SvjPideError> {
            let base = eval_path(idx, anti, &[])?;
            if grid.active_zero.is_empty() {
                return Ok(base);
            }
            // At zero intensity the Poisson score is singular. The first
            // two derivatives are add-one and add-two payoff differences.
            // Sample their step sums uniformly with common random numbers.
            let n = grid.active_zero.len() as f64;
            let u = rng.uniform4(2 * idx + u64::from(anti), u32::MAX);
            let (i, a) = grid.active_zero[(u[0] * n) as usize];
            let (j, b) = grid.active_zero[(u[1] * n) as usize];
            let one = eval_path(idx, anti, &[i])?;
            let two = eval_path(idx, anti, &[i, j])?;
            let delta = one - base;
            // In expectation the two single-insertion terms are equal.
            Ok(base + (a * n) * (delta + (b * (0.5 * n)) * ((two - one) - delta)))
        };
        let SvjMcConfig {
            n_paths,
            antithetic,
            ..
        } = self.config;
        let mut stats = AntitheticStats::new(antithetic);
        let invalid = |_| SvjPideError::NonFiniteResult("invalid SVJ MC moments");
        let mut mean = AntitheticMean::new(antithetic);
        for i in 0..n_paths {
            let idx = if antithetic { i / 2 } else { i };
            let value = path(idx as u64, antithetic && i % 2 == 1)?;
            stats.push(value.val()).map_err(invalid)?;
            mean.push(value);
        }
        let (_, std_error) = stats.finish().map_err(invalid)?;
        let price = mean.finish().map_err(invalid)?;
        if !price.all_lanes_finite() {
            return Err(SvjPideError::NonFiniteResult("non-finite SVJ MC estimate"));
        }
        Ok(SvjMcEstimate {
            price,
            std_error,
            n_paths,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn qe_step<T: Real>(
    params: &SvjPideParams<T>,
    v: T,
    moments: HestonQeMoments<T>,
    drift: T,
    rng: &PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    antithetic: bool,
) -> (T, T, f64, f64) {
    let n4 = rng.normal4(path_idx, step_idx);
    let sign = if antithetic { -1.0 } else { 1.0 };
    let z_v = n4[0] * sign;
    let z_x = n4[1] * sign;

    let dt = moments.dt();
    let (m, vf, v_det_int) = moments.evaluate(v, params.theta);
    let rho = params.rho;
    let (v_next, log_factor) = ql_models::smooth_heston_qe_step(
        m,
        params.sigma_v,
        vf,
        T::from_f64(z_v),
        rho,
        v_det_int,
        dt,
    );
    let v_bar = (v_det_int + (v_next - m) * (dt * 0.5)).max_val(T::zero());
    let one_minus_rho2 = (T::one() - rho * rho).max_val(T::zero());
    let diff_var = (one_minus_rho2 * v_bar).max_val(T::zero());
    let orth_term = if diff_var.val() > 0. {
        diff_var.sqrt() * z_x
    } else {
        T::zero()
    };
    let dx = drift + log_factor - one_minus_rho2 * v_bar * 0.5 + orth_term;
    (dx, v_next, v_bar.val(), n4[2] * sign)
}

fn sample_poisson_count(mean: f64, u: f64) -> Result<usize, SvjPideError> {
    let mut p = (-mean).exp();
    if p.is_normal() {
        let mut cdf = p;
        let mut k = 0;
        while u > cdf {
            k += 1;
            p *= mean / k as f64;
            if cdf + p == cdf {
                return Err(SvjPideError::NonFiniteResult("stalled Poisson inversion"));
            }
            cdf += p;
        }
        return Ok(k);
    }
    // When the initial mass underflows, invert Q(k+1, mean) directly.
    // Above 708 the Poisson tail at twice the mean is below 2^-33,
    // the smallest distance of a Philox midpoint uniform from one.
    let (mut lo, mut hi) = (0, (2. * mean).ceil() as usize);
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        let (tail, cdf) = try_incomplete_gamma_pq_f64(k as f64 + 1., mean)
            .map_err(|_| SvjPideError::NonFiniteResult("failed Poisson inversion"))?;
        let reached = if u > 0.5 { tail <= 1. - u } else { u <= cdf };
        if reached {
            hi = k;
        } else {
            lo = k + 1;
        }
    }
    Ok(lo)
}

fn sample_one_jump<T: Real>(
    law: &SvjJumpLaw<T>,
    rng: &PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    anti: bool,
    jump_idx: u32,
) -> T {
    let pid = path_idx
        .wrapping_mul(2)
        .wrapping_add(u64::from(anti))
        .wrapping_add((jump_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    match *law {
        SvjJumpLaw::Merton { mu_j, sigma_j } => {
            let z = rng.normal4(pid, step_idx.wrapping_add(0xC000_0000))[0];
            mu_j + sigma_j * z
        }
        SvjJumpLaw::KouDoubleExp {
            p_up,
            eta_up,
            eta_down,
        } => {
            // Single-uniform continuous inverse CDF of Kou double-exponential:
            //   u < 1 - p_up => ln(u / (1 - p_up)) / eta_down < 0
            //   u >= 1 - p_up => -ln((1 - u) / p_up) / eta_up >= 0
            // Continuous at u = 1 - p_up (value 0) with exact pathwise AD wrt p_up, eta_up, eta_down.
            let u_raw = rng.uniform4(pid, step_idx.wrapping_add(0xC000_0000))[0];
            let u = u_raw.clamp(1e-15, 1.0 - 1e-15);
            let q_down = T::one() - p_up;
            if q_down.val() > 0.0 && (p_up.val() <= 0.0 || u < q_down.val()) {
                (T::from_f64(u) / q_down).ln() / eta_down
            } else {
                -(T::from_f64(1.0 - u) / p_up).ln() / eta_up
            }
        }
    }
}

#[inline]
fn poisson_step_log_lr<T: Real>(n_jumps: usize, mu: T) -> T {
    let mu_v = mu.val();
    if mu_v > 0.0 && mu.has_nonzero_derivative_lanes() {
        if n_jumps == 0 {
            return -(mu - mu_v);
        }
        T::from_f64(n_jumps as f64) * (mu / mu_v).ln() - (mu - mu_v)
    } else {
        T::zero()
    }
}

fn sample_jumps<'a, T: Real>(
    law: &'a SvjJumpLaw<T>,
    mu: T,
    rng: &'a PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    anti: bool,
    forced: &[u32],
) -> Result<(impl ExactSizeIterator<Item = T> + 'a, T), SvjPideError> {
    let count = if mu.val() == 0. {
        forced.iter().filter(|&&s| s == step_idx).count()
    } else {
        let pid = path_idx * 2 + u64::from(anti);
        let u = rng.uniform4(pid, step_idx + 0x8000_0000)[0];
        sample_poisson_count(mu.val(), u)?
    };
    let jumps =
        (0..count).map(move |k| sample_one_jump(law, rng, path_idx, step_idx, anti, k as u32));
    Ok((jumps, poisson_step_log_lr(count, mu)))
}

#[inline]
fn is_outside(x: f64, ln_l: Option<f64>, ln_u: Option<f64>) -> bool {
    ln_l.is_some_and(|l| x <= l) || ln_u.is_some_and(|u| x >= u)
}

#[inline]
fn check_diffusive_hit(
    x0: f64,
    x1: f64,
    var_step: f64,
    ln_l: Option<f64>,
    ln_u: Option<f64>,
    u_lo: f64,
    u_hi: f64,
) -> bool {
    if is_outside(x0, ln_l, ln_u) || is_outside(x1, ln_l, ln_u) {
        return true;
    }
    if var_step <= 0. {
        return false;
    }
    let hit = |wall: f64| (-2. * (x0 - wall) * (x1 - wall) / var_step).exp();
    let p_lo = ln_l.map_or(0., hit);
    if u_lo < p_lo {
        return true;
    }
    let Some(upper) = ln_u else { return false };
    let p_hi = hit(upper);
    let Some(lower) = ln_l else {
        return u_hi < p_hi;
    };
    // Sample the upper hit conditional on no lower hit. The probability
    // of an upper-only hit is between p_hi - p_lo and p_hi.
    let threshold = u_hi * (1. - p_lo);
    if threshold >= p_hi {
        return false;
    }
    if threshold < p_hi - p_lo {
        return true;
    }
    let [x0, x1, lo, hi] = [x0, x1, lower, upper].map(Wide::from_f64);
    let log_survival = corridor_cell_log_survival(
        x0 - lo,
        hi - x0,
        x1 - lo,
        hi - x1,
        hi - lo,
        x1 - x0,
        Wide::from_f64(var_step),
    );
    (1. - u_hi) * (1. - p_lo) > log_survival.to_f64().exp()
}
