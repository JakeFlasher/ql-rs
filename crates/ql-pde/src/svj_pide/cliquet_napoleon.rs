//! Coupled `(y, v; Z)` Reset ADI-PIDE solver (Windcliff–Forsyth–Vetzal 2006) for
//! Globally Floored/Capped Cliquets, Reverse Cliquets, and Napoleons under 2D Bates
//! and Kou Double-Exponential SVJ dynamics, plus a companion generic `<T: Real>`
//! Andersen QE + Merton/Kou Jump Monte Carlo verification oracle.

use super::{
    JumpOperator1D, PchipExtrap, PchipScratch, SvjAdiConfig, SvjAdiStepper2D, SvjBarrierKind,
    SvjBarrierSpec, SvjJumpLaw, SvjPideError, SvjPideParams, SvjRebateTiming, WingAsymptotic,
    XBoundaryMode, build_anchored_sinh_grid, build_backward_schedule, build_variance_grid,
    compute_svj_half_width, interp_1d_spline,
};
use crate::AdiScheme;
use ql_ad::{Real, TapeScope};
use ql_math::PhiloxRng;
use ql_math::ou_moments::decay_ratio;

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
            params.validate()?;
            spec.validate()?;
            let m_periods = spec.reset_times.len();
            self.config.validate(m_periods)?;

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

            let jump_op =
                JumpOperator1D::build(&gy.nodes, &params.jump_law, self.config.adi.merton_quad)?;
            let kappa_j = params.jump_law.jump_compensator();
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
            let mut u_old = vec![T::zero(); n2d];
            let mut u_iter = vec![T::zero(); n2d];
            let mut u_tilde = vec![T::zero(); n2d];
            let mut j_old = vec![T::zero(); n2d];
            let mut j_new = vec![T::zero(); n2d];
            let mut source = vec![T::zero(); n2d];

            // Continuation surface W_m(v_j, Z_q) = V(t_m^+, y = 0, v_j, Z_q), stored as [q * nv + j].
            let mut next_z_grid: Vec<f64> = Vec::new();
            let mut next_w: Vec<T> = Vec::new();
            let mut next_extrap = (PchipExtrap::Flat, PchipExtrap::Flat);

            let mut total_jump_iters = 0usize;
            let scale = spec.notional.val().max(1.0);
            let tol = self.config.adi.fixed_point_tol * scale;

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

                // Evolve all `n_slices` slices backward from t_end^- to t_start^+
                // sharing identical directional Thomas LU factorizations!
                for step in &schedule {
                    let h = step.h;
                    let (th, scheme) = if step.is_rannacher {
                        (T::one(), AdiScheme::Douglas)
                    } else {
                        (T::from_f64(self.config.adi.theta), self.config.adi.scheme)
                    };
                    let phys_t0 = T::from_f64(t_end) - step.tau_end;
                    let phys_t1 = T::from_f64(t_end) - step.tau_start;
                    let bar_lambda = params.intensity.step_average(phys_t0, phys_t1);
                    let jumps_active =
                        bar_lambda.val() > 0.0 || bar_lambda.has_nonzero_derivative_lanes();

                    // Factor (I - th*h*A1) and (I - th*h*A2) ONCE for all `n_slices` slices!
                    let always_rebuild = params.intensity.is_time_dependent()
                        || bar_lambda.has_nonzero_derivative_lanes();
                    stepper.prepare_step(
                        params,
                        kappa_j,
                        bar_lambda,
                        h,
                        th,
                        true,
                        always_rebuild,
                    )?;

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
                    let br_drift_src = if has_b_right {
                        let br_avg = if step.is_rannacher {
                            br_end
                        } else {
                            (br_start + br_end) * 0.5
                        };
                        (params.r - params.q) * br_avg * y_max_exp
                    } else {
                        T::zero()
                    };

                    let bc = XBoundaryMode::AsymptoticReset;
                    let max_passes = if !jumps_active {
                        1
                    } else {
                        self.config.adi.max_fixed_point_iters
                    };

                    for u in &mut slices {
                        u_old.copy_from_slice(u);
                        stepper.compute_base_operators(&u_old, params, bc);
                        if jumps_active && !step.is_rannacher {
                            jump_op.apply_2d(
                                &u_old,
                                nv,
                                |j| WingAsymptotic {
                                    a_left: u_old[j],
                                    b_left: T::zero(),
                                    a_right: u_old[(ny - 1) * nv + j] - br_start * y_max_exp,
                                    b_right: br_start,
                                },
                                bar_lambda,
                                &mut j_old,
                            );
                        }

                        u_iter.copy_from_slice(&u_old);
                        let mut step_iters = 0usize;
                        let mut last_diff = 0.0_f64;
                        for pass in 0..max_passes {
                            step_iters = pass + 1;
                            if jumps_active {
                                jump_op.apply_2d(
                                    &u_iter,
                                    nv,
                                    |j| WingAsymptotic {
                                        a_left: u_iter[j],
                                        b_left: T::zero(),
                                        a_right: u_iter[(ny - 1) * nv + j] - br_end * y_max_exp,
                                        b_right: br_end,
                                    },
                                    bar_lambda,
                                    &mut j_new,
                                );
                            }
                            // Interior nodes i in 1..ny-1 get jump source; boundary nodes
                            // i = 0, ny - 1 already cancel (-lambda u + lambda I[u]) analytically.
                            for j in 0..nv {
                                source[j] = T::zero();
                                source[(ny - 1) * nv + j] = br_drift_src;
                            }
                            for i in 1..ny - 1 {
                                for j in 0..nv {
                                    let k = i * nv + j;
                                    source[k] = if !jumps_active {
                                        T::zero()
                                    } else if step.is_rannacher {
                                        j_new[k]
                                    } else {
                                        (j_old[k] + j_new[k]) * 0.5
                                    };
                                }
                            }

                            stepper.adi_pass(
                                &u_old,
                                &source,
                                params,
                                h,
                                th,
                                scheme,
                                bc,
                                &mut u_tilde,
                            );

                            let mut diff = 0.0_f64;
                            for k in 0..n2d {
                                let d = (u_tilde[k].val() - u_iter[k].val()).abs();
                                if d > diff {
                                    diff = d;
                                }
                            }
                            last_diff = diff;
                            u.copy_from_slice(&u_tilde);
                            u_iter.copy_from_slice(u);
                            if !jumps_active || (pass >= 1 && diff <= tol) {
                                break;
                            }
                        }
                        if jumps_active && (max_passes < 2 || last_diff > tol) {
                            return Err(SvjPideError::ConvergenceFailure {
                                iterations: step_iters,
                                residual: last_diff,
                            });
                        }
                        total_jump_iters += step_iters;
                    }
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
                        jump_iterations: total_jump_iters,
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
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SvjQeJumpMcOracle {
    pub config: SvjMcConfig,
}

impl SvjQeJumpMcOracle {
    pub fn new(config: SvjMcConfig) -> Result<Self, SvjPideError> {
        config.validate()?;
        Ok(Self { config })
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
                let pay = if is_call {
                    (params.spot - strike).max_val(T::zero())
                } else {
                    (strike - params.spot).max_val(T::zero())
                };
                if !pay.all_lanes_finite() {
                    return Err(SvjPideError::NonFiniteResult("non-finite SVJ MC estimate"));
                }
                return Ok(SvjMcEstimate {
                    price: pay,
                    std_error: 0.0,
                    n_paths: self.config.n_paths,
                });
            }
            let n_steps =
                ((expiry.val() * self.config.steps_per_year as f64).ceil() as usize).max(8);
            let dt = expiry / n_steps as f64;
            let df_t = (-params.r * expiry).exp();
            let kappa_j = params.jump_law.jump_compensator();
            let rng = PhiloxRng::new(self.config.seed);

            self.run_mc_samples(|sample_idx, anti| {
                let mut x = params.spot.ln();
                let mut v = params.v0;
                let mut log_lr = T::zero();
                for s in 0..n_steps {
                    let t0 = dt * s as f64;
                    let t1 = dt * (s + 1) as f64;
                    let bar_lam = params.intensity.step_average(t0, t1);
                    let (dx_diff, v_next) = qe_step(
                        params, v, dt, bar_lam, kappa_j, &rng, sample_idx, s as u32, anti,
                    );
                    let (dj, step_lr) = sample_compound_jump_with_lr(
                        &params.jump_law,
                        bar_lam * dt,
                        &rng,
                        sample_idx,
                        s as u32,
                        anti,
                    );
                    log_lr += step_lr;
                    x += dx_diff + dj;
                    v = v_next;
                }
                let spot_t = x.exp();
                let pay = if is_call {
                    (spot_t - strike).max_val(T::zero())
                } else {
                    (strike - spot_t).max_val(T::zero())
                };
                df_t * pay * log_lr.exp()
            })
        })
    }

    /// Price a single or double barrier option (with `RebateAtHit` or `RebateAtExpiry`,
    /// Brownian-bridge continuous diffusion monitoring, and exact jump-overshoot detection)
    /// via QE + Merton/Kou Jump MC.
    pub fn price_barrier<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
    ) -> Result<SvjMcEstimate<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            spec.validate()?;

            let spot_v = params.spot.val();
            let breached0 = spec.lower_barrier.is_some_and(|l| spot_v <= l)
                || spec.upper_barrier.is_some_and(|u| spot_v >= u);
            let is_ki = matches!(
                spec.kind,
                SvjBarrierKind::UpIn | SvjBarrierKind::DownIn | SvjBarrierKind::DoubleKnockIn
            );
            if breached0 {
                if is_ki {
                    return self.price_european(params, spec.strike, spec.expiry, spec.is_call);
                } else {
                    let pv = match spec.rebate_timing {
                        SvjRebateTiming::RebateAtHit => spec.rebate,
                        SvjRebateTiming::RebateAtExpiry => {
                            spec.rebate * (-params.r * spec.expiry).exp()
                        }
                    };
                    if !pv.all_lanes_finite() {
                        return Err(SvjPideError::NonFiniteResult("non-finite SVJ MC estimate"));
                    }
                    return Ok(SvjMcEstimate {
                        price: pv,
                        std_error: 0.0,
                        n_paths: self.config.n_paths,
                    });
                }
            }
            if spec.expiry.val() == 0.0 {
                let pay = if is_ki {
                    spec.rebate
                } else if spec.is_call {
                    (params.spot - spec.strike).max_val(T::zero())
                } else {
                    (spec.strike - params.spot).max_val(T::zero())
                };
                if !pay.all_lanes_finite() {
                    return Err(SvjPideError::NonFiniteResult("non-finite SVJ MC estimate"));
                }
                return Ok(SvjMcEstimate {
                    price: pay,
                    std_error: 0.0,
                    n_paths: self.config.n_paths,
                });
            }

            let ln_l = spec.lower_barrier.map(f64::ln);
            let ln_u = spec.upper_barrier.map(f64::ln);
            let n_steps =
                ((spec.expiry.val() * self.config.steps_per_year as f64).ceil() as usize).max(16);
            let dt = spec.expiry / n_steps as f64;
            let df_t = (-params.r * spec.expiry).exp();
            let kappa_j = params.jump_law.jump_compensator();
            let rng = PhiloxRng::new(self.config.seed);

            self.run_mc_samples(|sample_idx, anti| {
                let mut x = params.spot.ln();
                let mut v = params.v0;
                let mut hit = false;
                let mut hit_time = spec.expiry;
                let mut log_lr = T::zero();

                for s in 0..n_steps {
                    let t0 = dt * s as f64;
                    let t1 = dt * (s + 1) as f64;
                    let bar_lam = params.intensity.step_average(t0, t1);
                    let (dx_diff, v_next) = qe_step(
                        params, v, dt, bar_lam, kappa_j, &rng, sample_idx, s as u32, anti,
                    );
                    let (jumps, step_lr) = sample_individual_jumps_with_lr(
                        &params.jump_law,
                        bar_lam * dt,
                        &rng,
                        sample_idx,
                        s as u32,
                        anti,
                    );
                    log_lr += step_lr;
                    let u_aux = rng.uniform4(
                        sample_idx.wrapping_mul(2).wrapping_add(u64::from(anti)),
                        (s as u32).wrapping_add(0x4000_0000),
                    );
                    let var_step = (0.5 * (v.val() + v_next.val()) * dt.val()).max(0.0);

                    if jumps.is_empty() {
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
                        // Strang-split half diffusion -> sequential jumps -> half diffusion.
                        let x_mid = x + dx_diff * 0.5;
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
                        let x_next = x_cur + dx_diff * 0.5;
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
                raw_pv * log_lr.exp()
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

            let m_periods = spec.reset_times.len();
            let total_t = spec.expiry();
            let df_t = (-params.r * total_t).exp();
            let kappa_j = params.jump_law.jump_compensator();
            let rng = PhiloxRng::new(self.config.seed);

            // Build per-period substep counts.
            let mut per_steps = Vec::with_capacity(m_periods);
            let mut per_starts = Vec::with_capacity(m_periods);
            let mut prev_t = 0.0_f64;
            for &t_end in &spec.reset_times {
                let dt_p = t_end - prev_t;
                let ns = ((dt_p * self.config.steps_per_year as f64).ceil() as usize).max(4);
                per_steps.push((dt_p, ns));
                per_starts.push(prev_t);
                prev_t = t_end;
            }

            self.run_mc_samples(|sample_idx, anti| {
                let mut v = params.v0;
                let mut z_state = T::zero();
                let mut step_counter = 0_u32;
                let mut log_lr = T::zero();

                for p_idx in 0..m_periods {
                    let (dt_p, ns) = per_steps[p_idx];
                    let dt = T::from_f64(dt_p / ns as f64);
                    let t_base = per_starts[p_idx];
                    let mut y_per = T::zero();

                    for s in 0..ns {
                        let t0 = T::from_f64(t_base) + dt * s as f64;
                        let t1 = T::from_f64(t_base) + dt * (s + 1) as f64;
                        let bar_lam = params.intensity.step_average(t0, t1);
                        let (dy_diff, v_next) = qe_step(
                            params,
                            v,
                            dt,
                            bar_lam,
                            kappa_j,
                            &rng,
                            sample_idx,
                            step_counter,
                            anti,
                        );
                        let (dj, step_lr) = sample_compound_jump_with_lr(
                            &params.jump_law,
                            bar_lam * dt,
                            &rng,
                            sample_idx,
                            step_counter,
                            anti,
                        );
                        log_lr += step_lr;
                        y_per += dy_diff + dj;
                        v = v_next;
                        step_counter = step_counter.wrapping_add(1);
                    }
                    let ret = y_per.exp_m1();
                    z_state = apply_reset_transition(spec, p_idx + 1, z_state, ret);
                }

                df_t * spec.terminal_payoff(z_state) * log_lr.exp()
            })
        })
    }

    fn run_mc_samples<T: Real, F>(&self, eval_path: F) -> Result<SvjMcEstimate<T>, SvjPideError>
    where
        F: Fn(u64, bool) -> T,
    {
        let (n_samples, use_anti) = if self.config.antithetic {
            (self.config.n_paths.div_ceil(2), true)
        } else {
            (self.config.n_paths, false)
        };
        let mut sum = T::zero();
        let mut mean_f = 0.0_f64;
        let mut m2_f = 0.0_f64;

        for idx in 0..n_samples {
            let sample = if use_anti {
                let p0 = eval_path(idx as u64, false);
                let p1 = eval_path(idx as u64, true);
                (p0 + p1) * 0.5
            } else {
                eval_path(idx as u64, false)
            };
            sum += sample;
            let x = sample.val();
            let k = (idx + 1) as f64;
            let delta = x - mean_f;
            mean_f += delta / k;
            m2_f += delta * (x - mean_f);
        }

        let price = sum / n_samples as f64;
        if !price.all_lanes_finite() {
            return Err(SvjPideError::NonFiniteResult("non-finite SVJ MC estimate"));
        }
        let variance = if n_samples > 1 {
            m2_f / (n_samples - 1) as f64
        } else {
            0.0
        };
        let std_error = (variance.max(0.0) / n_samples as f64).sqrt();
        Ok(SvjMcEstimate {
            price,
            std_error,
            n_paths: if use_anti { n_samples * 2 } else { n_samples },
        })
    }
}

#[inline]
fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0.0 && !x.has_nonzero_derivative_lanes()
}

#[inline]
fn smooth_softplus<T: Real>(x: T, eps: f64) -> T {
    let u = x / eps;
    match u.val() {
        v if v > 40.0 => x,
        v if v < -40.0 => T::zero(),
        v if v >= 0.0 => x + (-u).exp().ln_1p() * eps,
        _ => u.exp().ln_1p() * eps,
    }
}

#[inline]
fn smooth_quintic<T: Real>(x: T, lo: f64, hi: f64) -> T {
    if x.val() <= lo {
        return T::zero();
    }
    if x.val() >= hi {
        return T::one();
    }
    let u = (x - lo) / (hi - lo);
    let u2 = u * u;
    u2 * u * (T::from_f64(10.0) - u * 15.0 + u2 * 6.0)
}

#[inline]
fn smooth_upper_bound<T: Real>(x: T, ceil: T, delta: f64) -> T {
    let diff = ceil - x;
    if diff.val() >= delta {
        return x;
    }
    if diff.val() <= -delta {
        return ceil;
    }
    let t = (diff + delta) / (2.0 * delta);
    let t2 = t * t;
    let t3 = t2 * t;
    ceil - (t3 * 2.0 - t3 * t) * delta
}

#[inline]
fn neg_log_norm_cdf_f64(x: f64) -> f64 {
    if x >= -25.0 {
        return -x.norm_cdf().ln();
    }
    let ax = -x;
    0.5 * ax * ax + (ax * std::f64::consts::TAU.sqrt()).ln() - (-(1.0 / (ax * ax))).ln_1p()
}

/// Positivity-preserving $C^2$-quintic-blended Andersen–QE CIR variance step returning
/// `(v_next, (v_next - m) / sigma_v)` with `sigma_v` factored out algebraically on the
/// quadratic branch so both primal values and `<T: Real>` tangents are $C^\infty$ at `sigma_v = 0`.
fn qe_variance_step_centered<T: Real>(m: T, sigma_v: T, vf: T, z: f64) -> (T, T) {
    if passive_zero(sigma_v) {
        let v_next = m.max_val(T::zero());
        let dv_over_sig = if vf.val() > 1e-30 {
            vf.sqrt() * z
        } else {
            T::zero()
        };
        return (v_next, dv_over_sig);
    }
    if m.val() <= 1e-30 {
        return (T::zero(), T::zero());
    }
    if vf.val() <= 1e-30 {
        return (m.max_val(T::zero()), T::zero());
    }
    let sqrt_vf = vf.sqrt();
    let s_m_hat = sqrt_vf / m;
    let sm = sigma_v * s_m_hat;
    let psi = sm * sm;

    let quad = || {
        let tmp = T::from_f64(2.0) - psi;
        let denom_r = (tmp + (tmp * 2.0).sqrt()).sqrt();
        let r_hat = s_m_hat / denom_r;
        let r = sigma_v * r_hat;
        let inv_1pr2 = T::one() / (T::one() + r * r);
        let u = T::one() + r * z;
        let v_next = (m * inv_1pr2) * u * u;
        let dv_over_sig =
            (m * inv_1pr2) * (r_hat * (2.0 * z) + sigma_v * r_hat * r_hat * (z * z - 1.0));
        (v_next, dv_over_sig)
    };

    let exp_b = || {
        let omp = T::from_f64(2.0) / (psi + T::one());
        let v_next = (m / omp) * smooth_softplus(omp.ln() + neg_log_norm_cdf_f64(-z), 1e-3);
        let dv_over_sig = (v_next - m) / sigma_v;
        (v_next, dv_over_sig)
    };

    if psi.val() <= 1.2 {
        quad()
    } else if psi.val() >= 1.8 {
        exp_b()
    } else {
        let w = smooth_quintic(psi, 1.2, 1.8);
        let (vq, dq) = quad();
        let (ve, de) = exp_b();
        (vq * (T::one() - w) + ve * w, dq * (T::one() - w) + de * w)
    }
}

/// Martingale-preserving centered log-MGF $\ln \mathbb{E}[\exp(A_{\mathrm{eff}}(v_{\mathrm{next}} - m))]$
/// with smooth pole-saturated coupling `sig_a_eff = sigma_v * A_eff`.
fn qe_centered_log_mgf_capped<T: Real>(m: T, sigma_v: T, vf: T, sig_a: T) -> (T, T) {
    if passive_zero(sigma_v) {
        return (sig_a * sig_a * vf.max_val(T::zero()) * 0.5, sig_a);
    }
    if m.val() <= 1e-30 || vf.val() <= 1e-30 {
        return (T::zero(), sig_a);
    }
    let sqrt_vf = vf.sqrt();
    let s_m_hat = sqrt_vf / m;
    let sm = sigma_v * s_m_hat;
    let psi = sm * sm;

    let a_hat_opt = if psi.val() < 1.8 {
        let tmp = T::from_f64(2.0) - psi;
        let denom_r = (tmp + (tmp * 2.0).sqrt()).sqrt();
        let r_hat = s_m_hat / denom_r;
        let r = sigma_v * r_hat;
        Some(m * r_hat * r_hat / (T::one() + r * r))
    } else {
        None
    };

    let sig_a_eff = if sigma_v.val() > 1e-18 {
        let exp_pole = sigma_v * (T::from_f64(2.0) / (psi + T::one())) / m;
        let cap_opt = if psi.val() >= 1.2 {
            Some(exp_pole * 0.85)
        } else {
            let denom_q = a_hat_opt.unwrap() * sigma_v * 2.0;
            if denom_q.val() > 1e-18 {
                let quad_pole = T::one() / denom_q;
                if psi.val() <= 0.8 {
                    Some(quad_pole * 0.85)
                } else {
                    let w_c = smooth_quintic(psi, 0.8, 1.2);
                    Some((quad_pole * (T::one() - w_c) + exp_pole * w_c) * 0.85)
                }
            } else {
                None
            }
        };
        if let Some(cap) = cap_opt {
            let delta = (0.1 * cap.val()).max(1e-12);
            smooth_upper_bound(sig_a, cap, delta)
        } else {
            sig_a
        }
    } else {
        sig_a
    };

    let quad_mgf = || {
        let a_hat = a_hat_opt.unwrap();
        let a_a = a_hat * sigma_v * sig_a_eff;
        let one_m_2aa = T::one() - a_a * 2.0;
        let two_m_a_a2 = m * a_hat * sig_a_eff * sig_a_eff * 2.0;
        let rat = (two_m_a_a2 - a_a * a_a * 2.0) / one_m_2aa;
        let two_aa = a_a * 2.0;
        let log_rem = if two_aa.val().abs() < 1e-2 {
            let mut pow = two_aa * two_aa;
            let mut sum = pow * 0.25;
            for n in 3..=10 {
                pow *= two_aa;
                sum += pow / (2.0 * n as f64);
            }
            sum
        } else {
            -(-two_aa).ln_1p() * 0.5 - a_a
        };
        rat + log_rem
    };

    let exp_mgf = || {
        let omp = T::from_f64(2.0) / (psi + T::one());
        let a_val = sig_a_eff / sigma_v;
        let am_over_omp = a_val * m / omp;
        let denom = T::one() - am_over_omp;
        let arg = T::one() - omp + omp / denom;
        arg.ln() - a_val * m
    };

    let log_mgf = if psi.val() <= 1.2 {
        quad_mgf()
    } else if psi.val() >= 1.8 {
        exp_mgf()
    } else {
        let w = smooth_quintic(psi, 1.2, 1.8);
        quad_mgf() * (T::one() - w) + exp_mgf() * w
    };
    (log_mgf, sig_a_eff)
}

#[allow(clippy::too_many_arguments)]
fn qe_step<T: Real>(
    params: &SvjPideParams<T>,
    v: T,
    dt: T,
    bar_lambda: T,
    kappa_j: T,
    rng: &PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    antithetic: bool,
) -> (T, T) {
    let n4 = rng.normal4(path_idx, step_idx);
    let sign = if antithetic { -1.0 } else { 1.0 };
    let z_v = n4[0] * sign;
    let z_x = n4[1] * sign;

    let kdt = params.kappa * dt;
    let e_kdt = (-kdt).exp();
    let one_m_e = -(-kdt).exp_m1();
    let dec = decay_ratio(kdt);
    let phi1 = dt * dec;
    let c_kappa = dec / decay_ratio(kdt * 2.0);
    let m = params.theta + (v - params.theta) * e_kdt;
    let v_det_int = params.theta * dt + (v - params.theta) * phi1;
    let vf = phi1 * (v * e_kdt + params.theta * (one_m_e * 0.5));

    let (v_next, dv_over_sig) = qe_variance_step_centered(m, params.sigma_v, vf, z_v);
    let v_bar = (v_det_int + (v_next - m) * (dt * 0.5)).max_val(T::zero());

    let drift = (params.r - params.q - bar_lambda * kappa_j) * dt;
    let rho = params.rho;
    let sig_a = rho * c_kappa - rho * rho * dt * 0.25 * params.sigma_v;
    let (log_mgf, sig_a_eff) = qe_centered_log_mgf_capped(m, params.sigma_v, vf, sig_a);
    let one_minus_rho2 = (T::one() - rho * rho).max_val(T::zero());
    let diff_var = (one_minus_rho2 * v_bar).max_val(T::zero());
    let orth_term = if diff_var.val() > 1e-30 {
        diff_var.sqrt() * z_x
    } else {
        T::zero()
    };
    let dx = drift - log_mgf - one_minus_rho2 * v_bar * 0.5 + sig_a_eff * dv_over_sig + orth_term;
    (dx, v_next)
}

fn sample_poisson_count(
    mean: f64,
    rng: &PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    anti: bool,
) -> usize {
    if mean <= 0.0 {
        return 0;
    }
    let pid = path_idx.wrapping_mul(2).wrapping_add(u64::from(anti));
    let u = rng.uniform4(pid, step_idx.wrapping_add(0x8000_0000))[0];
    let mut p = (-mean).exp();
    let mut cdf = p;
    let mut k = 0usize;
    while u > cdf && k < 64 {
        k += 1;
        p *= mean / k as f64;
        cdf += p;
    }
    k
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
        T::from_f64(n_jumps as f64) * (mu / mu_v).ln() - (mu - mu_v)
    } else {
        T::zero()
    }
}

fn sample_compound_jump_with_lr<T: Real>(
    law: &SvjJumpLaw<T>,
    mu: T,
    rng: &PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    anti: bool,
) -> (T, T) {
    let n_jumps = sample_poisson_count(mu.val(), rng, path_idx, step_idx, anti);
    let mut total = T::zero();
    for k in 0..n_jumps {
        total += sample_one_jump(law, rng, path_idx, step_idx, anti, k as u32);
    }
    (total, poisson_step_log_lr(n_jumps, mu))
}

fn sample_individual_jumps_with_lr<T: Real>(
    law: &SvjJumpLaw<T>,
    mu: T,
    rng: &PhiloxRng,
    path_idx: u64,
    step_idx: u32,
    anti: bool,
) -> (Vec<T>, T) {
    let n_jumps = sample_poisson_count(mu.val(), rng, path_idx, step_idx, anti);
    let lr = poisson_step_log_lr(n_jumps, mu);
    if n_jumps == 0 {
        return (Vec::new(), lr);
    }
    let mut out = Vec::with_capacity(n_jumps);
    for k in 0..n_jumps {
        out.push(sample_one_jump(
            law, rng, path_idx, step_idx, anti, k as u32,
        ));
    }
    (out, lr)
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
    if var_step <= 1e-18 {
        return false;
    }
    if let Some(l) = ln_l {
        let p_hit = (-2.0 * (x0 - l) * (x1 - l) / var_step).exp();
        if u_lo < p_hit {
            return true;
        }
    }
    if let Some(u) = ln_u {
        let p_hit = (-2.0 * (u - x0) * (u - x1) / var_step).exp();
        if u_hi < p_hit {
            return true;
        }
    }
    false
}
