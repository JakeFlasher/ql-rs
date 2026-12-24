//! Salmi–Toivanen (2014) 2D SVJ ADI-PIDE American LCP solver (European & American
//! vanilla options with discrete proportional dividends) and 2D SVJ Single / Double
//! Barrier PIDE solver with exact non-local jump-overshoot rebates (`RebateAtHit`
//! and `RebateAtExpiry`) and exact `KI + KO == Vanilla` parity.

use super::{
    JumpOperator1D, PchipExtrap, PchipScratch, ProportionalDividend, SvjAdiConfig, SvjAdiStepper2D,
    SvjPideError, SvjPideParams, WingAsymptotic, XBoundaryMode, build_anchored_sinh_grid,
    build_backward_schedule, build_double_barrier_grid, build_variance_grid,
    compute_log_spot_half_width, interp_2d,
};
use crate::AdiScheme;
use ql_ad::{Real, TapeScope};

/// Rebate payment timing convention (`RebateAtHit` vs `RebateAtExpiry`).
pub type SvjRebateTiming = crate::FdRebateTiming;

/// Exercise style for vanilla 2D SVJ ADI-PIDE pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvjExerciseStyle {
    European,
    American,
}

/// Valuation and Salmi–Toivanen LCP complementarity diagnostics from a 2D SVJ
/// European or American ADI-PIDE solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjVanillaReport<T: Real = f64> {
    pub price: T,
    /// Minimum LCP Lagrange multiplier across all grid nodes (guaranteed `>= 0.0`).
    pub min_lambda_lcp: f64,
    /// Maximum LCP Lagrange multiplier across all grid nodes.
    pub max_lambda_lcp: f64,
    /// Minimum obstacle slack $\min_{i,j} (u_{i,j} - \Phi_i)$ (guaranteed `>= 0.0` for American).
    pub min_constraint_slack: f64,
    /// Maximum complementarity residual $\max_{i,j} |\lambda_{i,j}(u_{i,j} - \Phi_i)|$ (exact `0.0`).
    pub max_complementarity_residual: f64,
    /// Maximum final-step operator-splitting defect $\max_{i,j} |u^{n+1} - \tilde{u}|$.
    pub max_splitting_defect: f64,
    /// Cumulative fixed-point jump / LCP iterations performed across all time steps.
    pub jump_iterations: usize,
    /// Maximum fixed-point iterations taken on any single time step.
    pub max_step_iterations: usize,
}

/// Single and double barrier contract directions under 2D SVJ dynamics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvjBarrierKind {
    UpOut,
    DownOut,
    UpIn,
    DownIn,
    DoubleKnockOut,
    DoubleKnockIn,
}

/// Specification for a 2D SVJ single or double barrier option with non-local
/// jump-overshoot rebate handling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjBarrierSpec<T: Real = f64> {
    pub kind: SvjBarrierKind,
    pub strike: T,
    pub expiry: T,
    pub is_call: bool,
    pub lower_barrier: Option<f64>,
    pub upper_barrier: Option<f64>,
    pub rebate: T,
    pub rebate_timing: SvjRebateTiming,
}

impl<T: Real> SvjBarrierSpec<T> {
    /// Construct a single-barrier specification (`UpOut`, `DownOut`, `UpIn`, `DownIn`).
    pub fn single(
        kind: SvjBarrierKind,
        strike: T,
        expiry: T,
        is_call: bool,
        barrier: f64,
        rebate: T,
        rebate_timing: SvjRebateTiming,
    ) -> Result<Self, SvjPideError> {
        let (lower_barrier, upper_barrier) = match kind {
            SvjBarrierKind::DownOut | SvjBarrierKind::DownIn => (Some(barrier), None),
            SvjBarrierKind::UpOut | SvjBarrierKind::UpIn => (None, Some(barrier)),
            SvjBarrierKind::DoubleKnockOut | SvjBarrierKind::DoubleKnockIn => {
                return Err(SvjPideError::InvalidParameters(
                    "use SvjBarrierSpec::double for double barriers",
                ));
            }
        };
        let spec = Self {
            kind,
            strike,
            expiry,
            is_call,
            lower_barrier,
            upper_barrier,
            rebate,
            rebate_timing,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a double-barrier specification (`DoubleKnockOut` or `DoubleKnockIn`).
    #[allow(clippy::too_many_arguments)]
    pub fn double(
        kind: SvjBarrierKind,
        strike: T,
        expiry: T,
        is_call: bool,
        lower_barrier: f64,
        upper_barrier: f64,
        rebate: T,
        rebate_timing: SvjRebateTiming,
    ) -> Result<Self, SvjPideError> {
        if !matches!(
            kind,
            SvjBarrierKind::DoubleKnockOut | SvjBarrierKind::DoubleKnockIn
        ) {
            return Err(SvjPideError::InvalidParameters(
                "use SvjBarrierSpec::single for single barriers",
            ));
        }
        let spec = Self {
            kind,
            strike,
            expiry,
            is_call,
            lower_barrier: Some(lower_barrier),
            upper_barrier: Some(upper_barrier),
            rebate,
            rebate_timing,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), SvjPideError> {
        if !self.strike.all_lanes_finite()
            || !self.expiry.all_lanes_finite()
            || !self.rebate.all_lanes_finite()
        {
            return Err(SvjPideError::InvalidParameters(
                "non-finite barrier strike/expiry/rebate",
            ));
        }
        if self.strike.val() <= 0.0 {
            return Err(SvjPideError::InvalidParameters(
                "barrier strike must be positive",
            ));
        }
        if self.expiry.val() < 0.0 {
            return Err(SvjPideError::InvalidParameters(
                "barrier expiry must be non-negative",
            ));
        }
        match self.kind {
            SvjBarrierKind::DownOut | SvjBarrierKind::DownIn => {
                let Some(l) = self.lower_barrier else {
                    return Err(SvjPideError::InvalidParameters(
                        "down barrier requires lower_barrier",
                    ));
                };
                if self.upper_barrier.is_some() || !l.is_finite() || l <= 0.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "invalid lower_barrier specification",
                    ));
                }
            }
            SvjBarrierKind::UpOut | SvjBarrierKind::UpIn => {
                let Some(u) = self.upper_barrier else {
                    return Err(SvjPideError::InvalidParameters(
                        "up barrier requires upper_barrier",
                    ));
                };
                if self.lower_barrier.is_some() || !u.is_finite() || u <= 0.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "invalid upper_barrier specification",
                    ));
                }
            }
            SvjBarrierKind::DoubleKnockOut | SvjBarrierKind::DoubleKnockIn => {
                let (Some(l), Some(u)) = (self.lower_barrier, self.upper_barrier) else {
                    return Err(SvjPideError::InvalidParameters(
                        "double barrier requires both lower_barrier and upper_barrier",
                    ));
                };
                if !l.is_finite() || !u.is_finite() || l <= 0.0 || u <= l {
                    return Err(SvjPideError::InvalidParameters(
                        "double barrier requires 0 < lower_barrier < upper_barrier",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Pricing report from a 2D SVJ single or double barrier ADI-PIDE solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjBarrierReport<T: Real = f64> {
    pub price: T,
    /// Vanilla price computed during Knock-In parity evaluation (`None` for Knock-Out).
    pub vanilla_price: Option<T>,
    pub jump_iterations: usize,
    pub max_step_iterations: usize,
}

/// Exact linear decomposition of a knock-out SVJ barrier option into terminal payoff PV,
/// diffusion-hit boundary rebate PV, and non-local jump-overshoot rebate PV.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjBarrierDecompositionReport<T: Real = f64> {
    pub total_price: T,
    pub payoff_only_pv: T,
    pub total_rebate_pv: T,
    pub diffusion_hit_rebate_pv: T,
    pub jump_overshoot_rebate_pv: T,
    pub jump_iterations: usize,
}

/// Generic `<T: Real>` 2D Bates & Kou Double-Exponential SVJ ADI-PIDE pricing engine
/// for European/American options (with discrete proportional dividends) and
/// single/double barrier options with non-local jump-overshoot rebates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SvjPideEngine {
    pub config: SvjAdiConfig,
}

impl SvjPideEngine {
    pub fn new(config: SvjAdiConfig) -> Result<Self, SvjPideError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Price a European call or put under 2D Bates / Kou SVJ ADI-PIDE.
    pub fn price_european<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        strike: T,
        expiry: T,
        is_call: bool,
    ) -> Result<SvjVanillaReport<T>, SvjPideError> {
        self.price_vanilla(
            params,
            strike,
            expiry,
            is_call,
            SvjExerciseStyle::European,
            &[],
        )
    }

    /// Price an American call or put via Salmi–Toivanen (2014) 2D ADI-PIDE operator-splitting LCP.
    pub fn price_american<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        strike: T,
        expiry: T,
        is_call: bool,
    ) -> Result<SvjVanillaReport<T>, SvjPideError> {
        self.price_vanilla(
            params,
            strike,
            expiry,
            is_call,
            SvjExerciseStyle::American,
            &[],
        )
    }

    /// Price a European or American call/put with optional discrete proportional dividends
    /// under 2D Bates / Kou SVJ ADI-PIDE.
    pub fn price_vanilla<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        strike: T,
        expiry: T,
        is_call: bool,
        style: SvjExerciseStyle,
        dividends: &[ProportionalDividend<T>],
    ) -> Result<SvjVanillaReport<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            if !strike.all_lanes_finite()
                || !expiry.all_lanes_finite()
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(SvjPideError::InvalidParameters(
                    "invalid strike or expiry in SVJ vanilla PIDE",
                ));
            }
            let sorted_divs = validate_and_sort_dividends(dividends, expiry.val())?;
            let intrinsic_spot = vanilla_payoff(params.spot, strike, is_call);
            if expiry.val() <= 1e-15 {
                if !intrinsic_spot.all_lanes_finite() {
                    return Err(SvjPideError::NonFiniteResult(
                        "non-finite zero-expiry payoff",
                    ));
                }
                return Ok(SvjVanillaReport {
                    price: intrinsic_spot,
                    min_lambda_lcp: 0.0,
                    max_lambda_lcp: 0.0,
                    min_constraint_slack: 0.0,
                    max_complementarity_residual: 0.0,
                    max_splitting_defect: 0.0,
                    jump_iterations: 0,
                    max_step_iterations: 0,
                });
            }

            let exp_v = expiry.val();
            let strike_ln = strike.val().ln();
            let spot_ln = params.spot.val().ln();
            let half_width = compute_log_spot_half_width(params, exp_v, self.config.x_half_width);
            // Anchor grid on strike_ln (expanding only in quantized 0.5 steps if spot is far from strike)
            // so small spot perturbations in FD evaluate on the exact same mesh as AD.
            let mut x_min = strike_ln - half_width;
            let mut x_max = strike_ln + half_width;
            if spot_ln < x_min + 0.5 {
                let extra = ((x_min + 0.5 - spot_ln) * 2.0).ceil() * 0.5;
                x_min -= extra;
            }
            if spot_ln > x_max - 0.5 {
                let extra = ((spot_ln - (x_max - 0.5)) * 2.0).ceil() * 0.5;
                x_max += extra;
            }
            let gx = build_anchored_sinh_grid(
                self.config.nx,
                x_min,
                x_max,
                strike_ln,
                self.config.x_concentration,
                Some(strike_ln),
            )?;
            let gv =
                build_variance_grid(self.config.nv, params, exp_v, self.config.v_concentration)?;
            let nx = gx.nodes.len();
            let nv = gv.nodes.len();
            let n = nx * nv;

            let jump_op =
                JumpOperator1D::build(&gx.nodes, &params.jump_law, self.config.merton_quad)?;
            let kappa_j = params.jump_law.jump_compensator();
            let mut stepper = SvjAdiStepper2D::new(gx, gv, self.config.use_upwinding);

            // Terminal condition at tau = 0.
            let intrinsic: Vec<T> = stepper
                .gx
                .nodes
                .iter()
                .map(|&x| vanilla_payoff(T::from_f64(x.exp()), strike, is_call))
                .collect();
            let mut u = vec![T::zero(); n];
            for i in 0..nx {
                for j in 0..nv {
                    u[i * nv + j] = intrinsic[i];
                }
            }

            let american = style == SvjExerciseStyle::American;
            let mut lambda_lcp = vec![T::zero(); n];
            let mut lam_prev = vec![T::zero(); n];
            let mut u_old = vec![T::zero(); n];
            let mut u_iter = vec![T::zero(); n];
            let mut u_tilde = vec![T::zero(); n];
            let mut j_old = vec![T::zero(); n];
            let mut j_new = vec![T::zero(); n];
            let mut source = vec![T::zero(); n];
            let mut pchip = PchipScratch::<T>::new(nx);
            let mut col_tmp = vec![T::zero(); nx];

            let div_phys: Vec<(f64, usize)> = sorted_divs
                .iter()
                .enumerate()
                .map(|(idx, d)| (d.time, idx))
                .collect();
            let schedule = build_backward_schedule(
                expiry,
                self.config.nt,
                self.config.rannacher_steps,
                params.intensity.knot_times(),
                &div_phys,
                n,
            )?;

            let s_min = T::from_f64(stepper.gx.nodes[0].exp());
            let s_max = T::from_f64(stepper.gx.nodes[nx - 1].exp());
            let scale = strike.val().max(params.spot.val()).max(1.0);
            let tol = self.config.fixed_point_tol * scale;

            let mut rem_div_factor = T::one();
            let mut applied_divs: Vec<(T, T)> = Vec::with_capacity(sorted_divs.len());
            let mut total_jump_iters = 0usize;
            let mut max_step_iters = 0usize;
            let mut last_splitting_defect = 0.0_f64;

            for step in &schedule {
                let h = step.h;
                let (th, scheme) = if step.is_rannacher {
                    (T::one(), AdiScheme::Douglas)
                } else {
                    (T::from_f64(self.config.theta), self.config.scheme)
                };
                // Physical time interval [T - tau_end, T - tau_start].
                let phys_t0 = expiry - step.tau_end;
                let phys_t1 = expiry - step.tau_start;
                let bar_lambda = params.intensity.step_average(phys_t0, phys_t1);
                let jumps_active =
                    bar_lambda.val() > 0.0 || bar_lambda.has_nonzero_derivative_lanes();

                let always_rebuild = params.intensity.is_time_dependent()
                    || h.has_nonzero_derivative_lanes()
                    || bar_lambda.has_nonzero_derivative_lanes();
                stepper.prepare_step(params, kappa_j, bar_lambda, h, th, false, always_rebuild)?;

                let wing_start = vanilla_wings(
                    step.tau_start,
                    params.r,
                    params.q,
                    strike,
                    s_min,
                    s_max,
                    rem_div_factor,
                    &applied_divs,
                    is_call,
                    american,
                );
                let wing_end = vanilla_wings(
                    step.tau_end,
                    params.r,
                    params.q,
                    strike,
                    s_min,
                    s_max,
                    rem_div_factor,
                    &applied_divs,
                    is_call,
                    american,
                );
                let bc_low = wing_end.eval_left(T::from_f64(stepper.gx.nodes[0]));
                let bc_high = wing_end.eval_right(T::from_f64(stepper.gx.nodes[nx - 1]));
                let bc = XBoundaryMode::Dirichlet {
                    low: bc_low,
                    high: bc_high,
                };

                u_old.copy_from_slice(&u);
                if american {
                    // Salmi–Toivanen (2014) §3.2: freeze previous-step Lagrange multiplier
                    // once per time step across inner jump fixed-point iterations.
                    lam_prev.copy_from_slice(&lambda_lcp);
                }
                stepper.compute_base_operators(&u_old, params, bc);
                if jumps_active && !step.is_rannacher {
                    jump_op.apply_2d(&u_old, nv, |_| wing_start, bar_lambda, &mut j_old);
                }

                u_iter.copy_from_slice(&u_old);
                let max_passes = if !jumps_active {
                    1
                } else {
                    self.config.max_fixed_point_iters
                };

                let mut fp_defect = 0.0_f64;
                let mut sp_defect = 0.0_f64;
                let mut step_iters = 0usize;
                for pass in 0..max_passes {
                    step_iters = pass + 1;
                    if jumps_active {
                        jump_op.apply_2d(&u_iter, nv, |_| wing_end, bar_lambda, &mut j_new);
                    }

                    // Assemble explicit source = J_src + lambda_prev.
                    for k in 0..n {
                        let j_src = if !jumps_active {
                            T::zero()
                        } else if step.is_rannacher {
                            j_new[k]
                        } else {
                            (j_old[k] + j_new[k]) * 0.5
                        };
                        source[k] = if american { j_src + lam_prev[k] } else { j_src };
                    }

                    stepper.adi_pass(&u_old, &source, params, h, th, scheme, bc, &mut u_tilde);

                    fp_defect = 0.0;
                    sp_defect = 0.0;
                    if american {
                        // Pointwise Ikonen–Toivanen / Salmi–Toivanen complementarity update:
                        //   u^{n+1} - u_tilde = h * (lambda^{n+1} - lambda_prev)
                        //   u^{n+1} >= Phi, lambda^{n+1} >= 0, lambda^{n+1} * (u^{n+1} - Phi) = 0.
                        for j in 0..nv {
                            u[j] = bc_low;
                            lambda_lcp[j] = T::zero();
                            u[(nx - 1) * nv + j] = bc_high;
                            lambda_lcp[(nx - 1) * nv + j] = T::zero();
                        }
                        for (i, &phi) in intrinsic.iter().enumerate().take(nx - 1).skip(1) {
                            for j in 0..nv {
                                let k = i * nv + j;
                                let old_l = lam_prev[k];
                                let ut = u_tilde[k];
                                let cand = old_l + (phi - ut) / h;
                                if cand.val() > 0.0 {
                                    lambda_lcp[k] = cand;
                                    u[k] = phi;
                                } else {
                                    lambda_lcp[k] = T::zero();
                                    u[k] = (ut - h * old_l).max_val(phi);
                                }
                                let d_fp = (u[k].val() - u_iter[k].val()).abs();
                                let d_sp = (u[k].val() - ut.val()).abs();
                                fp_defect = fp_defect.max(d_fp);
                                sp_defect = sp_defect.max(d_sp);
                            }
                        }
                    } else {
                        for k in 0..n {
                            let d_fp = (u_tilde[k].val() - u_iter[k].val()).abs();
                            if d_fp > fp_defect {
                                fp_defect = d_fp;
                            }
                        }
                        u.copy_from_slice(&u_tilde);
                    }
                    u_iter.copy_from_slice(&u);

                    if !jumps_active {
                        break;
                    }
                    if pass >= 1 && fp_defect <= tol {
                        break;
                    }
                }
                if jumps_active && (max_passes < 2 || fp_defect > tol) {
                    return Err(SvjPideError::ConvergenceFailure {
                        iterations: step_iters,
                        residual: fp_defect,
                    });
                }
                total_jump_iters += step_iters;
                max_step_iters = max_step_iters.max(step_iters);
                last_splitting_defect = sp_defect.max(fp_defect);

                // Apply discrete proportional dividend jump at ex-dividend boundary tau_end:
                //   V(t_d^-, x, v) = V(t_d^+, x + ln(1 - delta), v).
                if let Some(div_idx) = step.post_dividend_idx {
                    let delta = sorted_divs[div_idx].ratio;
                    let keep = T::one() - delta;
                    let shift = keep.ln();
                    let wing_pre = wing_end;
                    let x0 = stepper.gx.nodes[0];
                    let x_last = stepper.gx.nodes[nx - 1];
                    for j in 0..nv {
                        for i in 0..nx {
                            col_tmp[i] = u[i * nv + j];
                        }
                        pchip.fit(&stepper.gx.nodes, &col_tmp);
                        for i in 0..nx {
                            let x_shifted = T::from_f64(stepper.gx.nodes[i]) + shift;
                            let val = if x_shifted.val() <= x0 {
                                wing_pre.eval_left(x_shifted)
                            } else if x_shifted.val() >= x_last {
                                wing_pre.eval_right(x_shifted)
                            } else {
                                pchip.eval(
                                    &stepper.gx.nodes,
                                    &col_tmp,
                                    x_shifted,
                                    PchipExtrap::Linear,
                                    PchipExtrap::Linear,
                                )
                            };
                            u[i * nv + j] = if american {
                                val.max_val(intrinsic[i])
                            } else {
                                val
                            };
                        }
                    }
                    rem_div_factor *= keep;
                    applied_divs.push((step.tau_end, keep));
                    if american {
                        lambda_lcp.fill(T::zero());
                    }
                }
            }

            // Collect exact LCP diagnostics and validate finiteness.
            let mut min_lambda_lcp = if american { f64::INFINITY } else { 0.0 };
            let mut max_lambda_lcp = 0.0_f64;
            let mut min_constraint_slack = if american { f64::INFINITY } else { 0.0 };
            let mut max_complementarity_residual = 0.0_f64;
            for (i, &phi) in intrinsic.iter().enumerate() {
                let phi_v = phi.val();
                for j in 0..nv {
                    let k = i * nv + j;
                    if !u[k].all_lanes_finite() || (american && !lambda_lcp[k].all_lanes_finite()) {
                        return Err(SvjPideError::NonFiniteResult(
                            "non-finite SVJ ADI-PIDE grid state",
                        ));
                    }
                    if american {
                        let uv = u[k].val();
                        let lv = lambda_lcp[k].val();
                        min_lambda_lcp = min_lambda_lcp.min(lv);
                        max_lambda_lcp = max_lambda_lcp.max(lv);
                        min_constraint_slack = min_constraint_slack.min(uv - phi_v);
                        max_complementarity_residual =
                            max_complementarity_residual.max((lv * (uv - phi_v)).abs());
                    }
                }
            }

            let raw_price = interp_2d(
                &stepper.gx.nodes,
                &stepper.gv.nodes,
                &u,
                params.spot.ln(),
                params.v0,
            );
            let price = if american {
                raw_price.max_val(intrinsic_spot)
            } else {
                raw_price
            };
            if !price.all_lanes_finite() {
                return Err(SvjPideError::NonFiniteResult(
                    "non-finite SVJ vanilla price",
                ));
            }
            Ok(SvjVanillaReport {
                price,
                min_lambda_lcp,
                max_lambda_lcp,
                min_constraint_slack,
                max_complementarity_residual,
                max_splitting_defect: last_splitting_defect,
                jump_iterations: total_jump_iters,
                max_step_iterations: max_step_iters,
            })
        })
    }

    /// Price a single or double barrier option under 2D Bates / Kou SVJ ADI-PIDE with
    /// exact non-local jump-overshoot rebates (`RebateAtHit` and `RebateAtExpiry`) and
    /// exact `KI + KO == Vanilla` parity.
    pub fn price_barrier<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
    ) -> Result<SvjBarrierReport<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            spec.validate()?;

            let spot_v = params.spot.val();
            let breached = spec
                .lower_barrier
                .is_some_and(|l| spot_v <= l + barrier_eps(l))
                || spec
                    .upper_barrier
                    .is_some_and(|u| spot_v >= u - barrier_eps(u));

            let is_knock_in = matches!(
                spec.kind,
                SvjBarrierKind::UpIn | SvjBarrierKind::DownIn | SvjBarrierKind::DoubleKnockIn
            );

            if breached {
                if is_knock_in {
                    let van =
                        self.price_european(params, spec.strike, spec.expiry, spec.is_call)?;
                    return Ok(SvjBarrierReport {
                        price: van.price,
                        vanilla_price: Some(van.price),
                        jump_iterations: van.jump_iterations,
                        max_step_iterations: van.max_step_iterations,
                    });
                } else {
                    let pv_rebate = match spec.rebate_timing {
                        SvjRebateTiming::RebateAtHit => spec.rebate,
                        SvjRebateTiming::RebateAtExpiry => {
                            spec.rebate * (-params.r * spec.expiry).exp()
                        }
                    };
                    if !pv_rebate.all_lanes_finite() {
                        return Err(SvjPideError::NonFiniteResult(
                            "non-finite breached barrier rebate",
                        ));
                    }
                    return Ok(SvjBarrierReport {
                        price: pv_rebate,
                        vanilla_price: None,
                        jump_iterations: 0,
                        max_step_iterations: 0,
                    });
                }
            }

            if spec.expiry.val() <= 1e-15 {
                let price = if is_knock_in {
                    spec.rebate
                } else {
                    vanilla_payoff(params.spot, spec.strike, spec.is_call)
                };
                if !price.all_lanes_finite() {
                    return Err(SvjPideError::NonFiniteResult(
                        "non-finite zero-expiry barrier payoff",
                    ));
                }
                return Ok(SvjBarrierReport {
                    price,
                    vanilla_price: if is_knock_in {
                        Some(vanilla_payoff(params.spot, spec.strike, spec.is_call))
                    } else {
                        None
                    },
                    jump_iterations: 0,
                    max_step_iterations: 0,
                });
            }

            if !is_knock_in {
                let ko = self.solve_knockout_core(
                    params,
                    spec,
                    KnockoutMode::PayoffAndRebate {
                        diffusion_rebate: spec.rebate,
                        overshoot_rebate: spec.rebate,
                    },
                )?;
                return Ok(SvjBarrierReport {
                    price: ko.0,
                    vanilla_price: None,
                    jump_iterations: ko.1,
                    max_step_iterations: ko.2,
                });
            }

            // Exact Knock-In via in-out parity:
            //   KI(R) = Vanilla - KO(R = 0) + NoTouch(R paid at expiry if never hit).
            let van = self.price_european(params, spec.strike, spec.expiry, spec.is_call)?;
            let ko_spec_zero = SvjBarrierSpec {
                kind: match spec.kind {
                    SvjBarrierKind::UpIn => SvjBarrierKind::UpOut,
                    SvjBarrierKind::DownIn => SvjBarrierKind::DownOut,
                    SvjBarrierKind::DoubleKnockIn => SvjBarrierKind::DoubleKnockOut,
                    _ => unreachable!(),
                },
                rebate: T::zero(),
                ..*spec
            };
            let ko_zero = self.solve_knockout_core(
                params,
                &ko_spec_zero,
                KnockoutMode::PayoffAndRebate {
                    diffusion_rebate: T::zero(),
                    overshoot_rebate: T::zero(),
                },
            )?;
            let mut total_iters = van.jump_iterations + ko_zero.1;
            let mut max_step = van.max_step_iterations.max(ko_zero.2);

            let has_rebate = spec.rebate.val() != 0.0 || spec.rebate.has_nonzero_derivative_lanes();
            let no_touch = if has_rebate {
                let nt = self.solve_knockout_core(
                    params,
                    &ko_spec_zero,
                    KnockoutMode::NoTouchSurvival(spec.rebate),
                )?;
                total_iters += nt.1;
                max_step = max_step.max(nt.2);
                nt.0
            } else {
                T::zero()
            };

            let ki_core = (van.price - ko_zero.0).max_val(T::zero());
            let price = ki_core + no_touch;
            if !price.all_lanes_finite() {
                return Err(SvjPideError::NonFiniteResult(
                    "non-finite knock-in SVJ barrier price",
                ));
            }
            Ok(SvjBarrierReport {
                price,
                vanilla_price: Some(van.price),
                jump_iterations: total_iters,
                max_step_iterations: max_step,
            })
        })
    }

    /// Decompose a Knock-Out barrier option into its terminal payoff PV, diffusion-hit
    /// Dirichlet rebate PV, and non-local jump-overshoot rebate PV.
    ///
    /// Satisfies exact linearity:
    /// `total_price == payoff_only_pv + total_rebate_pv` and
    /// `total_rebate_pv == diffusion_hit_rebate_pv + jump_overshoot_rebate_pv`.
    pub fn price_knockout_decomposition<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
    ) -> Result<SvjBarrierDecompositionReport<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            params.validate()?;
            spec.validate()?;
            if !matches!(
                spec.kind,
                SvjBarrierKind::UpOut | SvjBarrierKind::DownOut | SvjBarrierKind::DoubleKnockOut
            ) {
                return Err(SvjPideError::InvalidParameters(
                    "price_knockout_decomposition requires a Knock-Out barrier kind",
                ));
            }
            let spot_v = params.spot.val();
            let breached = spec
                .lower_barrier
                .is_some_and(|l| spot_v <= l + barrier_eps(l))
                || spec
                    .upper_barrier
                    .is_some_and(|u| spot_v >= u - barrier_eps(u));
            if breached || spec.expiry.val() <= 1e-15 {
                let rep = self.price_barrier(params, spec)?;
                return Ok(SvjBarrierDecompositionReport {
                    total_price: rep.price,
                    payoff_only_pv: if breached { T::zero() } else { rep.price },
                    total_rebate_pv: if breached { rep.price } else { T::zero() },
                    diffusion_hit_rebate_pv: if breached { rep.price } else { T::zero() },
                    jump_overshoot_rebate_pv: T::zero(),
                    jump_iterations: rep.jump_iterations,
                });
            }

            let (payoff_pv, it1, _) = self.solve_knockout_core(
                params,
                spec,
                KnockoutMode::PayoffAndRebate {
                    diffusion_rebate: T::zero(),
                    overshoot_rebate: T::zero(),
                },
            )?;
            let (diff_reb, it2, _) = self.solve_knockout_core(
                params,
                spec,
                KnockoutMode::RebateOnly {
                    diffusion_rebate: spec.rebate,
                    overshoot_rebate: T::zero(),
                },
            )?;
            let (ov_reb, it3, _) = self.solve_knockout_core(
                params,
                spec,
                KnockoutMode::RebateOnly {
                    diffusion_rebate: T::zero(),
                    overshoot_rebate: spec.rebate,
                },
            )?;
            let total_reb = diff_reb + ov_reb;
            let total_price = payoff_pv + total_reb;
            if !total_price.all_lanes_finite()
                || !payoff_pv.all_lanes_finite()
                || !diff_reb.all_lanes_finite()
                || !ov_reb.all_lanes_finite()
            {
                return Err(SvjPideError::NonFiniteResult(
                    "non-finite knock-out decomposition",
                ));
            }
            Ok(SvjBarrierDecompositionReport {
                total_price,
                payoff_only_pv: payoff_pv,
                total_rebate_pv: total_reb,
                diffusion_hit_rebate_pv: diff_reb,
                jump_overshoot_rebate_pv: ov_reb,
                jump_iterations: it1 + it2 + it3,
            })
        })
    }

    /// Core 2D SVJ ADI-PIDE solver on the survival domain `(x_L, x_U)` for knock-out
    /// contracts, one-touch rebates (diffusion vs overshoot), and no-touch survival rebates.
    fn solve_knockout_core<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
        mode: KnockoutMode<T>,
    ) -> Result<(T, usize, usize), SvjPideError> {
        let exp_v = spec.expiry.val();
        let half_width = compute_log_spot_half_width(params, exp_v, self.config.x_half_width);
        let spot_ln = params.spot.val().ln();
        let strike_ln = spec.strike.val().ln();

        let gx = match (spec.lower_barrier, spec.upper_barrier) {
            (Some(l), Some(u)) => build_double_barrier_grid(
                self.config.nx,
                l.ln(),
                u.ln(),
                Some(strike_ln),
                self.config.x_concentration,
            )?,
            (Some(l), None) => {
                let x_min = l.ln();
                let mut x_max = strike_ln.max(x_min) + half_width;
                if spot_ln > x_max - 0.5 {
                    x_max += ((spot_ln - (x_max - 0.5)) * 2.0).ceil() * 0.5;
                }
                let focus = strike_ln.clamp(x_min, x_max);
                let anchor = (strike_ln > x_min && strike_ln < x_max).then_some(strike_ln);
                build_anchored_sinh_grid(
                    self.config.nx,
                    x_min,
                    x_max,
                    focus,
                    self.config.x_concentration,
                    anchor,
                )?
            }
            (None, Some(u)) => {
                let x_max = u.ln();
                let mut x_min = strike_ln.min(x_max) - half_width;
                if spot_ln < x_min + 0.5 {
                    x_min -= ((x_min + 0.5 - spot_ln) * 2.0).ceil() * 0.5;
                }
                let focus = strike_ln.clamp(x_min, x_max);
                let anchor = (strike_ln > x_min && strike_ln < x_max).then_some(strike_ln);
                build_anchored_sinh_grid(
                    self.config.nx,
                    x_min,
                    x_max,
                    focus,
                    self.config.x_concentration,
                    anchor,
                )?
            }
            (None, None) => unreachable!("validated barrier spec has at least one barrier"),
        };
        let gv = build_variance_grid(self.config.nv, params, exp_v, self.config.v_concentration)?;
        let nx = gx.nodes.len();
        let nv = gv.nodes.len();
        let n = nx * nv;

        let jump_op = JumpOperator1D::build(&gx.nodes, &params.jump_law, self.config.merton_quad)?;
        let kappa_j = params.jump_law.jump_compensator();
        let mut stepper = SvjAdiStepper2D::new(gx, gv, self.config.use_upwinding);

        let has_lower = spec.lower_barrier.is_some();
        let has_upper = spec.upper_barrier.is_some();
        let s_min = T::from_f64(stepper.gx.nodes[0].exp());
        let s_max = T::from_f64(stepper.gx.nodes[nx - 1].exp());

        // Terminal condition at tau = 0.
        let mut u = vec![T::zero(); n];
        for i in 0..nx {
            let pay = if (i == 0 && has_lower) || (i == nx - 1 && has_upper) {
                mode.diffusion_rebate_at(T::zero(), params.r, spec.rebate_timing)
            } else {
                match mode {
                    KnockoutMode::PayoffAndRebate { .. } => vanilla_payoff(
                        T::from_f64(stepper.gx.nodes[i].exp()),
                        spec.strike,
                        spec.is_call,
                    ),
                    KnockoutMode::RebateOnly { .. } => T::zero(),
                    KnockoutMode::NoTouchSurvival(r_surv) => r_surv,
                }
            };
            for j in 0..nv {
                u[i * nv + j] = pay;
            }
        }

        let schedule = build_backward_schedule(
            spec.expiry,
            self.config.nt,
            self.config.rannacher_steps,
            params.intensity.knot_times(),
            &[],
            n,
        )?;

        let mut u_old = vec![T::zero(); n];
        let mut u_iter = vec![T::zero(); n];
        let mut u_tilde = vec![T::zero(); n];
        let mut j_old = vec![T::zero(); n];
        let mut j_new = vec![T::zero(); n];
        let mut source = vec![T::zero(); n];

        let scale = spec
            .strike
            .val()
            .max(params.spot.val())
            .max(spec.rebate.val().abs())
            .max(1.0);
        let tol = self.config.fixed_point_tol * scale;

        let mut total_jump_iters = 0usize;
        let mut max_step_iters = 0usize;

        for step in &schedule {
            let h = step.h;
            let (th, scheme) = if step.is_rannacher {
                (T::one(), AdiScheme::Douglas)
            } else {
                (T::from_f64(self.config.theta), self.config.scheme)
            };
            let phys_t0 = spec.expiry - step.tau_end;
            let phys_t1 = spec.expiry - step.tau_start;
            let bar_lambda = params.intensity.step_average(phys_t0, phys_t1);
            let jumps_active = bar_lambda.val() > 0.0 || bar_lambda.has_nonzero_derivative_lanes();

            let always_rebuild = params.intensity.is_time_dependent()
                || h.has_nonzero_derivative_lanes()
                || bar_lambda.has_nonzero_derivative_lanes();
            stepper.prepare_step(params, kappa_j, bar_lambda, h, th, false, always_rebuild)?;

            let (wing_start, _, _) =
                barrier_wings_and_bc(step.tau_start, params.r, params.q, spec, mode, s_min, s_max);
            let (wing_end, bc_low, bc_high) =
                barrier_wings_and_bc(step.tau_end, params.r, params.q, spec, mode, s_min, s_max);
            let bc = XBoundaryMode::Dirichlet {
                low: bc_low,
                high: bc_high,
            };

            u_old.copy_from_slice(&u);
            stepper.compute_base_operators(&u_old, params, bc);
            if jumps_active && !step.is_rannacher {
                jump_op.apply_2d(&u_old, nv, |_| wing_start, bar_lambda, &mut j_old);
            }

            u_iter.copy_from_slice(&u_old);
            let max_passes = if !jumps_active {
                1
            } else {
                self.config.max_fixed_point_iters
            };

            let mut step_iters = 0usize;
            let mut last_diff = 0.0_f64;
            for pass in 0..max_passes {
                step_iters = pass + 1;
                if jumps_active {
                    jump_op.apply_2d(&u_iter, nv, |_| wing_end, bar_lambda, &mut j_new);
                }
                for k in 0..n {
                    source[k] = if !jumps_active {
                        T::zero()
                    } else if step.is_rannacher {
                        j_new[k]
                    } else {
                        (j_old[k] + j_new[k]) * 0.5
                    };
                }
                stepper.adi_pass(&u_old, &source, params, h, th, scheme, bc, &mut u_tilde);

                let mut diff = 0.0_f64;
                for k in 0..n {
                    let d = (u_tilde[k].val() - u_iter[k].val()).abs();
                    if d > diff {
                        diff = d;
                    }
                }
                last_diff = diff;
                u.copy_from_slice(&u_tilde);
                u_iter.copy_from_slice(&u);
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
            max_step_iters = max_step_iters.max(step_iters);
        }

        if u.iter().any(|v| !v.all_lanes_finite()) {
            return Err(SvjPideError::NonFiniteResult(
                "non-finite SVJ barrier grid state",
            ));
        }

        let price = interp_2d(
            &stepper.gx.nodes,
            &stepper.gv.nodes,
            &u,
            params.spot.ln(),
            params.v0,
        );
        if !price.all_lanes_finite() {
            return Err(SvjPideError::NonFiniteResult(
                "non-finite SVJ barrier price",
            ));
        }
        Ok((price, total_jump_iters, max_step_iters))
    }
}

#[derive(Clone, Copy, Debug)]
enum KnockoutMode<T: Real> {
    PayoffAndRebate {
        diffusion_rebate: T,
        overshoot_rebate: T,
    },
    RebateOnly {
        diffusion_rebate: T,
        overshoot_rebate: T,
    },
    NoTouchSurvival(T),
}

impl<T: Real> KnockoutMode<T> {
    #[inline]
    fn diffusion_rebate_at(&self, tau: T, r: T, timing: SvjRebateTiming) -> T {
        let base = match *self {
            Self::PayoffAndRebate {
                diffusion_rebate, ..
            }
            | Self::RebateOnly {
                diffusion_rebate, ..
            } => diffusion_rebate,
            Self::NoTouchSurvival(_) => T::zero(),
        };
        match timing {
            SvjRebateTiming::RebateAtHit => base,
            SvjRebateTiming::RebateAtExpiry => base * (-r * tau).exp(),
        }
    }

    #[inline]
    fn overshoot_rebate_at(&self, tau: T, r: T, timing: SvjRebateTiming) -> T {
        let base = match *self {
            Self::PayoffAndRebate {
                overshoot_rebate, ..
            }
            | Self::RebateOnly {
                overshoot_rebate, ..
            } => overshoot_rebate,
            Self::NoTouchSurvival(_) => T::zero(),
        };
        match timing {
            SvjRebateTiming::RebateAtHit => base,
            SvjRebateTiming::RebateAtExpiry => base * (-r * tau).exp(),
        }
    }
}

#[inline]
fn barrier_eps(b: f64) -> f64 {
    1e-12 * b.abs().max(1.0)
}

#[inline]
fn vanilla_payoff<T: Real>(spot: T, strike: T, is_call: bool) -> T {
    if is_call {
        (spot - strike).max_val(T::zero())
    } else {
        (strike - spot).max_val(T::zero())
    }
}

/// Deep-ITM affine wing asymptotic $(A, B)$ maximizing over immediate exercise,
/// hold-to-maturity, and all remaining intermediate dividend stopping checkpoints
/// ($t_m^-$ pre-dividend for American Calls; $t_m^+$ post-dividend for American Puts).
#[allow(clippy::too_many_arguments)]
fn vanilla_wings<T: Real>(
    tau: T,
    r: T,
    q: T,
    strike: T,
    s_min: T,
    s_max: T,
    rem_div_factor: T,
    applied_divs: &[(T, T)],
    is_call: bool,
    american: bool,
) -> WingAsymptotic<T> {
    let df_r = (-r * tau).exp();
    let df_q = (-q * tau).exp() * rem_div_factor;
    if is_call {
        let mut best_a = -strike * df_r;
        let mut best_b = df_q;
        let mut best_val = (best_a + best_b * s_max).val();
        if american {
            let imm_val = (s_max - strike).val();
            if imm_val >= best_val {
                best_a = -strike;
                best_b = T::one();
                best_val = imm_val;
            }
            let mut factor_before = T::one();
            for &(tau_div, keep) in applied_divs.iter().rev() {
                let dt_wait = tau - tau_div;
                if dt_wait.val() > 0.0 {
                    let cand_a = -strike * (-r * dt_wait).exp();
                    let cand_b = (-q * dt_wait).exp() * factor_before;
                    let cand_val = (cand_a + cand_b * s_max).val();
                    if cand_val > best_val {
                        best_a = cand_a;
                        best_b = cand_b;
                        best_val = cand_val;
                    }
                }
                factor_before *= keep;
            }
        }
        WingAsymptotic {
            a_left: T::zero(),
            b_left: T::zero(),
            a_right: best_a,
            b_right: best_b,
        }
    } else {
        let mut best_a = strike * df_r;
        let mut best_b = -df_q;
        let mut best_val = (best_a + best_b * s_min).val();
        if american {
            let imm_val = (strike - s_min).val();
            if imm_val >= best_val {
                best_a = strike;
                best_b = -T::one();
                best_val = imm_val;
            }
            let mut factor_after = T::one();
            for &(tau_div, keep) in applied_divs.iter().rev() {
                factor_after *= keep;
                let dt_wait = tau - tau_div;
                if dt_wait.val() > 0.0 {
                    let cand_a = strike * (-r * dt_wait).exp();
                    let cand_b = -(-q * dt_wait).exp() * factor_after;
                    let cand_val = (cand_a + cand_b * s_min).val();
                    if cand_val > best_val {
                        best_a = cand_a;
                        best_b = cand_b;
                        best_val = cand_val;
                    }
                }
            }
        }
        WingAsymptotic {
            a_left: best_a,
            b_left: best_b,
            a_right: T::zero(),
            b_right: T::zero(),
        }
    }
}

fn barrier_wings_and_bc<T: Real>(
    tau: T,
    r: T,
    q: T,
    spec: &SvjBarrierSpec<T>,
    mode: KnockoutMode<T>,
    s_min: T,
    s_max: T,
) -> (WingAsymptotic<T>, T, T) {
    let df_r = (-r * tau).exp();
    let df_q = (-q * tau).exp();
    let diff_reb = mode.diffusion_rebate_at(tau, r, spec.rebate_timing);
    let ov_reb = mode.overshoot_rebate_at(tau, r, spec.rebate_timing);

    let (a_left, b_left, bc_low) = if spec.lower_barrier.is_some() {
        (ov_reb, T::zero(), diff_reb)
    } else {
        match mode {
            KnockoutMode::PayoffAndRebate { .. } => {
                if spec.is_call {
                    (T::zero(), T::zero(), T::zero())
                } else {
                    let a = spec.strike * df_r;
                    let b = -df_q;
                    (a, b, (a + b * s_min).max_val(T::zero()))
                }
            }
            KnockoutMode::RebateOnly { .. } => (T::zero(), T::zero(), T::zero()),
            KnockoutMode::NoTouchSurvival(r_surv) => {
                let v = r_surv * df_r;
                (v, T::zero(), v)
            }
        }
    };

    let (a_right, b_right, bc_high) = if spec.upper_barrier.is_some() {
        (ov_reb, T::zero(), diff_reb)
    } else {
        match mode {
            KnockoutMode::PayoffAndRebate { .. } => {
                if spec.is_call {
                    let a = -spec.strike * df_r;
                    let b = df_q;
                    (a, b, (a + b * s_max).max_val(T::zero()))
                } else {
                    (T::zero(), T::zero(), T::zero())
                }
            }
            KnockoutMode::RebateOnly { .. } => (T::zero(), T::zero(), T::zero()),
            KnockoutMode::NoTouchSurvival(r_surv) => {
                let v = r_surv * df_r;
                (v, T::zero(), v)
            }
        }
    };

    (
        WingAsymptotic {
            a_left,
            b_left,
            a_right,
            b_right,
        },
        bc_low,
        bc_high,
    )
}

fn validate_and_sort_dividends<T: Real>(
    dividends: &[ProportionalDividend<T>],
    expiry: f64,
) -> Result<Vec<ProportionalDividend<T>>, SvjPideError> {
    let min_gap = 1e-11 * expiry.max(1.0);
    let mut out = Vec::with_capacity(dividends.len());
    for &d in dividends {
        if !d.time.is_finite() || !d.ratio.all_lanes_finite() {
            return Err(SvjPideError::InvalidParameters(
                "non-finite discrete proportional dividend",
            ));
        }
        if d.time <= min_gap || expiry - d.time <= min_gap {
            return Err(SvjPideError::InvalidParameters(
                "discrete dividend time must lie strictly in (0, expiry) away from schedule endpoints",
            ));
        }
        if d.ratio.val() < 0.0 || d.ratio.val() >= 1.0 {
            return Err(SvjPideError::InvalidParameters(
                "proportional dividend ratio must lie in [0, 1)",
            ));
        }
        out.push(d);
    }
    out.sort_by(|a, b| a.time.total_cmp(&b.time));
    for w in out.windows(2) {
        if w[1].time - w[0].time <= min_gap {
            return Err(SvjPideError::InvalidParameters(
                "duplicate or indistinguishable discrete proportional dividend times",
            ));
        }
    }
    Ok(out)
}
