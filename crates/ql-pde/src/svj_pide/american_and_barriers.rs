//! Salmi–Toivanen (2014) 2D SVJ ADI-PIDE American LCP solver (European & American
//! vanilla options with discrete proportional dividends) and 2D SVJ Single / Double
//! Barrier PIDE solver with exact non-local jump-overshoot rebates (`RebateAtHit`
//! and `RebateAtExpiry`) and exact zero-rebate `KI + KO == Vanilla` parity.

use super::rollback::{Boundary, Rollback};
use super::{
    PchipExtrap, PchipScratch, ProportionalDividend, SvjAdiConfig, SvjAdiStepper2D, SvjPideError,
    SvjPideParams, WingAsymptotic, build_anchored_sinh_grid, build_backward_schedule,
    build_double_barrier_grid, build_variance_grid, compute_log_spot_half_width, interp_2d,
};
use crate::adi::{
    barrier_cell_payoff, deterministic_hit_time, deterministic_vanilla,
    intrinsic as vanilla_payoff, strike_units,
};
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

    pub(super) fn hit_rebate(&self, rate: T, time: T) -> T {
        let payment = match self.rebate_timing {
            SvjRebateTiming::RebateAtHit => time,
            SvjRebateTiming::RebateAtExpiry => self.expiry,
        };
        self.rebate * (-rate * payment).exp()
    }

    pub(super) fn deterministic_price(
        &self,
        p: &SvjPideParams<T>,
    ) -> Result<(T, T, bool), SvjPideError> {
        let hit = deterministic_hit_time(
            p.spot,
            p.r - p.q,
            self.expiry,
            self.lower_barrier,
            self.upper_barrier,
        );
        let vanilla = deterministic_vanilla(
            (p.spot, self.strike, p.r, p.q, self.expiry),
            self.is_call,
            false,
        );
        let price = match (self.knock_in(), hit) {
            (false, Some(t)) => self.hit_rebate(p.r, t),
            (true, None) => self.rebate * (-p.r * self.expiry).exp(),
            _ => vanilla,
        };
        if !price.all_lanes_finite() || (self.knock_in() && !vanilla.all_lanes_finite()) {
            return Err(SvjPideError::NonFiniteResult(
                "non-finite deterministic SVJ barrier value",
            ));
        }
        Ok((price, vanilla, hit.is_some()))
    }

    pub(super) fn touched(&self, spot: f64) -> bool {
        self.lower_barrier.is_some_and(|l| spot <= l)
            || self.upper_barrier.is_some_and(|u| spot >= u)
    }

    pub(super) fn knock_in(&self) -> bool {
        matches!(
            self.kind,
            SvjBarrierKind::UpIn | SvjBarrierKind::DownIn | SvjBarrierKind::DoubleKnockIn
        )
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
            let params = &*params.for_rollback()?;
            if !strike.all_lanes_finite()
                || !expiry.all_lanes_finite()
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(SvjPideError::InvalidParameters(
                    "invalid strike or expiry in SVJ vanilla PIDE",
                ));
            }
            let american = style == SvjExerciseStyle::American;
            let mut sorted_divs = validate_and_sort_dividends(dividends, expiry.val())?;
            let mut spot = params.spot;
            if !american {
                // In a European payoff every proportional factor commutes
                // with the independent multiplicative stock return.
                for event in sorted_divs.drain(..) {
                    spot *= T::one() - event.ratio;
                }
            }
            let intrinsic_spot = vanilla_payoff(spot, strike, is_call);
            if params.at_expiry(expiry) || params.deterministic() {
                let price = if params.at_expiry(expiry) {
                    intrinsic_spot
                } else if sorted_divs.is_empty() {
                    deterministic_vanilla(
                        (spot, strike, params.r, params.q, expiry),
                        is_call,
                        american,
                    )
                } else {
                    deterministic_exercise(params, strike, expiry, is_call, &sorted_divs)
                };
                if !price.all_lanes_finite() {
                    return Err(SvjPideError::NonFiniteResult(
                        "non-finite deterministic SVJ payoff",
                    ));
                }
                return Ok(SvjVanillaReport {
                    price,
                    min_lambda_lcp: 0.0,
                    max_lambda_lcp: 0.0,
                    min_constraint_slack: 0.0,
                    max_complementarity_residual: 0.0,
                    max_splitting_defect: 0.0,
                    jump_iterations: 0,
                    max_step_iterations: 0,
                });
            }

            let (spot, strike, unit) = strike_units(spot, strike);
            let exp_v = expiry.val();
            let strike_ln = strike.val().ln();
            let spot_ln = spot.val().ln();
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

            let mut lambda_lcp = if american {
                vec![T::zero(); n]
            } else {
                Vec::new()
            };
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
            let mut rollback = Rollback::new(params, &self.config, n, strike.val().max(spot.val()));

            let mut rem_div_factor = T::one();
            let mut applied_divs: Vec<(T, T)> = Vec::with_capacity(sorted_divs.len());

            for step in &schedule {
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
                rollback.advance(
                    &mut stepper,
                    step,
                    expiry,
                    Boundary::Fixed {
                        low: bc_low,
                        high: bc_high,
                        start: wing_start,
                        end: wing_end,
                    },
                    std::slice::from_mut(&mut u),
                    american.then_some((intrinsic.as_slice(), lambda_lcp.as_mut_slice())),
                )?;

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
                spot.ln(),
                params.v0,
            ) * unit;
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
                max_splitting_defect: rollback.splitting_defect,
                jump_iterations: rollback.iterations,
                max_step_iterations: rollback.max_iterations,
            })
        })
    }

    /// Price a single or double barrier option under 2D Bates / Kou SVJ ADI-PIDE with
    /// exact non-local jump-overshoot rebates (`RebateAtHit` and `RebateAtExpiry`) and
    /// exact zero-rebate `KI + KO == Vanilla` parity.
    pub fn price_barrier<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
    ) -> Result<SvjBarrierReport<T>, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            let params = &*params.for_rollback()?;
            spec.validate()?;

            let is_knock_in = spec.knock_in();
            if spec.touched(params.spot.val()) {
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
                    let pv_rebate = spec.hit_rebate(params.r, T::zero());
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

            if params.at_expiry(spec.expiry) {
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

            if params.deterministic() {
                let (price, vanilla, _) = spec.deterministic_price(params)?;
                return Ok(SvjBarrierReport {
                    price,
                    vanilla_price: is_knock_in.then_some(vanilla),
                    jump_iterations: 0,
                    max_step_iterations: 0,
                });
            }

            // A remote knock-out can exceed the vanilla on mismatched grids.
            // Use one bounded payoff leg for both sides of zero-rebate parity.
            let van = self.price_european(params, spec.strike, spec.expiry, spec.is_call)?;
            let (out, iters, max_step) =
                self.solve_knockout_core(params, spec, KnockoutMode::Payoff)?;
            let out = out.max_val(T::zero()).min_val(van.price);
            let mut price = if is_knock_in { van.price - out } else { out };
            let mut jump_iterations = van.jump_iterations + iters;
            let mut max_step_iterations = van.max_step_iterations.max(max_step);
            // A unit solve has the same convergence tolerance at tiny and active-zero rebates.
            if spec.rebate.val() != 0.0 || spec.rebate.has_nonzero_derivative_lanes() {
                let mode = if is_knock_in {
                    KnockoutMode::NoTouch
                } else {
                    KnockoutMode::Hit
                };
                let (unit, iters, steps) = self.solve_knockout_core(params, spec, mode)?;
                price += unit * spec.rebate;
                jump_iterations += iters;
                max_step_iterations = max_step_iterations.max(steps);
            }
            if !price.all_lanes_finite() {
                return Err(SvjPideError::NonFiniteResult(
                    "non-finite SVJ barrier price",
                ));
            }
            Ok(SvjBarrierReport {
                price,
                vanilla_price: is_knock_in.then_some(van.price),
                jump_iterations,
                max_step_iterations,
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
            let params = &*params.for_rollback()?;
            spec.validate()?;
            if spec.knock_in() {
                return Err(SvjPideError::InvalidParameters(
                    "price_knockout_decomposition requires a Knock-Out barrier kind",
                ));
            }
            let breached = spec.touched(params.spot.val());
            if breached || params.at_expiry(spec.expiry) || params.deterministic() {
                let (price, _, breached) = if breached || params.at_expiry(spec.expiry) {
                    (self.price_barrier(params, spec)?.price, T::zero(), breached)
                } else {
                    spec.deterministic_price(params)?
                };
                return Ok(SvjBarrierDecompositionReport {
                    total_price: price,
                    payoff_only_pv: if breached { T::zero() } else { price },
                    total_rebate_pv: if breached { price } else { T::zero() },
                    diffusion_hit_rebate_pv: if breached { price } else { T::zero() },
                    jump_overshoot_rebate_pv: T::zero(),
                    jump_iterations: 0,
                });
            }

            let payoff = self.price_barrier(
                params,
                &SvjBarrierSpec {
                    rebate: T::zero(),
                    ..*spec
                },
            )?;
            let payoff_pv = payoff.price;
            let mut jump_iterations = payoff.jump_iterations;
            let mut rebate = |mode| {
                if spec.rebate.val() == 0. && !spec.rebate.has_nonzero_derivative_lanes() {
                    return Ok::<_, SvjPideError>(T::zero());
                }
                let (unit, iters, _) = self.solve_knockout_core(params, spec, mode)?;
                jump_iterations += iters;
                Ok(spec.rebate * unit)
            };
            let diff_reb = rebate(KnockoutMode::DiffusionHit)?;
            let ov_reb = rebate(KnockoutMode::JumpOvershoot)?;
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
                jump_iterations,
            })
        })
    }

    /// Core 2D SVJ ADI-PIDE solver on the survival domain `(x_L, x_U)` for knock-out
    /// contracts, one-touch rebates (diffusion vs overshoot), and no-touch survival rebates.
    fn solve_knockout_core<T: Real>(
        &self,
        params: &SvjPideParams<T>,
        spec: &SvjBarrierSpec<T>,
        mode: KnockoutMode,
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

        let mut stepper = SvjAdiStepper2D::new(gx, gv, self.config.use_upwinding);

        let has_lower = spec.lower_barrier.is_some();
        let has_upper = spec.upper_barrier.is_some();
        let spots: Vec<_> = stepper.gx.nodes.iter().map(|x| x.exp()).collect();
        let s_min = T::from_f64(spots[0]);
        let s_max = T::from_f64(spots[nx - 1]);
        let diffuse = params.v0.val() > 0. || (params.kappa.val() > 0. && params.theta.val() > 0.);
        let mut u = vec![T::zero(); n];
        for i in 0..nx {
            let pay = if (i == 0 && has_lower) || (i == nx - 1 && has_upper) {
                mode.rebates::<T>(T::one()).0
            } else {
                match mode {
                    KnockoutMode::Payoff
                        if diffuse && i > 0 && i + 1 < nx && stepper.gx.nodes[i] == strike_ln =>
                    {
                        // The anchored node carries half of each neighbouring cell.
                        let width = 0.5 * (spots[i + 1] - spots[i - 1]);
                        barrier_cell_payoff(T::from_f64(spots[i]), spec.strike, spec.is_call, width)
                    }
                    KnockoutMode::Payoff => {
                        vanilla_payoff(T::from_f64(spots[i]), spec.strike, spec.is_call)
                    }
                    KnockoutMode::NoTouch => T::one(),
                    _ => T::zero(),
                }
            };
            u[i * nv..(i + 1) * nv].fill(pay);
        }

        let schedule = build_backward_schedule(
            spec.expiry,
            self.config.nt,
            self.config.rannacher_steps,
            params.intensity.knot_times(),
            &[],
            n,
        )?;

        let scale = if matches!(mode, KnockoutMode::Payoff) {
            spec.strike.val().max(params.spot.val())
        } else {
            1.
        };
        let mut rollback = Rollback::new(params, &self.config, n, scale);
        for step in &schedule {
            let (wing_start, _, _) =
                barrier_wings_and_bc(step.tau_start, params.r, params.q, spec, mode, s_min, s_max);
            let (wing_end, bc_low, bc_high) =
                barrier_wings_and_bc(step.tau_end, params.r, params.q, spec, mode, s_min, s_max);
            rollback.advance(
                &mut stepper,
                step,
                spec.expiry,
                Boundary::Fixed {
                    low: bc_low,
                    high: bc_high,
                    start: wing_start,
                    end: wing_end,
                },
                std::slice::from_mut(&mut u),
                None,
            )?;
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
        Ok((price, rollback.iterations, rollback.max_iterations))
    }
}

#[derive(Clone, Copy, Debug)]
enum KnockoutMode {
    Payoff,
    Hit,
    DiffusionHit,
    JumpOvershoot,
    NoTouch,
}

impl KnockoutMode {
    fn rebates<T: Real>(self, unit: T) -> (T, T) {
        match self {
            Self::Hit => (unit, unit),
            Self::DiffusionHit => (unit, T::zero()),
            Self::JumpOvershoot => (T::zero(), unit),
            Self::Payoff | Self::NoTouch => (T::zero(), T::zero()),
        }
    }
}

// Maximize discounted intrinsic on both sides of each ex-dividend event.
// Express each segment in date-zero cash to avoid a growing forward.
fn deterministic_exercise<T: Real>(
    p: &SvjPideParams<T>,
    strike: T,
    expiry: T,
    is_call: bool,
    dividends: &[ProportionalDividend<T>],
) -> T {
    let mut best = T::zero();
    let mut spot = p.spot;
    let mut start = T::zero();
    for i in 0..=dividends.len() {
        let event = dividends.get(i);
        let end = event.map_or(expiry, |d| T::from_f64(d.time));
        let s = spot * (-p.q * start).exp();
        let k = strike * (-p.r * start).exp();
        best = deterministic_vanilla((s, k, p.r, p.q, end - start), is_call, true).max_val(best);
        if let Some(d) = event {
            spot *= T::one() - d.ratio;
        }
        start = end;
    }
    best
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
    mode: KnockoutMode,
    s_min: T,
    s_max: T,
) -> (WingAsymptotic<T>, T, T) {
    let df_r = (-r * tau).exp();
    let df_q = (-q * tau).exp();
    let (diff_reb, ov_reb) = mode.rebates(match spec.rebate_timing {
        SvjRebateTiming::RebateAtHit => T::one(),
        SvjRebateTiming::RebateAtExpiry => df_r,
    });

    let (a_left, b_left, bc_low) = if spec.lower_barrier.is_some() {
        (ov_reb, T::zero(), diff_reb)
    } else {
        match mode {
            KnockoutMode::Payoff => {
                if spec.is_call {
                    (T::zero(), T::zero(), T::zero())
                } else {
                    let a = spec.strike * df_r;
                    let b = -df_q;
                    (a, b, (a + b * s_min).max_val(T::zero()))
                }
            }
            KnockoutMode::NoTouch => (df_r, T::zero(), df_r),
            _ => (T::zero(), T::zero(), T::zero()),
        }
    };

    let (a_right, b_right, bc_high) = if spec.upper_barrier.is_some() {
        (ov_reb, T::zero(), diff_reb)
    } else {
        match mode {
            KnockoutMode::Payoff => {
                if spec.is_call {
                    let a = -spec.strike * df_r;
                    let b = df_q;
                    (a, b, (a + b * s_max).max_val(T::zero()))
                } else {
                    (T::zero(), T::zero(), T::zero())
                }
            }
            KnockoutMode::NoTouch => (df_r, T::zero(), df_r),
            _ => (T::zero(), T::zero(), T::zero()),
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
