//! 2D Discrete-Dividend Arithmetic Asian PDE Engine (`FdBlackScholesAsianEngine`) and
//! PCA-Rotated $N$-Dimensional Black–Scholes ADI Engine (`FdNdimBlackScholesVanillaEngine`)
//! matching QuantLib `156c70ecb`:
//! - [`FdBlackScholesAsianEngine`]: 2D $(x = \ln S, y = \ln A)$ PDE engine for discrete-fixing
//!   arithmetic average-price and average-strike Asian options with seasoned running average,
//!   discrete cash dividends, and European/Bermudan/American exercise (`fdblackscholesasianengine.cpp`).
//! - [`FdNdimBlackScholesVanillaEngine`]: PCA-rotated 1D/2D/3D/4D Wiener ADI finite-difference
//!   engine for multi-asset spread and basket European/Bermudan/American options
//!   (`fdndimblackscholesvanillaengine.cpp`).

use crate::fd_asian_vecer::AsianStrikeType;
use crate::fd_barriers::{
    FdBsProcessSpec, MonotoneCubicSpline, build_grid_from_nodes, linear_interp_clamped,
    uniform_grid_1d,
};
use crate::fd_models_ext::{
    Fd1dScheme, FdExerciseStyle, FdValuation, build_aligned_time_steps, lagrange_2d_x_jet,
};
use crate::fokker_planck_and_slv::{TrBdf2Stepper, TridiagOp1D, interp_quadratic_2d};
use crate::{AdiScheme, PdeError, SinhGrid1D};
use ql_instruments::{DatedEquityMarket, OptionType};
use ql_math::inv_norm_cdf_f64;
use ql_time::Date;

// =============================================================================
// 1. FdBlackScholesAsianEngine (2D PDE for Discrete-Fixing Arithmetic Asians)
// =============================================================================

/// Specification for [`FdBlackScholesAsianEngine`] (`fdblackscholesasianengine.cpp`).
#[derive(Clone, Debug)]
pub struct FdBsDiscreteAsianSpec {
    pub spot: f64,
    pub strike_type: AsianStrikeType,
    pub option_type: OptionType,
    pub expiry: f64,
    /// Future/current discrete fixing times $t_k \in [0, T]$.
    pub fixing_times: Vec<f64>,
    /// Sum of already-observed past fixings strictly before $t = 0$.
    pub running_accumulator: f64,
    /// Count of already-observed past fixings strictly before $t = 0$.
    pub past_fixings: usize,
    /// Optional discrete cash ex-dividends `(time_in_years, amount)` in $[0, T]$.
    pub cash_dividends: Vec<(f64, f64)>,
    pub exercise: FdExerciseStyle,
    pub process: FdBsProcessSpec,
}

/// 2D $(x = \ln S, y = \ln A)$ Finite-Difference Engine for Discrete-Fixing Arithmetic
/// Average-Price and Average-Strike Asian Options (`FdBlackScholesAsianEngine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FdBlackScholesAsianEngine {
    pub nt: usize,
    pub nx: usize,
    pub na: usize,
    pub damping_steps: usize,
    pub scheme: Fd1dScheme,
}

impl Default for FdBlackScholesAsianEngine {
    fn default() -> Self {
        Self {
            nt: 100,
            nx: 100,
            na: 51,
            damping_steps: 2,
            scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        }
    }
}

impl FdBlackScholesAsianEngine {
    pub fn new(nt: usize, nx: usize, na: usize, damping_steps: usize, scheme: Fd1dScheme) -> Self {
        Self {
            nt,
            nx,
            na,
            damping_steps,
            scheme,
        }
    }

    /// Evaluate a discrete-fixing arithmetic Asian option on the 2D $(x = \ln S, y = \ln A)$ mesh.
    pub fn price(&self, spec: &FdBsDiscreteAsianSpec) -> Result<FdValuation, PdeError> {
        if ![spec.spot, spec.expiry, spec.running_accumulator]
            .iter()
            .all(|v| v.is_finite())
            || spec.spot <= 0.0
            || spec.expiry < 0.0
            || spec.running_accumulator < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdBsDiscreteAsianSpec inputs",
            ));
        }
        if spec.running_accumulator > 0.0 && spec.past_fixings == 0 {
            return Err(PdeError::InvalidParameters(
                "running_accumulator > 0 requires past_fixings > 0",
            ));
        }
        let ref_strike = match spec.strike_type {
            AsianStrikeType::AveragePrice { strike } => {
                if !strike.is_finite() || strike <= 0.0 {
                    return Err(PdeError::InvalidParameters(
                        "average-price Asian strike must be positive",
                    ));
                }
                strike
            }
            AsianStrikeType::AverageStrike { strike_gearing } => {
                if !strike_gearing.is_finite() || strike_gearing <= 0.0 {
                    return Err(PdeError::InvalidParameters(
                        "average-strike Asian gearing must be positive",
                    ));
                }
                spec.spot * strike_gearing
            }
        };
        if self.nx < 15 || self.na < 11 || self.nt < 2 {
            return Err(PdeError::InvalidGrid);
        }
        if let FdExerciseStyle::Bermudan(dates) = &spec.exercise
            && dates.iter().any(|d| !d.is_finite() || *d < 0.0)
        {
            return Err(PdeError::InvalidParameters(
                "invalid Bermudan exercise dates",
            ));
        }

        let time_tol = 1e-11 * spec.expiry.max(1.0);
        let mut sorted_fixings = Vec::with_capacity(spec.fixing_times.len());
        for &tk in &spec.fixing_times {
            if !tk.is_finite() || tk < -time_tol || tk > spec.expiry + time_tol {
                return Err(PdeError::InvalidParameters(
                    "Asian fixing time outside [0, expiry]",
                ));
            }
            sorted_fixings.push(tk.clamp(0.0, spec.expiry));
        }
        sorted_fixings.sort_by(f64::total_cmp);

        let total_fixings = spec.past_fixings + sorted_fixings.len();
        if total_fixings == 0 {
            return Err(PdeError::InvalidParameters(
                "discrete Asian option requires at least one fixing",
            ));
        }

        // Group duplicate fixing timestamps -> (t_fix, count_at_t, cumulative_count_including_past).
        let mut fixing_groups: Vec<(f64, usize, usize)> = Vec::new();
        let mut running_count = spec.past_fixings;
        for tk in sorted_fixings {
            if let Some(last) = fixing_groups.last_mut()
                && (tk - last.0).abs() <= time_tol
            {
                last.1 += 1;
                running_count += 1;
                last.2 = running_count;
                continue;
            }
            running_count += 1;
            fixing_groups.push((tk, 1, running_count));
        }

        // Coalesce discrete cash dividends in [0, expiry].
        let mut divs = Vec::new();
        for &(td, amt) in &spec.cash_dividends {
            if !td.is_finite() || !amt.is_finite() || amt < 0.0 {
                return Err(PdeError::InvalidParameters(
                    "invalid Asian discrete dividend",
                ));
            }
            if amt == 0.0 || td < -time_tol || td > spec.expiry + time_tol {
                continue;
            }
            divs.push((td.clamp(0.0, spec.expiry), amt));
        }
        divs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged_divs: Vec<(f64, f64)> = Vec::new();
        for (td, amt) in divs {
            if let Some(last) = merged_divs.last_mut()
                && (td - last.0).abs() <= time_tol
            {
                last.1 += amt;
                continue;
            }
            merged_divs.push((td, amt));
        }

        if spec.expiry == 0.0 {
            let ex_spot = merged_divs
                .iter()
                .fold(spec.spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let n_now: usize = fixing_groups.iter().map(|g| g.1).sum();
            let a_final =
                (spec.running_accumulator + n_now as f64 * ex_spot) / total_fixings as f64;
            let mut p = eval_asian_payoff(ex_spot, a_final, spec.strike_type, spec.option_type);
            let ex_0 = match &spec.exercise {
                FdExerciseStyle::European => false,
                FdExerciseStyle::American => true,
                FdExerciseStyle::Bermudan(ds) => ds.iter().any(|&d| d.abs() <= time_tol),
            };
            if ex_0 && spec.past_fixings > 0 {
                let avg_pre = spec.running_accumulator / spec.past_fixings as f64;
                p = p.max(eval_asian_payoff(
                    spec.spot,
                    avg_pre,
                    spec.strike_type,
                    spec.option_type,
                ));
            }
            return Ok(FdValuation {
                price: p,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        // 1. Build 1D equity mesher (x = ln S) and 1D log-average mesher (y = ln A) matching `fdblackscholesasianengine.cpp`.
        let sigma_sqrt_t = spec.process.reference_vol(spec.expiry) * spec.expiry.sqrt();
        let norm_inv = inv_norm_cdf_f64(1.0 - 1e-4);
        let r_span = (sigma_sqrt_t * norm_inv).max(0.25);

        let mut min_fwd = spec.spot;
        let mut max_fwd = spec.spot;
        {
            let mut cur = spec.spot;
            let mut last_t = 0.0;
            let floor_s = (spec.spot * 1e-3).max(1e-4);
            let mut probe: Vec<(f64, f64)> = merged_divs.clone();
            probe.push((spec.expiry, 0.0));
            probe.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (t_p, d_amt) in probe {
                let ratio = (spec.process.discount_q(t_p) / spec.process.discount_q(last_t))
                    / (spec.process.discount_r(t_p) / spec.process.discount_r(last_t));
                cur = (cur * ratio).max(floor_s);
                min_fwd = min_fwd.min(cur);
                max_fwd = max_fwd.max(cur);
                if d_amt > 0.0 {
                    cur = (cur - d_amt).max(floor_s);
                    min_fwd = min_fwd.min(cur);
                    max_fwd = max_fwd.max(cur);
                }
                last_t = t_p;
            }
        }

        let x_min = min_fwd.ln() - 1.5 * r_span;
        let x_max = max_fwd.ln() + 1.5 * r_span;
        let xg = SinhGrid1D::new(
            self.nx,
            x_min,
            x_max,
            ref_strike.ln().clamp(x_min + 1e-4, x_max - 1e-4),
            (0.1 * (x_max - x_min)).max(1e-3),
        );
        let nx = xg.nodes.len();
        let s_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

        let avg_init = if spec.past_fixings == 0 || spec.running_accumulator <= 0.0 {
            spec.spot
        } else {
            (spec.running_accumulator / spec.past_fixings as f64).max(1e-6)
        };
        let y_min = (avg_init.ln() - 0.5 * r_span)
            .min(min_fwd.ln() - 1.5 * r_span)
            .min(ref_strike.ln() - r_span);
        let y_max = (avg_init.ln() + 0.5 * r_span)
            .max(max_fwd.ln() + 1.5 * r_span)
            .max(ref_strike.ln() + r_span);
        let focus_y = match spec.strike_type {
            AsianStrikeType::AveragePrice { strike } => strike.ln(),
            AsianStrikeType::AverageStrike { .. } => avg_init.ln(),
        }
        .clamp(y_min + 1e-4, y_max - 1e-4);
        let ag = if matches!(spec.strike_type, AsianStrikeType::AveragePrice { .. }) {
            SinhGrid1D::new(
                self.na,
                y_min,
                y_max,
                focus_y,
                (0.1 * (y_max - y_min)).max(1e-3),
            )
        } else {
            uniform_grid_1d(self.na, y_min, y_max)
        };
        let na = ag.nodes.len();
        let a_nodes: Vec<f64> = ag.nodes.iter().map(|&y| y.exp()).collect();

        // 2. Terminal condition on (x_i, y_j) with cell-averaging along the strike-kink axis.
        let mut u = vec![0.0; nx * na];
        let mut intrinsic = vec![0.0; nx * na];
        for i in 0..nx {
            let s_i = s_nodes[i];
            for j in 0..na {
                let a_j = a_nodes[j];
                let id = i * na + j;
                intrinsic[id] = eval_asian_payoff(s_i, a_j, spec.strike_type, spec.option_type);
                u[id] = match spec.strike_type {
                    AsianStrikeType::AveragePrice { strike } => {
                        if j == 0 || j == na - 1 {
                            intrinsic[id]
                        } else {
                            cell_avg_log(
                                ag.nodes[j - 1],
                                ag.nodes[j],
                                ag.nodes[j + 1],
                                strike,
                                spec.option_type.is_call(),
                            )
                        }
                    }
                    AsianStrikeType::AverageStrike { strike_gearing } => {
                        let eff_k = strike_gearing * a_j;
                        if i == 0 || i == nx - 1 {
                            intrinsic[id]
                        } else {
                            cell_avg_log(
                                xg.nodes[i - 1],
                                xg.nodes[i],
                                xg.nodes[i + 1],
                                eff_k,
                                spec.option_type.is_call(),
                            )
                        }
                    }
                };
            }
        }

        // Helper for `FdmArithmeticAverageCondition` jump at time `t`:
        let apply_fixing_at = |t: f64, state: &mut [f64]| {
            for &(tk, n_times, i_t) in &fixing_groups {
                if (tk - t).abs() <= time_tol {
                    let w_old = (i_t - n_times) as f64 / i_t as f64;
                    let w_new = n_times as f64 / i_t as f64;
                    let mut row_copy = vec![0.0; na];
                    for i in 0..nx {
                        let s_i = s_nodes[i];
                        row_copy.copy_from_slice(&state[i * na..(i + 1) * na]);
                        let spline = MonotoneCubicSpline::new(&a_nodes, &row_copy);
                        for j in 0..na {
                            let target_a = w_old * a_nodes[j] + w_new * s_i;
                            state[i * na + j] = eval_extrapolated_average_slice(
                                &spline,
                                &a_nodes,
                                &row_copy,
                                target_a,
                                s_i,
                                spec.strike_type,
                                spec.option_type,
                            );
                        }
                    }
                }
            }
        };

        // Helper for `FdmDividendHandler` jump at time `t`:
        let apply_div_at = |t: f64, state: &mut [f64]| {
            for &(td, amt) in &merged_divs {
                if (td - t).abs() <= time_tol {
                    let mut col = vec![0.0; nx];
                    let mut col_out = vec![0.0; nx];
                    for j in 0..na {
                        for i in 0..nx {
                            col[i] = state[i * na + j];
                        }
                        for i in 0..nx {
                            let target_s = (s_nodes[i] - amt).max(s_nodes[0]);
                            col_out[i] = linear_interp_clamped(&s_nodes, &col, target_s);
                        }
                        for i in 0..nx {
                            state[i * na + j] = col_out[i];
                        }
                    }
                }
            }
        };

        let is_ex_active = |t: f64| -> bool {
            match &spec.exercise {
                FdExerciseStyle::European => false,
                FdExerciseStyle::American => true,
                FdExerciseStyle::Bermudan(ds) => ds.iter().any(|&d| (d - t).abs() <= time_tol),
            }
        };

        let fixings_elapsed_post = |t: f64| -> usize {
            spec.past_fixings
                + fixing_groups
                    .iter()
                    .filter(|&&(tk, _, _)| tk <= t + time_tol)
                    .map(|&(_, cnt, _)| cnt)
                    .sum::<usize>()
        };
        let fixings_elapsed_pre = |t: f64| -> usize {
            spec.past_fixings
                + fixing_groups
                    .iter()
                    .filter(|&&(tk, _, _)| tk < t - time_tol)
                    .map(|&(_, cnt, _)| cnt)
                    .sum::<usize>()
        };
        let apply_jumps_and_pre_exercise = |t: f64, state: &mut [f64]| {
            let has_fix = fixing_groups
                .iter()
                .any(|&(tk, _, _)| (tk - t).abs() <= time_tol);
            let has_div = merged_divs
                .iter()
                .any(|&(td, _)| (td - t).abs() <= time_tol);
            if !has_fix && !has_div {
                return;
            }
            let can_pre_ex = is_ex_active(t) && fixings_elapsed_pre(t) > 0;
            if has_fix {
                apply_fixing_at(t, state);
                if can_pre_ex {
                    for k in 0..state.len() {
                        state[k] = state[k].max(intrinsic[k]);
                    }
                }
            }
            if has_div {
                apply_div_at(t, state);
                if can_pre_ex {
                    for k in 0..state.len() {
                        state[k] = state[k].max(intrinsic[k]);
                    }
                }
            }
        };

        // Apply terminal fixing and dividend conditions (plus pre-jump exercise if active) at t = expiry.
        apply_jumps_and_pre_exercise(spec.expiry, &mut u);

        // 3. Build aligned backward time steps including all fixing dates, dividend dates, and curve knots.
        let mut mandatory = spec.process.curve_knots.clone();
        for &(tk, _, _) in &fixing_groups {
            if tk > 0.0 && tk < spec.expiry {
                mandatory.push(tk);
            }
        }
        for &(td, _) in &merged_divs {
            if td > 0.0 && td < spec.expiry {
                mandatory.push(td);
            }
        }
        if let FdExerciseStyle::Bermudan(ds) = &spec.exercise {
            mandatory.extend_from_slice(ds);
        }
        let damp = match self.scheme {
            Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => {
                self.damping_steps.max(rannacher_steps)
            }
            Fd1dScheme::TrBdf2 => self.damping_steps.max(1),
        };
        let steps = build_aligned_time_steps(spec.expiry, self.nt, &mandatory, damp);

        let mut op_x = TridiagOp1D::new(nx);
        let mut col = vec![0.0; nx];
        let mut lu = vec![0.0; nx];
        let mut rhs = vec![0.0; nx];
        let mut next_col = vec![0.0; nx];
        let mut c_scratch = vec![0.0; nx];
        let trbdf2 = TrBdf2Stepper::default();
        let mut prev_u = u.clone();
        let mut last_dt = 0.0;

        let ds_lo = s_nodes[1] - s_nodes[0];
        let ds_hi = s_nodes[nx - 1] - s_nodes[nx - 2];

        let fill_x_op = |op: &mut TridiagOp1D<f64>, t_lo: f64, t_hi: f64| -> Result<(), PdeError> {
            let r = spec.process.forward_rate_r(t_lo, t_hi);
            let q = spec.process.forward_rate_q(t_lo, t_hi);
            let t_mid = 0.5 * (t_lo + t_hi);
            let base_v = spec.process.forward_variance_rate(t_lo, t_hi);
            let c0 = (r - q) * s_nodes[0] / ds_lo;
            op.lower[0] = 0.0;
            op.diag[0] = -c0 - r;
            op.upper[0] = c0;
            for i in 1..nx - 1 {
                let v_i = if let Some(loc_fn) = &spec.process.local_vol {
                    let lv = loc_fn(t_mid, s_nodes[i]);
                    if !lv.is_finite() || lv < 0.0 {
                        if let Some(ov) = spec.process.illegal_local_vol_overwrite
                            && ov.is_finite()
                            && ov >= 0.0
                        {
                            ov * ov
                        } else {
                            return Err(PdeError::InvalidParameters(
                                "illegal local volatility in FdBlackScholesAsianEngine",
                            ));
                        }
                    } else {
                        lv * lv
                    }
                } else {
                    base_v
                };
                let half_v = 0.5 * v_i;
                let mu = r - q - half_v;
                op.lower[i] = mu * xg.first_minus[i] + half_v * xg.second_minus[i];
                op.diag[i] = mu * xg.first_zero[i] + half_v * xg.second_zero[i] - r;
                op.upper[i] = mu * xg.first_plus[i] + half_v * xg.second_plus[i];
            }
            let cn = (r - q) * s_nodes[nx - 1] / ds_hi;
            op.lower[nx - 1] = -cn;
            op.diag[nx - 1] = cn - r;
            op.upper[nx - 1] = 0.0;
            Ok(())
        };

        for &(t_from, t_to, is_damp) in &steps {
            let h = t_from - t_to;
            last_dt = h;
            prev_u.copy_from_slice(&u);

            if is_damp {
                fill_x_op(&mut op_x, t_to, t_from)?;
                for j in 0..na {
                    for i in 0..nx {
                        col[i] = u[i * na + j];
                    }
                    op_x.solve_implicit(&col, h, false, &mut next_col, &mut c_scratch);
                    for i in 0..nx {
                        u[i * na + j] = next_col[i];
                    }
                }
            } else {
                match self.scheme {
                    Fd1dScheme::CrankNicolsonRannacher { .. } => {
                        fill_x_op(&mut op_x, t_to, t_from)?;
                        for j in 0..na {
                            for i in 0..nx {
                                col[i] = u[i * na + j];
                            }
                            op_x.apply_into(&col, &mut lu);
                            for i in 0..nx {
                                rhs[i] = col[i] + 0.5 * h * lu[i];
                            }
                            op_x.solve_implicit(
                                &rhs,
                                0.5 * h,
                                false,
                                &mut next_col,
                                &mut c_scratch,
                            );
                            for i in 0..nx {
                                u[i * na + j] = next_col[i];
                            }
                        }
                    }
                    Fd1dScheme::TrBdf2 => {
                        fill_x_op(&mut op_x, t_to, t_from)?;
                        for j in 0..na {
                            for i in 0..nx {
                                col[i] = u[i * na + j];
                            }
                            trbdf2.step_1d(&mut col, h, &op_x)?;
                            for i in 0..nx {
                                u[i * na + j] = col[i];
                            }
                        }
                    }
                }
            }

            // Early exercise at t_to^+ (including any fixing occurring at t_to):
            if is_ex_active(t_to) && fixings_elapsed_post(t_to) > 0 {
                for k in 0..u.len() {
                    u[k] = u[k].max(intrinsic[k]);
                }
            }

            // Apply arithmetic average jump and discrete dividend jump across t_to, re-projecting
            // pre-jump early exercise whenever `fixings_elapsed_pre(t_to) > 0` and exercise is active.
            apply_jumps_and_pre_exercise(t_to, &mut u);
        }

        if last_dt > 0.0 {
            apply_jumps_and_pre_exercise(0.0, &mut prev_u);
        }

        let x0 = spec.spot.ln();
        let y0 = avg_init.ln().clamp(ag.nodes[0], ag.nodes[na - 1]);
        let (mut price, dx, dxx) = lagrange_2d_x_jet(&xg.nodes, &ag.nodes, &u, x0, y0);
        let mut prev_price = interp_quadratic_2d(&xg.nodes, &ag.nodes, &prev_u, x0, y0);
        if is_ex_active(0.0) && fixings_elapsed_pre(0.0) > 0 {
            let ex0 = eval_asian_payoff(spec.spot, avg_init, spec.strike_type, spec.option_type);
            price = price.max(ex0);
            prev_price = prev_price.max(ex0);
        }

        Ok(FdValuation {
            price: price.max(0.0),
            delta: dx / spec.spot,
            gamma: (dxx - dx) / (spec.spot * spec.spot),
            theta: if last_dt > 0.0 {
                (prev_price - price) / last_dt
            } else {
                0.0
            },
        })
    }
}

#[inline]
fn eval_asian_payoff(
    spot: f64,
    avg: f64,
    strike_type: AsianStrikeType,
    option_type: OptionType,
) -> f64 {
    match strike_type {
        AsianStrikeType::AveragePrice { strike } => {
            if option_type.is_call() {
                (avg - strike).max(0.0)
            } else {
                (strike - avg).max(0.0)
            }
        }
        AsianStrikeType::AverageStrike { strike_gearing } => {
            let k_eff = strike_gearing * avg;
            if option_type.is_call() {
                (spot - k_eff).max(0.0)
            } else {
                (k_eff - spot).max(0.0)
            }
        }
    }
}

#[inline]
fn cell_avg_log(z_m: f64, z_0: f64, z_p: f64, k: f64, is_call: bool) -> f64 {
    if k <= 0.0 {
        return if is_call { z_0.exp() } else { 0.0 };
    }
    let zl = 0.5 * (z_m + z_0);
    let zr = 0.5 * (z_0 + z_p);
    let w = (zr - zl).max(1e-14);
    let zk = k.ln();
    if is_call {
        let a = zl.max(zk);
        if zr <= zk {
            0.0
        } else {
            (zr.exp() - a.exp() - k * (zr - a)) / w
        }
    } else {
        let b = zr.min(zk);
        if zl >= zk {
            0.0
        } else {
            (k * (b - zl) - (b.exp() - zl.exp())) / w
        }
    }
}

#[inline]
fn eval_extrapolated_average_slice(
    spline: &MonotoneCubicSpline,
    a_nodes: &[f64],
    row: &[f64],
    target_a: f64,
    _s_i: f64,
    _strike_type: AsianStrikeType,
    _option_type: OptionType,
) -> f64 {
    let n = a_nodes.len();
    if target_a <= a_nodes[0] {
        let slope = (row[1] - row[0]) / (a_nodes[1] - a_nodes[0]).max(1e-30);
        return (row[0] + slope * (target_a - a_nodes[0])).max(0.0);
    }
    if target_a >= a_nodes[n - 1] {
        let slope = (row[n - 1] - row[n - 2]) / (a_nodes[n - 1] - a_nodes[n - 2]).max(1e-30);
        return (row[n - 1] + slope * (target_a - a_nodes[n - 1])).max(0.0);
    }
    spline.eval(target_a).max(0.0)
}

// =============================================================================
// 2. FdNdimBlackScholesVanillaEngine (PCA-Rotated 1D/2D/3D/4D Wiener ADI Engine)
// =============================================================================

/// Single-asset marginal specification inside [`FdNdimBlackScholesSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdNdimAssetProcess {
    pub spot: f64,
    pub div_yield: f64,
    pub vol: f64,
}

/// Multi-asset basket / spread payoff supported by [`FdNdimBlackScholesVanillaEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum FdNdimPayoff {
    /// Two- or multi-asset spread payoff: Call $(\text{spread} - K)^+$, Put $(K - \text{spread})^+$
    /// where $\text{spread} = S_0 - \sum_{i=1}^{N-1} S_i$ (matches QuantLib `SpreadBasketPayoff` for $N = 2$).
    Spread {
        strike: f64,
        option_type: OptionType,
    },
    /// General weighted basket payoff: Call $(\sum_{i=0}^{N-1} w_i S_i - K)^+$, Put $(K - \sum_{i=0}^{N-1} w_i S_i)^+$
    /// (matches QuantLib `AverageBasketPayoff` with arbitrary signed weights $w_i \in \mathbb{R}$).
    WeightedBasket {
        weights: Vec<f64>,
        strike: f64,
        option_type: OptionType,
    },
    /// Minimum-of-$N$-assets rainbow payoff on $\min_i S_i$.
    MinBasket {
        strike: f64,
        option_type: OptionType,
    },
    /// Maximum-of-$N$-assets rainbow payoff on $\max_i S_i$.
    MaxBasket {
        strike: f64,
        option_type: OptionType,
    },
}

impl FdNdimPayoff {
    pub fn eval(&self, spots: &[f64]) -> f64 {
        let val = match self {
            Self::Spread { .. } => {
                if spots.is_empty() {
                    0.0
                } else {
                    spots[0] - spots[1..].iter().sum::<f64>()
                }
            }
            Self::WeightedBasket { weights, .. } => spots
                .iter()
                .zip(weights.iter())
                .map(|(&s, &w)| w * s)
                .sum::<f64>(),
            Self::MinBasket { .. } => spots.iter().copied().fold(f64::INFINITY, f64::min),
            Self::MaxBasket { .. } => spots.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        };
        let (strike, option_type) = match self {
            Self::Spread {
                strike,
                option_type,
            }
            | Self::WeightedBasket {
                strike,
                option_type,
                ..
            }
            | Self::MinBasket {
                strike,
                option_type,
            }
            | Self::MaxBasket {
                strike,
                option_type,
            } => (*strike, *option_type),
        };
        if option_type.is_call() {
            (val - strike).max(0.0)
        } else {
            (strike - val).max(0.0)
        }
    }

    fn validate(&self, dim: usize) -> Result<(), PdeError> {
        let strike = match self {
            Self::Spread { strike, .. }
            | Self::MinBasket { strike, .. }
            | Self::MaxBasket { strike, .. } => *strike,
            Self::WeightedBasket {
                weights, strike, ..
            } => {
                if weights.len() != dim || weights.iter().any(|w| !w.is_finite()) {
                    return Err(PdeError::InvalidParameters(
                        "FdNdimPayoff::WeightedBasket weights length mismatch or non-finite",
                    ));
                }
                *strike
            }
        };
        if !strike.is_finite() {
            return Err(PdeError::InvalidParameters(
                "non-finite FdNdimPayoff strike",
            ));
        }
        Ok(())
    }
}

/// Problem specification for [`FdNdimBlackScholesVanillaEngine`].
#[derive(Clone, Debug)]
pub struct FdNdimBlackScholesSpec {
    pub processes: Vec<FdNdimAssetProcess>,
    /// Symmetric $N \times N$ correlation matrix.
    pub correlation: Vec<Vec<f64>>,
    pub rate: f64,
    pub expiry: f64,
    pub payoff: FdNdimPayoff,
    pub exercise: FdExerciseStyle,
}

impl FdNdimBlackScholesSpec {
    /// Construct from per-asset [`DatedEquityMarket`] curves sharing `valuation` and `maturity`.
    pub fn from_dated_markets(
        spots: &[f64],
        markets: &[DatedEquityMarket<f64>],
        correlation: Vec<Vec<f64>>,
        valuation: Date,
        maturity: Date,
        payoff: FdNdimPayoff,
        exercise: FdExerciseStyle,
    ) -> Result<Self, PdeError> {
        if spots.is_empty() || spots.len() != markets.len() || maturity < valuation {
            return Err(PdeError::InvalidParameters(
                "invalid dated multi-asset FDM inputs",
            ));
        }
        let expiry = (i64::from(maturity.days()) - i64::from(valuation.days())) as f64 / 365.0;
        let log_df_r = markets[0]
            .risk_free
            .log_discount_change(valuation, maturity)?;
        let rate = if expiry > 0.0 {
            -log_df_r / expiry
        } else {
            0.0
        };

        let mut processes = Vec::with_capacity(spots.len());
        for (idx, (&spot, m)) in spots.iter().zip(markets.iter()).enumerate() {
            let log_df_r_i = m.risk_free.log_discount_change(valuation, maturity)?;
            if idx > 0 && (log_df_r_i - log_df_r).abs() > 1e-10 {
                return Err(PdeError::InvalidParameters(
                    "all assets in FdNdimBlackScholesSpec must share the risk-free discount curve",
                ));
            }
            let log_df_q = m.carry.log_discount_change(valuation, maturity)?;
            let var = m.variance.variance_increment(valuation, maturity)?;
            let div_yield = if expiry > 0.0 {
                -log_df_q / expiry
            } else {
                0.0
            };
            let vol = if expiry > 0.0 {
                (var / expiry).sqrt()
            } else {
                0.0
            };
            processes.push(FdNdimAssetProcess {
                spot,
                div_yield,
                vol,
            });
        }
        Ok(Self {
            processes,
            correlation,
            rate,
            expiry,
            payoff,
            exercise,
        })
    }
}

/// Valuation result from [`FdNdimBlackScholesVanillaEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct FdNdimValuation {
    pub price: f64,
    /// First-order sensitivity $\partial V / \partial S_i(0)$ with respect to each asset spot.
    pub deltas: Vec<f64>,
    /// Sorted PCA covariance eigenvalues $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{N-1}$.
    pub pca_eigenvalues: Vec<f64>,
    /// Actual grid node counts used along each PCA factor axis.
    pub grid_dims: Vec<usize>,
}

/// PCA-Rotated $N$-Dimensional Black–Scholes ADI Finite-Difference Engine
/// (`FdndimBlackScholesVanillaEngine` in QuantLib `fdndimblackscholesvanillaengine.cpp`,
/// supporting $1 \le N \le 4$ underlyings).
#[derive(Clone, Debug, PartialEq)]
pub struct FdNdimBlackScholesVanillaEngine {
    /// Explicit grid counts per PCA axis, or a single `vec![x_grid]` for QuantLib eigenvalue auto-scaling.
    pub x_grids: Vec<usize>,
    pub nt: usize,
    pub damping_steps: usize,
    pub scheme: AdiScheme,
}

impl Default for FdNdimBlackScholesVanillaEngine {
    fn default() -> Self {
        Self {
            x_grids: vec![31],
            nt: 50,
            damping_steps: 0,
            scheme: AdiScheme::Douglas,
        }
    }
}

impl FdNdimBlackScholesVanillaEngine {
    pub const MAX_SUPPORTED_DIM: usize = 4;

    /// Construct with uniform auto-scaling base size `x_grid` (`x_i = max(4, x_grid * (lambda_i / lambda_0)^0.1)`).
    pub fn with_auto_grid(
        x_grid: usize,
        nt: usize,
        damping_steps: usize,
        scheme: AdiScheme,
    ) -> Self {
        Self {
            x_grids: vec![x_grid],
            nt,
            damping_steps,
            scheme,
        }
    }

    /// Construct with explicit grid sizes per PCA dimension.
    pub fn with_grids(
        x_grids: Vec<usize>,
        nt: usize,
        damping_steps: usize,
        scheme: AdiScheme,
    ) -> Self {
        Self {
            x_grids,
            nt,
            damping_steps,
            scheme,
        }
    }

    /// Price a European, Bermudan, or American multi-asset option in PCA Wiener coordinates.
    pub fn price(&self, spec: &FdNdimBlackScholesSpec) -> Result<FdNdimValuation, PdeError> {
        let d = spec.processes.len();
        if d == 0 || d > Self::MAX_SUPPORTED_DIM {
            return Err(PdeError::InvalidParameters(
                "FdNdimBlackScholesVanillaEngine supports 1..=4 underlyings",
            ));
        }
        if self.x_grids.len() != 1 && self.x_grids.len() != d {
            return Err(PdeError::InvalidGrid);
        }
        if self.nt < 1 || self.x_grids.iter().any(|&g| g < 4) {
            return Err(PdeError::InvalidGrid);
        }
        if !spec.rate.is_finite() || !spec.expiry.is_finite() || spec.expiry < 0.0 {
            return Err(PdeError::InvalidParameters(
                "invalid rate or expiry in FdNdimBlackScholesSpec",
            ));
        }
        for p in &spec.processes {
            if ![p.spot, p.div_yield, p.vol].iter().all(|v| v.is_finite())
                || p.spot <= 0.0
                || p.vol < 0.0
            {
                return Err(PdeError::InvalidParameters(
                    "invalid asset process in FdNdimBlackScholesSpec",
                ));
            }
        }
        if spec.correlation.len() != d || spec.correlation.iter().any(|row| row.len() != d) {
            return Err(PdeError::InvalidParameters(
                "correlation matrix dimension mismatch",
            ));
        }
        for i in 0..d {
            if (spec.correlation[i][i] - 1.0).abs() > 1e-10 {
                return Err(PdeError::NonPsdCorrelation);
            }
            for j in i + 1..d {
                let rij = spec.correlation[i][j];
                if !rij.is_finite()
                    || rij.abs() > 1.0 + 1e-12
                    || (rij - spec.correlation[j][i]).abs() > 1e-10
                {
                    return Err(PdeError::NonPsdCorrelation);
                }
            }
        }
        let mut corr_flat = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                corr_flat[i * d + j] = spec.correlation[i][j];
            }
        }
        let _ = jacobi_eigen_descending(&corr_flat, d)?;

        spec.payoff.validate(d)?;
        if let FdExerciseStyle::Bermudan(dates) = &spec.exercise
            && dates.iter().any(|dt| !dt.is_finite() || *dt < 0.0)
        {
            return Err(PdeError::InvalidParameters(
                "invalid Bermudan exercise dates",
            ));
        }

        let spots: Vec<f64> = spec.processes.iter().map(|p| p.spot).collect();
        if spec.expiry == 0.0 {
            return Ok(FdNdimValuation {
                price: spec.payoff.eval(&spots),
                deltas: vec![0.0; d],
                pca_eigenvalues: vec![0.0; d],
                grid_dims: vec![1; d],
            });
        }

        // Covariance matrix C_{ij} = vol_i * vol_j * rho_{ij} and symmetric Jacobi Schur decomposition.
        let mut cov = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] =
                    spec.processes[i].vol * spec.processes[j].vol * spec.correlation[i][j];
            }
        }
        let (lambdas, q_mat) = jacobi_eigen_descending(&cov, d)?;

        // Build 1D PCA quantile meshers matching `fdndimblackscholesvanillaengine.cpp` lines 149-166.
        let sqrt_t = spec.expiry.sqrt();
        let eps = 1e-4;
        let l0 = lambdas[0].max(1e-30);
        let mut grids = Vec::with_capacity(d);
        let mut grid_dims = Vec::with_capacity(d);
        for i in 0..d {
            if lambdas[i] <= 1e-16 {
                // Zero-variance PCA factor does not diffuse; keep single node at x_i = 0.
                grids.push(SinhGrid1D {
                    nodes: vec![0.0],
                    first_minus: vec![0.0],
                    first_zero: vec![0.0],
                    first_plus: vec![0.0],
                    second_minus: vec![0.0],
                    second_zero: vec![0.0],
                    second_plus: vec![0.0],
                });
                grid_dims.push(1);
                continue;
            }
            let n_grid = if self.x_grids.len() > 1 {
                self.x_grids[i]
            } else {
                ((self.x_grids[0] as f64 * (lambdas[i] / l0).powf(0.1)) as usize).max(4)
            };
            let step = (1.0 - 2.0 * eps) / (n_grid - 1) as f64;
            let scale = 1.3 * lambdas[i].sqrt() * sqrt_t;
            let xs: Vec<f64> = (0..n_grid)
                .map(|j| scale * inv_norm_cdf_f64(eps + j as f64 * step))
                .collect();
            grids.push(build_grid_from_nodes(xs));
            grid_dims.push(n_grid);
        }

        // Row-major layout: index = (((i_0 * dim_1 + i_1) * dim_2 + ...) * dim_{d-1} + i_{d-1}).
        let mut strides = vec![1usize; d];
        for axis in (0..d - 1).rev() {
            strides[axis] = strides[axis + 1] * grid_dims[axis + 1];
        }
        let total_size = strides[0] * grid_dims[0];

        let log_s0: Vec<f64> = spots.iter().map(|&s| s.ln()).collect();
        let vols2: Vec<f64> = spec.processes.iter().map(|p| p.vol * p.vol).collect();
        let divs_q: Vec<f64> = spec.processes.iter().map(|p| p.div_yield).collect();

        let eval_payoff_grid = |log_s_base: &[f64], t: f64, out: &mut [f64]| {
            let mut s_buf = [0.0_f64; Self::MAX_SUPPORTED_DIM];
            let mut x_buf = [0.0_f64; Self::MAX_SUPPORTED_DIM];
            let mut drifts = [0.0_f64; Self::MAX_SUPPORTED_DIM];
            for m in 0..d {
                drifts[m] = log_s_base[m] + (spec.rate - divs_q[m] - 0.5 * vols2[m]) * t;
            }
            for (flat, out_val) in out.iter_mut().enumerate().take(total_size) {
                let mut rem = flat;
                for axis in 0..d {
                    let c = rem / strides[axis];
                    rem %= strides[axis];
                    x_buf[axis] = grids[axis].nodes[c];
                }
                for m in 0..d {
                    let mut qx = 0.0;
                    for axis in 0..d {
                        qx += q_mat[m * d + axis] * x_buf[axis];
                    }
                    s_buf[m] = (drifts[m] + qx).exp();
                }
                *out_val = spec.payoff.eval(&s_buf[..d]);
            }
        };

        let is_european = matches!(spec.exercise, FdExerciseStyle::European);
        // Build 1D pure Wiener operators `0.5 * lambda_axis * d^2/dx_axis^2 - r_part * I`
        // (matching `FdmWienerOp` in `fdmwienerop.cpp`: free linear boundaries have d^2/dx^2 = 0).
        let active_axes: usize = grid_dims.iter().filter(|&&n| n > 1).count();
        let r_per_axis = if is_european || active_axes == 0 {
            0.0
        } else {
            spec.rate / active_axes as f64
        };

        let mut ops: Vec<Option<TridiagOp1D<f64>>> = Vec::with_capacity(d);
        for axis in 0..d {
            let n = grid_dims[axis];
            if n <= 1 {
                ops.push(None);
                continue;
            }
            let mut op = TridiagOp1D::new(n);
            let half_l = 0.5 * lambdas[axis];
            op.diag[0] = -r_per_axis;
            for i in 1..n - 1 {
                op.lower[i] = half_l * grids[axis].second_minus[i];
                op.diag[i] = half_l * grids[axis].second_zero[i] - r_per_axis;
                op.upper[i] = half_l * grids[axis].second_plus[i];
            }
            op.diag[n - 1] = -r_per_axis;
            ops.push(Some(op));
        }

        let mandatory: &[f64] = match &spec.exercise {
            FdExerciseStyle::Bermudan(ds) => ds.as_slice(),
            _ => &[],
        };
        let steps = build_aligned_time_steps(spec.expiry, self.nt, mandatory, self.damping_steps);
        let time_tol = 1e-10 * spec.expiry.max(1.0);

        let max_axis_n = grid_dims.iter().copied().max().unwrap_or(1);

        let apply_axis = |axis: usize,
                          state: &[f64],
                          out: &mut [f64],
                          line_in_b: &mut [f64],
                          line_out_b: &mut [f64]| {
            let Some(op) = &ops[axis] else {
                out.fill(0.0);
                return;
            };
            let n = grid_dims[axis];
            let stride = strides[axis];
            let block = stride * n;
            let outer_blocks = total_size / block;
            for b in 0..outer_blocks {
                let base_b = b * block;
                for inner in 0..stride {
                    let start = base_b + inner;
                    for i in 0..n {
                        line_in_b[i] = state[start + i * stride];
                    }
                    op.apply_into(&line_in_b[..n], &mut line_out_b[..n]);
                    for i in 0..n {
                        out[start + i * stride] = line_out_b[i];
                    }
                }
            }
        };

        let solve_axis = |axis: usize,
                          rhs_arr: &[f64],
                          s: f64,
                          out: &mut [f64],
                          line_in_b: &mut [f64],
                          line_out_b: &mut [f64],
                          line_c_b: &mut [f64]| {
            let Some(op) = &ops[axis] else {
                out.copy_from_slice(rhs_arr);
                return;
            };
            let n = grid_dims[axis];
            let stride = strides[axis];
            let block = stride * n;
            let outer_blocks = total_size / block;
            for b in 0..outer_blocks {
                let base_b = b * block;
                for inner in 0..stride {
                    let start = base_b + inner;
                    for i in 0..n {
                        line_in_b[i] = rhs_arr[start + i * stride];
                    }
                    op.solve_implicit(
                        &line_in_b[..n],
                        s,
                        false,
                        &mut line_out_b[..n],
                        &mut line_c_b[..n],
                    );
                    for i in 0..n {
                        out[start + i * stride] = line_out_b[i];
                    }
                }
            }
        };

        // Scratch buffers for N-dim ADI directional applications and Thomas sweeps.
        let mut line_in = vec![0.0; max_axis_n];
        let mut line_out = vec![0.0; max_axis_n];
        let mut line_c = vec![0.0; max_axis_n];
        let mut u = vec![0.0; total_size];
        let mut a_dirs: Vec<Vec<f64>> = (0..d).map(|_| vec![0.0; total_size]).collect();
        let mut a_dirs_2: Vec<Vec<f64>> = (0..d).map(|_| vec![0.0; total_size]).collect();
        let mut y0 = vec![0.0; total_size];
        let mut y_cur = vec![0.0; total_size];
        let mut y_next = vec![0.0; total_size];
        let mut z_cur = vec![0.0; total_size];
        let mut rhs_buf = vec![0.0; total_size];
        let mut obs_buf = if is_european {
            Vec::new()
        } else {
            vec![0.0; total_size]
        };

        let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;

        let mut run_for_log_s0 = |log_s_base: &[f64], with_grads: bool| -> (f64, Vec<f64>) {
            eval_payoff_grid(log_s_base, spec.expiry, &mut u);

            for &(t_from, t_to, is_damp) in &steps {
                let h = t_from - t_to;
                let theta = if is_damp {
                    1.0
                } else if matches!(self.scheme, AdiScheme::HundsdorferVerwer) {
                    hv_theta
                } else {
                    0.5
                };

                if active_axes == 0 && !is_european {
                    let df_step = (-spec.rate * h).exp();
                    for v in &mut u {
                        *v *= df_step;
                    }
                } else if active_axes > 0 {
                    y0.copy_from_slice(&u);
                    for (axis, a_dir) in a_dirs.iter_mut().enumerate().take(d) {
                        apply_axis(axis, &u, a_dir, &mut line_in, &mut line_out);
                        for k in 0..total_size {
                            y0[k] += h * a_dir[k];
                        }
                    }

                    y_cur.copy_from_slice(&y0);
                    for axis in 0..d {
                        if ops[axis].is_none() {
                            continue;
                        }
                        for k in 0..total_size {
                            rhs_buf[k] = y_cur[k] - theta * h * a_dirs[axis][k];
                        }
                        solve_axis(
                            axis,
                            &rhs_buf,
                            theta * h,
                            &mut y_next,
                            &mut line_in,
                            &mut line_out,
                            &mut line_c,
                        );
                        std::mem::swap(&mut y_cur, &mut y_next);
                    }

                    if !is_damp && matches!(self.scheme, AdiScheme::HundsdorferVerwer) {
                        z_cur.copy_from_slice(&y0);
                        for axis in 0..d {
                            apply_axis(
                                axis,
                                &y_cur,
                                &mut a_dirs_2[axis],
                                &mut line_in,
                                &mut line_out,
                            );
                            for k in 0..total_size {
                                z_cur[k] += 0.5 * h * (a_dirs_2[axis][k] - a_dirs[axis][k]);
                            }
                        }
                        for axis in 0..d {
                            if ops[axis].is_none() {
                                continue;
                            }
                            for k in 0..total_size {
                                rhs_buf[k] = z_cur[k] - theta * h * a_dirs_2[axis][k];
                            }
                            solve_axis(
                                axis,
                                &rhs_buf,
                                theta * h,
                                &mut y_next,
                                &mut line_in,
                                &mut line_out,
                                &mut line_c,
                            );
                            std::mem::swap(&mut z_cur, &mut y_next);
                        }
                        u.copy_from_slice(&z_cur);
                    } else {
                        u.copy_from_slice(&y_cur);
                    }
                }

                if !is_european {
                    let ex_active = match &spec.exercise {
                        FdExerciseStyle::European => false,
                        FdExerciseStyle::American => true,
                        FdExerciseStyle::Bermudan(ds) => {
                            ds.iter().any(|&dt| (dt - t_to).abs() <= time_tol)
                        }
                    };
                    if ex_active {
                        eval_payoff_grid(log_s_base, t_to, &mut obs_buf);
                        for k in 0..total_size {
                            u[k] = u[k].max(obs_buf[k]);
                        }
                    }
                }
            }

            if is_european {
                let df = (-spec.rate * spec.expiry).exp();
                for v in &mut u {
                    *v *= df;
                }
            }

            let (mut pv, grads) = if with_grads {
                interpolate_ndim_at_origin(&grids, &grid_dims, &u)
            } else {
                (
                    interpolate_ndim_value_at_origin(&grids, &grid_dims, &u),
                    Vec::new(),
                )
            };
            if matches!(spec.exercise, FdExerciseStyle::American) {
                let mut cur_spots = [0.0_f64; Self::MAX_SUPPORTED_DIM];
                for m in 0..d {
                    cur_spots[m] = log_s_base[m].exp();
                }
                pv = pv.max(spec.payoff.eval(&cur_spots[..d]));
            }
            (pv, grads)
        };

        let (price, mut grad_x) = run_for_log_s0(&log_s0, true);

        // For degenerate zero-eigenvalue PCA axes (`grid_dims[axis] == 1`), recover exact
        // directional derivative `dV/dx_axis(0)` via two shifted active-subspace solves
        // `log_s0[m] ± h_x * Q_{m, axis}` while keeping `grid_dims[axis] == 1`.
        let h_x = 1e-4;
        let mut shifted_plus = [0.0_f64; Self::MAX_SUPPORTED_DIM];
        let mut shifted_minus = [0.0_f64; Self::MAX_SUPPORTED_DIM];
        for axis in 0..d {
            if grid_dims[axis] == 1 {
                for m in 0..d {
                    let q_ma = q_mat[m * d + axis];
                    shifted_plus[m] = log_s0[m] + h_x * q_ma;
                    shifted_minus[m] = log_s0[m] - h_x * q_ma;
                }
                let (v_plus, _) = run_for_log_s0(&shifted_plus[..d], false);
                let (v_minus, _) = run_for_log_s0(&shifted_minus[..d], false);
                grad_x[axis] = (v_plus - v_minus) / (2.0 * h_x);
            }
        }

        // Component deltas via orthogonal PCA map: dV/dS_m = (1 / S_m) * sum_{k=0}^{d-1} Q_{mk} * dV/dx_k(0).
        let mut deltas = vec![0.0; d];
        for m in 0..d {
            let mut d_log_s = 0.0;
            for axis in 0..d {
                d_log_s += q_mat[m * d + axis] * grad_x[axis];
            }
            deltas[m] = d_log_s / spots[m];
        }

        Ok(FdNdimValuation {
            price,
            deltas,
            pca_eigenvalues: lambdas,
            grid_dims,
        })
    }
}

fn interpolate_ndim_value_at_origin(grids: &[SinhGrid1D], dims: &[usize], slice: &[f64]) -> f64 {
    let n0 = dims[0];
    if dims.len() == 1 {
        if n0 == 1 {
            return slice[0];
        }
        return MonotoneCubicSpline::new(&grids[0].nodes, slice).eval(0.0);
    }
    let sub_size: usize = dims[1..].iter().product();
    let mut vals = Vec::with_capacity(n0);
    for i in 0..n0 {
        vals.push(interpolate_ndim_value_at_origin(
            &grids[1..],
            &dims[1..],
            &slice[i * sub_size..(i + 1) * sub_size],
        ));
    }
    if n0 == 1 {
        vals[0]
    } else {
        MonotoneCubicSpline::new(&grids[0].nodes, &vals).eval(0.0)
    }
}

/// Tensor-product monotone cubic spline interpolation at $x = (0, \dots, 0)$, returning
/// `(u(0), [du/dx_0(0), ..., du/dx_{d-1}(0)])`.
fn interpolate_ndim_at_origin(grids: &[SinhGrid1D], dims: &[usize], u: &[f64]) -> (f64, Vec<f64>) {
    let d = dims.len();
    // Successively contract the last dimension at 0.0 to get u(0) and last-axis derivative,
    // and permute/contract along each axis for its exact partial derivative at origin.
    fn eval_recursive(grids: &[SinhGrid1D], dims: &[usize], slice: &[f64]) -> (f64, f64) {
        let n0 = dims[0];
        if dims.len() == 1 {
            if n0 == 1 {
                return (slice[0], 0.0);
            }
            let sp = MonotoneCubicSpline::new(&grids[0].nodes, slice);
            let (v, dv, _) = sp.jet(0.0);
            return (v, dv);
        }
        let sub_size: usize = dims[1..].iter().product();
        let mut vals = Vec::with_capacity(n0);
        for i in 0..n0 {
            let (v_i, _) = eval_recursive(
                &grids[1..],
                &dims[1..],
                &slice[i * sub_size..(i + 1) * sub_size],
            );
            vals.push(v_i);
        }
        if n0 == 1 {
            return (vals[0], 0.0);
        }
        let sp = MonotoneCubicSpline::new(&grids[0].nodes, &vals);
        let (v, dv, _) = sp.jet(0.0);
        (v, dv)
    }

    let (price, dx0) = eval_recursive(grids, dims, u);
    let mut grads = vec![0.0; d];
    grads[0] = dx0;

    let mut strides = vec![1usize; d];
    for a in (0..d - 1).rev() {
        strides[a] = strides[a + 1] * dims[a + 1];
    }

    // For axis > 0, contract all other axes at 0.0 for each node of `axis`, then differentiate 1D spline at 0.0.
    for target_axis in 1..d {
        let nt = dims[target_axis];
        if nt <= 1 {
            continue;
        }
        let mut other_grids = Vec::with_capacity(d - 1);
        let mut other_dims = Vec::with_capacity(d - 1);
        let mut other_strides = Vec::with_capacity(d - 1);
        for a in 0..d {
            if a != target_axis {
                other_grids.push(grids[a].clone());
                other_dims.push(dims[a]);
                other_strides.push(strides[a]);
            }
        }
        let other_total: usize = other_dims.iter().product();
        let mut other_row_strides = vec![1usize; d - 1];
        for a in (0..other_dims.len().saturating_sub(1)).rev() {
            other_row_strides[a] = other_row_strides[a + 1] * other_dims[a + 1];
        }
        let mut fiber = vec![0.0; other_total];
        let mut axis_vals = Vec::with_capacity(nt);
        for it in 0..nt {
            let base = it * strides[target_axis];
            for (flat_o, fib_val) in fiber.iter_mut().enumerate().take(other_total) {
                let mut rem = flat_o;
                let mut idx_u = base;
                for a in 0..other_dims.len() {
                    let c = rem / other_row_strides[a];
                    rem %= other_row_strides[a];
                    idx_u += c * other_strides[a];
                }
                *fib_val = u[idx_u];
            }
            let (v_it, _) = eval_recursive(&other_grids, &other_dims, &fiber);
            axis_vals.push(v_it);
        }
        let sp = MonotoneCubicSpline::new(&grids[target_axis].nodes, &axis_vals);
        grads[target_axis] = sp.jet(0.0).1;
    }

    (price, grads)
}

/// Cyclic Jacobi symmetric eigensolver for $d \le 4$, sorting eigenvalues descending
/// $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{d-1} \ge 0$ and returning `(lambdas, Q_row_major)`.
fn jacobi_eigen_descending(cov: &[f64], d: usize) -> Result<(Vec<f64>, Vec<f64>), PdeError> {
    let mut a = cov.to_vec();
    let mut q = vec![0.0; d * d];
    for i in 0..d {
        q[i * d + i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..d {
            for r in p + 1..d {
                max_off = max_off.max(a[p * d + r].abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..d {
            for r in p + 1..d {
                let apq = a[p * d + r];
                if apq.abs() <= 1e-16 {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[r * d + r];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[r * d + r] = aqq + t * apq;
                a[p * d + r] = 0.0;
                a[r * d + p] = 0.0;

                for k in 0..d {
                    if k != p && k != r {
                        let akp = a[k * d + p];
                        let akr = a[k * d + r];
                        a[k * d + p] = c * akp - s * akr;
                        a[p * d + k] = a[k * d + p];
                        a[k * d + r] = s * akp + c * akr;
                        a[r * d + k] = a[k * d + r];
                    }
                }
                for k in 0..d {
                    let qkp = q[k * d + p];
                    let qkr = q[k * d + r];
                    q[k * d + p] = c * qkp - s * qkr;
                    q[k * d + r] = s * qkp + c * qkr;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| a[j * d + j].total_cmp(&a[i * d + i]));

    let mut lambdas = Vec::with_capacity(d);
    let mut q_sorted = vec![0.0; d * d];
    for (new_col, &old_col) in order.iter().enumerate() {
        let raw_ev = a[old_col * d + old_col];
        if raw_ev < -1e-10 {
            return Err(PdeError::NonPsdCorrelation);
        }
        lambdas.push(raw_ev.max(0.0));
        // Deterministic sign convention on eigenvectors: first significant component >= 0.
        let mut sign = 1.0;
        for row in 0..d {
            let v = q[row * d + old_col];
            if v.abs() > 1e-12 {
                if v < 0.0 {
                    sign = -1.0;
                }
                break;
            }
        }
        for row in 0..d {
            q_sorted[row * d + new_col] = sign * q[row * d + old_col];
        }
    }

    Ok((lambdas, q_sorted))
}
