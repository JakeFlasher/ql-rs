//! 1D and 2D Finite-Difference Model Engines matching QuantLib `2bcbddf`:
//! - `price_fd_cev_vanilla` (`FdCEVVanillaEngine` + `analytic_cev_vanilla`),
//! - `price_fd_cir_vanilla` (`FdCIRVanillaEngine`),
//! - `price_fd_sabr_vanilla` (`FdSabrVanillaEngine`),
//! - `price_fd_bates_vanilla` (`FdBatesVanillaEngine` PIDE),
//! - `price_fd_2d_black_scholes` (`Fd2dBlackScholesVanillaEngine` + Stulz/Margrabe helpers),
//! - `price_fd_black_scholes_shout` (`FdBlackScholesShoutEngine`).

use crate::fokker_planck_and_slv::{
    AdiStep2D, AdiWorkspace2D, CevRnd, RiskNeutralDensity, SquareRootCirRnd, TrBdf2Stepper,
    TridiagOp1D, cir_backward,
};
use crate::{AdiScheme, PdeError, SinhGrid1D, checked_grid_size};
use ql_math::{bivariate_normal_cdf, inv_norm_cdf_f64, probabilist_gauss_hermite};
use ql_models::{BatesParams, HestonParams};
use ql_vol::{black_scholes_price, black76_price};

/// Early-exercise style shared across 1D and 2D finite-difference engines.
#[derive(Clone, Debug, PartialEq)]
pub enum FdExerciseStyle {
    European,
    /// Sorted or unsorted exercise times in [0, T].
    Bermudan(Vec<f64>),
    American,
}

impl FdExerciseStyle {
    pub(crate) fn bermudan_dates(&self) -> &[f64] {
        match self {
            Self::Bermudan(dates) => dates,
            _ => &[],
        }
    }

    pub(crate) fn is_active(&self, t: f64) -> bool {
        matches!(self, Self::American) || self.bermudan_dates().contains(&t)
    }

    fn time_steps(&self, expiry: f64, nt: usize, damping_steps: usize) -> Vec<(f64, f64, bool)> {
        build_aligned_time_steps(expiry, nt, self.bermudan_dates(), damping_steps)
    }
}

/// Time-stepping scheme for 1D PDE engines (`FdCEV`, `FdShout`, Večer Asian).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fd1dScheme {
    /// Bank et al. (1985) L-stable 2nd-order Trapezoidal + BDF2 ($\alpha = 2 - \sqrt{2}$).
    #[default]
    TrBdf2,
    /// Crank–Nicolson ($\theta = 0.5$) preceded by `rannacher_steps` Backward Euler half-step pairs.
    CrankNicolsonRannacher { rannacher_steps: usize },
}

/// Option price and spatial/calendar Greeks extracted from the PDE solution grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdValuation {
    pub price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub theta: f64,
}

impl FdValuation {
    pub(crate) fn intrinsic(spot: f64, strike: f64, is_call: bool) -> Self {
        let sign = if is_call { 1. } else { -1. };
        let price = (sign * (spot - strike)).max(0.);
        Self {
            price,
            delta: if price > 0. { sign } else { 0. },
            gamma: 0.,
            theta: 0.,
        }
    }
}

pub(crate) fn build_aligned_time_steps(
    expiry: f64,
    nt: usize,
    mandatory_times: &[f64],
    damping_steps: usize,
) -> Vec<(f64, f64, bool)> {
    // Keep every distinct contractual time. Snap only nearby uniform grid
    // nodes, so a fixing, dividend or exercise always applies exactly once.
    let nt = nt.max(1);
    let mut knots = Vec::with_capacity(nt + mandatory_times.len() + 1);
    let dt = expiry / nt as f64;
    knots.extend((0..nt).map(|i| i as f64 * dt));
    knots.push(expiry);
    for &t in mandatory_times {
        if t > 0. && t < expiry {
            let i = (t / expiry * nt as f64).round() as usize;
            if i > 0 && i < nt && (knots[i] - t).abs() <= 1e-12 * expiry {
                knots[i] = t;
            }
            knots.push(t);
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup();

    let intervals = knots.len() - 1;
    let mut backward = Vec::with_capacity(intervals + damping_steps.min(intervals));
    for (i, pair) in knots.windows(2).rev().enumerate() {
        let (lo, hi) = (pair[0], pair[1]);
        let damp = i < damping_steps;
        let mid = lo.midpoint(hi);
        if damp && lo < mid && mid < hi {
            backward.push((hi, mid, true));
            backward.push((mid, lo, true));
        } else {
            backward.push((hi, lo, damp));
        }
    }
    backward
}

pub(crate) fn validate_exercise(exercise: &FdExerciseStyle, expiry: f64) -> Result<(), PdeError> {
    if exercise
        .bermudan_dates()
        .iter()
        .any(|d| !(0.0..=expiry).contains(d))
    {
        return Err(PdeError::InvalidParameters(
            "invalid Bermudan exercise dates",
        ));
    }
    Ok(())
}

pub(crate) fn build_spot_cell_averaged_payoff(
    spot_nodes: &[f64],
    strike: f64,
    is_call: bool,
) -> (Vec<f64>, Vec<f64>) {
    let cp = if is_call { 1. } else { -1. };
    let intrinsic: Vec<_> = spot_nodes
        .iter()
        .map(|s| (cp * (s - strike)).max(0.))
        .collect();
    let mut payoff = intrinsic.clone();
    for (i, cell) in spot_nodes.windows(3).enumerate() {
        let s = cell[1];
        let h = (s - cell[0]).min(cell[2] - s);
        let gap = cp * (s - strike);
        // Only a cell straddling the strike differs from its center.
        if gap.abs() < 0.5 * h {
            let w = gap + 0.5 * h;
            payoff[i + 1] = 0.5 * w * (w / h);
        }
    }
    (payoff, intrinsic)
}

pub(crate) fn cell_avg_log(xm: f64, x: f64, xp: f64, k: f64, is_call: bool) -> f64 {
    if k <= 0. {
        return if is_call { x.exp() } else { 0. };
    }
    let lo = xm.midpoint(x);
    let hi = x.midpoint(xp);
    let strike = k.ln();
    let (a, h, sign) = if is_call {
        let a = lo.max(strike);
        (a, hi - a, 1.)
    } else {
        let a = hi.min(strike);
        (a, a - lo, -1.)
    };
    if h <= 0. {
        return 0.;
    }
    // Integrate exp(x)-K as the starting gap and the exponential
    // remainder. Directly subtracting primitives loses a narrow cell.
    let gap = if a == strike {
        0.
    } else {
        sign * (a.exp() - k)
    };
    let remainder = a.exp() * h * ql_math::ou_moments::decay_moment2(-sign * h);
    (gap + remainder) * (h / (hi - lo))
}

pub(crate) fn build_log_spot_cell_averaged_payoff(
    x_nodes: &[f64],
    spot_nodes: &[f64],
    strike: f64,
    is_call: bool,
    n_second: usize,
) -> (Vec<f64>, Vec<f64>) {
    let nx = x_nodes.len();
    let mut u = vec![0.0; nx * n_second];
    let mut intrinsic = vec![0.0; nx];
    for i in 0..nx {
        let s = spot_nodes[i];
        intrinsic[i] = if is_call {
            (s - strike).max(0.0)
        } else {
            (strike - s).max(0.0)
        };
        let pay = if i == 0 || i == nx - 1 {
            intrinsic[i]
        } else {
            cell_avg_log(x_nodes[i - 1], x_nodes[i], x_nodes[i + 1], strike, is_call)
        };
        u[i * n_second..(i + 1) * n_second].fill(pay);
    }
    (u, intrinsic)
}

#[inline]
fn damp_steps_1d(scheme: Fd1dScheme) -> usize {
    match scheme {
        Fd1dScheme::TrBdf2 => 1,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => rannacher_steps,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rollback_1d_tridiag(
    u: &mut Vec<f64>,
    op: &TridiagOp1D<f64>,
    steps: &[(f64, f64, bool)],
    expiry: f64,
    scheme: Fd1dScheme,
    dirichlet_bc: Option<&dyn Fn(f64) -> (f64, f64)>,
    mut post_step: impl FnMut(f64, &mut [f64]),
) -> Result<(Vec<f64>, f64), PdeError> {
    let nx = u.len();
    let trbdf2 = TrBdf2Stepper::default();
    let mut lu = vec![0.0; nx];
    let mut rhs = vec![0.0; nx];
    let mut next_u = vec![0.0; nx];
    let mut c_scratch = vec![0.0; nx];
    let mut prev_u = u.clone();
    let mut last_dt = 1.0;

    for &(t_from, t_to, is_damp) in steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(u);
        let tau_to = expiry - t_to;

        if is_damp {
            if let Some(bc) = dirichlet_bc {
                let (b_lo, b_hi) = bc(tau_to);
                rhs.copy_from_slice(u);
                rhs[0] = b_lo;
                rhs[nx - 1] = b_hi;
                op.solve_implicit(&rhs, h, false, &mut next_u, &mut c_scratch);
                next_u[0] = b_lo;
                next_u[nx - 1] = b_hi;
            } else {
                op.solve_implicit(u, h, false, &mut next_u, &mut c_scratch);
            }
            std::mem::swap(u, &mut next_u);
        } else {
            match scheme {
                Fd1dScheme::TrBdf2 => {
                    if let Some(bc) = dirichlet_bc {
                        let tau_from = expiry - t_from;
                        trbdf2.step_1d_with(u, tau_from, h, |tau_sub, op_sub| {
                            op_sub.lower.copy_from_slice(&op.lower);
                            op_sub.diag.copy_from_slice(&op.diag);
                            op_sub.upper.copy_from_slice(&op.upper);
                            op_sub.forcing.fill(0.0);
                            let (b_lo, b_hi) = bc(tau_sub);
                            // Dirichlet boundary rows via interior coupling moved to forcing.
                            let l1 = op_sub.lower[1];
                            let un2 = op_sub.upper[nx - 2];
                            op_sub.lower[1] = 0.0;
                            op_sub.upper[nx - 2] = 0.0;
                            op_sub.forcing[1] = l1 * b_lo;
                            op_sub.forcing[nx - 2] = un2 * b_hi;
                        })?;
                        let (b_lo, b_hi) = bc(tau_to);
                        u[0] = b_lo;
                        u[nx - 1] = b_hi;
                    } else {
                        trbdf2.step_1d(u, h, op)?;
                    }
                }
                Fd1dScheme::CrankNicolsonRannacher { .. } => {
                    if let Some(bc) = dirichlet_bc {
                        let (b_lo_from, b_hi_from) = bc(expiry - t_from);
                        u[0] = b_lo_from;
                        u[nx - 1] = b_hi_from;
                    }
                    op.apply_into(u, &mut lu);
                    for i in 0..nx {
                        rhs[i] = u[i] + 0.5 * h * lu[i];
                    }
                    if let Some(bc) = dirichlet_bc {
                        let (b_lo, b_hi) = bc(tau_to);
                        rhs[0] = b_lo;
                        rhs[nx - 1] = b_hi;
                        op.solve_implicit(&rhs, 0.5 * h, false, &mut next_u, &mut c_scratch);
                        next_u[0] = b_lo;
                        next_u[nx - 1] = b_hi;
                    } else {
                        op.solve_implicit(&rhs, 0.5 * h, false, &mut next_u, &mut c_scratch);
                    }
                    std::mem::swap(u, &mut next_u);
                }
            }
        }

        post_step(t_to, u);
    }

    Ok((prev_u, last_dt))
}

pub(crate) fn lagrange_1d_jet(nodes: &[f64], values: &[f64], x: f64) -> (f64, f64, f64) {
    let n = nodes.len();
    let j = nodes.partition_point(|&nd| nd < x).clamp(1, n - 2);
    // Newton form avoids products of two spacings and a cash amount.
    let hm = nodes[j] - nodes[j - 1];
    let hp = nodes[j + 1] - nodes[j];
    let left = (values[j] - values[j - 1]) / hm;
    let right = (values[j + 1] - values[j]) / hp;
    let q = (right - left) / (hm + hp);
    let slope = q.mul_add(hm, left);
    let h = x - nodes[j];
    (
        h.mul_add(q.mul_add(h, slope), values[j]),
        q.mul_add(2. * h, slope),
        2. * q,
    )
}

pub(crate) fn lagrange_2d_x_jet(
    x_nodes: &[f64],
    y_nodes: &[f64],
    u: &[f64],
    x: f64,
    y: f64,
) -> (f64, f64, f64) {
    let ny = y_nodes.len();
    let nx = x_nodes.len();
    let ix = x_nodes.partition_point(|&nd| nd < x).clamp(1, nx - 2);
    let slice_at_i = |ii: usize| -> f64 {
        let row = &u[ii * ny..(ii + 1) * ny];
        if ny == 1 {
            return row[0];
        }
        if ny == 2 {
            let w = ((y - y_nodes[0]) / (y_nodes[1] - y_nodes[0])).clamp(0.0, 1.0);
            return (1.0 - w) * row[0] + w * row[1];
        }
        lagrange_1d_jet(y_nodes, row, y).0
    };
    let sub_x = [x_nodes[ix - 1], x_nodes[ix], x_nodes[ix + 1]];
    let sub_v = [slice_at_i(ix - 1), slice_at_i(ix), slice_at_i(ix + 1)];
    lagrange_1d_jet(&sub_x, &sub_v, x)
}

// -----------------------------------------------------------------------------
// 1. CEV Analytical & 1D Finite-Difference Engine (`FdCEVVanillaEngine`)
// -----------------------------------------------------------------------------

/// Exact analytical European option price under forward CEV $dF_t = \alpha F_t^\beta dW_t$
/// discounted at continuous rate $r$ (`AnalyticCEVEngine` in QuantLib `analyticcevengine.cpp`).
pub fn analytic_cev_vanilla(
    f0: f64,
    strike: f64,
    alpha: f64,
    beta: f64,
    rate: f64,
    expiry: f64,
    is_call: bool,
) -> Result<f64, PdeError> {
    if ![f0, strike, alpha, beta, rate, expiry]
        .iter()
        .all(|v| v.is_finite())
        || f0 <= 0.0
        || strike <= 0.0
        || alpha <= 0.0
        || expiry < 0.0
    {
        return Err(PdeError::InvalidParameters("invalid CEV analytical inputs"));
    }
    // Match the minimal forward expectation for beta > 1, including
    // the same normalization and Black limit as the model library.
    let value = ql_models::price_cev_forward_ql(
        &ql_models::AnalyticCevParams::new(alpha, beta),
        f0,
        strike,
        expiry,
        (-rate * expiry).exp(),
        is_call,
    );
    if !value.is_finite() {
        return Err(PdeError::SolverFailed("non-finite analytical CEV value"));
    }
    Ok(value.max(0.))
}

/// Specification for 1D CEV finite-difference vanilla option pricing (`FdCEVVanillaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdCevVanillaSpec {
    pub f0: f64,
    pub strike: f64,
    pub alpha: f64,
    pub beta: f64,
    pub rate: f64,
    /// Proportional drift rate $\mu_F$ in $dF_t = \mu_F F_t dt + \alpha F_t^\beta dW_t$
    /// (`0.0` for forward CEV matching QuantLib `FdCEVVanillaEngine`; `rate - div` for spot CEV).
    pub carry_rate: f64,
    pub expiry: f64,
    pub is_call: bool,
    pub exercise: FdExerciseStyle,
    pub scheme: Fd1dScheme,
    pub nx: usize,
    pub nt: usize,
}

impl Default for FdCevVanillaSpec {
    fn default() -> Self {
        Self {
            f0: 100.0,
            strike: 100.0,
            alpha: 0.25,
            beta: 0.5,
            rate: 0.05,
            carry_rate: 0.0,
            expiry: 1.0,
            is_call: true,
            exercise: FdExerciseStyle::European,
            scheme: Fd1dScheme::TrBdf2,
            nx: 301,
            nt: 100,
        }
    }
}

/// Price a European, Bermudan, or American vanilla option under CEV (`FdCEVVanillaEngine`).
pub fn price_fd_cev_vanilla(spec: &FdCevVanillaSpec) -> Result<FdValuation, PdeError> {
    if ![
        spec.f0,
        spec.strike,
        spec.alpha,
        spec.beta,
        spec.rate,
        spec.carry_rate,
        spec.expiry,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spec.f0 <= 0.0
        || spec.strike <= 0.0
        || spec.alpha <= 0.0
        || spec.expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid FdCevVanillaSpec inputs",
        ));
    }
    if spec.nx < 15 || spec.nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(spec.nt, spec.nx, 1)?;
    validate_exercise(&spec.exercise, spec.expiry)?;
    if spec.expiry == 0.0 {
        return Ok(FdValuation::intrinsic(spec.f0, spec.strike, spec.is_call));
    }

    // Y(t)=F(t) exp(carry*(T-t)) is driftless. Divide by the initial
    // forward, discount separately and change time by the integrated
    // volatility multiplier. The CEV operator is then autonomous.
    let t = spec.expiry;
    let carry = spec.carry_rate;
    let growth = carry * t;
    let unit = spec.f0 * growth.exp();
    let strike = spec.strike / unit;
    let beta = spec.beta;
    let power = 2. * (1. - beta) * carry;
    let clock = |a: f64| a * ql_math::ou_moments::decay_ratio(-power * a);
    let horizon = clock(t);
    let local = spec.alpha * unit.powf(beta - 1.);
    let sd = if local.is_normal() {
        local * horizon.sqrt()
    } else {
        (spec.alpha.ln() + (beta - 1.) * unit.ln() + 0.5 * horizon.ln()).exp()
    };
    if [unit, strike, horizon, sd]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err(PdeError::SolverFailed("unrepresentable CEV units"));
    }

    // Work in signed distances from strike so the payoff kink and its
    // cell widths remain representable at short expiry.
    let scale = sd.min(1.);
    let z0 = ql_math::scaled_math::forward_gap(spec.f0, spec.strike, growth, unit) / unit / scale;
    let short = sd < 0.015 && beta.abs() < 5. && z0.abs() < 8.;
    let (low, high) = if short {
        ((z0.min(0.) - 8.).max(-strike / scale), z0.max(0.) + 8.)
    } else {
        let q = CevRnd::new(1., sd, beta)?.invcdf(1. - 1e-6, 1.);
        let high = (1.25 * q).max(2.5 * strike.max(1.)).max(1. + 6. * sd);
        (-strike / scale, (high - strike) / scale)
    };
    let width = (0.08 * strike.max(1.)).min(sd) / scale;
    let grid = SinhGrid1D::new(spec.nx, low, high, 0., width);
    let nodes = &grid.nodes;
    let nx = nodes.len();
    let mut op = TridiagOp1D::new(nx);
    for i in 1..nx - 1 {
        let y = nodes[i].mul_add(scale, strike);
        let vol = (sd / scale) * y.powf(beta);
        let variance = 0.5 * vol * vol;
        op.lower[i] = variance * grid.second_minus[i];
        op.upper[i] = variance * grid.second_plus[i];
        op.diag[i] = -op.lower[i] - op.upper[i];
        if !(y > 0. && op.diag[i].is_finite() && op.diag[i] <= 0.) {
            return Err(PdeError::InvalidGrid);
        }
    }
    let (mut u, intrinsic) = build_spot_cell_averaged_payoff(nodes, 0., spec.is_call);
    let calendar = spec
        .exercise
        .time_steps(t, spec.nt, damp_steps_1d(spec.scheme));
    let time = |a: f64| (power * (t - a)).exp() * (clock(a) / horizon);
    let steps = calendar
        .iter()
        .map(|&(a, b, damp)| (time(a), time(b), damp))
        .collect::<Vec<_>>();
    let sign = if spec.is_call { 1. } else { -1. };
    let exercise = |a: f64, z: f64| {
        let shifted = z - strike * ((carry * a).exp_m1() / scale);
        ((spec.rate - carry) * a).exp() * (sign * shifted).max(0.)
    };
    let model = ql_models::AnalyticCevParams::new(sd, beta);
    let bc = |tau: f64| {
        let mut lo = intrinsic[0];
        let mut hi = if short || tau <= 0. {
            intrinsic[nx - 1]
        } else {
            // The analytic boundary includes loss of the stock moment
            // above beta one, also when the underlying carries income.
            ql_models::price_cev_forward_ql(
                &model,
                high.mul_add(scale, strike),
                strike,
                tau,
                1.,
                spec.is_call,
            ) / scale
        };
        let mut stop = |a| {
            lo = lo.max(exercise(a, low));
            hi = hi.max(exercise(a, high));
        };
        match &spec.exercise {
            FdExerciseStyle::European => {}
            FdExerciseStyle::American => {
                let a = if power == 0. {
                    t * tau
                } else {
                    (power * horizon * tau).ln_1p() / power
                };
                stop(a.clamp(0., t));
            }
            FdExerciseStyle::Bermudan(dates) => {
                for &d in dates {
                    if d <= t && clock(t - d) <= horizon * tau {
                        stop(t - d);
                    }
                }
            }
        }
        (lo, hi)
    };
    // Use the original calendar knots for exercise. A clock
    // round-trip would not preserve exact Bermudan date membership.
    let mut next = calendar.iter();
    rollback_1d_tridiag(
        &mut u,
        &op,
        &steps,
        1.,
        spec.scheme,
        Some(&bc),
        |_, values| {
            if let Some(&(_, date, _)) = next.next()
                && spec.exercise.is_active(date)
            {
                for (p, &z) in values.iter_mut().zip(nodes) {
                    *p = p.max(exercise(t - date, z));
                }
            }
        },
    )?;
    let (value, first, second) = lagrange_1d_jet(nodes, &u, z0);
    let pv_unit = unit * (-spec.rate * t).exp();
    let delta_factor = ((carry - spec.rate) * t).exp();
    let price = pv_unit * (value * scale);
    let delta = delta_factor * first;
    let gamma = delta_factor * second / scale / spec.f0;
    if spec.exercise.is_active(0.) {
        let now = FdValuation::intrinsic(spec.f0, spec.strike, spec.is_call);
        if now.price > 0. && price <= now.price * (1. + 32. * f64::EPSILON) {
            return Ok(now);
        }
    }
    // Calendar theta holds F fixed. After one time step it can lie far
    // outside the grid in forward units, so use the local PDE instead.
    let sigma = (sd / horizon.sqrt()) * ((1. - beta) * growth).exp();
    let theta =
        spec.rate * price - spec.f0 * (carry * delta + 0.5 * sigma * (sigma * (spec.f0 * gamma)));
    if ![price, delta, gamma, theta].iter().all(|v| v.is_finite()) {
        return Err(PdeError::SolverFailed("non-finite CEV valuation"));
    }
    Ok(FdValuation {
        price,
        delta,
        gamma,
        theta,
    })
}

// -----------------------------------------------------------------------------
// 2. Correlated Equity + CIR Short-Rate 2D ADI Engine (`FdCIRVanillaEngine`)
// -----------------------------------------------------------------------------

// Use the forward as numeraire-adjusted state. In z=(F/F0-1)/scale
// the spot grid is centered at zero at every tenor, including short ones.
pub(crate) fn forward_axis(n: usize, sd: f64) -> Result<(SinhGrid1D, f64), PdeError> {
    let scale = sd.min(1.);
    let width = sd * (6. + 0.5 * sd);
    let lo = (-(-width).exp_m1() / scale).asinh();
    let hi = (width.exp_m1() / scale).asinh();
    if !(lo > 0. && hi.is_finite() && hi > 0.) {
        return Err(PdeError::InvalidGrid);
    }
    let left = (((n - 1) as f64 * lo / (lo + hi)).round() as usize).clamp(1, n - 2);
    let right = n - 1 - left;
    let nodes = (0..n)
        .map(|i| {
            let step = if i < left {
                lo / left as f64
            } else {
                hi / right as f64
            };
            ((i as f64 - left as f64) * step).sinh()
        })
        .collect();
    Ok((SinhGrid1D::from_nodes(nodes), scale))
}

pub(crate) fn diffusion_op(g: &SinhGrid1D, vol: &[f64]) -> TridiagOp1D {
    let mut op = TridiagOp1D::new(g.nodes.len());
    for i in 1..op.len() - 1 {
        let half = 0.5 * vol[i] * vol[i];
        op.lower[i] = half * g.second_minus[i];
        op.upper[i] = half * g.second_plus[i];
        op.diag[i] = -op.lower[i] - op.upper[i];
    }
    op
}

pub(crate) fn adi_theta(scheme: AdiScheme) -> f64 {
    match scheme {
        AdiScheme::Douglas | AdiScheme::CraigSneyd => 0.5,
        AdiScheme::ModifiedCraigSneyd => 1. / 3.,
        AdiScheme::HundsdorferVerwer => crate::adi::hundsdorfer_verwer_theta(),
    }
}

// Common backward generator with separable spot volatility. Column j
// has variance vol_x(i)^2 * variance(j) and covariance vol_x(i)*cross(j).
struct ForwardAdi<'a> {
    x: &'a SinhGrid1D,
    y: &'a SinhGrid1D,
    op_x: TridiagOp1D,
    op_y: TridiagOp1D,
    vol_x: Vec<f64>,
    variance: Vec<f64>,
    cross: Vec<f64>,
    column: Vec<f64>,
    solution: Vec<f64>,
    scratch: Vec<f64>,
}

impl<'a> ForwardAdi<'a> {
    fn new(x: &'a SinhGrid1D, y: &'a SinhGrid1D, vol_x: Vec<f64>) -> Self {
        let nx = x.nodes.len();
        let ny = y.nodes.len();
        Self {
            x,
            y,
            op_x: diffusion_op(x, &vol_x),
            op_y: TridiagOp1D::new(ny),
            vol_x,
            variance: vec![0.; ny],
            cross: vec![0.; ny],
            column: vec![0.; nx],
            solution: vec![0.; nx],
            scratch: vec![0.; nx.max(ny)],
        }
    }

    fn apply(&self, u: &[f64], mixed: &mut [f64], a1: &mut [f64], a2: &mut [f64]) {
        let ny = self.y.nodes.len();
        let nx = self.x.nodes.len();
        a1.fill(0.);
        mixed.fill(0.);
        for (row, out) in u.chunks_exact(ny).zip(a2.chunks_exact_mut(ny)) {
            self.op_y.apply_into(row, out);
        }
        for i in 1..nx - 1 {
            let dx = |id: usize| {
                self.x.first_minus[i] * (u[id - ny] - u[id])
                    + self.x.first_plus[i] * (u[id + ny] - u[id])
            };
            for j in 0..ny {
                let id = i * ny + j;
                a1[id] = self.variance[j]
                    * (self.op_x.lower[i] * (u[id - ny] - u[id])
                        + self.op_x.upper[i] * (u[id + ny] - u[id]));
                if j > 0 && j + 1 < ny && self.cross[j] != 0. {
                    let center = dx(id);
                    let dxy = self.y.first_minus[j] * (dx(id - 1) - center)
                        + self.y.first_plus[j] * (dx(id + 1) - center);
                    mixed[id] = self.vol_x[i] * self.cross[j] * dxy;
                }
            }
        }
    }

    fn sweep_x(&mut self, rhs: &[f64], out: &mut [f64], s: f64) {
        let ny = self.y.nodes.len();
        for j in 0..ny {
            for (p, row) in self.column.iter_mut().zip(rhs.chunks_exact(ny)) {
                *p = row[j];
            }
            self.op_x.solve_implicit(
                &self.column,
                s * self.variance[j],
                false,
                &mut self.solution,
                &mut self.scratch,
            );
            for (row, &p) in out.chunks_exact_mut(ny).zip(&self.solution) {
                row[j] = p;
            }
        }
    }

    fn sweep_y(&mut self, rhs: &[f64], out: &mut [f64], s: f64) {
        let ny = self.y.nodes.len();
        for (row, sol) in rhs.chunks_exact(ny).zip(out.chunks_exact_mut(ny)) {
            self.op_y
                .solve_implicit(row, s, false, sol, &mut self.scratch);
        }
    }

    fn advance(&mut self, adi: &mut AdiWorkspace2D<f64>, u: &mut [f64], step: AdiStep2D) {
        adi.step_in_place(
            u,
            step,
            self,
            |op, _, u, a, b, c| op.apply(u, a, b, c),
            Self::sweep_x,
            Self::sweep_y,
        );
    }
}

pub(crate) fn finite_valuation(v: FdValuation) -> Result<FdValuation, PdeError> {
    if [v.price, v.delta, v.gamma, v.theta]
        .iter()
        .all(|x| x.is_finite())
    {
        Ok(v)
    } else {
        Err(PdeError::SolverFailed("non-finite FD valuation"))
    }
}

/// Specification for 2D Black–Scholes equity + Cox–Ingersoll–Ross short-rate FDM pricing (`FdCIRVanillaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdCirVanillaSpec {
    pub spot: f64,
    pub strike: f64,
    pub sigma_s: f64,
    pub div: f64,
    pub r0: f64,
    pub kappa_r: f64,
    pub theta_r: f64,
    pub sigma_r: f64,
    pub rho: f64,
    pub expiry: f64,
    pub is_call: bool,
    pub exercise: FdExerciseStyle,
    pub scheme: AdiScheme,
    pub nx: usize,
    pub nr: usize,
    pub nt: usize,
    pub rannacher_steps: usize,
}

impl Default for FdCirVanillaSpec {
    fn default() -> Self {
        Self {
            spot: 100.0,
            strike: 100.0,
            sigma_s: 0.20,
            div: 0.0,
            r0: 0.05,
            kappa_r: 1.0,
            theta_r: 0.05,
            sigma_r: 0.05,
            rho: 0.0,
            expiry: 1.0,
            is_call: false,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::HundsdorferVerwer,
            nx: 101,
            nr: 41,
            nt: 60,
            rannacher_steps: 2,
        }
    }
}

/// Price a European, Bermudan, or American option under correlated Black–Scholes + CIR short rate.
pub fn price_fd_cir_vanilla(spec: &FdCirVanillaSpec) -> Result<FdValuation, PdeError> {
    if ![
        spec.spot,
        spec.strike,
        spec.sigma_s,
        spec.div,
        spec.r0,
        spec.kappa_r,
        spec.theta_r,
        spec.sigma_r,
        spec.rho,
        spec.expiry,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spec.spot <= 0.0
        || spec.strike <= 0.0
        || spec.sigma_s <= 0.0
        || spec.r0 < 0.0
        || spec.kappa_r <= 0.0
        || spec.theta_r <= 0.0
        || spec.sigma_r < 0.0
        || spec.rho.abs() > 1.0
        || spec.expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid FdCirVanillaSpec inputs",
        ));
    }
    if spec.nx < 11 || spec.nr < 5 || spec.nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(spec.nt, spec.nx, spec.nr)?;
    validate_exercise(&spec.exercise, spec.expiry)?;
    if spec.expiry == 0.0 {
        return Ok(FdValuation::intrinsic(spec.spot, spec.strike, spec.is_call));
    }

    // Work under the T-forward measure with F=S exp(-q tau)/P(t,T).
    // If P has diffusion -B sigma_r sqrt(r), the same term with the
    // opposite sign enters F and changes the drift of the rate.
    let t = spec.expiry;
    let rates =
        ql_models::CirShortRateParams::new(spec.r0, spec.kappa_r, spec.theta_r, spec.sigma_r);
    let zcb = rates.discount_factor(t);
    let dividend = (-spec.div * t).exp();
    let f0 = spec.spot * dividend / zcb;
    if !(f0.is_finite() && f0 > 0.) {
        return Err(PdeError::SolverFailed("unrepresentable CIR forward"));
    }
    let load = |tau| rates.b_factor(0., tau);
    let bond_vol = load(t) * spec.sigma_r * spec.r0.max(spec.theta_r).sqrt();
    let sd = spec.sigma_s.hypot(bond_vol / 3_f64.sqrt()) * t.sqrt();
    let (xg, scale) = forward_axis(spec.nx, sd)?;
    let rg = if spec.sigma_r == 0. {
        SinhGrid1D::from_nodes(vec![spec.r0])
    } else {
        let rnd = SquareRootCirRnd::new(spec.r0, spec.kappa_r, spec.theta_r, spec.sigma_r)?;
        let upper = (rnd.invcdf(1. - 1e-6, t) * 1.25).max(2. * spec.r0.max(spec.theta_r));
        if !upper.is_finite() {
            return Err(PdeError::InvalidGrid);
        }
        // Resolve sqrt(r) at an accessible rate boundary.
        let a = spec.r0.max(spec.theta_r);
        let width = (upper / a).asinh();
        let nodes = (0..spec.nr)
            .map(|j| {
                let x = j as f64 / (spec.nr - 1) as f64;
                a * (width * x * x).sinh()
            })
            .collect();
        SinhGrid1D::from_nodes(nodes)
    };
    let nr = rg.nodes.len();
    let n2 = nr * spec.nx;
    let gap =
        ql_math::scaled_math::forward_gap(spec.spot, spec.strike, -spec.div * t - zcb.ln(), f0)
            / f0;
    let (terminal, _) = build_spot_cell_averaged_payoff(&xg.nodes, -gap / scale, spec.is_call);
    let mut u = vec![0.; n2];
    for (&p, row) in terminal.iter().zip(u.chunks_exact_mut(nr)) {
        row.fill(p);
    }
    let mut op = ForwardAdi::new(&xg, &rg, xg.nodes.iter().map(|z| 1. / scale + z).collect());
    let mut adi = AdiWorkspace2D::new(n2);
    let sign = if spec.is_call { 1. } else { -1. };
    let mut previous = 0.;
    let mut last_dt = 0.;
    let at = |u: &[f64]| lagrange_2d_x_jet(&xg.nodes, &rg.nodes, u, 0., spec.r0);
    for (from, to, is_damp) in spec.exercise.time_steps(t, spec.nt, spec.rannacher_steps) {
        let h = from - to;
        if to == 0. {
            previous = at(&u).0;
            last_dt = h;
        }
        let b = load(t - from.midpoint(to));
        let k = spec.kappa_r + spec.sigma_r * spec.sigma_r * b;
        op.op_y = cir_backward(
            &rg.nodes,
            k,
            spec.theta_r * (spec.kappa_r / k),
            spec.sigma_r,
            0.,
        );
        let independent = spec.sigma_s * spec.sigma_s * (1. - spec.rho) * (1. + spec.rho);
        for (j, &r) in rg.nodes.iter().enumerate() {
            let sr = spec.sigma_r * r.sqrt();
            let shared = spec.rho * spec.sigma_s + b * sr;
            op.variance[j] = independent + shared * shared;
            op.cross[j] = sr * shared;
        }
        op.advance(
            &mut adi,
            &mut u,
            AdiStep2D {
                h,
                scheme: spec.scheme,
                is_damp,
                hv_theta: adi_theta(spec.scheme),
            },
        );
        if spec.exercise.is_active(to) {
            let tau = t - to;
            let (a, b) = rates.zcb_affine_coeffs(0., tau);
            let stock = (spec.div * tau).exp();
            for (j, &r) in rg.nodes.iter().enumerate() {
                let r = if nr == 1 {
                    spec.theta_r + (r - spec.theta_r) * (-spec.kappa_r * to).exp()
                } else {
                    r
                };
                let strike = spec.strike / f0 / a * (b * r).exp();
                let offset = (stock - strike) / scale;
                for (i, &z) in xg.nodes.iter().enumerate() {
                    let id = i * nr + j;
                    u[id] = u[id].max(sign * (stock * z + offset));
                }
            }
        }
    }
    let (value, first, second) = at(&u);
    let price = spec.spot * dividend * (scale * value);
    let delta = dividend * first;
    let gamma = dividend * second / scale / spec.spot;
    let b = load(t);
    let db = 1. - spec.kappa_r * b - 0.5 * (spec.sigma_r * b).powi(2);
    let forward_rate = spec.kappa_r * spec.theta_r * b + spec.r0 * db;
    let theta = forward_rate * price
        + (spec.div - forward_rate) * spec.spot * delta
        + spec.spot * dividend * scale * ((previous - value) / last_dt);
    finite_valuation(FdValuation {
        price,
        delta,
        gamma,
        theta,
    })
}

// -----------------------------------------------------------------------------
// 3. SABR 2D ADI Finite-Difference Engine (`FdSabrVanillaEngine`)
// -----------------------------------------------------------------------------

/// Specification for 2D SABR finite-difference vanilla option pricing (`FdSabrVanillaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdSabrVanillaSpec {
    pub f0: f64,
    pub strike: f64,
    pub alpha: f64,
    pub beta: f64,
    pub nu: f64,
    pub rho: f64,
    pub rate: f64,
    pub expiry: f64,
    pub is_call: bool,
    pub exercise: FdExerciseStyle,
    pub scheme: AdiScheme,
    pub nf: usize,
    pub na: usize,
    pub nt: usize,
    pub rannacher_steps: usize,
}

impl Default for FdSabrVanillaSpec {
    fn default() -> Self {
        Self {
            f0: 100.0,
            strike: 100.0,
            alpha: 0.35,
            beta: 0.5,
            nu: 0.5,
            rho: -0.3,
            rate: 0.0,
            expiry: 1.0,
            is_call: true,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::HundsdorferVerwer,
            nf: 251,
            na: 51,
            nt: 60,
            rannacher_steps: 2,
        }
    }
}

/// Price a European, Bermudan, or American vanilla option under SABR via 2D $(F, \ln \alpha)$
/// Hundsdorfer–Verwer / Craig–Sneyd ADI (`FdSabrVanillaEngine`).
pub fn price_fd_sabr_vanilla(spec: &FdSabrVanillaSpec) -> Result<FdValuation, PdeError> {
    if ![
        spec.f0,
        spec.strike,
        spec.alpha,
        spec.beta,
        spec.nu,
        spec.rho,
        spec.rate,
        spec.expiry,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spec.f0 <= 0.0
        || spec.strike <= 0.0
        || spec.alpha <= 0.0
        || spec.beta < 0.0
        || spec.beta > 1.0
        || spec.nu < 0.0
        || spec.rho.abs() >= 1.0
        || spec.expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid FdSabrVanillaSpec inputs",
        ));
    }
    if spec.nf < 15 || spec.na < 3 || spec.nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(spec.nt, spec.nf, spec.na)?;
    validate_exercise(&spec.exercise, spec.expiry)?;
    if spec.expiry == 0.0 {
        return Ok(FdValuation::intrinsic(spec.f0, spec.strike, spec.is_call));
    }

    // Scale F by the initial forward and alpha by its starting level.
    // The volatility state is log(alpha_t/alpha_0).
    let t = spec.expiry;
    let vol = spec.alpha / spec.f0.powf(1. - spec.beta);
    let sd = vol * t.sqrt();
    let scale = sd.min(1.);
    let nu = spec.nu * t.sqrt();
    let strike = spec.strike / spec.f0;
    let z0 = (spec.f0 - spec.strike) / spec.f0 / scale;
    let eps = 1e-4;
    let envelope = sd * (nu * inv_norm_cdf_f64(0.75)).exp();
    if [strike, envelope, sd]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err(PdeError::SolverFailed("unrepresentable SABR units"));
    }

    let (low, high) = if envelope < 0.015 && z0.abs() < 8. {
        ((z0.min(0.) - 8.).max(-strike / scale), z0.max(0.) + 8.)
    } else {
        // The unconditional upper quantile can itself be the atom at
        // zero. Use a quantile of the surviving paths in that case.
        let rnd = CevRnd::new(1., envelope, spec.beta)?;
        let mass = rnd.mass_at_zero(1.);
        let prob = if mass < 1. - eps {
            1. - eps
        } else {
            (1. - eps * (1. - mass)).min(1_f64.next_down())
        };
        let upper = (1.5 * rnd.invcdf(prob, 1.))
            .max(3. * strike.max(1.))
            .max(1. + 6. * envelope);
        let lower = (rnd.invcdf(eps, 1.) / 1.5).min(0.25 * strike.min(1.));
        ((lower - strike) / scale, (upper - strike) / scale)
    };
    let width = (0.04 * strike.max(1.)).min(sd) / scale;
    let fg = SinhGrid1D::new(spec.nf, low, high, 0., width);
    let yg = if spec.nu == 0. {
        SinhGrid1D::from_nodes(vec![0.])
    } else {
        let span = nu * inv_norm_cdf_f64(1. - eps) * 1.5;
        let drift = -0.5 * nu * nu;
        SinhGrid1D::new(
            spec.na,
            drift - span,
            (drift + span).max(nu),
            0.,
            0.15 * span,
        )
    };
    let na = yg.nodes.len();
    let n2 = spec.nf * na;
    let mut op = ForwardAdi::new(
        &fg,
        &yg,
        fg.nodes
            .iter()
            .map(|z| (vol / scale) * z.mul_add(scale, strike).max(0.).powf(spec.beta))
            .collect(),
    );
    // Log-volatility has drift -nu^2/2. Freeze the lower, outflow
    // boundary and retain inward drift at the upper boundary.
    let half = 0.5 * spec.nu * spec.nu;
    for (j, &y) in yg.nodes.iter().enumerate() {
        let a = y.exp();
        op.variance[j] = a * a;
        op.cross[j] = spec.rho * spec.nu * a;
        if j > 0 && j + 1 < na {
            op.op_y.lower[j] = half * (yg.second_minus[j] - yg.first_minus[j]);
            op.op_y.upper[j] = half * (yg.second_plus[j] - yg.first_plus[j]);
        } else if j > 0 {
            op.op_y.lower[j] = half / (y - yg.nodes[j - 1]);
        }
        op.op_y.diag[j] = -op.op_y.lower[j] - op.op_y.upper[j];
    }
    let (payoff, intrinsic) = build_spot_cell_averaged_payoff(&fg.nodes, 0., spec.is_call);
    let mut u = vec![0.; n2];
    for (&pay, row) in payoff.iter().zip(u.chunks_exact_mut(na)) {
        row.fill(pay);
    }
    let mut adi = AdiWorkspace2D::new(n2);
    let mut previous = 0.;
    let mut last_dt = 0.;
    let at = |u: &[f64]| lagrange_2d_x_jet(&fg.nodes, &yg.nodes, u, z0, 0.);
    for (from, to, is_damp) in spec.exercise.time_steps(t, spec.nt, spec.rannacher_steps) {
        let h = from - to;
        if to == 0. {
            previous = at(&u).0;
            last_dt = h;
        }
        op.advance(
            &mut adi,
            &mut u,
            AdiStep2D {
                h,
                scheme: spec.scheme,
                is_damp,
                hv_theta: adi_theta(spec.scheme),
            },
        );
        if spec.exercise.is_active(to) {
            let acc = (spec.rate * (t - to)).exp();
            for (&pay, row) in intrinsic.iter().zip(u.chunks_exact_mut(na)) {
                for p in row {
                    *p = p.max(acc * pay);
                }
            }
        }
    }
    let (value, first, second) = at(&u);
    let discount = (-spec.rate * t).exp();
    let price = spec.f0 * discount * (scale * value);
    let delta = discount * first;
    let gamma = discount * second / scale / spec.f0;
    let theta = spec.rate * price + spec.f0 * discount * scale * ((previous - value) / last_dt);
    finite_valuation(FdValuation {
        price,
        delta,
        gamma,
        theta,
    })
}

// -----------------------------------------------------------------------------
// 4. Bates 2D PIDE Engine (`FdBatesVanillaEngine` — Heston ADI + Merton Jump Integral)
// -----------------------------------------------------------------------------

pub(crate) fn mean_variance(hp: &HestonParams<f64>, start: f64, h: f64) -> f64 {
    if hp.v0 == hp.theta || hp.kappa == 0. {
        return hp.v0;
    }
    let v0 = hp.v0 * (-hp.kappa * start).exp() - hp.theta * (-hp.kappa * start).exp_m1();
    let (w0, w1) = ql_math::ou_moments::mean_reverting_weights(hp.kappa * h);
    w0 * v0 + w1 * hp.theta
}

pub(crate) fn heston_variance_grid(
    hp: &HestonParams<f64>,
    t: f64,
    nv: usize,
) -> Result<SinhGrid1D, PdeError> {
    let absorbed = hp.v0 == 0. && (hp.kappa == 0. || hp.theta == 0.);
    let vg = if absorbed || hp.sigma_v == 0. {
        SinhGrid1D::from_nodes(vec![hp.v0])
    } else {
        let v = hp.v0.max(hp.theta);
        let upper = if hp.theta > 0. && hp.kappa > 0. {
            let rnd = SquareRootCirRnd::new(hp.v0, hp.kappa, hp.theta, hp.sigma_v)?;
            (rnd.invcdf(1. - 1e-6, t) * 1.25).max(3. * v)
        } else {
            3. * v + 6. * t * hp.sigma_v * hp.sigma_v
        };
        let width = (upper / v).asinh();
        SinhGrid1D::from_nodes(
            (0..nv)
                .map(|j| {
                    let z = j as f64 / (nv - 1) as f64;
                    v * (width * z * z).sinh()
                })
                .collect(),
        )
    };
    if !vg.nodes.last().is_some_and(|x| x.is_finite()) || vg.nodes.windows(2).any(|s| s[1] <= s[0])
    {
        return Err(PdeError::InvalidGrid);
    }
    Ok(vg)
}

/// Specification for 2D Bates PIDE vanilla option pricing (`FdBatesVanillaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdBatesVanillaSpec {
    pub spot: f64,
    pub strike: f64,
    pub rate: f64,
    pub div: f64,
    pub params: BatesParams<f64>,
    pub expiry: f64,
    pub is_call: bool,
    pub exercise: FdExerciseStyle,
    pub scheme: AdiScheme,
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub rannacher_steps: usize,
    pub gh_order: usize,
    /// Fixed-point PIDE iterations per step coupling the Merton jump integral implicitly.
    pub pide_iters: usize,
}

impl Default for FdBatesVanillaSpec {
    fn default() -> Self {
        Self {
            spot: 100.0,
            strike: 100.0,
            rate: 0.05,
            div: 0.0,
            params: BatesParams {
                heston: ql_models::HestonParams {
                    v0: 0.04,
                    kappa: 1.5,
                    theta: 0.04,
                    sigma_v: 0.3,
                    rho: -0.7,
                },
                lambda: 0.5,
                mu_j: -0.10,
                sigma_j: 0.15,
            },
            expiry: 1.0,
            is_call: true,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::ModifiedCraigSneyd,
            nx: 121,
            nv: 41,
            nt: 60,
            rannacher_steps: 2,
            gh_order: 24,
            pide_iters: 2,
        }
    }
}

/// Price a European, Bermudan, or American option under Bates (Heston + Merton lognormal jumps)
/// via 2D ADI + Gauss–Hermite PIDE fixed-point iteration (`FdBatesVanillaEngine`).
/// At zero absorbing variance the European limit conditions on the jump
/// count so that the no-jump atom retains its intrinsic value and Greeks.
pub fn price_fd_bates_vanilla(spec: &FdBatesVanillaSpec) -> Result<FdValuation, PdeError> {
    let hp = &spec.params.heston;
    if ![
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div,
        spec.expiry,
        hp.v0,
        hp.kappa,
        hp.theta,
        hp.sigma_v,
        hp.rho,
        spec.params.lambda,
        spec.params.mu_j,
        spec.params.sigma_j,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spec.spot <= 0.0
        || spec.strike <= 0.0
        || spec.expiry < 0.0
        || hp.v0 < 0.0
        || hp.kappa < 0.0
        || hp.theta < 0.0
        || hp.sigma_v < 0.0
        || hp.rho.abs() > 1.0
        || spec.params.lambda < 0.0
        || spec.params.sigma_j < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid FdBatesVanillaSpec inputs",
        ));
    }
    if spec.nx < 15 || spec.nv < 5 || spec.nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(spec.nt, spec.nx, spec.nv)?;
    validate_exercise(&spec.exercise, spec.expiry)?;
    if spec.expiry == 0.0 {
        return Ok(FdValuation::intrinsic(spec.spot, spec.strike, spec.is_call));
    }

    // Work in the no-jump forward. Conditional on the jump count the
    // stock multiplier commutes with the Heston diffusion, so a fixed-point
    // iteration only needs to update the nonlocal Merton integral.
    let p = &spec.params;
    let t = spec.expiry;
    let order = spec.gh_order.max(8);
    let count = spec.nx.checked_mul(order).ok_or(PdeError::InvalidGrid)?;
    std::alloc::Layout::array::<(usize, f64, f64)>(count).map_err(|_| PdeError::InvalidGrid)?;
    let jumps = p.lambda > 0. && (p.mu_j != 0. || p.sigma_j > 0.);
    let absorbed = hp.v0 == 0. && (hp.kappa == 0. || hp.theta == 0.);
    if absorbed && (!jumps || matches!(spec.exercise, FdExerciseStyle::European)) {
        use ql_ad::{Dual2, Real};
        let s = Dual2::<2>::variable(spec.spot, 0);
        let c = Dual2::from_value;
        let price = |date: f64| {
            let time = if date > 0. {
                Dual2::variable(date, 1)
            } else {
                c(0.)
            };
            if jumps {
                let model = BatesParams {
                    heston: ql_models::HestonParams {
                        v0: c(hp.v0),
                        kappa: c(hp.kappa),
                        theta: c(hp.theta),
                        sigma_v: c(hp.sigma_v),
                        rho: c(hp.rho),
                    },
                    lambda: c(p.lambda),
                    mu_j: c(p.mu_j),
                    sigma_j: c(p.sigma_j),
                };
                return ql_models::CosHestonEngine::default().price_bates(
                    &model,
                    s,
                    c(spec.strike),
                    c(spec.rate),
                    c(spec.div),
                    time,
                    spec.is_call,
                );
            }
            crate::adi::deterministic_vanilla(
                (s, c(spec.strike), c(spec.rate), c(spec.div), time),
                spec.is_call,
                matches!(spec.exercise, FdExerciseStyle::American),
            )
        };
        let mut v = price(t);
        for &date in spec.exercise.bermudan_dates() {
            if date < t {
                v = v.max_val(price(date));
            }
        }
        return finite_valuation(FdValuation {
            price: v.val,
            delta: v.d1[0],
            gamma: v.d2[0][0],
            theta: -v.d1[1],
        });
    }

    let (compensator, jump_variance) = if jumps {
        (
            p.lambda * (p.mu_j + 0.5 * p.sigma_j * p.sigma_j).exp_m1(),
            p.lambda * (p.mu_j * p.mu_j + p.sigma_j * p.sigma_j),
        )
    } else {
        (0., 0.)
    };
    let carry = spec.rate - spec.div - compensator;
    let f0 = spec.spot * (carry * t).exp();
    let strike = spec.strike / f0;
    if !(strike.is_finite() && strike > 0.) {
        return Err(PdeError::SolverFailed("unrepresentable Bates forward"));
    }
    let sd = ((mean_variance(hp, 0., t) + jump_variance) * t).sqrt();
    let (xg, scale) = forward_axis(spec.nx, sd)?;
    let vg = heston_variance_grid(hp, t, spec.nv)?;
    let nv = vg.nodes.len();
    let n2 = spec.nx * nv;
    let mut op = ForwardAdi::new(&xg, &vg, xg.nodes.iter().map(|z| 1. / scale + z).collect());
    op.op_y = cir_backward(&vg.nodes, hp.kappa, hp.theta, hp.sigma_v, 0.);
    for (j, &v) in vg.nodes.iter().enumerate() {
        op.variance[j] = v;
        op.cross[j] = hp.rho * hp.sigma_v * v;
    }
    let gap = ql_math::scaled_math::forward_gap(spec.spot, spec.strike, carry * t, f0) / f0 / scale;
    let sign = if spec.is_call { 1. } else { -1. };
    let exercise = |tau: f64, z: f64| {
        let shifted = gap - strike * (carry * tau).exp_m1() / scale;
        ((spec.rate - carry) * tau).exp() * (sign * (z + shifted)).max(0.)
    };
    let mut u = vec![0.; n2];
    let (payoff, intrinsic) = build_spot_cell_averaged_payoff(&xg.nodes, -gap, spec.is_call);
    let terminal = if absorbed { intrinsic } else { payoff };
    for (&pay, row) in terminal.iter().zip(u.chunks_exact_mut(nv)) {
        row.fill(pay);
    }
    let mut adi = AdiWorkspace2D::new(n2);

    // Interpolate in the stock, preserving a linear payoff. Out-of-grid
    // samples retain their true stock level for the affine wing.
    let mut table = Vec::new();
    if jumps {
        let gh = probabilist_gauss_hermite(order)
            .map_err(|_| PdeError::SolverFailed("Bates Gauss-Hermite quadrature"))?;
        table.reserve(count);
        for &x in &xg.nodes {
            for (&z, &w) in gh.nodes().iter().zip(gh.weights()) {
                let j = p.mu_j + p.sigma_j * z;
                let shifted = x * j.exp() + j.exp_m1() / scale;
                let right = xg.nodes.partition_point(|&v| v < shifted);
                if right == 0 || right == spec.nx {
                    table.push((spec.nx, shifted, w));
                } else {
                    let a = xg.nodes[right - 1];
                    let b = xg.nodes[right];
                    table.push((right - 1, (shifted - a) / (b - a), w));
                }
            }
        }
    }
    let expected_jump = |state: &[f64], out: &mut [f64], tau: f64| {
        out.fill(0.);
        let growth = (compensator * tau).exp_m1();
        for (samples, row) in table.chunks_exact(order).zip(out.chunks_exact_mut(nv)) {
            for &(i, a, w) in samples {
                if i == spec.nx {
                    let mut wing = (sign * (a + gap + growth * (a + 1. / scale))).max(0.);
                    if matches!(spec.exercise, FdExerciseStyle::American) {
                        wing = wing.max(exercise(tau, a));
                    }
                    for v in row.iter_mut() {
                        *v += w * wing;
                    }
                } else {
                    let left = &state[i * nv..(i + 1) * nv];
                    let right = &state[(i + 1) * nv..(i + 2) * nv];
                    for j in 0..nv {
                        row[j] += w * (left[j] + a * (right[j] - left[j]));
                    }
                }
            }
        }
    };
    let mut rhs = if jumps { vec![0.; n2] } else { Vec::new() };
    let mut work = rhs.clone();
    let mut previous = 0.;
    let mut last_dt = 0.;
    let at = |u: &[f64]| lagrange_2d_x_jet(&xg.nodes, &vg.nodes, u, 0., hp.v0);
    for (from, to, is_damp) in spec.exercise.time_steps(t, spec.nt, spec.rannacher_steps) {
        let h = from - to;
        if to == 0. {
            previous = at(&u).0;
            last_dt = h;
        }
        if nv == 1 {
            op.variance[0] = mean_variance(hp, to, h);
        }
        op.advance(
            &mut adi,
            &mut u,
            AdiStep2D {
                h,
                scheme: spec.scheme,
                is_damp,
                hv_theta: adi_theta(spec.scheme),
            },
        );
        if jumps {
            // CN fixed point with the diagonal jump loss implicit. Limit
            // each substep to unit expected count for a positive update.
            let intensity = p.lambda * h;
            if !intensity.is_finite() || intensity > usize::MAX as f64 {
                return Err(PdeError::InvalidGrid);
            }
            let n = (intensity.ceil() as usize).max(1);
            let a = 0.5 * intensity / n as f64;
            for k in 0..n {
                let tau = t - from + k as f64 * h / n as f64;
                expected_jump(&u, &mut work, tau);
                for i in 0..n2 {
                    rhs[i] = (1. - a) * u[i] + a * work[i];
                }
                for pass in 0..spec.pide_iters.max(1) {
                    if pass > 0 {
                        expected_jump(&u, &mut work, tau + h / n as f64);
                    }
                    let mut changed = false;
                    for i in 0..n2 {
                        let next = (rhs[i] + a * work[i]) / (1. + a);
                        changed |= next != u[i];
                        u[i] = next;
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }
        if spec.exercise.is_active(to) {
            for (&z, row) in xg.nodes.iter().zip(u.chunks_exact_mut(nv)) {
                let pay = exercise(t - to, z);
                for p in row {
                    *p = p.max(pay);
                }
            }
        }
    }
    let (value, first, second) = at(&u);
    let delta_factor = ((carry - spec.rate) * t).exp();
    let price = spec.spot * delta_factor * (scale * value);
    let delta = delta_factor * first;
    let gamma = delta_factor * second / scale / spec.spot;
    let mut theta = spec.rate * price - carry * spec.spot * delta
        + spec.spot * delta_factor * scale * ((previous - value) / last_dt);
    if hp.sigma_v == 0. {
        // The deterministic path samples v(0) on the final rollback.
        // At fixed v0, d/dT of the integrated variance is v(T).
        let change = (hp.v0 - hp.theta) * (-hp.kappa * t).exp_m1();
        theta -= 0.5 * change * (gamma * spec.spot) * spec.spot;
    }
    finite_valuation(FdValuation {
        price,
        delta,
        gamma,
        theta,
    })
}

// -----------------------------------------------------------------------------
// 5. 2-Asset Correlated Black-Scholes ADI Engine (`Fd2dBlackScholesVanillaEngine`)
//    + Exact Stulz (1982) Rainbow & Margrabe (1978) Exchange Formulas
// -----------------------------------------------------------------------------

/// Two-asset payoff families supported by [`price_fd_2d_black_scholes`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Basket2dPayoff {
    /// Weighted arithmetic basket $\max(\pm(w_1 S_1 + w_2 S_2 - K), 0)$.
    ArithmeticBasket {
        w1: f64,
        w2: f64,
        strike: f64,
        is_call: bool,
    },
    /// Spread option $\max(\pm(S_1 - S_2 - K), 0)$.
    Spread { strike: f64, is_call: bool },
    /// Best-of / max rainbow $\max(\pm(\max(S_1, S_2) - K), 0)$.
    MaxRainbow { strike: f64, is_call: bool },
    /// Worst-of / min rainbow $\max(\pm(\min(S_1, S_2) - K), 0)$.
    MinRainbow { strike: f64, is_call: bool },
    /// Margrabe exchange option $\max(a_1 S_1 - a_2 S_2, 0)$.
    Exchange { a1: f64, a2: f64 },
}

impl Basket2dPayoff {
    fn validate(&self) -> Result<(), PdeError> {
        let ok = match *self {
            Self::ArithmeticBasket { w1, w2, strike, .. } => {
                w1.is_finite() && w2.is_finite() && strike.is_finite()
            }
            Self::Spread { strike, .. } => strike.is_finite(),
            Self::MaxRainbow { strike, .. } | Self::MinRainbow { strike, .. } => {
                strike.is_finite() && strike >= 0.0
            }
            Self::Exchange { a1, a2 } => a1.is_finite() && a2.is_finite() && a1 >= 0.0 && a2 >= 0.0,
        };
        if !ok {
            return Err(PdeError::InvalidParameters("invalid Basket2dPayoff inputs"));
        }
        Ok(())
    }

    #[inline]
    pub fn eval(&self, s1: f64, s2: f64) -> f64 {
        match *self {
            Self::ArithmeticBasket {
                w1,
                w2,
                strike,
                is_call,
            } => {
                let b = w1 * s1 + w2 * s2;
                if is_call {
                    (b - strike).max(0.0)
                } else {
                    (strike - b).max(0.0)
                }
            }
            Self::Spread { strike, is_call } => {
                let sp = s1 - s2;
                if is_call {
                    (sp - strike).max(0.0)
                } else {
                    (strike - sp).max(0.0)
                }
            }
            Self::MaxRainbow { strike, is_call } => {
                let m = s1.max(s2);
                if is_call {
                    (m - strike).max(0.0)
                } else {
                    (strike - m).max(0.0)
                }
            }
            Self::MinRainbow { strike, is_call } => {
                let m = s1.min(s2);
                if is_call {
                    (m - strike).max(0.0)
                } else {
                    (strike - m).max(0.0)
                }
            }
            Self::Exchange { a1, a2 } => (a1 * s1 - a2 * s2).max(0.0),
        }
    }
}

/// Margrabe (1978) exact closed-form European exchange option $\mathbb{E}[e^{-r T}(a_1 S_1(T) - a_2 S_2(T))^+]$.
#[allow(clippy::too_many_arguments)]
pub fn analytic_margrabe_exchange(
    s1: f64,
    s2: f64,
    a1: f64,
    a2: f64,
    q1: f64,
    q2: f64,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
    expiry: f64,
) -> Result<f64, PdeError> {
    if ![s1, s2, a1, a2, q1, q2, sigma1, sigma2, rho, expiry]
        .iter()
        .all(|v| v.is_finite())
        || s1 <= 0.0
        || s2 <= 0.0
        || a1 <= 0.0
        || a2 <= 0.0
        || sigma1 < 0.0
        || sigma2 < 0.0
        || rho.abs() > 1.0
        || expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid Margrabe exchange inputs",
        ));
    }
    let (a, b) = exchange_factors(sigma1, sigma2, rho);
    // Take asset 2 as numeraire. The Black kernel also retains small
    // dividend-yield differences when both discounted levels round equal.
    let price = black_scholes_price(a1 * s1, a2 * s2, a.hypot(b), expiry, q2, q1, true);
    if !price.is_finite() {
        return Err(PdeError::SolverFailed("non-finite Margrabe price"));
    }
    Ok(price)
}

// Coefficients of log(S2/S1) in the first asset's Brownian basis.
// This avoids subtracting two almost equal variances near rho=1.
fn exchange_factors(first: f64, second: f64, rho: f64) -> (f64, f64) {
    (
        rho.mul_add(second, -first),
        second * ((1. - rho) * (1. + rho)).sqrt(),
    )
}

fn stulz_rainbow<T: ql_ad::Real>(
    (s1, q1, sigma1): (T, f64, f64),
    (s2, q2, sigma2): (T, f64, f64),
    (strike, rate, expiry, rho): (f64, f64, T, f64),
    is_call: bool,
    maximum: bool,
) -> Result<T, PdeError> {
    use ql_math::scaled_math::forward_log_ratio;
    if ![
        s1.val(),
        s2.val(),
        strike,
        rate,
        q1,
        q2,
        sigma1,
        sigma2,
        rho,
        expiry.val(),
    ]
    .iter()
    .all(|v| v.is_finite())
        || s1.val() <= 0.
        || s2.val() <= 0.
        || strike < 0.
        || sigma1 <= 0.
        || sigma2 <= 0.
        || rho.abs() > 1.
        || expiry.val() < 0.
    {
        return Err(PdeError::InvalidParameters(
            "invalid Stulz min-rainbow inputs",
        ));
    }
    let vanilla = |spot, vol, div| {
        black_scholes_price(
            spot,
            T::from_f64(strike),
            T::from_f64(vol),
            expiry,
            T::from_f64(rate),
            T::from_f64(div),
            is_call,
        )
    };
    let rel = forward_log_ratio(s1, s2, expiry * (q2 - q1));
    let (a1, b1) = exchange_factors(sigma1, sigma2, rho);
    let (a2, b2) = exchange_factors(sigma2, sigma1, rho);
    let root_t = expiry.sqrt();
    let spread = root_t * a1.hypot(b1);
    let price = if spread.val() == 0. {
        // With identical returns the ordering is deterministic.
        if (rel.val() >= 0.) == maximum {
            vanilla(s1, sigma1, q1)
        } else {
            vanilla(s2, sigma2, q2)
        }
    } else {
        let f1 = s1 * (-expiry * q1).exp();
        let f2 = s2 * (-expiry * q2).exp();
        let y1 = rel / spread + spread * 0.5;
        let y2 = -rel / spread + spread * 0.5;
        if strike == 0. {
            if !is_call {
                return Ok(T::zero());
            }
            let sign = if maximum { 1. } else { -1. };
            f1 * (y1 * sign).norm_cdf() + f2 * (y2 * sign).norm_cdf()
        } else {
            // Price the min call or the max put directly. Each requires
            // both assets to cross strike. The other payoff follows by
            // summing the two corresponding vanilla options.
            let cp = if is_call { 1. } else { -1. };
            let d = |s, q: f64, vol: f64| {
                let sd = root_t * vol;
                let x = forward_log_ratio(s, T::from_f64(strike), expiry * (rate - q)) / sd;
                ((x + sd * 0.5) * cp, (x - sd * 0.5) * cp)
            };
            let (d11, d12) = d(s1, q1, sigma1);
            let (d21, d22) = d(s2, q2, sigma2);
            let share = |d, y: T, a: f64, b: f64| {
                let w = a.hypot(b);
                let rho = T::from_f64(a / w);
                if b == 0. {
                    bivariate_normal_cdf(d, -y * cp, rho)
                } else {
                    ql_math::scaled_bivariate_normal_cdf(T::zero(), d, -y * cp, rho, b / w)
                }
            };
            let p1 = share(d11, y1, a1, b1);
            let p2 = share(d21, y2, a2, b2);
            let cash =
                (-expiry * rate).exp() * strike * bivariate_normal_cdf(d12, d22, T::from_f64(rho));
            let joint = (f1.mul_add(p1, f2 * p2) - cash) * cp;
            if maximum == is_call {
                let v1 = vanilla(s1, sigma1, q1);
                let v2 = vanilla(s2, sigma2, q2);
                v1.max_val(v2) + (v1.min_val(v2) - joint)
            } else {
                joint
            }
        }
    };
    if !price.all_lanes_finite() {
        return Err(PdeError::SolverFailed("non-finite Stulz price"));
    }
    Ok(price.max_val(T::zero()))
}

/// Stulz (1982) exact closed-form European option on $\min(S_1(T), S_2(T))$.
#[allow(clippy::too_many_arguments)]
pub fn analytic_2d_min_rainbow(
    s1: f64,
    s2: f64,
    strike: f64,
    rate: f64,
    q1: f64,
    q2: f64,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
    expiry: f64,
    is_call: bool,
) -> Result<f64, PdeError> {
    stulz_rainbow(
        (s1, q1, sigma1),
        (s2, q2, sigma2),
        (strike, rate, expiry, rho),
        is_call,
        false,
    )
}

/// Stulz (1982) exact closed-form European option on $\max(S_1(T), S_2(T))$.
#[allow(clippy::too_many_arguments)]
pub fn analytic_2d_max_rainbow(
    s1: f64,
    s2: f64,
    strike: f64,
    rate: f64,
    q1: f64,
    q2: f64,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
    expiry: f64,
    is_call: bool,
) -> Result<f64, PdeError> {
    stulz_rainbow(
        (s1, q1, sigma1),
        (s2, q2, sigma2),
        (strike, rate, expiry, rho),
        is_call,
        true,
    )
}

/// Specification for 2-asset correlated GBM finite-difference pricing (`Fd2dBlackScholesVanillaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct Fd2dBlackScholesSpec {
    pub spot1: f64,
    pub spot2: f64,
    pub q1: f64,
    pub q2: f64,
    pub sigma1: f64,
    pub sigma2: f64,
    pub rho: f64,
    pub rate: f64,
    pub expiry: f64,
    pub payoff: Basket2dPayoff,
    pub exercise: FdExerciseStyle,
    pub scheme: AdiScheme,
    pub nx1: usize,
    pub nx2: usize,
    pub nt: usize,
    pub rannacher_steps: usize,
}

impl Default for Fd2dBlackScholesSpec {
    fn default() -> Self {
        Self {
            spot1: 100.0,
            spot2: 100.0,
            q1: 0.0,
            q2: 0.0,
            sigma1: 0.20,
            sigma2: 0.20,
            rho: 0.5,
            rate: 0.05,
            expiry: 1.0,
            payoff: Basket2dPayoff::MaxRainbow {
                strike: 100.0,
                is_call: true,
            },
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::HundsdorferVerwer,
            nx1: 91,
            nx2: 91,
            nt: 60,
            rannacher_steps: 2,
        }
    }
}

fn basket_first_step(spec: &Fd2dBlackScholesSpec, x: f64, y: f64, h: f64) -> Result<f64, PdeError> {
    // Exact one-step smoothing for homogeneous and rainbow payoffs.
    // For a signed sum integrate the local Gaussian covariance.
    let linear = |x: f64, y: f64, k, call| {
        let (a, b) = exchange_factors(x * spec.sigma1, -y * spec.sigma2, spec.rho);
        ql_vol::bachelier_price(x + y, k, a.hypot(b), h, 1., call)
    };
    Ok(match spec.payoff {
        Basket2dPayoff::ArithmeticBasket {
            w1,
            w2,
            strike,
            is_call,
        } => linear(x * w1, y * w2, strike, is_call),
        Basket2dPayoff::Spread { strike, is_call } => linear(x, -y, strike, is_call),
        Basket2dPayoff::Exchange { a1, a2 } => {
            let (a, b) = exchange_factors(spec.sigma1, spec.sigma2, spec.rho);
            black76_price(x * a1, y * a2, a.hypot(b), h, 1., true)
        }
        Basket2dPayoff::MaxRainbow { strike, is_call }
        | Basket2dPayoff::MinRainbow { strike, is_call } => {
            let maximum = matches!(spec.payoff, Basket2dPayoff::MaxRainbow { .. });
            stulz_rainbow(
                (x, 0., spec.sigma1),
                (y, 0., spec.sigma2),
                (strike, 0., h, spec.rho),
                is_call,
                maximum,
            )?
        }
    })
}

fn basket_european(spec: &Fd2dBlackScholesSpec) -> Result<FdValuation, PdeError> {
    use ql_ad::{Dual2, Real};
    use ql_vol::{TwoAssetLaw, TwoAssetModel};
    let unit = spec.spot1.max(spec.spot2);
    let s1 = Dual2::<2>::variable(spec.spot1 / unit, 0);
    let s2 = Dual2::<2>::variable(spec.spot2 / unit, 0);
    let t = Dual2::<2>::variable(spec.expiry, 1);
    let c = Dual2::from_value;
    let r = spec.rate;
    let (a, b) = exchange_factors(spec.sigma1, spec.sigma2, spec.rho);
    let exchange = |w1, w2| {
        black_scholes_price(
            s1 * w1,
            s2 * w2,
            c(a.hypot(b)),
            t,
            c(spec.q2),
            c(spec.q1),
            true,
        )
    };
    let signed = |weights: [f64; 2], strike: f64, is_call| {
        let law = TwoAssetLaw {
            means: [
                s1 * (t * (r - spec.q1)).exp(),
                s2 * (t * (r - spec.q2)).exp(),
            ],
            weights: weights.map(c),
            spread: c(0.),
            expiry: 1.,
            annual_vols: [t.sqrt() * spec.sigma1, t.sqrt() * spec.sigma2],
            correlation: c(spec.rho),
            model: TwoAssetModel::ShiftedLognormal { shifts: [c(0.); 2] },
        };
        law.price(c(strike / unit), is_call, true, Default::default())
            .map(|report| report.option_rate * (-t * r).exp())
            .map_err(|_| PdeError::SolverFailed("unresolved two-asset continuation"))
    };
    let pv = match spec.payoff {
        Basket2dPayoff::Exchange { a1, a2 } => exchange(a1, a2),
        Basket2dPayoff::ArithmeticBasket {
            w1,
            w2,
            strike,
            is_call,
        } => signed([w1, w2], strike, is_call)?,
        Basket2dPayoff::Spread { strike, is_call } => signed([1., -1.], strike, is_call)?,
        Basket2dPayoff::MaxRainbow { strike, is_call }
        | Basket2dPayoff::MinRainbow { strike, is_call } => stulz_rainbow(
            (s1, spec.q1, spec.sigma1),
            (s2, spec.q2, spec.sigma2),
            (strike / unit, r, t, spec.rho),
            is_call,
            matches!(spec.payoff, Basket2dPayoff::MaxRainbow { .. }),
        )?,
    };
    finite_valuation(FdValuation {
        price: pv.val * unit,
        delta: pv.d1[0],
        gamma: pv.d2[0][0] / unit,
        theta: -pv.d1[1] * unit,
    })
}

/// Price a European, Bermudan, or American 2-asset basket, spread, rainbow, or exchange option
/// via 2D ADI (`Fd2dBlackScholesVanillaEngine`).
/// Delta and gamma differentiate a common additive bump in both spot
/// prices. Gamma is V₁₁ + 2 V₁₂ + V₂₂ in cash per squared price unit.
/// As the correlation matrix approaches rank one, the European continuation
/// blends into the one-factor or conditional Gaussian price. Early exercise
/// always uses the specified time grid and ADI scheme on both surfaces.
pub fn price_fd_2d_black_scholes(spec: &Fd2dBlackScholesSpec) -> Result<FdValuation, PdeError> {
    if ![
        spec.spot1,
        spec.spot2,
        spec.q1,
        spec.q2,
        spec.sigma1,
        spec.sigma2,
        spec.rho,
        spec.rate,
        spec.expiry,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spec.spot1 <= 0.0
        || spec.spot2 <= 0.0
        || spec.sigma1 <= 0.0
        || spec.sigma2 <= 0.0
        || spec.rho.abs() > 1.0
        || spec.expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid Fd2dBlackScholesSpec inputs",
        ));
    }
    if spec.nx1 < 11 || spec.nx2 < 11 || spec.nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    let n2 = checked_grid_size(spec.nt, spec.nx1, spec.nx2)?;
    spec.payoff.validate()?;
    validate_exercise(&spec.exercise, spec.expiry)?;
    if spec.expiry == 0. {
        let price = spec.payoff.eval(spec.spot1, spec.spot2);
        let delta = if price > 0. {
            match spec.payoff {
                Basket2dPayoff::ArithmeticBasket {
                    w1, w2, is_call, ..
                } => {
                    if is_call {
                        w1 + w2
                    } else {
                        -w1 - w2
                    }
                }
                Basket2dPayoff::Exchange { a1, a2 } => a1 - a2,
                Basket2dPayoff::Spread { .. } => 0.,
                Basket2dPayoff::MinRainbow { is_call, .. }
                | Basket2dPayoff::MaxRainbow { is_call, .. } => {
                    if is_call {
                        1.
                    } else {
                        -1.
                    }
                }
            }
        } else {
            0.
        };
        return finite_valuation(FdValuation {
            price,
            delta,
            gamma: 0.,
            theta: 0.,
        });
    }
    let t = spec.expiry;
    // A mixed stencil has fourth-derivative error O(h² / lambda²)
    // for the weak mode of variance lambda=1-|rho|. Use the standardized
    // central spacing of a six-sigma sinh grid and a C² transition.
    let spacing = (2. * 6_f64.asinh() / (spec.nx1.min(spec.nx2) - 1) as f64).min(0.1);
    let z = (2. - (1. - spec.rho.abs()) / (2. * spacing)).clamp(0., 1.);
    let weight = z * z * z * (10. + z * (-15. + 6. * z));
    let early = matches!(spec.exercise, FdExerciseStyle::American)
        || spec.exercise.bermudan_dates().iter().any(|&date| date < t);
    let control = if weight > 0. {
        let e = basket_european(spec)?;
        if weight == 1. && !early {
            return Ok(e);
        }
        Some(e)
    } else {
        None
    };
    let (x, sx) = forward_axis(spec.nx1, spec.sigma1 * t.sqrt())?;
    let (y, sy) = forward_axis(spec.nx2, spec.sigma2 * t.sqrt())?;
    let ny = y.nodes.len();
    let ix = x.nodes.partition_point(|&z| z < 0.);
    let iy = y.nodes.partition_point(|&z| z < 0.);
    let fx = spec.spot1 * ((spec.rate - spec.q1) * t).exp();
    let fy = spec.spot2 * ((spec.rate - spec.q2) * t).exp();
    let mut op = ForwardAdi::new(
        &x,
        &y,
        x.nodes
            .iter()
            .map(|z| spec.sigma1 * (1. / sx + z))
            .collect(),
    );
    let vol_y: Vec<_> = y
        .nodes
        .iter()
        .map(|z| spec.sigma2 * (1. / sy + z))
        .collect();
    op.op_y = diffusion_op(&y, &vol_y);
    op.variance.fill(1.);
    for (cov, vol) in op.cross.iter_mut().zip(vol_y) {
        *cov = spec.rho * vol;
    }
    let mut u = vec![0.; n2];
    let mut adi = AdiWorkspace2D::new(n2);
    let steps = spec.exercise.time_steps(t, spec.nt, spec.rannacher_steps);
    let warm = steps[0].2;
    for (i, &zx) in x.nodes.iter().enumerate() {
        let a = fx * zx.mul_add(sx, 1.);
        for (j, &zy) in y.nodes.iter().enumerate() {
            let b = fy * zy.mul_add(sy, 1.);
            u[i * ny + j] = if warm {
                basket_first_step(spec, a, b, t - steps[0].1)?
            } else {
                spec.payoff.eval(a, b)
            };
        }
    }

    let mut european = (early && control.is_some()).then(|| u.clone());
    let mut previous_euro = 0.;
    let mut previous = 0.;
    let mut last_dt = 0.;
    for (index, (from, to, is_damp)) in steps.into_iter().enumerate() {
        let h = from - to;
        if to == 0. {
            previous = u[ix * ny + iy];
            last_dt = h;
        }
        if index > 0 || !warm {
            let step = AdiStep2D {
                h,
                scheme: spec.scheme,
                is_damp,
                hv_theta: adi_theta(spec.scheme),
            };
            op.advance(&mut adi, &mut u, step);
            if let Some(e) = european.as_deref_mut() {
                if to == 0. {
                    previous_euro = e[ix * ny + iy];
                }
                op.advance(&mut adi, e, step);
            }
        }
        if spec.exercise.is_active(to) {
            let acc = (spec.rate * (t - to)).exp();
            let x0 = spec.spot1 * ((spec.rate - spec.q1) * to).exp();
            let y0 = spec.spot2 * ((spec.rate - spec.q2) * to).exp();
            for (i, &zx) in x.nodes.iter().enumerate() {
                let a = x0 * zx.mul_add(sx, 1.);
                for (j, &zy) in y.nodes.iter().enumerate() {
                    let b = y0 * zy.mul_add(sy, 1.);
                    let id = i * ny + j;
                    u[id] = u[id].max(acc * spec.payoff.eval(a, b));
                }
            }
        }
    }
    // Both meshes have an exact zero node. Differentiate the local
    // tensor quadratic along the common absolute bump in S1 and S2.
    let evaluate = |u: &[f64], previous: f64| {
        let row =
            [ix - 1, ix, ix + 1].map(|i| lagrange_1d_jet(&y.nodes, &u[i * ny..(i + 1) * ny], 0.));
        let xn = &x.nodes[ix - 1..=ix + 1];
        let (value, dx, dxx) = lagrange_1d_jet(xn, &row.map(|r| r.0), 0.);
        let (_, dxy, _) = lagrange_1d_jet(xn, &row.map(|r| r.1), 0.);
        let (_, dy, dyy) = row[1];
        let df = (-spec.rate * t).exp();
        let price = df * value;
        let d1 = df * dx / sx / spec.spot1;
        let d2 = df * dy / sy / spec.spot2;
        let g1 = df * dxx / sx / spec.spot1 / sx / spec.spot1;
        let g2 = df * dyy / sy / spec.spot2 / sy / spec.spot2;
        let g12 = df * dxy / sx / spec.spot1 / sy / spec.spot2;
        let theta = spec.rate * price
            + (spec.q1 - spec.rate) * spec.spot1 * d1
            + (spec.q2 - spec.rate) * spec.spot2 * d2
            + df * ((previous - value) / last_dt);
        finite_valuation(FdValuation {
            price,
            delta: d1 + d2,
            gamma: g1 + g2 + 2. * g12,
            theta,
        })
    };
    let v = evaluate(&u, previous)?;
    let Some(c) = control else {
        return Ok(v);
    };
    let e = if let Some(e) = european {
        evaluate(&e, previous_euro)?
    } else {
        v
    };
    let blend = |a: f64, b: f64, c: f64| (a - b) + (1. - weight) * b + weight * c;
    finite_valuation(FdValuation {
        price: blend(v.price, e.price, c.price),
        delta: blend(v.delta, e.delta, c.delta),
        gamma: blend(v.gamma, e.gamma, c.gamma),
        theta: blend(v.theta, e.theta, c.theta),
    })
}

// -----------------------------------------------------------------------------
// 6. Black–Scholes Shout Option 1D Coupled PDE Engine (`FdBlackScholesShoutEngine`)
// -----------------------------------------------------------------------------

/// Specification for Black–Scholes Shout option pricing (`FdBlackScholesShoutEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdShoutSpec {
    pub spot: f64,
    pub strike: f64,
    pub rate: f64,
    pub div: f64,
    pub sigma: f64,
    pub expiry: f64,
    pub is_call: bool,
    /// Shout schedule (`American` for continuous shouting on $[0, T]$, `Bermudan` for discrete shout dates).
    pub exercise: FdExerciseStyle,
    /// Optional discrete cash dividends `(time, amount)` priced under QuantLib's escrowed dividend model.
    pub cash_dividends: Vec<(f64, f64)>,
    pub scheme: Fd1dScheme,
    pub nx: usize,
    pub nt: usize,
}

impl Default for FdShoutSpec {
    fn default() -> Self {
        Self {
            spot: 100.0,
            strike: 100.0,
            rate: 0.05,
            div: 0.0,
            sigma: 0.25,
            expiry: 1.0,
            is_call: true,
            exercise: FdExerciseStyle::American,
            cash_dividends: Vec::new(),
            scheme: Fd1dScheme::TrBdf2,
            nx: 201,
            nt: 200,
        }
    }
}

/// QuantLib's escrowed *residual-ATM* shout convention: discounted signed
/// quoted-spot intrinsic plus an ATM option struck on the residual equity.
/// A scheduled shout uses the cum-dividend quote. Continuous exercise
/// can also lock immediately after the payment. Expiry settlement is ex.
/// For a terminal floor on the quoted underlying see `price_dated_equity_shout`.
pub fn price_fd_black_scholes_shout(spec: &FdShoutSpec) -> Result<FdValuation, PdeError> {
    if ![
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div,
        spec.sigma,
        spec.expiry,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spec.spot <= 0.0
        || spec.strike < 0.0
        || spec.sigma <= 0.0
        || spec.expiry < 0.0
    {
        return Err(PdeError::InvalidParameters("invalid FdShoutSpec inputs"));
    }
    if spec.nx < 15 || spec.nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(spec.nt, spec.nx, 1)?;
    validate_exercise(&spec.exercise, spec.expiry)?;

    // Escrowed dividend adjustment matching QuantLib EscrowedDividendAdjustment:
    // div_adj(t) = -sum_{t_d >= t, t_d <= T} d * exp(-(r - q)*(t_d - t)) <= 0.
    if spec
        .cash_dividends
        .iter()
        .any(|&(td, amt)| !td.is_finite() || td < 0.0 || !amt.is_finite() || amt < 0.0)
    {
        return Err(PdeError::InvalidParameters(
            "invalid FdShoutSpec cash_dividends",
        ));
    }
    let div_adj_at = |t: f64, include_eq: bool| -> f64 {
        let mut adj = 0.0;
        for &(td, amt) in &spec.cash_dividends {
            let cond = if include_eq { td >= t } else { td > t };
            if cond && td <= spec.expiry {
                adj -= amt * (-(spec.rate - spec.div) * (td - t)).exp();
            }
        }
        adj
    };

    let s0_diffused = spec.spot + div_adj_at(0.0, true);
    if s0_diffused <= 0.0 {
        return Err(PdeError::InvalidParameters(
            "spot minus escrowed dividends is non-positive",
        ));
    }

    if spec.expiry == 0.0 {
        let settlement = if spec.is_call && spec.exercise.is_active(0.) {
            spec.spot
        } else {
            s0_diffused
        };
        return Ok(FdValuation::intrinsic(
            settlement,
            spec.strike,
            spec.is_call,
        ));
    }

    let t = spec.expiry;
    let carry = spec.rate - spec.div;
    let f0 = s0_diffused * (carry * t).exp();
    if !(f0 > 0. && f0.is_finite()) {
        return Err(PdeError::SolverFailed("unrepresentable shout forward"));
    }
    let (grid, scale) = forward_axis(spec.nx, spec.sigma * t.sqrt())?;
    let vol: Vec<_> = grid
        .nodes
        .iter()
        .map(|z| spec.sigma * (1. / scale + z))
        .collect();
    let op = diffusion_op(&grid, &vol);
    let mut mandatory = spec.exercise.bermudan_dates().to_vec();
    mandatory.extend(spec.cash_dividends.iter().map(|&(td, _)| td));
    let steps = build_aligned_time_steps(t, spec.nt, &mandatory, damp_steps_1d(spec.scheme));

    // Put-call parity writes a lock as signed terminal forward intrinsic
    // plus the opposite ATM option on the residual stock. The undiscounted
    // value is affine in the forward, even with escrowed cash dividends.
    let sign = if spec.is_call { 1. } else { -1. };
    let line = |date: f64| {
        let cum = spec.exercise.is_active(date)
            && (spec.is_call || date < t && matches!(spec.exercise, FdExerciseStyle::Bermudan(_)));
        let cash = div_adj_at(date, cum);
        let gap = ql_math::scaled_math::forward_gap(s0_diffused, spec.strike + cash, carry * t, f0);
        let atm = black_scholes_price(1., 1., spec.sigma, t - date, carry, 0., !spec.is_call);
        ((sign * gap / f0 + atm) / scale, sign + atm)
    };
    let terminal = line(t);
    let mut base = if terminal.0 > 0. { terminal } else { (0., 0.) };
    let locks: Vec<_> = steps
        .iter()
        .map(|&(_, to, _)| {
            spec.exercise.is_active(to).then(|| {
                let lock = line(to);
                if lock.0 > base.0 {
                    base = lock;
                }
                lock
            })
        })
        .collect();
    // Strip an affine claim before rollback, retaining small continuation
    // values and zero gamma on an exactly optimal affine lock.
    let (mut u, _) = build_spot_cell_averaged_payoff(
        &grid.nodes,
        -sign * terminal.0,
        spec.is_call != (terminal.0 > 0.),
    );
    let linear = if terminal.0 > 0. { terminal } else { (0., 0.) };
    for (p, &z) in u.iter_mut().zip(&grid.nodes) {
        *p += (linear.0 - base.0) + (linear.1 - base.1) * z;
    }
    let mut locks = locks.into_iter();
    let (previous, dt) =
        rollback_1d_tridiag(&mut u, &op, &steps, t, spec.scheme, None, |_, values| {
            if let Some((a, b)) = locks.next().flatten() {
                for (p, &z) in values.iter_mut().zip(&grid.nodes) {
                    *p = p.max((a - base.0) + (b - base.1) * z);
                }
            }
        })?;
    let (value, first, second) = lagrange_1d_jet(&grid.nodes, &u, 0.);
    let prev = lagrange_1d_jet(&grid.nodes, &previous, 0.).0;
    let df = (-spec.div * t).exp();
    let price = s0_diffused * df * (scale * (base.0 + value));
    let delta = df * (base.1 + first);
    let gamma = df * second / scale / s0_diffused;
    // At fixed quoted spot the forward moves with both the residual and
    // the escrowed cash. Today's dividend has already detached.
    let ex = s0_diffused - div_adj_at(0., false);
    let theta =
        spec.rate * price - carry * ex * delta + s0_diffused * df * scale * ((prev - value) / dt);
    finite_valuation(FdValuation {
        price,
        delta,
        gamma,
        theta,
    })
}
