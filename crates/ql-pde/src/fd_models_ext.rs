//! 1D and 2D Finite-Difference Model Engines matching QuantLib `2bcbddf`:
//! - `price_fd_cev_vanilla` (`FdCEVVanillaEngine` + `analytic_cev_vanilla`),
//! - `price_fd_cir_vanilla` (`FdCIRVanillaEngine`),
//! - `price_fd_sabr_vanilla` (`FdSabrVanillaEngine`),
//! - `price_fd_bates_vanilla` (`FdBatesVanillaEngine` PIDE),
//! - `price_fd_2d_black_scholes` (`Fd2dBlackScholesVanillaEngine` + Stulz/Margrabe helpers),
//! - `price_fd_black_scholes_shout` (`FdBlackScholesShoutEngine`).

use crate::fokker_planck_and_slv::{
    CevRnd, RiskNeutralDensity, SquareRootCirRnd, TrBdf2Stepper, TridiagOp1D, gamma_p,
    interp_quadratic_2d, nc_chi2_cdf,
};
use crate::{AdiScheme, PdeError, SinhGrid1D};
use ql_math::{bivariate_normal_cdf, inv_norm_cdf_f64};
use ql_models::BatesParams;
use ql_vol::{black_scholes_price, black76_price};

/// Early-exercise style shared across 1D and 2D finite-difference engines.
#[derive(Clone, Debug, PartialEq)]
pub enum FdExerciseStyle {
    European,
    /// Sorted or unsorted exercise times $t_k \in (0, T]$.
    Bermudan(Vec<f64>),
    American,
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

fn build_aligned_time_steps(
    expiry: f64,
    nt: usize,
    mandatory_times: &[f64],
    damping_steps: usize,
) -> Vec<(f64, f64, bool)> {
    // Returns backward steps (t_from, t_to, is_damping) with t_from > t_to in physical time [0, expiry].
    let mut knots = Vec::with_capacity(nt + mandatory_times.len() + 2);
    knots.push(0.0);
    knots.push(expiry);
    let base_dt = expiry / nt.max(1) as f64;
    for k in 1..nt {
        knots.push(k as f64 * base_dt);
    }
    for &t in mandatory_times {
        if t.is_finite() && t > 0.0 && t < expiry {
            knots.push(t);
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * expiry.max(1.0));

    // Subdivide any gap larger than base_dt * 1.0001 and split the final `damping_steps` intervals near T.
    let mut refined = Vec::with_capacity(knots.len() + damping_steps * 2);
    refined.push(0.0);
    for w in knots.windows(2) {
        let (a, b) = (w[0], w[1]);
        let gap = b - a;
        let sub = ((gap / base_dt) - 1e-9).ceil().max(1.0) as usize;
        for s in 1..=sub {
            refined.push(if s == sub {
                b
            } else {
                a + (s as f64 / sub as f64) * gap
            });
        }
    }

    let n_int = refined.len() - 1;
    let damp = damping_steps.min(n_int);
    let mut backward = Vec::with_capacity(n_int + damp);
    for idx in (0..n_int).rev() {
        let t_lo = refined[idx];
        let t_hi = refined[idx + 1];
        if idx >= n_int - damp {
            let t_mid = 0.5 * (t_lo + t_hi);
            backward.push((t_hi, t_mid, true));
            backward.push((t_mid, t_lo, true));
        } else {
            backward.push((t_hi, t_lo, false));
        }
    }
    backward
}

fn validate_exercise(exercise: &FdExerciseStyle) -> Result<(), PdeError> {
    if let FdExerciseStyle::Bermudan(dates) = exercise
        && dates.iter().any(|d| !d.is_finite() || *d < 0.0)
    {
        return Err(PdeError::InvalidParameters(
            "invalid Bermudan exercise dates",
        ));
    }
    Ok(())
}

fn is_exercise_active(exercise: &FdExerciseStyle, t_phys: f64, expiry: f64) -> bool {
    match exercise {
        FdExerciseStyle::European => false,
        FdExerciseStyle::American => true,
        FdExerciseStyle::Bermudan(dates) => {
            let tol = 1e-10 * expiry.max(1.0);
            dates.iter().any(|&d| (d - t_phys).abs() <= tol)
        }
    }
}

fn lagrange_1d_jet(nodes: &[f64], values: &[f64], x: f64) -> (f64, f64, f64) {
    let n = nodes.len();
    let j = nodes.partition_point(|&nd| nd < x).clamp(1, n - 2);
    let ids = [j - 1, j, j + 1];
    let mut val = 0.0;
    let mut dx = 0.0;
    let mut dxx = 0.0;
    for (a, &k) in ids.iter().enumerate() {
        let k1 = ids[(a + 1) % 3];
        let k2 = ids[(a + 2) % 3];
        let den = (nodes[k] - nodes[k1]) * (nodes[k] - nodes[k2]);
        let num = (x - nodes[k1]) * (x - nodes[k2]);
        val += values[k] * num / den;
        dx += values[k] * ((x - nodes[k2]) + (x - nodes[k1])) / den;
        dxx += values[k] * 2.0 / den;
    }
    (val, dx, dxx)
}

fn lagrange_2d_x_jet(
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
    let df = (-rate * expiry).exp();
    if expiry == 0.0 {
        return Ok(df
            * if is_call {
                (f0 - strike).max(0.0)
            } else {
                (strike - f0).max(0.0)
            });
    }
    if (beta - 1.0).abs() < 1e-7 {
        return Ok(black76_price(f0, strike, alpha, expiry, df, is_call));
    }
    let omb = 1.0 - beta;
    let denom = (alpha * omb) * (alpha * omb);
    let x0 = f0.powf(2.0 * omb) / denom;
    let k_tilde = strike.powf(2.0 * omb) / denom;
    let delta = (1.0 - 2.0 * beta) / omb;

    let undisc = if is_call {
        if delta < 2.0 {
            f0 * (1.0 - nc_chi2_cdf(4.0 - delta, x0 / expiry, k_tilde / expiry))
                - strike * nc_chi2_cdf(2.0 - delta, k_tilde / expiry, x0 / expiry)
        } else {
            let g = gamma_p(0.5 * delta - 1.0, x0 / (2.0 * expiry));
            f0 * (g - nc_chi2_cdf(delta - 2.0, k_tilde / expiry, x0 / expiry))
                - strike * nc_chi2_cdf(delta, x0 / expiry, k_tilde / expiry)
        }
    } else if delta < 2.0 {
        -f0 * nc_chi2_cdf(4.0 - delta, x0 / expiry, k_tilde / expiry)
            + strike * (1.0 - nc_chi2_cdf(2.0 - delta, k_tilde / expiry, x0 / expiry))
    } else {
        -f0 * nc_chi2_cdf(delta - 2.0, k_tilde / expiry, x0 / expiry)
            + strike * (1.0 - nc_chi2_cdf(delta, x0 / expiry, k_tilde / expiry))
    };
    Ok((df * undisc).max(0.0))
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
    validate_exercise(&spec.exercise)?;
    if spec.expiry == 0.0 {
        let p = if spec.is_call {
            (spec.f0 - spec.strike).max(0.0)
        } else {
            (spec.strike - spec.f0).max(0.0)
        };
        return Ok(FdValuation {
            price: p,
            delta: if spec.is_call {
                if spec.f0 > spec.strike { 1.0 } else { 0.0 }
            } else if spec.f0 < spec.strike {
                -1.0
            } else {
                0.0
            },
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let f0_eff = spec.f0 * (spec.carry_rate * spec.expiry).exp().max(1.0);
    let rnd = CevRnd::new(spec.f0, spec.alpha, spec.beta)?;
    let eps = 1e-6;
    let q_hi = rnd.invcdf(1.0 - eps, spec.expiry);
    let local_sd = spec.alpha * spec.f0.powf(spec.beta) * spec.expiry.sqrt();
    let f_max = (1.25 * q_hi)
        .max(f0_eff * 2.5)
        .max(spec.strike * 2.5)
        .max(spec.f0 + 6.0 * local_sd);
    let m0 = rnd.mass_at_zero(spec.expiry);
    let f_min = if m0 > eps {
        if spec.beta < 0.0 { 1e-7 } else { 0.0 }
    } else {
        (rnd.invcdf(eps, spec.expiry) / 1.25)
            .min(spec.f0 * 0.25)
            .min(spec.strike * 0.25)
            .max(if spec.beta < 0.0 { 1e-7 } else { 0.0 })
    };
    let c_scale = (0.08 * spec.strike.max(spec.f0)).max(1e-4);
    let grid = SinhGrid1D::new(
        spec.nx,
        f_min,
        f_max,
        spec.strike.clamp(f_min + 1e-6, f_max - 1e-6),
        c_scale,
    );
    let f_nodes = &grid.nodes;
    let nx = f_nodes.len();

    // Cell-averaged terminal payoff on F-cells around K.
    let mut u = vec![0.0; nx];
    let mut intrinsic = vec![0.0; nx];
    for i in 0..nx {
        let f = f_nodes[i];
        intrinsic[i] = if spec.is_call {
            (f - spec.strike).max(0.0)
        } else {
            (spec.strike - f).max(0.0)
        };
        if i == 0 || i == nx - 1 {
            u[i] = intrinsic[i];
        } else {
            let fl = 0.5 * (f_nodes[i - 1] + f);
            let fr = 0.5 * (f + f_nodes[i + 1]);
            let w = (fr - fl).max(1e-14);
            u[i] = if spec.is_call {
                let a = fl.max(spec.strike);
                if fr <= spec.strike {
                    0.0
                } else {
                    (0.5 * (fr + a) - spec.strike) * (fr - a) / w
                }
            } else {
                let b = fr.min(spec.strike);
                if fl >= spec.strike {
                    0.0
                } else {
                    (spec.strike - 0.5 * (fl + b)) * (b - fl) / w
                }
            };
        }
    }

    let mandatory: &[f64] = match &spec.exercise {
        FdExerciseStyle::Bermudan(d) => d.as_slice(),
        _ => &[],
    };
    let damp = match spec.scheme {
        Fd1dScheme::TrBdf2 => 1,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => rannacher_steps,
    };
    let steps = build_aligned_time_steps(spec.expiry, spec.nt, mandatory, damp);

    let upper_bc = |tau: f64| -> f64 {
        let t_rem = tau.max(1e-8);
        if spec.carry_rate.abs() < 1e-14 {
            let eur = analytic_cev_vanilla(
                f_nodes[nx - 1],
                spec.strike,
                spec.alpha,
                spec.beta,
                spec.rate,
                t_rem,
                spec.is_call,
            )
            .unwrap_or(0.0);
            if matches!(spec.exercise, FdExerciseStyle::American) {
                eur.max(intrinsic[nx - 1])
            } else {
                eur
            }
        } else if spec.is_call {
            let fwd_disc = f_nodes[nx - 1] * ((spec.carry_rate - spec.rate) * tau).exp()
                - spec.strike * (-spec.rate * tau).exp();
            if matches!(spec.exercise, FdExerciseStyle::American) {
                fwd_disc.max(intrinsic[nx - 1])
            } else {
                fwd_disc.max(0.0)
            }
        } else {
            0.0
        }
    };
    let lower_bc = |tau: f64| -> f64 {
        let disc = (-spec.rate * tau).exp();
        let eur = disc * intrinsic[0];
        if matches!(spec.exercise, FdExerciseStyle::American) {
            eur.max(intrinsic[0])
        } else {
            eur
        }
    };

    let build_op = |tau_phys: f64, op: &mut TridiagOp1D<f64>| {
        let tau = spec.expiry - tau_phys;
        op.lower.fill(0.0);
        op.diag.fill(0.0);
        op.upper.fill(0.0);
        op.forcing.fill(0.0);
        for i in 1..nx - 1 {
            let f = f_nodes[i].max(1e-12);
            let diff = 0.5 * spec.alpha * spec.alpha * f.powf(2.0 * spec.beta);
            let mu = spec.carry_rate * f;
            op.lower[i] = mu * grid.first_minus[i] + diff * grid.second_minus[i];
            op.diag[i] = mu * grid.first_zero[i] + diff * grid.second_zero[i] - spec.rate;
            op.upper[i] = mu * grid.first_plus[i] + diff * grid.second_plus[i];
        }
        let _ = tau;
    };

    let trbdf2 = TrBdf2Stepper::default();
    let mut op = TridiagOp1D::new(nx);
    let mut lu = vec![0.0; nx];
    let mut rhs = vec![0.0; nx];
    let mut next_u = vec![0.0; nx];
    let mut c_scratch = vec![0.0; nx];
    let mut prev_u_for_theta = u.clone();
    let mut last_dt = 1.0;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u_for_theta.copy_from_slice(&u);
        let tau_to = spec.expiry - t_to;

        if is_damp {
            build_op(t_to, &mut op);
            rhs.copy_from_slice(&u);
            rhs[0] = lower_bc(tau_to);
            rhs[nx - 1] = upper_bc(tau_to);
            op.solve_implicit(&rhs, h, false, &mut next_u, &mut c_scratch);
            next_u[0] = rhs[0];
            next_u[nx - 1] = rhs[nx - 1];
            std::mem::swap(&mut u, &mut next_u);
        } else {
            match spec.scheme {
                Fd1dScheme::TrBdf2 => {
                    let tau_from = spec.expiry - t_from;
                    trbdf2.step_1d_with(&mut u, tau_from, h, |tau_sub, op_sub| {
                        build_op(spec.expiry - tau_sub, op_sub);
                        let b_lo = lower_bc(tau_sub);
                        let b_hi = upper_bc(tau_sub);
                        // Dirichlet boundary rows via interior coupling moved to forcing.
                        let l1 = op_sub.lower[1];
                        let un2 = op_sub.upper[nx - 2];
                        op_sub.lower[1] = 0.0;
                        op_sub.upper[nx - 2] = 0.0;
                        op_sub.forcing[1] = l1 * b_lo;
                        op_sub.forcing[nx - 2] = un2 * b_hi;
                    })?;
                    u[0] = lower_bc(tau_to);
                    u[nx - 1] = upper_bc(tau_to);
                }
                Fd1dScheme::CrankNicolsonRannacher { .. } => {
                    let tau_from = spec.expiry - t_from;
                    u[0] = lower_bc(tau_from);
                    u[nx - 1] = upper_bc(tau_from);
                    build_op(t_from, &mut op);
                    op.apply_into(&u, &mut lu);
                    for i in 1..nx - 1 {
                        rhs[i] = u[i] + 0.5 * h * lu[i];
                    }
                    let b_lo = lower_bc(tau_to);
                    let b_hi = upper_bc(tau_to);
                    rhs[0] = b_lo;
                    rhs[nx - 1] = b_hi;
                    build_op(t_to, &mut op);
                    op.solve_implicit(&rhs, 0.5 * h, false, &mut next_u, &mut c_scratch);
                    next_u[0] = b_lo;
                    next_u[nx - 1] = b_hi;
                    std::mem::swap(&mut u, &mut next_u);
                }
            }
        }

        if is_exercise_active(&spec.exercise, t_to, spec.expiry) {
            for i in 0..nx {
                u[i] = u[i].max(intrinsic[i]);
            }
        }
    }

    let (price, delta, gamma) = lagrange_1d_jet(f_nodes, &u, spec.f0);
    let (prev_price, _, _) = lagrange_1d_jet(f_nodes, &prev_u_for_theta, spec.f0);
    let theta = (prev_price - price) / last_dt;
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
    validate_exercise(&spec.exercise)?;
    if spec.expiry == 0.0 {
        let p = if spec.is_call {
            (spec.spot - spec.strike).max(0.0)
        } else {
            (spec.strike - spec.spot).max(0.0)
        };
        return Ok(FdValuation {
            price: p,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let x0 = spec.spot.ln();
    let xk = spec.strike.ln();
    let half_span = (5.5 * spec.sigma_s * spec.expiry.sqrt() + (x0 - xk).abs() + 0.5).max(0.8);
    let xg = SinhGrid1D::new(
        spec.nx,
        x0.min(xk) - half_span,
        x0.max(xk) + half_span,
        xk,
        0.15,
    );
    let r_upper = if spec.sigma_r > 1e-8 {
        let rnd =
            SquareRootCirRnd::new(spec.r0.max(1e-6), spec.kappa_r, spec.theta_r, spec.sigma_r)?;
        (rnd.invcdf(1.0 - 1e-5, spec.expiry) * 1.25)
            .max(spec.r0 * 3.0)
            .max(spec.theta_r * 3.0)
            .max(0.15)
    } else {
        (spec.r0.max(spec.theta_r) * 2.0).max(0.1)
    };
    let rg = SinhGrid1D::new(
        spec.nr,
        0.0,
        r_upper,
        spec.r0.max(0.01),
        (0.25 * spec.r0.max(spec.theta_r)).max(0.01),
    );

    let nx = xg.nodes.len();
    let nr = rg.nodes.len();
    let spot_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    let mut u = vec![0.0; nx * nr];
    let mut intrinsic = vec![0.0; nx];
    for i in 0..nx {
        let s = spot_nodes[i];
        intrinsic[i] = if spec.is_call {
            (s - spec.strike).max(0.0)
        } else {
            (spec.strike - s).max(0.0)
        };
        let pay = if i == 0 || i == nx - 1 {
            intrinsic[i]
        } else {
            let xl = 0.5 * (xg.nodes[i - 1] + xg.nodes[i]);
            let xr = 0.5 * (xg.nodes[i] + xg.nodes[i + 1]);
            let w = (xr - xl).max(1e-14);
            if spec.is_call {
                let a = xl.max(xk);
                if xr <= xk {
                    0.0
                } else {
                    (xr.exp() - a.exp() - spec.strike * (xr - a)) / w
                }
            } else {
                let b = xr.min(xk);
                if xl >= xk {
                    0.0
                } else {
                    (spec.strike * (b - xl) - (b.exp() - xl.exp())) / w
                }
            }
        };
        for j in 0..nr {
            u[i * nr + j] = pay;
        }
    }

    let mandatory: &[f64] = match &spec.exercise {
        FdExerciseStyle::Bermudan(d) => d.as_slice(),
        _ => &[],
    };
    let steps = build_aligned_time_steps(spec.expiry, spec.nt, mandatory, spec.rannacher_steps);
    let ds_low = spot_nodes[1] - spot_nodes[0];
    let ds_high = spot_nodes[nx - 1] - spot_nodes[nx - 2];

    let apply_cir = |state: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]| {
        a0.fill(0.0);
        a1.fill(0.0);
        a2.fill(0.0);
        let half_ss2 = 0.5 * spec.sigma_s * spec.sigma_s;
        let half_sr2 = 0.5 * spec.sigma_r * spec.sigma_r;

        for j in 0..nr {
            let r = rg.nodes[j];
            let half_r = 0.5 * r;
            // S-linear exact boundary derivative at i = 0 and i = nx - 1:
            let id0 = j;
            a1[id0] = (r - spec.div) * spot_nodes[0] * (state[nr + j] - state[id0]) / ds_low
                - half_r * state[id0];
            let idn = (nx - 1) * nr + j;
            a1[idn] = (r - spec.div) * spot_nodes[nx - 1] * (state[idn] - state[(nx - 2) * nr + j])
                / ds_high
                - half_r * state[idn];

            let mu_x = r - spec.div - half_ss2;
            for i in 1..nx - 1 {
                let id = i * nr + j;
                a1[id] = (mu_x * xg.first_minus[i] + half_ss2 * xg.second_minus[i])
                    * state[(i - 1) * nr + j]
                    + (mu_x * xg.first_zero[i] + half_ss2 * xg.second_zero[i] - half_r) * state[id]
                    + (mu_x * xg.first_plus[i] + half_ss2 * xg.second_plus[i])
                        * state[(i + 1) * nr + j];
            }
        }

        for i in 0..nx {
            for j in 0..nr {
                let id = i * nr + j;
                let r = rg.nodes[j];
                let half_r = 0.5 * r;
                let mu_r = spec.kappa_r * (spec.theta_r - r);
                if j == 0 {
                    let dr0 = rg.nodes[1] - rg.nodes[0];
                    a2[id] = mu_r * (state[i * nr + 1] - state[id]) / dr0 - half_r * state[id];
                } else if j == nr - 1 {
                    let drm = rg.nodes[nr - 1] - rg.nodes[nr - 2];
                    if mu_r < 0.0 {
                        a2[id] =
                            mu_r * (state[id] - state[i * nr + nr - 2]) / drm - half_r * state[id];
                    } else {
                        a2[id] = -half_r * state[id];
                    }
                } else {
                    let diff_r = half_sr2 * r;
                    a2[id] = (mu_r * rg.first_minus[j] + diff_r * rg.second_minus[j])
                        * state[i * nr + j - 1]
                        + (mu_r * rg.first_zero[j] + diff_r * rg.second_zero[j] - half_r)
                            * state[id]
                        + (mu_r * rg.first_plus[j] + diff_r * rg.second_plus[j])
                            * state[i * nr + j + 1];
                }

                if i > 0 && i < nx - 1 && j > 0 && j < nr - 1 {
                    let cross = spec.rho * spec.sigma_s * spec.sigma_r * r.max(0.0).sqrt();
                    let xa = [xg.first_minus[i], xg.first_zero[i], xg.first_plus[i]];
                    let ra = [rg.first_minus[j], rg.first_zero[j], rg.first_plus[j]];
                    for (di, &wx) in xa.iter().enumerate() {
                        for (dj, &wr) in ra.iter().enumerate() {
                            a0[id] += cross * wx * wr * state[(i + di - 1) * nr + j + dj - 1];
                        }
                    }
                }
            }
        }
    };

    let mut op_x = TridiagOp1D::new(nx);
    let mut op_r = TridiagOp1D::new(nr);
    let mut col_rhs = vec![0.0; nx];
    let mut col_sol = vec![0.0; nx];
    let mut c_scratch_x = vec![0.0; nx];
    let mut c_scratch_r = vec![0.0; nr];

    let mut sweep_x = |rhs: &[f64], out: &mut [f64], s: f64| {
        let half_ss2 = 0.5 * spec.sigma_s * spec.sigma_s;
        for j in 0..nr {
            let r = rg.nodes[j];
            let half_r = 0.5 * r;
            let c0 = (r - spec.div) * spot_nodes[0] / ds_low;
            op_x.lower[0] = 0.0;
            op_x.diag[0] = -c0 - half_r;
            op_x.upper[0] = c0;
            col_rhs[0] = rhs[j];
            let mu_x = r - spec.div - half_ss2;
            for i in 1..nx - 1 {
                op_x.lower[i] = mu_x * xg.first_minus[i] + half_ss2 * xg.second_minus[i];
                op_x.diag[i] = mu_x * xg.first_zero[i] + half_ss2 * xg.second_zero[i] - half_r;
                op_x.upper[i] = mu_x * xg.first_plus[i] + half_ss2 * xg.second_plus[i];
                col_rhs[i] = rhs[i * nr + j];
            }
            let cn = (r - spec.div) * spot_nodes[nx - 1] / ds_high;
            op_x.lower[nx - 1] = -cn;
            op_x.diag[nx - 1] = cn - half_r;
            op_x.upper[nx - 1] = 0.0;
            col_rhs[nx - 1] = rhs[(nx - 1) * nr + j];

            op_x.solve_implicit(&col_rhs, s, false, &mut col_sol, &mut c_scratch_x);
            for i in 0..nx {
                out[i * nr + j] = col_sol[i];
            }
        }
    };

    let mut sweep_r = |rhs: &[f64], out: &mut [f64], s: f64| {
        let half_sr2 = 0.5 * spec.sigma_r * spec.sigma_r;
        let dr0 = rg.nodes[1] - rg.nodes[0];
        let mu0 = spec.kappa_r * (spec.theta_r - rg.nodes[0]);
        op_r.lower[0] = 0.0;
        op_r.diag[0] = -mu0 / dr0 - 0.5 * rg.nodes[0];
        op_r.upper[0] = mu0 / dr0;
        for j in 1..nr - 1 {
            let r = rg.nodes[j];
            let mu_r = spec.kappa_r * (spec.theta_r - r);
            let diff_r = half_sr2 * r;
            op_r.lower[j] = mu_r * rg.first_minus[j] + diff_r * rg.second_minus[j];
            op_r.diag[j] = mu_r * rg.first_zero[j] + diff_r * rg.second_zero[j] - 0.5 * r;
            op_r.upper[j] = mu_r * rg.first_plus[j] + diff_r * rg.second_plus[j];
        }
        let drm = rg.nodes[nr - 1] - rg.nodes[nr - 2];
        let mun = spec.kappa_r * (spec.theta_r - rg.nodes[nr - 1]);
        if mun < 0.0 {
            op_r.lower[nr - 1] = -mun / drm;
            op_r.diag[nr - 1] = mun / drm - 0.5 * rg.nodes[nr - 1];
        } else {
            op_r.lower[nr - 1] = 0.0;
            op_r.diag[nr - 1] = -0.5 * rg.nodes[nr - 1];
        }
        op_r.upper[nr - 1] = 0.0;
        for i in 0..nx {
            op_r.solve_implicit(
                &rhs[i * nr..(i + 1) * nr],
                s,
                false,
                &mut out[i * nr..(i + 1) * nr],
                &mut c_scratch_r,
            );
        }
    };

    let n2 = nx * nr;
    let mut a0 = vec![0.0; n2];
    let mut a1 = vec![0.0; n2];
    let mut a2 = vec![0.0; n2];
    let mut a0_y2 = vec![0.0; n2];
    let mut a1_y2 = vec![0.0; n2];
    let mut a2_y2 = vec![0.0; n2];
    let mut y0 = vec![0.0; n2];
    let mut tmp = vec![0.0; n2];
    let mut y1 = vec![0.0; n2];
    let mut y2 = vec![0.0; n2];
    let mut prev_u = u.clone();
    let mut last_dt = 1.0;

    let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);
        let th = if is_damp { 1.0 } else { hv_theta };
        let step_scheme = if is_damp {
            AdiScheme::Douglas
        } else {
            spec.scheme
        };

        apply_cir(&u, &mut a0, &mut a1, &mut a2);
        for k in 0..n2 {
            y0[k] = u[k] + h * (a0[k] + a1[k] + a2[k]);
            tmp[k] = y0[k] - th * h * a1[k];
        }
        sweep_x(&tmp, &mut y1, th * h);
        for k in 0..n2 {
            tmp[k] = y1[k] - th * h * a2[k];
        }
        sweep_r(&tmp, &mut y2, th * h);

        match step_scheme {
            AdiScheme::Douglas => u.copy_from_slice(&y2),
            _ => {
                apply_cir(&y2, &mut a0_y2, &mut a1_y2, &mut a2_y2);
                match step_scheme {
                    AdiScheme::CraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y0[k] + 0.5 * h * (a0_y2[k] - a0[k]) - th * h * a1[k];
                        }
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0[k] + th * h * (a0_y2[k] - a0[k]) + (0.5 - th) * h * dl
                                - th * h * a1[k];
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0[k] + 0.5 * h * dl - th * h * a1_y2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_x(&tmp, &mut y1, th * h);
                match step_scheme {
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2_y2[k];
                        }
                    }
                    AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_r(&tmp, &mut u, th * h);
            }
        }

        if is_exercise_active(&spec.exercise, t_to, spec.expiry) {
            for i in 0..nx {
                let ex = intrinsic[i];
                for j in 0..nr {
                    u[i * nr + j] = u[i * nr + j].max(ex);
                }
            }
        }
    }

    let (price, dx, dxx) = lagrange_2d_x_jet(&xg.nodes, &rg.nodes, &u, x0, spec.r0);
    let (prev_price, _, _) = lagrange_2d_x_jet(&xg.nodes, &rg.nodes, &prev_u, x0, spec.r0);
    Ok(FdValuation {
        price,
        delta: dx / spec.spot,
        gamma: (dxx - dx) / (spec.spot * spec.spot),
        theta: (prev_price - price) / last_dt,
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
    validate_exercise(&spec.exercise)?;
    if spec.expiry == 0.0 {
        let p = if spec.is_call {
            (spec.f0 - spec.strike).max(0.0)
        } else {
            (spec.strike - spec.f0).max(0.0)
        };
        return Ok(FdValuation {
            price: p,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    // Match QuantLib FdSabrVanillaEngine mesher bounds via CEVRNDCalculator at upperAlpha.
    let eps = 1e-4;
    let scale = 1.5;
    let upper_alpha = spec.alpha * (spec.nu * spec.expiry.sqrt() * inv_norm_cdf_f64(0.95)).exp();
    let rnd = CevRnd::new(spec.f0, upper_alpha, spec.beta)?;
    let f_max = (scale * rnd.invcdf(1.0 - eps, spec.expiry))
        .max(spec.f0 * 3.0)
        .max(spec.strike * 3.0);
    let f_min = if rnd.mass_at_zero(spec.expiry) > eps {
        0.0
    } else {
        (rnd.invcdf(eps, spec.expiry) / scale)
            .min(spec.f0 * 0.25)
            .min(spec.strike * 0.25)
    };
    let fg = SinhGrid1D::new(
        spec.nf,
        f_min,
        f_max,
        spec.strike.clamp(f_min + 1e-6, f_max - 1e-6),
        (0.04 * spec.strike.max(spec.f0)).max(1e-4),
    );

    let y0_center = spec.alpha.ln();
    let vol_range = if spec.nu > 1e-6 {
        (spec.nu * spec.expiry.sqrt() * inv_norm_cdf_f64(1.0 - eps) * scale).max(0.05)
    } else {
        0.05
    };
    let log_drift = -0.5 * spec.nu * spec.nu * spec.expiry;
    let yg = SinhGrid1D::new(
        spec.na,
        y0_center + log_drift - vol_range,
        y0_center + log_drift + vol_range,
        y0_center,
        (0.15 * vol_range).max(0.01),
    );

    let nf = fg.nodes.len();
    let na = yg.nodes.len();
    let f_pow_beta: Vec<f64> = fg
        .nodes
        .iter()
        .map(|&f| if f <= 0.0 { 0.0 } else { f.powf(spec.beta) })
        .collect();
    let exp_y: Vec<f64> = yg.nodes.iter().map(|&y| y.exp()).collect();

    // Symmetric F-space cell-averaged terminal payoff around strike (exact forward put-call parity!).
    let mut u = vec![0.0; nf * na];
    let mut intrinsic = vec![0.0; nf];
    for i in 0..nf {
        let f = fg.nodes[i];
        intrinsic[i] = if spec.is_call {
            (f - spec.strike).max(0.0)
        } else {
            (spec.strike - f).max(0.0)
        };
        let pay = if i == 0 || i == nf - 1 {
            intrinsic[i]
        } else {
            let hf = (f - fg.nodes[i - 1]).min(fg.nodes[i + 1] - f).max(1e-14);
            let fl = f - 0.5 * hf;
            let fr = f + 0.5 * hf;
            if spec.is_call {
                let a = fl.max(spec.strike);
                if fr <= spec.strike {
                    0.0
                } else {
                    (0.5 * (fr + a) - spec.strike) * (fr - a) / hf
                }
            } else {
                let b = fr.min(spec.strike);
                if fl >= spec.strike {
                    0.0
                } else {
                    (spec.strike - 0.5 * (fl + b)) * (b - fl) / hf
                }
            }
        };
        for j in 0..na {
            u[i * na + j] = pay;
        }
    }

    let mandatory: &[f64] = match &spec.exercise {
        FdExerciseStyle::Bermudan(d) => d.as_slice(),
        _ => &[],
    };
    let steps = build_aligned_time_steps(spec.expiry, spec.nt, mandatory, spec.rannacher_steps);
    let half_r = 0.5 * spec.rate;
    let half_nu2 = 0.5 * spec.nu * spec.nu;
    let mu_y = -half_nu2;

    let apply_sabr = |state: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]| {
        a0.fill(0.0);
        a1.fill(0.0);
        a2.fill(0.0);
        for i in 1..nf - 1 {
            let fb = f_pow_beta[i];
            let fb2 = fb * fb;
            let fa = [fg.first_minus[i], fg.first_zero[i], fg.first_plus[i]];
            for j in 0..na {
                let id = i * na + j;
                let a_val = exp_y[j];
                let diff_f = 0.5 * a_val * a_val * fb2;
                a1[id] = diff_f * fg.second_minus[i] * state[(i - 1) * na + j]
                    + (diff_f * fg.second_zero[i] - half_r) * state[id]
                    + diff_f * fg.second_plus[i] * state[(i + 1) * na + j];

                if j == 0 {
                    let dy0 = yg.nodes[1] - yg.nodes[0];
                    a2[id] = mu_y * (state[i * na + 1] - state[id]) / dy0 - half_r * state[id];
                } else if j == na - 1 {
                    let dyn1 = yg.nodes[na - 1] - yg.nodes[na - 2];
                    a2[id] =
                        mu_y * (state[id] - state[i * na + na - 2]) / dyn1 - half_r * state[id];
                } else {
                    a2[id] = (mu_y * yg.first_minus[j] + half_nu2 * yg.second_minus[j])
                        * state[i * na + j - 1]
                        + (mu_y * yg.first_zero[j] + half_nu2 * yg.second_zero[j] - half_r)
                            * state[id]
                        + (mu_y * yg.first_plus[j] + half_nu2 * yg.second_plus[j])
                            * state[i * na + j + 1];
                }

                // Mixed derivative u_{Fy} (including one-sided y-stencils at j = 0, na - 1 matching QuantLib).
                let cross = spec.rho * spec.nu * a_val * fb;
                if j == 0 {
                    let dy0 = yg.nodes[1] - yg.nodes[0];
                    for (di, &wf) in fa.iter().enumerate() {
                        a0[id] +=
                            cross * wf * (state[(i + di - 1) * na + 1] - state[(i + di - 1) * na])
                                / dy0;
                    }
                } else if j == na - 1 {
                    let dyn1 = yg.nodes[na - 1] - yg.nodes[na - 2];
                    for (di, &wf) in fa.iter().enumerate() {
                        a0[id] += cross
                            * wf
                            * (state[(i + di - 1) * na + na - 1]
                                - state[(i + di - 1) * na + na - 2])
                            / dyn1;
                    }
                } else {
                    let ya = [yg.first_minus[j], yg.first_zero[j], yg.first_plus[j]];
                    for (di, &wf) in fa.iter().enumerate() {
                        for (dj, &wy) in ya.iter().enumerate() {
                            a0[id] += cross * wf * wy * state[(i + di - 1) * na + j + dj - 1];
                        }
                    }
                }
            }
        }
    };

    let mut op_f = TridiagOp1D::new(nf);
    let mut op_y = TridiagOp1D::new(na);
    let mut col_rhs = vec![0.0; nf];
    let mut col_sol = vec![0.0; nf];
    let mut c_scratch_f = vec![0.0; nf];
    let mut c_scratch_y = vec![0.0; na];

    let mut sweep_f = |rhs: &[f64], out: &mut [f64], s: f64, bc: (f64, f64)| {
        // Intermediate ADI value Y_1 = (I - s * A_2) U^{n+1} at y-uniform boundaries equals (1 + s * half_r) * bc!
        let y1_bc0 = bc.0 * (1.0 + s * half_r);
        let y1_bc1 = bc.1 * (1.0 + s * half_r);
        for j in 0..na {
            let a_val = exp_y[j];
            let a2_half = 0.5 * a_val * a_val;
            op_f.lower[0] = 0.0;
            op_f.diag[0] = 0.0;
            op_f.upper[0] = 0.0;
            col_rhs[0] = y1_bc0;
            for i in 1..nf - 1 {
                let diff_f = a2_half * f_pow_beta[i] * f_pow_beta[i];
                op_f.lower[i] = diff_f * fg.second_minus[i];
                op_f.diag[i] = diff_f * fg.second_zero[i] - half_r;
                op_f.upper[i] = diff_f * fg.second_plus[i];
                col_rhs[i] = rhs[i * na + j];
            }
            op_f.lower[nf - 1] = 0.0;
            op_f.diag[nf - 1] = 0.0;
            op_f.upper[nf - 1] = 0.0;
            col_rhs[nf - 1] = y1_bc1;
            op_f.solve_implicit(&col_rhs, s, false, &mut col_sol, &mut c_scratch_f);
            for i in 0..nf {
                out[i * na + j] = col_sol[i];
            }
        }
    };

    let mut sweep_y = |rhs: &[f64], out: &mut [f64], s: f64, bc: (f64, f64)| {
        for j in 0..na {
            out[j] = bc.0;
            out[(nf - 1) * na + j] = bc.1;
        }
        let dy0 = yg.nodes[1] - yg.nodes[0];
        op_y.lower[0] = 0.0;
        op_y.diag[0] = -mu_y / dy0 - half_r;
        op_y.upper[0] = mu_y / dy0;
        for j in 1..na - 1 {
            op_y.lower[j] = mu_y * yg.first_minus[j] + half_nu2 * yg.second_minus[j];
            op_y.diag[j] = mu_y * yg.first_zero[j] + half_nu2 * yg.second_zero[j] - half_r;
            op_y.upper[j] = mu_y * yg.first_plus[j] + half_nu2 * yg.second_plus[j];
        }
        let dyn1 = yg.nodes[na - 1] - yg.nodes[na - 2];
        op_y.lower[na - 1] = -mu_y / dyn1;
        op_y.diag[na - 1] = mu_y / dyn1 - half_r;
        op_y.upper[na - 1] = 0.0;

        for i in 1..nf - 1 {
            op_y.solve_implicit(
                &rhs[i * na..(i + 1) * na],
                s,
                false,
                &mut out[i * na..(i + 1) * na],
                &mut c_scratch_y,
            );
        }
    };

    let n2 = nf * na;
    let mut a0 = vec![0.0; n2];
    let mut a1 = vec![0.0; n2];
    let mut a2 = vec![0.0; n2];
    let mut a0_y2 = vec![0.0; n2];
    let mut a1_y2 = vec![0.0; n2];
    let mut a2_y2 = vec![0.0; n2];
    let mut y0_buf = vec![0.0; n2];
    let mut tmp = vec![0.0; n2];
    let mut y1 = vec![0.0; n2];
    let mut y2 = vec![0.0; n2];
    let mut prev_u = u.clone();
    let mut last_dt = 1.0;

    // QuantLib Hundsdorfer() default theta = 0.5 + sqrt(3)/6 ~ 0.7886751346, mu = 0.5.
    let hv_theta = 0.5 + 3.0_f64.sqrt() / 6.0;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);
        let tau_to = spec.expiry - t_to;
        let df_tau = (-spec.rate * tau_to).exp();
        let american = matches!(spec.exercise, FdExerciseStyle::American);
        let bc_low = if american {
            intrinsic[0]
        } else {
            df_tau * intrinsic[0]
        };
        let bc_high = if american {
            intrinsic[nf - 1]
        } else {
            df_tau * intrinsic[nf - 1]
        };
        let bc = (bc_low, bc_high);

        let th = if is_damp { 1.0 } else { hv_theta };
        let step_scheme = if is_damp {
            AdiScheme::Douglas
        } else {
            spec.scheme
        };

        apply_sabr(&u, &mut a0, &mut a1, &mut a2);
        for k in 0..n2 {
            y0_buf[k] = u[k] + h * (a0[k] + a1[k] + a2[k]);
            tmp[k] = y0_buf[k] - th * h * a1[k];
        }
        sweep_f(&tmp, &mut y1, th * h, bc);
        for k in 0..n2 {
            tmp[k] = y1[k] - th * h * a2[k];
        }
        sweep_y(&tmp, &mut y2, th * h, bc);

        match step_scheme {
            AdiScheme::Douglas => u.copy_from_slice(&y2),
            _ => {
                apply_sabr(&y2, &mut a0_y2, &mut a1_y2, &mut a2_y2);
                match step_scheme {
                    AdiScheme::CraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y0_buf[k] + 0.5 * h * (a0_y2[k] - a0[k]) - th * h * a1[k];
                        }
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0_buf[k] + th * h * (a0_y2[k] - a0[k]) + (0.5 - th) * h * dl
                                - th * h * a1[k];
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0_buf[k] + 0.5 * h * dl - th * h * a1_y2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_f(&tmp, &mut y1, th * h, bc);
                match step_scheme {
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2_y2[k];
                        }
                    }
                    AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_y(&tmp, &mut u, th * h, bc);
            }
        }

        if is_exercise_active(&spec.exercise, t_to, spec.expiry) {
            for i in 0..nf {
                let ex = intrinsic[i];
                for j in 0..na {
                    u[i * na + j] = u[i * na + j].max(ex);
                }
            }
        }
    }

    let (price, delta, gamma) = lagrange_2d_x_jet(&fg.nodes, &yg.nodes, &u, spec.f0, y0_center);
    let (prev_price, _, _) = lagrange_2d_x_jet(&fg.nodes, &yg.nodes, &prev_u, spec.f0, y0_center);
    Ok(FdValuation {
        price,
        delta,
        gamma,
        theta: (prev_price - price) / last_dt,
    })
}

// -----------------------------------------------------------------------------
// 4. Bates 2D PIDE Engine (`FdBatesVanillaEngine` — Heston ADI + Merton Jump Integral)
// -----------------------------------------------------------------------------

/// Normalized Gauss–Hermite quadrature rule $(z_k, \omega_k)$ for $\frac{1}{\sqrt{\pi}} \int_{-\infty}^\infty e^{-z^2} f(z) dz$
/// ($\sum_k \omega_k = 1$, computed via orthonormal Hermite polynomials + Newton polishing).
fn gauss_hermite_normalized(n: usize) -> (Vec<f64>, Vec<f64>) {
    let n = n.max(2);
    // Golub-Welsch symmetric tridiagonal Jacobi eigenvalues/eigenvectors:
    // Off-diagonal b_k = sqrt(k / 2) for k = 1..n-1, diagonal = 0.
    let mut d = vec![0.0_f64; n];
    let mut e = (1..n).map(|k| (0.5 * k as f64).sqrt()).collect::<Vec<_>>();
    e.push(0.0);
    let mut z0 = vec![0.0_f64; n];
    z0[0] = 1.0;

    // Implicit QL algorithm on symmetric tridiagonal matrix (accumulating only row 0 of Q).
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd.max(1e-30) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let z_i = z0[i];
                let z_ip1 = z0[i + 1];
                z0[i + 1] = s * z_i + c * z_ip1;
                z0[i] = c * z_i - s * z_ip1;
            }
            if r == 0.0 && e[m] == 0.0 {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    let mut pairs: Vec<(f64, f64)> = d.into_iter().zip(z0.into_iter().map(|v| v * v)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    (nodes, weights)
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
    validate_exercise(&spec.exercise)?;
    if spec.expiry == 0.0 {
        let p = if spec.is_call {
            (spec.spot - spec.strike).max(0.0)
        } else {
            (spec.strike - spec.spot).max(0.0)
        };
        return Ok(FdValuation {
            price: p,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let m_jump = (spec.params.mu_j + 0.5 * spec.params.sigma_j * spec.params.sigma_j).exp_m1();
    let eff_div = spec.div + spec.params.lambda * m_jump;

    let x0 = spec.spot.ln();
    let xk = spec.strike.ln();
    let total_sd = ((hp.v0.max(hp.theta)
        + spec.params.lambda
            * (spec.params.mu_j * spec.params.mu_j + spec.params.sigma_j * spec.params.sigma_j))
        * spec.expiry)
        .sqrt()
        .max(0.15);
    let span_x = (6.0 * total_sd + (x0 - xk).abs() + 4.0 * spec.params.sigma_j).max(1.5);
    let xg = SinhGrid1D::new(spec.nx, x0.min(xk) - span_x, x0.max(xk) + span_x, xk, 0.20);
    let v_focus = hp.v0.max(0.04);
    let vg = SinhGrid1D::new(
        spec.nv,
        0.0,
        (v_focus * 8.0).max(hp.theta * 8.0).max(0.6),
        v_focus,
        0.05,
    );

    let nx = xg.nodes.len();
    let nv = vg.nodes.len();
    let spot_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    let mut u = vec![0.0; nx * nv];
    let mut intrinsic = vec![0.0; nx];
    for i in 0..nx {
        let s = spot_nodes[i];
        intrinsic[i] = if spec.is_call {
            (s - spec.strike).max(0.0)
        } else {
            (spec.strike - s).max(0.0)
        };
        let pay = if i == 0 || i == nx - 1 {
            intrinsic[i]
        } else {
            let xl = 0.5 * (xg.nodes[i - 1] + xg.nodes[i]);
            let xr = 0.5 * (xg.nodes[i] + xg.nodes[i + 1]);
            let w = (xr - xl).max(1e-14);
            if spec.is_call {
                let a = xl.max(xk);
                if xr <= xk {
                    0.0
                } else {
                    (xr.exp() - a.exp() - spec.strike * (xr - a)) / w
                }
            } else {
                let b = xr.min(xk);
                if xl >= xk {
                    0.0
                } else {
                    (spec.strike * (b - xl) - (b.exp() - xl.exp())) / w
                }
            }
        };
        for j in 0..nv {
            u[i * nv + j] = pay;
        }
    }

    let (gh_z, gh_w) = gauss_hermite_normalized(spec.gh_order.max(8));
    // Precompute shifted log-spot locations and interpolation brackets for every (i, k_gh)!
    struct JumpSample {
        shifted_x: f64,
        idx_lo: usize,
        weight_hi: f64,
        in_grid: i8, // -1 below, 0 inside, +1 above
        quad_w: f64,
    }
    let mut jump_table = Vec::with_capacity(nx * gh_z.len());
    for i in 0..nx {
        for (&zk, &wk) in gh_z.iter().zip(gh_w.iter()) {
            let sx = xg.nodes[i]
                + spec.params.mu_j
                + std::f64::consts::SQRT_2 * spec.params.sigma_j * zk;
            if sx <= xg.nodes[0] {
                jump_table.push(JumpSample {
                    shifted_x: sx,
                    idx_lo: 0,
                    weight_hi: 0.0,
                    in_grid: -1,
                    quad_w: wk,
                });
            } else if sx >= xg.nodes[nx - 1] {
                jump_table.push(JumpSample {
                    shifted_x: sx,
                    idx_lo: nx - 2,
                    weight_hi: 1.0,
                    in_grid: 1,
                    quad_w: wk,
                });
            } else {
                let idx = xg
                    .nodes
                    .partition_point(|&nd| nd <= sx)
                    .saturating_sub(1)
                    .min(nx - 2);
                let wh = (sx - xg.nodes[idx]) / (xg.nodes[idx + 1] - xg.nodes[idx]);
                jump_table.push(JumpSample {
                    shifted_x: sx,
                    idx_lo: idx,
                    weight_hi: wh,
                    in_grid: 0,
                    quad_w: wk,
                });
            }
        }
    }
    let gh_len = gh_z.len();
    let american = matches!(spec.exercise, FdExerciseStyle::American);

    let eval_jump_integral = |state: &[f64], tau: f64, j_out: &mut [f64]| {
        j_out.fill(0.0);
        if spec.params.lambda <= 0.0 {
            return;
        }
        let df_r = (-spec.rate * tau).exp();
        let df_q = (-spec.div * tau).exp();
        for i in 1..nx - 1 {
            let samples = &jump_table[i * gh_len..(i + 1) * gh_len];
            for s_item in samples {
                match s_item.in_grid {
                    0 => {
                        let i0 = s_item.idx_lo;
                        let w1 = s_item.weight_hi;
                        let w0 = 1.0 - w1;
                        let gw = s_item.quad_w;
                        for j in 0..nv {
                            let val = w0 * state[i0 * nv + j] + w1 * state[(i0 + 1) * nv + j];
                            j_out[i * nv + j] += gw * val;
                        }
                    }
                    -1 => {
                        let wing = if spec.is_call {
                            0.0
                        } else {
                            let sp = s_item.shifted_x.exp();
                            let eur = (spec.strike * df_r - sp * df_q).max(0.0);
                            if american {
                                eur.max((spec.strike - sp).max(0.0))
                            } else {
                                eur
                            }
                        };
                        if wing != 0.0 {
                            let term = s_item.quad_w * wing;
                            for j in 0..nv {
                                j_out[i * nv + j] += term;
                            }
                        }
                    }
                    _ => {
                        let wing = if !spec.is_call {
                            0.0
                        } else {
                            let sp = s_item.shifted_x.exp();
                            let eur = (sp * df_q - spec.strike * df_r).max(0.0);
                            if american {
                                eur.max((sp - spec.strike).max(0.0))
                            } else {
                                eur
                            }
                        };
                        if wing != 0.0 {
                            let term = s_item.quad_w * wing;
                            for j in 0..nv {
                                j_out[i * nv + j] += term;
                            }
                        }
                    }
                }
            }
            for j in 0..nv {
                let id = i * nv + j;
                j_out[id] = spec.params.lambda * (j_out[id] - state[id]);
            }
        }
    };

    let apply_heston_diff = |state: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]| {
        a0.fill(0.0);
        a1.fill(0.0);
        a2.fill(0.0);
        let half_r = 0.5 * spec.rate;
        let half_sv2 = 0.5 * hp.sigma_v * hp.sigma_v;
        let rho_sv = hp.rho * hp.sigma_v;
        for i in 1..nx - 1 {
            let xa = [xg.first_minus[i], xg.first_zero[i], xg.first_plus[i]];
            for j in 0..nv {
                let id = i * nv + j;
                let v = vg.nodes[j];
                let mu_x = spec.rate - eff_div - 0.5 * v;
                a1[id] = (mu_x * xg.first_minus[i] + 0.5 * v * xg.second_minus[i])
                    * state[(i - 1) * nv + j]
                    + (mu_x * xg.first_zero[i] + 0.5 * v * xg.second_zero[i] - half_r) * state[id]
                    + (mu_x * xg.first_plus[i] + 0.5 * v * xg.second_plus[i])
                        * state[(i + 1) * nv + j];
                if j == 0 {
                    let dv0 = vg.nodes[1] - vg.nodes[0];
                    a2[id] = hp.kappa * hp.theta * (state[i * nv + 1] - state[id]) / dv0
                        - half_r * state[id];
                } else if j == nv - 1 {
                    let dvm = vg.nodes[nv - 1] - vg.nodes[nv - 2];
                    let mu_v = hp.kappa * (hp.theta - v);
                    if mu_v < 0.0 {
                        a2[id] =
                            mu_v * (state[id] - state[i * nv + nv - 2]) / dvm - half_r * state[id];
                    } else {
                        a2[id] = -half_r * state[id];
                    }
                } else {
                    let mu_v = hp.kappa * (hp.theta - v);
                    let diff_v = half_sv2 * v;
                    a2[id] = (mu_v * vg.first_minus[j] + diff_v * vg.second_minus[j])
                        * state[i * nv + j - 1]
                        + (mu_v * vg.first_zero[j] + diff_v * vg.second_zero[j] - half_r)
                            * state[id]
                        + (mu_v * vg.first_plus[j] + diff_v * vg.second_plus[j])
                            * state[i * nv + j + 1];
                }
                if j > 0 && j < nv - 1 {
                    let va = [vg.first_minus[j], vg.first_zero[j], vg.first_plus[j]];
                    let cross = rho_sv * v;
                    for (di, &wx) in xa.iter().enumerate() {
                        for (dj, &wv) in va.iter().enumerate() {
                            a0[id] += cross * wx * wv * state[(i + di - 1) * nv + j + dj - 1];
                        }
                    }
                }
            }
        }
    };

    let mut op_x = TridiagOp1D::new(nx);
    let mut op_v = TridiagOp1D::new(nv);
    let mut col_rhs = vec![0.0; nx];
    let mut col_sol = vec![0.0; nx];
    let mut c_scratch_x = vec![0.0; nx];
    let mut c_scratch_v = vec![0.0; nv];

    let mut sweep_x = |rhs: &[f64], out: &mut [f64], s: f64, bc: (f64, f64)| {
        let half_r = 0.5 * spec.rate;
        for j in 0..nv {
            let v = vg.nodes[j];
            let mu_x = spec.rate - eff_div - 0.5 * v;
            op_x.lower[0] = 0.0;
            op_x.diag[0] = 0.0;
            op_x.upper[0] = 0.0;
            col_rhs[0] = bc.0;
            for i in 1..nx - 1 {
                op_x.lower[i] = mu_x * xg.first_minus[i] + 0.5 * v * xg.second_minus[i];
                op_x.diag[i] = mu_x * xg.first_zero[i] + 0.5 * v * xg.second_zero[i] - half_r;
                op_x.upper[i] = mu_x * xg.first_plus[i] + 0.5 * v * xg.second_plus[i];
                col_rhs[i] = rhs[i * nv + j];
            }
            op_x.lower[nx - 1] = 0.0;
            op_x.diag[nx - 1] = 0.0;
            op_x.upper[nx - 1] = 0.0;
            col_rhs[nx - 1] = bc.1;
            op_x.solve_implicit(&col_rhs, s, false, &mut col_sol, &mut c_scratch_x);
            for i in 0..nx {
                out[i * nv + j] = col_sol[i];
            }
        }
    };

    let mut sweep_v = |rhs: &[f64], out: &mut [f64], s: f64, bc: (f64, f64)| {
        let half_r = 0.5 * spec.rate;
        let half_sv2 = 0.5 * hp.sigma_v * hp.sigma_v;
        for j in 0..nv {
            out[j] = bc.0;
            out[(nx - 1) * nv + j] = bc.1;
        }
        let dv0 = vg.nodes[1] - vg.nodes[0];
        op_v.lower[0] = 0.0;
        op_v.diag[0] = -hp.kappa * hp.theta / dv0 - half_r;
        op_v.upper[0] = hp.kappa * hp.theta / dv0;
        for j in 1..nv - 1 {
            let v = vg.nodes[j];
            let mu_v = hp.kappa * (hp.theta - v);
            let diff_v = half_sv2 * v;
            op_v.lower[j] = mu_v * vg.first_minus[j] + diff_v * vg.second_minus[j];
            op_v.diag[j] = mu_v * vg.first_zero[j] + diff_v * vg.second_zero[j] - half_r;
            op_v.upper[j] = mu_v * vg.first_plus[j] + diff_v * vg.second_plus[j];
        }
        let dvm = vg.nodes[nv - 1] - vg.nodes[nv - 2];
        let mun = hp.kappa * (hp.theta - vg.nodes[nv - 1]);
        if mun < 0.0 {
            op_v.lower[nv - 1] = -mun / dvm;
            op_v.diag[nv - 1] = mun / dvm - half_r;
        } else {
            op_v.lower[nv - 1] = 0.0;
            op_v.diag[nv - 1] = -half_r;
        }
        op_v.upper[nv - 1] = 0.0;
        for i in 1..nx - 1 {
            op_v.solve_implicit(
                &rhs[i * nv..(i + 1) * nv],
                s,
                false,
                &mut out[i * nv..(i + 1) * nv],
                &mut c_scratch_v,
            );
        }
    };

    let mandatory: &[f64] = match &spec.exercise {
        FdExerciseStyle::Bermudan(d) => d.as_slice(),
        _ => &[],
    };
    let steps = build_aligned_time_steps(spec.expiry, spec.nt, mandatory, spec.rannacher_steps);
    let n2 = nx * nv;
    let mut a0 = vec![0.0; n2];
    let mut a1 = vec![0.0; n2];
    let mut a2 = vec![0.0; n2];
    let mut j_old = vec![0.0; n2];
    let mut a0_y2 = vec![0.0; n2];
    let mut a1_y2 = vec![0.0; n2];
    let mut a2_y2 = vec![0.0; n2];
    let mut j_new = vec![0.0; n2];
    let mut y0 = vec![0.0; n2];
    let mut tmp = vec![0.0; n2];
    let mut y1 = vec![0.0; n2];
    let mut y2 = vec![0.0; n2];
    let mut u_cand = vec![0.0; n2];
    let mut prev_u = u.clone();
    let mut last_dt = 1.0;

    let mcs_theta = (1.0_f64 / 3.0).max(hp.rho.abs() * (2.0 / 3.0));
    let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);
        let tau_from = spec.expiry - t_from;
        let tau_to = spec.expiry - t_to;
        let df_r = (-spec.rate * tau_to).exp();
        let df_q = (-spec.div * tau_to).exp();
        let bc_low = if spec.is_call {
            0.0
        } else if american {
            intrinsic[0].max((spec.strike * df_r - spot_nodes[0] * df_q).max(0.0))
        } else {
            (spec.strike * df_r - spot_nodes[0] * df_q).max(0.0)
        };
        let bc_high = if spec.is_call {
            let eur = (spot_nodes[nx - 1] * df_q - spec.strike * df_r).max(0.0);
            if american {
                eur.max(intrinsic[nx - 1])
            } else {
                eur
            }
        } else {
            0.0
        };
        let bc = (bc_low, bc_high);

        apply_heston_diff(&u, &mut a0, &mut a1, &mut a2);
        eval_jump_integral(&u, tau_from, &mut j_old);
        for k in 0..n2 {
            a0[k] += j_old[k];
        }

        let step_scheme = if is_damp {
            AdiScheme::Douglas
        } else {
            spec.scheme
        };
        let th = if is_damp {
            1.0
        } else if matches!(step_scheme, AdiScheme::ModifiedCraigSneyd) {
            mcs_theta
        } else {
            hv_theta
        };

        for k in 0..n2 {
            y0[k] = u[k] + h * (a0[k] + a1[k] + a2[k]);
            tmp[k] = y0[k] - th * h * a1[k];
        }
        sweep_x(&tmp, &mut y1, th * h, bc);
        for k in 0..n2 {
            tmp[k] = y1[k] - th * h * a2[k];
        }
        sweep_v(&tmp, &mut y2, th * h, bc);

        let ex_active = is_exercise_active(&spec.exercise, t_to, spec.expiry);
        if ex_active {
            for i in 1..nx - 1 {
                let ex = intrinsic[i];
                for j in 0..nv {
                    y2[i * nv + j] = y2[i * nv + j].max(ex);
                }
            }
        }

        let n_fp = if matches!(step_scheme, AdiScheme::Douglas) && spec.pide_iters <= 1 {
            0
        } else {
            spec.pide_iters.max(1)
        };
        if n_fp == 0 {
            u.copy_from_slice(&y2);
        } else {
            u_cand.copy_from_slice(&y2);
            for _ in 0..n_fp {
                apply_heston_diff(&u_cand, &mut a0_y2, &mut a1_y2, &mut a2_y2);
                eval_jump_integral(&u_cand, tau_to, &mut j_new);
                for k in 0..n2 {
                    a0_y2[k] += j_new[k];
                }
                match step_scheme {
                    AdiScheme::Douglas | AdiScheme::CraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y0[k] + 0.5 * h * (a0_y2[k] - a0[k]) - th * h * a1[k];
                        }
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0[k] + th * h * (a0_y2[k] - a0[k]) + (0.5 - th) * h * dl
                                - th * h * a1[k];
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0[k] + 0.5 * h * dl - th * h * a1_y2[k];
                        }
                    }
                }
                sweep_x(&tmp, &mut y1, th * h, bc);
                match step_scheme {
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2_y2[k];
                        }
                    }
                    _ => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2[k];
                        }
                    }
                }
                sweep_v(&tmp, &mut u_cand, th * h, bc);
                if ex_active {
                    for i in 1..nx - 1 {
                        let ex = intrinsic[i];
                        for j in 0..nv {
                            u_cand[i * nv + j] = u_cand[i * nv + j].max(ex);
                        }
                    }
                }
            }
            u.copy_from_slice(&u_cand);
        }
    }

    let (price, dx, dxx) = lagrange_2d_x_jet(&xg.nodes, &vg.nodes, &u, x0, hp.v0);
    let (prev_price, _, _) = lagrange_2d_x_jet(&xg.nodes, &vg.nodes, &prev_u, x0, hp.v0);
    Ok(FdValuation {
        price,
        delta: dx / spec.spot,
        gamma: (dxx - dx) / (spec.spot * spec.spot),
        theta: (prev_price - price) / last_dt,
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
    let f1 = a1 * s1 * (-q1 * expiry).exp();
    let f2 = a2 * s2 * (-q2 * expiry).exp();
    let var = (sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2).max(0.0) * expiry;
    if var <= 1e-24 {
        return Ok((f1 - f2).max(0.0));
    }
    Ok(black76_price(
        f1,
        f2,
        (var / expiry).sqrt(),
        expiry,
        1.0,
        true,
    ))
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
    if ![s1, s2, strike, rate, q1, q2, sigma1, sigma2, rho, expiry]
        .iter()
        .all(|v| v.is_finite())
        || s1 <= 0.0
        || s2 <= 0.0
        || strike < 0.0
        || sigma1 <= 0.0
        || sigma2 <= 0.0
        || rho.abs() > 1.0
        || expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid Stulz min-rainbow inputs",
        ));
    }
    if expiry == 0.0 {
        let m = s1.min(s2);
        return Ok(if is_call {
            (m - strike).max(0.0)
        } else {
            (strike - m).max(0.0)
        });
    }
    let pv_max0 = s2 * (-q2 * expiry).exp()
        + analytic_margrabe_exchange(s1, s2, 1.0, 1.0, q1, q2, sigma1, sigma2, rho, expiry)?;
    let pv_min0 = s1 * (-q1 * expiry).exp() + s2 * (-q2 * expiry).exp() - pv_max0;
    if strike == 0.0 {
        return Ok(if is_call { pv_min0.max(0.0) } else { 0.0 });
    }
    let sqrt_t = expiry.sqrt();
    let d11 =
        ((s1 / strike).ln() + (rate - q1 + 0.5 * sigma1 * sigma1) * expiry) / (sigma1 * sqrt_t);
    let d12 = d11 - sigma1 * sqrt_t;
    let d21 =
        ((s2 / strike).ln() + (rate - q2 + 0.5 * sigma2 * sigma2) * expiry) / (sigma2 * sqrt_t);
    let d22 = d21 - sigma2 * sqrt_t;

    let sig_ex2 = (sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2).max(0.0);
    let call_min = if sig_ex2 <= 1e-24 {
        // Degenerate identical Brownian driver with equal vol: S_i(T) = F_i * exp(-0.5*sig^2*T + sig*W_T)
        let f1 = s1 * ((rate - q1) * expiry).exp();
        let f2 = s2 * ((rate - q2) * expiry).exp();
        if f1 <= f2 {
            black_scholes_price(s1, strike, sigma1, expiry, rate, q1, true)
        } else {
            black_scholes_price(s2, strike, sigma2, expiry, rate, q2, true)
        }
    } else {
        let sig_ex = sig_ex2.sqrt();
        let rho1 = ((sigma1 - rho * sigma2) / sig_ex).clamp(-1.0, 1.0);
        let rho2 = ((sigma2 - rho * sigma1) / sig_ex).clamp(-1.0, 1.0);
        let y1 = ((s1 / s2).ln() + (q2 - q1 + 0.5 * sig_ex2) * expiry) / (sig_ex * sqrt_t);
        let y2 = ((s2 / s1).ln() + (q1 - q2 + 0.5 * sig_ex2) * expiry) / (sig_ex * sqrt_t);
        s1 * (-q1 * expiry).exp() * bivariate_normal_cdf(d11, -y1, -rho1)
            + s2 * (-q2 * expiry).exp() * bivariate_normal_cdf(d21, -y2, -rho2)
            - strike * (-rate * expiry).exp() * bivariate_normal_cdf(d12, d22, rho)
    };
    if is_call {
        Ok(call_min.max(0.0))
    } else {
        Ok((call_min - pv_min0 + strike * (-rate * expiry).exp()).max(0.0))
    }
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
    let call_min = analytic_2d_min_rainbow(
        s1, s2, strike, rate, q1, q2, sigma1, sigma2, rho, expiry, true,
    )?;
    if expiry == 0.0 {
        let m = s1.max(s2);
        return Ok(if is_call {
            (m - strike).max(0.0)
        } else {
            (strike - m).max(0.0)
        });
    }
    let pv_max0 = s2 * (-q2 * expiry).exp()
        + analytic_margrabe_exchange(s1, s2, 1.0, 1.0, q1, q2, sigma1, sigma2, rho, expiry)?;
    if strike == 0.0 {
        return Ok(if is_call { pv_max0.max(0.0) } else { 0.0 });
    }
    let c1 = black_scholes_price(s1, strike, sigma1, expiry, rate, q1, true);
    let c2 = black_scholes_price(s2, strike, sigma2, expiry, rate, q2, true);
    let call_max = (c1 + c2 - call_min).max(0.0);
    if is_call {
        Ok(call_max)
    } else {
        Ok((call_max - pv_max0 + strike * (-rate * expiry).exp()).max(0.0))
    }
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

/// Price a European, Bermudan, or American 2-asset basket, spread, rainbow, or exchange option
/// via 2D ADI (`Fd2dBlackScholesVanillaEngine`).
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
    spec.payoff.validate()?;
    validate_exercise(&spec.exercise)?;
    if spec.expiry == 0.0 {
        return Ok(FdValuation {
            price: spec.payoff.eval(spec.spot1, spec.spot2),
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let x1_0 = spec.spot1.ln();
    let x2_0 = spec.spot2.ln();
    let span1 = (5.5 * spec.sigma1 * spec.expiry.sqrt()
        + ((spec.rate - spec.q1) * spec.expiry).abs()
        + 0.5)
        .max(0.8);
    let span2 = (5.5 * spec.sigma2 * spec.expiry.sqrt()
        + ((spec.rate - spec.q2) * spec.expiry).abs()
        + 0.5)
        .max(0.8);

    let g1 = SinhGrid1D::new(spec.nx1, x1_0 - span1, x1_0 + span1, x1_0, 0.35);
    let g2 = SinhGrid1D::new(spec.nx2, x2_0 - span2, x2_0 + span2, x2_0, 0.35);
    let nx1 = g1.nodes.len();
    let nx2 = g2.nodes.len();
    let s1_nodes: Vec<f64> = g1.nodes.iter().map(|&x| x.exp()).collect();
    let s2_nodes: Vec<f64> = g2.nodes.iter().map(|&x| x.exp()).collect();

    // Symmetric S-space 4-point Gauss-Legendre 2D cell-averaging (smooths kinks with zero exp(x) Jensen bias!).
    let gl2 = [-0.5 / 3.0_f64.sqrt(), 0.5 / 3.0_f64.sqrt()];
    let mut u = vec![0.0; nx1 * nx2];
    let mut intrinsic = vec![0.0; nx1 * nx2];
    for i in 0..nx1 {
        let hs1 = if i == 0 || i == nx1 - 1 {
            0.0
        } else {
            (s1_nodes[i] - s1_nodes[i - 1]).min(s1_nodes[i + 1] - s1_nodes[i])
        };
        for j in 0..nx2 {
            let id = i * nx2 + j;
            intrinsic[id] = spec.payoff.eval(s1_nodes[i], s2_nodes[j]);
            if i == 0 || i == nx1 - 1 || j == 0 || j == nx2 - 1 {
                u[id] = intrinsic[id];
            } else {
                let hs2 = (s2_nodes[j] - s2_nodes[j - 1]).min(s2_nodes[j + 1] - s2_nodes[j]);
                let mut acc = 0.0;
                for &xi in &gl2 {
                    for &eta in &gl2 {
                        acc += spec
                            .payoff
                            .eval(s1_nodes[i] + hs1 * xi, s2_nodes[j] + hs2 * eta);
                    }
                }
                u[id] = 0.25 * acc;
            }
        }
    }

    let ds1_lo = s1_nodes[1] - s1_nodes[0];
    let ds1_hi = s1_nodes[nx1 - 1] - s1_nodes[nx1 - 2];
    let ds2_lo = s2_nodes[1] - s2_nodes[0];
    let ds2_hi = s2_nodes[nx2 - 1] - s2_nodes[nx2 - 2];
    let half_r = 0.5 * spec.rate;
    let half_v1 = 0.5 * spec.sigma1 * spec.sigma1;
    let half_v2 = 0.5 * spec.sigma2 * spec.sigma2;
    let mu1 = spec.rate - spec.q1 - half_v1;
    let mu2 = spec.rate - spec.q2 - half_v2;
    let cross = spec.rho * spec.sigma1 * spec.sigma2;

    let apply_2dbs = |state: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]| {
        a0.fill(0.0);
        a1.fill(0.0);
        a2.fill(0.0);

        for j in 0..nx2 {
            let c1_0 = (spec.rate - spec.q1) * s1_nodes[0] / ds1_lo;
            a1[j] = c1_0 * (state[nx2 + j] - state[j]) - half_r * state[j];
            let id_hi = (nx1 - 1) * nx2 + j;
            let c1_n = (spec.rate - spec.q1) * s1_nodes[nx1 - 1] / ds1_hi;
            a1[id_hi] = c1_n * (state[id_hi] - state[(nx1 - 2) * nx2 + j]) - half_r * state[id_hi];
            for i in 1..nx1 - 1 {
                let id = i * nx2 + j;
                a1[id] = (mu1 * g1.first_minus[i] + half_v1 * g1.second_minus[i])
                    * state[(i - 1) * nx2 + j]
                    + (mu1 * g1.first_zero[i] + half_v1 * g1.second_zero[i] - half_r) * state[id]
                    + (mu1 * g1.first_plus[i] + half_v1 * g1.second_plus[i])
                        * state[(i + 1) * nx2 + j];
            }
        }

        for i in 0..nx1 {
            let row = i * nx2;
            let c2_0 = (spec.rate - spec.q2) * s2_nodes[0] / ds2_lo;
            a2[row] = c2_0 * (state[row + 1] - state[row]) - half_r * state[row];
            let id_hi = row + nx2 - 1;
            let c2_n = (spec.rate - spec.q2) * s2_nodes[nx2 - 1] / ds2_hi;
            a2[id_hi] = c2_n * (state[id_hi] - state[id_hi - 1]) - half_r * state[id_hi];
            for j in 1..nx2 - 1 {
                let id = row + j;
                a2[id] = (mu2 * g2.first_minus[j] + half_v2 * g2.second_minus[j]) * state[id - 1]
                    + (mu2 * g2.first_zero[j] + half_v2 * g2.second_zero[j] - half_r) * state[id]
                    + (mu2 * g2.first_plus[j] + half_v2 * g2.second_plus[j]) * state[id + 1];
            }
        }

        if cross.abs() > 0.0 {
            for i in 1..nx1 - 1 {
                let xa = [g1.first_minus[i], g1.first_zero[i], g1.first_plus[i]];
                for j in 1..nx2 - 1 {
                    let id = i * nx2 + j;
                    let ya = [g2.first_minus[j], g2.first_zero[j], g2.first_plus[j]];
                    for (di, &wx) in xa.iter().enumerate() {
                        for (dj, &wy) in ya.iter().enumerate() {
                            a0[id] += cross * wx * wy * state[(i + di - 1) * nx2 + j + dj - 1];
                        }
                    }
                }
            }
        }
    };

    let mut op1 = TridiagOp1D::new(nx1);
    let mut op2 = TridiagOp1D::new(nx2);
    let c1_0 = (spec.rate - spec.q1) * s1_nodes[0] / ds1_lo;
    op1.lower[0] = 0.0;
    op1.diag[0] = -c1_0 - half_r;
    op1.upper[0] = c1_0;
    for i in 1..nx1 - 1 {
        op1.lower[i] = mu1 * g1.first_minus[i] + half_v1 * g1.second_minus[i];
        op1.diag[i] = mu1 * g1.first_zero[i] + half_v1 * g1.second_zero[i] - half_r;
        op1.upper[i] = mu1 * g1.first_plus[i] + half_v1 * g1.second_plus[i];
    }
    let c1_n = (spec.rate - spec.q1) * s1_nodes[nx1 - 1] / ds1_hi;
    op1.lower[nx1 - 1] = -c1_n;
    op1.diag[nx1 - 1] = c1_n - half_r;
    op1.upper[nx1 - 1] = 0.0;

    let c2_0 = (spec.rate - spec.q2) * s2_nodes[0] / ds2_lo;
    op2.lower[0] = 0.0;
    op2.diag[0] = -c2_0 - half_r;
    op2.upper[0] = c2_0;
    for j in 1..nx2 - 1 {
        op2.lower[j] = mu2 * g2.first_minus[j] + half_v2 * g2.second_minus[j];
        op2.diag[j] = mu2 * g2.first_zero[j] + half_v2 * g2.second_zero[j] - half_r;
        op2.upper[j] = mu2 * g2.first_plus[j] + half_v2 * g2.second_plus[j];
    }
    let c2_n = (spec.rate - spec.q2) * s2_nodes[nx2 - 1] / ds2_hi;
    op2.lower[nx2 - 1] = -c2_n;
    op2.diag[nx2 - 1] = c2_n - half_r;
    op2.upper[nx2 - 1] = 0.0;

    let mut col_rhs = vec![0.0; nx1];
    let mut col_sol = vec![0.0; nx1];
    let mut c_scratch_1 = vec![0.0; nx1];
    let mut c_scratch_2 = vec![0.0; nx2];

    let mut sweep_1 = |rhs: &[f64], out: &mut [f64], s: f64| {
        for j in 0..nx2 {
            for i in 0..nx1 {
                col_rhs[i] = rhs[i * nx2 + j];
            }
            op1.solve_implicit(&col_rhs, s, false, &mut col_sol, &mut c_scratch_1);
            for i in 0..nx1 {
                out[i * nx2 + j] = col_sol[i];
            }
        }
    };
    let mut sweep_2 = |rhs: &[f64], out: &mut [f64], s: f64| {
        for i in 0..nx1 {
            op2.solve_implicit(
                &rhs[i * nx2..(i + 1) * nx2],
                s,
                false,
                &mut out[i * nx2..(i + 1) * nx2],
                &mut c_scratch_2,
            );
        }
    };

    let mandatory: &[f64] = match &spec.exercise {
        FdExerciseStyle::Bermudan(d) => d.as_slice(),
        _ => &[],
    };
    let steps = build_aligned_time_steps(spec.expiry, spec.nt, mandatory, spec.rannacher_steps);
    let n2 = nx1 * nx2;
    let mut a0 = vec![0.0; n2];
    let mut a1 = vec![0.0; n2];
    let mut a2 = vec![0.0; n2];
    let mut a0_y2 = vec![0.0; n2];
    let mut a1_y2 = vec![0.0; n2];
    let mut a2_y2 = vec![0.0; n2];
    let mut y0 = vec![0.0; n2];
    let mut tmp = vec![0.0; n2];
    let mut y1 = vec![0.0; n2];
    let mut y2 = vec![0.0; n2];
    let mut prev_u = u.clone();
    let mut last_dt = 1.0;

    let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);
        let th = if is_damp { 1.0 } else { hv_theta };
        let step_scheme = if is_damp {
            AdiScheme::Douglas
        } else {
            spec.scheme
        };

        apply_2dbs(&u, &mut a0, &mut a1, &mut a2);
        for k in 0..n2 {
            y0[k] = u[k] + h * (a0[k] + a1[k] + a2[k]);
            tmp[k] = y0[k] - th * h * a1[k];
        }
        sweep_1(&tmp, &mut y1, th * h);
        for k in 0..n2 {
            tmp[k] = y1[k] - th * h * a2[k];
        }
        sweep_2(&tmp, &mut y2, th * h);

        match step_scheme {
            AdiScheme::Douglas => u.copy_from_slice(&y2),
            _ => {
                apply_2dbs(&y2, &mut a0_y2, &mut a1_y2, &mut a2_y2);
                match step_scheme {
                    AdiScheme::CraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y0[k] + 0.5 * h * (a0_y2[k] - a0[k]) - th * h * a1[k];
                        }
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0[k] + th * h * (a0_y2[k] - a0[k]) + (0.5 - th) * h * dl
                                - th * h * a1[k];
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                            tmp[k] = y0[k] + 0.5 * h * dl - th * h * a1_y2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_1(&tmp, &mut y1, th * h);
                match step_scheme {
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2_y2[k];
                        }
                    }
                    AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            tmp[k] = y1[k] - th * h * a2[k];
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_2(&tmp, &mut u, th * h);
            }
        }

        if is_exercise_active(&spec.exercise, t_to, spec.expiry) {
            for k in 0..n2 {
                u[k] = u[k].max(intrinsic[k]);
            }
        }
    }

    // Extract price, total portfolio delta (dV/dS1 + dV/dS2 as in QuantLib Fd2dBlackScholesVanillaEngine), and theta.
    let (price, dx1, dxx1) = lagrange_2d_x_jet(&g1.nodes, &g2.nodes, &u, x1_0, x2_0);
    // Also evaluate derivative along x2 by transposing local 3x3 patch.
    let ix1 = g1.nodes.partition_point(|&nd| nd < x1_0).clamp(1, nx1 - 2);
    let ix2 = g2.nodes.partition_point(|&nd| nd < x2_0).clamp(1, nx2 - 2);
    let mut sub_u_t = [0.0; 9];
    for a in 0..3 {
        for b in 0..3 {
            sub_u_t[b * 3 + a] = u[(ix1 + a - 1) * nx2 + (ix2 + b - 1)];
        }
    }
    let (_, dx2, dxx2) = lagrange_2d_x_jet(
        &g2.nodes[ix2 - 1..=ix2 + 1],
        &g1.nodes[ix1 - 1..=ix1 + 1],
        &sub_u_t,
        x2_0,
        x1_0,
    );
    let delta1 = dx1 / spec.spot1;
    let delta2 = dx2 / spec.spot2;
    let gamma1 = (dxx1 - dx1) / (spec.spot1 * spec.spot1);
    let gamma2 = (dxx2 - dx2) / (spec.spot2 * spec.spot2);
    let prev_price = interp_quadratic_2d(&g1.nodes, &g2.nodes, &prev_u, x1_0, x2_0);

    Ok(FdValuation {
        price,
        delta: delta1 + delta2,
        gamma: gamma1 + gamma2,
        theta: (prev_price - price) / last_dt,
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

/// Price a Black–Scholes Shout option where the holder may "shout" once at $t^* \in [0, T]$,
/// locking in discounted intrinsic $e^{-r(T-t^*)}(S_{t^*} - K)$ (for call) or $e^{-r(T-t^*)}(K - S_{t^*})$
/// (for put) plus an at-the-money European option struck at $S_{t^*}$ (`FdBlackScholesShoutEngine`).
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
    validate_exercise(&spec.exercise)?;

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
            let cond = if include_eq {
                td >= t - 1e-12
            } else {
                td > t + 1e-12
            };
            if cond && td <= spec.expiry + 1e-12 {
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
        let p = if spec.is_call {
            (spec.spot - spec.strike).max(0.0)
        } else {
            (spec.strike - spec.spot).max(0.0)
        };
        return Ok(FdValuation {
            price: p,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let x0 = s0_diffused.ln();
    let focus_k = spec.strike.max(s0_diffused * 0.25).ln();
    let span = (5.5 * spec.sigma * spec.expiry.sqrt()
        + ((spec.rate - spec.div) * spec.expiry).abs()
        + (x0 - focus_k).abs()
        + 0.5)
        .max(0.8);
    let grid = SinhGrid1D::new(
        spec.nx,
        x0.min(focus_k) - span,
        x0.max(focus_k) + span,
        focus_k,
        0.12,
    );
    let nx = grid.nodes.len();
    let s_nodes: Vec<f64> = grid.nodes.iter().map(|&x| x.exp()).collect();

    // Shout inner value at diffused state s_t and physical time t (QuantLib FdmShoutLogInnerValueCalculator):
    let shout_inner = |s_t: f64, t: f64, include_eq_div: bool| -> f64 {
        let tau = (spec.expiry - t).max(0.0);
        let df_r = (-spec.rate * tau).exp();
        let df_q = (-spec.div * tau).exp();
        let fwd = s_t * df_q / df_r;
        let atm_npv = if tau <= 1e-14 {
            0.0
        } else {
            black76_price(fwd, s_t, spec.sigma, tau, df_r, spec.is_call)
        };
        let quoted_spot = s_t - div_adj_at(t, include_eq_div);
        let intrinsic = if spec.is_call {
            quoted_spot - spec.strike
        } else {
            spec.strike - quoted_spot
        };
        (atm_npv + intrinsic * df_r).max(0.0)
    };

    // Terminal value at t = expiry:
    let mut u = vec![0.0; nx];
    for i in 0..nx {
        u[i] = shout_inner(s_nodes[i], spec.expiry, false);
    }

    let mut mandatory = Vec::new();
    if let FdExerciseStyle::Bermudan(d) = &spec.exercise {
        mandatory.extend_from_slice(d);
    }
    for &(td, _) in &spec.cash_dividends {
        if td > 0.0 && td < spec.expiry {
            mandatory.push(td);
        }
    }
    let damp = match spec.scheme {
        Fd1dScheme::TrBdf2 => 1,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => rannacher_steps,
    };
    let steps = build_aligned_time_steps(spec.expiry, spec.nt, &mandatory, damp);

    let ds_lo = s_nodes[1] - s_nodes[0];
    let ds_hi = s_nodes[nx - 1] - s_nodes[nx - 2];
    let half_v = 0.5 * spec.sigma * spec.sigma;
    let mu = spec.rate - spec.div - half_v;

    let mut op = TridiagOp1D::new(nx);
    let c0 = (spec.rate - spec.div) * s_nodes[0] / ds_lo;
    op.lower[0] = 0.0;
    op.diag[0] = -c0 - spec.rate;
    op.upper[0] = c0;
    for i in 1..nx - 1 {
        op.lower[i] = mu * grid.first_minus[i] + half_v * grid.second_minus[i];
        op.diag[i] = mu * grid.first_zero[i] + half_v * grid.second_zero[i] - spec.rate;
        op.upper[i] = mu * grid.first_plus[i] + half_v * grid.second_plus[i];
    }
    let cn = (spec.rate - spec.div) * s_nodes[nx - 1] / ds_hi;
    op.lower[nx - 1] = -cn;
    op.diag[nx - 1] = cn - spec.rate;
    op.upper[nx - 1] = 0.0;

    let trbdf2 = TrBdf2Stepper::default();
    let mut lu = vec![0.0; nx];
    let mut rhs = vec![0.0; nx];
    let mut next_u = vec![0.0; nx];
    let mut c_scratch = vec![0.0; nx];
    let mut prev_u = u.clone();
    let mut last_dt = 1.0;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);

        if is_damp {
            op.solve_implicit(&u, h, false, &mut next_u, &mut c_scratch);
            std::mem::swap(&mut u, &mut next_u);
        } else {
            match spec.scheme {
                Fd1dScheme::TrBdf2 => {
                    trbdf2.step_1d(&mut u, h, &op)?;
                }
                Fd1dScheme::CrankNicolsonRannacher { .. } => {
                    op.apply_into(&u, &mut lu);
                    for i in 0..nx {
                        rhs[i] = u[i] + 0.5 * h * lu[i];
                    }
                    op.solve_implicit(&rhs, 0.5 * h, false, &mut next_u, &mut c_scratch);
                    std::mem::swap(&mut u, &mut next_u);
                }
            }
        }

        if is_exercise_active(&spec.exercise, t_to, spec.expiry) {
            // Check both ex-dividend (t_to^+) and cum-dividend (t_to^-) if t_to coincides with a cash dividend!
            let is_div_knot = spec
                .cash_dividends
                .iter()
                .any(|&(td, _)| (td - t_to).abs() <= 1e-10 * spec.expiry.max(1.0));
            for i in 0..nx {
                let mut obs = shout_inner(s_nodes[i], t_to, true);
                if is_div_knot {
                    obs = obs.max(shout_inner(s_nodes[i], t_to, false));
                }
                u[i] = u[i].max(obs);
            }
        }
    }

    let (price, dx, dxx) = lagrange_1d_jet(&grid.nodes, &u, x0);
    let (prev_price, _, _) = lagrange_1d_jet(&grid.nodes, &prev_u, x0);
    Ok(FdValuation {
        price,
        delta: dx / s0_diffused,
        gamma: (dxx - dx) / (s0_diffused * s0_diffused),
        theta: (prev_price - price) / last_dt,
    })
}
