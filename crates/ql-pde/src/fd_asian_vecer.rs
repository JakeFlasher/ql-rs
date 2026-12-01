//! Genuine Večer (2001, 2002) 1-Dimensional PDE Engine for Continuous and Discrete
//! Arithmetic Average-Price and Average-Strike Asian Options (Newly Started & Seasoned,
//! European & Early-Exercise), paired with `FdBlackScholesAsianEngine` for early-exercise
//! fixed-strike arithmetic Asians.

use crate::fd_models_ext::{Fd1dScheme, FdExerciseStyle};
use crate::fokker_planck_and_slv::{TrBdf2Stepper, TridiagOp1D};
use crate::{PdeError, SinhGrid1D};

/// Averaging schedule for arithmetic Asian options (continuous window or discrete fixings,
/// supporting both newly started and seasoned in-progress averages).
#[derive(Clone, Debug, PartialEq)]
pub enum AsianAveragingSchedule {
    /// Continuous arithmetic average $\frac{1}{T_2 - T_1} \int_{T_1}^{T_2} S_u \, du$:
    /// - Newly started: `start_time >= 0.0`, `start_time < end_time <= expiry`.
    /// - Seasoned in-progress: `start_time < 0.0 < end_time <= expiry`, where `-start_time`
    ///   is the elapsed averaging time and `current_average` is the realized average on `[start_time, 0]`.
    Continuous {
        start_time: f64,
        end_time: f64,
        current_average: f64,
    },
    /// Discrete arithmetic average $\frac{1}{N}\left(\text{running\_accumulator} + \sum_{k=1}^m S_{t_k}\right)$
    /// where $N = \text{past\_fixings} + m$ and $t_k \in [0, T]$.
    Discrete {
        fixing_times: Vec<f64>,
        running_accumulator: f64,
        past_fixings: usize,
    },
}

/// Strike convention for arithmetic Asian options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AsianStrikeType {
    /// Fixed-strike (average-price) Asian: Call $(A_T - K)^+$, Put $(K - A_T)^+$.
    AveragePrice { strike: f64 },
    /// Floating-strike (average-strike) Asian: Call $(S_T - \kappa A_T)^+$, Put $(\kappa A_T - S_T)^+$
    /// (standard floating-strike uses `strike_gearing = 1.0`).
    AverageStrike { strike_gearing: f64 },
}

/// Specification for Večer 1D PDE / `FdBlackScholesAsianEngine` arithmetic Asian pricing.
#[derive(Clone, Debug, PartialEq)]
pub struct VecerAsianSpec {
    pub spot: f64,
    pub rate: f64,
    pub div: f64,
    pub sigma: f64,
    pub expiry: f64,
    pub is_call: bool,
    pub strike_type: AsianStrikeType,
    pub averaging: AsianAveragingSchedule,
    pub exercise: FdExerciseStyle,
    pub scheme: Fd1dScheme,
    pub nz: usize,
    pub nt: usize,
}

impl Default for VecerAsianSpec {
    fn default() -> Self {
        Self {
            spot: 100.0,
            rate: 0.05,
            div: 0.0,
            sigma: 0.25,
            expiry: 1.0,
            is_call: true,
            strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
            averaging: AsianAveragingSchedule::Continuous {
                start_time: 0.0,
                end_time: 1.0,
                current_average: 0.0,
            },
            exercise: FdExerciseStyle::European,
            scheme: Fd1dScheme::TrBdf2,
            nz: 401,
            nt: 250,
        }
    }
}

/// Valuation report from [`price_vecer_asian`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VecerAsianResult {
    pub price: f64,
    pub delta: f64,
    pub gamma: f64,
    /// Initial Večer wealth-to-spot state $Z_0 = X_0 / S_0$.
    pub vecer_z0: f64,
    /// Risk-neutral expected terminal arithmetic average $\mathbb{E}^{\mathbb{Q}}[A_T]$.
    pub expected_average: f64,
}

#[inline]
fn exprel_f64(x: f64) -> f64 {
    if x.abs() < 1e-5 {
        1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0))
    } else {
        x.exp_m1() / x
    }
}

/// Internal parsed representation of any continuous or discrete (newly started or seasoned)
/// arithmetic averaging measure $A_T = A_{\text{past}} + w_0 S_0 + \int_{(0, T]} S_u \, \nu(du)$.
struct ParsedMeasure {
    /// Known contribution from strictly past observations ($t < 0$).
    a_past: f64,
    /// Elapsed weight strictly before $t = 0$ (normalized so total weight at $T$ is 1.0).
    w_past: f64,
    /// Weight fixed right at $t = 0$ (if a discrete fixing lands on $t_k == 0$).
    w_zero: f64,
    /// Strictly positive discrete future fixings $(t_k, w_k)$ sorted by $t_k \in (0, T]$, if discrete.
    discrete_future: Vec<(f64, f64)>,
    /// Continuous future window $(t_a, t_b, \text{density})$ with $0 \le t_a < t_b \le T$, if continuous.
    continuous_future: Option<(f64, f64, f64)>,
}

impl ParsedMeasure {
    fn from_spec(spec: &VecerAsianSpec) -> Result<Self, PdeError> {
        match &spec.averaging {
            AsianAveragingSchedule::Continuous {
                start_time,
                end_time,
                current_average,
            } => {
                if !start_time.is_finite()
                    || !end_time.is_finite()
                    || !current_average.is_finite()
                    || *end_time <= *start_time
                    || *end_time > spec.expiry + 1e-12
                {
                    return Err(PdeError::InvalidParameters(
                        "invalid continuous Asian averaging window",
                    ));
                }
                if *start_time < 0.0 && *current_average < 0.0 {
                    return Err(PdeError::InvalidParameters(
                        "seasoned continuous Asian requires current_average >= 0",
                    ));
                }
                let total_len = end_time - start_time;
                if *end_time <= 0.0 {
                    return Ok(Self {
                        a_past: *current_average,
                        w_past: 1.0,
                        w_zero: 0.0,
                        discrete_future: Vec::new(),
                        continuous_future: None,
                    });
                }
                let elapsed = (-*start_time).max(0.0);
                let w_past = elapsed / total_len;
                let a_past = if elapsed > 0.0 {
                    w_past * *current_average
                } else {
                    0.0
                };
                let t_a = start_time.max(0.0);
                let t_b = end_time.min(spec.expiry);
                let cont = if t_b > t_a {
                    Some((t_a, t_b, 1.0 / total_len))
                } else {
                    None
                };
                Ok(Self {
                    a_past,
                    w_past,
                    w_zero: 0.0,
                    discrete_future: Vec::new(),
                    continuous_future: cont,
                })
            }
            AsianAveragingSchedule::Discrete {
                fixing_times,
                running_accumulator,
                past_fixings,
            } => {
                if !running_accumulator.is_finite() || *running_accumulator < 0.0 {
                    return Err(PdeError::InvalidParameters(
                        "invalid discrete Asian running_accumulator",
                    ));
                }
                if *past_fixings == 0 && *running_accumulator > 0.0 {
                    return Err(PdeError::InvalidParameters(
                        "running_accumulator > 0 requires past_fixings > 0",
                    ));
                }
                let total_n = past_fixings + fixing_times.len();
                if total_n == 0 {
                    return Err(PdeError::InvalidParameters(
                        "discrete Asian requires at least one fixing",
                    ));
                }
                for &tk in fixing_times {
                    if !tk.is_finite() || tk < -1e-12 || tk > spec.expiry + 1e-12 {
                        return Err(PdeError::InvalidParameters(
                            "discrete fixing time outside [0, expiry]",
                        ));
                    }
                }
                let w_each = 1.0 / total_n as f64;
                let a_past = *running_accumulator * w_each;
                let w_past = *past_fixings as f64 * w_each;

                let mut w_zero = 0.0;
                let mut fut = Vec::with_capacity(fixing_times.len());
                for &tk in fixing_times {
                    let t_clamped = tk.clamp(0.0, spec.expiry);
                    if t_clamped <= 1e-14 {
                        w_zero += w_each;
                    } else {
                        fut.push((t_clamped, w_each));
                    }
                }
                fut.sort_by(|a, b| a.0.total_cmp(&b.0));
                // Merge duplicate timestamps if any.
                let mut merged: Vec<(f64, f64)> = Vec::with_capacity(fut.len());
                for (t, w) in fut {
                    if let Some(last) = merged.last_mut()
                        && (t - last.0).abs() <= 1e-13
                    {
                        last.1 += w;
                        continue;
                    }
                    merged.push((t, w));
                }
                Ok(Self {
                    a_past,
                    w_past,
                    w_zero,
                    discrete_future: merged,
                    continuous_future: None,
                })
            }
        }
    }

    /// Večer's replication share-holding $\alpha(t) = \int_{(t, T]} e^{-d(u - t) - r(T - u)} \, \nu(du)$
    /// for $t \in [0, T]$. Note that for discrete fixings $\alpha(t)$ is right-continuous
    /// (`include_at_t = false` evaluates $\alpha(t^+)$; `include_at_t = true` evaluates $\alpha(t^-)$).
    fn alpha(&self, t: f64, expiry: f64, rate: f64, div: f64, include_at_t: bool) -> f64 {
        if t >= expiry {
            return if include_at_t {
                self.discrete_future
                    .iter()
                    .filter(|&&(tk, _)| (tk - expiry).abs() <= 1e-13)
                    .map(|&(_, wk)| wk)
                    .sum()
            } else {
                0.0
            };
        }
        let mut sum = 0.0;
        if let Some((t_a, t_b, dens)) = self.continuous_future
            && t < t_b
        {
            let lo = t.max(t_a);
            let len = t_b - lo;
            let carry = rate - div;
            // Integral_{lo}^{t_b} exp(-div*(u - t) - rate*(expiry - u)) du
            // = exp(-div*(lo - t) - rate*(expiry - lo)) * Integral_0^{len} exp((rate - div)*s) ds
            let pref = (-div * (lo - t) - rate * (expiry - lo)).exp();
            sum += dens * pref * len * exprel_f64(carry * len);
        }
        for &(tk, wk) in &self.discrete_future {
            let take = if include_at_t {
                tk >= t - 1e-13
            } else {
                tk > t + 1e-13
            };
            if take {
                sum += wk * (-div * (tk - t) - rate * (expiry - tk)).exp();
            }
        }
        sum
    }

    /// Total weight $W_t = w_{\text{past}} + w_0 + \nu((0, t])$ accumulated up to time $t$ (inclusive).
    fn elapsed_weight(&self, t: f64) -> f64 {
        let mut w = self.w_past + self.w_zero;
        if let Some((t_a, t_b, dens)) = self.continuous_future
            && t > t_a
        {
            w += dens * (t.min(t_b) - t_a);
        }
        for &(tk, wk) in &self.discrete_future {
            if tk <= t + 1e-13 {
                w += wk;
            }
        }
        w
    }

    /// Risk-neutral expected terminal average $\mathbb{E}^{\mathbb{Q}}[A_T]$ at $t = 0$.
    fn expected_average(&self, spot: f64, expiry: f64, rate: f64, div: f64) -> f64 {
        self.a_past
            + self.w_zero * spot
            + spot * (rate * expiry).exp() * self.alpha(0.0, expiry, rate, div, false)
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

/// Price a continuous or discrete, newly started or seasoned, average-price or average-strike
/// arithmetic Asian option using Večer's (2001, 2002) exact 1-dimensional PDE reduction
/// (and `FdBlackScholesAsianEngine` 2D $(x, A)$ rollback for early-exercise fixed-strike options).
pub fn price_vecer_asian(spec: &VecerAsianSpec) -> Result<VecerAsianResult, PdeError> {
    if ![spec.spot, spec.rate, spec.div, spec.sigma, spec.expiry]
        .iter()
        .all(|v| v.is_finite())
        || spec.spot <= 0.0
        || spec.sigma <= 0.0
        || spec.expiry < 0.0
    {
        return Err(PdeError::InvalidParameters(
            "invalid VecerAsianSpec market inputs",
        ));
    }
    match spec.strike_type {
        AsianStrikeType::AveragePrice { strike } => {
            if !strike.is_finite() || strike < 0.0 {
                return Err(PdeError::InvalidParameters("negative Asian strike"));
            }
        }
        AsianStrikeType::AverageStrike { strike_gearing } => {
            if !strike_gearing.is_finite() || strike_gearing <= 0.0 {
                return Err(PdeError::InvalidParameters(
                    "non-positive Asian strike gearing",
                ));
            }
        }
    }
    if spec.nz < 21 || spec.nt < 4 {
        return Err(PdeError::InvalidGrid);
    }
    if let FdExerciseStyle::Bermudan(dates) = &spec.exercise
        && dates.iter().any(|d| !d.is_finite() || *d < 0.0)
    {
        return Err(PdeError::InvalidParameters(
            "invalid Bermudan exercise dates",
        ));
    }

    let measure = ParsedMeasure::from_spec(spec)?;
    let expected_avg = measure.expected_average(spec.spot, spec.expiry, spec.rate, spec.div);

    // Handle expiry == 0 or fully seasoned deterministic average cleanly.
    if spec.expiry == 0.0 {
        let a_now = measure.a_past + measure.w_zero * spec.spot;
        let p = match spec.strike_type {
            AsianStrikeType::AveragePrice { strike } => {
                if spec.is_call {
                    (a_now - strike).max(0.0)
                } else {
                    (strike - a_now).max(0.0)
                }
            }
            AsianStrikeType::AverageStrike { strike_gearing } => {
                if spec.is_call {
                    (spec.spot - strike_gearing * a_now).max(0.0)
                } else {
                    (strike_gearing * a_now - spec.spot).max(0.0)
                }
            }
        };
        return Ok(VecerAsianResult {
            price: p,
            delta: 0.0,
            gamma: 0.0,
            vecer_z0: a_now / spec.spot,
            expected_average: a_now,
        });
    }

    // Early-exercise Fixed-Strike (AveragePrice) with K > 0 is non-homogeneous in (S_t, A_t)
    // at intermediate times t < T; dispatch to exact 2D (x, A) FdBlackScholesAsianEngine!
    if let AsianStrikeType::AveragePrice { strike } = spec.strike_type
        && !matches!(spec.exercise, FdExerciseStyle::European)
        && strike > 0.0
    {
        return price_early_exercise_fixed_strike_2d(spec, &measure, expected_avg);
    }

    // -------------------------------------------------------------------------
    // Exact 1-Dimensional Večer (2001, 2002) PDE in Z_t = X_t / S_t:
    //   -du/dt = div * Z * u_Z + 0.5 * sigma^2 * (Z - alpha(t))^2 * u_ZZ - div * u
    // -------------------------------------------------------------------------
    let df_r = (-spec.rate * spec.expiry).exp();
    let alpha0 = measure.alpha(0.0, spec.expiry, spec.rate, spec.div, false);
    let alpha_tilde0 = alpha0 + df_r * measure.w_zero;

    let (c0_const, kink_z) = match spec.strike_type {
        AsianStrikeType::AveragePrice { strike } => (df_r * (measure.a_past - strike), 0.0),
        AsianStrikeType::AverageStrike { strike_gearing } => {
            (df_r * measure.a_past, 1.0 / strike_gearing)
        }
    };
    let z0 = alpha_tilde0 + c0_const / spec.spot;

    // If no future randomness remains in A_T (fully seasoned before t = 0) and AveragePrice:
    if measure.continuous_future.is_none()
        && measure.discrete_future.is_empty()
        && matches!(spec.strike_type, AsianStrikeType::AveragePrice { .. })
    {
        let a_det = measure.a_past + measure.w_zero * spec.spot;
        let AsianStrikeType::AveragePrice { strike } = spec.strike_type else {
            unreachable!()
        };
        let pay = if spec.is_call {
            (a_det - strike).max(0.0)
        } else {
            (strike - a_det).max(0.0)
        };
        return Ok(VecerAsianResult {
            price: df_r * pay,
            delta: if measure.w_zero > 0.0 {
                if spec.is_call && a_det > strike {
                    df_r * measure.w_zero
                } else if !spec.is_call && a_det < strike {
                    -df_r * measure.w_zero
                } else {
                    0.0
                }
            } else {
                0.0
            },
            gamma: 0.0,
            vecer_z0: z0,
            expected_average: expected_avg,
        });
    }

    // Build SinhGrid1D concentrated around kink_z, spanning well beyond [z0, kink_z, alpha0].
    let vol_scale = (spec.sigma * spec.expiry.sqrt() * ((z0 - alpha0).abs() + 0.5 * alpha0.abs()))
        .max(0.15 * spec.sigma * spec.expiry.sqrt());
    let half_span = (5.0 * vol_scale + (z0 - kink_z).abs() + 0.35).max(0.8);
    let z_min = z0.min(kink_z) - half_span;
    let z_max = z0.max(kink_z) + half_span;
    let c_sinh = (0.03 * vol_scale.max(0.25)).max(0.008);
    let grid = SinhGrid1D::new(spec.nz, z_min, z_max, kink_z, c_sinh);
    let z_nodes = &grid.nodes;
    let nz = z_nodes.len();

    // Symmetric cell-averaged terminal payoff u(T, Z) around kink_z (zero stretching Jensen bias!).
    let mut u = vec![0.0; nz];
    let term_payoff = |z: f64| -> f64 {
        match spec.strike_type {
            AsianStrikeType::AveragePrice { .. } => {
                if spec.is_call {
                    z.max(0.0)
                } else {
                    (-z).max(0.0)
                }
            }
            AsianStrikeType::AverageStrike { strike_gearing } => {
                if spec.is_call {
                    (1.0 - strike_gearing * z).max(0.0)
                } else {
                    (strike_gearing * z - 1.0).max(0.0)
                }
            }
        }
    };

    for i in 0..nz {
        if i == 0 || i == nz - 1 {
            u[i] = term_payoff(z_nodes[i]);
        } else {
            let hz = (z_nodes[i] - z_nodes[i - 1])
                .min(z_nodes[i + 1] - z_nodes[i])
                .max(1e-14);
            let zl = z_nodes[i] - 0.5 * hz;
            let zr = z_nodes[i] + 0.5 * hz;
            if zl < kink_z && zr > kink_z {
                let i_left = 0.5 * (term_payoff(zl) + term_payoff(kink_z)) * (kink_z - zl);
                let i_right = 0.5 * (term_payoff(kink_z) + term_payoff(zr)) * (zr - kink_z);
                u[i] = (i_left + i_right) / hz;
            } else {
                u[i] = term_payoff(z_nodes[i]);
            }
        }
    }

    // Mandatory time-grid knots: all discrete fixing dates, continuous window endpoints, and Bermudan dates!
    let mut knots = Vec::new();
    for &(tk, _) in &measure.discrete_future {
        if tk > 0.0 && tk < spec.expiry {
            knots.push(tk);
        }
    }
    if let Some((t_a, t_b, _)) = measure.continuous_future {
        if t_a > 0.0 && t_a < spec.expiry {
            knots.push(t_a);
        }
        if t_b > 0.0 && t_b < spec.expiry {
            knots.push(t_b);
        }
    }
    if let FdExerciseStyle::Bermudan(dates) = &spec.exercise {
        for &d in dates {
            if d > 0.0 && d < spec.expiry {
                knots.push(d);
            }
        }
    }

    // TR-BDF2 is L-stable 2nd-order so needs zero first-order Backward Euler damping steps.
    let damp = match spec.scheme {
        Fd1dScheme::TrBdf2 => 0,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => rannacher_steps.max(1),
    };
    let steps = build_vecer_steps(spec.expiry, spec.nt, &knots, damp);

    let dz_lo = z_nodes[1] - z_nodes[0];
    let dz_hi = z_nodes[nz - 1] - z_nodes[nz - 2];
    let half_sig2 = 0.5 * spec.sigma * spec.sigma;

    // On each sub-interval (t_to, t_from) strictly between knots, alpha(t) is C^infty smooth!
    // Use include_at_t = false inside (t_to, t_from) because for t in (t_to, t_from),
    // any discrete fixing at t_from has t_from > t (so IS included when t < t_from), whereas at
    // the right endpoint t = t_from^- (approaching t_from from below!) t_from IS still in (t, T]!
    let build_vecer_op = |t_phys: f64, include_at_right_knot: bool, op: &mut TridiagOp1D<f64>| {
        let alpha_t = measure.alpha(
            t_phys,
            spec.expiry,
            spec.rate,
            spec.div,
            include_at_right_knot,
        );
        op.lower.fill(0.0);
        op.diag.fill(0.0);
        op.upper.fill(0.0);
        op.forcing.fill(0.0);

        // Exact affine-wing boundary condition u_ZZ = 0: L u|_{bd} = div * Z_{bd} * u_Z - div * u!
        let c0_bd = spec.div * z_nodes[0] / dz_lo;
        op.diag[0] = -c0_bd - spec.div;
        op.upper[0] = c0_bd;

        for i in 1..nz - 1 {
            let z = z_nodes[i];
            let diff = half_sig2 * (z - alpha_t) * (z - alpha_t);
            let mu = spec.div * z;
            op.lower[i] = mu * grid.first_minus[i] + diff * grid.second_minus[i];
            op.diag[i] = mu * grid.first_zero[i] + diff * grid.second_zero[i] - spec.div;
            op.upper[i] = mu * grid.first_plus[i] + diff * grid.second_plus[i];
        }

        let cn_bd = spec.div * z_nodes[nz - 1] / dz_hi;
        op.lower[nz - 1] = -cn_bd;
        op.diag[nz - 1] = cn_bd - spec.div;
    };

    let trbdf2 = TrBdf2Stepper::default();
    let mut op = TridiagOp1D::new(nz);
    let mut lu = vec![0.0; nz];
    let mut rhs = vec![0.0; nz];
    let mut next_u = vec![0.0; nz];
    let mut c_scratch = vec![0.0; nz];

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        if is_damp {
            let t_mid = 0.5 * (t_from + t_to);
            build_vecer_op(t_mid, false, &mut op);
            op.solve_implicit(&u, h, false, &mut next_u, &mut c_scratch);
            std::mem::swap(&mut u, &mut next_u);
        } else {
            match spec.scheme {
                Fd1dScheme::TrBdf2 => {
                    // Backward step tau: 0 -> h maps to physical time t(tau) = t_from - tau on (t_to, t_from),
                    // where fixings strictly inside (t_to, T] are active (excluding t_to itself).
                    trbdf2.step_1d_with(&mut u, 0.0, h, |tau_sub, op_sub| {
                        let t_eval = (t_from - tau_sub).clamp(t_to, t_from);
                        if (t_eval - t_from).abs() <= 1e-14 {
                            // Limit as t -> t_from^-: probe inside (t_to, t_from) at t_from - 1e-12*h
                            build_vecer_op(t_from - 1e-9 * h, false, op_sub);
                        } else if (t_eval - t_to).abs() <= 1e-14 {
                            // Limit as t -> t_to^+: probe inside (t_to, t_from) at t_to + 1e-12*h
                            build_vecer_op(t_to + 1e-9 * h, false, op_sub);
                        } else {
                            build_vecer_op(t_eval, false, op_sub);
                        }
                    })?;
                }
                Fd1dScheme::CrankNicolsonRannacher { .. } => {
                    build_vecer_op(t_from - 1e-9 * h, false, &mut op);
                    op.apply_into(&u, &mut lu);
                    for i in 0..nz {
                        rhs[i] = u[i] + 0.5 * h * lu[i];
                    }
                    build_vecer_op(t_to + 1e-9 * h, false, &mut op);
                    op.solve_implicit(&rhs, 0.5 * h, false, &mut next_u, &mut c_scratch);
                    std::mem::swap(&mut u, &mut next_u);
                }
            }
        }

        // Exact 1D early-exercise obstacle for AverageStrike Asian options!
        // Recall at time t_to, accumulated average A_{t_to} = S_{t_to} * exp(r*(T - t_to)) * (Z - alpha(t_to^+)),
        // so running average A_bar = A_{t_to} / W_{t_to}, and (S - kappa * A_bar)^+ / S = (1 - kappa * A_bar / S)^+!
        if let AsianStrikeType::AverageStrike { strike_gearing } = spec.strike_type {
            let ex_active = match &spec.exercise {
                FdExerciseStyle::European => false,
                FdExerciseStyle::American => true,
                FdExerciseStyle::Bermudan(dates) => dates
                    .iter()
                    .any(|&d| (d - t_to).abs() <= 1e-10 * spec.expiry.max(1.0)),
            };
            if ex_active {
                let w_t = measure.elapsed_weight(t_to);
                if w_t > 1e-12 {
                    let alpha_plus = measure.alpha(t_to, spec.expiry, spec.rate, spec.div, false);
                    let scale = (spec.rate * (spec.expiry - t_to)).exp() / w_t;
                    for i in 0..nz {
                        let a_over_s = scale * (z_nodes[i] - alpha_plus);
                        if a_over_s >= 0.0 {
                            let obs = if spec.is_call {
                                (1.0 - strike_gearing * a_over_s).max(0.0)
                            } else {
                                (strike_gearing * a_over_s - 1.0).max(0.0)
                            };
                            u[i] = u[i].max(obs);
                        }
                    }
                }
            }
        }
    }

    let (u0, uz, uzz) = lagrange_1d_jet(z_nodes, &u, z0);
    let price = (spec.spot * u0).max(0.0);
    let z_minus_a = z0 - alpha_tilde0; // == c0_const / S_0
    let delta = u0 - z_minus_a * uz;
    let gamma = (z_minus_a * z_minus_a / spec.spot) * uzz;

    Ok(VecerAsianResult {
        price,
        delta,
        gamma,
        vecer_z0: z0,
        expected_average: expected_avg,
    })
}

/// Alias matching QuantLib's `FdBlackScholesAsianEngine` naming.
pub fn price_fd_black_scholes_asian(spec: &VecerAsianSpec) -> Result<VecerAsianResult, PdeError> {
    price_vecer_asian(spec)
}

fn build_vecer_steps(
    expiry: f64,
    nt: usize,
    knots_in: &[f64],
    damp: usize,
) -> Vec<(f64, f64, bool)> {
    let mut knots = Vec::with_capacity(nt + knots_in.len() + 2);
    knots.push(0.0);
    knots.push(expiry);
    let base_dt = expiry / nt.max(1) as f64;
    for k in 1..nt {
        knots.push(k as f64 * base_dt);
    }
    for &t in knots_in {
        if t.is_finite() && t > 0.0 && t < expiry {
            knots.push(t);
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * expiry.max(1.0));

    let mut refined = Vec::with_capacity(knots.len() + 4);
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
    let d_steps = damp.min(n_int);
    let mut out = Vec::with_capacity(n_int + d_steps);
    for idx in (0..n_int).rev() {
        let lo = refined[idx];
        let hi = refined[idx + 1];
        if idx >= n_int - d_steps {
            let mid = 0.5 * (lo + hi);
            out.push((hi, mid, true));
            out.push((mid, lo, true));
        } else {
            out.push((hi, lo, false));
        }
    }
    out
}

// -----------------------------------------------------------------------------
// Exact 2D (x = ln S, A) PDE Solver (`FdBlackScholesAsianEngine`) for
// Bermudan / American Fixed-Strike Arithmetic Asian Options
// -----------------------------------------------------------------------------

fn price_early_exercise_fixed_strike_2d(
    spec: &VecerAsianSpec,
    measure: &ParsedMeasure,
    expected_avg: f64,
) -> Result<VecerAsianResult, PdeError> {
    let AsianStrikeType::AveragePrice { strike } = spec.strike_type else {
        unreachable!()
    };
    let nx = spec.nz.clamp(61, 161);
    let na = spec.nz.clamp(61, 161);
    let nt = spec.nt.max(60);

    let x0 = spec.spot.ln();
    let xk = strike.max(spec.spot * 0.25).ln();
    let r_span = (5.0 * spec.sigma * spec.expiry.sqrt()
        + ((spec.rate - spec.div) * spec.expiry).abs()
        + (x0 - xk).abs()
        + 0.4)
        .max(0.8);
    let xg = SinhGrid1D::new(nx, x0.min(xk) - r_span, x0.max(xk) + r_span, xk, 0.15);
    let s_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    let init_avg = if measure.w_past + measure.w_zero > 0.0 {
        (measure.a_past + measure.w_zero * spec.spot) / (measure.w_past + measure.w_zero)
    } else {
        spec.spot
    };
    let a_min = s_nodes[0].min(init_avg * 0.2).min(strike * 0.2);
    let a_max = s_nodes[nx - 1].max(init_avg * 3.0).max(strike * 3.0);
    let ag = SinhGrid1D::new(
        na,
        a_min,
        a_max,
        strike.clamp(a_min + 1e-6, a_max - 1e-6),
        (0.1 * strike).max(1e-3),
    );
    let a_nodes = &ag.nodes;

    let mut u = vec![0.0; nx * na];
    for j in 0..na {
        let pay = if spec.is_call {
            (a_nodes[j] - strike).max(0.0)
        } else {
            (strike - a_nodes[j]).max(0.0)
        };
        for i in 0..nx {
            u[i * na + j] = pay;
        }
    }

    // Build 1D Black-Scholes operator in x:
    let ds_lo = s_nodes[1] - s_nodes[0];
    let ds_hi = s_nodes[nx - 1] - s_nodes[nx - 2];
    let half_v = 0.5 * spec.sigma * spec.sigma;
    let mu = spec.rate - spec.div - half_v;
    let mut op_x = TridiagOp1D::new(nx);
    let c0 = (spec.rate - spec.div) * s_nodes[0] / ds_lo;
    op_x.diag[0] = -c0 - spec.rate;
    op_x.upper[0] = c0;
    for i in 1..nx - 1 {
        op_x.lower[i] = mu * xg.first_minus[i] + half_v * xg.second_minus[i];
        op_x.diag[i] = mu * xg.first_zero[i] + half_v * xg.second_zero[i] - spec.rate;
        op_x.upper[i] = mu * xg.first_plus[i] + half_v * xg.second_plus[i];
    }
    let cn = (spec.rate - spec.div) * s_nodes[nx - 1] / ds_hi;
    op_x.lower[nx - 1] = -cn;
    op_x.diag[nx - 1] = cn - spec.rate;

    let mut knots = Vec::new();
    for &(tk, _) in &measure.discrete_future {
        if tk > 0.0 && tk < spec.expiry {
            knots.push(tk);
        }
    }
    if let Some((t_a, t_b, _)) = measure.continuous_future {
        if t_a > 0.0 && t_a < spec.expiry {
            knots.push(t_a);
        }
        if t_b > 0.0 && t_b < spec.expiry {
            knots.push(t_b);
        }
    }
    if let FdExerciseStyle::Bermudan(dates) = &spec.exercise {
        for &d in dates {
            if d > 0.0 && d < spec.expiry {
                knots.push(d);
            }
        }
    }
    let steps = build_vecer_steps(spec.expiry, nt, &knots, 2);
    let trbdf2 = TrBdf2Stepper::default();

    let interp_a = |row: &[f64], target_a: f64| -> f64 {
        if target_a <= a_nodes[0] {
            return if spec.is_call {
                row[0]
            } else {
                row[0] + (a_nodes[0] - target_a)
            };
        }
        if target_a >= a_nodes[na - 1] {
            return if spec.is_call {
                row[na - 1] + (target_a - a_nodes[na - 1])
            } else {
                row[na - 1]
            };
        }
        lagrange_1d_jet(a_nodes, row, target_a).0
    };

    // Check if there is a discrete fixing right at t = expiry:
    let apply_discrete_jump_at = |t_knot: f64, state: &mut [f64]| {
        for &(tk, wk) in &measure.discrete_future {
            if (tk - t_knot).abs() <= 1e-11 * spec.expiry.max(1.0) {
                let w_after = measure.elapsed_weight(tk);
                let w_before = (w_after - wk).max(0.0);
                let mut new_row = vec![0.0; na];
                for i in 0..nx {
                    let s_i = s_nodes[i];
                    let row = &state[i * na..(i + 1) * na];
                    for j in 0..na {
                        let a_after = if w_before <= 1e-14 {
                            s_i
                        } else {
                            (w_before * a_nodes[j] + wk * s_i) / w_after
                        };
                        new_row[j] = interp_a(row, a_after);
                    }
                    state[i * na..(i + 1) * na].copy_from_slice(&new_row);
                }
            }
        }
    };

    // At t = expiry, apply jump condition if expiry is a discrete fixing date!
    apply_discrete_jump_at(spec.expiry, &mut u);

    let mut col = vec![0.0; nx];
    let mut col_next = vec![0.0; nx];
    let mut c_scratch = vec![0.0; nx];
    let mut row_tmp = vec![0.0; na];

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;

        // Semi-Lagrangian characteristic update in A for continuous averaging on (t_to, t_from):
        if let Some((t_a, t_b, dens)) = measure.continuous_future {
            let seg_lo = t_to.max(t_a);
            let seg_hi = t_from.min(t_b);
            if seg_hi > seg_lo {
                let dw = dens * (seg_hi - seg_lo);
                let w_before = measure.elapsed_weight(seg_lo);
                let w_after = w_before + dw;
                if w_after > 1e-14 {
                    for i in 0..nx {
                        let s_i = s_nodes[i];
                        let row = &u[i * na..(i + 1) * na];
                        for j in 0..na {
                            let a_after = if w_before <= 1e-14 {
                                s_i
                            } else {
                                (w_before * a_nodes[j] + dw * s_i) / w_after
                            };
                            row_tmp[j] = interp_a(row, a_after);
                        }
                        u[i * na..(i + 1) * na].copy_from_slice(&row_tmp);
                    }
                }
            }
        }

        // 1D Black-Scholes PDE step in x for each A_j:
        for j in 0..na {
            for i in 0..nx {
                col[i] = u[i * na + j];
            }
            if is_damp {
                op_x.solve_implicit(&col, h, false, &mut col_next, &mut c_scratch);
                col.copy_from_slice(&col_next);
            } else {
                trbdf2.step_1d(&mut col, h, &op_x)?;
            }
            for i in 0..nx {
                u[i * na + j] = col[i];
            }
        }

        // Apply early exercise at t_to^+ (when running average includes any fixing at t_to):
        let ex_active = match &spec.exercise {
            FdExerciseStyle::European => false,
            FdExerciseStyle::American => true,
            FdExerciseStyle::Bermudan(dates) => dates
                .iter()
                .any(|&d| (d - t_to).abs() <= 1e-10 * spec.expiry.max(1.0)),
        };
        if ex_active && measure.elapsed_weight(t_to) > 1e-12 {
            for j in 0..na {
                let obs = if spec.is_call {
                    (a_nodes[j] - strike).max(0.0)
                } else {
                    (strike - a_nodes[j]).max(0.0)
                };
                for i in 0..nx {
                    u[i * na + j] = u[i * na + j].max(obs);
                }
            }
        }

        // Apply discrete fixing jump across t_to (from t_to^+ to t_to^-):
        if t_to > 1e-13 {
            apply_discrete_jump_at(t_to, &mut u);
        }
    }

    // Extract value at t = 0:
    let w0_total = measure.w_past + measure.w_zero;
    let slice_0: Vec<f64> = (0..nx)
        .map(|i| {
            let a0_i = if w0_total > 1e-14 {
                (measure.a_past + measure.w_zero * s_nodes[i]) / w0_total
            } else {
                s_nodes[i]
            };
            interp_a(&u[i * na..(i + 1) * na], a0_i)
        })
        .collect();
    let (price, dx, dxx) = lagrange_1d_jet(&xg.nodes, &slice_0, x0);
    let df_r = (-spec.rate * spec.expiry).exp();
    let alpha0 = measure.alpha(0.0, spec.expiry, spec.rate, spec.div, false);
    let vecer_z0 = alpha0 + df_r * measure.w_zero + df_r * (measure.a_past - strike) / spec.spot;

    Ok(VecerAsianResult {
        price: price.max(0.0),
        delta: dx / spec.spot,
        gamma: (dxx - dx) / (spec.spot * spec.spot),
        vecer_z0,
        expected_average: expected_avg,
    })
}
