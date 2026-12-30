//! Večer (2001, 2002) 1-Dimensional PDE Engine for Continuous and Discrete
//! Arithmetic Average-Price and Average-Strike Asian Options (Newly Started & Seasoned,
//! European & Early-Exercise), paired with `FdBlackScholesAsianEngine` for early-exercise
//! fixed-strike arithmetic Asians.

use crate::fd_barriers::{FdBsProcessSpec, MonotoneCubicSpline, dividend_at, effective_damping};
use crate::fd_models_ext::{
    Fd1dScheme, FdExerciseStyle, FdValuation, build_aligned_time_steps,
    build_spot_cell_averaged_payoff, diffusion_op, forward_axis, lagrange_1d_jet,
    rollback_1d_tridiag, validate_exercise,
};
use crate::fokker_planck_and_slv::{TrBdf2Stepper, TridiagOp1D};
use crate::{PdeError, SinhGrid1D, checked_grid_size};
use ql_ad::{Dual2, Real};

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

impl AsianStrikeType {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exercise_value(
        self,
        spot: f64,
        dividend: f64,
        is_call: bool,
        past: f64,
        prior: f64,
        today: f64,
        allow_prior: bool,
    ) -> FdValuation {
        let ex = (spot - dividend).max(0.);
        let dx = if ex > 0. { 1. } else { 0. };
        let cp = if is_call { 1. } else { -1. };
        let value = |s: f64, ds: f64, a: f64, da: f64| {
            let (gap, slope) = match self {
                Self::AveragePrice { strike } => (a - strike, da),
                Self::AverageStrike { strike_gearing: g } => (s - g * a, ds - g * da),
            };
            let price = (cp * gap).max(0.);
            FdValuation {
                price,
                delta: if price > 0. { cp * slope } else { 0. },
                gamma: 0.,
                theta: 0.,
            }
        };
        let n = prior + today;
        let mut best = value(ex, dx, past / n + (today / n) * ex, dx * (today / n));
        if allow_prior && prior > 0. {
            for (s, ds) in [(ex, dx), (spot, 1.)] {
                let p = value(s, ds, past / prior, 0.);
                if p.price > best.price {
                    best = p;
                }
            }
        }
        best
    }

    // When A = past + today S_0 + w S_t the European terminal payoff
    // reduces to Black on a single fixing, with payment deferred until T.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn single_fixing(
        self,
        spot: f64,
        is_call: bool,
        expiry: f64,
        process: &FdBsProcessSpec,
        exercise: &FdExerciseStyle,
        dividends: &[(f64, f64)],
        (past, past_weight, today): (f64, f64, f64),
        (t, weight): (f64, f64),
    ) -> Result<Option<FdValuation>, PdeError> {
        let cash_today = dividend_at(dividends, 0.).unwrap_or(0.);
        let spot = (spot - cash_today).max(0.);
        let h = process.first_interval(expiry);
        let r = process.forward_rate_r(0., h);
        let q = process.forward_rate_q(0., h);
        let known_fixed = matches!(self, Self::AveragePrice { .. }) && weight == 0.;
        let stock_only = matches!(self, Self::AverageStrike { .. })
            && weight == 0.
            && past == 0.
            && today == 0.
            && dividends.is_empty();
        if known_fixed || stock_only {
            // A fixed cash amount (or an unstruck share) is worth its best
            // allowed discount factor. Log discounts are linear between knots.
            let discount = |t| {
                if known_fixed {
                    process.discount_r(t)
                } else {
                    process.discount_q(t)
                }
            };
            let mut pay = process.best_payment_date(exercise, 0., expiry, discount);
            let cp = if is_call { 1. } else { -1. };
            let (gap, slope) = match self {
                Self::AveragePrice { strike } => (past + today * spot - strike, today),
                Self::AverageStrike { .. } => (spot, 1.),
            };
            let df = discount(pay);
            let mut price = (cp * gap).max(0.) * df;
            let mut delta = if price > 0. && spot > 0. {
                cp * slope * df
            } else {
                0.
            };
            if let Self::AveragePrice { strike } = self
                && today > 0.
                && past_weight > 0.
                && exercise.is_active(0.)
            {
                let prior = cp * (past / past_weight - strike);
                if prior > price {
                    price = prior;
                    delta = 0.;
                    pay = 0.;
                }
            }
            let theta = if pay == 0. {
                0.
            } else {
                price * if known_fixed { r } else { q }
            };
            if ![price, delta, theta].iter().all(|v| v.is_finite()) {
                return Err(PdeError::SolverFailed("nonfinite settled Asian value"));
            }
            return Ok(Some(FdValuation {
                price,
                delta,
                gamma: 0.,
                theta,
            }));
        }
        let first_is_expiry = past_weight == 0. && today == 0. && t == expiry;
        if !matches!(exercise, FdExerciseStyle::European) && !first_is_expiry {
            return Ok(None);
        }
        // Delta includes the fixing today. Calendar theta holds it fixed.
        let s = Dual2::<2>::variable(spot, 0);
        let known = s * today + past;
        let (scale, strike) = match self {
            Self::AveragePrice { strike } => (weight, -known + strike),
            Self::AverageStrike { strike_gearing } if t == expiry => {
                (1. - strike_gearing * weight, known * strike_gearing)
            }
            _ => return Ok(None),
        };
        if scale != 0.
            && (process.local_vol.is_some() || dividends.iter().any(|&(u, _)| u > 0. && u <= t))
        {
            return Ok(None);
        }
        let cash = process.discount_r(expiry);
        let variance = process.forward_variance_rate(0., h);
        let forward =
            (s + Dual2::variable(0., 1)) * (scale * process.discount_q(t) / process.discount_r(t));
        let stddev = (t * process.forward_variance_rate(0., t)).sqrt();
        let pv = ql_vol::black76_undiscounted(
            forward,
            strike,
            Dual2::from_value(stddev),
            Dual2::one(),
            is_call,
        ) * cash;
        let theta =
            r * pv.val - (r - q) * spot * pv.d1[1] - 0.5 * variance * (spot * pv.d2[1][1]) * spot;
        if !pv.all_lanes_finite()
            || !theta.is_finite()
            || !forward.val.is_finite()
            || !strike.val.is_finite()
        {
            return Err(PdeError::SolverFailed(
                "nonfinite single-fixing Asian value",
            ));
        }
        Ok(Some(FdValuation {
            price: pv.val,
            delta: if spot > 0. { pv.d1[0] } else { 0. },
            gamma: pv.d2[0][0],
            theta,
        }))
    }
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
    /// Risk-neutral expected terminal arithmetic average $\mathbb{E}^{\mathbb{Q}}\[A_T\]$.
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
    fn time_steps(
        &self,
        spec: &VecerAsianSpec,
        nt: usize,
        damping_steps: usize,
    ) -> Vec<(f64, f64, bool)> {
        let mut knots: Vec<_> = self.discrete_future.iter().map(|&(t, _)| t).collect();
        if let Some((start, end, _)) = self.continuous_future {
            knots.extend([start, end]);
        }
        knots.extend_from_slice(spec.exercise.bermudan_dates());
        build_aligned_time_steps(spec.expiry, nt, &knots, damping_steps)
    }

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
                let total_n = past_fixings
                    .checked_add(fixing_times.len())
                    .ok_or(PdeError::InvalidParameters("Asian fixing count overflow"))?;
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
                let total = total_n as f64;
                let a_past = *running_accumulator / total;
                let w_past = *past_fixings as f64 / total;

                let mut w_zero = 0.0;
                let mut fut = Vec::with_capacity(fixing_times.len());
                for &tk in fixing_times {
                    let t_clamped = tk.clamp(0.0, spec.expiry);
                    if t_clamped == 0. {
                        w_zero += 1.;
                    } else {
                        fut.push((t_clamped, 1.));
                    }
                }
                fut.sort_by(|a, b| a.0.total_cmp(&b.0));
                fut.dedup_by(|(t, w), (previous, weight)| {
                    if t != previous {
                        return false;
                    }
                    *weight += *w;
                    true
                });
                for (_, w) in &mut fut {
                    *w /= total;
                }
                Ok(Self {
                    a_past,
                    w_past,
                    w_zero: w_zero / total,
                    discrete_future: fut,
                    continuous_future: None,
                })
            }
        }
    }

    /// Večer's replication share-holding $\alpha(t) = \int_{(t, T]} e^{-d(u - t) - r(T - u)} \, \nu(du)$
    /// for $t \in [0, T]$. Note that for discrete fixings $\alpha(t)$ is right-continuous
    /// (`include_at_t = false` evaluates $\alpha(t^+)$; `include_at_t = true` evaluates $\alpha(t^-)$).
    fn alpha(&self, t: f64, expiry: f64, rate: f64, div: f64, include_at_t: bool) -> f64 {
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
            if tk > t || (include_at_t && tk == t) {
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
            if tk <= t {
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

// Večer's generator in the share account. An affine wing has zero curvature
// and keeps only the dividend terms. The normalized version absorbs dividends.
fn vecer_operator<T: Real>(
    grid: &SinhGrid1D,
    op: &mut TridiagOp1D<T>,
    div: T,
    diffusion: impl Fn(f64) -> T,
) {
    let z = &grid.nodes;
    let last = z.len() - 1;
    let drift = div.val() != 0. || div.has_nonzero_derivative_lanes();
    if drift {
        let left = div * z[0] / (z[1] - z[0]);
        op.diag[0] = -left - div;
        op.upper[0] = left;
        let right = div * z[last] / (z[last] - z[last - 1]);
        op.lower[last] = -right;
        op.diag[last] = right - div;
    }
    for (i, &node) in z.iter().enumerate().take(last).skip(1) {
        let diff = diffusion(node);
        let lower = diff * grid.second_minus[i];
        let diagonal = diff * grid.second_zero[i];
        let upper = diff * grid.second_plus[i];
        if drift {
            let mu = div * node;
            op.lower[i] = mu * grid.first_minus[i] + lower;
            op.diag[i] = mu * grid.first_zero[i] + diagonal - div;
            op.upper[i] = mu * grid.first_plus[i] + upper;
        } else {
            op.lower[i] = lower;
            op.diag[i] = diagonal;
            op.upper[i] = upper;
        }
    }
}

// Remaining time u is in [0,1]. Dividing the share account by its initial
// average holding and total volatility v gives
//   f_u = (v y − a(u)/a(1))² f_yy / 2,   f(0,y)=y⁺.
// The mesh stays useful even as volatility vanishes.
fn share_call_grid<T: Real>([carry, vol, y]: [T; 3], n: usize, extent: f64) -> Result<T, PdeError> {
    use ql_math::ou_moments::decay_ratio;
    let grid = SinhGrid1D::new(2 * n + 1, -extent, extent, 0., 0.25);
    let z = &grid.nodes;
    let mut value: Vec<T> = z.iter().map(|&x| T::from_f64(x.max(0.))).collect();
    // Exact symmetric cell average at the terminal kink.
    value[n] = T::from_f64((z[n + 1] - z[n]) / 8.);
    let stepper = TrBdf2Stepper::default();
    let nt = n / 2;
    let dt = 1. / nt as f64;
    let a = decay_ratio(carry);
    for j in 0..nt {
        stepper.step_1d_with(&mut value, j as f64 * dt, T::from_f64(dt), |u, op| {
            let alpha = decay_ratio(carry * u) * u / a;
            vecer_operator(&grid, op, T::zero(), |node| {
                let scale = vol * node - alpha;
                scale * scale * 0.5
            });
        })?;
    }
    interpolate_call(z, &value, y)
}

// At high total volatility the moving zero of the share diffusion sweeps
// through the payoff kink. Switch to k=K/S and z=log(1+5 v² k). Before
// discounting, C(u,k)=E[(∫₀ᵘ S_t/S₀ dt−k)⁺] satisfies the same PDE in
// strike coordinates, C_u = v² k² C_kk/2 − (1+b k) C_k + b C.
fn strike_operator<T: Real>(carry: T, vol: T, n: usize, extent: f64) -> (Vec<f64>, TridiagOp1D<T>) {
    let h = extent / n as f64;
    let nodes: Vec<_> = (0..=n).map(|i| i as f64 * h).collect();
    let mut op = TridiagOp1D::new(n + 1);
    let half_var = vol * vol * 0.5;
    for (i, &z) in nodes.iter().enumerate().take(n).skip(1) {
        let weight = (-z).exp();
        let ratio = 1. - weight;
        let diff = half_var * (ratio * ratio);
        let drift = -diff - carry * ratio - half_var * (10. * weight);
        let a = diff / (h * h);
        let b = drift / (2. * h);
        op.lower[i] = a - b;
        op.diag[i] = carry - a * 2.;
        op.upper[i] = a + b;
    }
    (nodes, op)
}

fn strike_call_grid<T: Real>(
    [carry, vol, target]: [T; 3],
    n: usize,
    extent: f64,
) -> Result<T, PdeError> {
    let (nodes, mut op) = strike_operator(carry, vol, n, extent);
    // At k=0 the call is the expected integral. Far to the right it vanishes.
    op.forcing[0] = T::one();
    op.diag[0] = carry;
    let mut value = vec![T::zero(); n + 1];
    let stepper = TrBdf2Stepper::default();
    let dt = T::from_f64(2. / n as f64);
    for _ in 0..n / 2 {
        stepper.step_1d(&mut value, dt, &op)?;
    }
    interpolate_call(&nodes, &value, target)
}

fn interpolate_call<T: Real>(z: &[f64], value: &[T], y: T) -> Result<T, PdeError> {
    use ql_math::{Interpolator1D, LagrangeInterpolator};
    let i = z
        .partition_point(|&x| x < y.val())
        .saturating_sub(3)
        .min(z.len() - 6);
    let interpolation =
        LagrangeInterpolator::try_new(z[i..i + 6].to_vec(), value[i..i + 6].to_vec())
            .map_err(|_| PdeError::InvalidGrid)?;
    Ok(interpolation.eval(y))
}

// Keep price, delta and gamma continuous as the mesh changes. Outside a
// transition only the selected solve runs.
fn ramp<T: Real>(x: T, lo: f64, hi: f64) -> T {
    if x.val() <= lo {
        T::zero()
    } else if x.val() >= hi {
        T::one()
    } else {
        let t = (x - lo) / (hi - lo);
        t * t * t * (t * (t * 6. - 15.) + 10.)
    }
}

fn blend<T: Real>(
    weight: T,
    low: impl FnOnce() -> Result<T, PdeError>,
    high: impl FnOnce() -> Result<T, PdeError>,
) -> Result<T, PdeError> {
    if weight.val() <= 0. {
        low()
    } else if weight.val() >= 1. {
        high()
    } else {
        let a = low()?;
        Ok(a + weight * (high()? - a))
    }
}

fn normalized_continuous_call<T: Real>(input: [T; 3], log_strike: bool) -> Result<T, PdeError> {
    let [_, vol, y] = input;
    let grid = if log_strike {
        strike_call_grid
    } else {
        share_call_grid
    };
    let solve = |n, extent| {
        let coarse = grid(input, n, extent)?;
        let medium = grid(input, 2 * n, extent)?;
        let fine = grid(input, 4 * n, extent)?;
        // Two Richardson corrections on nested grids. TR-BDF2 also has an
        // odd-order time error, so the estimate has no sixth-order guarantee.
        Ok((fine * 64. - medium * 20. + coarse) / 45.)
    };
    if log_strike {
        return solve(192, 32_f64.max(y.val() + 24.));
    }
    let near = (T::one() - ramp(y.abs(), 0.35, 0.55)) * (T::one() - ramp(vol, 0.85, 1.1));
    blend(
        near,
        || solve(96, 128_f64.max(2. * y.val().abs())),
        || solve(16, 12.),
    )
}

fn continuous_call_jet<T: Real>(input: [T; 3], log_strike: bool) -> Result<T, PdeError> {
    use ql_ad::ScaledJetCoeff as Wide;
    if !input[2].all_lanes_finite() {
        return Err(PdeError::SolverFailed(
            "unrepresentable continuous Asian state",
        ));
    }
    if !input.iter().any(|v| v.shares_recorded_node(v)) {
        return normalized_continuous_call(input, log_strike);
    }
    // Keep the entire mesh off the caller's scalar tape.
    let jet = normalized_continuous_call(
        std::array::from_fn(|i| Dual2::<3>::variable(input[i].val(), i)),
        log_strike,
    )?;
    Ok(T::lift_jet2_fn(
        &input,
        jet.val,
        |i| Wide::from_f64(jet.d1[i]),
        |i, j| Wide::from_f64(jet.d2[i][j]),
    ))
}

fn continuous_gap<T: Real>(spot: T, strike: T, carry: T, df: T, discounted: T) -> T {
    if carry.val().abs() < 0.5 {
        df * spot.mul_add(
            carry * ql_math::ou_moments::decay_moment2(-carry),
            spot - strike,
        )
    } else {
        discounted - df * strike
    }
}

// Reuse the compensated gap near ATM. Subtracting separately rounded log
// discounts can spuriously move tiny volatility into the wing.
fn affine_wing(gap: f64, discounted: f64, strike: f64, rt: f64, width: f64) -> bool {
    let log_moneyness = if gap.abs() <= 0.5 * discounted {
        -(-gap / discounted).ln_1p()
    } else {
        ql_math::scaled_math::log_ratio(discounted, strike) + rt
    };
    log_moneyness.abs() > (12. + 0.5 * width) * width
}

/// Fixed-strike European call on the continuous arithmetic average from
/// valuation to expiry, with all market inputs differentiable. Uses Večer's
/// normalized share account, switching to log strike at high total volatility.
/// Three nested meshes and TR-BDF2 rollback target absolute accuracy. The
/// affine wing beyond twelve terminal standard deviations drops time value.
/// Negative rates or dividends are permitted. At zero volatility and fixed
/// ATM inputs the volatility sensitivity is the one-sided Gaussian limit.
pub fn price_vecer_continuous_call<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    dividend: T,
    volatility: T,
    expiry: T,
) -> Result<T, PdeError> {
    use ql_ad::TapeScope;
    use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
    TapeScope::rollback_on_err(|| {
        if [spot, strike, rate, dividend, volatility, expiry]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || spot.val() <= 0.
            || strike.val() < 0.
            || volatility.val() < 0.
            || expiry.val() < 0.
        {
            return Err(PdeError::InvalidParameters(
                "invalid continuous Asian terms",
            ));
        }
        if expiry.val() == 0. {
            let price = (spot - strike).max_val(T::zero());
            return price
                .all_lanes_finite()
                .then_some(price)
                .ok_or(PdeError::SolverFailed(
                    "unrepresentable continuous Asian payoff",
                ));
        }
        let carry = (rate - dividend) * expiry;
        let width = volatility * expiry.sqrt();
        let initial_weight = decay_ratio(carry);
        let discounted = spot * (-dividend * expiry).exp() * initial_weight;
        let df = (-rate * expiry).exp();
        let gap = continuous_gap(spot, strike, carry, df, discounted);
        if ![carry, width, discounted, gap]
            .iter()
            .all(Real::all_lanes_finite)
            || discounted.val() <= 0.
        {
            return Err(PdeError::SolverFailed(
                "unrepresentable continuous Asian terms",
            ));
        }
        let intrinsic = gap.max_val(T::zero());
        let price = if width.val() == 0. {
            if gap.val() == 0. {
                let v = width * integrated_decay_square(carry).sqrt() / initial_weight;
                ql_vol::black76_with_difference(
                    discounted,
                    discounted,
                    T::zero(),
                    v,
                    T::one(),
                    true,
                )
            } else {
                intrinsic
            }
        } else if strike.val() == 0. {
            gap
        } else if affine_wing(
            gap.val(),
            discounted.val(),
            strike.val(),
            rate.val() * expiry.val(),
            width.val(),
        ) {
            // Beyond twelve terminal standard deviations use the affine wing.
            intrinsic
        } else {
            let price = blend(
                ramp(width, 1.65, 2.),
                || {
                    let y = (gap / discounted) / width;
                    let normalized = continuous_call_jet([carry, width, y], false)?;
                    Ok(discounted * width * normalized)
                },
                || {
                    let z = ((strike / spot) * width * width * 5.).ln_1p();
                    let normalized = continuous_call_jet([carry, width, z], true)?;
                    Ok(spot * df * normalized)
                },
            )?;
            if !price.all_lanes_finite() {
                return Err(PdeError::SolverFailed(
                    "invalid normalized continuous Asian value",
                ));
            }
            // A >= G pathwise for the arithmetic and geometric averages.
            // By parity, C_A <= gap + P_G. This controls numerical time
            // value even when an in-the-money call is one ulp from intrinsic.
            let upper = if gap.val() > 0. {
                let ratio = (-carry * 0.5 - width * width / 12.).exp() / initial_weight;
                let put = ql_vol::black76_with_difference(
                    discounted * ratio,
                    strike * df,
                    gap - discounted * (T::one() - ratio),
                    width / 3_f64.sqrt(),
                    T::one(),
                    false,
                );
                (gap + put).min_val(discounted)
            } else {
                discounted
            };
            price.max_val(intrinsic).min_val(upper)
        };
        price
            .all_lanes_finite()
            .then_some(price)
            .ok_or(PdeError::SolverFailed(
                "unrepresentable continuous Asian price",
            ))
    })
}

/// Price a continuous or discrete, newly started or seasoned, average-price or average-strike
/// arithmetic Asian option using Večer's (2001, 2002) exact 1-dimensional PDE reduction
/// (and `FdBlackScholesAsianEngine` 2D $(x, A)$ rollback for early-exercise fixed-strike options).
/// If a fixing and an exercise coincide, an already defined average may
/// be exercised just before the fixing. The updated average may also be
/// exercised at that time. A later fixing never enters today's average.
pub fn price_vecer_asian(spec: &VecerAsianSpec) -> Result<VecerAsianResult, PdeError> {
    let result = vecer_valuation(spec)?;
    if [
        result.price,
        result.delta,
        result.gamma,
        result.vecer_z0,
        result.expected_average,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        Ok(result)
    } else {
        Err(PdeError::SolverFailed("nonfinite Večer Asian report"))
    }
}

fn vecer_valuation(spec: &VecerAsianSpec) -> Result<VecerAsianResult, PdeError> {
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
    checked_grid_size(spec.nt, spec.nz, 1)?;
    validate_exercise(&spec.exercise, spec.expiry)?;

    let measure = ParsedMeasure::from_spec(spec)?;
    // A continuous average is unchanged across the payment date.
    // With no earlier exercisable average the contract is European.
    let european;
    let spec = if measure.continuous_future.is_some()
        && let FdExerciseStyle::Bermudan(ds) = &spec.exercise
        && !ds
            .iter()
            .any(|&t| t < spec.expiry && measure.elapsed_weight(t) > 0.)
    {
        european = VecerAsianSpec {
            exercise: FdExerciseStyle::European,
            ..spec.clone()
        };
        &european
    } else {
        spec
    };
    let expected_avg = measure.expected_average(spec.spot, spec.expiry, spec.rate, spec.div);

    // At expiry only today's fixing and the stock component move with spot.
    if spec.expiry == 0.0 {
        let a_now = measure.a_past + measure.w_zero * spec.spot;
        let wealth = match spec.strike_type {
            AsianStrikeType::AveragePrice { strike } => a_now - strike,
            AsianStrikeType::AverageStrike { .. } => a_now,
        };
        let value = spec.strike_type.exercise_value(
            spec.spot,
            0.,
            spec.is_call,
            measure.a_past,
            measure.w_past,
            measure.w_zero,
            spec.exercise.is_active(0.),
        );
        return Ok(VecerAsianResult {
            price: value.price,
            delta: value.delta,
            gamma: value.gamma,
            vecer_z0: wealth / spec.spot,
            expected_average: a_now,
        });
    }

    let df_r = (-spec.rate * spec.expiry).exp();
    let alpha0 = measure.alpha(0.0, spec.expiry, spec.rate, spec.div, false);
    let alpha_tilde0 = alpha0 + df_r * measure.w_zero;
    if !(df_r > 0. && df_r.is_finite() && expected_avg.is_finite() && alpha_tilde0.is_finite()) {
        return Err(PdeError::SolverFailed("unrepresentable Večer Asian carry"));
    }

    let (c0_const, kink_z) = match spec.strike_type {
        AsianStrikeType::AveragePrice { strike } => (df_r * (measure.a_past - strike), 0.0),
        AsianStrikeType::AverageStrike { strike_gearing } => {
            (df_r * measure.a_past, 1.0 / strike_gearing)
        }
    };
    let mut z0 = alpha_tilde0 + c0_const / spec.spot;

    if measure.continuous_future.is_none()
        && measure.discrete_future.len() <= 1
        && let Some(v) = spec.strike_type.single_fixing(
            spec.spot,
            spec.is_call,
            spec.expiry,
            &FdBsProcessSpec::flat(spec.rate, spec.div, spec.sigma)?,
            &spec.exercise,
            &[],
            (measure.a_past, measure.w_past, measure.w_zero),
            measure
                .discrete_future
                .first()
                .copied()
                .unwrap_or((spec.expiry, 0.)),
        )?
    {
        return Ok(VecerAsianResult {
            price: v.price,
            delta: v.delta,
            gamma: v.gamma,
            vecer_z0: z0,
            expected_average: expected_avg,
        });
    }

    // Early-exercise Fixed-Strike (AveragePrice) with K > 0 is non-homogeneous in (S_t, A_t)
    // at intermediate times t < T; dispatch to exact 2D (x, A) FdBlackScholesAsianEngine!
    if let AsianStrikeType::AveragePrice { strike } = spec.strike_type
        && !matches!(spec.exercise, FdExerciseStyle::European)
        && strike > 0.0
    {
        if let AsianAveragingSchedule::Discrete {
            fixing_times,
            running_accumulator,
            past_fixings,
        } = &spec.averaging
        {
            let nodes = spec.nz.clamp(61, 161);
            let engine = crate::FdBlackScholesAsianEngine::new(
                spec.nt.max(60),
                nodes,
                nodes,
                2,
                spec.scheme,
            );
            let v = engine.price(&crate::FdBsDiscreteAsianSpec {
                spot: spec.spot,
                strike_type: spec.strike_type,
                option_type: if spec.is_call {
                    ql_instruments::OptionType::Call
                } else {
                    ql_instruments::OptionType::Put
                },
                expiry: spec.expiry,
                fixing_times: fixing_times.clone(),
                running_accumulator: *running_accumulator,
                past_fixings: *past_fixings,
                cash_dividends: Vec::new(),
                exercise: spec.exercise.clone(),
                process: FdBsProcessSpec::flat(spec.rate, spec.div, spec.sigma)?,
            })?;
            return Ok(VecerAsianResult {
                price: v.price,
                delta: v.delta,
                gamma: v.gamma,
                vecer_z0: z0,
                expected_average: expected_avg,
            });
        }
        if let Some(window) = measure.continuous_future {
            return price_early_exercise_fixed_strike_2d(
                spec,
                measure,
                strike,
                window,
                expected_avg,
            );
        }
    }

    // -------------------------------------------------------------------------
    // Exact 1-Dimensional Večer (2001, 2002) PDE in Z_t = X_t / S_t:
    //   -du/dt = div * Z * u_Z + 0.5 * sigma^2 * (Z - alpha(t))^2 * u_ZZ - div * u
    // -------------------------------------------------------------------------
    let damp = match spec.scheme {
        Fd1dScheme::TrBdf2 => 0,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => rannacher_steps.max(1),
    };
    let width = spec.sigma * spec.expiry.sqrt();
    let mut scaled_unit = None;
    if let AsianStrikeType::AveragePrice { strike } = spec.strike_type
        && matches!(spec.exercise, FdExerciseStyle::European)
        && let Some((0., end, _)) = measure.continuous_future
        && end == spec.expiry
        && measure.w_past == 0.
    {
        let discount_average = spec.spot * alpha0;
        let carry = (spec.rate - spec.div) * spec.expiry;
        let gap = continuous_gap(spec.spot, strike, carry, df_r, discount_average);
        if !(discount_average > 0.
            && discount_average.is_finite()
            && width.is_finite()
            && gap.is_finite())
        {
            return Err(PdeError::SolverFailed("unrepresentable Večer Asian state"));
        }
        z0 = gap / spec.spot;
        if strike == 0.
            || affine_wing(
                gap,
                discount_average,
                strike,
                spec.rate * spec.expiry,
                width,
            )
        {
            let sign = if spec.is_call { 1. } else { -1. };
            let price = (sign * gap).max(0.);
            return Ok(VecerAsianResult {
                price,
                delta: if price > 0. { sign * alpha0 } else { 0. },
                gamma: 0.,
                vecer_z0: z0,
                expected_average: expected_avg,
            });
        }
        if width >= 2. {
            let z = ((strike / spec.spot) * width * width * 5.).ln_1p();
            if !z.is_finite() {
                return Err(PdeError::SolverFailed("unrepresentable Večer Asian strike"));
            }
            let (nodes, op) = strike_operator(carry, width, spec.nz - 1, 32_f64.max(z + 24.));
            let mut u = vec![0.; spec.nz];
            let steps = build_aligned_time_steps(1., spec.nt, &[], damp);
            let boundaries = |t| (t * exprel_f64(carry * t), 0.);
            rollback_1d_tridiag(
                &mut u,
                &op,
                &steps,
                1.,
                spec.scheme,
                Some(&boundaries),
                |_, _| {},
            )?;
            let (value, first, second) = lagrange_1d_jet(&nodes, &u, z);
            let weight = -(-z).exp_m1();
            let call = spec.spot * df_r * value;
            // Jensen and nonnegativity give gap⁺ <= C <= E[discounted A].
            let (call, delta, gamma) = if call < gap.max(0.) {
                (gap.max(0.), if gap > 0. { alpha0 } else { 0. }, 0.)
            } else if call > discount_average {
                (discount_average, alpha0, 0.)
            } else {
                (
                    call,
                    df_r * (value - weight * first),
                    df_r * weight * weight * (second - first) / spec.spot,
                )
            };
            return Ok(VecerAsianResult {
                price: if spec.is_call { call } else { call - gap },
                delta: if spec.is_call { delta } else { delta - alpha0 },
                gamma,
                vecer_z0: z0,
                expected_average: expected_avg,
            });
        }
        // Keep the terminal cell at the scale of average volatility when
        // the payoff is near-deterministic or the strike dominates the span.
        if width < 0.05 || z0 < -2. * alpha0 {
            scaled_unit = Some(width * alpha0);
        }
    }
    // Center a narrow payoff in the dividend-adjusted coordinate
    // Y=exp(q(T-t)) Z. Its generator is driftless, even when the
    // average-strike kink is far from zero.
    let centered =
        width < 0.05 && scaled_unit.is_none() && matches!(spec.exercise, FdExerciseStyle::European);
    let (state, loading, discount, rate, dividend) = if centered {
        let carry = spec.rate - spec.div;
        let df = (-carry * spec.expiry).exp();
        let shares = measure.alpha(0., spec.expiry, carry, 0., false);
        let past = match spec.strike_type {
            AsianStrikeType::AveragePrice { strike } => measure.a_past - strike,
            AsianStrikeType::AverageStrike { .. } => measure.a_past,
        };
        let constant = df * past / spec.spot;
        let x = shares + df * measure.w_zero + constant - kink_z;
        scaled_unit = Some(width * shares.max(kink_z).max(x.abs()));
        (x, constant, (-spec.div * spec.expiry).exp(), carry, 0.)
    } else {
        (z0, c0_const / spec.spot, 1., spec.rate, spec.div)
    };
    let steps = measure.time_steps(spec, spec.nt, damp);
    let grid = if let Some(unit) = scaled_unit {
        if !(unit > 0. && unit.is_finite() && (state / unit).is_finite()) {
            return Err(PdeError::SolverFailed("unrepresentable Večer Asian mesh"));
        }
        let extent = 12_f64.max(2. * (state / unit).abs());
        SinhGrid1D::new(spec.nz, -extent, extent, 0., 0.25)
    } else {
        let vol_scale = (width * ((z0 - alpha0).abs() + 0.5 * alpha0.abs())).max(0.15 * width);
        let half_span = (5.0 * vol_scale + (z0 - kink_z).abs() + 0.35).max(0.8);
        let z_min = z0.min(kink_z) - half_span;
        let z_max = z0.max(kink_z) + half_span;
        let c_sinh = (0.03 * vol_scale.max(0.25)).max(0.008);
        SinhGrid1D::new(spec.nz, z_min, z_max, kink_z, c_sinh)
    };
    let z_nodes = &grid.nodes;
    let nz = z_nodes.len();

    // Symmetric cell-averaged terminal payoff u(T, Z) around kink_z (zero stretching Jensen bias!).
    let mut u = vec![0.0; nz];
    let terminal_kink = if centered { 0. } else { kink_z };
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
                let gap = if centered {
                    -strike_gearing * z
                } else {
                    1. - strike_gearing * z
                };
                (if spec.is_call { gap } else { -gap }).max(0.)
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
            if zl < terminal_kink && zr > terminal_kink {
                let i_left =
                    0.5 * (term_payoff(zl) + term_payoff(terminal_kink)) * (terminal_kink - zl);
                let i_right =
                    0.5 * (term_payoff(terminal_kink) + term_payoff(zr)) * (zr - terminal_kink);
                u[i] = (i_left + i_right) / hz;
            } else {
                u[i] = term_payoff(z_nodes[i]);
            }
        }
    }

    let half_sig2 = 0.5 * spec.sigma * spec.sigma;

    // Inside a backward step, include a fixing at t_from and exclude one at t_to.
    let build_vecer_op = |t_phys: f64, include_at_right_knot: bool, op: &mut TridiagOp1D<f64>| {
        let alpha_t = measure.alpha(t_phys, spec.expiry, rate, dividend, include_at_right_knot);
        let alpha_t = if centered { alpha_t - kink_z } else { alpha_t };
        if let Some(unit) = scaled_unit {
            vecer_operator(&grid, op, dividend, |z| {
                let diffusion = spec.sigma * z - (spec.sigma / unit) * alpha_t;
                0.5 * diffusion * diffusion
            });
        } else {
            vecer_operator(&grid, op, dividend, |z| {
                half_sig2 * (z - alpha_t) * (z - alpha_t)
            });
        }
    };

    let trbdf2 = TrBdf2Stepper::default();
    let mut op = TridiagOp1D::new(nz);
    let mut lu = vec![0.0; nz];
    let mut rhs = vec![0.0; nz];
    let mut next_u = vec![0.0; nz];
    let mut c_scratch = vec![0.0; nz];

    // A nonzero fixed strike uses the 2D engine above. For homogeneous
    // payoffs we can recover either side of a fixing directly from Z.
    let project = |time: f64, values: &mut [f64]| {
        if !spec.exercise.is_active(time) {
            return;
        }
        let w = measure.elapsed_weight(time);
        let current = measure
            .discrete_future
            .binary_search_by(|(t, _)| t.total_cmp(&time))
            .ok()
            .map_or(0., |i| measure.discrete_future[i].1);
        let after = measure.alpha(time, spec.expiry, spec.rate, spec.div, false);
        let acc = (spec.rate * (spec.expiry - time)).exp();
        for (elapsed, hedge) in [(w, after), (w - current, after + current / acc)] {
            if elapsed > 0. {
                for (p, &z) in values.iter_mut().zip(z_nodes) {
                    let a = (z - hedge) * acc / elapsed;
                    if a >= 0. {
                        *p = p.max(term_payoff(a));
                    }
                }
            }
            if current == 0. {
                break;
            }
        }
    };
    project(spec.expiry, &mut u);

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
                    trbdf2.step_1d_with(&mut u, 0.0, h, |tau_sub, op_sub| {
                        let t_eval = (t_from - tau_sub).clamp(t_to, t_from);
                        build_vecer_op(t_eval, tau_sub == 0.0, op_sub);
                    })?;
                }
                Fd1dScheme::CrankNicolsonRannacher { .. } => {
                    build_vecer_op(t_from, true, &mut op);
                    op.apply_into(&u, &mut lu);
                    for i in 0..nz {
                        rhs[i] = u[i] + 0.5 * h * lu[i];
                    }
                    build_vecer_op(t_to, false, &mut op);
                    op.solve_implicit(&rhs, 0.5 * h, false, &mut next_u, &mut c_scratch);
                    std::mem::swap(&mut u, &mut next_u);
                }
            }
        }

        // At time zero compare with the exact quoted observation after
        // interpolation, avoiding interpolation across the exercise kink.
        if t_to > 0. {
            project(t_to, &mut u);
        }
    }

    let unit = scaled_unit.unwrap_or(1.);
    let (u0, uz, uzz) = lagrange_1d_jet(z_nodes, &u, state / unit);
    let price = (spec.spot * discount * (unit * u0)).max(0.);
    let delta = discount * (unit * u0 - loading * uz);
    let gamma = discount * loading * (loading * uzz / unit) / spec.spot;
    if spec.exercise.is_active(0.) && measure.w_past + measure.w_zero > 0. {
        let now = spec.strike_type.exercise_value(
            spec.spot,
            0.,
            spec.is_call,
            measure.a_past,
            measure.w_past,
            measure.w_zero,
            true,
        );
        if now.price >= price {
            return Ok(VecerAsianResult {
                price: now.price,
                delta: now.delta,
                gamma: 0.,
                vecer_z0: z0,
                expected_average: expected_avg,
            });
        }
    }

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

// Evolve spot at each fixed running average. The average and dividend
// jumps are applied outside this step, in the order of the contract.
pub(crate) fn advance_stock_columns(
    u: &mut [f64],
    op: &TridiagOp1D,
    h: f64,
    damp: bool,
    scheme: Fd1dScheme,
) -> Result<(), PdeError> {
    let n = op.len();
    let m = u.len() / n;
    let mut col = vec![0.; n];
    let mut next = vec![0.; n];
    let mut scratch = vec![0.; n];
    let trbdf2 = TrBdf2Stepper::default();
    for j in 0..m {
        for (x, row) in col.iter_mut().zip(u.chunks_exact(m)) {
            *x = row[j];
        }
        if !damp && scheme == Fd1dScheme::TrBdf2 {
            trbdf2.step_1d(&mut col, h, op)?;
        } else {
            let dt = if damp { h } else { 0.5 * h };
            if !damp {
                op.apply_into(&col, &mut next);
                for (x, &dx) in col.iter_mut().zip(&next) {
                    *x += dt * dx;
                }
            }
            op.solve_implicit(&col, dt, false, &mut next, &mut scratch);
            std::mem::swap(&mut col, &mut next);
        }
        for (&x, row) in col.iter().zip(u.chunks_exact_mut(m)) {
            row[j] = x;
        }
    }
    Ok(())
}

// The two axes are z=(S/F-1)/scale and the forward-weighted average
// of z since averaging began. Both have order-one width even when the
// volatility or the averaging window is small.
fn price_early_exercise_fixed_strike_2d(
    spec: &VecerAsianSpec,
    measure: ParsedMeasure,
    strike: f64,
    (start, end, density): (f64, f64, f64),
    expected_avg: f64,
) -> Result<VecerAsianResult, PdeError> {
    let n = spec.nz.clamp(61, 161);
    let steps = measure.time_steps(spec, spec.nt.max(60), effective_damping(spec.scheme, 0));
    let (grid, scale) = forward_axis(n, spec.sigma * end.sqrt())?;
    let z = &grid.nodes;
    let vol: Vec<_> = z.iter().map(|x| spec.sigma * (1. / scale + x)).collect();
    let op = diffusion_op(&grid, &vol);
    let carry = spec.rate - spec.div;
    let mass = |t: f64| {
        let len = t.min(end).max(start) - start;
        (density * len) * (carry * start).exp() * exprel_f64(carry * len)
    };
    let total = mass(end);
    let unit = scale * total;
    if !(unit.is_finite() && unit > 0.) {
        return Err(PdeError::SolverFailed(
            "unrepresentable Asian forward weight",
        ));
    }
    // Accumulated deterministic gap in units of S_0 times 'unit'.
    let gap = |t: f64| {
        let len = t.min(end).max(start) - start;
        let x = carry * len;
        let growth = (carry * start).exp_m1()
            + (carry * start).exp() * x * ql_math::ou_moments::decay_moment2(-x);
        let past = measure.a_past - strike * measure.w_past;
        let future = (spec.spot - strike) / spec.spot + growth;
        (past / spec.spot + (density * len) * future) / unit
    };
    let terminal_gap = gap(end);
    let (payoff, _) = build_spot_cell_averaged_payoff(z, -terminal_gap, spec.is_call);
    let mut u = payoff.repeat(n);
    let shift = |values: &mut [f64], weight: f64| {
        for (i, row) in values.chunks_exact_mut(n).enumerate() {
            if weight == 1. {
                // The first observation initializes the average.
                let first = row[i];
                row.fill(first);
            } else {
                let spline = MonotoneCubicSpline::new(z, row);
                for (p, &a) in row.iter_mut().zip(z) {
                    *p = spline.eval(weight.mul_add(z[i] - a, a));
                }
            }
        }
    };
    let cp = if spec.is_call { 1. } else { -1. };
    for (from, to, damp) in steps {
        if to < end {
            // Split the exact integrated forward weight over the two
            // endpoints of the diffusion step. Both shifts are convex.
            let before = mass(to);
            let half = 0.5 * (mass(from) - before);
            if half > 0. {
                shift(&mut u, half / (before + 2. * half));
            }
            advance_stock_columns(&mut u, &op, from - to, damp, spec.scheme)?;
            if half > 0. {
                shift(&mut u, half / (before + half));
            }
        }
        let elapsed = measure.elapsed_weight(to);
        if elapsed > 0. && spec.exercise.is_active(to) {
            let intercept = gap(to);
            let slope = mass(to) / total;
            let factor = (spec.rate * (spec.expiry - to)).exp() / elapsed;
            for row in u.chunks_exact_mut(n) {
                for (p, &a) in row.iter_mut().zip(z) {
                    *p = p.max(factor * (cp * slope.mul_add(a, intercept)).max(0.));
                }
            }
        }
    }
    // After undoing the first fixing, all columns are identical.
    let values: Vec<_> = u.chunks_exact(n).map(|row| row[0]).collect();
    let (value, first, second) = lagrange_1d_jet(z, &values, 0.);
    let df = (-spec.rate * spec.expiry).exp();
    Ok(VecerAsianResult {
        price: spec.spot * (unit * df * value.max(0.)),
        delta: df * total * first,
        gamma: df * total * second / scale / spec.spot,
        vecer_z0: df * unit * terminal_gap,
        expected_average: expected_avg,
    })
}
