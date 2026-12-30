//! Defaultable Equity Jump-Diffusion (`DEJD`) model (Andersen & Buffum 2002 / ORE
//! `DefaultableEquityJumpDiffusionModel`): state-dependent default hazard intensity
//! $h(t, S) = h_0(t)\,(S_0 / S)^p$ with fractional jump-to-recovery loss $\eta \in [0, 1]$,
//! Crank-Nicolson / Rannacher backward PDE pricing, conservative forward Fokker-Planck
//! density evolution, and `Alternating` / `Simultaneous` calibration with exact `<T: Real>` AD.

use crate::cross_asset_model::{DividendYieldSpec, forward_hazard};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::scaled_math::{hypot, log_ratio};
use ql_math::{MathError, solve_tridiagonal};
use ql_vol::{black76_price, black76_undiscounted, implied_black_vol};
use thiserror::Error;

/// Errors returned by [`DefaultableEquityJumpDiffusion`] construction, PDE pricing,
/// Fokker-Planck evolution, and calibration routines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DejdError {
    #[error("invalid DEJD parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("invalid DEJD time grid: {0}")]
    InvalidTimeGrid(&'static str),
    #[error("DEJD parameter length mismatch: {0}")]
    ParameterLengthMismatch(&'static str),
    #[error("DEJD calendar or variance/survival arbitrage at step {step} (expiry = {expiry})")]
    CalendarArbitrage { step: usize, expiry: f64 },
    #[error("DEJD calibration failed at step {step}: {reason}")]
    CalibrationFailed { step: usize, reason: &'static str },
    #[error(transparent)]
    Math(#[from] MathError),
}

type DejdResult<R> = Result<R, DejdError>;

#[inline]
fn cal_err(step: usize, reason: &'static str) -> DejdError {
    DejdError::CalibrationFailed { step, reason }
}
#[inline]
fn req(ok: bool, err: DejdError) -> DejdResult<()> {
    if ok { Ok(()) } else { Err(err) }
}
#[inline]
fn cpos<T: Real>(x: T, m: &'static str) -> DejdResult<T> {
    req(
        x.all_lanes_finite() && x.val() > 0.0,
        DejdError::InvalidParameter(m),
    )
    .map(|()| x)
}
#[inline]
fn cnneg<T: Real>(x: T, m: &'static str) -> DejdResult<T> {
    req(
        x.all_lanes_finite() && x.val() >= 0.0,
        DejdError::InvalidParameter(m),
    )
    .map(|()| x)
}

/// Smooth $C^\infty$ upper ceiling matching `x` identically when `x <= cap - 40 * width`.
#[inline]
fn smooth_cap_upper<T: Real>(x: T, cap: f64, width: f64) -> T {
    if width == 0.0 {
        return x.min_val(T::from_f64(cap));
    }
    let u = (x - cap) / width;
    let uv = u.val();
    if uv < -40.0 {
        x
    } else if uv > 40.0 {
        T::from_f64(cap)
    } else if uv >= 0.0 {
        T::from_f64(cap) - (-u).exp().ln_1p() * width
    } else {
        x - u.exp().ln_1p() * width
    }
}

/// Calibration bootstrap strategy for piecewise-constant $(h_0(t_k), \sigma(t_k))$ strips.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DejdBootstrapMode {
    #[default]
    Alternating,
    Simultaneous,
}

/// Numerical PDE and bootstrap solver configuration for [`DefaultableEquityJumpDiffusion`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DejdGridConfig {
    pub space_steps: usize,
    pub time_steps_per_year: usize,
    pub rannacher_steps: usize,
    pub std_dev_width: f64,
    pub max_hazard_rate: f64,
    pub force_fokker_planck: bool,
    pub tolerance: f64,
    pub max_outer_iters: usize,
    /// Optional explicit log-spot grid bounds `(x_min, x_max)` with `x_min < 0 < x_max`.
    /// When `None`, bounds are sized automatically from drift, volatility, and strike.
    pub log_spot_bounds: Option<(f64, f64)>,
}

impl Default for DejdGridConfig {
    fn default() -> Self {
        Self {
            space_steps: 161,
            time_steps_per_year: 48,
            rannacher_steps: 4,
            std_dev_width: 6.5,
            max_hazard_rate: 25.0,
            force_fokker_planck: false,
            tolerance: 1e-10,
            max_outer_iters: 40,
            log_spot_bounds: None,
        }
    }
}

impl DejdGridConfig {
    fn validate<T: Real>(&self) -> DejdResult<()> {
        let bounds_ok = self
            .log_spot_bounds
            .is_none_or(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < 0.0 && hi > 0.0);
        let ok = self.space_steps >= 21
            && std::alloc::Layout::array::<T>(self.space_steps).is_ok()
            && std::alloc::Layout::array::<Dual<2>>(self.space_steps).is_ok()
            && self.time_steps_per_year >= 4
            && self.std_dev_width.is_finite()
            && self.std_dev_width >= 3.0
            && self.max_hazard_rate.is_finite()
            && self.max_hazard_rate > 0.0
            && self.tolerance.is_finite()
            && self.tolerance > 0.0
            && self.max_outer_iters >= 1
            && bounds_ok;
        req(ok, DejdError::InvalidParameter("invalid DEJD grid config"))
    }
}

/// Market calibration pillar specifying target survival probability $Q_{\mathrm{mkt}}(0, T_k)$
/// and vanilla equity call price $C_{\mathrm{mkt}}(0, T_k)$ at `maturity > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DejdMarketPoint<T: Real = f64> {
    pub maturity: f64,
    pub survival_prob: T,
    pub call_price: T,
    pub strike: Option<T>,
}

impl<T: Real> DejdMarketPoint<T> {
    pub fn from_call_price(m: f64, q: T, call: T, strike: Option<T>) -> Self {
        Self {
            maturity: m,
            survival_prob: q,
            call_price: call,
            strike,
        }
    }

    pub fn from_atm_black_vol(
        maturity: f64,
        survival_prob: T,
        spot0: T,
        rate_curve: &impl YieldTermStructure<T>,
        div_spec: &DividendYieldSpec<T>,
        atm_vol: T,
    ) -> DejdResult<Self> {
        TapeScope::rollback_on_err(|| {
            req(
                maturity.is_finite() && maturity > 0.0,
                DejdError::InvalidTimeGrid("maturity > 0"),
            )?;
            cpos(spot0, "spot0 > 0")?;
            cpos(atm_vol, "ATM vol > 0")?;
            cpos(survival_prob, "survival probability > 0")?;
            req(
                survival_prob.val() <= 1.0,
                DejdError::InvalidParameter("survival probability <= 1"),
            )?;
            cpos(rate_curve.discount_factor(maturity), "P(0, T) > 0")?;
            let qdf = cpos(div_spec.discount_factor(maturity), "Q_div(0, T) > 0")?;
            // At the forward strike the discount cancels by homogeneity.
            let call_price = cnneg(
                black76_price(spot0, spot0, atm_vol, T::from_f64(maturity), qdf, true),
                "invalid ATM premium",
            )?;
            Ok(Self {
                maturity,
                survival_prob,
                call_price,
                strike: None,
            })
        })
    }
}

/// Forward Fokker-Planck surviving probability distribution and default-absorbed mass at `maturity`.
#[derive(Clone, Debug, PartialEq)]
pub struct DejdDensitySlice<T: Real = f64> {
    pub maturity: f64,
    pub log_spots: Vec<f64>,
    pub dx: f64,
    pub spot_index: usize,
    pub surviving_masses: Vec<T>,
    pub surviving_density: Vec<T>,
    /// Post-default mass in the same log coordinate as the surviving
    /// shares. The recovered share price at node x is
    /// `(1 - eta) * spot0 * exp(x)`. For passive total loss only the atom
    /// `default_absorbed_mass` is needed and the vector stays zero.
    pub post_default_masses: Vec<T>,
    pub survival_probability: T,
    pub default_absorbed_mass: T,
}

impl<T: Real> DejdDensitySlice<T> {
    pub fn european_option_price(
        &self,
        spot0: T,
        discount_factor: T,
        strike: T,
        eta: T,
        is_call: bool,
    ) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            cpos(spot0, "spot0 > 0")?;
            cpos(discount_factor, "discount_factor > 0")?;
            cpos(strike, "strike > 0")?;
            cnneg(eta, "eta >= 0")?;
            req(
                eta.val() <= 1.0,
                DejdError::InvalidParameter("eta in [0, 1]"),
            )?;
            let n = self.log_spots.len();
            req(
                n > 0
                    && self.surviving_masses.len() == n
                    && self.post_default_masses.len() == n
                    && self.dx.is_finite()
                    && self.dx > 0.0
                    && self.maturity.is_finite()
                    && self.maturity >= 0.0,
                DejdError::InvalidParameter("invalid density grid"),
            )?;
            if self.maturity == 0.0 {
                return Ok(discount_factor * intrinsic(spot0, strike, is_call));
            }
            let u = integrate_masses(
                &self.log_spots,
                self.dx,
                &self.surviving_masses,
                &self.post_default_masses,
                self.default_absorbed_mass,
                spot0,
                strike,
                eta,
                is_call,
            );
            cnneg(discount_factor * u, "invalid density option value")
        })
    }
}

/// Backward Crank-Nicolson / Rannacher PDE valuation result at $t = 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct DejdBackwardPdeResult<T: Real = f64> {
    pub price: T,
    pub log_spots: Vec<f64>,
    pub values: Vec<T>,
    pub spot_index: usize,
    pub grid_delta: T,
}

/// Calibration report returned by [`DefaultableEquityJumpDiffusion::calibrate`].
#[derive(Clone, Debug, PartialEq)]
pub struct DejdCalibrationResult<T: Real = f64> {
    pub model: DefaultableEquityJumpDiffusion<T>,
    pub mode: DejdBootstrapMode,
    pub used_fokker_planck: bool,
    pub max_survival_error: f64,
    pub max_call_rel_error: f64,
    pub terminal_density: Option<DejdDensitySlice<T>>,
}

#[derive(Clone, Debug)]
struct LogGrid {
    x: Vec<f64>,
    dx: f64,
    i0: usize,
}

impl LogGrid {
    fn build(x_min: f64, x_max: f64, n: usize) -> DejdResult<Self> {
        let dx = (x_max - x_min) / ((n - 1) as f64);
        req(
            dx.is_finite() && dx > 0.0 && (1.0 / dx).is_finite(),
            DejdError::InvalidParameter("invalid log-spot spacing"),
        )?;
        let i0 = ((-x_min) / dx).round().clamp(2.0, (n - 3) as f64) as usize;
        let x = (0..n).map(|i| ((i as f64) - (i0 as f64)) * dx).collect();
        Ok(Self { x, dx, i0 })
    }

    fn integrate_call<T: Real>(&self, ms: &[T], md: &[T], q: T, spot0: T, k: T, eta: T) -> T {
        integrate_masses(&self.x, self.dx, ms, md, T::one() - q, spot0, k, eta, true)
    }
}

#[inline]
fn exp_fitted<T: Real>(carry: T, diff: T, dx: f64) -> (T, T) {
    // Preserve the fitted up/down ratio exp((carry−D) dx / D).
    // Fix the common scale by L exp(x) = carry exp(x), so the drift
    // compensates the jump exactly, even in the zero-diffusion limit.
    let up = 1. / dx.exp_m1();
    let down = -1. / (-dx).exp_m1();
    let positive = carry.val() >= 0.;
    let c = if positive { carry } else { -carry };
    // Keep the historical upwind limit only when diffusion is unresolved
    // on this mesh. Individual O(1/D) curvatures otherwise swamp the
    // finite carry risk when neighboring mass jets are rounded.
    let unresolved = diff.val() <= 1e-18 && diff.val() <= f64::EPSILON * dx * dx;
    let (main, other) = if unresolved || c.val() * dx > 750. * diff.val() {
        (c, T::zero())
    } else {
        let z = c * dx / diff;
        let main = if z.val() < 0.5 {
            (diff / dx) / ql_math::ou_moments::decay_ratio(z)
        } else {
            c / -(-z).exp_m1()
        };
        (main, main * (-z).exp())
    };
    if positive {
        (other * down, main * up)
    } else {
        (main * down, other * up)
    }
}

#[inline]
fn intrinsic<T: Real>(spot: T, strike: T, is_call: bool) -> T {
    (if is_call {
        spot - strike
    } else {
        strike - spot
    })
    .max_val(T::zero())
}

#[inline]
fn cell_payoff<T: Real>(xi: f64, dx: f64, spot0: T, strike: T, xk: T, is_call: bool) -> T {
    let (a, b) = (xi - 0.5 * dx, xi + 0.5 * dx);
    let k = xk.val();
    if (is_call && k >= b) || (!is_call && k <= a) {
        return T::zero();
    }
    if k > a && k < b {
        // K (exp(y)−1−y) / dx, with the appropriate cell endpoint.
        let y = T::from_f64(if is_call { b } else { a }) - xk;
        return strike * (y / dx) * y * ql_math::ou_moments::decay_moment2(-y);
    }
    let spread = if dx < 1e-4 && (xi - k).abs() < 1e-4 {
        let w = dx * dx;
        let correction = (w / 24.) * (1. + w / 80.);
        strike * ((T::from_f64(xi) - xk).exp_m1() * (1. + correction) + correction)
    } else {
        spot0 * (a.exp() * (dx.exp_m1() / dx)) - strike
    };
    if is_call { spread } else { -spread }
}

#[allow(clippy::too_many_arguments)]
fn integrate_masses<T: Real>(
    x: &[f64],
    dx: f64,
    ms: &[T],
    md: &[T],
    def_mass: T,
    spot0: T,
    strike: T,
    eta: T,
    is_call: bool,
) -> T {
    let recovery = (T::one() - eta) * spot0;
    let xk = log_ratio(strike, spot0);
    let recovered_strike = (recovery.val() > 0.).then(|| log_ratio(strike, recovery));
    let mut sum = if eta.val() == 1. && !is_call {
        def_mass * strike
    } else {
        T::zero()
    };
    for i in 0..x.len() {
        let p = cell_payoff(x[i], dx, spot0, strike, xk, is_call);
        if p.val() != 0. || p.has_nonzero_derivative_lanes() {
            sum += ms[i] * p;
        }
        if let Some(k) = recovered_strike {
            sum += md[i] * cell_payoff(x[i], dx, recovery, strike, k, is_call);
        } else if !is_call && recovery.has_nonzero_derivative_lanes() {
            // Derivative of the put payoff at total loss. Its constant
            // strike component was priced by the absorbed mass above.
            sum -= md[i] * recovery * ((x[i] - 0.5 * dx).exp() * (dx.exp_m1() / dx));
        }
    }
    sum
}

#[inline]
fn hazard_width(cap: f64) -> f64 {
    // Keep zero outside the smoothing region even for very small caps.
    (0.01 * cap).max(1e-3).min(0.02 * cap)
}

#[inline]
fn clamped_hazard<T: Real>(h0: T, p: T, x: f64, h_max: f64) -> T {
    if h0.val() == 0.0 && !h0.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let mult = if p.val() == 0.0 && !p.has_nonzero_derivative_lanes() {
        T::one()
    } else {
        smooth_cap_upper(-p * x, 20.0, 0.5).exp()
    };
    smooth_cap_upper(h0 * mult, h_max, hazard_width(h_max))
}

struct TriWs<T: Real> {
    h: Vec<T>,
    l: Vec<T>,
    d: Vec<T>,
    u: Vec<T>,
    tl: Vec<T>,
    td: Vec<T>,
    tu: Vec<T>,
    rhs: Vec<T>,
    out: Vec<T>,
    aux: Vec<T>,
    src: Vec<T>,
    tmp: Vec<T>,
}

impl<T: Real> TriWs<T> {
    fn new(n: usize) -> Self {
        let z = T::zero();
        Self {
            h: vec![z; n],
            l: vec![z; n],
            d: vec![z; n],
            u: vec![z; n],
            tl: vec![z; n.saturating_sub(1)],
            td: vec![z; n],
            tu: vec![z; n.saturating_sub(1)],
            rhs: vec![z; n],
            out: vec![z; n],
            aux: vec![z; n],
            src: vec![z; n],
            tmp: vec![z; n],
        }
    }

    fn fill_zero_flux(&mut self, g: &LogGrid, st: SubStep<T>, p: T, eta: T, h_max: f64) {
        let (n, diff) = (g.x.len(), st.sigma * st.sigma * 0.5);
        let base = st.r - st.q;
        let coefficients = |x| {
            let h = clamped_hazard(st.h0, p, x, h_max);
            (h, exp_fitted(base + eta * h, diff, g.dx))
        };
        let uniform =
            (p.val() == 0.0 && !p.has_nonzero_derivative_lanes()).then(|| coefficients(0.0));
        for i in 0..n {
            let (hi, (lf, uf)) = uniform.unwrap_or_else(|| coefficients(g.x[i]));
            self.h[i] = hi;
            let li = if i == 0 { T::zero() } else { lf };
            let ui = if i + 1 == n { T::zero() } else { uf };
            (self.l[i], self.u[i], self.d[i]) = (li, ui, -(li + ui) - hi);
        }
    }

    fn solve_step(&mut self, x: &[T], has_src: bool, dt: f64, th: f64, tr: bool, to_aux: bool) {
        let (n, ai, ae) = (x.len(), th * dt, (1.0 - th) * dt);
        for i in 0..n {
            let di = self.d[i];
            self.td[i] = T::one() - di * ai;
            let mut r = x[i] + di * x[i] * ae;
            if has_src {
                r += self.src[i];
            }
            if i > 0 {
                let sub = if tr { self.u[i - 1] } else { self.l[i] };
                self.tl[i - 1] = -sub * ai;
                r += sub * x[i - 1] * ae;
            }
            if i + 1 < n {
                let sup = if tr { self.l[i + 1] } else { self.u[i] };
                self.tu[i] = -sup * ai;
                r += sup * x[i + 1] * ae;
            }
            self.rhs[i] = r;
        }
        let dst = if to_aux { &mut self.aux } else { &mut self.out };
        solve_tridiagonal(&self.tl, &self.td, &self.tu, &self.rhs, dst, &mut self.tmp);
    }
}

struct CalPillar<T: Real> {
    t: f64,
    q: T,
    c: T,
    df: T,
    qdf: T,
    fwd: T,
    k: T,
}

impl<T: Real> SubStep<T> {
    #[inline]
    fn new(t_lo: f64, t_hi: f64, r: T, q: T, theta: f64, h0: T, sigma: T) -> Self {
        Self {
            t_lo,
            t_hi,
            r,
            q,
            theta,
            h0,
            sigma,
        }
    }
}

#[derive(Clone, Copy)]
struct SubStep<T: Real> {
    t_lo: f64,
    t_hi: f64,
    r: T,
    q: T,
    theta: f64,
    h0: T,
    sigma: T,
}

#[derive(Clone, Copy)]
struct FpCfg<T: Real> {
    p: T,
    eta: T,
    h_max: f64,
    track_post: bool,
}

fn fp_step<T: Real>(
    g: &LogGrid,
    st: SubStep<T>,
    cfg: FpCfg<T>,
    ms: &mut [T],
    md: &mut [T],
    ws: &mut TriWs<T>,
) {
    let (n, dx, dt) = (g.x.len(), g.dx, st.t_hi - st.t_lo);
    ws.fill_zero_flux(g, st, cfg.p, cfg.eta, cfg.h_max);
    ws.solve_step(ms, false, dt, st.theta, true, false);
    if cfg.track_post {
        // Post-default GBM is homogeneous. Track the share divided by
        // the recovered fraction, so default transfers mass at the same
        // node even when the recovered price lies far below the mesh.
        for (i, &m) in ms.iter().enumerate() {
            ws.src[i] = ws.h[i] * (m * (1. - st.theta) + ws.out[i] * st.theta) * dt;
        }
        let diff = st.sigma * st.sigma * 0.5;
        let (lbs, ubs) = exp_fitted(st.r - st.q, diff, dx);
        for i in 0..n {
            let li = if i == 0 { T::zero() } else { lbs };
            let ui = if i + 1 == n { T::zero() } else { ubs };
            (ws.l[i], ws.u[i], ws.d[i]) = (li, ui, -(li + ui));
        }
        ws.solve_step(md, true, dt, st.theta, true, true);
        md.copy_from_slice(&ws.aux);
    }
    ms.copy_from_slice(&ws.out);
}

#[inline]
fn fwd_rates<T: Real>(
    rc: &impl YieldTermStructure<T>,
    ds: &DividendYieldSpec<T>,
    ta: f64,
    tb: f64,
) -> DejdResult<(T, T)> {
    let dt = tb - ta;
    req(
        dt.is_finite() && dt > 0.0,
        DejdError::InvalidTimeGrid("unrepresentable time step"),
    )?;
    let (pa, pb) = (
        cpos(rc.discount_factor(ta), "P(0,t)>0")?,
        cpos(rc.discount_factor(tb), "P(0,t)>0")?,
    );
    let growth = ds
        .log_growth(ta, tb)
        .map_err(|_| DejdError::InvalidParameter("invalid dividend carry"))?;
    Ok((
        ql_curves::log_discount_ratio(rc, ta, pa, tb, pb) / dt,
        growth / dt,
    ))
}

fn push_strip_steps<T: Real>(
    rc: &impl YieldTermStructure<T>,
    ds: &DividendYieldSpec<T>,
    win: (f64, f64),
    disc: (usize, usize, bool),
    par: (T, T),
    out: &mut Vec<SubStep<T>>,
) -> DejdResult<()> {
    let ((ta, tb), (spy, rann, rann_end), (h0, sigma)) = (win, disc, par);
    let n = if ta.next_up() == tb {
        1
    } else {
        (((tb - ta) * (spy as f64)).ceil() as usize).max(2)
    };
    let (dt, nr) = ((tb - ta) / (n as f64), (rann / 2).min(n));
    out.try_reserve(n.saturating_add(nr))
        .map_err(|_| DejdError::InvalidTimeGrid("time grid too large"))?;
    for s in 0..n {
        let a = ta + (s as f64) * dt;
        let b = if s + 1 == n {
            tb
        } else {
            ta + ((s + 1) as f64) * dt
        };
        if if rann_end { s >= n - nr } else { s < nr } {
            let m = a.midpoint(b);
            if !(a < m && m < b) {
                let (r, q) = fwd_rates(rc, ds, a, b)?;
                out.push(SubStep::new(a, b, r, q, 1., h0, sigma));
                continue;
            }
            for &(sa, sb) in &[(a, m), (m, b)] {
                let (r, q) = fwd_rates(rc, ds, sa, sb)?;
                out.push(SubStep::new(sa, sb, r, q, 1.0, h0, sigma));
            }
        } else {
            let (r, q) = fwd_rates(rc, ds, a, b)?;
            out.push(SubStep::new(a, b, r, q, 0.5, h0, sigma));
        }
    }
    Ok(())
}

/// Defaultable Equity Jump-Diffusion (`DEJD`) model with state-dependent default hazard
/// $h(t, S) = h_0(t)\,(S_0 / S)^p$ ($p \ge 0$, smoothly wing-clamped) and fractional
/// jump-to-recovery loss $\eta \in [0, 1]$:
/// $\mathrm{d}S_t / S_{t^-} = (r(t) - q(t) + \eta h(t, S_{t^-}))\,\mathrm{d}t + \sigma(t)\,\mathrm{d}W_t - \eta\,\mathrm{d}N_t$.
#[derive(Clone, Debug, PartialEq)]
pub struct DefaultableEquityJumpDiffusion<T: Real = f64> {
    spot0: T,
    step_times: Vec<f64>,
    h0: Vec<T>,
    sigma: Vec<T>,
    p: T,
    eta: T,
    max_hazard_rate: f64,
}

impl<T: Real> DefaultableEquityJumpDiffusion<T> {
    pub fn try_new(
        spot0: T,
        step_times: Vec<f64>,
        h0: Vec<T>,
        sigma: Vec<T>,
        p: T,
        eta: T,
    ) -> DejdResult<Self> {
        Self::try_new_with_hazard_cap(
            spot0,
            step_times,
            h0,
            sigma,
            p,
            eta,
            DejdGridConfig::default().max_hazard_rate,
        )
    }

    pub fn try_new_with_hazard_cap(
        spot0: T,
        step_times: Vec<f64>,
        h0: Vec<T>,
        sigma: Vec<T>,
        p: T,
        eta: T,
        max_hazard_rate: f64,
    ) -> DejdResult<Self> {
        TapeScope::rollback_on_err(|| {
            cpos(spot0, "spot0 > 0")?;
            cnneg(p, "p >= 0")?;
            cnneg(eta, "eta >= 0")?;
            req(
                eta.val() <= 1.0,
                DejdError::InvalidParameter("eta in [0, 1]"),
            )?;
            req(
                max_hazard_rate.is_finite() && max_hazard_rate > 0.0,
                DejdError::InvalidParameter("max_hazard_rate > 0"),
            )?;
            req(
                !step_times.is_empty()
                    && !step_times.iter().any(|&t| !t.is_finite() || t <= 0.0)
                    && !step_times.windows(2).any(|w| w[1] <= w[0]),
                DejdError::InvalidTimeGrid("step_times strictly increasing > 0"),
            )?;
            req(
                h0.len() == step_times.len() && sigma.len() == step_times.len(),
                DejdError::ParameterLengthMismatch("h0/sigma length mismatch"),
            )?;
            for &v in h0.iter().chain(&sigma) {
                cnneg(v, "h0/sigma >= 0")?;
            }
            Ok(Self {
                spot0,
                step_times,
                h0,
                sigma,
                p,
                eta,
                max_hazard_rate,
            })
        })
    }

    pub fn constant(spot0: T, h0: T, sigma: T, p: T, eta: T) -> DejdResult<Self> {
        Self::try_new(spot0, vec![1.0], vec![h0], vec![sigma], p, eta)
    }

    #[inline]
    pub fn spot0(&self) -> T {
        self.spot0
    }
    #[inline]
    pub fn step_times(&self) -> &[f64] {
        &self.step_times
    }
    #[inline]
    pub fn h0_pillars(&self) -> &[T] {
        &self.h0
    }
    #[inline]
    pub fn sigma_pillars(&self) -> &[T] {
        &self.sigma
    }
    #[inline]
    pub fn p(&self) -> T {
        self.p
    }
    #[inline]
    pub fn eta(&self) -> T {
        self.eta
    }
    #[inline]
    pub fn max_hazard_rate(&self) -> f64 {
        self.max_hazard_rate
    }

    #[inline]
    fn tidx(&self, t: f64) -> usize {
        self.step_times
            .partition_point(|&tk| tk < t)
            .min(self.step_times.len() - 1)
    }
    #[inline]
    pub fn h0_at(&self, t: f64) -> T {
        self.h0[self.tidx(t.max(0.0))]
    }
    #[inline]
    pub fn sigma_at(&self, t: f64) -> T {
        self.sigma[self.tidx(t.max(0.0))]
    }

    #[inline]
    pub fn hazard_rate_log_spot(&self, t: f64, x: f64) -> T {
        clamped_hazard(self.h0_at(t), self.p, x, self.max_hazard_rate)
    }

    pub fn hazard_rate(&self, t: f64, spot: T) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            req(
                t.is_finite() && t >= 0.0,
                DejdError::InvalidTimeGrid("t >= 0"),
            )?;
            cpos(spot, "spot > 0")?;
            let h0 = self.h0_at(t);
            if h0.val() == 0.0 && !h0.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let mult = if self.p.val() == 0.0 && !self.p.has_nonzero_derivative_lanes() {
                T::one()
            } else {
                smooth_cap_upper(-self.p * log_ratio(spot, self.spot0), 20., 0.5).exp()
            };
            cnneg(
                smooth_cap_upper(
                    h0 * mult,
                    self.max_hazard_rate,
                    hazard_width(self.max_hazard_rate),
                ),
                "invalid hazard",
            )
        })
    }

    fn strips(&self, t0: f64, t1: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
        let n = self.step_times.len();
        let start = self.step_times.partition_point(|&t| t <= t0).min(n - 1);
        (start..n)
            .map(move |i| {
                let a = t0.max(if i == 0 { 0. } else { self.step_times[i - 1] });
                let b = if i + 1 == n {
                    t1
                } else {
                    t1.min(self.step_times[i])
                };
                (i, b - a)
            })
            .take_while(|&(_, dt)| dt > 0.)
    }

    fn width(&self, t0: f64, t1: f64) -> T {
        self.strips(t0, t1)
            .map(|(i, dt)| self.sigma[i] * dt.sqrt())
            .reduce(hypot)
            .unwrap_or_else(T::zero)
    }

    pub fn integrated_variance(&self, t0: f64, t1: f64) -> T {
        self.strips(t0, t1).fold(T::zero(), |sum, (i, dt)| {
            let sd = self.sigma[i] * dt.sqrt();
            sum + sd * sd
        })
    }

    pub fn integrated_h0(&self, t0: f64, t1: f64) -> T {
        self.strips(t0, t1)
            .fold(T::zero(), |sum, (i, dt)| sum + self.h0[i] * dt)
    }

    fn cumulative_hazard(&self, maturity: f64) -> T {
        self.strips(0., maturity).fold(T::zero(), |sum, (i, dt)| {
            sum + clamped_hazard(self.h0[i], T::zero(), 0., self.max_hazard_rate) * dt
        })
    }

    pub fn analytic_survival_p0(&self, maturity: f64) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            req(
                maturity.is_finite() && maturity >= 0.0,
                DejdError::InvalidTimeGrid("maturity >= 0"),
            )?;
            req(
                self.p.val() == 0.0 && !self.p.has_nonzero_derivative_lanes(),
                DejdError::InvalidParameter("requires constant p == 0"),
            )?;
            cnneg(
                (-self.cumulative_hazard(maturity)).exp(),
                "invalid survival probability",
            )
        })
    }

    /// Exact Merton defaultable Black-Scholes European call/put price ($p = 0, \eta = 1$).
    pub fn analytic_option_price_p0_eta1(
        &self,
        rate_curve: &impl YieldTermStructure<T>,
        div_spec: &DividendYieldSpec<T>,
        strike: T,
        maturity: f64,
        is_call: bool,
    ) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            req(
                maturity.is_finite() && maturity >= 0.0,
                DejdError::InvalidTimeGrid("maturity >= 0"),
            )?;
            cpos(strike, "strike > 0")?;
            req(
                self.p.val() == 0.0
                    && !self.p.has_nonzero_derivative_lanes()
                    && self.eta.val() == 1.
                    && !self.eta.has_nonzero_derivative_lanes(),
                DejdError::InvalidParameter("requires p == 0 and eta == 1"),
            )?;
            if maturity == 0.0 {
                return Ok(intrinsic(self.spot0, strike, is_call));
            }
            let df = cpos(rate_curve.discount_factor(maturity), "P(0, T) > 0")?;
            let rate = ql_curves::log_discount_ratio(rate_curve, 0., T::one(), maturity, df);
            let div = div_spec
                .log_growth(0., maturity)
                .map_err(|_| DejdError::InvalidParameter("invalid dividend carry"))?;
            let h = self.cumulative_hazard(maturity);
            // The surviving law has extra carry h and discount exp(−h).
            // At unit time the integrated rates and total width go directly
            // into the common Black kernel. Puts also own the atom at zero.
            let value = ql_vol::black_scholes_price(
                self.spot0,
                strike,
                self.width(0., maturity),
                T::one(),
                rate + h,
                div,
                is_call,
            );
            let atom = if is_call {
                T::zero()
            } else {
                -(strike * df) * (-h).exp_m1()
            };
            cnneg(value + atom, "invalid defaultable Black value")
        })
    }

    fn strip_bounds(&self, maturity: f64) -> Vec<f64> {
        let mut pts = vec![0.0];
        pts.extend(
            self.step_times
                .iter()
                .copied()
                .filter(|&tk| tk > 0. && tk < maturity),
        );
        pts.push(maturity);
        pts
    }

    fn primal_grid(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        maturity: f64,
        strike: Option<T>,
        cfg: &DejdGridConfig,
    ) -> DejdResult<LogGrid> {
        if let Some((lo, hi)) = cfg.log_spot_bounds {
            return LogGrid::build(lo, hi, cfg.space_steps);
        }
        let (mut d_min, mut d_max) = (0.0_f64, 0.0_f64);
        let mut hazard = 0.0;
        for w in self.strip_bounds(maturity).windows(2) {
            let t = w[1];
            if t > 0.0 {
                let df = cpos(rc.discount_factor(t), "P(0,t)>0")?.val();
                let qdf = cpos(ds.discount_factor(t), "Q(0,t)>0")?.val();
                hazard +=
                    clamped_hazard(self.h0_at(t).val(), 0., 0., self.max_hazard_rate) * (t - w[0]);
                let d = log_ratio(qdf, df) + self.eta.val() * hazard;
                (d_min, d_max) = (d_min.min(d), d_max.max(d));
            }
        }
        let s_tot = self
            .integrated_variance(0.0, maturity)
            .val()
            .sqrt()
            .max(0.05 * maturity.sqrt().max(0.1));
        let half = cfg.std_dev_width * s_tot;
        let (mut lo, mut hi) = ((d_min - half).min(-0.5), (d_max + half).max(0.5));
        if let Some(k) = strike {
            let xk = log_ratio(k.val(), self.spot0.val());
            (lo, hi) = (lo.min(xk - 2.5 * s_tot), hi.max(xk + 2.5 * s_tot));
        }
        LogGrid::build(lo, hi, cfg.space_steps)
    }

    fn all_substeps(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        maturity: f64,
        cfg: &DejdGridConfig,
        rann_end: bool,
    ) -> DejdResult<Vec<SubStep<T>>> {
        let bnd = self.strip_bounds(maturity);
        let ns = bnd.len() - 1;
        let mut out = Vec::new();
        for i in 0..ns {
            let (ta, tb) = (bnd[i], bnd[i + 1]);
            let r = if (rann_end && i + 1 == ns) || (!rann_end && i == 0) {
                cfg.rannacher_steps
            } else {
                0
            };
            let par = (self.h0_at(tb), self.sigma_at(tb));
            push_strip_steps(
                rc,
                ds,
                (ta, tb),
                (cfg.time_steps_per_year, r, rann_end),
                par,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Forward Fokker-Planck density evolution up to `maturity >= 0`.
    pub fn fokker_planck_density(
        &self,
        rate_curve: &impl YieldTermStructure<T>,
        div_spec: &DividendYieldSpec<T>,
        maturity: f64,
        config: &DejdGridConfig,
    ) -> DejdResult<DejdDensitySlice<T>> {
        TapeScope::rollback_on_err(|| {
            config.validate::<T>()?;
            req(
                maturity.is_finite() && maturity >= 0.0,
                DejdError::InvalidTimeGrid("maturity >= 0"),
            )?;
            let g = self.primal_grid(rate_curve, div_spec, maturity.max(0.05), None, config)?;
            let n = g.x.len();
            let (mut ms, mut md) = (vec![T::zero(); n], vec![T::zero(); n]);
            ms[g.i0] = T::one();
            if maturity > 0.0 {
                let cfg = FpCfg {
                    p: self.p,
                    eta: self.eta,
                    h_max: self.max_hazard_rate,
                    track_post: self.eta.val() != 1. || self.eta.has_nonzero_derivative_lanes(),
                };
                let steps = self.all_substeps(rate_curve, div_spec, maturity, config, false)?;
                let mut ws = TriWs::new(n);
                for &st in &steps {
                    fp_step(&g, st, cfg, &mut ms, &mut md, &mut ws);
                }
            }
            let surv = ms.iter().copied().fold(T::zero(), |a, b| a + b);
            req(
                surv.all_lanes_finite() && md.iter().all(Real::all_lanes_finite),
                DejdError::InvalidParameter("non-finite density"),
            )?;
            Ok(DejdDensitySlice {
                maturity,
                log_spots: g.x,
                dx: g.dx,
                spot_index: g.i0,
                surviving_density: ms.iter().map(|&m| m / g.dx).collect(),
                surviving_masses: ms,
                post_default_masses: md,
                survival_probability: surv,
                default_absorbed_mass: T::one() - surv,
            })
        })
    }

    pub fn survival_probability_fp(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        maturity: f64,
        cfg: &DejdGridConfig,
    ) -> DejdResult<T> {
        Ok(self
            .fokker_planck_density(rc, ds, maturity, cfg)?
            .survival_probability)
    }

    pub fn european_option_price_fp(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        strike: T,
        maturity: f64,
        is_call: bool,
        cfg: &DejdGridConfig,
    ) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            let df = cpos(rc.discount_factor(maturity), "P(0, T) > 0")?;
            self.fokker_planck_density(rc, ds, maturity, cfg)?
                .european_option_price(self.spot0, df, strike, self.eta, is_call)
        })
    }

    /// Backward Crank-Nicolson / Rannacher PDE European call/put valuation with exact recovery source.
    pub fn european_option_pde(
        &self,
        rate_curve: &impl YieldTermStructure<T>,
        div_spec: &DividendYieldSpec<T>,
        strike: T,
        maturity: f64,
        is_call: bool,
        config: &DejdGridConfig,
    ) -> DejdResult<DejdBackwardPdeResult<T>> {
        TapeScope::rollback_on_err(|| {
            config.validate::<T>()?;
            req(
                maturity.is_finite() && maturity >= 0.0,
                DejdError::InvalidTimeGrid("maturity >= 0"),
            )?;
            cpos(strike, "strike > 0")?;
            let g = self.primal_grid(
                rate_curve,
                div_spec,
                maturity.max(0.05),
                Some(strike),
                config,
            )?;
            let (n, dx) = (g.x.len(), g.dx);
            let mut v: Vec<T> = if maturity == 0.0 {
                g.x.iter()
                    .map(|&xi| intrinsic(self.spot0 * xi.exp(), strike, is_call))
                    .collect()
            } else {
                let xk = log_ratio(strike, self.spot0);
                g.x.iter()
                    .map(|&xi| cell_payoff(xi, dx, self.spot0, strike, xk, is_call))
                    .collect()
            };

            if maturity > 0.0 {
                let df_e = cpos(rate_curve.discount_factor(maturity), "P(0, T) > 0")?;
                let qdf_e = cpos(div_spec.discount_factor(maturity), "Q_div(0, T) > 0")?;
                let tot_loss = self.eta.val() == 1. && !self.eta.has_nonzero_derivative_lanes();
                let steps = self.all_substeps(rate_curve, div_spec, maturity, config, true)?;
                let mut ws = TriWs::new(n);
                let (mut f_lo, mut f_hi) = (vec![T::zero(); n], vec![T::zero(); n]);
                let (edx, emdx) = (dx.exp(), (-dx).exp());

                let eval_rec = |te: f64, out: &mut [T]| -> DejdResult<()> {
                    if tot_loss && is_call {
                        out.fill(T::zero());
                        return Ok(());
                    }
                    let pr = df_e / cpos(rate_curve.discount_factor(te), "P(0,t)>0")?;
                    if tot_loss {
                        out.fill(strike * pr);
                        return Ok(());
                    }
                    let qr = qdf_e / cpos(div_spec.discount_factor(te), "Q(0,t)>0")?;
                    let rvol = self.width(te, maturity);
                    let ome = (T::one() - self.eta).max_val(T::zero());
                    let sc = ome * self.spot0 * (qr / pr);
                    for (&x, price) in g.x.iter().zip(out) {
                        *price = if te == maturity {
                            let sp = ome * self.spot0 * x.exp();
                            intrinsic(sp, strike, is_call)
                        } else {
                            pr * black76_undiscounted(sc * x.exp(), strike, rvol, T::one(), is_call)
                        };
                    }
                    Ok(())
                };

                // Adjacent steps share the Black recovery value, but can
                // have different hazard coefficients at a strip boundary.
                let mut saved_time = None;
                for &st in steps.iter().rev() {
                    let (dt, diff) = (st.t_hi - st.t_lo, st.sigma * st.sigma * 0.5);
                    let base = st.r - st.q;
                    eval_rec(st.t_lo, &mut f_lo)?;
                    if st.theta < 1. && saved_time != Some(st.t_hi) {
                        eval_rec(st.t_hi, &mut f_hi)?;
                    }
                    for i in 0..n {
                        let hi = clamped_hazard(st.h0, self.p, g.x[i], self.max_hazard_rate);
                        let (lf, uf) = exp_fitted(base + self.eta * hi, diff, dx);
                        if i == 0 {
                            let c0 = uf - lf * emdx;
                            (ws.l[i], ws.d[i], ws.u[i]) = (T::zero(), -c0 - (st.r + hi), c0);
                        } else if i + 1 == n {
                            let cn = uf * edx - lf;
                            (ws.l[i], ws.d[i], ws.u[i]) = (-cn, cn - (st.r + hi), T::zero());
                        } else {
                            (ws.l[i], ws.d[i], ws.u[i]) = (lf, -(lf + uf) - (st.r + hi), uf);
                        }
                        let end = if st.theta < 1. {
                            hi * f_hi[i] * (1. - st.theta)
                        } else {
                            T::zero()
                        };
                        ws.src[i] = (hi * f_lo[i] * st.theta + end) * dt;
                    }
                    std::mem::swap(&mut f_lo, &mut f_hi);
                    saved_time = Some(st.t_lo);
                    ws.solve_step(&v, true, dt, st.theta, false, false);
                    v.copy_from_slice(&ws.out);
                }
            }
            let delta = (v[g.i0 + 1] - v[g.i0 - 1]) / (self.spot0 * (2.0 * dx));
            req(
                delta.all_lanes_finite() && v.iter().all(Real::all_lanes_finite),
                DejdError::InvalidParameter("non-finite PDE result"),
            )?;
            Ok(DejdBackwardPdeResult {
                price: v[g.i0],
                log_spots: g.x,
                values: v,
                spot_index: g.i0,
                grid_delta: delta,
            })
        })
    }

    pub fn european_option_price_pde(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        strike: T,
        maturity: f64,
        is_call: bool,
        cfg: &DejdGridConfig,
    ) -> DejdResult<T> {
        Ok(self
            .european_option_pde(rc, ds, strike, maturity, is_call, cfg)?
            .price)
    }

    /// Model survival probability $Q(0, T)$ via backward PDE (adjoint to `survival_probability_fp`).
    pub fn survival_probability_pde(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        maturity: f64,
        cfg: &DejdGridConfig,
    ) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            cfg.validate::<T>()?;
            req(
                maturity.is_finite() && maturity >= 0.0,
                DejdError::InvalidTimeGrid("maturity >= 0"),
            )?;
            if maturity == 0.0 {
                return Ok(T::one());
            }
            let g = self.primal_grid(rc, ds, maturity, None, cfg)?;
            let mut v = vec![T::one(); g.x.len()];
            let steps = self.all_substeps(rc, ds, maturity, cfg, true)?;
            let mut ws = TriWs::new(g.x.len());
            for &st in steps.iter().rev() {
                ws.fill_zero_flux(&g, st, self.p, self.eta, self.max_hazard_rate);
                ws.solve_step(&v, false, st.t_hi - st.t_lo, st.theta, false, false);
                v.copy_from_slice(&ws.out);
            }
            cnneg(v[g.i0], "invalid PDE survival probability")
        })
    }

    pub fn implied_black_vol_pde(
        &self,
        rc: &impl YieldTermStructure<T>,
        ds: &DividendYieldSpec<T>,
        strike: T,
        maturity: f64,
        is_call: bool,
        cfg: &DejdGridConfig,
    ) -> DejdResult<T> {
        TapeScope::rollback_on_err(|| {
            req(
                maturity.is_finite() && maturity > 0.0,
                DejdError::InvalidTimeGrid("maturity > 0"),
            )?;
            let df = cpos(rc.discount_factor(maturity), "P(0, T) > 0")?;
            let qdf = cpos(ds.discount_factor(maturity), "Q_div(0, T) > 0")?;
            let px = self.european_option_price_pde(rc, ds, strike, maturity, is_call, cfg)?;
            implied_black_vol(
                self.spot0 * qdf / df,
                strike,
                T::from_f64(maturity),
                px / df,
                is_call,
            )
            .map_err(|_| DejdError::CalibrationFailed {
                step: 0,
                reason: "implied Black vol failed",
            })
        })
    }

    /// Bootstraps piecewise-constant $(h_0(t_k), \sigma(t_k))$ to market survival probabilities
    /// and vanilla call prices with first- and second-order implicit sensitivities
    /// on the calibrated grid. The grid is held fixed when differentiating.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate(
        spot0: T,
        rate_curve: &impl YieldTermStructure<T>,
        div_spec: &DividendYieldSpec<T>,
        p: T,
        eta: T,
        market_points: &[DejdMarketPoint<T>],
        mode: DejdBootstrapMode,
        config: &DejdGridConfig,
    ) -> DejdResult<DejdCalibrationResult<T>> {
        TapeScope::rollback_on_err(|| {
            config.validate::<T>()?;
            cpos(spot0, "spot0 > 0")?;
            cnneg(p, "p >= 0")?;
            cnneg(eta, "eta >= 0")?;
            req(
                eta.val() <= 1.0,
                DejdError::InvalidParameter("eta in [0, 1]"),
            )?;
            req(
                !market_points.is_empty(),
                DejdError::InvalidTimeGrid("requires >= 1 market point"),
            )?;

            // The log-price grid and calibrated parameters are invariant to
            // currency units. Put the price residuals on a per-100 basis.
            let unit = (spot0.val() / 100.).max(f64::from_bits(1));
            let spot = cpos(spot0 / unit, "normalized spot")?;
            let mut pil = Vec::with_capacity(market_points.len());
            for (k, pt) in market_points.iter().enumerate() {
                req(
                    pt.maturity.is_finite() && pt.maturity > 0.0,
                    DejdError::InvalidTimeGrid("T_k > 0"),
                )?;
                if k > 0 && pt.maturity <= market_points[k - 1].maturity {
                    return Err(DejdError::InvalidTimeGrid("maturities strictly increasing"));
                }
                cpos(pt.survival_prob, "Q_mkt > 0")?;
                req(
                    pt.survival_prob.val() <= 1.0,
                    DejdError::InvalidParameter("Q_mkt <= 1"),
                )?;
                if k > 0 && pt.survival_prob.val() > market_points[k - 1].survival_prob.val() {
                    return Err(DejdError::CalendarArbitrage {
                        step: k,
                        expiry: pt.maturity,
                    });
                }
                let call = cpos(pt.call_price / unit, "call_price > 0")?;
                let df = cpos(rate_curve.discount_factor(pt.maturity), "P(0,T_k)>0")?;
                let qdf = cpos(div_spec.discount_factor(pt.maturity), "Q(0,T_k)>0")?;
                let fwd = cpos(spot * qdf / df, "normalized forward")?;
                let strike = match pt.strike {
                    Some(kv) => cpos(kv / unit, "strike > 0")?,
                    None => fwd,
                };
                if call.val() <= (df * (fwd - strike).max_val(T::zero())).val() + 1e-15 {
                    return Err(cal_err(k, "call <= intrinsic"));
                }
                pil.push(CalPillar {
                    t: pt.maturity,
                    q: pt.survival_prob,
                    c: call,
                    df,
                    qdf,
                    fwd,
                    k: strike,
                });
            }

            if !config.force_fokker_planck
                && p.val() == 0.0
                && !p.has_nonzero_derivative_lanes()
                && eta.val() == 1.
                && !eta.has_nonzero_derivative_lanes()
            {
                return calibrate_analytic_p0(spot0, p, eta, &pil, mode, config);
            }

            let g = build_cal_grid(spot.val(), &pil, eta.val(), config)?;
            let n = g.x.len();
            let fp_cfg = FpCfg {
                p,
                eta,
                h_max: config.max_hazard_rate,
                track_post: eta.val() != 1. || eta.has_nonzero_derivative_lanes(),
            };
            let (mut ms_t, mut md_t) = (vec![T::zero(); n], vec![T::zero(); n]);
            ms_t[g.i0] = T::one();
            let mut ws_t = TriWs::new(n);
            let (mut h0s, mut sigs) =
                (Vec::with_capacity(pil.len()), Vec::with_capacity(pil.len()));
            let (mut prev_t, mut prev_h, mut prev_s) = (0.0_f64, 0.02_f64, 0.25_f64);
            let (mut max_q_err, mut max_c_err) = (0.0_f64, 0.0_f64);

            for (k, pl) in pil.iter().enumerate() {
                let (tk, qt, ct, df_f, k_f) =
                    (pl.t, pl.q.val(), pl.c.val(), pl.df.val(), pl.k.val());
                let mut st_t = Vec::new();
                let rann = if k == 0 { config.rannacher_steps } else { 0 };
                push_strip_steps(
                    rate_curve,
                    div_spec,
                    (prev_t, tk),
                    (config.time_steps_per_year, rann, false),
                    (T::zero(), T::zero()),
                    &mut st_t,
                )?;
                let st_f: Vec<SubStep<f64>> = st_t
                    .iter()
                    .map(|s| SubStep::new(s.t_lo, s.t_hi, s.r.val(), s.q.val(), s.theta, 0.0, 0.0))
                    .collect();
                let ms_f: Vec<f64> = ms_t.iter().map(|x| x.val()).collect();
                let md_f: Vec<f64> = md_t.iter().map(|x| x.val()).collect();
                let q_curr: f64 = ms_f.iter().sum();
                if qt > q_curr + 1e-12 {
                    return Err(DejdError::CalendarArbitrage {
                        step: k,
                        expiry: tk,
                    });
                }
                let zero_h = qt >= q_curr - 1e-14;
                let hg = if zero_h {
                    0.0
                } else {
                    let hi = -(qt / q_curr).ln() / (tk - prev_t);
                    (if k == 0 { hi } else { 0.5 * (hi + prev_h) })
                        .max(1e-5)
                        .min(config.max_hazard_rate * 0.5)
                };
                let sg = if k == 0 {
                    implied_black_vol(pl.fwd.val(), k_f, tk, ct / df_f, true)
                        .unwrap_or(0.25)
                        .clamp(0.02, 2.5)
                } else {
                    prev_s.clamp(0.02, 2.5)
                };

                let ctx = StripCtx {
                    g: &g,
                    steps: &st_f,
                    cfg: FpCfg {
                        p: p.val(),
                        eta: eta.val(),
                        h_max: config.max_hazard_rate,
                        track_post: fp_cfg.track_post,
                    },
                    spot0: spot.val(),
                    df: df_f,
                    strike: k_f,
                    ms0: &ms_f,
                    md0: &md_f,
                    qt,
                    ct,
                    step: k,
                    exp: tk,
                };
                let (hs, ss) = match mode {
                    DejdBootstrapMode::Alternating => {
                        solve_alternating(&ctx, hg, sg, zero_h, config)?
                    }
                    DejdBootstrapMode::Simultaneous => {
                        solve_simultaneous(&ctx, hg, sg, zero_h, config)?
                    }
                };
                let (qd, cd) = ctx.eval_d2(hs, ss);
                max_q_err = max_q_err.max((qd.val - qt).abs());
                max_c_err = max_c_err.max((cd.val - ct).abs() / ct.max(1e-12));

                let (j11, j12, j21, j22) = (qd.d[0], qd.d[1], cd.d[0], cd.d[1]);
                let det = j11 * j22 - j12 * j21;
                let coupled = det.is_finite() && det.abs() > 1e-24;
                if !coupled {
                    req(zero_h, cal_err(k, "singular 2x2 IFT"))?;
                    req(
                        j22.is_finite() && j22.abs() > 1e-18,
                        cal_err(k, "singular 1D IFT"),
                    )?;
                }
                let correction = |rq: T, rc: T| {
                    if coupled {
                        ((rc * j12 - rq * j22) / det, (rq * j21 - rc * j11) / det)
                    } else {
                        (T::zero(), -rc / j22)
                    }
                };
                let advance = |h, s, ms: &mut [T], md: &mut [T], ws: &mut TriWs<T>| {
                    for &step in &st_t {
                        let st = SubStep {
                            h0: h,
                            sigma: s,
                            ..step
                        };
                        fp_step(&g, st, fp_cfg, ms, md, ws);
                    }
                };
                let mut residual = |h, s| {
                    let (mut ms, mut md) = (ms_t.clone(), md_t.clone());
                    advance(h, s, &mut ms, &mut md, &mut ws_t);
                    let q = ms.iter().copied().fold(T::zero(), |a, b| a + b);
                    let c = pl.df * g.integrate_call(&ms, &md, q, spot, pl.k, eta);
                    (q - pl.q, c - pl.c)
                };
                let (rq, rc) = residual(T::from_f64(hs), T::from_f64(ss));
                let centered = |x: T| x - x.val();
                let (dh, ds) = correction(if zero_h { centered(rq) } else { rq }, rc);
                let mut hl = if zero_h {
                    centered(dh)
                } else {
                    T::from_f64(hs) + dh
                };
                let mut sl = T::from_f64(ss) + ds;
                if T::needs_second_order() {
                    // With first-order roots in the residual, its curvature
                    // includes both parameter and mixed parameter/quote terms.
                    let (rq, rc) = residual(hl, sl);
                    let (dh, ds) = correction(centered(rq), centered(rc));
                    hl += dh;
                    sl += ds;
                }
                advance(hl, sl, &mut ms_t, &mut md_t, &mut ws_t);
                h0s.push(hl);
                sigs.push(sl);
                (prev_t, prev_h, prev_s) = (tk, hs.max(1e-4), ss.max(0.02));
            }

            let times: Vec<f64> = pil.iter().map(|pl| pl.t).collect();
            let term_q = ms_t.iter().copied().fold(T::zero(), |a, b| a + b);
            let td = DejdDensitySlice {
                maturity: *times.last().unwrap(),
                log_spots: g.x,
                dx: g.dx,
                spot_index: g.i0,
                surviving_density: ms_t.iter().map(|&m| m / g.dx).collect(),
                surviving_masses: ms_t,
                post_default_masses: md_t,
                survival_probability: term_q,
                default_absorbed_mass: T::one() - term_q,
            };
            let model = Self::try_new_with_hazard_cap(
                spot0,
                times,
                h0s,
                sigs,
                p,
                eta,
                config.max_hazard_rate,
            )?;
            Ok(DejdCalibrationResult {
                model,
                mode,
                used_fokker_planck: true,
                max_survival_error: max_q_err,
                max_call_rel_error: max_c_err,
                terminal_density: Some(td),
            })
        })
    }
}

fn calibrate_analytic_p0<T: Real>(
    spot0: T,
    p: T,
    eta: T,
    pil: &[CalPillar<T>],
    mode: DejdBootstrapMode,
    cfg: &DejdGridConfig,
) -> DejdResult<DejdCalibrationResult<T>> {
    let (mut h0s, mut sigs) = (Vec::with_capacity(pil.len()), Vec::with_capacity(pil.len()));
    let (mut pt, mut pq, mut cvar) = (0.0_f64, T::one(), T::zero());
    for (k, pl) in pil.iter().enumerate() {
        let (tk, qk, dt) = (pl.t, pl.q, pl.t - pt);
        let hk = forward_hazard(pq, qk, dt);
        let (fs, us) = (pl.fwd / qk, pl.c / (pl.df * qk));
        if us.val() <= (fs.val() - pl.k.val()).max(0.0) + 1e-15 {
            return Err(DejdError::CalendarArbitrage {
                step: k,
                expiry: tk,
            });
        }
        let iv = implied_black_vol(fs, pl.k, T::from_f64(tk), us, true)
            .map_err(|_| cal_err(k, "analytic p=0 vol failed"))?;
        let tv = iv * iv * tk;
        let dv = tv - cvar;
        if dv.val() < -1e-14 * tv.val().max(1.0) {
            return Err(DejdError::CalendarArbitrage {
                step: k,
                expiry: tk,
            });
        }
        // Invert the smooth hazard ceiling so the numerical engines see the same survival.
        let cap = cfg.max_hazard_rate;
        req(
            hk.val() < cap,
            cal_err(k, "implied hazard reaches configured cap"),
        )?;
        let width = hazard_width(cap);
        let raw = if hk.val() <= cap - 40.0 * width {
            hk
        } else {
            hk - (-((hk - cap) / width).exp_m1()).ln() * width
        };
        h0s.push(raw);
        sigs.push(if dv.val() <= 0.0 {
            T::zero()
        } else {
            (dv / dt).sqrt()
        });
        (pt, pq, cvar) = (tk, qk, tv);
    }
    let times = pil.iter().map(|pl| pl.t).collect();
    let model = DefaultableEquityJumpDiffusion::try_new_with_hazard_cap(
        spot0,
        times,
        h0s,
        sigs,
        p,
        eta,
        cfg.max_hazard_rate,
    )?;
    Ok(DejdCalibrationResult {
        model,
        mode,
        used_fokker_planck: false,
        max_survival_error: 0.0,
        max_call_rel_error: 0.0,
        terminal_density: None,
    })
}

fn build_cal_grid<T: Real>(
    spot0: f64,
    pil: &[CalPillar<T>],
    eta: f64,
    cfg: &DejdGridConfig,
) -> DejdResult<LogGrid> {
    if let Some((lo, hi)) = cfg.log_spot_bounds {
        return LogGrid::build(lo, hi, cfg.space_steps);
    }
    let (mut d_min, mut d_max, mut ms) = (0.0_f64, 0.0_f64, 0.0_f64);
    for pl in pil {
        let (df, qdf) = (pl.df.val(), pl.qdf.val());
        let d = (qdf / df).ln() - eta * pl.q.val().max(1e-8).ln();
        (d_min, d_max) = (d_min.min(d), d_max.max(d));
        let iv = implied_black_vol(pl.fwd.val(), pl.k.val(), pl.t, pl.c.val() / df, true)
            .unwrap_or(0.30);
        ms = ms.max(iv * pl.t.sqrt());
    }
    let st = ms.max(0.10);
    let half = cfg.std_dev_width * st;
    let (mut lo, mut hi) = ((d_min - half).min(-0.5), (d_max + half).max(0.5));
    for pl in pil {
        let xk = log_ratio(pl.k.val(), spot0);
        (lo, hi) = (lo.min(xk - 2.5 * st), hi.max(xk + 2.5 * st));
    }
    LogGrid::build(lo, hi, cfg.space_steps)
}

struct StripCtx<'a> {
    g: &'a LogGrid,
    steps: &'a [SubStep<f64>],
    cfg: FpCfg<f64>,
    spot0: f64,
    df: f64,
    strike: f64,
    ms0: &'a [f64],
    md0: &'a [f64],
    qt: f64,
    ct: f64,
    step: usize,
    exp: f64,
}

impl StripCtx<'_> {
    fn eval<U: Real>(&self, h0: U, sig: U) -> (U, U) {
        let n = self.g.x.len();
        let mut ms: Vec<U> = self.ms0.iter().map(|&v| U::from_f64(v)).collect();
        let mut md: Vec<U> = self.md0.iter().map(|&v| U::from_f64(v)).collect();
        let cfg = FpCfg {
            p: U::from_f64(self.cfg.p),
            eta: U::from_f64(self.cfg.eta),
            h_max: self.cfg.h_max,
            track_post: self.cfg.track_post,
        };
        let mut ws = TriWs::new(n);
        for &s in self.steps {
            let st = SubStep::new(
                s.t_lo,
                s.t_hi,
                U::from_f64(s.r),
                U::from_f64(s.q),
                s.theta,
                h0,
                sig,
            );
            fp_step(self.g, st, cfg, &mut ms, &mut md, &mut ws);
        }
        let q = ms.iter().copied().fold(U::zero(), |a, b| a + b);
        let c = self.g.integrate_call(
            &ms,
            &md,
            q,
            U::from_f64(self.spot0),
            U::from_f64(self.strike),
            U::from_f64(self.cfg.eta),
        ) * self.df;
        (q, c)
    }

    fn eval_d2(&self, h0: f64, sig: f64) -> (Dual<2>, Dual<2>) {
        self.eval(Dual::<2>::variable(h0, 0), Dual::<2>::variable(sig, 1))
    }
}

fn solve_1d(
    (lo, y_lo): (f64, f64),
    (hi, y_hi): (f64, f64),
    guess: f64,
    tgt: f64,
    tol: f64,
    f: impl Fn(f64) -> Dual<1>,
) -> Option<f64> {
    let (fl, fh) = (y_lo - tgt, y_hi - tgt);
    if !fl.is_finite() || !fh.is_finite() {
        return None;
    }
    if fl.abs() <= tol {
        return Some(lo);
    }
    if fh.abs() <= tol {
        return Some(hi);
    }
    if fl.signum() == fh.signum() {
        return None;
    }
    let (mut a, mut fa, mut b) = (lo, fl, hi);
    let mut x = guess.clamp(a + 1e-6 * (b - a), b - 1e-6 * (b - a));
    for _ in 0..40 {
        let j = f(x);
        let fx = j.val - tgt;
        if !fx.is_finite() {
            return None;
        }
        if fx.abs() <= tol || (b - a).abs() <= 1e-13 * (1.0 + x.abs()) {
            return Some(x);
        }
        if fx.signum() == fa.signum() {
            (a, fa) = (x, fx);
        } else {
            b = x;
        }
        let nw = if j.d[0].is_finite() && j.d[0].abs() > 1e-18 {
            x - fx / j.d[0]
        } else {
            f64::NAN
        };
        x = if nw.is_finite() && nw > a && nw < b {
            nw
        } else {
            0.5 * (a + b)
        };
    }
    None
}

fn solve_h(ctx: &StripCtx<'_>, hg: f64, s: f64, tol: f64) -> DejdResult<f64> {
    let q0 = ctx.eval(0.0, s).0;
    if ctx.qt >= q0 - 1e-14 {
        return Ok(0.0);
    }
    let mut hi = hg.max(0.02_f64.min(ctx.cfg.h_max));
    let mut q_hi = f64::INFINITY;
    for _ in 0..24 {
        q_hi = ctx.eval(hi, s).0;
        if q_hi <= ctx.qt {
            break;
        }
        hi *= 2.5;
        if hi > ctx.cfg.h_max * 100.0 {
            break;
        }
    }
    req(q_hi <= ctx.qt, cal_err(ctx.step, "failed to bracket h0"))?;
    solve_1d(
        (0.0, q0),
        (hi, q_hi),
        hg,
        ctx.qt,
        tol * ctx.qt.max(1e-6),
        |h| {
            ctx.eval(Dual::<1>::variable(h, 0), Dual::<1>::from_f64(s))
                .0
        },
    )
    .ok_or_else(|| cal_err(ctx.step, "1D h0 solve failed"))
}

fn solve_s(ctx: &StripCtx<'_>, h: f64, sg: f64, tol: f64) -> DejdResult<f64> {
    let lo = 1e-4_f64;
    let c_lo = ctx.eval(h, lo).1;
    if c_lo > ctx.ct * (1.0 + 1e-12) {
        return Err(DejdError::CalendarArbitrage {
            step: ctx.step,
            expiry: ctx.exp,
        });
    }
    let mut hi = sg.max(0.15) * 1.5;
    let mut c_hi = f64::NEG_INFINITY;
    for _ in 0..20 {
        c_hi = ctx.eval(h, hi).1;
        if c_hi >= ctx.ct {
            break;
        }
        hi *= 2.0;
        if hi > 10.0 {
            break;
        }
    }
    req(c_hi >= ctx.ct, cal_err(ctx.step, "failed to bracket sigma"))?;
    solve_1d(
        (lo, c_lo),
        (hi, c_hi),
        sg,
        ctx.ct,
        tol * ctx.ct.max(1e-8),
        |s| {
            ctx.eval(Dual::<1>::from_f64(h), Dual::<1>::variable(s, 0))
                .1
        },
    )
    .ok_or_else(|| cal_err(ctx.step, "1D sigma solve failed"))
}

fn solve_alternating(
    ctx: &StripCtx<'_>,
    hi: f64,
    si: f64,
    zh: bool,
    cfg: &DejdGridConfig,
) -> DejdResult<(f64, f64)> {
    if zh {
        return Ok((0.0, solve_s(ctx, 0.0, si, cfg.tolerance)?));
    }
    let (mut h, mut s, itol) = (hi, si, (cfg.tolerance * 0.1).min(1e-11));
    let (qs, cs) = (ctx.qt.max(1e-12), ctx.ct.max(1e-12));
    for _ in 0..cfg.max_outer_iters {
        let hn = solve_h(ctx, h, s, itol)?;
        let sn = solve_s(ctx, hn, s, itol)?;
        let (qv, cv) = ctx.eval(hn, sn);
        let err = ((qv - ctx.qt).abs() / qs).max((cv - ctx.ct).abs() / cs);
        let d = (hn - h).abs().max((sn - s).abs());
        (h, s) = (hn, sn);
        if err <= cfg.tolerance || d <= 1e-12 {
            return Ok((h, s));
        }
    }
    let (qv, cv) = ctx.eval(h, s);
    let err = ((qv - ctx.qt).abs() / qs).max((cv - ctx.ct).abs() / cs);
    if err <= cfg.tolerance * 100.0 {
        Ok((h, s))
    } else {
        Err(cal_err(ctx.step, "alternating did not converge"))
    }
}

fn solve_simultaneous(
    ctx: &StripCtx<'_>,
    hi: f64,
    si: f64,
    zh: bool,
    cfg: &DejdGridConfig,
) -> DejdResult<(f64, f64)> {
    if zh {
        return Ok((0.0, solve_s(ctx, 0.0, si, cfg.tolerance)?));
    }
    let mut h = solve_h(ctx, hi, si, cfg.tolerance.min(1e-4))?;
    let mut s = solve_s(ctx, h, si, 1e-4)?;
    let (qs, cs) = (ctx.qt.max(1e-12), ctx.ct.max(1e-12));
    for _ in 0..cfg.max_outer_iters {
        let (qd, cd) = ctx.eval_d2(h, s);
        let (r1, r2) = ((qd.val - ctx.qt) / qs, (cd.val - ctx.ct) / cs);
        let merit = 0.5 * (r1 * r1 + r2 * r2);
        if r1.abs().max(r2.abs()) <= cfg.tolerance {
            return Ok((h, s));
        }
        let (j11, j12, j21, j22) = (
            qd.d[0] * h / qs,
            qd.d[1] * s / qs,
            cd.d[0] * h / cs,
            cd.d[1] * s / cs,
        );
        let det = j11 * j22 - j12 * j21;
        let (mut dh, mut ds) = if det.is_finite() && det.abs() > 1e-18 {
            (-(r1 * j22 - r2 * j12) / det, -(r2 * j11 - r1 * j21) / det)
        } else {
            let (a11, a12, a22) = (
                j11 * j11 + j21 * j21 + 1e-6,
                j11 * j12 + j21 * j22,
                j12 * j12 + j22 * j22 + 1e-6,
            );
            let (g1, g2, ad) = (
                -(j11 * r1 + j21 * r2),
                -(j12 * r1 + j22 * r2),
                a11 * a22 - a12 * a12,
            );
            req(
                ad.is_finite() && ad.abs() > 1e-24,
                cal_err(ctx.step, "singular 2D Newton"),
            )?;
            ((g1 * a22 - g2 * a12) / ad, (g2 * a11 - g1 * a12) / ad)
        };
        let m = dh.abs().max(ds.abs());
        if m > 2.0 {
            (dh, ds) = (dh * (2.0 / m), ds * (2.0 / m));
        }
        let (mut alpha, mut acc) = (1.0_f64, false);
        for _ in 0..20 {
            let ht = (h * (alpha * dh).exp())
                .max(1e-12)
                .min(ctx.cfg.h_max * 100.0);
            let st = (s * (alpha * ds).exp()).clamp(1e-5, 10.0);
            let (qt, ct) = ctx.eval(ht, st);
            let mt = 0.5 * (((qt - ctx.qt) / qs).powi(2) + ((ct - ctx.ct) / cs).powi(2));
            if mt.is_finite() && mt < merit {
                (h, s, acc) = (ht, st, true);
                break;
            }
            alpha *= 0.5;
        }
        if !acc {
            h = solve_h(ctx, h, s, cfg.tolerance * 0.1)?;
            s = solve_s(ctx, h, s, cfg.tolerance * 0.1)?;
        }
    }
    let (qv, cv) = ctx.eval(h, s);
    let err = ((qv - ctx.qt).abs() / qs).max((cv - ctx.ct).abs() / cs);
    if err <= cfg.tolerance * 100.0 {
        Ok((h, s))
    } else {
        Err(cal_err(ctx.step, "simultaneous did not converge"))
    }
}
