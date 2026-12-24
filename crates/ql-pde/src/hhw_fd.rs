//! European, Bermudan, and American Heston–Hull–White FD rollback in log spot,
//! CIR variance, and short rate, with cash dividends and Ikonen–Toivanen LCP.
//! Both yield curves use the same clock.
use crate::{PdeError, SinhGrid1D};
use ql_ad::{Real, TapeScope};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_math::ou_moments::decay_ratio;
use ql_time::Date;

mod control;
pub use control::*;
mod events;
pub use events::{HhwCashDividend, HhwExercise, HhwOption};
mod operator;
mod rollback;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwDynamics<T: Real = f64> {
    pub spot: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub vol_of_vol: T,
    pub rate_reversion: T,
    pub rate_vol: T,
    pub rho_sv: T,
    pub rho_sr: T,
    pub rho_vr: T,
}

impl<T: Real> HhwDynamics<T> {
    fn validate(&self) -> Result<(), PdeError> {
        let vol_params = [
            self.v0,
            self.kappa,
            self.theta,
            self.vol_of_vol,
            self.rate_reversion,
            self.rate_vol,
        ];
        if !self.spot.all_lanes_finite()
            || self.spot.val() <= 0.
            || vol_params
                .iter()
                .any(|p| !p.all_lanes_finite() || p.val() < 0.)
        {
            return Err(PdeError::InvalidParameters("Heston/Hull-White parameters"));
        }
        let corrs = [self.rho_sv, self.rho_sr, self.rho_vr];
        if corrs
            .iter()
            .any(|r| !r.all_lanes_finite() || r.val().abs() > 1.)
        {
            return Err(PdeError::NonPsdCorrelation);
        }
        let (a, b, c) = (self.rho_sv.val(), self.rho_sr.val(), self.rho_vr.val());
        // Schur complement: this form retains the residual at |rho|=1.
        let x = (1. - a) * (1. + a);
        let y = (1. - b) * (1. + b);
        let z = (-a).mul_add(b, c);
        if z.abs() > x.sqrt() * y.sqrt() * (1. + 8. * f64::EPSILON) {
            return Err(PdeError::NonPsdCorrelation);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HhwAmericanMethod {
    /// Post-step payoff projection `u = max(u, g)` at each rollback time node.
    Projection,
    /// Ikonen–Toivanen / Haentjens–in 't Hout operator-splitting LCP with
    /// Lagrange multiplier updates for second-order temporal convergence.
    #[default]
    IkonenToivanen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HhwFdConfig {
    pub nx: usize,
    pub nv: usize,
    pub nr: usize,
    pub nt: usize,
    /// Number of initial rollback intervals split into two first-order Douglas steps.
    pub damping_steps: usize,
}
impl Default for HhwFdConfig {
    fn default() -> Self {
        Self {
            nx: 81,
            nv: 35,
            nr: 17,
            nt: 60,
            damping_steps: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwFdValue<T: Real = f64> {
    pub price: T,
    /// Spatial derivatives at fixed state and mesh. For a deterministic kink,
    /// delta averages the one-sided slopes and gamma is undefined (NaN).
    pub delta: T,
    pub gamma: T,
    /// Annual calendar theta at fixed state; unavailable at expiry or a time-zero event.
    pub theta: Option<T>,
    pub grid_nodes: usize,
    /// Actual time steps, including mandatory curve knots and damping half-steps.
    pub time_steps: usize,
}

struct Grid {
    x: SinhGrid1D,
    v: SinhGrid1D,
    z: SinhGrid1D,
}
#[derive(Clone, Copy)]
struct Rates<T: Real> {
    phi: T,
    q: T,
    variance: Option<T>,
}

fn axis(n: usize, min: f64, max: f64, focus: f64, scale: f64) -> Result<SinhGrid1D, PdeError> {
    if n == 1 {
        return Ok(SinhGrid1D {
            nodes: vec![focus],
            first_minus: vec![0.],
            first_zero: vec![0.],
            first_plus: vec![0.],
            second_minus: vec![0.],
            second_zero: vec![0.],
            second_plus: vec![0.],
        });
    }
    if !(min.is_finite() && max.is_finite() && min < max && scale.is_finite() && scale > 0.) {
        return Err(PdeError::InvalidGrid);
    }
    let mut a = SinhGrid1D::new(n, min, max, focus, scale);
    a.nodes[0] = min;
    a.nodes[n - 1] = max;
    if a.nodes.iter().any(|v| !v.is_finite())
        || a.nodes.windows(2).any(|w| w[0] >= w[1])
        || [
            &a.first_minus,
            &a.first_zero,
            &a.first_plus,
            &a.second_minus,
            &a.second_zero,
            &a.second_plus,
        ]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(PdeError::InvalidGrid);
    }
    Ok(a)
}

#[inline]
fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0.0 && !x.has_nonzero_derivative_lanes()
}

// Smooth integral of exp(-a u) from 0 to t, preserving all AD derivatives at a = 0.
#[inline]
fn decay_integral<T: Real>(a: T, t: T) -> T {
    t * decay_ratio(a * t)
}

// Piecewise-linear weights on primal nodes.
fn bracket(nodes: &[f64], p: f64) -> (usize, usize, f64) {
    if nodes.len() == 1 {
        return (0, 0, 0.);
    }
    let i = nodes
        .partition_point(|&s| s < p)
        .saturating_sub(1)
        .min(nodes.len() - 2);
    (i, i + 1, (p - nodes[i]) / (nodes[i + 1] - nodes[i]))
}

fn bracket_real<T: Real>(nodes: &[f64], p: T) -> (usize, usize, T) {
    if nodes.len() == 1 {
        return (0, 0, T::zero());
    }
    let i = nodes
        .partition_point(|&s| s < p.val())
        .saturating_sub(1)
        .min(nodes.len() - 2);
    (i, i + 1, (p - nodes[i]) / (nodes[i + 1] - nodes[i]))
}

fn quad_center(nodes: &[f64], p: f64) -> usize {
    let (lo, hi, w) = bracket(nodes, p);
    if w < 0.5 { lo } else { hi }.clamp(1, nodes.len() - 2)
}

/// Evaluates `(p(dx), p'(dx), p''(dx) / 2)` for the 3-point non-uniform quadratic
/// interpolant centered at `nodes[i]` through `(l, c, r)`.
#[inline]
fn quad_eval<T: Real>(nodes: &[f64], i: usize, p: T, l: T, c: T, r: T) -> (T, T, T) {
    let (hl, hr) = (nodes[i] - nodes[i - 1], nodes[i + 1] - nodes[i]);
    let dx = p - nodes[i];
    let (dl, dr) = ((c - l) / hl, (r - c) / hr);
    let d2 = (dr - dl) / (hr + hl);
    let d1 = dl + d2 * hl;
    (c + dx * (d1 + dx * d2), d1 + dx * (d2 * 2.), d2)
}

impl Grid {
    fn read<T: Real>(&self, values: &[T], m: &HhwDynamics<T>, s: T) -> (T, T, T) {
        let (x, v, z) = (&self.x.nodes, &self.v.nodes, &self.z.nodes);
        let ix = quad_center(x, s.val());
        let (rl, rr, wr) = bracket(z, 0.);
        let at_zv = |i: usize, j: usize| -> T {
            if rl == rr || wr == 0.0 {
                values[(rl * v.len() + j) * x.len() + i]
            } else if wr == 1.0 {
                values[(rr * v.len() + j) * x.len() + i]
            } else {
                let lo = values[(rl * v.len() + j) * x.len() + i];
                let hi = values[(rr * v.len() + j) * x.len() + i];
                lo + (hi - lo) * wr
            }
        };
        let at_x = |i: usize| -> T {
            if v.len() >= 3 {
                let jv = quad_center(v, m.v0.val());
                quad_eval(
                    v,
                    jv,
                    m.v0,
                    at_zv(i, jv - 1),
                    at_zv(i, jv),
                    at_zv(i, jv + 1),
                )
                .0
            } else {
                let (vl, vr, wv) = bracket_real(v, m.v0);
                let lo = at_zv(i, vl);
                if vl == vr {
                    lo
                } else {
                    let hi = at_zv(i, vr);
                    lo + (hi - lo) * wv
                }
            }
        };
        let (val, px, d2) = quad_eval(x, ix, s, at_x(ix - 1), at_x(ix), at_x(ix + 1));
        (val, px / m.spot, ((d2 * 2. - px) / m.spot) / m.spot)
    }

    fn read_dv0<T: Real>(&self, values: &[T], m: &HhwDynamics<T>, s: T) -> T {
        let (x, v, z) = (&self.x.nodes, &self.v.nodes, &self.z.nodes);
        if v.len() < 3 {
            return T::zero();
        }
        let (ix, jv) = (quad_center(x, s.val()), quad_center(v, m.v0.val()));
        let (rl, rr, wr) = bracket(z, 0.);
        let at_v = |j: usize| -> T {
            let x_val = |k: usize| -> T {
                let b = (k * v.len() + j) * x.len() + ix;
                quad_eval(x, ix, s, values[b - 1], values[b], values[b + 1]).0
            };
            if rl == rr || wr == 0.0 {
                x_val(rl)
            } else if wr == 1.0 {
                x_val(rr)
            } else {
                let a = x_val(rl);
                a + (x_val(rr) - a) * wr
            }
        };
        quad_eval(v, jv, m.v0, at_v(jv - 1), at_v(jv), at_v(jv + 1)).1
    }

    fn read_z0<T: Real>(&self, values: &[T]) -> T {
        let (rl, rr, wr) = bracket(&self.z.nodes, 0.);
        if rl == rr || wr == 0.0 {
            values[rl]
        } else if wr == 1.0 {
            values[rr]
        } else {
            let lo = values[rl];
            lo + (values[rr] - lo) * wr
        }
    }
}

#[inline]
fn lcp_project_node<T: Real>(u: &mut T, lambda: &mut T, obstacle: T, dt: T) {
    let cand = *lambda + (obstacle - *u) / dt;
    if cand.val() > 0.0 {
        *lambda = cand;
        *u = obstacle;
    } else {
        *u = (*u - dt * *lambda).max_val(obstacle);
        *lambda = T::zero();
    }
}

fn curve_df<T: Real>(c: &impl YieldTermStructure<T>, t: f64) -> Result<T, PdeError> {
    let d = c.discount_factor(t);
    if d.all_lanes_finite() && d.val() > 0. {
        Ok(d)
    } else {
        Err(PdeError::InvalidParameters("discount curve"))
    }
}

fn log_ratio<T: Real>(a: T, b: T) -> T {
    if (a.val() - b.val()).abs() <= 0.5 * b.val() {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}

/// A three-direction Hundsdorfer–Verwer finite-difference price, not the legacy
/// moment proxy. Input rates are fitted through the initial discount factors;
/// exercise and payment are both at expiry, with no discrete dividends.
pub fn price_hhw_european<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    strike: T,
    expiry: f64,
    is_call: bool,
    risk_free: &impl YieldTermStructure<T>,
    dividend: &impl YieldTermStructure<T>,
) -> Result<HhwFdValue<T>, PdeError> {
    price_hhw_option(
        m,
        cfg,
        &HhwOption {
            strike,
            expiry,
            is_call,
            exercise: HhwExercise::European,
            dividends: &[],
        },
        risk_free,
        dividend,
    )
}

/// European, Bermudan, or American option with immediate cash settlement.
/// American options use the Ikonen–Toivanen operator-splitting LCP step by
/// default. Cash is removed from every stock slice before testing exercise on
/// pre-dividend spot; a quote at a valuation-time dividend is cum-dividend.
pub fn price_hhw_option<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_, T>,
    risk_free: &impl YieldTermStructure<T>,
    dividend: &impl YieldTermStructure<T>,
) -> Result<HhwFdValue<T>, PdeError> {
    price_hhw_option_with_method(
        m,
        cfg,
        option,
        HhwAmericanMethod::default(),
        risk_free,
        dividend,
    )
}

/// Price an HHW option with an explicit American exercise discretization method.
pub fn price_hhw_option_with_method<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_, T>,
    method: HhwAmericanMethod,
    risk_free: &impl YieldTermStructure<T>,
    dividend: &impl YieldTermStructure<T>,
) -> Result<HhwFdValue<T>, PdeError> {
    solve(
        m,
        cfg,
        option,
        &[option.strike],
        risk_free,
        dividend,
        None,
        method,
        SolveTuning::default_for(option.expiry),
    )
    .map(|(mut v, _)| v.remove(0).0)
}

/// Read multiple strikes from one homogeneous no-cash-dividend rollback.
/// Preserves strike order and duplicates; each result describes the same mesh.
pub fn price_hhw_strike_strip<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    base: &HhwOption<'_, T>,
    strikes: &[T],
    risk_free: &impl YieldTermStructure<T>,
    dividend: &impl YieldTermStructure<T>,
) -> Result<Vec<HhwFdValue<T>>, PdeError> {
    price_hhw_strike_strip_with_method(
        m,
        cfg,
        base,
        strikes,
        HhwAmericanMethod::default(),
        risk_free,
        dividend,
    )
}

/// Read multiple strikes from one homogeneous no-cash-dividend rollback with
/// an explicit American exercise discretization method.
pub fn price_hhw_strike_strip_with_method<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    base: &HhwOption<'_, T>,
    strikes: &[T],
    method: HhwAmericanMethod,
    risk_free: &impl YieldTermStructure<T>,
    dividend: &impl YieldTermStructure<T>,
) -> Result<Vec<HhwFdValue<T>>, PdeError> {
    if base
        .dividends
        .iter()
        .any(|d| d.amount.val() > 0. || d.amount.has_nonzero_derivative_lanes())
    {
        return Err(PdeError::InvalidParameters(
            "fixed cash breaks strike homogeneity",
        ));
    }
    solve(
        m,
        cfg,
        base,
        strikes,
        risk_free,
        dividend,
        None,
        method,
        SolveTuning::default_for(base.expiry),
    )
    .map(|(v, _)| v.into_iter().map(|(val, _)| val).collect())
}

pub(super) fn solve_with_dv0(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    strikes: &[f64],
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
    method: HhwAmericanMethod,
) -> Result<Vec<(HhwFdValue, f64, Option<f64>)>, PdeError> {
    if strikes.len() > 1 && option.dividends.iter().any(|d| d.amount > 0.) {
        return Err(PdeError::InvalidParameters(
            "fixed cash breaks strike homogeneity",
        ));
    }
    let mut base: Vec<(HhwFdValue, f64, Option<f64>)> = solve(
        m,
        cfg,
        option,
        strikes,
        risk_free,
        dividend,
        None,
        method,
        SolveTuning::default_for(option.expiry),
    )?
    .0
    .into_iter()
    .map(|(v, dv0)| (v, dv0, None))
    .collect();
    let fixed_v = m.vol_of_vol == 0. && (m.v0 == m.theta || m.kappa == 0.)
        || m.v0 == 0. && (m.kappa == 0. || m.theta == 0.);
    if fixed_v && option.expiry > 0. {
        if m.v0 == 0. && m.vol_of_vol > 0. {
            // On the collapsed v0 = 0 deterministic slice with vol_of_vol > 0,
            // dV/dv0|_{0^+} is governed by the transverse Heston excursion law
            // and cannot be inferred from a deterministic nv = 1 bump.
            for entry in &mut base {
                entry.1 = f64::NAN;
            }
            return Ok(base);
        }
        if base.iter().any(|(v, _, _)| v.grid_nodes > 0) {
            let post_reserve = |t: f64| (t < option.expiry && option.cash_at(t) > 0.).then_some(0.);
            let reserve = |_: f64| 0.;
            let bumped_prices = |v0_bump: f64| -> Result<Vec<f64>, PdeError> {
                let variance_rate = |t0: f64, t1: f64| {
                    let dt = t1 - t0;
                    m.theta
                        + (v0_bump - m.theta)
                            * (-m.kappa * t0).exp()
                            * (decay_integral(m.kappa, dt) / dt)
                };
                let inputs = BlackInputs {
                    variance_rate: &variance_rate,
                    reserve: &reserve,
                    post_reserve: &post_reserve,
                    terminal_reserve: 0.,
                };
                solve(
                    m,
                    cfg,
                    option,
                    strikes,
                    risk_free,
                    dividend,
                    Some(&inputs),
                    method,
                    SolveTuning::default_for(option.expiry),
                )
                .map(|(res, _)| res.into_iter().map(|(v, _)| v.price).collect())
            };
            if m.v0 > 0. {
                let h = (1e-4 * m.v0).max(1e-7).min(0.25 * m.v0);
                let hi = bumped_prices(m.v0 + h)?;
                let lo = bumped_prices(m.v0 - h)?;
                for ((entry, p_hi), p_lo) in base.iter_mut().zip(hi).zip(lo) {
                    entry.1 = (p_hi - p_lo) / (2. * h);
                }
            } else if m.rate_vol > 0. && m.rho_sr != 0. {
                // Correlated Gaussian HHW has a rho_sr * rate_vol * sqrt(v0) term,
                // so dV/dv0|_{0^+} is singular (O(v0^{-1/2})) while vega = dV/d(sqrt(v0))|_{0^+}
                // is finite and smooth in sigma_0 = sqrt(v0).
                let hs = 1e-4;
                let p1 = bumped_prices(hs * hs)?;
                let p2 = bumped_prices((2. * hs) * (2. * hs))?;
                for ((entry, y1), y2) in base.iter_mut().zip(p1).zip(p2) {
                    entry.1 = f64::NAN;
                    entry.2 = Some((-3. * entry.0.price + 4. * y1 - y2) / (2. * hs));
                }
            } else {
                let h = 1e-6;
                let p1 = bumped_prices(h)?;
                let p2 = bumped_prices(2. * h)?;
                for ((entry, y1), y2) in base.iter_mut().zip(p1).zip(p2) {
                    entry.1 = (-3. * entry.0.price + 4. * y1 - y2) / (2. * h);
                }
            }
        }
    }
    Ok(base)
}

/// Dated Black limit only: interval variance rate and a deterministic cash
/// reserve added to the diffusion state on exercise.
pub(crate) struct BlackInputs<'a> {
    pub variance_rate: &'a dyn Fn(f64, f64) -> f64,
    pub reserve: &'a dyn Fn(f64) -> f64,
    /// After-dividend reserve when an American put can exercise immediately
    /// on the ex side, rather than waiting for the next grid point.
    pub post_reserve: &'a dyn Fn(f64) -> Option<f64>,
    pub terminal_reserve: f64,
}
pub(crate) fn price_dated_black(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
    inputs: &BlackInputs<'_>,
) -> Result<HhwFdValue, PdeError> {
    solve(
        m,
        cfg,
        option,
        &[option.strike],
        risk_free,
        dividend,
        Some(inputs),
        HhwAmericanMethod::default(),
        SolveTuning::default_for(option.expiry),
    )
    .map(|(mut v, _)| v.remove(0).0)
}

/// Internal European 3D HHW ADI entry point used by `Fd3dHestonHullWhiteEngine`,
/// carrying live `expiry: T` through `dt` and `phi(mid)` plus an optional HV `theta`
/// and returning `(value, bond_mass_error)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_hhw3d_european<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    strike: T,
    expiry: T,
    is_call: bool,
    r0: T,
    r_for: T,
    hv_theta: f64,
) -> Result<(HhwFdValue<T>, T), PdeError> {
    TapeScope::rollback_on_err(|| {
        if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
            return Err(PdeError::InvalidParameters("expiry"));
        }
        if !hv_theta.is_finite() || hv_theta < 0.5 || hv_theta > 1.0 {
            return Err(PdeError::InvalidParameters("theta"));
        }
        let risk_free = FlatForwardCurve::new(Date::EPOCH, r0);
        let dividend = FlatForwardCurve::new(Date::EPOCH, r_for);
        let option = HhwOption {
            strike,
            expiry: expiry.val(),
            is_call,
            exercise: HhwExercise::European,
            dividends: &[],
        };
        let tuning = SolveTuning {
            expiry_t: expiry,
            hv_theta,
            min_nx: 3,
            track_bond_mass: true,
            flat_rates: Some((r0, r_for)),
        };
        let (mut vals, bond_fd) = solve(
            m,
            cfg,
            &option,
            &[strike],
            &risk_free,
            &dividend,
            None,
            HhwAmericanMethod::IkonenToivanen,
            tuning,
        )?;
        let val = vals.remove(0).0;
        let mass_error = if let Some(p_fd) = bond_fd {
            let p_exact = (-r0 * expiry).exp();
            (p_fd - p_exact).abs()
        } else {
            T::zero()
        };
        Ok((val, mass_error))
    })
}

#[derive(Clone, Copy)]
struct SolveTuning<T: Real> {
    expiry_t: T,
    hv_theta: f64,
    min_nx: usize,
    track_bond_mass: bool,
    flat_rates: Option<(T, T)>,
}

impl<T: Real> SolveTuning<T> {
    fn default_for(expiry: f64) -> Self {
        Self {
            expiry_t: T::from_f64(expiry),
            hv_theta: rollback::HV_THETA,
            min_nx: 5,
            track_bond_mass: false,
            flat_rates: None,
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve<T: Real>(
    m: &HhwDynamics<T>,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_, T>,
    strikes: &[T],
    risk_free: &impl YieldTermStructure<T>,
    dividend: &impl YieldTermStructure<T>,
    black: Option<&BlackInputs<'_>>,
    method: HhwAmericanMethod,
    tuning: SolveTuning<T>,
) -> Result<(Vec<(HhwFdValue<T>, T)>, Option<T>), PdeError> {
    TapeScope::rollback_on_err(|| {
        let reserve = |t: f64| T::from_f64(black.map_or(0., |b| (b.reserve)(t)));
        let terminal_reserve = T::from_f64(black.map_or(0., |b| b.terminal_reserve));
        if strikes.is_empty()
            || strikes
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.)
        {
            return Err(PdeError::InvalidParameters(
                "positive finite strikes required",
            ));
        }
        option.validate()?;
        let cash_jumps = option
            .dividends
            .iter()
            .any(|d| d.amount.val() > 0. || d.amount.has_nonzero_derivative_lanes());
        let HhwOption {
            strike,
            expiry,
            is_call,
            ..
        } = *option;
        m.validate()?;
        if risk_free.reference_date() != dividend.reference_date() {
            return Err(PdeError::InvalidParameters("curve dates"));
        }
        // Detect primal zero-variance dynamics before choosing axis counts so
        // active AD lanes at zero primal volatility match the `f64` primal branch.
        let primal_zero_var = m.v0.val() == 0.
            && (m.kappa.val() == 0. || m.theta.val() == 0.)
            && m.rate_vol.val() == 0.;
        // Only collapse variance or short-rate axes when primal volatility is zero
        // AND no AD derivative lanes are active on the collapsed driver.
        let active_vol_of_vol = !passive_zero(m.vol_of_vol);
        let active_rate_vol = !passive_zero(m.rate_vol);
        let constant_primal_v = m.v0.val() == m.theta.val() || m.kappa.val() == 0.;
        let fixed_v = (!active_vol_of_vol && constant_primal_v)
            || (passive_zero(m.v0) && (passive_zero(m.kappa) || passive_zero(m.theta)));
        let symmetric_ad_v =
            !fixed_v && m.vol_of_vol.val() == 0. && constant_primal_v && m.v0.val() > 1e-12;
        let nv = if fixed_v {
            1
        } else if symmetric_ad_v {
            cfg.nv | 1
        } else {
            cfg.nv
        };
        let nr = if !active_rate_vol {
            1
        } else if m.rate_vol.val() == 0. {
            cfg.nr | 1
        } else {
            cfg.nr
        };
        if cfg.nx < tuning.min_nx
            || (!fixed_v && cfg.nv < 3)
            || (active_rate_vol && cfg.nr < 3)
            || cfg.nt == 0
            || cfg.damping_steps > cfg.nt
            || cfg.nv == 0
            || cfg.nr == 0
        {
            return Err(PdeError::InvalidGrid);
        }
        let n = cfg
            .nx
            .checked_mul(nv)
            .and_then(|v| v.checked_mul(nr))
            .filter(|&v| v <= 1_000_000)
            .ok_or(PdeError::InvalidGrid)?;
        let max_steps = (250_000_000usize / n).min(1_000_000);
        if cfg.nt > max_steps {
            return Err(PdeError::InvalidGrid);
        }
        let cp = if is_call { 1. } else { -1. };
        let terminal_rf = curve_df(risk_free, expiry)?;
        let terminal_q = curve_df(dividend, expiry)?;
        if curve_df(risk_free, 0.)?.val() != 1. || curve_df(dividend, 0.)?.val() != 1. {
            return Err(PdeError::InvalidParameters(
                "curves must be normalized at time zero",
            ));
        }
        let Timeline {
            times,
            snapshot,
            damp_after,
        } = timeline(
            cfg,
            option,
            [risk_free.integration_knots(), dividend.integration_knots()],
            max_steps,
        )?;
        let nsteps = times.len() - 1;
        if expiry == 0. || primal_zero_var {
            // Deterministic forward stock with limited liability. Only the mesh's
            // admissible exercise times compete with the terminal ex-dividend payoff.
            let any_vol_ad = !passive_zero(m.v0)
                || !passive_zero(m.kappa)
                || !passive_zero(m.theta)
                || active_vol_of_vol
                || active_rate_vol;
            if let Some((r0, r_for)) = tuning.flat_rates
                && matches!(option.exercise, HhwExercise::European)
                && option.dividends.is_empty()
                && black.is_none()
            {
                let dr = (-r0 * tuning.expiry_t).exp();
                let dq = (-r_for * tuning.expiry_t).exp();
                let out = strikes
                    .iter()
                    .map(|&k| {
                        let gap = (m.spot * dq - k * dr) * cp;
                        let (price, delta, gamma) = if gap.val() > 0.0 {
                            (gap, dq * cp, T::zero())
                        } else if gap.val() < 0.0 {
                            (T::zero(), T::zero(), T::zero())
                        } else {
                            if gap.has_nonzero_derivative_lanes() || any_vol_ad {
                                return Err(PdeError::InvalidParameters(
                                    "non-smooth deterministic ATM kink",
                                ));
                            }
                            (T::zero(), dq * (0.5 * cp), T::from_f64(f64::NAN))
                        };
                        Ok((
                            HhwFdValue {
                                price,
                                delta,
                                gamma,
                                theta: None,
                                grid_nodes: 0,
                                time_steps: 0,
                            },
                            T::zero(),
                        ))
                    })
                    .collect::<Result<Vec<_>, PdeError>>()?;
                return Ok((out, None));
            }
            let out = strikes
                .iter()
                .map(|&k| {
                    let opt = HhwOption {
                        strike: k,
                        ..*option
                    };
                    let mut v = deterministic(m, &opt, &times, risk_free, dividend, black)?;
                    if let Some(ts) = snapshot {
                        let first = times.partition_point(|&t| t < ts);
                        let next =
                            deterministic(m, &opt, &times[first..], risk_free, dividend, black)?;
                        let th = (next.price - v.price) / ts;
                        if !th.all_lanes_finite() {
                            return Err(PdeError::SolverFailed("nonfinite theta"));
                        }
                        v.theta = Some(th);
                    }
                    Ok((v, T::zero()))
                })
                .collect::<Result<Vec<_>, PdeError>>()?;
            return Ok((out, None));
        }
        let mut steps = Vec::with_capacity(nsteps);
        let (mut df, mut dq) = (terminal_rf, terminal_q);
        let mut carry_width = 0.;
        let has_active_sr_cross = !passive_zero(m.rho_sr) && active_rate_vol;
        for p in times.windows(2).rev() {
            let dt_f64 = p[1] - p[0];
            let mid_f64 = p[0] + 0.5 * dt_f64;
            let dt = tuning.expiry_t * (dt_f64 / expiry);
            let mid = tuning.expiry_t * (mid_f64 / expiry);
            let t0 = tuning.expiry_t * (p[0] / expiry);
            let (d0, q0) = (curve_df(risk_free, p[0])?, curve_df(dividend, p[0])?);
            let (fr, fq) = if let Some((r0, r_for)) = tuning.flat_rates {
                (r0, r_for)
            } else {
                (log_ratio(d0, df) / dt_f64, log_ratio(q0, dq) / dt_f64)
            };
            let sb = m.rate_vol * decay_integral(m.rate_reversion, mid);
            let phi = fr + sb * sb * 0.5;
            if !phi.all_lanes_finite() || !fq.all_lanes_finite() {
                return Err(PdeError::InvalidParameters("forward rate"));
            }
            carry_width += (fr.val() - fq.val()).abs() * dt_f64;
            let variance = if let Some(b) = black {
                let v = (b.variance_rate)(p[0], p[1]);
                if !v.is_finite() || v < 0. {
                    return Err(PdeError::InvalidParameters("interval variance"));
                }
                Some(T::from_f64(v))
            } else if nv == 1 {
                // Keep live AD sensitivity on (v0, theta, kappa, expiry) on the collapsed
                // deterministic variance slice without distorting primal values.
                let v = if passive_zero(m.kappa) {
                    m.v0
                } else {
                    m.theta + (m.v0 - m.theta) * (-m.kappa * t0).exp() * decay_ratio(m.kappa * dt)
                };
                if !v.all_lanes_finite() || v.val() < 0. {
                    return Err(PdeError::InvalidParameters("interval variance"));
                }
                if v.val() == 0. && v.has_nonzero_derivative_lanes() && has_active_sr_cross {
                    return Err(PdeError::InvalidParameters(
                        "singular sqrt(v) derivative at v = 0",
                    ));
                }
                Some(v)
            } else {
                None
            };
            let rates = Rates {
                phi,
                q: fq,
                variance,
            };
            steps.push((p[0], dt, rates, p[0] >= damp_after));
            df = d0;
            dq = q0;
        }
        // Build primal spatial axes from .val(); when AD lanes are active at zero primal
        // volatility or under tiny subnormal parameters, apply positive mesh-scale floors
        // so stencil denominators stay finite and the state sits strictly interior.
        let (v0_val, kappa_val, theta_val, vov_val, ar_val, rv_val) = (
            m.v0.val(),
            m.kappa.val(),
            m.theta.val(),
            m.vol_of_vol.val(),
            m.rate_reversion.val(),
            m.rate_vol.val(),
        );
        let b = decay_integral(kappa_val, expiry);
        let exp_ke = (-kappa_val * expiry).exp();
        let one_m_exp_ke = -(-kappa_val * expiry).exp_m1();
        let ev = v0_val * exp_ke + theta_val * one_m_exp_ke;
        let sd_v_raw = vov_val * (b * (v0_val * exp_ke + 0.5 * theta_val * one_m_exp_ke)).sqrt();
        let v_peak = v0_val.max(ev);
        let (vmax, v_focus, v_scale) = if nv == 1 {
            (v_peak, v0_val, 0.5 * v_peak)
        } else if symmetric_ad_v {
            // Active AD lanes at zero primal vol-of-vol with constant variance: keep
            // an odd symmetric grid centered at v0 so g.v.nodes[nv / 2] == v0 exactly.
            (2.0 * v0_val, v0_val, 0.5 * v0_val)
        } else if sd_v_raw > 1e-12 && v_peak > 1e-12 {
            let vmax_f = (v_peak + 8. * sd_v_raw).max(1e-6);
            (vmax_f, 0.5 * v0_val, (0.5 * v_peak).max(1e-4 * vmax_f))
        } else if sd_v_raw <= 1e-12 {
            let vmax_f = (2.0 * v_peak).max(0.08);
            let focus_f = if v0_val > 1e-12 {
                v0_val
            } else {
                0.25 * vmax_f
            };
            (vmax_f, focus_f, 0.25 * vmax_f)
        } else {
            let v_ref = v_peak.max(0.04);
            let vmax_f = (v_peak + 8. * sd_v_raw).max(1e-6);
            (vmax_f, 0.25 * v_ref, (0.5 * sd_v_raw).max(1e-4 * vmax_f))
        };
        let zsd_raw = rv_val * decay_integral(2. * ar_val, expiry).sqrt();
        let zsd = if nr == 1 {
            zsd_raw
        } else if rv_val > 0.0 {
            zsd_raw.max(1e-4)
        } else {
            (0.01 * decay_integral(2. * ar_val, expiry).sqrt()).max(1e-3)
        };
        let log_s = log_ratio(m.spot, strike).val();
        let xsd_raw =
            (expiry * v_peak).sqrt() + rv_val * decay_integral(ar_val, expiry) * expiry.sqrt();
        let xsd = if xsd_raw > 0.0 {
            xsd_raw.max(1e-4)
        } else {
            (0.05 * expiry.sqrt()).max(1e-2)
        };
        let span = 6. * xsd + carry_width;
        let lo = (log_s.min(0.) - span).min(if !cash_jumps {
            f64::INFINITY
        } else {
            log_s - 4.
        });
        let queries: Vec<(T, T)> = strikes
            .iter()
            .map(|&k| (log_ratio(m.spot, k), k / strike))
            .collect();
        if queries.iter().any(|&(x, scale)| {
            !x.all_lanes_finite() || !scale.all_lanes_finite() || scale.val() == 0.
        }) {
            return Err(PdeError::InvalidGrid);
        }
        let lo = queries.iter().fold(lo, |a, &(x, _)| a.min(x.val() - span));
        let hi = queries
            .iter()
            .fold(log_s.max(0.) + span, |a, &(x, _)| a.max(x.val() + span));
        let g = Grid {
            x: axis(cfg.nx, lo, hi, 0., 0.3 * xsd)?,
            v: axis(nv, 0., vmax, v_focus, v_scale)?,
            z: axis(nr, -6. * zsd, 6. * zsd, 0., 2. * zsd)?,
        };
        let mut terminal = Vec::with_capacity(n);
        // Average the payoff over a symmetric spot cell at the kink. This
        // preserves call-put parity at each terminal node on the nonuniform grid.
        let kink = if terminal_reserve.val() == 0. {
            0.
        } else if terminal_reserve.val() >= strike.val() {
            f64::NEG_INFINITY
        } else {
            ((strike.val() - terminal_reserve.val()) / strike.val()).ln()
        };
        let payoffs: Vec<T> = g
            .x
            .nodes
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let gap = (strike * x.exp_m1() + terminal_reserve) * cp;
                if i > 0 && i + 1 < cfg.nx && g.x.nodes[i - 1] < kink && g.x.nodes[i + 1] > kink {
                    let h = strike
                        * (0.5
                            * x.exp()
                            * (-(g.x.nodes[i - 1] - x).exp_m1())
                                .min((g.x.nodes[i + 1] - x).exp_m1()));
                    if gap.val().abs() < h.val() {
                        return (h + gap) * ((T::one() + gap / h) * 0.25);
                    }
                }
                gap.max_val(T::zero())
            })
            .collect();
        if !payoffs.iter().all(|v| v.all_lanes_finite()) {
            return Err(PdeError::InvalidGrid);
        }
        for _ in 0..nv * nr {
            terminal.extend_from_slice(&payoffs);
        }
        let op = operator::Operator::new(&g, m)?;
        let spots: Vec<T> =
            g.x.nodes
                .iter()
                .map(|&x| {
                    if x.abs() < 1. {
                        strike * x.exp()
                    } else {
                        (strike.ln() + x).exp()
                    }
                })
                .collect();
        if (cash_jumps || !matches!(option.exercise, HhwExercise::European))
            && (spots.iter().any(|s| !s.all_lanes_finite() || s.val() <= 0.)
                || spots.windows(2).any(|w| w[0].val() >= w[1].val()))
        {
            return Err(PdeError::InvalidGrid);
        }
        let mut u = terminal;
        let mut work = rollback::Workspace::new(n, op.max_axis_len());
        // At S=0 a put is a (potentially exercisable) cash claim. Evolve that
        // one-dimensional short-rate problem for interpolation below the spot grid,
        // or (for Fd3dHestonHullWhiteEngine) track the unit zero-coupon bond mass error.
        let need_z_put = cash_jumps && !is_call;
        let mut zero = vec![if is_call { T::zero() } else { strike }; nr];
        let mut bond = if tuning.track_bond_mass {
            vec![T::one(); nr]
        } else {
            Vec::new()
        };
        let zg = if need_z_put || tuning.track_bond_mass {
            Some(Grid {
                x: axis(1, 0., 0., 0., 0.)?,
                v: axis(1, 0., 0., 0., 0.)?,
                z: g.z.clone(),
            })
        } else {
            None
        };
        let mut zstate = zg
            .as_ref()
            .map(|zg| {
                operator::Operator::new(zg, m).map(|zop| (zop, rollback::Workspace::new(nr, nr)))
            })
            .transpose()?;
        if option.cash_at(expiry).val() > 0.
            || option.cash_at(expiry).has_nonzero_derivative_lanes()
            || option.can_exercise(expiry) && reserve(expiry).val() != terminal_reserve.val()
        {
            events::apply(
                option,
                expiry,
                &spots,
                &mut u,
                &zero,
                nv,
                (reserve(expiry), None),
            )?;
        }
        let use_lcp = method == HhwAmericanMethod::IkonenToivanen
            && matches!(option.exercise, HhwExercise::American { .. });
        let mut lambda = if use_lcp {
            vec![T::zero(); n]
        } else {
            Vec::new()
        };
        let mut zlambda = if use_lcp && need_z_put {
            vec![T::zero(); nr]
        } else {
            Vec::new()
        };
        let mut at_snapshot = Vec::new();
        for (t, dt, rates, damped) in steps {
            let in_lcp = use_lcp && option.can_exercise(t);
            work.step(
                &op,
                &mut u,
                dt,
                tuning.hv_theta,
                rates,
                damped,
                in_lcp.then_some(lambda.as_slice()),
            )?;
            if let Some((zop, zw)) = &mut zstate {
                if need_z_put {
                    zw.step(
                        zop,
                        &mut zero,
                        dt,
                        tuning.hv_theta,
                        rates,
                        damped,
                        in_lcp.then_some(zlambda.as_slice()),
                    )?;
                }
                if tuning.track_bond_mass {
                    zw.step(zop, &mut bond, dt, tuning.hv_theta, rates, damped, None)?;
                }
            }
            let post = if matches!(option.exercise, HhwExercise::American { .. })
                && option.can_exercise(t)
            {
                black.map_or_else(
                    || {
                        let c = option.cash_at(t);
                        (t < option.expiry && (c.val() > 0. || c.has_nonzero_derivative_lanes()))
                            .then_some(T::zero())
                    },
                    |b| (b.post_reserve)(t).map(T::from_f64),
                )
            } else {
                None
            };
            if in_lcp {
                let cash = option.cash_at(t);
                let ex_res = post.unwrap_or_else(|| reserve(t));
                let nx = cfg.nx;
                for (row_u, row_l) in u.chunks_exact_mut(nx).zip(lambda.chunks_exact_mut(nx)) {
                    for ((u_i, l_i), &spot) in row_u.iter_mut().zip(row_l.iter_mut()).zip(&spots) {
                        lcp_project_node(
                            u_i,
                            l_i,
                            (((spot - strike) + ex_res) * cp).max_val(T::zero()),
                            dt,
                        );
                    }
                }
                if need_z_put {
                    for (z, zl) in zero.iter_mut().zip(zlambda.iter_mut()) {
                        lcp_project_node(z, zl, strike, dt);
                    }
                }
                if cash.val() > 0.0 || cash.has_nonzero_derivative_lanes() || post.is_some() {
                    events::apply(option, t, &spots, &mut u, &zero, nv, (reserve(t), post))?;
                    // Reset the multiplier after a dividend or reserve discontinuity.
                    lambda.fill(T::zero());
                }
            } else {
                events::apply(option, t, &spots, &mut u, &zero, nv, (reserve(t), post))?;
                if need_z_put && option.can_exercise(t) {
                    for z in &mut zero {
                        *z = z.max_val(strike);
                    }
                }
            }
            if snapshot == Some(t) {
                at_snapshot = queries
                    .iter()
                    .zip(strikes)
                    .map(|(&(x, scale), &k)| {
                        let pv = g.read(&u, m, x).0 * scale;
                        if option.can_exercise(t) {
                            pv.max_val(((m.spot - k) + reserve(t)) * cp)
                        } else {
                            pv
                        }
                    })
                    .collect();
            }
        }
        let bond_fd = tuning.track_bond_mass.then(|| g.read_z0(&bond));
        let results = queries
            .iter()
            .enumerate()
            .map(|(i, &(x, scale))| {
                let (p, d, gamma0) = g.read(&u, m, x);
                let mut dv0 = g.read_dv0(&u, m, x) * scale;
                let (mut price, mut delta, mut gamma) = (p * scale, d * scale, gamma0 * scale);
                if option.can_exercise(0.) {
                    let raw_intrinsic = ((m.spot - strikes[i]) + reserve(0.)) * cp;
                    let intrinsic = raw_intrinsic.max_val(T::zero());
                    if intrinsic.val() > price.val() {
                        price = intrinsic;
                        delta = if raw_intrinsic.val() > 0. {
                            T::from_f64(cp)
                        } else {
                            T::zero()
                        };
                        gamma = T::zero();
                        dv0 = T::zero();
                    }
                }
                let theta =
                    snapshot.map(|t| (at_snapshot[i] - price) / (tuning.expiry_t * (t / expiry)));
                if ![price, delta, gamma, dv0]
                    .iter()
                    .all(|v| v.all_lanes_finite())
                    || theta.is_some_and(|v| !v.all_lanes_finite())
                {
                    return Err(PdeError::SolverFailed("nonfinite readout"));
                }
                if price.val() < 0. {
                    return Err(PdeError::SolverFailed(
                        "negative option value; refine the mesh",
                    ));
                }
                Ok((
                    HhwFdValue {
                        price,
                        delta,
                        gamma,
                        theta,
                        grid_nodes: n,
                        time_steps: nsteps,
                    },
                    dv0,
                ))
            })
            .collect::<Result<Vec<_>, PdeError>>()?;
        Ok((results, bond_fd))
    })
}

fn deterministic<T: Real>(
    m: &HhwDynamics<T>,
    option: &HhwOption<'_, T>,
    times: &[f64],
    risk: &impl YieldTermStructure<T>,
    div: &impl YieldTermStructure<T>,
    black: Option<&BlackInputs<'_>>,
) -> Result<HhwFdValue<T>, PdeError> {
    let cp = if option.is_call { 1. } else { -1. };
    let mut best: Option<(T, T, T)> = None;
    // pv_stock is measured in units of the time-t prepaid forward, i.e.
    // spot minus earlier cash losses rolled back with D_r/D_q.
    let mut pv_stock = m.spot;
    // Carry both slopes: absorption and coincident exercise rights can
    // create kinks even when the terminal payoff is strictly in the money.
    let mut stock_delta = (T::one(), T::one());
    let (d0, q0) = (curve_df(risk, times[0])?, curve_df(div, times[0])?);
    for &t in times {
        let dr = curve_df(risk, t)? / d0;
        let dq = curve_df(div, t)? / q0;
        let mut observe = |s: T, ds: (T, T), reserve: T| -> Result<(), PdeError> {
            let gap = (s * dq - (option.strike - reserve) * dr) * cp;
            if !gap.all_lanes_finite() {
                return Err(PdeError::SolverFailed("nonfinite deterministic payoff"));
            }
            let (dl, du) = (dq * ds.0 * cp, dq * ds.1 * cp);
            let candidate = if gap.val() > 0. {
                (gap, dl, du)
            } else if gap.val() < 0. {
                (T::zero(), T::zero(), T::zero())
            } else {
                if gap.has_nonzero_derivative_lanes() {
                    return Err(PdeError::InvalidParameters(
                        "non-smooth deterministic ATM kink",
                    ));
                }
                (T::zero(), dl.min_val(T::zero()), du.max_val(T::zero()))
            };
            match best.as_mut() {
                Some(b) if candidate.0.val() == b.0.val() => {
                    b.1 = b.1.min_val(candidate.1);
                    b.2 = b.2.max_val(candidate.2);
                }
                Some(b) if candidate.0.val() < b.0.val() => {}
                _ => best = Some(candidate),
            }
            Ok(())
        };
        if option.can_exercise(t) {
            observe(
                pv_stock,
                stock_delta,
                T::from_f64(black.map_or(0., |b| (b.reserve)(t))),
            )?;
        }
        let cash = option.cash_at(t);
        if cash.val() > 0. || cash.has_nonzero_derivative_lanes() {
            let debit = cash * dr / dq;
            if !debit.all_lanes_finite() {
                return Err(PdeError::SolverFailed("nonfinite dividend"));
            }
            if debit.val() > pv_stock.val() {
                stock_delta = (T::zero(), T::zero());
            } else if debit.val() == pv_stock.val() {
                stock_delta.0 = T::zero();
            }
            pv_stock = (pv_stock - debit).max_val(T::zero());
        }
        if t < option.expiry
            && matches!(option.exercise, HhwExercise::American { .. })
            && option.can_exercise(t)
            && let Some(after) = black.map_or_else(
                || {
                    let c = option.cash_at(t);
                    (c.val() > 0. || c.has_nonzero_derivative_lanes()).then_some(T::zero())
                },
                |b| (b.post_reserve)(t).map(T::from_f64),
            )
        {
            observe(pv_stock, stock_delta, after)?;
        }
        if t == option.expiry {
            observe(
                pv_stock,
                stock_delta,
                T::from_f64(black.map_or(0., |b| b.terminal_reserve)),
            )?;
        }
    }
    let (price, left, right) = best.ok_or(PdeError::InvalidGrid)?;
    let delta = left * 0.5 + right * 0.5;
    let gamma = if left.val() == right.val() {
        T::zero()
    } else {
        T::from_f64(f64::NAN)
    };
    Ok(HhwFdValue {
        price,
        delta,
        gamma,
        theta: None,
        grid_nodes: 0,
        time_steps: 0,
    })
}

struct Timeline {
    times: Vec<f64>,
    snapshot: Option<f64>,
    damp_after: f64,
}
fn timeline<T: Real>(
    cfg: &HhwFdConfig,
    option: &HhwOption<'_, T>,
    curves: [&[f64]; 2],
    max_steps: usize,
) -> Result<Timeline, PdeError> {
    let expiry = option.expiry;
    let mut times: Vec<_> = (0..=cfg.nt)
        .map(|i| expiry * (i as f64 / cfg.nt as f64))
        .collect();
    for knots in curves {
        for &t in knots {
            if !t.is_finite() {
                return Err(PdeError::InvalidParameters("curve knot"));
            }
            if t > 0. && t < expiry {
                if times.len() > 2 * max_steps + 2 {
                    return Err(PdeError::InvalidGrid);
                }
                times.push(t);
            }
        }
    }
    if option.dividends.len() > max_steps {
        return Err(PdeError::InvalidGrid);
    }
    times.extend(
        option
            .dividends
            .iter()
            .filter(|d| d.amount.val() > 0. || d.amount.has_nonzero_derivative_lanes())
            .map(|d| d.time),
    );
    match option.exercise {
        HhwExercise::European => {}
        HhwExercise::American { from } => times.push(from),
        HhwExercise::Bermudan(dates) => {
            if dates.len() > max_steps {
                return Err(PdeError::InvalidGrid);
            }
            times.extend_from_slice(dates);
        }
    }
    let first_positive = times
        .iter()
        .copied()
        .filter(|&t| t > 0.)
        .fold(1. / 365., f64::min);
    let snap = (0.99 * first_positive).min(expiry);
    let cash0 = option.cash_at(0.);
    let snapshot = if snap >= 1e-100
        && snap < expiry
        && cash0.val() == 0.
        && !matches!(option.exercise, HhwExercise::Bermudan(d) if d.first() == Some(&0.))
    {
        times.push(snap);
        Some(snap)
    } else {
        None
    };
    times.sort_unstable_by(f64::total_cmp);
    times.dedup();
    let damping = cfg.damping_steps.min(times.len() - 1);
    if times.len() - 1 + damping > max_steps {
        return Err(PdeError::InvalidGrid);
    }
    let damp_after = times[times.len() - 1 - damping];
    let midpoints: Vec<_> = times
        .windows(2)
        .rev()
        .take(damping)
        .filter_map(|w| {
            let mid = w[0] + 0.5 * (w[1] - w[0]);
            (mid > w[0] && mid < w[1]).then_some(mid)
        })
        .collect();
    times.extend(midpoints);
    times.sort_unstable_by(f64::total_cmp);
    Ok(Timeline {
        times,
        snapshot,
        damp_after,
    })
}
