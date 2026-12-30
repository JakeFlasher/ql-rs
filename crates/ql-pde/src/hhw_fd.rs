//! European, Bermudan, and American Heston–Hull–White FD rollback in log spot,
//! CIR variance, and short rate, with cash dividends and Ikonen–Toivanen LCP.
//! Both yield curves use the same clock.
use crate::{PdeError, SinhGrid1D};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_math::ou_moments::decay_ratio;
use ql_math::scaled_math::log_ratio;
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
        if corrs.iter().any(|r| !r.all_lanes_finite())
            || !ql_math::is_psd_correlation3(
                self.rho_sv.val(),
                self.rho_sr.val(),
                self.rho_vr.val(),
            )
        {
            return Err(PdeError::NonPsdCorrelation);
        }
        Ok(())
    }

    fn variance_axis(&self, nv: usize, expiry: f64) -> Result<(SinhGrid1D, f64), PdeError> {
        // Build primal spatial axes from .val(); when AD lanes are active at zero primal
        // volatility or under tiny subnormal parameters, apply positive mesh-scale floors
        // so stencil denominators stay finite and the state sits strictly interior.
        let (v0_val, kappa_val, theta_val, vov_val) = (
            self.v0.val(),
            self.kappa.val(),
            self.theta.val(),
            self.vol_of_vol.val(),
        );
        let b = decay_integral(kappa_val, expiry);
        let exp_ke = (-kappa_val * expiry).exp();
        let one_m_exp_ke = -(-kappa_val * expiry).exp_m1();
        let ev = v0_val * exp_ke + theta_val * one_m_exp_ke;
        let sd_v_raw = vov_val * (b * (v0_val * exp_ke + 0.5 * theta_val * one_m_exp_ke)).sqrt();
        let v_peak = v0_val.max(ev);
        // A centered variance grid follows the deterministic CIR trajectory
        // when the diffusion spans less than a grid cell. Return to the fixed
        // grid smoothly between one and two cell widths.
        let w = if nv == 1 || vov_val == 0. {
            1.
        } else if v_peak == 0. {
            0.
        } else {
            let width = vov_val * b.sqrt() / v_peak.sqrt() * nv as f64;
            1. - width.smooth_heaviside_c2(1.5, 0.5)
        };
        let width = v_peak.max(1e-10);
        let vmax = (v_peak + 8. * sd_v_raw).max(1e-6);
        let v = axis(
            nv,
            0.,
            2. * width * w + vmax * (1. - w),
            width * w + 0.5 * v0_val * (1. - w),
            0.5 * width * w + (0.5 * v_peak).max(1e-4 * vmax) * (1. - w),
        )?;
        Ok((v, w))
    }

    fn rate_axis(&self, nr: usize, expiry: f64) -> Result<SinhGrid1D, PdeError> {
        let (rv_val, ar_val) = (self.rate_vol.val(), self.rate_reversion.val());
        let zsd_raw = rv_val * decay_integral(2. * ar_val, expiry).sqrt();
        let zsd = if nr == 1 {
            zsd_raw
        } else if rv_val > 0.0 {
            zsd_raw.max(1e-4)
        } else {
            (0.01 * decay_integral(2. * ar_val, expiry).sqrt()).max(1e-3)
        };
        axis(nr, -6. * zsd, 6. * zsd, 0., 2. * zsd)
    }

    fn interval_variance(
        &self,
        t0: T,
        dt: T,
        w: f64,
        zero_vol: Option<T>,
    ) -> Result<(T, T), PdeError> {
        let has_active_sr_cross = !passive_zero(self.rho_sr) && !passive_zero(self.rate_vol);
        // Keep live AD sensitivity on (v0, theta, kappa, expiry) on the collapsed
        // deterministic variance slice without distorting primal values.
        let v = if passive_zero(self.kappa) {
            self.v0
        } else {
            let x = self.kappa * t0;
            let level = if self.v0.val() == self.theta.val() {
                self.v0 + (self.v0 - self.theta) * (-x).exp_m1()
            } else {
                self.v0 * (-x).exp() - self.theta * (-x).exp_m1()
            };
            ql_math::ou_moments::mean_reverting_average(level, self.theta, self.kappa * dt)
        };
        if !v.all_lanes_finite() || v.val() < 0. {
            return Err(PdeError::InvalidParameters("interval variance"));
        }
        if v.val() == 0. && v.has_nonzero_derivative_lanes() && has_active_sr_cross {
            return Err(PdeError::InvalidParameters(
                "singular sqrt(v) derivative at v = 0",
            ));
        }
        // The spot-rate covariance uses the mean of sqrt(v). A
        // squared coordinate resolves the integrable slope at v0=0.
        let vol_change = if let Some(sigma) = zero_vol {
            sigma * (-self.kappa * t0 * 0.5).exp() * decay_ratio(self.kappa * dt * 0.5)
        } else if has_active_sr_cross
            && v.val() > 0.
            && self.v0.val() != self.theta.val()
            && self.kappa.val() > 0.
        {
            let rule = ql_math::quadrature::gauss_legendre(8);
            let mut mean = T::zero();
            for (u, weight) in rule.unit_interval() {
                let a = -self.kappa * (t0 + dt * (u * u));
                let v = self.v0 * a.exp() - self.theta * a.exp_m1();
                if v.val() > 0. {
                    mean += v.sqrt() * (2. * u * weight);
                }
            }
            (mean - v.sqrt()) * w
        } else {
            T::zero()
        };
        Ok((v, vol_change))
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

/// Mesh for the HHW rollback. Requesting `nv = nr = 1` with two or more
/// damping intervals selects Crank–Nicolson in forward units for a plain
/// residual Black payoff with positive strike and no intervening rights or
/// jumps. A higher-dimensional grid retains the multidirectional scheme
/// when factors vanish, preserving its stochastic-parameter sensitivities.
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
    vol_change: T,
}

fn axis(n: usize, min: f64, max: f64, focus: f64, scale: f64) -> Result<SinhGrid1D, PdeError> {
    if n == 1 {
        return Ok(SinhGrid1D::from_nodes(vec![focus]));
    }
    if !(min.is_finite() && max.is_finite() && min < max && scale.is_finite() && scale > 0.) {
        return Err(PdeError::InvalidGrid);
    }
    let a = SinhGrid1D::new(n, min, max, focus, scale);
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

fn quad_center(nodes: &[f64], p: f64) -> usize {
    let i = nodes.partition_point(|&x| x < p).clamp(1, nodes.len() - 1);
    let mid = nodes[i - 1].midpoint(nodes[i]);
    if p < mid { i - 1 } else { i }.clamp(1, nodes.len() - 2)
}

// Price and its first two derivatives at displacement z. Use the local
// secant if the quadratic would turn a nonnegative wing negative.
fn quadratic<T: Real>(hl: f64, hr: f64, z: T, l: T, c: T, r: T) -> (T, T, T) {
    let (a, b) = ((c - l) / hl, (r - c) / hr);
    let g = (b - a) / (hl + hr);
    let d = a + g * hl;
    let v = c + z * (d + z * g);
    if v.val() < 0. && [l, c, r].iter().all(|v| v.val() >= 0.) {
        let d = if z.val() < 0. { a } else { b };
        return (c + z * d, d, T::zero());
    }
    (v, d + z * (g * 2.), g * 2.)
}
impl Grid {
    // At the OU origin the odd mesh has a central node. On an even
    // mesh use a symmetric cubic through the four nearest nodes.
    fn at_origin<T: Real>(&self, at: impl Fn(usize) -> T) -> T {
        let z = &self.z.nodes;
        let i = z.len() / 2;
        if !z.len().is_multiple_of(2) {
            return at(i);
        }
        let near = at(i) * 0.5 + at(i - 1) * 0.5;
        let far = at(i + 1) * 0.5 + at(i - 2) * 0.5;
        let h = (z[i] / z[i + 1]).powi(2);
        near + (near - far) * (h / (1. - h))
    }
    fn read<T: Real>(&self, at: impl Fn(usize) -> T, spot: T, v0: T, s: T) -> (T, T, T) {
        let (x, v) = (&self.x.nodes, &self.v.nodes);
        let at_x = |i| {
            let at_v = |j| self.at_origin(|k| at((k * v.len() + j) * x.len() + i));
            if v.len() == 1 {
                return at_v(0);
            }
            let j = quad_center(v, v0.val());
            quadratic(
                v[j] - v[j - 1],
                v[j + 1] - v[j],
                v0 - v[j],
                at_v(j - 1),
                at_v(j),
                at_v(j + 1),
            )
            .0
        };
        // Relative stock increments keep a linear payoff linear on a log mesh.
        let i = quad_center(x, s.val());
        let z = (s - x[i]).exp_m1();
        let (value, d, g) = quadratic(
            -(x[i - 1] - x[i]).exp_m1(),
            (x[i + 1] - x[i]).exp_m1(),
            z,
            at_x(i - 1),
            at_x(i),
            at_x(i + 1),
        );
        let e = T::one() + z;
        (value, e * d / spot, ((e * e * g) / spot) / spot)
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

/// Three-direction Hundsdorfer–Verwer finite differences with rates fitted to
/// the initial discount factors. Exercise and payment are both at expiry.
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
/// default. A valuation-time dividend is deducted from the cum-dividend
/// quote with a floor at zero. Same-time exercise uses the cum-dividend
/// spot. An open American window also covers the ex-dividend state.
/// Deterministic variance uses its interval mean on a single variance slice.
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
    .map(|(v, _)| v.into_iter().map(|(v, _)| v).collect())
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
    use ql_curves::FrozenDiscount;

    // With a static variance grid only the readout depends on v0.
    if m.vol_of_vol > 0. && m.v0 > 0. {
        let config = SolveTuning {
            local_dv0: true,
            ..SolveTuning::default_for(option.expiry)
        };
        let (quotes, _) = solve(
            m, cfg, option, strikes, risk_free, dividend, None, method, config,
        )?;
        if let Some(values) = quotes
            .into_iter()
            .map(|(v, d)| d.map(|s| (v, s, None)))
            .collect::<Option<Vec<_>>>()
        {
            return Ok(values);
        }
    }

    // Differentiate the same rollback on its frozen mesh. At an absorbing
    // boundary with correlated rates the finite right sensitivity is in
    // volatility units, not variance units.
    let c = Dual::<1>::from_value;
    let boundary = m.v0 == 0.
        && (m.kappa == 0. || m.theta == 0.)
        && option.expiry > 0.
        && option.cash_at(0.) < m.spot;
    let singular = boundary && (m.vol_of_vol > 0. || (m.rate_vol > 0. && m.rho_sr != 0.));
    let use_vega = singular && m.vol_of_vol == 0.;
    let dyns = HhwDynamics {
        spot: c(m.spot),
        v0: if singular {
            c(0.)
        } else {
            Dual::variable(m.v0, 0)
        },
        theta: c(m.theta),
        kappa: c(m.kappa),
        vol_of_vol: c(m.vol_of_vol),
        rate_vol: c(m.rate_vol),
        rate_reversion: c(m.rate_reversion),
        rho_sv: c(m.rho_sv),
        rho_sr: c(m.rho_sr),
        rho_vr: c(m.rho_vr),
    };
    let cash: Vec<_> = option
        .dividends
        .iter()
        .map(|d| HhwCashDividend {
            time: d.time,
            amount: c(d.amount),
        })
        .collect();
    let opt = HhwOption {
        strike: c(option.strike),
        expiry: option.expiry,
        exercise: option.exercise,
        dividends: &cash,
        is_call: option.is_call,
    };
    let mut tuning = SolveTuning::default_for(option.expiry);
    if use_vega {
        tuning.zero_vol = Some(Dual::variable(0., 0));
    }
    let ks: Vec<_> = strikes.iter().copied().map(c).collect();
    let (prices, _) = solve(
        &dyns,
        cfg,
        &opt,
        &ks,
        &FrozenDiscount(risk_free),
        &FrozenDiscount(dividend),
        None,
        method,
        tuning,
    )?;
    Ok(prices
        .into_iter()
        .map(|(v, _)| {
            let d = v.price.d[0];
            let raw = HhwFdValue {
                price: v.price.val,
                delta: v.delta.val,
                gamma: v.gamma.val,
                theta: v.theta.map(|t| t.val),
                grid_nodes: v.grid_nodes,
                time_steps: v.time_steps,
            };
            (
                raw,
                if singular { f64::NAN } else { d },
                use_vega.then_some(d),
            )
        })
        .collect())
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
            zero_vol: None,
            cash_grid: CashGrid::Auto,
            local_dv0: false,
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
enum CashGrid {
    Auto,
    Full,
    // Preserve the full schedule and mesh while suppressing small jumps.
    Neutral(f64),
}

#[derive(Clone, Copy)]
struct SolveTuning<T: Real> {
    expiry_t: T,
    hv_theta: f64,
    min_nx: usize,
    track_bond_mass: bool,
    flat_rates: Option<(T, T)>,
    zero_vol: Option<T>,
    cash_grid: CashGrid,
    local_dv0: bool,
}

impl<T: Real> SolveTuning<T> {
    fn default_for(expiry: f64) -> Self {
        Self {
            expiry_t: T::from_f64(expiry),
            hv_theta: rollback::HV_THETA,
            min_nx: 5,
            track_bond_mass: false,
            flat_rates: None,
            zero_vol: None,
            cash_grid: CashGrid::Auto,
            local_dv0: false,
        }
    }
}

type SolveResult<T> = Result<(Vec<(HhwFdValue<T>, Option<f64>)>, Option<T>), PdeError>;

#[allow(clippy::too_many_arguments)]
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
) -> SolveResult<T> {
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
        let active_rate_vol = !passive_zero(m.rate_vol);
        let fixed_v = passive_zero(m.vol_of_vol)
            || (passive_zero(m.v0) && (passive_zero(m.kappa) || passive_zero(m.theta)));
        let nv = if fixed_v { 1 } else { cfg.nv };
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
        let quoted = m.spot;
        let cash = option.cash_at(0.);
        if option.dividends.len() > max_steps {
            return Err(PdeError::InvalidGrid);
        }
        if matches!(tuning.cash_grid, CashGrid::Auto)
            && !primal_zero_var
            && expiry > 0.
            && cash.val() < quoted.val()
            && let Some(control) = events::small_cash(
                option,
                (quoted.val() - cash.val()) / (cfg.nx as f64).powi(2),
            )
        {
            return control.price(option, strikes, quoted, reserve(0.), |opt, cash_grid| {
                solve(
                    m,
                    cfg,
                    opt,
                    strikes,
                    risk_free,
                    dividend,
                    black,
                    method,
                    SolveTuning {
                        cash_grid,
                        ..tuning
                    },
                )
            });
        }
        let cp = if is_call { 1. } else { -1. };
        let terminal_rf = curve_df(risk_free, expiry)?;
        let terminal_q = curve_df(dividend, expiry)?;
        if curve_df(risk_free, 0.)?.val() != 1. || curve_df(dividend, 0.)?.val() != 1. {
            return Err(PdeError::InvalidParameters(
                "curves must be normalized at time zero",
            ));
        }
        // The observed spot is exact. Pull an initial dividend back here,
        // never by interpolating across a liquidation or exercise kink.
        let jump = expiry > 0. && !passive_zero(cash);
        let absorbed = jump && cash.val() >= quoted.val();
        let today = option.can_exercise(0.);
        let needs_rate_rollback = match option.exercise {
            HhwExercise::European => false,
            HhwExercise::Bermudan(ts) => ts.iter().any(|&t| t > 0. && t < expiry),
            HhwExercise::American { from } => from < expiry,
        };
        let known_payoff = absorbed && (is_call || !active_rate_vol || !needs_rate_rollback);
        let bermudan_now = today && matches!(option.exercise, HhwExercise::Bermudan(_));
        let transform = expiry > 0. && (jump || bermudan_now) && !primal_zero_var && !known_payoff;
        let ex_market = HhwDynamics {
            spot: if transform && !absorbed {
                quoted - cash
            } else {
                quoted
            },
            ..*m
        };
        let ex_option = if transform {
            option.after_valuation_cash()
        } else {
            *option
        };
        let original = option;
        let (m, option) = (&ex_market, &ex_option);
        let cash_jumps = option
            .dividends
            .iter()
            .any(|d| d.time < expiry && !passive_zero(d.amount));
        let cash_debit = |t| {
            let x = option.cash_at(t);
            if t > 0.
                && t < expiry
                && matches!(tuning.cash_grid, CashGrid::Neutral(cut) if x.val() <= cut)
            {
                T::zero()
            } else {
                x
            }
        };
        let avg =
            ql_math::ou_moments::mean_reverting_average(m.v0, m.theta, m.kappa * tuning.expiry_t);
        let speed = m.kappa.val() * expiry;
        let time_weight = if m.v0.val() > avg.val() && avg.val() > 0. && speed > 0. {
            let b = m.rate_vol.val() * decay_integral(m.rate_reversion.val(), expiry);
            (2. / 3.)
                * ((avg.val() - m.theta.val()) / (avg.val() + b * b))
                * (1. - avg.val() / m.v0.val())
        } else {
            0.
        };
        let Timeline {
            times,
            snapshot,
            damp_after,
        } = timeline(
            cfg,
            (time_weight, speed),
            option,
            [risk_free.integration_knots(), dividend.integration_knots()],
            max_steps,
        )?;
        let nsteps = times.len() - 1;
        if expiry == 0. || primal_zero_var || known_payoff {
            return deterministic_quotes(
                m,
                option,
                strikes,
                (&times, snapshot),
                (risk_free, dividend),
                black,
                tuning,
            );
        }
        let (v, w) = m.variance_axis(nv, expiry)?;
        let cum = is_call && option.can_exercise(expiry);
        let terminal_cash = if cum { T::zero() } else { cash_debit(expiry) };
        let res = if cum {
            reserve(expiry)
        } else {
            terminal_reserve
        };
        // A one-dimensional grid excludes live stochastic-axis tangents.
        // Following implicit damping, HV(1/2) is Crank-Nicolson when the
        // change to prepaid-forward units removes all drift and reaction.
        let damped_black = cfg.nv == 1
            && cfg.nr == 1
            && cfg.damping_steps >= 2
            && tuning.flat_rates.is_none()
            && !cash_jumps
            && !needs_rate_rollback
            && passive_zero(terminal_cash)
            && res.val() < strike.val();
        // A smooth change of variables toward the prepaid-forward price
        // removes convection when deterministic carry dominates diffusion.
        let european = damped_black
            || !cash_jumps
                && matches!(
                    option.exercise,
                    HhwExercise::European | HhwExercise::Bermudan([])
                );
        let (carry, log_dr) = if !european {
            (T::zero(), T::zero())
        } else if let Some((r, q)) = tuning.flat_rates {
            ((r - q) * tuning.expiry_t, -r * tuning.expiry_t)
        } else {
            (log_ratio(terminal_q, terminal_rf), terminal_rf.ln())
        };
        let travel = carry * carry;
        let variance = avg * tuning.expiry_t;
        let fraction = if damped_black {
            T::one()
        } else if travel.val() > variance.val() / 9. {
            (travel / (travel + variance)).smooth_heaviside_c2(T::from_f64(0.25), 0.15)
        } else {
            T::zero()
        };
        let shift = carry * fraction;
        let discount = (log_dr * fraction).exp();
        let mut snapshot_carry = T::zero();
        let mut snapshot_discount = T::one();
        let mut steps = Vec::with_capacity(nsteps);
        let (mut df, mut dq) = (terminal_rf, terminal_q);
        let mut carry_width = 0.;
        // With v(0) = 0 and positive drift, sqrt(v(t)) has an integrable
        // first v0 derivative. The pure second derivative is O(t^(-3/2)).
        if T::needs_second_order()
            && !absorbed
            && m.v0.val() == 0.
            && m.vol_of_vol.val() == 0.
            && m.rate_vol.val() > 0.
            && m.rho_sr.val() != 0.
            && (m.v0 * m.v0).has_nonzero_derivative_lanes()
        {
            return Err(PdeError::InvalidParameters(
                "singular initial variance curvature at v0 = 0",
            ));
        }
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
            let phi = fr * (T::one() - fraction) + sb * sb * 0.5;
            if !phi.all_lanes_finite() || !fq.all_lanes_finite() {
                return Err(PdeError::InvalidParameters("forward rate"));
            }
            if snapshot == Some(p[0]) && !passive_zero(fraction) {
                let (move_t, rf_t) = if let Some((r, q)) = tuning.flat_rates {
                    ((r - q) * t0, -r * t0)
                } else {
                    (log_ratio(q0, d0), d0.ln())
                };
                snapshot_carry = move_t * fraction;
                snapshot_discount = ((log_dr - rf_t) * fraction).exp();
            }
            carry_width += (fr.val() - fq.val()).abs() * dt_f64 * (1. - fraction.val());
            let (variance, vol_change) = if let Some(b) = black {
                let v = (b.variance_rate)(p[0], p[1]);
                if !v.is_finite() || v < 0. {
                    return Err(PdeError::InvalidParameters("interval variance"));
                }
                (Some(T::from_f64(v)), T::zero())
            } else if w > 0. {
                let (v, change) = m.interval_variance(t0, dt, w, tuning.zero_vol)?;
                (Some(v), change)
            } else {
                (None, T::zero())
            };
            let rates = Rates {
                vol_change,
                phi,
                q: fq * (T::one() - fraction),
                variance,
            };
            steps.push((p[0], dt, rates, p[0] >= damp_after));
            df = d0;
            dq = q0;
        }
        // A cum settlement on escrowed stock has its kink at K minus
        // the terminal reserve. Center both the log grid and the cell
        // averages there. Exercise still uses the quoted strike.
        let effective = (res.val() > 0. && res.val() < strike.val()).then(|| strike - res);
        let anchor = effective.unwrap_or(strike);
        let res = if effective.is_some() { T::zero() } else { res };
        let log_s = (log_ratio(m.spot, anchor) + shift).val();
        let queries: Vec<(T, T)> = strikes
            .iter()
            .map(|&k| {
                (
                    log_ratio(m.spot, effective.unwrap_or(k)) + shift,
                    k / strike,
                )
            })
            .collect();
        if queries.iter().any(|&(x, scale)| {
            !x.all_lanes_finite() || !scale.all_lanes_finite() || scale.val() == 0.
        }) {
            return Err(PdeError::InvalidGrid);
        }
        let xsd_raw = (expiry * avg.val()).sqrt()
            + m.rate_vol.val() * decay_integral(m.rate_reversion.val(), expiry) * expiry.sqrt();
        let xsd = if xsd_raw > 0.0 {
            // A fixed mesh width creates spurious time value as volatility
            // vanishes. Keep a full span to the strike in the wings and
            // finite inverse-square spacing for the narrowest 1D grids.
            let mut floor = 1e-4_f64;
            if damped_black && xsd_raw < floor {
                let nearest = queries
                    .iter()
                    .map(|(x, _)| x.val().abs())
                    .fold(f64::INFINITY, f64::min);
                floor = floor.min((nearest / 6.).max(f64::MIN_POSITIVE.sqrt() * cfg.nx as f64));
            }
            xsd_raw.max(floor)
        } else {
            (0.05 * expiry.sqrt()).max(1e-2)
        };
        let span = 6. * xsd + carry_width;
        let lo = (log_s.min(0.) - span).min(if !cash_jumps {
            f64::INFINITY
        } else {
            log_s - 4.
        });
        // The fixed-spot theta observation moves in forward coordinates.
        // With small diffusion it can be many grid widths from today's mark.
        let roll = if damped_black {
            snapshot_carry.val()
        } else {
            0.
        };
        let lo = queries
            .iter()
            .fold(lo, |a, &(x, _)| a.min(x.val() - span - roll.max(0.)));
        let hi = queries.iter().fold(log_s.max(0.) + span, |a, &(x, _)| {
            a.max(x.val() + span - roll.min(0.))
        });
        // A large terminal dividend shifts the payoff kink from K to K+D.
        let kink = (terminal_cash.val() / strike.val())
            .ln_1p()
            .min(log_s.max(0.));
        let focus = kink * kink.smooth_heaviside_c2(0.75 * xsd, 0.25 * xsd);
        let g = Grid {
            x: axis(cfg.nx, lo, hi, focus, 0.3 * xsd)?,
            v,
            z: m.rate_axis(nr, expiry)?,
        };
        let read_v0 = m.v0 * (1. - w) + g.v.nodes[nv / 2] * w;
        let terminal_option = HhwOption {
            strike: anchor,
            ..*option
        };
        let payoffs = events::terminal_payoffs(&terminal_option, &g.x.nodes, terminal_cash, res)?;
        let mut u = payoffs.repeat(nv * nr);
        let mut op = operator::Operator::new(&g, m)?;
        let spots: Vec<T> =
            g.x.nodes
                .iter()
                .map(|&x| {
                    if x.abs() < 1. {
                        anchor * x.exp()
                    } else {
                        (anchor.ln() + x).exp()
                    }
                })
                .collect();
        if !european
            && (spots.iter().any(|s| !s.all_lanes_finite() || s.val() <= 0.)
                || spots.windows(2).any(|w| w[0].val() >= w[1].val()))
        {
            return Err(PdeError::InvalidGrid);
        }
        let mut work = rollback::Workspace::new(n);
        // At S=0 a put is a (potentially exercisable) cash claim. Evolve that
        // one-dimensional short-rate problem for interpolation below the spot grid,
        // or (for Fd3dHestonHullWhiteEngine) track the unit zero-coupon bond mass error.
        let need_z_put = (cash_jumps || absorbed) && !is_call;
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
            .map(|zg| operator::Operator::new(zg, m).map(|zop| (zop, rollback::Workspace::new(nr))))
            .transpose()?;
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
        let theta = if damped_black { 0.5 } else { tuning.hv_theta };
        let mut at_snapshot = Vec::new();
        for (t, dt, rates, damped) in steps {
            let in_lcp = use_lcp && option.can_exercise(t);
            let remaining = tuning.expiry_t * ((expiry - t) / expiry) - dt * 0.5;
            if rates.variance.is_some() {
                op.set_variance(m, rates.variance, w, rates.vol_change)?;
            }
            op.set_horizon(m, remaining);
            work.step(
                &op,
                &mut u,
                dt,
                theta,
                rates,
                damped,
                in_lcp.then_some(lambda.as_slice()),
            )?;
            if let Some((zop, zw)) = &mut zstate {
                zop.rate_band.copy_from_slice(&op.rate_band);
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
                    events::apply(
                        option,
                        t,
                        &spots,
                        &mut u,
                        &zero,
                        nv,
                        (reserve(t), post, cash_debit(t)),
                    )?;
                    // Reset the multiplier after a dividend or reserve discontinuity.
                    lambda.fill(T::zero());
                }
            } else {
                events::apply(
                    option,
                    t,
                    &spots,
                    &mut u,
                    &zero,
                    nv,
                    (reserve(t), post, cash_debit(t)),
                )?;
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
                        let pv = g.read(|j| u[j], m.spot, read_v0, x - snapshot_carry).0
                            * scale
                            * snapshot_discount;
                        if option.can_exercise(t) {
                            pv.max_val(((m.spot - k) + reserve(t)) * cp)
                        } else {
                            pv
                        }
                    })
                    .collect();
            }
        }
        let bond_fd = tuning
            .track_bond_mass
            .then(|| g.at_origin(|j| bond[j]) * discount);
        let results = queries
            .iter()
            .enumerate()
            .map(|(i, &(x, scale))| {
                let (mut price, mut delta, mut gamma) = if absorbed {
                    // Early-exercisable put on worthless shares, with stochastic rates.
                    let p = g.at_origin(|j| zero[j]);
                    let slope = if cash.val() == quoted.val() {
                        let lo = g
                            .read(|j| u[j], m.spot, read_v0, T::from_f64(g.x.nodes[0]))
                            .0;
                        (lo - p) / spots[0] * 0.5
                    } else {
                        T::zero()
                    };
                    (p, slope, T::zero())
                } else {
                    let (p, d, g2) = g.read(|j| u[j], m.spot, read_v0, x);
                    (
                        p * scale * discount,
                        d * scale * discount,
                        g2 * scale * discount,
                    )
                };
                let mut local = if absorbed {
                    Some(0.)
                } else if tuning.local_dv0
                    && w == 0.
                    && (fraction.val() == 0. || fraction.val() == 1.)
                {
                    let c = Dual::<1>::from_value;
                    let p = g
                        .read(
                            |j| c(u[j].val()),
                            c(m.spot.val()),
                            Dual::variable(read_v0.val(), 0),
                            c(x.val()),
                        )
                        .0;
                    Some(p.d[0] * scale.val() * discount.val())
                } else {
                    None
                };
                if let Some((floor, slope)) =
                    original.intrinsic_now(quoted, strikes[i], reserve(0.))
                    && price.val() < floor.val()
                {
                    price = floor;
                    delta = slope;
                    gamma = T::zero();
                    local = Some(0.);
                }
                let theta = snapshot
                    .filter(|_| cash.val() == 0. && !bermudan_now)
                    .map(|t| (at_snapshot[i] - price) / (tuning.expiry_t * (t / expiry)));
                if ![price, delta, gamma].iter().all(|v| v.all_lanes_finite())
                    || theta.is_some_and(|v| !v.all_lanes_finite())
                {
                    return Err(PdeError::SolverFailed("nonfinite readout"));
                }
                if price.val() < 0. {
                    return Err(PdeError::SolverFailed(
                        "negative option value; refine the mesh",
                    ));
                }
                if absorbed && cash.val() == quoted.val() && delta.val() != 0. {
                    if (quoted - cash).has_nonzero_derivative_lanes() {
                        return Err(PdeError::InvalidParameters("non-smooth liquidation kink"));
                    }
                    gamma = T::from_f64(f64::NAN);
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
                    local,
                ))
            })
            .collect::<Result<Vec<_>, PdeError>>()?;
        Ok((results, bond_fd))
    })
}

fn deterministic_quotes<T: Real>(
    m: &HhwDynamics<T>,
    option: &HhwOption<'_, T>,
    strikes: &[T],
    (times, snapshot): (&[f64], Option<f64>),
    (risk_free, dividend): (&impl YieldTermStructure<T>, &impl YieldTermStructure<T>),
    black: Option<&BlackInputs<'_>>,
    tuning: SolveTuning<T>,
) -> SolveResult<T> {
    let cp = if option.is_call { 1. } else { -1. };
    // Deterministic forward stock with limited liability. Only the mesh's
    // admissible exercise times compete with the terminal ex-dividend payoff.
    let any_vol_ad = [m.v0, m.kappa, m.theta, m.vol_of_vol, m.rate_vol]
        .iter()
        .any(Real::has_nonzero_derivative_lanes);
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
                    Some(0.),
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
            let mut v = deterministic(m, &opt, times, risk_free, dividend, black)?;
            if let Some(ts) = snapshot {
                let first = times.partition_point(|&t| t < ts);
                let next = deterministic(m, &opt, &times[first..], risk_free, dividend, black)?;
                let th = (next.price - v.price) / ts;
                if !th.all_lanes_finite() {
                    return Err(PdeError::SolverFailed("nonfinite theta"));
                }
                v.theta = Some(th);
            }
            Ok((v, Some(0.)))
        })
        .collect::<Result<Vec<_>, PdeError>>()?;
    Ok((out, None))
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
    let mut active_atm = false;
    let mut active_liquidation = false;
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
                // A later strictly positive payoff dominates this kink.
                active_atm |= gap.has_nonzero_derivative_lanes();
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
                active_liquidation |= (pv_stock - debit).has_nonzero_derivative_lanes();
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
    if price.val() == 0. && active_atm {
        return Err(PdeError::InvalidParameters(
            "non-smooth deterministic ATM kink",
        ));
    }
    let delta = left * 0.5 + right * 0.5;
    let gamma = if left.val() == right.val() {
        T::zero()
    } else if active_liquidation {
        return Err(PdeError::InvalidParameters("non-smooth liquidation kink"));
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
    (weight, speed): (f64, f64),
    option: &HhwOption<'_, T>,
    curves: [&[f64]; 2],
    max_steps: usize,
) -> Result<Timeline, PdeError> {
    let expiry = option.expiry;
    let mut times: Vec<_> = (0..=cfg.nt)
        .map(|i| {
            let u = i as f64 / cfg.nt as f64;
            // The decaying component of expected integrated variance has
            // CDF (1-exp(-speed*u))/(1-exp(-speed)). Keep at least one third
            // of the clock in calendar time to resolve rates and events.
            if weight == 0. || i == 0 || i == cfg.nt {
                return expiry * u;
            }
            let scale = weight / (-(-speed).exp_m1());
            let (mut lo, mut hi) = (0., u);
            for _ in 0..52 {
                let t = 0.5 * (lo + hi);
                let c = t * (1. - weight) - scale * (-speed * t).exp_m1();
                if c < u {
                    lo = t;
                } else {
                    hi = t;
                }
            }
            expiry * 0.5 * (lo + hi)
        })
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
