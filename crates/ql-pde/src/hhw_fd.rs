//! European Heston–Hull–White rollback in log spot, CIR variance and the
//! centered Gaussian short-rate factor. Both yield curves use the same clock.
use crate::{PdeError, SinhGrid1D};
use ql_curves::YieldTermStructure;

mod control;
pub use control::*;
mod events;
pub use events::{HhwCashDividend, HhwExercise, HhwOption};
mod operator;
mod rollback;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwDynamics {
    pub spot: f64,
    pub v0: f64,
    pub kappa: f64,
    pub theta: f64,
    pub vol_of_vol: f64,
    pub rate_reversion: f64,
    pub rate_vol: f64,
    pub rho_sv: f64,
    pub rho_sr: f64,
    pub rho_vr: f64,
}

impl HhwDynamics {
    fn validate(&self) -> Result<(), PdeError> {
        let vol_params = [
            self.v0,
            self.kappa,
            self.theta,
            self.vol_of_vol,
            self.rate_reversion,
            self.rate_vol,
        ];
        if !self.spot.is_finite()
            || self.spot <= 0.
            || vol_params.iter().any(|p| !p.is_finite() || *p < 0.)
        {
            return Err(PdeError::InvalidParameters("Heston/Hull-White parameters"));
        }
        let (a, b, c) = (self.rho_sv, self.rho_sr, self.rho_vr);
        if [a, b, c].iter().any(|r| !r.is_finite() || r.abs() > 1.) {
            return Err(PdeError::NonPsdCorrelation);
        }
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
pub struct HhwFdValue {
    pub price: f64,
    /// Spatial derivatives at fixed state and mesh. For a deterministic kink,
    /// delta averages the one-sided slopes and gamma is undefined (NaN).
    pub delta: f64,
    pub gamma: f64,
    /// Annual calendar theta at fixed state; unavailable at expiry or a time-zero event.
    pub theta: Option<f64>,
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
struct Rates {
    phi: f64,
    q: f64,
    variance: Option<f64>,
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

// Integral of exp(-a u) from 0 to t, including the zero-reversion limit.
fn decay_integral(a: f64, t: f64) -> f64 {
    if a * t == 0. {
        t
    } else {
        -(-a * t).exp_m1() / a
    }
}

// Piecewise-linear weights on the outer dimensions, quadratic interpolation in log spot.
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

impl Grid {
    fn read(&self, values: &[f64], m: &HhwDynamics, s: f64) -> (f64, f64, f64) {
        let (x, v, z) = (&self.x.nodes, &self.v.nodes, &self.z.nodes);
        let (xl, xr, w) = bracket(x, s);
        let i = if w < 0.5 { xl } else { xr }.clamp(1, x.len() - 2);
        let (vl, vr, wv) = bracket(v, m.v0);
        let (rl, rr, wr) = bracket(z, 0.);
        let at = |i| {
            let vplane = |k| {
                let lo = values[(k * v.len() + vl) * x.len() + i];
                let hi = values[(k * v.len() + vr) * x.len() + i];
                lo + wv * (hi - lo)
            };
            let a = vplane(rl);
            a + wr * (vplane(rr) - a)
        };
        let (l, c, r) = (at(i - 1), at(i), at(i + 1));
        let hl = x[i] - x[i - 1];
        let hr = x[i + 1] - x[i];
        let dx = s - x[i];
        let dl = (c - l) / hl;
        let dr = (r - c) / hr;
        let d2 = (dr - dl) / (hr + hl);
        let d1 = dl + hl * d2;
        let px = d1 + 2. * dx * d2;
        (
            c + dx * (d1 + dx * d2),
            px / m.spot,
            ((2. * d2 - px) / m.spot) / m.spot,
        )
    }
}

fn curve_df(c: &impl YieldTermStructure<f64>, t: f64) -> Result<f64, PdeError> {
    let d = c.discount_factor(t);
    if d.is_finite() && d > 0. {
        Ok(d)
    } else {
        Err(PdeError::InvalidParameters("discount curve"))
    }
}
fn log_ratio(a: f64, b: f64) -> f64 {
    if (a - b).abs() <= 0.5 * b {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}

/// A three-direction Hundsdorfer–Verwer finite-difference price, not the legacy
/// moment proxy. Input rates are fitted through the initial discount factors;
/// exercise and payment are both at expiry, with no discrete dividends.
pub fn price_hhw_european(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    strike: f64,
    expiry: f64,
    is_call: bool,
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
) -> Result<HhwFdValue, PdeError> {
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

/// European, Bermudan, or grid-exercised American option with immediate cash
/// settlement. Cash is removed from every stock slice before testing exercise
/// on pre-dividend spot; a quote at a valuation-time dividend is cum-dividend.
pub fn price_hhw_option(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
) -> Result<HhwFdValue, PdeError> {
    solve(m, cfg, option, &[option.strike], risk_free, dividend, None).map(|mut v| v.remove(0))
}

/// Read multiple strikes from one homogeneous no-cash-dividend rollback.
/// Preserves strike order and duplicates; each result describes the same mesh.
pub fn price_hhw_strike_strip(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    base: &HhwOption<'_>,
    strikes: &[f64],
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
) -> Result<Vec<HhwFdValue>, PdeError> {
    if base.dividends.iter().any(|d| d.amount > 0.) {
        return Err(PdeError::InvalidParameters(
            "fixed cash breaks strike homogeneity",
        ));
    }
    solve(m, cfg, base, strikes, risk_free, dividend, None)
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
    )
    .map(|mut v| v.remove(0))
}
fn solve(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    strikes: &[f64],
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
    black: Option<&BlackInputs<'_>>,
) -> Result<Vec<HhwFdValue>, PdeError> {
    let reserve = |t| black.map_or(0., |b| (b.reserve)(t));
    let terminal_reserve = black.map_or(0., |b| b.terminal_reserve);
    if strikes.is_empty() || strikes.iter().any(|k| !k.is_finite() || *k <= 0.) {
        return Err(PdeError::InvalidParameters(
            "positive finite strikes required",
        ));
    }
    option.validate()?;
    let cash_jumps = option.dividends.iter().any(|d| d.amount > 0.);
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
    let fixed_v = m.vol_of_vol == 0. && (m.v0 == m.theta || m.kappa == 0.)
        || m.v0 == 0. && (m.kappa == 0. || m.theta == 0.);
    let nv = if fixed_v { 1 } else { cfg.nv };
    let nr = if m.rate_vol == 0. { 1 } else { cfg.nr };
    if cfg.nx < 5
        || (!fixed_v && nv < 3)
        || (m.rate_vol != 0. && nr < 3)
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
    if curve_df(risk_free, 0.)? != 1. || curve_df(dividend, 0.)? != 1. {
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
    if expiry == 0. || (fixed_v && m.v0 == 0. && m.rate_vol == 0.) {
        // Deterministic forward stock with limited liability. Only the mesh's
        // admissible exercise times compete with the terminal ex-dividend payoff.
        return strikes
            .iter()
            .map(|&k| {
                let opt = HhwOption {
                    strike: k,
                    ..*option
                };
                let mut v = deterministic(m, &opt, &times, risk_free, dividend, black)?;
                if let Some(ts) = snapshot {
                    let first = times.partition_point(|&t| t < ts);
                    let next = deterministic(m, &opt, &times[first..], risk_free, dividend, black)?;
                    let th = (next.price - v.price) / ts;
                    if !th.is_finite() {
                        return Err(PdeError::SolverFailed("nonfinite theta"));
                    }
                    v.theta = Some(th);
                }
                Ok(v)
            })
            .collect();
    }
    let mut steps = Vec::with_capacity(nsteps);
    let (mut df, mut dq) = (terminal_rf, terminal_q);
    let mut carry_width = 0.;
    for p in times.windows(2).rev() {
        let dt = p[1] - p[0];
        let mid = p[0] + 0.5 * dt;
        let (d0, q0) = (curve_df(risk_free, p[0])?, curve_df(dividend, p[0])?);
        let (fr, fq) = (log_ratio(d0, df) / dt, log_ratio(q0, dq) / dt);
        let sb = m.rate_vol * decay_integral(m.rate_reversion, mid);
        let phi = fr + 0.5 * sb * sb;
        if !phi.is_finite() || !fq.is_finite() {
            return Err(PdeError::InvalidParameters("forward rate"));
        }
        carry_width += (fr - fq).abs() * dt;
        let variance = black.map(|b| (b.variance_rate)(p[0], p[1]));
        if variance.is_some_and(|v| !v.is_finite() || v < 0.) {
            return Err(PdeError::InvalidParameters("interval variance"));
        }
        let rates = Rates {
            phi,
            q: fq,
            variance,
        };
        steps.push((p[0], dt, rates, p[0] >= damp_after));
        df = d0;
        dq = q0;
    }
    let b = decay_integral(m.kappa, expiry);
    let ev = m.v0 * (-m.kappa * expiry).exp() + m.theta * (-(-m.kappa * expiry).exp_m1());
    let sd_v = m.vol_of_vol
        * (b * (m.v0 * (-m.kappa * expiry).exp()
            + 0.5 * m.theta * (-(-m.kappa * expiry).exp_m1())))
        .sqrt();
    let vmax = m.v0.max(ev) + 8. * sd_v;
    let zsd = m.rate_vol * decay_integral(2. * m.rate_reversion, expiry).sqrt();
    let log_s = log_ratio(m.spot, strike);
    let xsd = (expiry * m.v0.max(ev)).sqrt()
        + m.rate_vol * decay_integral(m.rate_reversion, expiry) * expiry.sqrt();
    let span = 6. * xsd + carry_width;
    let lo = (log_s.min(0.) - span).min(if !cash_jumps {
        f64::INFINITY
    } else {
        log_s - 4.
    });
    let queries: Vec<_> = strikes
        .iter()
        .map(|&k| (log_ratio(m.spot, k), k / strike))
        .collect();
    if queries
        .iter()
        .any(|&(_, scale)| !scale.is_finite() || scale == 0.)
    {
        return Err(PdeError::InvalidGrid);
    }
    let lo = queries.iter().fold(lo, |a, &(x, _)| a.min(x - span));
    let hi = queries
        .iter()
        .fold(log_s.max(0.) + span, |a, &(x, _)| a.max(x + span));
    let g = Grid {
        x: axis(cfg.nx, lo, hi, 0., 0.3 * xsd)?,
        v: axis(
            nv,
            0.,
            vmax,
            if fixed_v { m.v0 } else { 0.5 * m.v0 },
            0.5 * m.v0.max(ev),
        )?,
        z: axis(nr, -6. * zsd, 6. * zsd, 0., 2. * zsd)?,
    };
    let mut terminal = Vec::with_capacity(n);
    // Average the payoff over a symmetric spot cell at the kink. This
    // preserves call-put parity at each terminal node on the nonuniform grid.
    let kink = if terminal_reserve == 0. {
        0.
    } else if terminal_reserve >= strike {
        f64::NEG_INFINITY
    } else {
        ((strike - terminal_reserve) / strike).ln()
    };
    let payoffs: Vec<_> =
        g.x.nodes
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let gap = cp * (strike * x.exp_m1() + terminal_reserve);
                if i > 0 && i + 1 < cfg.nx && g.x.nodes[i - 1] < kink && g.x.nodes[i + 1] > kink {
                    let h = 0.5
                        * (strike * x.exp())
                        * (-(g.x.nodes[i - 1] - x).exp_m1()).min((g.x.nodes[i + 1] - x).exp_m1());
                    if gap.abs() < h {
                        return (h + gap) * (0.25 * (1. + gap / h));
                    }
                }
                gap.max(0.)
            })
            .collect();
    if !payoffs.iter().all(|v| v.is_finite()) {
        return Err(PdeError::InvalidGrid);
    }
    for _ in 0..nv * nr {
        terminal.extend_from_slice(&payoffs);
    }
    let op = operator::Operator::new(&g, m)?;
    let spots: Vec<_> =
        g.x.nodes
            .iter()
            .map(|x| {
                if x.abs() < 1. {
                    strike * x.exp()
                } else {
                    (strike.ln() + x).exp()
                }
            })
            .collect();
    if (cash_jumps || !matches!(option.exercise, HhwExercise::European))
        && (spots.iter().any(|s| !s.is_finite() || *s <= 0.)
            || spots.windows(2).any(|w| w[0] >= w[1]))
    {
        return Err(PdeError::InvalidGrid);
    }
    let mut u = terminal;
    let mut work = rollback::Workspace::new(n);
    // At S=0 a put is a (potentially exercisable) cash claim. Evolve that
    // one-dimensional short-rate problem for interpolation below the spot grid.
    let mut zero = vec![if is_call { 0. } else { strike }; nr];
    let zg = if cash_jumps && !is_call {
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
        .map(|g| operator::Operator::new(g, m).map(|op| (op, rollback::Workspace::new(nr))))
        .transpose()?;
    if option.cash_at(expiry) > 0.
        || option.can_exercise(expiry) && reserve(expiry) != terminal_reserve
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
    let mut at_snapshot = Vec::new();
    for (t, dt, rates, damped) in steps {
        work.step(&op, &mut u, dt, rates, damped)?;
        if let Some((zop, zw)) = &mut zstate {
            zw.step(zop, &mut zero, dt, rates, damped)?;
        }
        let post =
            if matches!(option.exercise, HhwExercise::American { .. }) && option.can_exercise(t) {
                black.map_or_else(
                    || (t < option.expiry && option.cash_at(t) > 0.).then_some(0.),
                    |b| (b.post_reserve)(t),
                )
            } else {
                None
            };
        events::apply(option, t, &spots, &mut u, &zero, nv, (reserve(t), post))?;
        if snapshot == Some(t) {
            at_snapshot = queries
                .iter()
                .zip(strikes)
                .map(|(&(x, scale), &k)| {
                    let pv = g.read(&u, m, x).0 * scale;
                    if option.can_exercise(t) {
                        pv.max(cp * ((m.spot - k) + reserve(t)))
                    } else {
                        pv
                    }
                })
                .collect();
        }
        if zstate.is_some() && option.can_exercise(t) {
            for z in &mut zero {
                *z = z.max(strike);
            }
        }
    }
    queries
        .iter()
        .enumerate()
        .map(|(i, &(x, scale))| {
            let (p, d, gamma0) = g.read(&u, m, x);
            let (mut price, mut delta, mut gamma) = (p * scale, d * scale, gamma0 * scale);
            if option.can_exercise(0.) {
                let intrinsic = cp * ((m.spot - strikes[i]) + reserve(0.));
                if intrinsic > price {
                    price = intrinsic;
                    delta = cp;
                    gamma = 0.;
                }
            }
            let theta = snapshot.map(|t| (at_snapshot[i] - price) / t);
            if ![price, delta, gamma].iter().all(|v| v.is_finite())
                || theta.is_some_and(|v| !v.is_finite())
            {
                return Err(PdeError::SolverFailed("nonfinite readout"));
            }
            if price < 0. {
                return Err(PdeError::SolverFailed(
                    "negative option value; refine the mesh",
                ));
            }
            Ok(HhwFdValue {
                price,
                delta,
                gamma,
                theta,
                grid_nodes: n,
                time_steps: nsteps,
            })
        })
        .collect()
}

fn deterministic(
    m: &HhwDynamics,
    option: &HhwOption<'_>,
    times: &[f64],
    risk: &impl YieldTermStructure<f64>,
    div: &impl YieldTermStructure<f64>,
    black: Option<&BlackInputs<'_>>,
) -> Result<HhwFdValue, PdeError> {
    let cp = if option.is_call { 1. } else { -1. };
    let mut best: Option<(f64, f64, f64)> = None;
    // pv_stock is measured in units of the time-t prepaid forward, i.e.
    // spot minus earlier cash losses rolled back with D_r/D_q.
    let mut pv_stock = m.spot;
    // Carry both slopes: absorption and coincident exercise rights can
    // create kinks even when the terminal payoff is strictly in the money.
    let mut stock_delta = (1., 1.);
    let (d0, q0) = (curve_df(risk, times[0])?, curve_df(div, times[0])?);
    for &t in times {
        let dr = curve_df(risk, t)? / d0;
        let dq = curve_df(div, t)? / q0;
        let mut observe = |s: f64, ds: (f64, f64), reserve: f64| -> Result<(), PdeError> {
            let gap = cp * (s * dq - (option.strike - reserve) * dr);
            if !gap.is_finite() {
                return Err(PdeError::SolverFailed("nonfinite deterministic payoff"));
            }
            let (dl, du) = (cp * dq * ds.0, cp * dq * ds.1);
            let candidate = if gap > 0. {
                (gap, dl, du)
            } else if gap < 0. {
                (0., 0., 0.)
            } else {
                (0., dl.min(0.), du.max(0.))
            };
            match best.as_mut() {
                Some(b) if candidate.0 == b.0 => {
                    b.1 = b.1.min(candidate.1);
                    b.2 = b.2.max(candidate.2);
                }
                Some(b) if candidate.0 < b.0 => {}
                _ => best = Some(candidate),
            }
            Ok(())
        };
        if option.can_exercise(t) {
            observe(pv_stock, stock_delta, black.map_or(0., |b| (b.reserve)(t)))?;
        }
        let cash = option.cash_at(t);
        if cash > 0. {
            let debit = cash * dr / dq;
            if !debit.is_finite() {
                return Err(PdeError::SolverFailed("nonfinite dividend"));
            }
            if debit > pv_stock {
                stock_delta = (0., 0.);
            } else if debit == pv_stock {
                stock_delta.0 = 0.;
            }
            pv_stock = (pv_stock - debit).max(0.);
        }
        if t < option.expiry
            && matches!(option.exercise, HhwExercise::American { .. })
            && option.can_exercise(t)
            && let Some(after) = black.map_or_else(
                || (option.cash_at(t) > 0.).then_some(0.),
                |b| (b.post_reserve)(t),
            )
        {
            observe(pv_stock, stock_delta, after)?;
        }
        if t == option.expiry {
            observe(
                pv_stock,
                stock_delta,
                black.map_or(0., |b| b.terminal_reserve),
            )?;
        }
    }
    let (price, left, right) = best.ok_or(PdeError::InvalidGrid)?;
    let delta = 0.5 * left + 0.5 * right;
    let gamma = if left == right { 0. } else { f64::NAN };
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
fn timeline(
    cfg: &HhwFdConfig,
    option: &HhwOption,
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
            .filter(|d| d.amount > 0.)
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
    let snapshot = if snap > 0.
        && snap < expiry
        && option.cash_at(0.) == 0.
        && !matches!(option.exercise,HhwExercise::Bermudan(d) if d.first()==Some(&0.))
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
