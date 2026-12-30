//! Continuous exercise window for the terminal cash floor.
use super::{
    Escrow, Hull, Jet, Line, Lock, Res, ShoutState, Stage, Terminal, Wide, bad, checked,
    dated_rights, density, forward, w,
};
use crate::{
    DatedEquityMarket, DatedEquityOption, EquityExercise, EquitySpotSide, HhwFdConfig, HhwFdValue,
    PdeError, SinhGrid1D,
    fd_models_ext::{build_aligned_time_steps, lagrange_1d_jet},
    fokker_planck_and_slv::TridiagOp1D,
};
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln};
use ql_time::Date;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShoutWindow {
    /// Last time a new lock can be obtained, independent of maturity payment.
    pub through: Date,
    pub opening_side: EquitySpotSide,
    pub closing_side: EquitySpotSide,
}
/// Single optional lock on the quoted equity during the option's American
/// `from` date through the specified close; cash settles at option maturity.
/// An interior dividend admits both predictable limits. Opening ex has no
/// earlier cum opportunity; closing cum has no later ex opportunity. A
/// recorded lock consumes the right. Only escrowed cash dividends are modeled.
///
/// The positive-variance continuation/obstacle equations are solved together
/// by tridiagonal policy iteration. Refine both space and time; the discrete
/// residual is not a bound on continuum error. Zero-variance windows use exact
/// carry extrema, not a calendar sampling approximation. Theta is not reported.
pub fn price_windowed_equity_shout(
    market: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    state: ShoutState,
    window: ShoutWindow,
    cfg: &HhwFdConfig,
) -> Res<HhwFdValue> {
    let book = Escrow::resolve(market, o, EquityExercise::European)?;
    if matches!(state, ShoutState::Locked(_)) {
        return dated_rights(market, o, &book, state, std::iter::empty(), cfg);
    }
    let EquityExercise::American { from } = o.exercise else {
        return Err(PdeError::InvalidParameters(
            "American shout window requires an American start",
        ));
    };
    if from > window.through || window.through > o.maturity {
        return Err(PdeError::InvalidParameters("invalid shout window"));
    }
    if window.through < o.valuation {
        return dated_rights(market, o, &book, state, std::iter::empty(), cfg);
    }
    solve(market, o, &book, from, window, cfg)
}

#[derive(Clone, Copy)]
struct Quote {
    // No remaining cash and no cum cash in the terminal comparison.
    proportional: bool,
    p: Wide,
    anchor: Wide,
} // S(t;U)=K + anchor + p(U−U0)
impl Quote {
    fn cash(anchor: Wide) -> Self {
        Self {
            proportional: false,
            p: Wide::ZERO,
            anchor,
        }
    }
    fn terminal(term: Terminal, initial: Wide) -> Self {
        Self {
            proportional: false,
            p: w(term.w),
            anchor: (initial - term.k) * term.w,
        }
    }

    // When the reset strike is pU, the signed lock and its remaining Black
    // option are one affine attainable claim (including its volatility risk).
    fn guarantee(self, term: Terminal, u: Wide, post: f64) -> Self {
        let extra = if self.proportional {
            Terminal {
                w: term.w,
                k: self.p,
            }
            .value(w(1.), Wide::ZERO, post)
        } else {
            0.
        };
        Self {
            proportional: false,
            p: self.p * term.w + w(extra),
            anchor: self.anchor * term.w + u * extra,
        }
    }
}
#[derive(Clone, Copy)]
struct Knot {
    date: Date,
    pre: f64,
    remaining: f64,
    dv: f64,
    carry: f64,
    ex: Quote,
    event: Option<Quote>,
    side: Option<EquitySpotSide>,
}
fn clock(
    m: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    book: &Escrow,
    from: Date,
    win: ShoutWindow,
) -> Res<Vec<Knot>> {
    use EquitySpotSide::{Cum, Ex};
    let (a, t, b) = (o.valuation, o.maturity, win.through);
    let mut ds = crate::dated_equity_fd::market_dates(m, a, b)?;
    ds.push(from.max(a));
    ds.extend(book.cash.iter().map(|(d, _)| *d).filter(|d| *d <= b));
    ds.sort_unstable();
    ds.dedup();
    let today_ex = crate::dated_equity_fd::ex_dividend_snapshot(o);
    let (mut paid, mut j) = (Wide::ZERO, 0);
    let mut knots = Vec::with_capacity(ds.len());
    for d in ds {
        let ex_j = book.index(d, Ex);
        let inc = book
            .cash
            .get(j)
            .filter(|(cd, _)| *cd == d)
            .map_or(0., |c| c.1);
        let has = inc != 0. || d == a && today_ex;
        if has && from == b && d == from && win.opening_side == Ex && win.closing_side == Cum {
            return Err(PdeError::InvalidParameters("reversed same-day shout sides"));
        }
        if d == t && has && o.maturity_cash == Cum && win.closing_side == Ex && !o.is_call {
            return Err(PdeError::InvalidParameters(
                "ex-put right after cum settlement",
            ));
        }
        let p = w(1.) / forward(m, d, t)?;
        let quote = w(o.spot) * forward(m, a, d)? - p * paid - w(o.strike);
        let cum = Quote {
            p,
            anchor: quote,
            proportional: j == book.cash.len() && book.terminal_cash == 0.,
        };
        let ex = Quote {
            proportional: ex_j == book.cash.len() && book.terminal_cash == 0.,
            p,
            anchor: quote - w(inc),
        };
        while j < ex_j {
            let (d, c) = book.cash[j];
            paid = paid + w(c) * forward(m, d, t)?;
            j += 1;
        }
        let allowed = |s| {
            d >= from
                && (!has
                    || !(s == Cum && (d == from && win.opening_side == Ex || d == a && today_ex)
                        || s == Ex
                            && (d == b && win.closing_side == Cum
                                || d == t && o.maturity_cash == Cum)))
        };
        let side = if o.is_call && allowed(Cum) {
            Some(Cum)
        } else if allowed(Ex) {
            Some(Ex)
        } else if allowed(Cum) {
            Some(Cum)
        } else {
            None
        };
        knots.push(Knot {
            dv: 0.,
            carry: 0.,
            date: d,
            pre: m.variance.variance_increment(a, d)?,
            remaining: m.variance.variance_increment(d, t)?,
            ex,
            side,
            event: side.map(|s| if s == Cum { cum } else { ex }),
        });
    }
    for i in 1..knots.len() {
        let (a, b) = (knots[i - 1].date, knots[i].date);
        knots[i - 1].dv = m.variance.variance_increment(a, b)?;
        knots[i - 1].carry =
            m.carry.log_discount_change(a, b)? - m.risk_free.log_discount_change(a, b)?;
    }
    Ok(knots)
}
#[derive(Clone, Copy)]
struct Mesh {
    anchor: Wide,
    sd: f64,
    beta: f64,
    bound: f64,
    lower: f64,
    max_slope: f64,
}
impl Mesh {
    // When the relative standard deviation exceeds one, subtracting a
    // signed lock can turn a bounded put into an unbounded stock claim.
    // Roll broad puts in cash and broad calls in shares. Removing only
    // guaranteed constant cash keeps the share payoff bounded near zero.
    fn base(self, term: Terminal, signed: impl FnOnce() -> Quote, cash: Wide) -> Option<Quote> {
        if self.beta == self.sd && term.w > 0. {
            Some(Quote::cash(cash))
        } else if self.beta == 0. && self.sd * self.sd < std::f64::consts::LN_2 {
            Some(signed())
        } else {
            None
        }
    }
}
fn expected_wide(line: Line, u: Wide, pre: f64) -> Wide {
    if pre == 0. || line.m.hi * line.c.hi >= 0. {
        let v = line.at(u);
        return if v.hi > 0. { v } else { Wide::ZERO };
    }
    let k = -line.c / line.m;
    let sd = pre.sqrt();
    let d1 = scaled_ln(u / k).to_f64() / sd + 0.5 * sd;
    let z = if line.m.hi > 0. { -d1 } else { d1 - sd };
    if z >= 8. {
        u * line.m * line.m.hi.signum() * density(d1) * ql_math::scaled_normal_mills_drop(z, sd)
    } else {
        w(Hull::new(vec![line]).expected(u, sd).p)
    }
}
fn geometry(book: &Escrow, knots: &[Knot]) -> Res<Mesh> {
    let term = book.term;
    let u = book.initial.to_f64();
    let sd = knots.last().unwrap().pre.sqrt();
    let mut lower_wide = Wide::ZERO;
    let mut target = 0.;
    let (mut mmax, mut cmax) = (1.0_f64, term.k.to_f64().abs());
    let mut offer = |line: Line, pre: f64| {
        let p = expected_wide(line, book.initial, pre);
        if (p - lower_wide).hi > 0. {
            lower_wide = p;
            let k = (-line.c / line.m).to_f64();
            target = if k > 0. && pre > 0. {
                (super::logratio(k, u) / pre + 0.5) * sd
            } else {
                0.
            };
        }
        mmax = mmax.max(line.m.to_f64().abs());
        cmax = cmax.max(line.c.to_f64().abs());
    };
    offer(term.intrinsic(), book.total);
    for k in knots {
        if let Some(q) = k.event {
            offer(
                Line {
                    m: q.p * term.w,
                    c: (q.anchor - q.p * book.initial) * term.w,
                },
                k.pre,
            );
        }
    }
    let lower = lower_wide.to_f64();
    let gross = w(u) * (w(1.) + w(mmax)) + w(cmax) * 2.;
    if lower <= 0. || !lower.is_finite() || !gross.hi.is_finite() {
        return Err(PdeError::SolverFailed("unresolved American shout scale"));
    }
    let beta = if term.w * target > 3. && (lower_wide - gross * 2e-4).hi < 0. {
        target
    } else if term.w > 0.
        && book.cash.is_empty()
        && knots.last().unwrap().pre >= std::f64::consts::LN_2
    {
        // A cash-free call is bounded in shares even for a broad distribution.
        sd
    } else {
        0.
    };
    if !beta.is_finite() || beta.abs() > 90. {
        return Err(bad());
    }
    let pad = super::tail_pad(gross, lower_wide, 1e-10)?;
    Ok(Mesh {
        anchor: book.initial,
        sd,
        beta,
        bound: pad + beta.abs().max((sd - beta).abs()),
        lower,
        max_slope: mmax + 1.,
    })
}

struct Axis {
    mesh: Mesh,
    term: Terminal,
    grid: SinhGrid1D,
    unit: i64,
    // An attainable affine lower claim, stored by value at U0 and slope.
    base: Option<Quote>,
    du: Vec<Wide>,
    spot: Vec<Wide>,
    weight: Vec<Wide>,
}
impl Axis {
    fn new(m: &Mesh, term: Terminal, n: usize, focus: f64) -> Res<Self> {
        // Centre exactly at the quoted initial state. Work in units of one
        // pre-close standard deviation, even if stock moves round to zero.
        let step = (m.bound / focus).asinh() / (n - 1) as f64;
        let grid = SinhGrid1D::from_nodes(
            (0..n)
                .map(|i| focus * ((2. * i as f64 - (n - 1) as f64) * step).sinh())
                .collect(),
        );
        let high = if m.beta == m.sd {
            m.anchor
        } else {
            m.anchor * scaled_exp(w((m.bound + (m.beta - 0.5 * m.sd).max(0.)) * m.sd))
        };
        let unit = super::cash_unit(high).max(super::cash_unit(term.k));
        let du = grid
            .nodes
            .iter()
            .map(|&z| m.anchor * scaled_exp_m1(w(m.sd * z)))
            .collect();
        let weight = grid
            .nodes
            .iter()
            .map(|&z| scaled_exp(w(-m.beta * z)).scale_exp2(-unit))
            .collect();
        let spot = grid
            .nodes
            .iter()
            .map(|&z| m.anchor * scaled_exp(w(m.sd * z)))
            .collect();
        Ok(Self {
            mesh: *m,
            term,
            grid,
            unit,
            base: m
                .base(term, || Quote::terminal(term, m.anchor), -term.k)
                .filter(|q| q.anchor.hi > 0.),
            du,
            spot,
            weight,
        })
    }
    fn read(&self, value: &[f64]) -> Res<Jet> {
        let mesh = self.mesh;
        let local = |i: usize| {
            let rel = [value[i - 1] - value[i], 0., value[i + 1] - value[i]];
            let (offset, d, g) = lagrange_1d_jet(&self.grid.nodes[i - 1..=i + 1], &rel, 0.);
            (value[i] + offset, d, g)
        };
        let (p, d, g) = local(value.len() / 2);
        // Average both neighbouring stencils when there is no central
        // grid point, eliminating the first-order bias in curvature.
        let (p, d, g) = if value.len().is_multiple_of(2) {
            let (pl, dl, gl) = local(value.len() / 2 - 1);
            (pl.midpoint(p), dl.midpoint(d), gl.midpoint(g))
        } else {
            (p, d, g)
        };
        let b = mesh.beta;
        let sd = mesh.sd;
        let x = mesh.anchor;
        let [p, d, g] = [p, d, g].map(|v| w(v).scale_exp2(self.unit));
        let delta = (p * b + d) / sd / x;
        let gamma = (g + d * (2. * b - sd) + p * b * (b - sd)) / sd / sd / x / x;
        Ok(Jet {
            p: checked(self.base.map_or(p, |q| q.anchor + p).to_f64())?,
            d: checked(self.base.map_or(delta, |q| q.p + delta).to_f64())?,
            g: checked(gamma.to_f64())?,
        })
    }
    // From this event backwards its signed affine lock is a feasible lower
    // claim, even when it was unavailable at later dates. Rebase before
    // taking the obstacle so cents of continuation do not disappear into a
    // large cum-dividend intrinsic paid at maturity.
    fn admit(&mut self, v: f64, post: f64, q: Quote, data: &mut [f64]) -> Res<()> {
        let m = self.mesh;
        let Some(new) = m.base(
            self.term,
            || q.guarantee(self.term, m.anchor, post),
            q.anchor - q.p * m.anchor,
        ) else {
            return Ok(());
        };
        let old = self.base.unwrap_or_else(|| Quote::cash(Wide::ZERO));
        if (new.anchor - old.anchor).hi <= 0. {
            return Ok(());
        }
        let motion = (m.beta / m.sd - 0.5) * v;
        let growth = scaled_exp(w(motion));
        let du0 = m.anchor * scaled_exp_m1(w(motion));
        let wt = scaled_exp(w(-0.5 * m.beta * m.beta * (v / m.sd / m.sd)));
        for (i, p) in data.iter_mut().enumerate() {
            let change = (new.anchor - old.anchor) + (new.p - old.p) * (self.du[i] * growth + du0);
            *p = checked((w(*p) - change * self.weight[i] * wt).to_f64())?;
        }
        self.base = Some(new);
        Ok(())
    }
    fn obstacle(&self, v: f64, post: f64, q: Quote, out: &mut [f64], closing: bool) -> Res<()> {
        let (m, term) = (&self.mesh, self.term);
        // Under the exponential change of measure Y=log(U/U0)−(β/s−1/2)v
        // is Brownian. Reward tilts use the inverse density at the *stop*,
        // not at maturity. β=0 is the ordinary pricing measure.
        let z = (m.beta / m.sd - 0.5) * v;
        let move0 = m.anchor * scaled_exp_m1(w(z));
        let growth = scaled_exp(w(z));
        let tilt = scaled_exp(w(-0.5 * m.beta * m.beta * (v / m.sd / m.sd)));
        let proportional = self
            .base
            .and_then(|_| q.proportional.then(|| q.guarantee(term, m.anchor, post)));
        let intercept = q.anchor - q.p * m.anchor;
        for (i, pay) in out.iter_mut().enumerate() {
            let u = self.spot[i] * growth;
            let du = self.du[i] * growth + move0;
            let gap = if u.exp2.abs_diff(m.anchor.exp2) > 2 {
                (intercept + q.p * u) * term.w
            } else {
                (q.anchor + q.p * du) * term.w
            };
            // Locking zero never improves continuation. At the window end
            // the no-shout European entitlement is still genuine cash.
            if gap.hi <= 0. && !closing {
                *pay = 0.;
                continue;
            }
            let amount = if gap.hi > 0. { gap } else { Wide::ZERO };
            let unit = super::cash_unit(u)
                .max(super::cash_unit(amount))
                .max(super::cash_unit(term.k));
            let scaled_u = u.scale_exp2(-unit);
            if scaled_u.hi <= 0. || !scaled_u.to_f64().is_finite() {
                return Err(bad());
            }
            let price = |t: Terminal, lock: Wide| {
                w(t.scaled(unit).value(scaled_u, lock.scale_exp2(-unit), post)).scale_exp2(unit)
            };
            let cash = if let Some(b) = self.base
                && term.w > 0.
                && b.p.is_zero()
            {
                // Subtract guaranteed cash before evaluating the residual
                // in the far-left tail of the share measure.
                let residual = if gap.hi > 0. {
                    (intercept - b.anchor) + q.p * u
                } else {
                    -b.anchor
                };
                let t = Terminal {
                    k: term.k + b.anchor,
                    ..term
                };
                let v = price(t, residual);
                if v.hi > 0. { v } else { Wide::ZERO }
            } else if let (Some(b), Some(t)) = (self.base, proportional)
                && gap.hi > 0.
            {
                let v = (t.anchor - b.anchor) + (t.p - b.p) * du;
                if v.hi > 0. { v } else { Wide::ZERO }
            } else if let Some(b) = self.base {
                let base = b.anchor + b.p * du;
                let locked = if gap.hi > 0. {
                    (q.anchor * term.w - b.anchor) + (q.p * term.w - b.p) * du
                } else {
                    -base
                };
                let terminal = ((m.anchor - term.k) * term.w - b.anchor) + (w(term.w) - b.p) * du;
                let reset = term.k + amount * term.w;
                let d = (terminal - locked).to_f64() * term.w;
                let tv = if post == 0. || reset.hi <= 0. {
                    Wide::ZERO
                } else {
                    let otm = Terminal {
                        w: if d <= 0. { 1. } else { -1. },
                        k: reset,
                    };
                    price(otm, Wide::ZERO)
                };
                // Any negative obstacle is dominated by the guaranteed base.
                let v = (if (terminal - locked).hi > 0. {
                    terminal
                } else {
                    locked
                }) + tv;
                if v.hi > 0. { v } else { Wide::ZERO }
            } else {
                price(term, amount)
            };
            *pay = checked((cash * self.weight[i] * tilt).to_f64())?;
        }
        Ok(())
    }
}

struct Policy {
    base: TridiagOp1D,
    op: TridiagOp1D,
    rhs: Vec<f64>,
    original: Vec<f64>,
    c: Vec<f64>,
    stopping: Vec<bool>,
}
impl Policy {
    fn new(grid: &SinhGrid1D) -> Res<Self> {
        let n = grid.nodes.len();
        let mut base = TridiagOp1D::new(n);
        for i in 1..n - 1 {
            base.lower[i] = 0.5 * grid.second_minus[i];
            base.upper[i] = 0.5 * grid.second_plus[i];
            base.diag[i] = -base.lower[i] - base.upper[i];
            if !base.diag[i].is_finite() || base.lower[i] <= 0. || base.upper[i] <= 0. {
                return Err(PdeError::InvalidGrid);
            }
        }
        Ok(Self {
            op: base.clone(),
            base,
            rhs: vec![0.; n],
            original: vec![0.; n],
            c: vec![0.; n],
            stopping: vec![false; n],
        })
    }
    fn step(&mut self, values: &mut [f64], dv: f64, g: Option<&[f64]>, theta: f64) -> Res<()> {
        let n = values.len();
        self.original.copy_from_slice(values);
        // Rannacher at nonsmooth data; otherwise centred second-order time.
        for i in 1..n - 1 {
            self.original[i] += (1. - theta)
                * dv
                * (self.base.lower[i] * (values[i - 1] - values[i])
                    + self.base.upper[i] * (values[i + 1] - values[i]));
        }
        self.original[0] = 0.;
        self.original[n - 1] = 0.;
        let h = dv * theta;
        let Some(g) = g else {
            self.base
                .solve_implicit(&self.original, h, false, values, &mut self.c);
            return if values.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(bad())
            };
        };
        self.stopping.fill(false);
        for _ in 0..n.saturating_add(2).min(256) {
            self.rhs.copy_from_slice(&self.original);
            for (i, &stop) in self.stopping.iter().enumerate() {
                if stop {
                    self.op.lower[i] = 0.;
                    self.op.diag[i] = 0.;
                    self.op.upper[i] = 0.;
                    self.rhs[i] = g[i];
                } else {
                    self.op.lower[i] = self.base.lower[i];
                    self.op.diag[i] = self.base.diag[i];
                    self.op.upper[i] = self.base.upper[i];
                }
            }
            self.op
                .solve_implicit(&self.rhs, h, false, values, &mut self.c);
            let mut ok = true;
            for i in 0..n {
                let a = values[i];
                let lo = values[i.saturating_sub(1)];
                let hi = values[(i + 1).min(n - 1)];
                let scale = a
                    .abs()
                    .max(lo.abs())
                    .max(hi.abs())
                    .max(g[i].abs())
                    .max(self.original[i].abs());
                if !scale.is_finite() || !a.is_finite() {
                    return Err(bad());
                }
                if scale == 0. {
                    self.stopping[i] = false;
                    continue;
                }
                let rr = (a - self.original[i]) / scale
                    - h * (self.base.lower[i] * ((lo - a) / scale)
                        + self.base.upper[i] * ((hi - a) / scale));
                let gap = (a - g[i]) / scale;
                if !rr.is_finite() || !gap.is_finite() {
                    return Err(bad());
                }
                let round = 24.
                    * f64::EPSILON
                    * h
                    * (self.base.lower[i] * (lo.abs() / scale)
                        + self.base.upper[i] * (hi.abs() / scale)
                        - self.base.diag[i] * (a.abs() / scale));
                ok &= rr.min(gap).abs() <= 3e-12 + round + f64::from_bits(4) / scale;
                self.stopping[i] = gap < rr;
            }
            if ok {
                return Ok(());
            }
        }
        Err(PdeError::SolverFailed(
            "American shout obstacle policy did not converge",
        ))
    }
}

// On a cash-free, constant-carry-ratio window the signed (unfloored) lock
// reward is a(t) U−wK, a=w p+Black_w(1,p). Its coefficient decreases with
// remaining variance running off, so this affine contract locks at opening.
// Replacing its signed lock by the true nonnegative lock adds at most the
// opposite intrinsic, a submartingale dominated in expectation by its value
// at window close. Do not equate that cash bound with a Greek bound.
fn affine_window(book: &Escrow, ks: &[Knot], start: Date) -> Option<Jet> {
    use super::remote::{ETA, score_ok, small};
    let op = ks.iter().find(|k| k.date == start)?;
    // A terminal cum dividend cancels from the reset strike when its
    // reserve is unchanged throughout the window.
    if !(book.reserve(book.index(start, EquitySpotSide::Cum)) - w(book.terminal_cash)).is_zero()
        || book.terminal_cash > 0. && !(op.ex.p - w(1.)).is_zero()
        || ks.iter().filter(|k| k.date >= start).any(|k| k.carry != 0.)
    {
        return None;
    }
    let p = op.ex.p;
    let u = book.initial;
    let wsign = book.term.w;
    let k = book.term.k;
    let itm = (p * u - k) * wsign;
    if itm.hi <= 0. {
        return None;
    }
    let close = ks.last()?;
    let beta = Terminal { w: wsign, k: p }.value(w(1.), Wide::ZERO, op.remaining.sqrt());
    let j = Jet {
        p: (itm + u * beta).to_f64(),
        d: (p * wsign + w(beta)).to_f64(),
        g: 0.,
    };
    if k.hi <= 0. {
        return Some(j);
    }
    if op.pre == 0. {
        // Under share measure z=U0/U, E[z−1−ln(z)] = E[elapsed variance]/2
        // at bounded stops. With a=K/U0, the only upside to delaying the
        // signed lock, [−w(p−a z)]+, is ≤ a p/|p−a| · (z−1−ln z).
        // If variance decay costs strictly more, immediate lock is actually
        // optimal on an open neighbourhood (and gamma is exactly zero).
        let logp = scaled_ln(p).to_f64();
        let twice_decay = |v: f64| {
            if v == 0. {
                return if logp == 0. { f64::INFINITY } else { 0. };
            }
            let sd = v.sqrt();
            let d1 = -logp / sd + 0.5 * sd;
            (density(d1) / sd).to_f64()
        };
        // φ(d1)/√v has no interior minimum.
        if (k * p / itm).to_f64() * (1. + 16. * f64::EPSILON)
            < twice_decay(op.remaining).min(twice_decay(close.remaining))
        {
            return Some(j);
        }
        return None;
    }
    let s = op.pre.sqrt();
    let t = close.pre.sqrt();
    let cap = |shift: f64| {
        let d1 = (scaled_ln(p * u / k).to_f64() + shift) / t + 0.5 * t;
        let (amount, z) = if wsign > 0. {
            (k, t - d1)
        } else {
            (p * u * Wide::from_log_product(1., shift), d1)
        };
        amount * Wide::from_log_product(1., ql_math::normal_log_cdf(z))
    };
    let tilted = (cap(ETA * s) + cap(-ETA * s)) * (0.5 * (0.5 * ETA * ETA).exp());
    let v = j.read(book.df, book.f0.to_f64(), 0, 0).ok()?;
    let x = (u / book.f0).to_f64();
    let quoted = Jet {
        p: v.price,
        d: v.delta,
        g: 0.,
    };
    (x > 0.
        && small(cap(0.) * book.df, v.price, 1e-14)
        && score_ok(tilted * book.df, x, s, quoted, 1e-12))
    .then_some(j)
}

fn certified_zero_in_f64(
    o: &DatedEquityOption<'_>,
    book: &Escrow,
    knots: &[Knot],
    from: Date,
) -> bool {
    if !o.is_call && o.strike <= 0. {
        return true;
    }
    let total = book.total;
    let s = total.sqrt();
    if !total.is_finite() || total <= 0. || !s.is_finite() || s <= 0. {
        return false;
    }
    let h = (super::remote::ETA * s).min(1.);
    let (upper0, upper_tilt) = if o.is_call {
        if o.strike <= 0. || book.term.k.hi <= 0. {
            return false;
        }
        let mut p_max = Wide::ZERO;
        let mut k_min = book.term.k;
        let mut record = |p_hi: Wide, r: Wide| -> bool {
            if !p_hi.hi.is_finite() || p_hi.hi <= 0. {
                return false;
            }
            let k_eff = w(o.strike) / p_hi - r;
            if k_eff.hi <= 0. || !k_eff.hi.is_finite() {
                return false;
            }
            if (k_eff - k_min).hi < 0. {
                k_min = k_eff;
            }
            if (p_hi - p_max).hi > 0. {
                p_max = p_hi;
            }
            true
        };
        for k in knots {
            if let (Some(side), Some(q)) = (k.side, k.event)
                && !record(q.p, book.reserve(book.index(k.date, side)))
            {
                return false;
            }
        }
        for pair in knots.windows(2) {
            let a = pair[0];
            if a.date >= from && a.dv > 0. {
                let p0 = a.ex.p;
                let p1 = p0 * scaled_exp(w(a.carry));
                let p_hi = if (p1 - p0).hi > 0. { p1 } else { p0 };
                if !record(p_hi, book.reserve(book.index(a.date, EquitySpotSide::Ex))) {
                    return false;
                }
            }
        }
        k_min = k_min * (1. - 1e-12);
        if (k_min - book.initial).hi <= 0. {
            return false;
        }
        let b = scaled_ln(k_min / book.initial).to_f64();
        if !b.is_finite() || b <= 2. * h {
            return false;
        }
        let z0 = (-b + 0.5 * total) / s;
        let z_tilt = (-(b - h) + 0.5 * total) / s;
        if z0 >= 0. || z_tilt >= 0. {
            return false;
        }
        let scale = (p_max + w(1.)) * book.initial;
        let u0 = scale * Wide::from_log_product(2., ql_math::normal_log_cdf(z0));
        let ut = scale * Wide::from_log_product(2., h + ql_math::normal_log_cdf(z_tilt));
        (u0, ut)
    } else {
        let mut k_max = if book.term.k.hi > 0. {
            book.term.k
        } else {
            Wide::ZERO
        };
        let mut c_max = k_max;
        let mut record = |p_lo: Wide, r: Wide| -> bool {
            if !p_lo.hi.is_finite() || p_lo.hi <= 0. {
                return false;
            }
            let cash_cap = w(o.strike) - p_lo * r;
            if cash_cap.hi > 0. {
                let k_eff = cash_cap / p_lo;
                if (k_eff - k_max).hi > 0. {
                    k_max = k_eff;
                }
                if (cash_cap - c_max).hi > 0. {
                    c_max = cash_cap;
                }
            }
            true
        };
        for k in knots {
            if let (Some(side), Some(q)) = (k.side, k.event)
                && !record(q.p, book.reserve(book.index(k.date, side)))
            {
                return false;
            }
        }
        for pair in knots.windows(2) {
            let a = pair[0];
            if a.date >= from && a.dv > 0. {
                let p0 = a.ex.p;
                let p1 = p0 * scaled_exp(w(a.carry));
                let p_lo = if (p1 - p0).hi < 0. { p1 } else { p0 };
                if !record(p_lo, book.reserve(book.index(a.date, EquitySpotSide::Ex))) {
                    return false;
                }
            }
        }
        if c_max.hi <= 0. {
            return true;
        }
        k_max = k_max * (1. + 1e-12);
        c_max = c_max * (1. + 1e-12);
        if (book.initial - k_max).hi <= 0. {
            return false;
        }
        let b = scaled_ln(book.initial / k_max).to_f64();
        if !b.is_finite() || b <= 2. * h {
            return false;
        }
        let z0 = (-b + 0.5 * total) / s;
        let z_tilt = (-(b - h) + 0.5 * total) / s;
        if z0 >= 0. || z_tilt >= 0. {
            return false;
        }
        let u0 = c_max * Wide::from_log_product(2., ql_math::normal_log_cdf(z0));
        let ut = c_max * Wide::from_log_product(2., ql_math::normal_log_cdf(z_tilt));
        (u0, ut)
    };
    let df = w(book.df);
    let ratio = book.f0 / book.initial;
    let eh = (0.5 * h).exp();
    let scale_1 = 2. * eh * (11. / (6. * h) + 0.5);
    let c_half = 0.5 / h + 0.5;
    let scale_2 = 2. * eh * (64. / (9. * h * h) + 4. / (3. * h) + 2. * c_half * c_half + c_half);
    let price_bound = df * upper0;
    let delta_bound = df * upper_tilt * ratio * scale_1;
    let gamma_bound = df * upper_tilt * ratio * ratio * scale_2;
    let half_min_subnormal = w(f64::from_bits(1)) * 0.5;
    [price_bound, delta_bound, gamma_bound]
        .into_iter()
        .all(|x| x.hi.is_finite() && x.hi >= 0. && (x - half_min_subnormal).hi < 0.)
}

fn solve(
    m: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    book: &Escrow,
    from: Date,
    win: ShoutWindow,
    cfg: &HhwFdConfig,
) -> Res<HhwFdValue> {
    let knots = clock(m, o, book, from, win)?;
    let start = from.max(o.valuation);
    if m.variance.variance_increment(start, win.through)? == 0. {
        // Conditional on U at opening, every possible lock is deterministic
        // throughout the window. Between cash/curve knots, p(t)(U+C) is
        // monotonic and the post-lock variance is constant; endpoints plus
        // their legally reachable dividend sides therefore give its exact hull.
        return dated_rights(
            m,
            o,
            book,
            ShoutState::Available,
            knots.iter().filter_map(|k| k.side.map(|s| (k.date, s))),
            cfg,
        );
    }
    super::check_grid(cfg)?;
    if cfg.nt.max(knots.len()) > 250_000_000 / cfg.nx {
        return Err(PdeError::InvalidGrid);
    }
    // A put with nonpositive strike or residual strike with no positive lock,
    // or an ultra-deep-OTM book whose price, delta, and gamma bounds all round
    // to 0.0 in binary64, is provably zero.
    if certified_zero_in_f64(o, book, &knots, from) {
        return Jet {
            p: 0.,
            d: 0.,
            g: 0.,
        }
        .read(book.df, book.f0.to_f64(), 0, 0);
    }
    if let Some(j) = affine_window(book, &knots, start) {
        return j.read(book.df, book.f0.to_f64(), 0, 0);
    }
    let mesh = geometry(book, &knots)?;
    let (v, steps) = compute(o, book, &knots, &mesh, from, cfg)?;
    // Necessary lower bound, not an exercise policy substituted for the
    // numerical result. Unresolved cash tails fail rather than collapsing.
    if v.p < mesh.lower * (1. - 0.002) {
        return Err(PdeError::SolverFailed(
            "American shout below attainable cash; refine the mesh",
        ));
    }
    let slope = v.d * book.term.w;
    let x = book.initial.to_f64();
    if slope < -1e-6 * mesh.max_slope
        || slope > mesh.max_slope * (1. + 1e-5)
        || v.g.is_finite() && (w(v.g) * x * x + w(v.p) * 1e-6 + w(v.d.abs()) * x * 1e-6).hi < 0.
    {
        return Err(PdeError::SolverFailed(
            "American shout spatial risks unresolved; refine the mesh",
        ));
    }
    if mesh.beta != 0. && mesh.beta != mesh.sd
        || (mesh.sd < 1e-6 && v.p > 1e3 * mesh.sd * mesh.anchor.to_f64())
    {
        let coarse = HhwFdConfig {
            nx: (cfg.nx / 2) | 1,
            nt: cfg.nt.div_ceil(2),
            ..*cfg
        };
        if coarse.nx < 15 {
            return Err(PdeError::InvalidGrid);
        }
        let (q, _) = compute(o, book, &knots, &mesh, from, &coarse)?;
        let converged = |a: f64, b: f64, e: f64| a == b || (a - b).abs() <= e * a.abs();
        if !converged(v.p, q.p, 0.015)
            || !converged(v.d, q.d, 0.06)
            || !(v.g.is_nan() && q.g.is_nan() || converged(v.g, q.g, 0.12))
        {
            return Err(PdeError::SolverFailed(
                "remote American shout not resolved; refine space and time",
            ));
        }
    }
    v.read(book.df, book.f0.to_f64(), cfg.nx, steps)
}

fn compute(
    o: &DatedEquityOption<'_>,
    book: &Escrow,
    knots: &[Knot],
    mesh: &Mesh,
    from: Date,
    cfg: &HhwFdConfig,
) -> Res<(Jet, usize)> {
    let mut axis = Axis::new(mesh, book.term, cfg.nx, 2.)?;
    let mut policy = Policy::new(&axis.grid)?;
    let last = *knots.last().unwrap();
    let mut value = vec![0.; cfg.nx];
    let mut obs = value.clone();
    let close = last.event.ok_or(PdeError::InvalidParameters(
        "window closes before observed spot",
    ))?;
    axis.admit(last.pre, last.remaining.sqrt(), close, &mut value)?;
    axis.obstacle(last.pre, last.remaining.sqrt(), close, &mut value, true)?;
    let duration = (i64::from(last.date.days()) - i64::from(o.valuation.days())) as f64;
    let mut count = 0;
    for k in knots.windows(2).rev() {
        let (a, b) = (k[0], k[1]);
        let dv = a.dv;
        if dv > 0. {
            let time = (i64::from(b.date.days()) - i64::from(a.date.days())) as f64;
            let share = (dv / last.pre).max(time / duration);
            let steps = ((cfg.nt as f64) * share).ceil().max(1.) as usize;
            if steps > 1_000_001 {
                return Err(PdeError::InvalidGrid);
            }
            let dl = a.carry;
            for j in (0..steps).rev() {
                let f = j as f64 / steps as f64;
                let active = a.date >= from;
                if active {
                    let p = scaled_exp(w(dl * f));
                    let mark = Quote {
                        proportional: a.ex.proportional,
                        p: a.ex.p * p,
                        anchor: a.ex.anchor
                            + (a.ex.anchor + w(o.strike)) * scaled_exp_m1(w(dl * f)),
                    };
                    let post = dv.mul_add(1. - f, b.remaining).sqrt();
                    axis.admit(
                        dv.mul_add((j + 1) as f64 / steps as f64, a.pre),
                        post,
                        mark,
                        &mut value,
                    )?;
                    axis.obstacle(dv.mul_add(f, a.pre), post, mark, &mut obs, false)?;
                }
                let h = (dv / last.pre) / steps as f64;
                let theta = if steps - 1 - j < cfg.damping_steps {
                    1.
                } else {
                    0.5
                };
                policy.step(&mut value, h, active.then_some(&obs), theta)?;
                count += 1;
            }
        }
        // Each endpoint represents exactly its attainable side(s). A
        // positive-length interval adjoining a predictable jump includes
        // its corresponding one-sided limit in the stopping supremum.
        if let Some(q) = a.event {
            axis.admit(a.pre, a.remaining.sqrt(), q, &mut value)?;
            axis.obstacle(a.pre, a.remaining.sqrt(), q, &mut obs, false)?;
            for (p, g) in value.iter_mut().zip(&obs) {
                *p = p.max(*g);
            }
        }
    }
    let v = axis.read(&value)?;
    if let (Some(q), Some(side)) = (knots[0].event, knots[0].side) {
        let mut lock = Lock::default();
        let line = book.lock_line(o.strike, book.index(o.valuation, side), q.p);
        lock.offer(q.anchor * book.term.w, line);
        let immediate = book.term.observed(mesh.anchor, lock, book.total.sqrt());
        let exercised =
            ((cfg.nx - 1) / 2 - 1..=cfg.nx / 2 + 1).all(|i| obs[i] > 0. && value[i] == obs[i]);
        if exercised || immediate.p > v.p {
            return Ok((immediate, count));
        }
    }
    Ok((v, count))
}

// Discrete exercise uses the same normalized heat equation as continuous
// exercise. Between contractual dates there is no obstacle.
pub(super) fn bermudan_grid(
    initial: Wide,
    term: Terminal,
    market: &DatedEquityMarket,
    asof: Date,
    stages: &[Stage],
    cfg: &HhwFdConfig,
    bound: f64,
) -> Res<(Jet, usize, usize)> {
    let pre = stages.last().unwrap().pre;
    let sd = pre.sqrt();
    let mesh = Mesh {
        anchor: initial,
        sd,
        beta: if pre >= std::f64::consts::LN_2 && term.w > 0. {
            sd
        } else {
            0.
        },
        bound,
        lower: 0.,
        max_slope: 0.,
    };
    let mut axis = Axis::new(&mesh, term, cfg.nx, 0.35)?;
    let mut policy = Policy::new(&axis.grid)?;
    let mut values = vec![0.; cfg.nx];
    let mut obstacle = values.clone();
    let mut count = 0;
    for (j, stage) in stages.iter().enumerate().rev() {
        let post = stage.post.sqrt();
        let closing = j + 1 == stages.len();
        for &(_, line) in &stage.h.0 {
            if line.m.is_zero() && stage.h.0.len() > 1 {
                continue;
            }
            let q = Quote {
                p: line.m * term.w,
                anchor: line.at(initial) * term.w,
                proportional: (line.c * term.w + term.k).is_zero(),
            };
            axis.admit(stage.pre, post, q, &mut values)?;
            axis.obstacle(stage.pre, post, q, &mut obstacle, closing)?;
            for (p, g) in values.iter_mut().zip(&obstacle) {
                *p = p.max(*g);
            }
        }
        let to = if j == 0 { asof } else { stages[j - 1].date };
        let fraction = market.variance.variance_increment(to, stage.date)? / pre;
        if fraction > 0. {
            let n = (cfg.nt as f64 * fraction).ceil().max(1.) as usize;
            if n > 1_000_001 {
                return Err(PdeError::InvalidGrid);
            }
            for (hi, lo, damp) in build_aligned_time_steps(1., n, &[], cfg.damping_steps) {
                policy.step(
                    &mut values,
                    (hi - lo) * fraction,
                    None,
                    if damp { 1. } else { 0.5 },
                )?;
                count += 1;
            }
        }
    }
    Ok((axis.read(&values)?, cfg.nx, count))
}
