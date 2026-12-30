//! One irrevocable shout. The floor is observed on the quoted stock but paid
//! only at expiry: max(terminal intrinsic, locked intrinsic).
mod american;
pub use american::{ShoutWindow, price_windowed_equity_shout};
mod remote;
use crate::dated_equity_fd::{
    DatedEquityMarket, DatedEquityOption, EquityDividendModel, EquityExercise, EquitySpotSide,
};
use crate::{HhwFdConfig, HhwFdValue, PdeError};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::{
    gauss_kronrod_integrate_report_with_relative_tol, scaled_math::log_ratio as logratio,
};
use ql_time::Date;
use ql_vol::{black76_price_with_difference, black76_with_difference};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShoutState {
    /// Earlier opportunities were not taken.
    Available,
    /// Observed cash floor per share, even if zero. No rights remain.
    Locked(f64),
}

type Res<T> = Result<T, PdeError>;
fn bad() -> PdeError {
    PdeError::SolverFailed("unrepresentable shout value or grid")
}
fn checked(x: f64) -> Res<f64> {
    if x.is_finite() { Ok(x) } else { Err(bad()) }
}
fn w(x: f64) -> Wide {
    Wide::from_f64(x)
}

fn density(z: f64) -> Wide {
    Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * z * z)
}

#[derive(Clone, Copy)]
struct Line {
    m: Wide,
    c: Wide,
}
impl Line {
    fn at(self, x: Wide) -> Wide {
        self.c + x * self.m
    }
}
const ZERO: Line = Line {
    m: Wide::ZERO,
    c: Wide::ZERO,
};

/// Positive half-axis upper envelope of affine locks. Exact deterministic
/// propagation also uses this when pre- and post-decision variances vanish.
#[derive(Clone)]
struct Hull(Vec<(Wide, Line)>);
impl Hull {
    fn new(mut lines: Vec<Line>) -> Self {
        lines.push(ZERO);
        lines.sort_by(|x, y| {
            (x.m - y.m)
                .hi
                .partial_cmp(&0.)
                .unwrap()
                .then_with(|| (x.c - y.c).hi.partial_cmp(&0.).unwrap())
        });
        let mut h: Vec<(Wide, Line)> = Vec::new();
        for l in lines {
            let from = loop {
                let Some(&(lo, p)) = h.last() else {
                    break Wide::ZERO;
                };
                if !(p.m - l.m).is_zero() {
                    let k = (p.c - l.c) / (l.m - p.m);
                    if (k - lo).hi > 0. {
                        break k;
                    }
                }
                h.pop();
            };
            if from.to_f64().is_finite() {
                h.push((from, l));
            }
        }
        Self(h)
    }
    fn index(&self, x: Wide) -> usize {
        self.0
            .partition_point(|(l, _)| (*l - x).hi <= 0.)
            .saturating_sub(1)
    }
    fn slopes(&self, x: Wide) -> (f64, f64, f64) {
        let i = self.index(x);
        let (lo, l) = self.0[i];
        (
            l.at(x).to_f64(),
            if i > 0 && (x - lo).is_zero() {
                self.0[i - 1].1.m.to_f64()
            } else {
                l.m.to_f64()
            },
            l.m.to_f64(),
        )
    }
    fn expected(&self, x: Wide, sd: f64) -> Jet {
        let (p, dl, dr) = self.slopes(x);
        if sd == 0. {
            return Jet::kink(p, dl, dr);
        }
        let mut j = self.parts(x, sd);
        j.p += p;
        j
    }
    // Return only time value in p, but the derivatives of the whole envelope.
    fn parts(&self, x: Wide, sd: f64) -> Jet {
        // Forward intrinsic plus the time values of options on each convex kink.
        let mut v = 0.;
        let decreasing = self.0.last().unwrap().1.m.hi <= 0.;
        let mut d = if decreasing {
            self.0.last().unwrap().1.m.to_f64()
        } else {
            self.0[0].1.m.to_f64()
        };
        let mut g = 0.;
        for pair in self.0.windows(2) {
            let (k, l) = pair[1];
            let a = (l.m - pair[0].1.m).to_f64();
            let d1 = logratio_wide(x, k) / sd + sd * 0.5;
            let diff = (x - k).to_f64();
            v += black76_price_with_difference(x.to_f64(), k.to_f64(), diff, sd, 1., a, diff <= 0.);
            let z = if decreasing { -d1 } else { d1 };
            let dp = if z < -37. {
                (w(a) * Wide::from_log_product(1., ql_math::normal_log_cdf(z))).to_f64()
            } else {
                a * z.norm_cdf()
            };
            d += if decreasing { -dp } else { dp };
            g += (w(a) * density(d1) / sd / x).to_f64();
        }
        Jet { p: v, d, g }
    }
}
#[derive(Clone, Copy)]
struct Jet {
    p: f64,
    d: f64,
    g: f64,
}
impl Jet {
    fn kink(p: f64, dl: f64, dr: f64) -> Self {
        Self {
            p,
            d: dl * 0.5 + dr * 0.5,
            g: if dl == dr { 0. } else { f64::NAN },
        }
    }
    fn read(self, df: f64, forward: f64, n: usize, steps: usize) -> Res<HhwFdValue> {
        let price = checked((w(self.p) * df).to_f64())?;
        let delta = checked((w(self.d) * forward * df).to_f64())?;
        let gamma = if self.g.is_nan() {
            f64::NAN
        } else {
            checked((w(self.g) * forward * forward * df).to_f64())?
        };
        if price < 0. {
            return Err(bad());
        }
        Ok(HhwFdValue {
            price,
            delta,
            gamma,
            theta: None,
            grid_nodes: n,
            time_steps: steps,
        })
    }
}
// The two levels can round to the same binary64 number even when
// the gap is large compared to the remaining diffusion.
fn logratio_wide(a: Wide, b: Wide) -> f64 {
    let relative = ((a - b) / b).to_f64();
    if relative.abs() < 0.5 {
        relative.ln_1p()
    } else if a.to_f64().is_normal() && b.to_f64().is_normal() {
        logratio(a.to_f64(), b.to_f64())
    } else {
        ql_math::scaled_math::scaled_ln(a / b).to_f64()
    }
}
// Reserve a mantissa of headroom in exact binary units for the
// undiscounted stencil and quadrature amounts.
fn cash_unit(x: Wide) -> i64 {
    x.exp2
        .saturating_sub(i64::from(f64::MAX_EXP) - i64::from(f64::MANTISSA_DIGITS))
        .max(0)
}

// Keep the contractual lock and its affine intercept independently.
// Subtracting rounded stock and strike deltas would create curvature
// even on a proportional reset.
#[derive(Clone, Copy, Default)]
struct Lock {
    amount: Wide,
    intercept: Wide,
    left: f64,
    right: f64,
}

impl Lock {
    fn fixed(amount: Wide) -> Self {
        Self {
            amount,
            intercept: amount,
            ..Self::default()
        }
    }

    fn on_line(amount: Wide, line: Line) -> Self {
        let slope = line.m.to_f64();
        Self {
            amount,
            intercept: line.c,
            left: slope,
            right: slope,
        }
    }

    fn offer(&mut self, amount: Wide, line: Line) {
        let diff = (amount - self.amount).hi;
        if diff > 0. {
            *self = Self::on_line(amount, line);
        } else if diff == 0. {
            let slope = line.m.to_f64();
            self.left = self.left.min(slope);
            self.right = self.right.max(slope);
        }
    }
}

#[derive(Clone, Copy)]
struct Terminal {
    w: f64,
    k: Wide,
}
impl Terminal {
    fn scaled(self, unit: i64) -> Self {
        Self {
            k: self.k.scale_exp2(-unit),
            ..self
        }
    }
    fn intrinsic(self) -> Line {
        Line {
            m: w(self.w),
            c: -self.k * self.w,
        }
    }
    // A proportional reset has K*=pU even in the far put tail where the
    // entire lock rounds to K. Preserve the intercept independently.
    fn reset(self, u: Wide, line: Line) -> Wide {
        self.k + line.c * self.w + u * (line.m * self.w)
    }
    // U times the curvature of this smooth piece, before narrowing.
    fn scaled_gamma(self, c: Wide, kr: Wide, d1: f64, sd: f64) -> Wide {
        let ratio = (self.k + c * self.w) / kr;
        density(d1) * ratio * ratio / sd
    }
    fn cash(self, u: Wide, line: Line, sd: f64) -> Jet {
        self.claim::<true>(u, Lock::on_line(line.at(u), line), self.reset(u, line), sd)
    }
    fn observed(self, u: Wide, lock: Lock, sd: f64) -> Jet {
        self.claim::<true>(u, lock, self.k + lock.amount * self.w, sd)
    }
    fn value(self, u: Wide, lock: Wide, sd: f64) -> f64 {
        self.claim::<false>(u, Lock::fixed(lock), self.k + lock * self.w, sd)
            .p
    }
    fn claim<const GREEKS: bool>(self, u: Wide, lock: Lock, kr: Wide, sd: f64) -> Jet {
        let Lock {
            amount,
            intercept,
            left,
            right,
        } = lock;
        let gap = (u - kr) * self.w;
        let lock = amount.to_f64();
        if sd == 0. || kr.hi <= 0. {
            return if gap.hi > 0. {
                Jet {
                    p: ((u - self.k) * self.w).to_f64(),
                    d: self.w,
                    g: 0.,
                }
            } else if gap.hi < 0. {
                Jet::kink(lock, left, right)
            } else {
                Jet::kink(lock, left.min(self.w), right.max(self.w))
            };
        }
        let k = kr.to_f64();
        let diff = gap.to_f64() * self.w;
        let p = lock + black76_with_difference(u.to_f64(), k, diff, sd, 1., self.w > 0.);
        if !GREEKS {
            return Jet { p, d: 0., g: 0. };
        }
        let d1 = logratio_wide(u, kr) / sd + 0.5 * sd;
        let d2 = d1 - sd;
        let delta = |m| self.w * (self.w * d1).norm_cdf() + m * (-self.w * d2).norm_cdf();
        if left != right {
            return Jet::kink(p, delta(left), delta(right));
        }
        let g = (self.scaled_gamma(intercept, kr, d1, sd) / u).to_f64();
        Jet {
            p,
            d: delta(left),
            g,
        }
    }
    fn with_lock(self, u: Wide, h: &Hull, sd: f64) -> Jet {
        let i = h.index(u);
        let mut v = self.cash(u, h.0[i].1, sd);
        if i > 0 && (h.0[i].0 - u).is_zero() {
            let left = self.cash(u, h.0[i - 1].1, sd);
            if left.d != v.d {
                v = Jet::kink(v.p, left.d, v.d);
            }
        }
        v
    }
}
struct Decision {
    date: Date,
    pre: f64,
    post: f64,
    locks: Vec<Line>,
}

#[derive(Clone)]
struct Stage {
    date: Date,
    pre: f64,
    post: f64,
    h: Hull,
}
struct Escrow {
    cash: Vec<(Date, f64)>,
    amounts: Vec<(Date, Wide)>,
    initial: Wide,
    f0: Wide,
    df: f64,
    total: f64,
    terminal_cash: f64,
    term: Terminal,
}
fn forward(market: &DatedEquityMarket, start: Date, end: Date) -> Res<Wide> {
    let log = market.carry.log_discount_change(start, end)?
        - market.risk_free.log_discount_change(start, end)?;
    let v = ql_math::scaled_math::scaled_exp(w(log));
    if v.to_f64() > 0. && v.to_f64().is_finite() {
        Ok(v)
    } else {
        Err(bad())
    }
}
impl Escrow {
    fn resolve(
        market: &DatedEquityMarket,
        o: &DatedEquityOption<'_>,
        exercise: EquityExercise<'_>,
    ) -> Res<Self> {
        if o.model != EquityDividendModel::Escrowed {
            return Err(PdeError::InvalidParameters(
                "shout requires escrowed dividends",
            ));
        }
        let cash = DatedEquityOption {
            exercise,
            strike: if o.strike == 0. { 1. } else { o.strike },
            ..*o
        }
        .active_cash()?;
        let (a, t) = (o.valuation, o.maturity);
        let f0 = forward(market, a, t)?;
        let df = market.risk_free.relative_discount(a, t)?;
        let total = market.variance.variance_increment(a, t)?;
        // Reserve in terminal-forward units, with the same escrow carry as the
        // dated vanilla. Wide differences retain small strike and dividend gaps.
        let mut amounts = Vec::with_capacity(cash.len());
        let mut sum = Wide::ZERO;
        for &(d, c) in cash.iter().rev() {
            sum = sum + w(c) * forward(market, d, t)?;
            amounts.push((d, sum));
        }
        amounts.reverse();
        let initial = w(o.spot) * f0 - sum;
        let u0 = checked(initial.to_f64())?;
        if u0 <= 0. {
            return Err(PdeError::InvalidParameters("nonpositive escrowed spot"));
        }
        let terminal_cash = if o.maturity_cash == EquitySpotSide::Cum {
            cash.last().filter(|(d, _)| *d == t).map_or(0., |c| c.1)
        } else {
            0.
        };
        let term = Terminal {
            w: if o.is_call { 1. } else { -1. },
            k: w(o.strike) - w(terminal_cash),
        };
        Ok(Self {
            cash,
            amounts,
            initial,
            f0,
            df,
            total,
            terminal_cash,
            term,
        })
    }
    fn index(&self, d: Date, side: EquitySpotSide) -> usize {
        self.amounts
            .partition_point(|(s, _)| *s < d || *s == d && side == EquitySpotSide::Ex)
    }
    fn lock_line(&self, strike: f64, i: usize, cost: Wide) -> Line {
        Line {
            m: cost * self.term.w,
            c: (self.reserve(i) * cost - w(strike)) * self.term.w,
        }
    }
    fn reserve(&self, i: usize) -> Wide {
        self.amounts.get(i).map_or(Wide::ZERO, |row| row.1)
    }
}

/// Price the issued terminal cash floor with one available shout right (European,
/// discrete Bermudan, or continuous American from `from` through `maturity`) or
/// a recorded lock. For Bermudan schedules `decision_side` applies at scheduled
/// dates; for continuous American exercise it specifies the opening and closing
/// dividend sides of `[from, maturity]` (interior dividends admit both one-sided
/// limits). A cum right today has expired at an ex-dividend snapshot; a material
/// ex-side right after cum terminal settlement is invalid. Only the escrowed
/// stock model is supported. Theta is not reported. At a deterministic kink
/// delta averages the sides and gamma is NaN. Remote Bermudan cash uses
/// conditional Gaussian transitions. If convex price/spot-risk envelopes cannot
/// resolve it on the requested mesh, refine `nx`; no zero boundary or
/// best-single-right substitute is returned.
pub fn price_dated_equity_shout(
    market: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    state: ShoutState,
    decision_side: EquitySpotSide,
    cfg: &HhwFdConfig,
) -> Res<HhwFdValue> {
    let exercise = if matches!(state, ShoutState::Locked(_)) {
        EquityExercise::European
    } else {
        o.exercise
    };
    let dates = match exercise {
        EquityExercise::European => &[][..],
        EquityExercise::Bermudan(ds) => ds,
        EquityExercise::American { .. } => {
            return price_windowed_equity_shout(
                market,
                o,
                state,
                ShoutWindow {
                    through: o.maturity,
                    opening_side: decision_side,
                    closing_side: decision_side,
                },
                cfg,
            );
        }
    };
    let book = Escrow::resolve(market, o, exercise)?;
    dated_rights(
        market,
        o,
        &book,
        state,
        dates.iter().copied().map(|d| (d, decision_side)),
        cfg,
    )
}

fn dated_rights(
    market: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    book: &Escrow,
    state: ShoutState,
    dates: impl Iterator<Item = (Date, EquitySpotSide)>,
    cfg: &HhwFdConfig,
) -> Res<HhwFdValue> {
    let (a, t) = (o.valuation, o.maturity);
    let Escrow {
        cash,
        initial,
        f0,
        df,
        total,
        term,
        terminal_cash,
        ..
    } = book;
    let (initial, f0, df, total, term, terminal_cash) =
        (*initial, *f0, *df, *total, *term, *terminal_cash);
    let quote = |u: Jet| u.read(df, f0.to_f64(), 0, 0);
    if let ShoutState::Locked(l) = state {
        if !l.is_finite() || l < 0. || !o.is_call && l > o.strike {
            return Err(PdeError::InvalidParameters("invalid recorded shout lock"));
        }
        return quote(term.observed(initial, Lock::fixed(w(l)), total.sqrt()));
    }
    let ex_snapshot = crate::dated_equity_fd::ex_dividend_snapshot(o);
    let mut groups: Vec<Decision> = Vec::new();
    let mut floor = Lock::default();
    let mut known = false;
    let (mut paid, mut paid_n) = (Wide::ZERO, 0);
    for (d, decision_side) in dates
        .filter(|(d, side)| *d >= a && !(ex_snapshot && *d == a && *side == EquitySpotSide::Cum))
    {
        if d == t && terminal_cash > 0. && decision_side == EquitySpotSide::Ex {
            if o.is_call {
                continue;
            } // ex-call intrinsic cannot exceed cum-call settlement
            return Err(PdeError::InvalidParameters(
                "shout right after cum settlement",
            ));
        }
        let cost = w(1.) / forward(market, d, t)?;
        let j = book.index(d, decision_side);
        let l = book.lock_line(o.strike, j, cost);
        if !l.m.to_f64().is_finite() || !l.c.to_f64().is_finite() {
            return Err(bad());
        }
        let post = market.variance.variance_increment(d, t)?;
        if post == 0. && (cost - w(1.)).is_zero() && (l.c - term.intrinsic().c).hi <= 0. {
            continue;
        }
        let pre = market.variance.variance_increment(a, d)?;
        if pre == 0. {
            // No random shock has arrived. Read the actual quote (not the sum
            // of two rounded residuals); preserve a true ATM exercise kink.
            while paid_n < j {
                let (ex, c) = cash[paid_n];
                paid = paid + w(c) * forward(market, ex, t)?;
                paid_n += 1;
            }
            let diff = if d == a {
                w(o.spot) - w(if j > 0 { cash[0].1 } else { 0. }) - w(o.strike)
            } else {
                w(o.spot) * forward(market, a, d)? - paid * cost - w(o.strike)
            };
            floor.offer(diff * term.w, l);
            known = true;
            continue;
        }
        if let Some(prev) = groups.last_mut()
            && market.variance.variance_increment(prev.date, d)? == 0.
        {
            prev.locks.push(l);
            continue;
        }
        groups.push(Decision {
            date: d,
            pre,
            post,
            locks: vec![l],
        });
    }
    let now = term.observed(initial, floor, total.sqrt());
    if groups.is_empty() || (!o.is_call && o.strike == 0.) {
        return quote(now);
    }
    let mut last = groups.pop().unwrap();
    // At the last available date locking is always at least as good as no lock.
    if last.post == 0. {
        last.locks.push(term.intrinsic());
    }
    let hull = Hull::new(last.locks);
    let (cont, n, steps) = if groups.is_empty() {
        (
            single(initial, term, &hull, last.pre.sqrt(), last.post.sqrt())?,
            0,
            0,
        )
    } else {
        let mut stages: Vec<_> = groups
            .into_iter()
            .map(|g| Stage {
                date: g.date,
                pre: g.pre,
                post: g.post,
                h: Hull::new(g.locks),
            })
            .collect();
        stages.push(Stage {
            date: last.date,
            pre: last.pre,
            post: last.post,
            h: hull,
        });
        bermudan(initial, market, a, term, stages, cfg)?
    };
    (if known { choose(now, cont) } else { cont }).read(df, f0.to_f64(), n, steps)
}

// Condition on the single decision normal. Cash and both spatial Greeks are
// integrated on the smooth pieces. The kink contributes its jump in slope to
// gamma; differentiating only the winning branch would omit that mass.
fn single(initial: Wide, term: Terminal, h: &Hull, pre: f64, post: f64) -> Res<Jet> {
    if post == 0. {
        return Ok(h.expected(initial, pre));
    }
    let z_at = |x: Wide| logratio_wide(x, initial) / pre + 0.5 * pre;
    // A unit density can vanish before the cash it weights. At |z|=56
    // even a finite binary64 cash amount times the remaining mass rounds
    // to zero. The first- and second-order measures have shifted centres.
    let (lo, hi) = (-56., 56. + 2. * pre);
    if !hi.is_finite() || hi > 300. {
        return Err(bad());
    }
    // A very small post-lock variance concentrates conditional gamma
    // at a narrow transition. Differentiate the first normal density
    // there, centring delta at Z=pre so both tails are nonnegative.
    let score = (post < 0.01 * pre).then(|| {
        let x = initial * ql_math::scaled_math::scaled_exp(w(0.5 * pre * pre));
        term.cash(x, h.0[h.index(x)].1, post).d
    });
    let mut breaks = vec![lo, pre, hi];
    let panels = ((hi - lo) / 2.).ceil() as usize;
    for i in 1..panels {
        breaks.push(lo + (hi - lo) * (i as f64 / panels as f64));
    }
    let mut result = [0.; 3];
    let european = term.observed(initial, Lock::default(), pre.hypot(post));
    let lock = h.expected(initial, pre);
    let scale = [
        european.p.max(lock.p),
        european.d.abs().max(lock.d.abs()),
        european.g.max(lock.g),
    ];
    for (i, &(k, l)) in h.0.iter().enumerate() {
        if k.hi > 0. {
            let z = z_at(k);
            if lo < z && z < hi {
                breaks.push(z);
                if score.is_none() {
                    let jump = term.cash(k, l, post).d - term.cash(k, h.0[i - 1].1, post).d;
                    result[2] += (w(jump) * k * density(z) / pre / initial / initial).to_f64();
                }
            }
        }
        // Resolve even a narrow remaining Black transition about U/K*(U)=1.
        for n in [-10., -3., 0., 3., 10.] {
            let e = ql_math::scaled_math::scaled_exp(w(n * post));
            let x = (term.k + l.c * term.w) * e / (w(1.) - e * term.w * l.m);
            if x.hi > 0. && x.to_f64().is_finite() {
                let z = z_at(x);
                if lo < z && z < hi {
                    breaks.push(z);
                }
            }
        }
    }
    breaks.sort_unstable_by(f64::total_cmp);
    breaks.dedup();
    for span in breaks.windows(2) {
        let (a, b) = (span[0], span[1]);
        let at = |z: f64| {
            let change = pre * (z - 0.5 * pre);
            if change.abs() < 1e-5 {
                initial + initial * ql_math::scaled_math::scaled_exp_m1(w(change))
            } else {
                initial * Wide::from_log_product(1., change)
            }
        };
        let mid = 0.5 * (a + b);
        let i = h.0.partition_point(|(k, _)| k.is_zero() || z_at(*k) <= mid);
        let line = h.0[i - 1].1;
        for (i, sum) in result.iter_mut().enumerate() {
            let integrand = |z| {
                let x = at(z);
                if i == 2 && score.is_none() {
                    let kr = term.reset(x, line);
                    if kr.hi <= 0. {
                        return 0.;
                    }
                    let d1 = logratio_wide(x, kr) / post + 0.5 * post;
                    // x / initial shifts the normal by pre. Multiplying
                    // before rounding avoids erasing either tail gamma.
                    let g = term.scaled_gamma(line.c, kr, d1, post);
                    return (density(z - pre) * g / initial).to_f64();
                }
                let unit = cash_unit(x).max(cash_unit(line.at(x)));
                let shifted = Line {
                    c: line.c.scale_exp2(-unit),
                    ..line
                };
                let j = term.scaled(unit).cash(x.scale_exp2(-unit), shifted, post);
                match i {
                    0 => (density(z).scale_exp2(unit) * j.p).to_f64(),
                    1 => (density(z - pre) * j.d).to_f64(),
                    _ => (density(z - pre) * (z - pre) * (j.d - score.unwrap()) / pre / initial)
                        .to_f64(),
                }
            };
            let tol = (2e-14 * scale[i]).max(f64::from_bits(32));
            *sum += gauss_kronrod_integrate_report_with_relative_tol(
                integrand, a, b, tol, 1e-12, 30000,
            )
            .map_err(|_| PdeError::SolverFailed("single shout integration"))?
            .value;
        }
    }
    Ok(Jet {
        p: result[0],
        d: result[1],
        g: result[2],
    })
}

fn choose(a: Jet, b: Jet) -> Jet {
    if a.p > b.p {
        a
    } else if b.p > a.p {
        b
    } else if a.d != b.d {
        Jet::kink(a.p, a.d, b.d)
    } else {
        a
    }
}

fn bermudan(
    initial: Wide,
    m: &DatedEquityMarket,
    asof: Date,
    term: Terminal,
    stages: Vec<Stage>,
    cfg: &HhwFdConfig,
) -> Res<(Jet, usize, usize)> {
    check_grid(cfg)?;
    let u0 = initial.to_f64();
    // In U=X·Dq(t,T)/Dr(t,T), forward growth and discount disappear. The
    // exercise-free intervals therefore depend only on elapsed variance.
    let last = stages.last().unwrap();
    let pre = last.pre;
    let total = pre + last.post;
    let anchors = remote::landmarks(
        term,
        stages.iter().flat_map(|g| g.h.0.iter().map(|(_, l)| *l)),
        u0,
    );
    let extent = anchors
        .iter()
        .map(|k| logratio(*k, u0).abs())
        .fold(0., f64::max);
    let vol = pre.sqrt();

    let vanilla = term.value(initial, Wide::ZERO, total.sqrt());
    let attainable = stages
        .iter()
        .map(|g| g.h.expected(initial, g.pre.sqrt()).p)
        .fold(vanilla, f64::max);
    let mut mmax = 0.0_f64;
    let mut cmax = 0.0_f64;
    for (_, l) in stages.iter().flat_map(|g| &g.h.0) {
        mmax = mmax.max(l.m.to_f64().abs());
        cmax = cmax.max(l.c.to_f64().abs());
    }
    // A continuation is bounded by (1+mmax)U+cmax+|K−reserve_T|.
    // Before the last decision U is a lognormal martingale in variance time.
    // Pad the standardized Brownian axis on both cash and share
    // measures. The interior still has finite-difference error.
    let gross = w(u0) * (w(1.) + w(mmax)) + w(cmax) + w(term.k.to_f64().abs());
    let distance = (8. + 0.1 / vol - 0.5 * vol).max(7.5);
    let exit_cash = gross * Wide::from_log_product(4., ql_math::normal_log_cdf(-distance));
    if attainable <= 0.
        || (exit_cash - w(attainable) * 1e-8).hi > 0.
        || (extent > 3.5 * vol + 0.4 && (w(attainable) - gross * 0.001).hi < 0.)
    {
        return remote::solve(initial, term, m, stages, total, anchors, cfg.nx);
    }
    let bound = tail_pad(gross, w(attainable), 1e-8)? + vol;
    american::bermudan_grid(initial, term, m, asof, &stages, cfg, bound)
}

fn tail_pad(gross: Wide, lower: Wide, tolerance: f64) -> Res<f64> {
    let mut pad = 7.5;
    while (gross * Wide::from_log_product(4., ql_math::normal_log_cdf(-pad)) / lower).to_f64()
        > tolerance
    {
        pad += 1.;
        if pad > 90. {
            return Err(bad());
        }
    }
    Ok(pad)
}

fn check_grid(cfg: &HhwFdConfig) -> Res<()> {
    if !(15..=1_000_000).contains(&cfg.nx) || !(2..=1_000_000).contains(&cfg.nt) {
        return Err(PdeError::InvalidGrid);
    }
    Ok(())
}
