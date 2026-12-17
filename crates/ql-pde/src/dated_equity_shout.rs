//! One irrevocable shout. The floor is observed on the quoted stock but paid
//! only at expiry: max(terminal intrinsic, locked intrinsic).
mod american;
pub use american::{ShoutWindow, price_windowed_equity_shout};
mod remote;
use crate::dated_equity_fd::{
    DatedEquityMarket, DatedEquityOption, EquityDividendModel, EquityExercise, EquitySpotSide,
};
use crate::fd_models_ext::{
    Fd1dScheme, black_log_operator, build_aligned_time_steps, lagrange_1d_jet, rollback_1d_tridiag,
};
use crate::{HhwFdConfig, HhwFdValue, PdeError, SinhGrid1D};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::gauss_kronrod_integrate;
use ql_time::Date;
use ql_vol::black76_with_difference;
use remote::time_value;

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
#[derive(Clone, Copy)]
struct Line {
    m: f64,
    c: Wide,
}
impl Line {
    fn at(self, x: f64) -> f64 {
        (self.c + w(x) * self.m).to_f64()
    }
}
const ZERO: Line = Line {
    m: 0.,
    c: Wide::ZERO,
};

/// Positive half-axis upper envelope of affine locks. Exact deterministic
/// propagation also uses this when pre- and post-decision variances vanish.
#[derive(Clone)]
struct Hull(Vec<(f64, Line)>);
impl Hull {
    fn new(mut lines: Vec<Line>) -> Self {
        lines.push(ZERO);
        lines.sort_by(|x, y| {
            x.m.partial_cmp(&y.m)
                .unwrap()
                .then_with(|| (x.c - y.c).hi.partial_cmp(&0.).unwrap())
        });
        let mut h: Vec<(f64, Line)> = Vec::new();
        for l in lines {
            let from = loop {
                let Some(&(lo, p)) = h.last() else {
                    break 0.;
                };
                if p.m != l.m {
                    let k = ((p.c - l.c) / (w(l.m) - w(p.m))).to_f64();
                    if k > lo {
                        break k;
                    }
                }
                h.pop();
            };
            if from.is_finite() {
                h.push((from, l));
            }
        }
        Self(h)
    }
    fn index(&self, x: f64) -> usize {
        self.0.partition_point(|(l, _)| *l <= x).saturating_sub(1)
    }
    fn slopes(&self, x: f64) -> (f64, f64, f64) {
        let i = self.index(x);
        let (lo, l) = self.0[i];
        (
            l.at(x),
            if i > 0 && x == lo {
                self.0[i - 1].1.m
            } else {
                l.m
            },
            l.m,
        )
    }
    fn expected(&self, x: f64, sd: f64) -> Jet {
        let (p, dl, dr) = self.slopes(x);
        if sd == 0. {
            return Jet::kink(p, dl, dr);
        }
        let mut j = self.parts(x, sd);
        j.p += p;
        j
    }
    // Return only time value in p, but the derivatives of the whole envelope.
    fn parts(&self, x: f64, sd: f64) -> Jet {
        // Forward intrinsic plus the time values of options on each convex kink.
        let mut v = 0.;
        let decreasing = self.0.last().unwrap().1.m <= 0.;
        let mut d = if decreasing {
            self.0.last().unwrap().1.m
        } else {
            self.0[0].1.m
        };
        let mut g = 0.;
        for pair in self.0.windows(2) {
            let (k, l) = pair[1];
            let a = l.m - pair[0].1.m;
            let d1 = logratio(x, k) / sd + sd * 0.5;
            v += time_value(x, k, sd, d1, a);
            let z = if decreasing { -d1 } else { d1 };
            let dp = if z < -37. {
                (w(a) * Wide::from_log_product(1., ql_math::normal_log_cdf(z))).to_f64()
            } else {
                a * z.norm_cdf()
            };
            d += if decreasing { -dp } else { dp };
            g += (w(a) * Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * d1 * d1)
                / sd
                / x)
                .to_f64();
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
fn logratio(a: f64, b: f64) -> f64 {
    if (a - b).abs() < 0.5 * b {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}

#[derive(Clone, Copy)]
struct Terminal {
    w: f64,
    k: Wide,
}
impl Terminal {
    fn intrinsic(self) -> Line {
        Line {
            m: self.w,
            c: -self.k * self.w,
        }
    }
    // Discount-free cash, first and second derivatives in terminal-forward equity.
    fn cash(self, u: f64, line: Line, sd: f64) -> Jet {
        self.observed(w(u), line.c + w(u) * line.m, line.m, line.m, sd)
    }
    fn observed(self, u: Wide, l: Wide, left: f64, right: f64, sd: f64) -> Jet {
        self.claim::<true>(u, l, left, right, sd)
    }
    fn value(self, u: Wide, lock: Wide, sd: f64) -> f64 {
        self.claim::<false>(u, lock, 0., 0., sd).p
    }
    fn claim<const GREEKS: bool>(self, u: Wide, l: Wide, left: f64, right: f64, sd: f64) -> Jet {
        let kr = self.k + l * self.w;
        let gap = (u - kr) * self.w;
        let lock = l.to_f64();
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
        let d1 = if diff.abs() < k * 0.5 {
            (diff / k).ln_1p() / sd + sd * 0.5
        } else {
            logratio(u.to_f64(), k) / sd + sd * 0.5
        };
        let d2 = d1 - sd;
        let p = lock
            + if d1 < -8. || d2 > 8. {
                (self.w * diff).max(0.) + time_value(u.to_f64(), k, sd, d1, 1.)
            } else {
                black76_with_difference(u.to_f64(), k, diff, sd, 1., self.w > 0.)
            };
        if !GREEKS {
            return Jet { p, d: 0., g: 0. };
        }
        let delta = |m| self.w * (self.w * d1).norm_cdf() + m * (-self.w * d2).norm_cdf();
        if left != right {
            return Jet::kink(p, delta(left), delta(right));
        }
        let ratio = (kr - u * (self.w * left)) / kr;
        let pdf = Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * d1 * d1);
        let g = (pdf * ratio * ratio / sd / u).to_f64();
        Jet {
            p,
            d: delta(left),
            g,
        }
    }
    fn with_lock(self, u: f64, h: &Hull, sd: f64) -> Jet {
        let i = h.index(u);
        let mut v = self.cash(u, h.0[i].1, sd);
        if i > 0 && h.0[i].0 == u {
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
    if o.model != EquityDividendModel::Escrowed {
        return Err(PdeError::InvalidParameters(
            "shout requires escrowed dividends",
        ));
    }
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
    let u0 = initial.to_f64();
    let quote = |u: Jet| u.read(df, f0.to_f64(), 0, 0);
    if let ShoutState::Locked(l) = state {
        if !l.is_finite() || l < 0. || !o.is_call && l > o.strike {
            return Err(PdeError::InvalidParameters("invalid recorded shout lock"));
        }
        return quote(term.observed(initial, w(l), 0., 0., total.sqrt()));
    }
    let ex_snapshot =
        o.today == EquitySpotSide::Ex && o.dividends.iter().any(|&(d, c)| d == a && c > 0.);
    let mut groups: Vec<Decision> = Vec::new();
    let (mut floor, mut left, mut right) = (Wide::ZERO, 0.0_f64, 0.0_f64);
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
        let reserve = book.reserve(j) * cost;
        let l = Line {
            m: term.w * cost.to_f64(),
            c: (reserve - w(o.strike)) * term.w,
        };
        if !l.m.is_finite() || !l.c.to_f64().is_finite() {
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
            let amount = diff * term.w;
            let diff = (amount - floor).hi;
            if diff > 0. {
                floor = amount;
                left = l.m;
                right = l.m;
            } else if diff == 0. {
                left = left.min(l.m);
                right = right.max(l.m);
            }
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
    let now = term.observed(initial, floor, left, right, total.sqrt());
    if groups.is_empty() {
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
            if last.post == 0. {
                hull.expected(u0, last.pre.sqrt())
            } else {
                single(initial, term, &hull, last.pre.sqrt(), last.post.sqrt())?
            },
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
        bermudan(u0, market, a, term, stages, cfg)?
    };
    (if known { choose(now, cont) } else { cont }).read(df, f0.to_f64(), n, steps)
}

// Condition on the single decision normal. Cash and both spatial Greeks are
// integrated on the smooth pieces. The kink contributes its jump in slope to
// gamma; differentiating only the winning branch would omit that mass.
fn single(initial: Wide, term: Terminal, h: &Hull, pre: f64, post: f64) -> Res<Jet> {
    let u = initial.to_f64();
    let z_at = |x: Wide| {
        let d = ((x - initial) / initial).to_f64();
        (if d.abs() < 0.5 {
            d.ln_1p()
        } else {
            logratio(x.to_f64(), u)
        }) / pre
            + 0.5 * pre
    };
    let (lo, hi) = (-40., 40. + 2. * pre);
    if !hi.is_finite() || hi > 300. {
        return Err(bad());
    }
    let mut breaks = vec![lo, hi];
    let panels = ((hi - lo) / 2.).ceil() as usize;
    for i in 1..panels {
        breaks.push(lo + (hi - lo) * (i as f64 / panels as f64));
    }
    let mut result = [0.; 3];
    for (i, &(k, l)) in h.0.iter().enumerate() {
        if k > 0. {
            let z = z_at(w(k));
            if lo < z && z < hi {
                breaks.push(z);
                let jump = term.cash(k, l, post).d - term.cash(k, h.0[i - 1].1, post).d;
                result[2] += (w(jump) * k * z.norm_pdf() / pre / u / u).to_f64();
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
                initial * change.exp()
            }
        };
        let mid = 0.5 * (a + b);
        let i = h.0.partition_point(|(k, _)| *k == 0. || z_at(w(*k)) <= mid);
        let line = h.0[i - 1].1;
        for (i, sum) in result.iter_mut().enumerate() {
            let scale = match i {
                0 => u.max(term.k.to_f64().abs()),
                1 => 1.,
                _ => 1. / u / pre,
            };
            let integrand = |z| {
                let x = at(z);
                let j = term.observed(x, line.c + x * line.m, line.m, line.m, post);
                match i {
                    0 => j.p * z.norm_pdf(),
                    1 => j.d * (z - pre).norm_pdf(),
                    _ => (w(j.g)
                        * Wide::from_log_product(
                            1. / std::f64::consts::TAU.sqrt(),
                            pre * pre - 0.5 * (z - 2. * pre).powi(2),
                        ))
                    .to_f64(),
                }
            };
            let tol = (2e-13 * (scale + integrand(mid).abs() * (b - a))).max(f64::MIN_POSITIVE);
            *sum += gauss_kronrod_integrate(integrand, a, b, tol, 30000)
                .map_err(|_| PdeError::SolverFailed("single shout integration"))?;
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
    u0: f64,
    m: &DatedEquityMarket,
    asof: Date,
    term: Terminal,
    mut stages: Vec<Stage>,
    cfg: &HhwFdConfig,
) -> Res<(Jet, usize, usize)> {
    if cfg.nx < 15 || cfg.nt < 2 || cfg.nx > 1_000_000 || cfg.nt > 1_000_000 {
        return Err(PdeError::InvalidGrid);
    }
    // In U=X·Dq(t,T)/Dr(t,T), forward growth and discount disappear. The
    // operator (V_xx−V_x)/2 acts in log U on variance time only. Consequently
    // funding/carry/variance knots between rights need no fake exercise event.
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
    let width = (8. * vol + 0.1).max(0.5 * pre + 7.5 * vol);
    let vanilla = Hull::new(vec![term.intrinsic()])
        .expected(u0, total.sqrt())
        .p;
    let attainable = stages
        .iter()
        .map(|g| g.h.expected(u0, g.pre.sqrt()).p)
        .fold(vanilla, f64::max);
    let mut mmax = 0.0_f64;
    let mut cmax = 0.0_f64;
    for (_, l) in stages.iter().flat_map(|g| &g.h.0) {
        mmax = mmax.max(l.m.abs());
        cmax = cmax.max(l.c.to_f64().abs());
    }
    // A continuation is bounded by (1+mmax)U+cmax+|K−reserve_T|.
    // Before the last decision U is a lognormal martingale in variance time.
    // Reflection bounds exit from ±width by 4 Φ((v/2−width)/√v), under
    // either cash or share measure. A tiny probability need not mean tiny
    // cash. This checks boundary relevance, not the interior FD error.
    let gross = w(u0) * (w(1.) + w(mmax)) + w(cmax) + w(term.k.to_f64().abs());
    let exit_cash =
        gross * Wide::from_log_product(4., ql_math::normal_log_cdf((0.5 * pre - width) / vol));
    let remote = (exit_cash - w(attainable) * 1e-8).hi > 0.
        || (extent > 3.5 * vol + 0.4 && (w(attainable) - gross * 0.001).hi < 0.);
    if remote {
        return remote::solve(u0, term, m, stages, total, anchors, cfg.nx);
    }
    let Stage {
        date: last,
        post,
        h: hull,
        ..
    } = stages.pop().unwrap();
    let grid = SinhGrid1D::new(cfg.nx, -width, width, 0., 0.35 * pre.sqrt());
    let nodes: Vec<_> = grid.nodes.iter().map(|x| u0 * x.exp()).collect();
    if nodes.iter().any(|x| !x.is_finite() || *x <= 0.) || nodes.windows(2).any(|x| x[0] >= x[1]) {
        return Err(PdeError::InvalidGrid);
    }
    let op = black_log_operator(&grid, &nodes, 0., 0., 0.5);
    let scheme = Fd1dScheme::CrankNicolsonRannacher {
        rannacher_steps: cfg.damping_steps,
    };
    let mut cash: Vec<_> = nodes
        .iter()
        .map(|&u| {
            if post == 0. {
                hull.slopes(u).0
            } else {
                term.with_lock(u, &hull, post.sqrt()).p
            }
        })
        .collect();
    let mut from = last;
    let mut count = 0;
    for g in stages
        .into_iter()
        .rev()
        .map(Some)
        .chain(std::iter::once(None))
    {
        let to = g.as_ref().map_or(asof, |g| g.date);
        let variance = m.variance.variance_increment(to, from)?;
        if variance > 0. {
            let n = ((cfg.nt as f64) * variance / pre).ceil().max(1.) as usize;
            if n > 1_000_001 {
                return Err(PdeError::InvalidGrid);
            }
            let mut steps = build_aligned_time_steps(1., n, &[], cfg.damping_steps);
            for (a, b, _) in &mut steps {
                *a *= variance;
                *b *= variance;
            }
            rollback_1d_tridiag(&mut cash, &op, &steps, variance, scheme, None, |_, _| {})?;
            count += steps.len();
        }
        if let Some(g) = g {
            let h = g.h;
            let sd = g.post.sqrt();
            for (v, &u) in cash.iter_mut().zip(&nodes) {
                *v = v.max(term.with_lock(u, &h, sd).p);
            }
        }
        from = to;
    }
    let (p, d, g) = lagrange_1d_jet(&grid.nodes, &cash, 0.);
    let j = Jet {
        p,
        d: d / u0,
        g: (g - d) / u0 / u0,
    };
    Ok((j, cfg.nx, count))
}
