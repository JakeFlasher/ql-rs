//! Finite-strike call bounds, including integrability and support endpoints.
use super::{E, Pair, R, W, YoyForwardBand, YoyRateSupport, cmp, w};
use std::cmp::Ordering;
#[derive(Clone, Copy)]
pub(super) struct Line {
    a: W,
    b: W,
}
impl Line {
    fn c(b: W) -> Self {
        Self { a: W::ZERO, b }
    }
    fn f() -> Self {
        Self {
            a: w(1.),
            b: W::ZERO,
        }
    }
    fn at(self, x: W) -> W {
        self.a * x + self.b
    }
    fn sub(self, b: Self) -> Self {
        Self {
            a: self.a - b.a,
            b: self.b - b.b,
        }
    }
    fn add(self, b: Self) -> Self {
        Self {
            a: self.a + b.a,
            b: self.b + b.b,
        }
    }
    fn mul(self, v: W) -> Self {
        Self {
            a: self.a * v,
            b: self.b * v,
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct End {
    pub(super) v: W,
    pub(super) closed: bool,
}
#[derive(Clone, Copy)]
pub(super) struct Band {
    pub(super) roundoff: W,
    pub(super) lo: End,
    pub(super) hi: End,
}
impl Band {
    fn full() -> Self {
        Self {
            roundoff: W::ZERO,
            lo: End {
                v: w(f64::NEG_INFINITY),
                closed: false,
            },
            hi: End {
                v: w(f64::INFINITY),
                closed: false,
            },
        }
    }
    fn add(&mut self, l: Line, strict: bool) -> R<()> {
        if l.a.is_zero() {
            if l.b.hi < 0. || strict && l.b.is_zero() {
                return Err(E::StaticArbitrage);
            }
            return Ok(());
        }
        let r = -l.b / l.a;
        let (e, order) = if l.a.hi > 0. {
            (&mut self.lo, Ordering::Greater)
        } else {
            (&mut self.hi, Ordering::Less)
        };
        let c = cmp(r, e.v);
        if c == order {
            *e = End {
                v: r,
                closed: !strict,
            };
        } else if c == Ordering::Equal && strict {
            e.closed = false;
        }
        Ok(())
    }
    fn check(&self) -> R<()> {
        let c = cmp(self.lo.v, self.hi.v);
        if c == Ordering::Greater || c == Ordering::Equal && !(self.lo.closed && self.hi.closed) {
            Err(E::StaticArbitrage)
        } else {
            Ok(())
        }
    }
    pub(super) fn view(self, annuity: f64) -> YoyForwardBand {
        YoyForwardBand {
            roundoff_pv: (self.roundoff * annuity).to_f64(),
            lower: self.lo.v.to_f64(),
            upper: self.hi.v.to_f64(),
            lower_attained: self.lo.closed,
            upper_attained: self.hi.closed,
        }
    }
}
pub(super) trait MarginalCash: Clone {
    fn zero() -> Self;
    fn minus(&self, other: &Self) -> Self;
    fn chord(&self, other: &Self, k0: f64, k1: f64, k2: f64) -> Self;
}
impl MarginalCash for Line {
    fn zero() -> Self {
        Line::c(W::ZERO)
    }
    fn minus(&self, r: &Self) -> Self {
        self.sub(*r)
    }
    fn chord(&self, r: &Self, k0: f64, k1: f64, k2: f64) -> Self {
        let u = w(k1) - w(k0);
        let v = w(k2) - w(k1);
        self.mul(v / (u + v)).sub(r.mul(u / (u + v)))
    }
}
/// Nonnegative call/put/spread/chord cash, and finite-law endpoint implications.
pub(super) struct Marginal<L> {
    pub(super) inequalities: Vec<L>,
    pub(super) strict: Vec<L>,
    pub(super) tails: Vec<(L, L)>,
}
pub(super) fn marginal<L: MarginalCash>(
    quotes: impl IntoIterator<Item = (f64, L, L)>,
    lower: Option<(f64, bool, L)>,
) -> Marginal<L> {
    let mut g = Marginal {
        inequalities: vec![],
        strict: vec![],
        tails: vec![],
    };
    let mut pts = vec![];
    if let Some((x, open, call)) = &lower {
        if *open {
            g.strict.push(call.clone());
        } else {
            g.inequalities.push(call.clone());
        }
        pts.push((*x, call.clone(), L::zero()));
    }
    for (k, call, put) in quotes {
        g.inequalities.extend([call.clone(), put.clone()]);
        if lower.as_ref().is_some_and(|(x, _, _)| k <= *x) {
            g.inequalities.push(L::zero().minus(&put));
        } else {
            pts.push((k, call, put));
        }
    }
    let gaps: Vec<_> = pts
        .windows(2)
        .map(|p| {
            let down = p[0].1.minus(&p[1].1);
            let up = p[1].2.minus(&p[0].2);
            g.inequalities.extend([down.clone(), up.clone()]);
            (down, up)
        })
        .collect();
    for j in 1..gaps.len() {
        let d = gaps[j - 1]
            .0
            .chord(&gaps[j].0, pts[j - 1].0, pts[j].0, pts[j + 1].0);
        if j == 1 && lower.as_ref().is_some_and(|(_, open, _)| *open) {
            g.tails.push((d.clone(), pts[1].2.clone()));
        }
        g.inequalities.push(d);
    }
    if let Some(last) = gaps.last() {
        g.tails
            .push((last.0.clone(), pts.last().unwrap().1.clone()));
    }
    if lower.is_none() && !gaps.is_empty() {
        g.tails.push((gaps[0].1.clone(), pts[0].2.clone()));
    }
    g
}
pub(super) type Grid = Marginal<Line>;
impl Marginal<Line> {
    pub(super) fn new(k: &[f64], p: &[Pair<W>], support: YoyRateSupport) -> Self {
        let f = Line::f();
        let c = Line::c;
        let lower = lower_support(support).map(|(x, open)| (x, open, f.sub(c(w(x)))));
        marginal(
            k.iter().zip(p).map(|(&k, q)| {
                let diff = f.sub(c(w(k)));
                let (call, put) = match (q.cap, q.floor) {
                    (Some(a), Some(b)) if cmp(b, a).is_lt() => {
                        let p = c(b);
                        (p.add(diff), p)
                    }
                    (Some(a), _) => {
                        let p = c(a);
                        (p, p.sub(diff))
                    }
                    (_, Some(b)) => {
                        let p = c(b);
                        (p.add(diff), p)
                    }
                    _ => unreachable!(),
                };
                (k, call, put)
            }),
            lower,
        )
    }
    pub(super) fn band(&self, eps: W) -> R<Band> {
        let mut b = Band::full();
        for &v in &self.inequalities {
            if v.a.is_zero() && v.b.hi < 0. && cmp(-v.b, eps).is_le() {
                if cmp(-v.b, b.roundoff).is_gt() {
                    b.roundoff = -v.b;
                }
            } else {
                b.add(v, false)?;
            }
        }
        for &v in &self.strict {
            b.add(v, true)?;
        }
        // Endpoint mass escaping to infinity (or accumulating at an excluded
        // lower support point) is a limit, not a distributable positive premium.
        for &(g, h) in &self.tails {
            if g.a.is_zero() && g.b.is_zero() {
                b.add(h, false)?;
                b.add(Line::c(W::ZERO).sub(h), false)?;
            }
        }
        for &(g, h) in &self.tails {
            if !g.a.is_zero() {
                let x = -g.b / g.a;
                if h.at(x).hi > 0. {
                    for e in [&mut b.lo, &mut b.hi] {
                        if cmp(x, e.v).is_eq() {
                            e.closed = false;
                        }
                    }
                }
            }
        }
        if cmp(b.lo.v, b.hi.v).is_gt()
            && b.lo.closed
            && b.hi.closed
            && cmp(b.lo.v - b.hi.v, eps).is_le()
        {
            let at = (b.lo.v + b.hi.v) * 0.5;
            self.at(at.to_f64(), eps)?;
            for l in &self.inequalities {
                let defect = -l.at(at);
                if cmp(defect, b.roundoff).is_gt() {
                    b.roundoff = defect;
                }
            }
            b.lo.v = at;
            b.hi.v = at;
        }
        b.check()?;
        Ok(b)
    }
    pub(super) fn at(&self, f: f64, eps: W) -> R<W> {
        let x = w(f);
        let defect = self
            .inequalities
            .iter()
            .map(|l| -l.at(x))
            .fold(W::ZERO, |a, b| if cmp(a, b).is_lt() { b } else { a });
        if cmp(defect, eps).is_gt()
            || self.strict.iter().any(|l| l.at(x).hi <= 0.)
            || self.tails.iter().any(|(g, h)| {
                (g.at(x).hi < 0. && cmp(h.at(x), eps).is_gt())
                    || (g.at(x).is_zero() && h.at(x).hi > 0.)
            })
        {
            Err(E::StaticArbitrage)
        } else {
            Ok(defect)
        }
    }
}

pub(super) fn lower_support(s: YoyRateSupport) -> Option<(f64, bool)> {
    match s {
        YoyRateSupport::Unbounded => None,
        YoyRateSupport::AtLeast(x) => Some((x, false)),
        YoyRateSupport::Above(x) => Some((x, true)),
    }
}
