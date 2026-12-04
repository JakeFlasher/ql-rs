//! Low-dimensional half-plane projections. Exact dyadic/rational coefficients keep
//! zero tail mass distinct from a positive payoff carried by a limit at infinity.
use super::{
    bounds::{Marginal, MarginalCash},
    global::{GlobalYoyBand, GlobalYoyError as E},
};
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;
pub(super) type Rat = Q;
pub(super) fn rat(x: f64) -> Q {
    Q::from_float(x).expect("finite checked market value")
}
pub(super) fn finite(x: &Q) -> Result<f64, E> {
    x.to_f64().filter(|v| v.is_finite()).ok_or(E::Numerical)
}
pub(super) struct Work {
    pub limit: usize,
    pub spent: usize,
    pub rounded: bool,
}
impl Work {
    pub fn take(&mut self, n: usize) -> Result<(), E> {
        if n > self.limit - self.spent {
            return Err(E::WorkLimit);
        }
        self.spent += n;
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Form {
    a: [Q; 3],
    pub c: Q,
}
impl Form {
    pub fn n(c: Q) -> Self {
        Self {
            a: Default::default(),
            c,
        }
    }
    pub fn var(i: usize) -> Self {
        let mut p = Self::n(Q::zero());
        p.a[i] = Q::one();
        p
    }
    pub fn plus(&self, b: &Self) -> Self {
        Self {
            a: std::array::from_fn(|i| &self.a[i] + &b.a[i]),
            c: &self.c + &b.c,
        }
    }
    pub fn mul(&self, q: &Q) -> Self {
        Self {
            a: std::array::from_fn(|i| &self.a[i] * q),
            c: &self.c * q,
        }
    }
    pub fn neg(&self) -> Self {
        self.mul(&-Q::one())
    }
    pub fn constant(&self) -> bool {
        self.a.iter().all(Q::is_zero)
    }
}
impl MarginalCash for Form {
    fn zero() -> Self {
        Self::n(Q::zero())
    }
    fn minus(&self, b: &Self) -> Self {
        Self {
            a: std::array::from_fn(|i| &self.a[i] - &b.a[i]),
            c: &self.c - &b.c,
        }
    }
    fn chord(&self, b: &Self, k0: f64, k1: f64, k2: f64) -> Self {
        let d = rat(k2) - rat(k0);
        self.mul(&((rat(k2) - rat(k1)) / &d))
            .minus(&b.mul(&((rat(k1) - rat(k0)) / d)))
    }
}
#[derive(Clone)]
struct Half {
    p: Form,
    e: Q,
}
impl Half {
    fn scaled(&self, f: &Q) -> Self {
        Self {
            p: self.p.mul(f),
            e: &self.e * f,
        }
    }
}
#[derive(Clone, Debug)]
pub(super) struct Cut {
    pub value: Option<Q>,
    pub closed: bool,
    e: Q,
}
#[derive(Clone, Debug)]
pub(super) struct Interval {
    pub lo: Cut,
    pub hi: Cut,
}
impl Interval {
    pub fn full() -> Self {
        let x = Cut {
            value: None,
            closed: false,
            e: Q::zero(),
        };
        Self {
            lo: x.clone(),
            hi: x,
        }
    }
    pub fn point(v: Q) -> Self {
        let x = Cut {
            value: Some(v),
            closed: true,
            e: Q::zero(),
        };
        Self {
            lo: x.clone(),
            hi: x,
        }
    }
    pub fn singleton(&self) -> bool {
        self.lo.value.is_some()
            && self.lo.value == self.hi.value
            && self.lo.closed
            && self.hi.closed
    }
    pub fn view(&self) -> Result<GlobalYoyBand, E> {
        Ok(GlobalYoyBand {
            lower: self
                .lo
                .value
                .as_ref()
                .map(finite)
                .transpose()?
                .unwrap_or(f64::NEG_INFINITY),
            upper: self
                .hi
                .value
                .as_ref()
                .map(finite)
                .transpose()?
                .unwrap_or(f64::INFINITY),
            lower_attained: self.lo.closed,
            upper_attained: self.hi.closed,
        })
    }
    pub fn add(&self, r: &Self) -> Self {
        fn cut(a: &Cut, b: &Cut) -> Cut {
            Cut {
                value: a.value.as_ref().zip(b.value.as_ref()).map(|(x, y)| x + y),
                closed: a.closed && b.closed,
                e: &a.e + &b.e,
            }
        }
        Self {
            lo: cut(&self.lo, &r.lo),
            hi: cut(&self.hi, &r.hi),
        }
    }
    pub fn pick(&self, prefer: &Q, step: &Q) -> Q {
        if self.lo.value.as_ref().is_none_or(|v| prefer > v)
            && self.hi.value.as_ref().is_none_or(|v| prefer < v)
        {
            return prefer.clone();
        }
        match (&self.lo.value, &self.hi.value) {
            (Some(l), Some(h)) => (l + h) / rat(2.),
            (Some(l), None) => l + step,
            (None, Some(h)) => h - step,
            (None, None) => prefer.clone(),
        }
    }
}
#[derive(Clone, Default)]
pub(super) struct Set {
    weak: Vec<Half>,
    strict: Vec<Form>,
    tails: Vec<(Form, Form)>,
}
impl Set {
    pub fn positive(&mut self, p: Form, e: &Q) {
        self.weak.push(Half { p, e: e.clone() });
    }
    pub fn equal(&mut self, p: Form, e: &Q) {
        self.positive(p.neg(), e);
        self.positive(p, e);
    }
    pub fn strict(&mut self, p: Form) {
        self.positive(p.clone(), &Q::zero());
        self.strict.push(p);
    }
    pub fn attach(&mut self, i: &Interval, p: Form) {
        for (c, sign) in [(&i.lo, 1), (&i.hi, -1)] {
            if let Some(v) = &c.value {
                let z = if sign > 0 {
                    p.minus(&Form::n(v.clone()))
                } else {
                    Form::n(v.clone()).minus(&p)
                };
                self.positive(z.clone(), &c.e);
                if !c.closed {
                    self.strict.push(z);
                }
            }
        }
    }
    pub fn shape(&mut self, s: Marginal<Form>, eps: &Q) {
        for p in s.inequalities {
            self.positive(p, eps);
        }
        for p in s.strict {
            self.strict(p);
        }
        self.tails.extend(s.tails);
    }
}
fn compact(rows: Vec<Half>, w: &mut Work) -> Result<Vec<Half>, E> {
    let mut m: BTreeMap<[Q; 3], Half> = BTreeMap::new();
    w.take(rows.len())?;
    for mut h in rows {
        if let Some(first) = h.p.a.iter().find(|x| !x.is_zero()).map(Q::abs) {
            // Charge the size of exact coefficients as well as the number of facets.
            let bits =
                h.p.a
                    .iter()
                    .chain([&h.p.c])
                    .map(|x| x.numer().bits() + x.denom().bits())
                    .max()
                    .unwrap_or(0);
            w.take((bits / 2048) as usize)?;
            if !first.is_one() {
                h = h.scaled(&first.recip());
            }
            let entry = m.entry(h.p.a.clone());
            entry
                .and_modify(|old| {
                    if h.p.c < old.p.c || h.p.c == old.p.c && h.e < old.e {
                        *old = h.clone();
                    }
                })
                .or_insert(h);
        } else if h.p.c.is_negative() {
            if -&h.p.c > h.e {
                return Err(E::Infeasible);
            }
            w.rounded = true;
        }
    }
    Ok(m.into_values().collect())
}
fn eliminate(rows: Vec<Half>, i: usize, w: &mut Work) -> Result<Vec<Half>, E> {
    let (mut lo, mut hi, mut zero) = (vec![], vec![], vec![]);
    for h in rows {
        if h.p.a[i].is_zero() {
            zero.push(h);
        } else if h.p.a[i].is_positive() {
            lo.push(h);
        } else {
            hi.push(h);
        }
    }
    w.take(lo.len().checked_mul(hi.len()).ok_or(E::WorkLimit)?)?;
    for l in &lo {
        for r in &hi {
            let a = l.scaled(&(-&r.p.a[i]));
            let b = r.scaled(&l.p.a[i]);
            zero.push(Half {
                p: a.p.plus(&b.p),
                e: a.e + b.e,
            });
        }
    }
    compact(zero, w)
}
// Choose the objective as one coordinate and eliminate all other coordinates.
fn closed(rows: &[Half], o: &Form, w: &mut Work) -> Result<Interval, E> {
    let Some(pivot) = o.a.iter().position(|v| !v.is_zero()) else {
        closed(rows, &Form::var(1), w)?;
        return Ok(Interval::point(o.c.clone()));
    };
    let q = &o.a[pivot];
    let aq = q.abs();
    let sign = q.signum();
    let mut v = Vec::with_capacity(rows.len());
    w.take(rows.len())?;
    for h in rows {
        let b = &h.p.a[pivot] * &sign;
        let mut p = h.p.mul(&aq).minus(&o.mul(&b));
        p.a[pivot] = b;
        v.push(Half { p, e: &h.e * &aq });
    }
    v = compact(v, w)?;
    let mut other: Vec<_> = (0..3).filter(|i| *i != pivot).collect();
    other.sort_by_key(|&i| {
        let p = v.iter().filter(|x| x.p.a[i].is_positive()).count();
        let n = v.iter().filter(|x| x.p.a[i].is_negative()).count();
        p.saturating_mul(n)
    });
    for i in other {
        if v.iter().any(|h| !h.p.a[i].is_zero()) {
            v = eliminate(v, i, w)?;
        }
    }
    let mut r = Interval::full();
    for h in v {
        let a = &h.p.a[pivot];
        let x = -h.p.c / a;
        let low = a.is_positive();
        let c = if low { &mut r.lo } else { &mut r.hi };
        let e = h.e / a.abs();
        if c.value
            .as_ref()
            .is_none_or(|v| if low { &x > v } else { &x < v })
            || c.value.as_ref() == Some(&x) && e < c.e
        {
            *c = Cut {
                value: Some(x),
                closed: true,
                e,
            };
        }
    }
    if let (Some(l), Some(h)) = (&r.lo.value, &r.hi.value)
        && l > h
    {
        let uncertainty = &r.lo.e + &r.hi.e;
        if l - h > uncertainty {
            return Err(E::Infeasible);
        }
        w.rounded = true;
        let mid = (l * &r.hi.e + h * &r.lo.e) / uncertainty;
        r.lo.value = Some(mid.clone());
        r.hi.value = Some(mid);
    }
    Ok(r)
}
fn forced(rows: &[Half], g: &Form, w: &mut Work) -> Result<bool, E> {
    if g.constant() {
        return Ok(!g.c.is_positive());
    }
    Ok(closed(rows, g, w)?.hi.value.is_some_and(|x| x <= Q::zero()))
}
fn face(s: &Set, mut rows: Vec<Half>, w: &mut Work) -> Result<Vec<Half>, E> {
    rows = compact(rows, w)?;
    closed(&rows, &Form::var(1), w)?;
    let mut pending: Vec<_> = s.tails.iter().map(|(g, h)| (g, h)).collect();
    while !pending.is_empty() {
        let mut keep = vec![];
        let mut cuts = vec![];
        for (g, h) in pending {
            if !forced(&rows, g, w)? {
                keep.push((g, h));
                continue;
            }
            if h.constant() {
                if h.c.is_positive() {
                    return Err(E::Infeasible);
                }
                continue;
            }
            if !forced(&rows, h, w)? {
                cuts.push(Half {
                    p: h.neg(),
                    e: Q::zero(),
                });
                cuts.push(Half {
                    p: h.clone(),
                    e: Q::zero(),
                });
            }
        }
        if cuts.is_empty() {
            break;
        }
        rows.extend(cuts);
        rows = compact(rows, w)?;
        closed(&rows, &Form::var(1), w)?;
        pending = keep;
    }
    for g in &s.strict {
        if forced(&rows, g, w)? {
            return Err(E::Infeasible);
        }
    }
    Ok(rows)
}
pub(super) fn project(s: &Set, o: &Form, w: &mut Work) -> Result<Interval, E> {
    if s.strict.is_empty() && s.tails.is_empty() {
        return closed(&s.weak, o, w);
    }
    let rows = face(s, s.weak.clone(), w)?;
    let mut z = closed(&rows, o, w)?;
    for cut in [&mut z.lo, &mut z.hi] {
        if let Some(v) = &cut.value {
            let p = o.minus(&Form::n(v.clone()));
            let mut f = rows.clone();
            f.push(Half {
                p: p.neg(),
                e: cut.e.clone(),
            });
            f.push(Half {
                p,
                e: cut.e.clone(),
            });
            match face(s, f, w) {
                Ok(_) => (),
                Err(E::Infeasible) => cut.closed = false,
                Err(e) => return Err(e),
            }
        }
    }
    if z.lo.value.is_some() && z.lo.value == z.hi.value && !(z.lo.closed && z.hi.closed) {
        return Err(E::Infeasible);
    }
    Ok(z)
}
