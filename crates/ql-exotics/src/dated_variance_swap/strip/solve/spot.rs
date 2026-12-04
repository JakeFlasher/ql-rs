//! DOR marginal lower endpoint. CDF values at traded strikes vary within
//! neighboring observed secants. Given those values the conditional mean in
//! each bin is an attainable atom and Jensen minimizes that bin's log cash.
use super::*;
use num_traits::ToPrimitive;

struct Bins<'a> {
    m: &'a DatedVariancePremiumStrip,
    z: Vec<Q>,
    lo: Vec<Q>,
    hi: Vec<Q>,
}
impl Bins<'_> {
    fn part(&self, i: usize) -> (Q, Q) {
        let p = &self.m.points;
        if i == p.len() {
            let (k, v) = p.last().unwrap();
            let u = self.z.last().unwrap();
            (Q::one() - u, Q::one() + v - k * u)
        } else {
            let (k, v) = &p[i];
            let (l, w) = &p[i - 1];
            (
                &self.z[i] - &self.z[i - 1],
                k * &self.z[i] - l * &self.z[i - 1] - (v - w),
            )
        }
    }
    fn direction(&self, i: usize) -> i32 {
        let k = &self.m.points[i].0;
        let (lp, la) = self.part(i);
        let (rp, ra) = self.part(i + 1);
        let x = if lp.is_zero() { k.clone() } else { la / lp };
        if x.is_zero() {
            return -1;
        }
        if rp.is_zero() && !ra.is_zero() {
            return 1;
        }
        let y = if rp.is_zero() { k.clone() } else { ra / rp };
        if x == y {
            return 0;
        }
        let z = (&y - &x) / &x;
        let r = z.to_f64().unwrap_or(f64::INFINITY);
        let u = (k / &y).to_f64().unwrap_or(f64::INFINITY);
        let v = if r.abs() < 0.1 {
            // log(1+r)−u r, preserving near-one differences
            let diff = (Q::one() - k / &y).to_f64().unwrap_or(1. - u);
            let mut h = 0.;
            for n in (2..=20).rev() {
                h = 1. / f64::from(n) - r * h;
            }
            r * (diff - r * h)
        } else {
            r.ln_1p() - u * r
        };
        if v > 0. {
            1
        } else if v < 0. {
            -1
        } else {
            0
        }
    }
    fn choose(&mut self, i: usize) {
        let (l, h) = (self.lo[i].clone(), self.hi[i].clone());
        if l == h {
            return;
        }
        self.z[i] = l.clone();
        if self.direction(i) >= 0 {
            return;
        }
        self.z[i] = h.clone();
        if self.direction(i) <= 0 {
            return;
        }
        let mut a = 0.;
        let mut b = 1.;
        let d = h - &l;
        for _ in 0..53 {
            let mid = (a + b) * 0.5;
            self.z[i] = &l + q(mid) * &d;
            match self.direction(i) {
                -1 => a = mid,
                1 => b = mid,
                _ => break,
            }
        }
    }
    fn law_hedge(&self, logs: &LogBounds) -> Option<(StripLaw, Portfolio)> {
        let p = &self.m.points;
        let n = p.len() + usize::from(self.m.cap.is_none());
        let (mut atoms, mut tan) = (Vec::new(), Vec::new());
        for i in 1..n {
            let (w, v) = self.part(i);
            let x = if w.is_positive() {
                if !v.is_positive() {
                    return None;
                }
                let a = &v / &w;
                atoms.push((a.clone(), w));
                a
            } else if v.is_zero() {
                (&p[i - 1].0 + &p.get(i).unwrap_or(&p[i - 1]).0) / two()
            } else {
                return None;
            };
            if x.is_zero() {
                return None;
            }
            let slope = -two() / &x;
            let intercept = logs.value(&x).0 + two();
            tan.push((intercept, slope));
        }
        if tan.is_empty() {
            return None;
        }
        let vals: Vec<_> = p
            .iter()
            .enumerate()
            .map(|(i, (k, _))| {
                let value = |j: usize| &tan[j].0 + &tan[j].1 * k;
                if i == 0 {
                    value(0)
                } else if i >= tan.len() {
                    value(i - 1)
                } else {
                    min(value(i - 1), value(i))
                }
            })
            .collect();
        let tail = if self.m.cap.is_none() {
            Some(tan.last()?.1.clone())
        } else {
            None
        };
        let h = polygon_tail(self.m, &vals, tail);
        Some((StripLaw { atoms }, h))
    }
}
pub(super) fn lower(
    m: &DatedVariancePremiumStrip,
    logs: &LogBounds,
    tol: &Q,
    cfg: VarianceStripAccuracy,
) -> Option<LogVarianceExtreme> {
    let p = &m.points;
    let n = p.len();
    if n < 2 {
        return None;
    }
    let s: Vec<_> = p
        .windows(2)
        .map(|p| (&p[1].1 - &p[0].1) / (&p[1].0 - &p[0].0))
        .chain([Q::one()])
        .collect();
    let mut lo = vec![z()];
    let mut hi = vec![z()];
    for j in 1..n {
        lo.push(s[j - 1].clone());
        hi.push(s[j].clone());
    }
    if m.cap.is_some() {
        lo[n - 1] = Q::one();
        hi[n - 1] = Q::one();
    }
    let mut problem = Bins {
        m,
        z: lo.iter().zip(&hi).map(|(a, b)| (a + b) / two()).collect(),
        lo,
        hi,
    };
    let mut best: Option<(Q, Portfolio)> = None;
    for _ in 0..cfg.max_refinements.min(25) {
        for i in (1..n).chain((1..n).rev()) {
            problem.choose(i);
        }
        let (law, h) = problem.law_hedge(logs)?;
        let value = h.cost(m);
        let want = law.log_values(logs).1;
        if best.as_ref().is_none_or(|(b, _)| &value > b) {
            best = Some((value, h));
        }
        let (bound, _) = best.as_ref()?;
        if bound <= &want && &want - bound <= *tol {
            let (value, end) = best.take()?;
            let hed = StripHedge {
                end,
                ..jensen_hedge(false)
            };
            return signed_extreme(
                1,
                value,
                want,
                StripAttainment::Attained,
                StripWitness {
                    start: None,
                    end: law,
                },
                Some(hed),
            )
            .ok();
        }
    }
    None
}
