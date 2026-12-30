use super::*;
use std::cmp::{max, min};

#[derive(Clone, Debug)]
pub(super) struct Premium {
    pub k: Q,
    pub put: Q,
    pub unit: Q,
    pub terms: EuropeanVariancePremium,
}
#[derive(Clone, Debug)]
pub struct DatedVariancePremiumStrip {
    pub(super) basis: VarianceStripBasis,
    pub(super) quotes: Vec<Premium>,
    pub(super) discount: Q,
    pub(super) points: Vec<(Q, Q)>,
    pub(super) floor: Q,
    pub(super) cap: Option<Q>,
    pub(super) max_error: f64,
}
// Linear interpolation of a convex put polygon; outside a true support
// endpoint the put is intrinsic. Beyond the last quote this is the convex-order
// supremum (slope one), not an assumption that the stock has finite support.
pub(super) fn put(points: &[(Q, Q)], k: &Q) -> Q {
    let i = points.partition_point(|(x, _)| x < k);
    if i < points.len() && points[i].0 == *k {
        return points[i].1.clone();
    }
    if i == 0 {
        return Q::zero();
    }
    let (a, p) = &points[i - 1];
    if i == points.len() {
        return p + (k - a);
    }
    let (b, r) = &points[i];
    p + (r - p) * (k - a) / (b - a)
}
pub(super) fn intrinsic(k: &Q) -> Q {
    max(Q::zero(), k - Q::one())
}
fn hull(pts: impl IntoIterator<Item = (Q, Q)>) -> Vec<(Q, Q)> {
    let mut out: Vec<(Q, Q)> = Vec::new();
    for (x, y) in pts {
        while out.len() >= 2 {
            let (a, p) = &out[out.len() - 2];
            let (b, r) = &out[out.len() - 1];
            if (r - p) * (&x - b) < (&y - r) * (b - a) {
                break;
            }
            out.pop();
        }
        out.push((x, y));
    }
    out
}
fn slope(a: &(Q, Q), b: &(Q, Q)) -> Q {
    (&b.1 - &a.1) / (&b.0 - &a.0)
}
/// Finite marginal with exact masses and price coordinates internally. The
/// public binary64 atoms are a display; premium repricing uses the full law.
#[derive(Clone, Debug)]
pub struct StripLaw {
    pub(super) atoms: Vec<(Q, Q)>,
}
impl StripLaw {
    pub fn atoms(&self) -> Res<Vec<(f64, f64)>> {
        self.atoms
            .iter()
            .map(|(x, w)| Ok((display(x)?, display(w)?)))
            .collect()
    }
    pub(super) fn p(&self, k: &Q) -> Q {
        self.atoms
            .iter()
            .take_while(|(x, _)| x < k)
            .map(|(x, m)| m * (k - x))
            .sum()
    }
    pub fn premiums(&self, m: &DatedVariancePremiumStrip) -> Res<Vec<f64>> {
        m.quotes
            .iter()
            .map(|z| {
                let v = self.p(&z.k);
                display(
                    &(if z.terms.is_call {
                        v + Q::one() - &z.k
                    } else {
                        v
                    } * &z.unit),
                )
            })
            .collect()
    }
    pub fn dominates(&self, other: &Self) -> bool {
        self.atoms
            .iter()
            .chain(&other.atoms)
            .all(|(k, _)| self.p(k) >= other.p(k))
    }
    pub(super) fn log_values(&self, logs: &LogBounds) -> (Q, Q) {
        self.atoms
            .iter()
            .fold((Q::zero(), Q::zero()), |(a, b), (x, m)| {
                let (l, h) = logs.value(x);
                (a + m * l, b + m * h)
            })
    }
}
fn atoms(h: &[(Q, Q)]) -> Option<StripLaw> {
    if h.is_empty() {
        return None;
    }
    let mut at = Vec::new();
    let mut prev = Q::zero();
    for (i, (k, _)) in h.iter().enumerate() {
        let next = if i + 1 == h.len() {
            Q::one()
        } else {
            slope(&h[i], &h[i + 1])
        };
        let m = &next - &prev;
        if m.is_negative() {
            return None;
        }
        if !m.is_zero() {
            if !k.is_positive() {
                return None;
            }
            at.push((k.clone(), m));
        }
        prev = next;
    }
    if at.iter().map(|(x, p)| x * p).sum::<Q>() != Q::one() {
        return None;
    }
    Some(StripLaw { atoms: at })
}
fn valid(p: &[(Q, Q)], bounded: bool) -> bool {
    if p.iter().any(|(x, y)| y < &intrinsic(x) || y > x) {
        return false;
    }
    let s: Vec<_> = p.windows(2).map(|v| slope(&v[0], &v[1])).collect();
    if s.iter().any(|v| v.is_negative() || v > &Q::one()) || s.windows(2).any(|v| v[0] > v[1]) {
        return false;
    }
    // Affine continuation to zero with a positive put slope would put mass at zero.
    if p[0].0.is_zero()
        && s.first()
            .is_some_and(|v| v.is_positive() && s.get(1).unwrap_or(&Q::one()) == v)
    {
        return false;
    }
    let (k, y) = p.last().unwrap();
    bounded || s.last().is_none_or(|v| !v.is_one()) || y + Q::one() == *k
}
impl DatedVariancePremiumStrip {
    /// Fit original co-maturing premiums. With nonzero tolerance an otherwise
    /// inconsistent rounded snapshot may be fitted within each original currency
    /// tolerance. Bounds then refer to that disclosed fit, not a bid/ask envelope.
    pub fn new(
        basis: VarianceStripBasis,
        quotes: &[EuropeanVariancePremium],
        support: VarianceStripSupport,
        discount: &EquityDiscountCurve,
        cash_tolerance: f64,
    ) -> Res<Self> {
        if basis.fixing < basis.as_of
            || basis.payment < basis.fixing
            || basis.premium_npv_date < discount.reference_date()
            || !(basis.forward > 0. && basis.forward.is_finite())
            || !(cash_tolerance >= 0. && cash_tolerance.is_finite())
            || !(support.floor.is_finite() && support.floor >= 0. && support.floor <= basis.forward)
            || support
                .ceiling
                .is_some_and(|h| !h.is_finite() || h < basis.forward)
        {
            return Err(Error::Input);
        }
        let (scale, d) = variance_discount_parts(discount, basis.premium_npv_date, basis.payment)
            .map_err(|_| Error::Input)?;
        if !d.is_finite() || d <= 0. {
            return Err(Error::Numerical);
        }
        let f = q(basis.forward);
        let df = binary(scale)? * q(d);
        let (mut l, mut u) = (q(support.floor) / &f, support.ceiling.map(|z| q(z) / &f));
        let mut raw = Vec::new();
        for &z in quotes {
            if !z.strike.is_finite()
                || z.strike < 0.
                || !z.notional.is_finite()
                || z.notional <= 0.
                || !z.pv.is_finite()
                || z.pv < 0.
            {
                return Err(Error::Input);
            }
            let k = q(z.strike) / &f;
            let unit = q(z.notional) * &f * &df;
            let v = q(z.pv) / &unit;
            let put = if z.is_call { v + &k - Q::one() } else { v };
            raw.push(Premium {
                k,
                put,
                unit,
                terms: z,
            });
        }
        // A zero traded put/call proves support. Do not dilute it because
        // a different premium was rounded on entry.
        for z in &raw {
            if z.terms.pv == 0. {
                if z.terms.is_call {
                    u = Some(u.map_or_else(|| z.k.clone(), |v| min(v, z.k.clone())));
                } else {
                    l = max(l, z.k.clone());
                }
            }
        }
        if l > Q::one() || u.as_ref().is_some_and(|c| c < &Q::one()) {
            return Err(Error::InconsistentPremiums);
        }
        if basis.fixing == basis.as_of || l.is_one() || u.as_ref().is_some_and(Q::is_one) {
            l = Q::one();
            u = Some(Q::one());
        }
        let mut best = None;
        for tol in [Q::zero(), q(cash_tolerance)] {
            let mut rows: BTreeMap<Q, (Q, Q)> = BTreeMap::new();
            for z in &raw {
                let rad = &tol / &z.unit;
                let lo = max(intrinsic(&z.k), &z.put - &rad);
                let hi = min(z.k.clone(), &z.put + &rad);
                let limits = rows
                    .entry(z.k.clone())
                    .or_insert_with(|| (lo.clone(), hi.clone()));
                limits.0 = max(limits.0.clone(), lo);
                limits.1 = min(limits.1.clone(), hi);
            }
            if rows.values().any(|(a, b)| a > b) {
                continue;
            }
            if l.is_one() || u.as_ref().is_some_and(Q::is_one) {
                if rows.iter().all(|(k, (a, b))| {
                    let v = intrinsic(k);
                    a <= &v && &v <= b
                }) {
                    best = Some(vec![(Q::one(), Q::zero())]);
                    break;
                }
                continue;
            }
            let small = rows
                .keys()
                .find(|k| k.is_positive())
                .cloned()
                .unwrap_or_else(Q::one)
                .min(Q::one());
            let large = rows
                .keys()
                .last()
                .cloned()
                .unwrap_or_else(Q::one)
                .max(Q::one());
            let attempts: &[i64] = if tol.is_zero() || !l.is_zero() && u.is_some() {
                &[0]
            } else {
                &[0, 8, 32, 128, 512, 1024]
            };
            for &n in attempts {
                let floor = if n != 0 && l.is_zero() {
                    pow2(&small, -n)
                } else {
                    l.clone()
                };
                let cap = u.clone().or_else(|| (n != 0).then(|| pow2(&large, n)));
                let mut caps: BTreeMap<_, _> = [(floor.clone(), Q::zero())].into_iter().collect();
                if let Some(top) = &cap {
                    caps.insert(top.clone(), top - Q::one());
                }
                for (k, (_, hi)) in &rows {
                    if k > &floor && cap.as_ref().is_none_or(|t| k < t) {
                        caps.insert(k.clone(), hi.clone());
                    }
                }
                // Largest convex interpolant below the supplied asks. The
                // 1-Lipschitz constraint is also imposed on an unbounded right wing.
                let mut prev = None;
                for (k, v) in &mut caps {
                    if let Some((x, p)) = prev {
                        *v = min(v.clone(), p + (k - x));
                    }
                    prev = Some((k.clone(), v.clone()));
                }
                let h = hull(caps);
                let val = |k: &Q| {
                    if k <= &floor || cap.as_ref().is_some_and(|u| k >= u) {
                        intrinsic(k)
                    } else {
                        put(&h, k)
                    }
                };
                if !rows.iter().all(|(k, (lo, hi))| {
                    let p = val(k);
                    lo <= &p && &p <= hi
                }) {
                    continue;
                }
                let mut p: Vec<_> = rows
                    .keys()
                    .filter(|k| **k > l && u.as_ref().is_none_or(|u| *k < u))
                    .map(|k| (k.clone(), val(k)))
                    .collect();
                p.insert(0, (l.clone(), Q::zero()));
                if let Some(cap) = &u {
                    p.push((cap.clone(), cap - Q::one()));
                }
                if valid(&p, u.is_some()) {
                    best = Some(p);
                    break;
                }
            }
            if best.is_some() {
                break;
            }
        }
        let p = best.ok_or(Error::InconsistentPremiums)?;
        for (k, y) in &p {
            if y.is_zero() {
                l = max(l, k.clone());
            }
            if y + Q::one() == *k {
                u = Some(u.map_or_else(|| k.clone(), |v| min(v, k.clone())));
            }
        }
        if l.is_one() || u.as_ref().is_some_and(Q::is_one) {
            l = Q::one();
            u = Some(Q::one());
        }
        let points = p
            .into_iter()
            .filter(|(k, _)| *k >= l && u.as_ref().is_none_or(|v| k <= v))
            .collect();
        let mut out = Self {
            basis,
            quotes: raw,
            discount: df,
            points,
            floor: l,
            cap: u,
            max_error: 0.,
        };
        out.max_error = rounded(
            &out.quotes
                .iter()
                .map(|z| (out.put_at_knot(&z.k) - &z.put).abs() * &z.unit)
                .max()
                .unwrap_or_default(),
            true,
        )?;
        Ok(out)
    }
    pub fn basis(&self) -> &VarianceStripBasis {
        &self.basis
    }
    /// Repriced cash amounts of the fitted book, in the original quote units/order.
    pub fn fitted_premiums(&self) -> Res<Vec<f64>> {
        self.quotes
            .iter()
            .map(|z| {
                let v = self.put_at_knot(&z.k);
                display(
                    &(if z.terms.is_call {
                        v + Q::one() - &z.k
                    } else {
                        v
                    } * &z.unit),
                )
            })
            .collect()
    }
    pub fn maximum_premium_adjustment(&self) -> f64 {
        self.max_error
    }
    pub(super) fn put_at_knot(&self, k: &Q) -> Q {
        if k <= &self.floor {
            return Q::zero();
        }
        if self.cap.as_ref().is_some_and(|u| k >= u) {
            return intrinsic(k);
        }
        put(&self.points, k)
    }
    pub(super) fn highest(&self) -> &Q {
        &self.points.last().unwrap().0
    }
    pub(super) fn interior(&self) -> impl Iterator<Item = &(Q, Q)> {
        self.points
            .iter()
            .filter(|(k, _)| k > &self.floor && self.cap.as_ref().is_none_or(|u| k < u))
    }
    /// Greatest convex curve below the proposed free values and the later
    /// put curve. It is an exact martingale witness only if it preserves every
    /// quoted strike, both endpoint masses and the original forward.
    pub(super) fn witness(
        &self,
        grid: &[Q],
        later: Option<&StripLaw>,
        suggestion: Option<(&[f64], &Q)>,
    ) -> Option<StripLaw> {
        let mut pts = Vec::new();
        let mut quote = 0;
        for (i, k) in grid.iter().enumerate() {
            if k < &self.floor || self.cap.as_ref().is_some_and(|v| k > v) {
                continue;
            }
            while quote < self.points.len() && self.points[quote].0 < *k {
                quote += 1;
            }
            let at_quote = self
                .points
                .get(quote)
                .filter(|(x, _)| x == k)
                .map(|p| p.1.clone());
            let mut cap =
                at_quote.or_else(|| suggestion.map(|(p, l)| max(intrinsic(k), q(p[i]) + l)));
            if let Some(y) = later {
                let r = y.p(k);
                cap = Some(cap.map_or(r.clone(), |p| min(p, r)));
            }
            if let Some(p) = cap {
                pts.push((k.clone(), p));
            }
        }
        let lo = grid
            .iter()
            .find(|k| **k >= self.floor && self.cap.as_ref().is_none_or(|u| *k <= u))?;
        let hi = grid
            .iter()
            .rfind(|k| **k >= self.floor && self.cap.as_ref().is_none_or(|u| *k <= u))?;
        if lo > &Q::one() || hi < &Q::one() {
            return None;
        }
        if pts.first().is_none_or(|(k, _)| k != lo) {
            pts.insert(0, (lo.clone(), Q::zero()));
        } else {
            pts[0].1 = Q::zero();
        }
        if pts.last().is_none_or(|(k, _)| k != hi) {
            pts.push((hi.clone(), hi - Q::one()));
        } else {
            pts.last_mut()?.1 = hi - Q::one();
        }
        let law = atoms(&hull(pts))?;
        if self.points.iter().all(|(k, v)| law.p(k) == *v)
            && later.is_none_or(|p| p.dominates(&law))
        {
            Some(law)
        } else {
            None
        }
    }
    pub(super) fn quantities(&self, h: &Portfolio, sign: i32) -> Res<(Q, Q, Vec<Q>)> {
        let (mut c, mut s) = (h.cash.clone(), h.stock.clone());
        let mut units = vec![Q::zero(); self.quotes.len()];
        for (k, y) in &h.puts {
            if y.is_zero() || k <= &self.floor {
                continue;
            }
            if self.cap.as_ref().is_some_and(|v| k >= v) {
                c += y * k;
                s -= y;
                continue;
            }
            let (i, z) = self
                .quotes
                .iter()
                .enumerate()
                .find(|(_, z)| z.k == *k)
                .ok_or(Error::Window)?;
            if z.terms.is_call {
                c += y * k;
                s -= y;
            }
            units[i] += y / (q(z.terms.notional) * q(self.basis.forward));
        }
        let sign = Q::from_integer(sign.into());
        Ok((
            c * &sign,
            s * &sign,
            units.into_iter().map(|u| u * &sign).collect(),
        ))
    }
    pub(super) fn holdings(&self, h: &Portfolio, sign: i32) -> Res<StripHoldings> {
        let (c, s, v) = self.quantities(h, sign)?;
        Ok(StripHoldings {
            cash: display(&c)?,
            normalized_stock: display(&s)?,
            option_positions: v.iter().map(display).collect::<Res<_>>()?,
        })
    }
}

impl DatedVariancePremiumStrip {
    pub(super) fn chord_law(&self, lo: &Q, hi: &Q) -> Option<StripLaw> {
        let mut g: Vec<_> = self
            .points
            .iter()
            .map(|p| p.0.clone())
            .chain([lo.clone(), hi.clone(), Q::one()])
            .filter(|k| k >= lo && k <= hi)
            .collect();
        g.sort();
        g.dedup();
        self.witness(&g, None, None)
    }
    pub(super) fn common(&self, other: &Self, grid: &[Q]) -> Option<StripLaw> {
        let mut pts: BTreeMap<Q, Q> = BTreeMap::new();
        for (x, p) in self.points.iter().chain(&other.points) {
            if pts.insert(x.clone(), p.clone()).is_some_and(|s| s != *p) {
                return None;
            }
        }
        let mut m = self.clone();
        m.floor = max(self.floor.clone(), other.floor.clone());
        m.cap = match (&self.cap, &other.cap) {
            (Some(a), Some(b)) => Some(min(a, b).clone()),
            (s, t) => s.clone().or_else(|| t.clone()),
        };
        m.points = pts.into_iter().collect();
        m.witness(grid, None, None)
    }
    pub(super) fn possible_before(&self, late: &Self) -> bool {
        let mut ks: Vec<_> = self
            .points
            .iter()
            .chain(&late.points)
            .map(|p| p.0.clone())
            .chain([Q::zero(), Q::one()])
            .collect();
        ks.sort();
        ks.dedup();
        let h = hull(ks.into_iter().map(|k| {
            let v = min(self.put_at_knot(&k), late.put_at_knot(&k));
            (k, v)
        }));
        self.points.iter().all(|(k, y)| {
            if put(&h, k) != *y {
                return false;
            }
            // Equality with the limiting chord at an *unquoted* exterior
            // strike can force a forbidden atom at zero or mass at infinity.
            if *y == late.put_at_knot(k) {
                if late.floor.is_zero()
                    && k.is_positive()
                    && late
                        .points
                        .get(1)
                        .is_some_and(|p| *k < p.0 && p.1.is_positive())
                {
                    return false;
                }
                let (last, p) = late.points.last().unwrap();
                if late.cap.is_none() && k > last && p + Q::one() > *last {
                    return false;
                }
            }
            true
        })
    }
}

impl StripLaw {
    // Conditional Jensen in each quoted interval; a mass exactly at a quoted
    // strike may be assigned to either adjacent bin without changing a premium.
    pub(super) fn collapsed(&self, m: &DatedVariancePremiumStrip, left: bool) -> Self {
        let mut bins: BTreeMap<usize, (Q, Q)> = BTreeMap::new();
        for (x, p) in &self.atoms {
            let j = m
                .points
                .partition_point(|(k, _)| if left { k < x } else { k <= x });
            let (w, v) = bins.entry(j).or_default();
            *w += p;
            *v += p * x;
        }
        Self {
            atoms: bins.into_values().map(|(w, m)| (m / &w, w)).collect(),
        }
    }
    /// Spread one lower-bin atom, retaining *all* original premiums and the
    /// normalized mean. This gives explicit witnesses for an unbounded price.
    pub fn spread_left_tail(&self, m: &DatedVariancePremiumStrip, epsilon: f64) -> Res<Self> {
        if !epsilon.is_finite() || epsilon <= 0. || m.floor.is_positive() {
            return Err(Error::Input);
        }
        let l = q(epsilon);
        let k = m
            .points
            .get(1)
            .map(|p| p.0.clone())
            .unwrap_or_else(|| self.atoms.last().unwrap().0.clone() + Q::one());
        let j = self
            .atoms
            .iter()
            .position(|(x, _)| *x > l && x < &k)
            .ok_or(Error::Input)?;
        let (x, p) = &self.atoms[j];
        let low = p * (&k - x) / (&k - &l);
        let mut v = self.atoms.clone();
        v.remove(j);
        v.push((l, low.clone()));
        v.push((k, p - low));
        v.sort_by(|x, y| x.0.cmp(&y.0));
        Ok(Self { atoms: v })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripMartingaleMove {
    pub start_ratio: f64,
    pub terminal_ratio: f64,
    pub joint_probability: f64,
    pub conditional_probability: f64,
}
impl StripWitness {
    /// A constructive price-reproducing martingale: take each earlier
    /// atom's shadow, a block of the remaining terminal quantiles with that
    /// mass and barycenter. Exact rational checks precede binary64 display.
    pub fn coupling(&self) -> Res<Vec<StripMartingaleMove>> {
        let initial = StripLaw {
            atoms: vec![(Q::one(), Q::one())],
        };
        let mut dest = self.end.atoms.clone();
        let mut result = Vec::new();
        for (x, p) in &self.start.as_ref().unwrap_or(&initial).atoms {
            let mut cum = vec![Q::zero()];
            let mut asset = vec![Q::zero()];
            for (y, q) in &dest {
                cum.push(cum.last().unwrap() + q);
                asset.push(asset.last().unwrap() + q * y);
            }
            let top = cum.last().unwrap() - p;
            if top.is_negative() {
                return Err(Error::Numerical);
            }
            let part = |q: &Q| {
                let i = cum.partition_point(|v| v <= q) - 1;
                if i == dest.len() {
                    asset[i].clone()
                } else {
                    &asset[i] + (q - &cum[i]) * &dest[i].0
                }
            };
            let mean = |s: &Q| part(&(s + p)) - part(s);
            let mut cuts: Vec<_> = cum
                .iter()
                .flat_map(|u| [u.clone(), u - p])
                .filter(|z| !z.is_negative() && z <= &top)
                .chain([Q::zero(), top.clone()])
                .collect();
            cuts.sort();
            cuts.dedup();
            let target = p * x;
            let mut pos = None;
            for (j, a) in cuts.iter().enumerate() {
                let f = mean(a);
                if f == target {
                    pos = Some(a.clone());
                    break;
                }
                if let Some(b) = cuts.get(j + 1)
                    && f < target
                {
                    let g = mean(b);
                    if g >= target {
                        pos = Some(a + (b - a) * (&target - &f) / (g - f));
                        break;
                    }
                }
            }
            let at = pos.ok_or(Error::Numerical)?;
            let end = &at + p;
            let (mut count, mut sum) = (Q::zero(), Q::zero());
            for (i, (y, w)) in dest.iter_mut().enumerate() {
                let u = min(end.clone(), cum[i + 1].clone()) - max(at.clone(), cum[i].clone());
                if !u.is_positive() {
                    continue;
                }
                *w -= &u;
                count += &u;
                sum += &u * &*y;
                result.push(StripMartingaleMove {
                    start_ratio: display(x)?,
                    terminal_ratio: display(y)?,
                    joint_probability: display(&u)?,
                    conditional_probability: display(&(&u / p))?,
                });
            }
            if &count != p || sum != target {
                return Err(Error::Numerical);
            }
            dest.retain(|(_, w)| !w.is_zero());
        }
        if dest.is_empty() {
            Ok(result)
        } else {
            Err(Error::Numerical)
        }
    }
}
