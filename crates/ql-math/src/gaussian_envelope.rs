//! Expected state-wise minimum of one-factor exponential cash profiles.
//! Each term is normalized to its unconditional mean under a standard normal.
use crate::normal_log_cdf;
use ql_ad::ScaledJetCoeff as W;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap},
};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct GaussianExponentialProfile {
    pub constant: f64,
    /// `(mean, loading)`; loadings and stochastic means are nonnegative.
    /// A zero-loading term is additional signed deterministic cash.
    pub terms: Vec<(f64, f64)>,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GaussianEnvelopeOptions {
    pub abs_tolerance: f64,
    /// Maximum number of evaluated intervals, including both children of a split.
    pub max_intervals: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianEnvelopeResult {
    pub value: f64,
    pub error_bound: f64,
    pub intervals: usize,
    pub means: Vec<f64>,
    /// Minimum single-profile mean minus the expected state-wise minimum.
    pub quality_discount: f64,
}
#[derive(Error, Copy, Clone, Debug, PartialEq, Eq)]
pub enum GaussianEnvelopeError {
    #[error("invalid profile, accuracy, or work budget")]
    InvalidInput,
    #[error("the requested absolute accuracy is not numerically resolvable")]
    Numerical,
    #[error("interval budget exhausted before the price was bounded")]
    WorkLimit,
}
type Result<T> = std::result::Result<T, GaussianEnvelopeError>;
fn w(x: f64) -> W {
    W::from_f64(x)
}
fn abs(x: W) -> W {
    if x.hi < 0. { -x } else { x }
}
fn cmp(a: W, b: W) -> Ordering {
    let d = a - b;
    if d.is_zero() {
        Ordering::Equal
    } else if d.hi < 0. {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}
fn min(a: W, b: W) -> W {
    if cmp(a, b).is_gt() { b } else { a }
}
fn max(a: W, b: W) -> W {
    if cmp(a, b).is_lt() { b } else { a }
}
fn up(x: W) -> W {
    if x.is_zero() {
        x
    } else {
        x + abs(x).scale_exp2(-92)
    }
}

// A nonoverlapping expansion: keep small cashflows even when several much
// larger, equal-loading amounts subsequently cancel out of a comparison.
#[derive(Clone, Default)]
struct Cash(Vec<W>);
impl Cash {
    // FastTwoSum on mantissas in a shared binary exponent; separated limbs
    // need no addition. Each retained component is one binary64 significand.
    fn add_wide(&mut self, mut x: W) {
        let mut j = 0;
        for i in 0..self.0.len() {
            let mut y = self.0[i];
            if x.is_zero() || x.exp2 < y.exp2 || (x.exp2 == y.exp2 && x.hi.abs() < y.hi.abs()) {
                std::mem::swap(&mut x, &mut y);
            }
            if y.is_zero() {
                continue;
            }
            let low = if x.exp2 - y.exp2 > 54 {
                y
            } else {
                let s = x + y;
                x = w(s.hi).scale_exp2(s.exp2);
                w(s.lo).scale_exp2(s.exp2)
            };
            if !low.is_zero() {
                self.0[j] = low;
                j += 1;
            }
        }
        self.0.truncate(j);
        if !x.is_zero() {
            self.0.push(x);
        }
    }
    fn add(&mut self, x: f64) {
        self.add_wide(w(x));
    }
    fn plus(&mut self, b: &Self, sign: f64) {
        for &x in &b.0 {
            self.add_wide(if sign < 0. { -x } else { x });
        }
    }
    fn diff(&self, b: &Self) -> Self {
        let mut a = self.clone();
        a.plus(b, -1.);
        a
    }
    fn negative(&self) -> bool {
        self.0.last().is_some_and(|x| x.hi < 0.)
    }
    fn rounded(&self) -> f64 {
        let p = self.ball().mid.to_f64().clamp(-f64::MAX, f64::MAX);
        let mut r = self.clone();
        r.add(-p);
        if r.0.is_empty() {
            return if p == 0. { 0. } else { p };
        }
        let neg = r.negative();
        let next = if neg { p.next_down() } else { p.next_up() };
        let step = if next.is_finite() {
            w(next) - w(p)
        } else {
            w(p) - w(p.signum() * p.abs().next_down())
        };
        r.add_wide(-step.scale_exp2(-1));
        if (r.0.is_empty() && p.to_bits() & 1 == 1) || (!r.0.is_empty() && r.negative() == neg) {
            next
        } else {
            p
        }
    }
    fn ball(&self) -> Ball {
        let mut it = self.0.iter().rev();
        let mut mid = it.next().copied().unwrap_or_default();
        let mut rad = W::ZERO;
        if let Some(&v) = it.next() {
            if mid.exp2 - v.exp2 < 1000 {
                mid = mid + v;
            } else {
                rad = abs(v);
            }
        }
        for &v in it {
            rad = up(rad + abs(v));
        }
        Ball { mid, rad }
    }
}
#[derive(Copy, Clone, Default)]
struct Ball {
    mid: W,
    rad: W,
}
impl Ball {
    fn exact(x: f64) -> Self {
        Self {
            mid: w(x),
            rad: W::ZERO,
        }
    }
    fn zero(self) -> bool {
        self.mid.is_zero() && self.rad.is_zero()
    }
    fn plus(self, b: Self) -> Self {
        if b.zero() {
            return self;
        }
        if self.zero() {
            return b;
        }
        Self {
            mid: self.mid + b.mid,
            rad: up(self.rad + b.rad + (abs(self.mid) + abs(b.mid)).scale_exp2(-92)),
        }
    }
    fn minus(self, b: Self) -> Self {
        self.plus(Self {
            mid: -b.mid,
            rad: b.rad,
        })
    }
    fn times(self, b: Self) -> Self {
        if self.zero() || b.zero() {
            return Self::default();
        }
        let v = self.mid * b.mid;
        Self {
            mid: v,
            rad: up(abs(self.mid) * b.rad
                + abs(b.mid) * self.rad
                + self.rad * b.rad
                + abs(v).scale_exp2(-92)),
        }
    }
    fn hi(self) -> W {
        up(self.mid + self.rad)
    }
}
fn relative(v: W, rel: f64) -> Ball {
    Ball {
        mid: v,
        rad: up(abs(v) * rel),
    }
}
const EPS: f64 = f64::EPSILON;
const LOG_NORMAL: f64 = 0.918_938_533_204_672_7;
fn tail(x: f64) -> Ball {
    if x == f64::INFINITY {
        return Ball::default();
    }
    if x > 64. {
        return Ball {
            mid: W::ZERO,
            rad: W::from_log_product(1., -2047.),
        };
    }
    let v = if x < 26. {
        w(0.5 * libm::erfc(x * std::f64::consts::FRAC_1_SQRT_2))
    } else {
        W::from_log_product(1., normal_log_cdf(-x))
    };
    // Covers argument rounding (log-tail slope ≲ 1+x), the erfc/log-tail
    // evaluation and exponential conversion; see also the thin-window case.
    relative(v, (12. + 3. * x * x) * EPS)
}
fn shifted(x: f64, s: f64) -> f64 {
    if x.is_infinite() { x } else { x + s }
}
// Φ(r+s)−Φ(l+s); preserve the original width, even if translated endpoints
// coincide in binary64. Same-tail subtraction is only used outside thin bands.
fn mass(l: f64, r: f64, s: f64) -> Ball {
    if s.is_infinite() || l == r {
        return Ball::default();
    }
    if l == f64::NEG_INFINITY && r == f64::INFINITY {
        return Ball::exact(1.);
    }
    let (a, b) = (shifted(l, s), shifted(r, s));
    let width = r - l;
    if width.is_finite() && width * (1. + a.abs().max(b.abs())) < 0.25 {
        let m = a + width * 0.5;
        if m.abs() > 64. {
            return Ball {
                mid: W::ZERO,
                rad: w(width) * W::from_log_product(1., -2047.),
            };
        }
        let mut q = 0.;
        for (t, g) in [
            (0.238_619_186_083_196_9, 0.467_913_934_572_691),
            (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
            (0.932_469_514_203_152, 0.171_324_492_379_170_4),
        ] {
            let z = width * (0.5 * t);
            q += g * (-0.5 * z * z).exp() * (m * z).cosh();
        }
        // Six-point Gauss remainder: |H12(x)| ≤ 10395(1+|x|)^12,
        // coefficient (6!)⁴/(13(12!)³). Under this width test <2e−19 relative.
        return relative(
            W::from_log_product(1., -0.5 * m * m - LOG_NORMAL) * width * q,
            (12. + 3. * m * m) * EPS,
        );
    }
    if b <= 0. {
        tail(-b).minus(tail(-a))
    } else if a >= 0. {
        tail(a).minus(tail(b))
    } else {
        Ball::exact(1.).minus(tail(-a)).minus(tail(b))
    }
}

type Row = Vec<(usize, Cash)>;
#[derive(Clone, Default)]
struct Difference {
    terms: Vec<(usize, Ball)>,
    total: Ball,
}
impl Difference {
    fn new(a: &Row, b: &Row) -> Self {
        let (mut i, mut j) = (0, 0);
        let (mut terms, mut total) = (Vec::new(), Cash::default());
        while i < a.len() || j < b.len() {
            let k = a
                .get(i)
                .map_or(usize::MAX, |x| x.0)
                .min(b.get(j).map_or(usize::MAX, |x| x.0));
            let mut v = Cash::default();
            if i < a.len() && a[i].0 == k {
                v = a[i].1.clone();
                i += 1;
            }
            if j < b.len() && b[j].0 == k {
                v.plus(&b[j].1, -1.);
                j += 1;
            }
            if !v.0.is_empty() {
                total.plus(&v, 1.);
                terms.push((k, v.ball()));
            }
        }
        Self {
            terms,
            total: total.ball(),
        }
    }
    fn moment(&self, p: &CellData) -> Ball {
        let direct = self
            .terms
            .iter()
            .fold(Ball::default(), |v, (i, c)| v.plus(c.times(p.prob[*i])));
        let Some(&(i, _)) = self.terms.first() else {
            return direct;
        };
        if self.terms.len() == 1 || p.full || direct.rad.is_zero() {
            return direct;
        }
        // Correlated near-equal loadings: integrate the change in truncated
        // mass via two *original loading-width* boundary bands.
        let h0 = p.loads[i];
        let mut centered = self.total.times(p.prob[i]);
        for &(j, c) in self.terms.iter().skip(1) {
            let h = p.loads[j];
            let d = mass(h0, h, p.r).minus(mass(h0, h, p.l));
            centered = centered.plus(c.times(d));
        }
        if cmp(centered.rad, direct.rad).is_lt() {
            centered
        } else {
            direct
        }
    }
    // Integral of the positive part is bounded by the positive cash moments.
    // Also factor out the lowest loading; every other exponential ratio is
    // monotone. Bound the signed sum on the *whole* interval before clipping.
    fn regret(&self, p: &CellData) -> W {
        let Some(&(i, _)) = self.terms.first() else {
            return W::ZERO;
        };
        let zero = W::ZERO;
        let mut cap = zero;
        for &(j, c) in &self.terms {
            if c.mid.hi > 0. {
                cap = up(cap + c.times(p.prob[j]).hi());
            }
        }
        if cap.is_zero() {
            return zero;
        }
        let base = p.loads[i];
        let mut direct = self.terms[0].1;
        let mut centered = self.total;
        for &(j, c) in self.terms.iter().skip(1) {
            let h = p.loads[j];
            let z = if c.mid.hi > 0. { p.l } else { p.r };
            let Some((f, em)) = ratio(base, h, z) else {
                return cap;
            };
            direct = direct.plus(c.times(f));
            centered = centered.plus(c.times(em));
        }
        let mut bound = max(zero, min(direct.hi(), centered.hi()));
        if !bound.is_zero() && self.terms.len() > 2 && p.l.is_finite() && p.r.is_finite() {
            // Positive multiples of exp lie below their secants, negative ones
            // below their midpoint tangents. The sum is an affine majorant:
            // its two endpoint values bound even a narrow interior excursion.
            let m = 0.5 * p.l + 0.5 * p.r;
            let mut line = [self.total; 2];
            for &(j, c) in self.terms.iter().skip(1) {
                let h = p.loads[j];
                let slope = w(h) - w(base);
                let a = if c.mid.hi > 0. {
                    let (Some((_, lo)), Some((_, hi))) = (ratio(base, h, p.l), ratio(base, h, p.r))
                    else {
                        return min(cap, up(bound * p.prob[i].hi()));
                    };
                    [lo, hi]
                } else {
                    let Some((rm, em)) = ratio(base, h, m) else {
                        return min(cap, up(bound * p.prob[i].hi()));
                    };
                    [p.l, p.r].map(|z| em.plus(rm.times(relative(slope * (w(m) - w(z)), 2e-28))))
                };
                for (k, t) in a.into_iter().enumerate() {
                    line[k] = line[k].plus(c.times(t));
                }
            }
            bound = min(bound, max(zero, max(line[0].hi(), line[1].hi())));
        }
        min(cap, up(bound * max(zero, p.prob[i].hi())))
    }
}
// f_h/f_base and (f_h/f_base)−1; the latter retains sub-ulp slope effects.
fn ratio(base: f64, h: f64, z: f64) -> Option<(Ball, Ball)> {
    let ew = if z.is_infinite() {
        w(-z)
    } else {
        -(w(h) - w(base)) * ((w(z) + w(h) * 0.5) + w(base) * 0.5)
    };
    let e = ew.to_f64();
    if e > 4096. {
        return None;
    }
    let f = if e < -4096. {
        Ball {
            mid: W::ZERO,
            rad: W::from_log_product(1., -4095.),
        }
    } else {
        relative(W::from_log_product(1., e), (8. + 3. * e.abs()) * EPS)
    };
    let em = if e.abs() < 0.5 {
        relative(ew * if e == 0. { 1. } else { e.exp_m1() / e }, 12. * EPS)
    } else {
        f.minus(Ball::exact(1.))
    };
    Some((f, em))
}
struct CellData<'a> {
    l: f64,
    r: f64,
    full: bool,
    loads: &'a [f64],
    prob: Vec<Ball>,
}
#[derive(Copy, Clone)]
struct Panel {
    l: f64,
    r: f64,
    cash: Ball,
    quality: Ball,
    gap: W,
    id: usize,
}
impl PartialEq for Panel {
    fn eq(&self, b: &Self) -> bool {
        self.id == b.id
    }
}
impl Eq for Panel {}
impl PartialOrd for Panel {
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}
impl Ord for Panel {
    fn cmp(&self, b: &Self) -> Ordering {
        cmp(self.gap, b.gap).then_with(|| b.id.cmp(&self.id))
    }
}
struct Basket {
    loads: Vec<f64>,
    rows: Vec<Row>,
    common: Cash,
    means: Vec<f64>,
    benchmark: Cash,
    residual_mean: Cash,
    best: usize,
    base: Vec<Difference>,
    cash: Vec<Difference>,
    pairs: BTreeMap<(usize, usize), Difference>,
}
impl Basket {
    fn new(profiles: &[GaussianExponentialProfile]) -> Result<Self> {
        let mut all = Vec::new();
        let mut keys = BTreeMap::new();
        let mut means = Vec::new();
        let mut precise = Vec::new();
        let mut best = 0;
        for x in profiles {
            if !x.constant.is_finite() {
                return Err(GaussianEnvelopeError::InvalidInput);
            }
            let mut groups: BTreeMap<u64, Cash> = BTreeMap::new();
            let mut mean = Cash::default();
            groups.entry(0).or_default().add(x.constant);
            mean.add(x.constant);
            for &(m, h) in &x.terms {
                if !(m.is_finite() && h.is_finite() && (m >= 0. || h == 0.) && h >= 0.) {
                    return Err(GaussianEnvelopeError::InvalidInput);
                }
                if m == 0. {
                    continue;
                }
                let k = if h == 0. { 0 } else { h.to_bits() };
                groups.entry(k).or_default().add(m);
                mean.add(m);
            }
            let v = mean.rounded();
            if !v.is_finite() {
                return Err(GaussianEnvelopeError::Numerical);
            }
            if !precise.is_empty() && mean.diff(&precise[best]).negative() {
                best = precise.len();
            }
            means.push(v);
            precise.push(mean);
            all.push(groups);
        }
        let mut common = Cash::default();
        let mut fixed = BTreeMap::new();
        for &k in all[0].keys() {
            let mut low = all[0][&k].clone();
            for row in &all[1..] {
                if let Some(v) = row.get(&k) {
                    if v.diff(&low).negative() {
                        low = v.clone();
                    }
                } else {
                    low = Cash::default();
                    break;
                }
            }
            if !low.0.is_empty() {
                common.plus(&low, 1.);
                fixed.insert(k, low);
            }
        }
        for group in &mut all {
            group.retain(|k, v| {
                if let Some(c) = fixed.get(k) {
                    v.plus(c, -1.);
                }
                !v.0.is_empty()
            });
            keys.extend(group.keys().map(|&k| (k, 0usize)));
        }
        let mut loads: Vec<_> = keys.keys().map(|&k| f64::from_bits(k)).collect();
        for (i, index) in keys.values_mut().enumerate() {
            *index = i;
        }
        // Under the smallest residual term's Gaussian tilt the normalized
        // loadings are h-b. This resolves switches between adjacent large
        // loadings. Shift only when every subtraction is exact (FastTwoSum).
        if let Some(&b) = loads.first()
            && b > 0.
            && loads.iter().all(|&h| h - (h - b) == b)
        {
            for h in &mut loads {
                *h -= b;
            }
        }
        let rows: Vec<Row> = all
            .into_iter()
            .map(|group| group.into_iter().map(|(k, v)| (keys[&k], v)).collect())
            .collect();
        let empty = Vec::new();
        let cash = rows
            .iter()
            .map(|r| Difference::new(r, &empty))
            .collect::<Vec<_>>();
        let base = rows
            .iter()
            .map(|r| Difference::new(&rows[best], r))
            .collect::<Vec<_>>();
        let residual_mean = precise[best].diff(&common);
        let benchmark = precise.swap_remove(best);
        Ok(Self {
            loads,
            rows,
            common,
            means,
            benchmark,
            residual_mean,
            best,
            base,
            cash,
            pairs: BTreeMap::new(),
        })
    }
    fn panel(&mut self, l: f64, r: f64, id: usize) -> Result<Panel> {
        let p = CellData {
            l,
            r,
            full: l == f64::NEG_INFINITY && r == f64::INFINITY,
            loads: &self.loads,
            prob: self.loads.iter().map(|&h| mass(l, r, h)).collect(),
        };
        let (mut who, mut pick) = (self.best, Ball::default());
        for (i, d) in self.base.iter().enumerate() {
            let v = if p.full { d.total } else { d.moment(&p) };
            if cmp(v.mid, pick.mid).is_gt() {
                who = i;
                pick = v;
            }
        }
        let mut gap = W::ZERO;
        for (i, row) in self.rows.iter().enumerate() {
            if i == who {
                continue;
            }
            let d = if who == self.best {
                &self.base[i]
            } else {
                let entry = self.pairs.entry((who, i));
                match entry {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        e.insert(Difference::new(&self.rows[who], row))
                    }
                }
            };
            gap = up(gap + d.regret(&p));
        }
        let cash = self.cash[who].moment(&p);
        if ![cash.mid, cash.rad, pick.mid, pick.rad, gap]
            .iter()
            .all(|v| v.hi.is_finite())
        {
            return Err(GaussianEnvelopeError::Numerical);
        }
        Ok(Panel {
            l,
            r,
            cash,
            quality: pick,
            gap,
            id,
        })
    }
    fn split(&self, l: f64, r: f64) -> Option<f64> {
        let s = if l == f64::NEG_INFINITY {
            if r == f64::INFINITY {
                0.
            } else {
                let i = self.loads.partition_point(|h| -*h >= r);
                if i < self.loads.len() {
                    -self.loads[(i + self.loads.len() - 1) / 2]
                } else {
                    r - r.abs().max(4.)
                }
            }
        } else if r == f64::INFINITY {
            l + l.abs().max(4.)
        } else {
            l * 0.5 + r * 0.5
        };
        (s.is_finite() && l < s && s < r).then_some(s)
    }
}

// Round the final quote, then measure its residual against the *exact*
// common/baseline cash. A large common balance must not erase a small switch.
fn report(base: &Cash, v: Ball) -> Option<(f64, W)> {
    let mut mid = base.clone();
    mid.add_wide(w(v.mid.hi).scale_exp2(v.mid.exp2));
    mid.add_wide(w(v.mid.lo).scale_exp2(v.mid.exp2));
    let p = mid.rounded();
    if !p.is_finite() {
        return None;
    }
    mid.add(-p);
    let residual = mid.ball();
    Some((p, up(abs(residual.mid) + residual.rad + v.rad)))
}
/// Integrates `min_i [constant_i + Σ m exp(−hZ−h²/2)]`, Z standard normal.
/// The bound covers the reported index and quality discount in amount units,
/// not the probability of selecting an issue. Infinite tails are included.
pub fn gaussian_lower_envelope(
    profiles: &[GaussianExponentialProfile],
    options: GaussianEnvelopeOptions,
) -> Result<GaussianEnvelopeResult> {
    if profiles.is_empty()
        || options.max_intervals == 0
        || !(options.abs_tolerance.is_finite() && options.abs_tolerance > 0.)
    {
        return Err(GaussianEnvelopeError::InvalidInput);
    }
    let mut b = Basket::new(profiles)?;
    let (mut exact_r, mut exact_q) = (Ball::default(), Ball::default());
    let mut heap = BinaryHeap::new();
    let mut count = 1usize;
    let push = |p: Panel, r: &mut Ball, q: &mut Ball, heap: &mut BinaryHeap<Panel>| {
        if p.gap.is_zero() {
            *r = r.plus(p.cash);
            *q = q.plus(p.quality);
        } else {
            heap.push(p);
        }
    };
    push(
        b.panel(f64::NEG_INFINITY, f64::INFINITY, 0)?,
        &mut exact_r,
        &mut exact_q,
        &mut heap,
    );
    loop {
        let (mut r, mut q, mut g) = (exact_r, exact_q, W::ZERO);
        for p in &heap {
            r = r.plus(p.cash);
            q = q.plus(p.quality);
            g = up(g + p.gap);
        }
        let half = g * 0.5;
        let uncertainty = Ball {
            mid: half,
            rad: half,
        };
        r = r.minus(uncertainty);
        q = q.plus(uncertainty);
        let negative = |v: Ball| Ball {
            mid: -v.mid,
            rad: v.rad,
        };
        let estimates = if cmp(r.rad, q.rad).is_lt() {
            (report(&b.common, r), report(&b.residual_mean, negative(r)))
        } else {
            (
                report(&b.benchmark, negative(q)),
                report(&Cash::default(), q),
            )
        };
        if let (Some((price, pe)), Some((discount, de))) = estimates {
            let e = max(pe, de);
            let mut error_bound = e.to_f64();
            if cmp(w(error_bound), e).is_lt() {
                error_bound = error_bound.next_up();
            }
            if error_bound <= options.abs_tolerance {
                return Ok(GaussianEnvelopeResult {
                    value: if price == 0. { 0. } else { price },
                    error_bound,
                    quality_discount: discount.max(0.),
                    means: b.means,
                    intervals: count,
                });
            }
        }
        if heap.is_empty() {
            return Err(GaussianEnvelopeError::Numerical);
        }
        if options.max_intervals.saturating_sub(count) < 2 {
            return Err(GaussianEnvelopeError::WorkLimit);
        }
        // Recompute total error periodically rather than subtracting nearly
        // equal global width estimates near convergence.
        for _ in 0..(count / 8).clamp(1, 64) {
            if options.max_intervals.saturating_sub(count) < 2 {
                break;
            }
            let Some(p) = heap.pop() else {
                break;
            };
            let m = b.split(p.l, p.r).ok_or(GaussianEnvelopeError::Numerical)?;
            for (l, r) in [(p.l, m), (m, p.r)] {
                let p = b.panel(l, r, count)?;
                count += 1;
                push(p, &mut exact_r, &mut exact_q, &mut heap);
            }
        }
    }
}
