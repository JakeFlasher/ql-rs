//! Remote cash regions: exact lognormal hinge expectations and bounded convex rollback.
use super::{Hull, Jet, Line, Res, Stage, Terminal, bad, choose, logratio, w};
use crate::{DatedEquityMarket, PdeError};
use ql_ad::ScaledJetCoeff as Wide;
use ql_time::Date;
use ql_vol::black76_with_difference;
// An affine upper envelope has a static portfolio of convex Black hinges.
// Use Mills ratios where an unscaled tail probability could round to zero
// before meeting the cash slope or the (possibly very large) forward.
pub(super) fn time_value(x: f64, k: f64, sd: f64, d1: f64, a: f64) -> f64 {
    let d2 = d1 - sd;
    let z = if x <= k { -d1 } else { d2 };
    if z < 8. {
        return a * black76_with_difference(x, k, x - k, sd, 1., x <= k);
    }
    let diff = ql_math::scaled_normal_mills_drop(z, sd);
    (w(a) * x * Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * d1 * d1) * diff)
        .to_f64()
}

#[derive(Clone, Copy)]
struct Moment {
    u: f64,
    sd: f64,
}
impl Moment {
    fn at(self, z: f64) -> f64 {
        let move_log = self.sd * (z - self.sd / 2.);
        let y = self.u * move_log.exp();
        if y > 0. && y.is_finite() {
            y
        } else {
            (self.u.ln() + move_log).exp()
        }
    }
    fn z(self, k: f64) -> f64 {
        logratio(k, self.u) / self.sd + self.sd / 2.
    }
}

fn switches(first: &Hull, last: &Hull, root: Moment, between: f64, lo: f64, hi: f64) -> Vec<f64> {
    let mut breaks = vec![lo, hi];
    for (i, &(k, f)) in first.0.iter().enumerate() {
        let zl = if k == 0. { lo } else { root.z(k).max(lo) };
        let zr = first.0.get(i + 1).map_or(hi, |(j, _)| root.z(*j).min(hi));
        if zl >= zr {
            continue;
        }
        let gap = |z| {
            let x = root.at(z);
            let d = last.0[last.index(x)].1;
            let v = last.parts(x, between);
            (((f.c - d.c) + w(x) * (f.m - d.m)).to_f64() - v.p, f.m - v.d)
        };
        let bisect = |mut a: f64, mut b: f64, test: &dyn Fn(f64) -> bool| {
            for _ in 0..60 {
                let m = 0.5 * (a + b);
                if test(m) { b = m } else { a = m }
            }
            0.5 * (a + b)
        };
        let peak = if f.m >= last.0.last().unwrap().1.m {
            zr
        } else if f.m <= last.0[0].1.m || gap(zl).1 <= 0. {
            zl
        } else if gap(zr).1 >= 0. {
            zr
        } else {
            bisect(zl, zr, &|z| gap(z).1 <= 0.)
        };
        breaks.extend([zl, peak, zr]);
        if gap(peak).0 > 0. {
            if gap(zl).0 < 0. {
                breaks.push(bisect(zl, peak, &|z| gap(z).0 > 0.));
            }
            if gap(zr).0 < 0. {
                breaks.push(bisect(peak, zr, &|z| gap(z).0 <= 0.));
            }
        }
    }
    breaks
}
// With only the locks as payoffs, one step of early-exercise premium is
// the positive part of an affine lock minus a convex Black continuation.
// Its positive set within each active lock segment is an interval. Split at
// the peak and its roots; a rare, narrow switching region must not be missed.
fn two_locks(first: &Hull, last: &Hull, root: Moment, between: f64, total: f64) -> Res<Jet> {
    if first.0.len().saturating_mul(last.0.len()) > 16_384 {
        return Err(PdeError::SolverFailed(
            "remote shout integration work limit",
        ));
    }
    let base = last.expected(root.u, total.sqrt());
    let lo = -56.;
    let hi = 56. + root.sd;
    if hi > 250. || !root.at(hi).is_finite() || root.at(lo) <= 0. {
        return Err(bad());
    }
    let mut breaks = switches(first, last, root, between, lo, hi);
    for &(k, _) in &last.0 {
        if k > 0. {
            let z = root.z(k);
            if lo < z && z < hi {
                breaks.push(z)
            }
        }
    }
    breaks.sort_unstable_by(f64::total_cmp);
    breaks.dedup();
    let mut vals = [base.p, base.d, base.g].map(w);
    let mut errors = [Wide::ZERO; 3];
    let inv = w(1.) / root.sd / root.u;
    let scales = [w(1.), inv, inv * inv];
    let rule = ql_math::quadrature::gauss_legendre(24);
    let coarse = ql_math::quadrature::gauss_legendre(16);
    for ab in breaks.windows(2) {
        let n = (ab[1] - ab[0]).ceil().max(1.) as usize;
        let width = (ab[1] - ab[0]) / n as f64;
        for i in 0..n {
            let mid = width.mul_add(i as f64 + 0.5, ab[0]);
            let calc = |z: f64| -> Wide {
                let x = root.at(z);
                let a = first.0[first.index(x)].1;
                let b = last.0[last.index(x)].1;
                let gain = ((a.c - b.c) + w(x) * (a.m - b.m)).to_f64() - last.parts(x, between).p;
                if gain > 0. {
                    w(gain)
                        * Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * z * z)
                } else {
                    Wide::ZERO
                }
            };
            let panel = |rule: &ql_math::quadrature::GaussLegendreRule| {
                let mut sums = [Wide::ZERO; 3];
                for (&q, &wt) in rule.nodes().iter().zip(rule.weights()) {
                    let z = (width * 0.5).mul_add(q, mid);
                    let mass = calc(z) * (wt * width * 0.5);
                    let scores = [1., z, z.mul_add(z, -1.) - z * root.sd];
                    for j in 0..3 {
                        sums[j] = sums[j] + mass * scores[j];
                    }
                }
                sums
            };
            let full = panel(&rule);
            let small = panel(&coarse);
            for j in 0..3 {
                vals[j] = vals[j] + full[j] * scales[j];
                let e = (full[j] - small[j]) * scales[j];
                errors[j] = errors[j] + if e.hi < 0. { -e } else { e };
            }
        }
    }
    let vals = vals.map(Wide::to_f64);
    if (0..3).any(|j| !small(errors[j], vals[j], 1e-8)) {
        return Err(PdeError::SolverFailed("remote shout integration"));
    }
    let j = Jet {
        p: vals[0],
        d: vals[1],
        g: vals[2],
    };
    // Positive exercise gain is bounded by the first affine lock. Check the
    // unintegrated tails in their cash and two tilted-score units as well.
    let slope = first.0.iter().map(|(_, l)| l.m.abs()).fold(0., f64::max);
    let offset = first
        .0
        .iter()
        .map(|(_, l)| l.c.to_f64().abs())
        .fold(0., f64::max);
    let tail = Wide::from_log_product(2., ql_math::normal_log_cdf(lo + ETA));
    let lost = (w(root.u) * slope * Wide::from_log_product(1., ETA * root.sd) + w(offset))
        * tail
        * (0.5 * ETA * ETA).exp();
    if !small(lost, j.p, 1e-10) || !score_ok(lost, root.u, root.sd, j, 1e-7) {
        return Err(PdeError::SolverFailed("unresolved remote shout tail"));
    }
    Ok(j)
}

pub(super) fn landmarks(term: Terminal, lines: impl Iterator<Item = Line>, u0: f64) -> Vec<f64> {
    let mut anchors = vec![u0];
    let mut add = |k: f64| {
        if k > 0. && k.is_finite() {
            anchors.push(k)
        }
    };
    add(term.k.to_f64());
    for l in lines {
        if l.m != 0. {
            add((-l.c / l.m).to_f64());
        }
        let a = 1. - term.w * l.m;
        if a != 0. {
            add(((term.k + l.c * term.w) / a).to_f64());
        }
    }
    anchors.sort_unstable_by(f64::total_cmp);
    anchors.dedup();
    anchors
}

// Under the first lognormal transition, exponential tilts bound |Z| and
// |Z²−1−sZ|. Apply independently to the cash, delta and gamma scales.
pub(super) const ETA: f64 = 0.25;
pub(super) fn small(b: Wide, x: f64, tol: f64) -> bool {
    if x == 0. {
        b.to_f64() == 0.
    } else {
        (b / w(x.abs())).to_f64() <= tol
    }
}
pub(super) fn score_ok(tilted: Wide, u: f64, s: f64, j: Jet, tol: f64) -> bool {
    let dp = tilted / ETA / s / u;
    let gp = tilted * (2. / (ETA * ETA) + 1. + s / ETA) / s / s / u / u;
    small(dp, j.d, tol) && small(gp, j.g, tol)
}

#[derive(Clone, Copy)]
struct Mesh<'a> {
    u: f64,
    term: Terminal,
    m: &'a DatedEquityMarket,
    total: f64,
    nx: usize,
}
pub(super) fn solve(
    u: f64,
    term: Terminal,
    m: &DatedEquityMarket,
    stages: Vec<Stage>,
    total: f64,
    anchors: Vec<f64>,
    nx: usize,
) -> Res<(Jet, usize, usize)> {
    let mesh = Mesh {
        u,
        term,
        m,
        total,
        nx,
    };
    let sd = total.sqrt();
    let s = stages[0].pre.sqrt();
    let lower = stages
        .iter()
        .map(|g| g.h.expected(u, g.pre.sqrt()).p)
        .fold(0., f64::max);
    // For any policy max(L,I_T)−L lies in [0,I_T]. Tilted asset/cash digitals
    // majorize the omitted terminal exposure before exponentiation/rounding.
    let cap = |log_shift: f64| {
        let f = w(u) * Wide::from_log_product(1., log_shift);
        if term.k.hi <= 0. {
            return if term.w > 0. { f - term.k } else { Wide::ZERO };
        }
        let d1 =
            (u.ln() - ql_math::scaled_math::scaled_ln(term.k).to_f64() + log_shift) / sd + 0.5 * sd;
        let (amount, z) = if term.w > 0. {
            (f, d1)
        } else {
            (term.k, sd - d1)
        };
        amount * Wide::from_log_product(1., ql_math::normal_log_cdf(z))
    };
    if lower > 0. && small(cap(0.), lower, 1e-12) {
        let tilted = (cap(ETA * s) + cap(-ETA * s)) * (0.5 * (0.5 * ETA * ETA).exp());
        if let Ok(result) = locks(mesh, stages.clone())
            && score_ok(tilted, u, s, result.0, 1e-8)
        {
            return Ok(result);
        }
    }
    envelope(mesh, stages, anchors, false)
}
fn locks(mesh: Mesh<'_>, mut stages: Vec<Stage>) -> Res<(Jet, usize, usize)> {
    let u = mesh.u;
    let m = mesh.m;
    // Jensen: a later identical (or larger, same-slope) lock dominates
    // a current one for the lock-only martingale payoff.
    let mut j = stages.len() - 1;
    while j > 0 {
        if stages[j - 1].h.0.iter().all(|(_, l)| {
            l.m == 0. && l.c.is_zero()
                || stages[j]
                    .h
                    .0
                    .iter()
                    .any(|(_, b)| l.m == b.m && (b.c - l.c).hi >= 0.)
        }) {
            stages.remove(j - 1);
        }
        j -= 1;
    }
    let last = stages.last().unwrap();
    if stages.len() == 1 {
        return Ok((last.h.expected(u, last.pre.sqrt()), 0, 0));
    }
    if stages.len() == 2 {
        let a = &stages[0];
        return Ok((
            two_locks(
                &a.h,
                &last.h,
                Moment {
                    u,
                    sd: a.pre.sqrt(),
                },
                m.variance.variance_increment(a.date, last.date)?.sqrt(),
                last.pre,
            )?,
            0,
            1,
        ));
    }
    envelope(mesh, stages, vec![u], true)
}
fn envelope(
    mesh: Mesh<'_>,
    stages: Vec<Stage>,
    mut anchors: Vec<f64>,
    bare: bool,
) -> Res<(Jet, usize, usize)> {
    let Mesh {
        u,
        term,
        m,
        total,
        nx,
    } = mesh;
    // Global convex bracketing: tangents are lower supports and chords
    // majorize between sample points. Beyond the grid use a bound on the
    // limiting stock slope, not a zero boundary on a remote cash region.
    let work_error =
        || PdeError::SolverFailed("remote shout envelope not resolved; refine spatial grid");
    for s in &stages {
        anchors.extend(s.h.0.iter().map(|(k, _)| *k).filter(|k| *k > 0.));
    }
    let first = stages[0].pre;
    let span = (if bare { 3. } else { 8. }) * total.sqrt() + 0.25;
    let lower = anchors.iter().copied().fold(u, f64::min).ln() - span;
    let upper = anchors.iter().copied().fold(u, f64::max).ln() + span;
    let mut knots: Vec<_> = (0..nx)
        .map(|i| (lower + (upper - lower) * i as f64 / (nx - 1) as f64).exp())
        .collect();
    knots.extend(anchors);
    knots.sort_unstable_by(f64::total_cmp);
    knots.dedup();
    if knots[0] <= 0. || !knots.last().unwrap().is_finite() {
        return Err(work_error());
    }
    let count = knots.len();
    let n = stages.len();
    let mut next: Option<(Date, Hull, Hull)> = None;
    let mut max_slope = 0.0_f64;
    let mut zero = 0.0_f64;
    let mut work = 0usize;
    for s in stages.into_iter().rev() {
        let linear = bare || s.post == 0.;
        let mut slope = s.h.0.last().unwrap().1.m;
        if !linear && term.w > 0. {
            slope += 1.;
        }
        max_slope = max_slope.max(slope);
        zero = zero.max(s.h.slopes(0.).0);
        if !linear {
            zero = zero.max((-term.k * term.w).to_f64());
        }
        if next.is_none() && linear {
            next = Some((s.date, Hull(s.h.0.clone()), s.h));
            continue;
        }
        let sd = if let Some((date, lo, hi)) = &next {
            work = work.saturating_add(count.saturating_mul(lo.0.len().saturating_add(hi.0.len())));
            if work > 25_000_000 {
                return Err(work_error());
            }
            m.variance.variance_increment(s.date, *date)?.sqrt()
        } else {
            0.
        };
        let mut extra = Vec::new();
        if linear && let Some((_, a, b)) = &next {
            let at = Moment {
                u,
                sd: s.pre.sqrt(),
            };
            let (lo, hi) = (at.z(knots[0]), at.z(*knots.last().unwrap()));
            for h in [a, b] {
                extra.extend(
                    switches(&s.h, h, at, sd, lo, hi)
                        .into_iter()
                        .map(|z| at.at(z)),
                );
            }
        }
        let mut nodes = knots.clone();
        nodes.extend(
            extra
                .into_iter()
                .filter(|x| *x >= knots[0] && *x <= *knots.last().unwrap()),
        );
        nodes.sort_unstable_by(f64::total_cmp);
        nodes.dedup();
        let mut low = s.h.0.iter().map(|(_, l)| *l).collect::<Vec<_>>();
        let mut high = Vec::with_capacity(count + 1);
        let (mut prev, mut prev_value) = (0., zero);
        for &x in &nodes {
            let immediate = if linear {
                s.h.expected(x, 0.)
            } else {
                term.with_lock(x, &s.h, s.post.sqrt())
            };
            let (l, v) = if let Some((_, a, b)) = &next {
                (
                    choose(immediate, a.expected(x, sd)),
                    immediate.p.max(b.expected(x, sd).p),
                )
            } else {
                (immediate, immediate.p)
            };
            if !l.p.is_finite() || !l.d.is_finite() || !v.is_finite() {
                return Err(work_error());
            }
            low.push(Line {
                m: l.d,
                c: w(l.p) - w(x) * l.d,
            });
            let slope = (v - prev_value) / (x - prev);
            if !slope.is_finite() {
                return Err(work_error());
            }
            high.push(Line {
                m: slope,
                c: w(prev_value) - w(prev) * slope,
            });
            prev = x;
            prev_value = v;
        }
        high.push(Line {
            m: max_slope,
            c: w(prev_value) - w(prev) * max_slope,
        });
        next = Some((s.date, Hull::new(low), Hull::new(high)));
    }
    let (_, lo, hi) = next.unwrap();
    let a = lo.expected(u, first.sqrt());
    let b = hi.expected(u, first.sqrt());
    let gap = (b.p - a.p).abs();
    if !gap.is_finite() || gap > 0.005 * a.p {
        return Err(work_error());
    }
    let estimate = Jet {
        p: 0.5 * a.p + 0.5 * b.p,
        d: 0.5 * a.d + 0.5 * b.d,
        g: 0.5 * a.g + 0.5 * b.g,
    };
    let s = first.sqrt();
    let width = |shift: f64| {
        let x = u * shift.exp();
        (hi.expected(x, s).p - lo.expected(x, s).p).abs()
    };
    // Midpoint error is at most half the convex envelope separation.
    let tilted = (w(width(ETA * s)) + w(width(-ETA * s))) * (0.25 * (0.5 * ETA * ETA).exp());
    if !score_ok(tilted, u, s, estimate, 0.10) {
        return Err(work_error());
    }
    Ok((estimate, count, n))
}
