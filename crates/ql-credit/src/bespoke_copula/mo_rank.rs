//! Cause-specific rank cash in the hierarchical shock copula. Operational hazard
//! clocks are affine between the supplied endpoints, not re-sampled by interval.
use super::{
    BespokeCopulaError as E, FactorCopulaFamily, MoLayout, MoMarks, MoSetup, prepare_marshall_olkin,
};
use ql_ad::{Real, ScaledJetCoeff as W, TapeScope};
use ql_math::MarshallOlkinCopula;
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};
use std::{cmp::Ordering, collections::BTreeMap};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum MoRankSettlement {
    /// Interval-wide marginal default weighted LGD; not name-specific settlement.
    #[default]
    LegacyMarginalAverage,
    /// Earlier issuer slice position receives the earlier rank in a simultaneous default.
    IssuerOrder,
    /// Independent uniform order within the *actual simultaneous* block.
    UniformTie,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cause {
    Idio,
    Sector,
    System,
}
fn zero<T: Real>(v: T) -> bool {
    v.val() == 0. && !v.has_nonzero_derivative_lanes()
}
fn invalid() -> E {
    E::InvalidInput("invalid Marshall-Olkin rank interval")
}
fn risk() -> E {
    E::InvalidInput("unidentified Marshall-Olkin risk on coincident operational clocks")
}

// Resolve near contacts in the supplied probability units. An exact common
// operational clock is a tie, whereas a single shared endpoint is not.
fn separation<T: Real>(
    q: &[T],
    marks: &[MoMarks<T>],
    mo: &MoSetup<T>,
    i: usize,
    j: usize,
) -> Result<W, E> {
    let (a, b) = (marks[i].private, marks[j].private);
    let delta = a.val() - b.val();
    if delta.is_normal() && delta.abs() > 1e-8 * a.val().max(b.val()) {
        return Ok(W::from_f64(delta));
    }
    let s = |k: usize| mo.sec_intensities[mo.sec_assignments[k]];
    let (p, r) = (q[i], q[j]);
    if p.val() == r.val() && (p.val() == 0. || s(i).val() == s(j).val()) {
        let same_prob = p.same_value_and_risk(&r);
        let same_rate = p.val() == 0. || s(i).same_value_and_risk(&s(j));
        if same_prob && same_rate {
            return Ok(W::ZERO);
        }
        // A transverse perturbation remains transverse even if dividing
        // by the squared total rate rounds its clock derivative to zero.
        if same_prob || same_rate {
            return Err(risk());
        }
    }
    let actual = MarshallOlkinCopula::operational_clock_difference(
        p.val(),
        r.val(),
        mo.sys_intensity.val(),
        s(i).val(),
        s(j).val(),
    )
    .map_err(|_| risk())?;
    if actual.is_zero() && (a - b).has_nonzero_derivative_lanes() {
        return Err(risk());
    }
    Ok(actual)
}

// The crossing is a ratio of two signed clock gaps. Cancel the smaller
// total rate at both endpoints before differentiating. In particular a
// common rate has no influence on the crossing of same-sector names.
fn crossing<T: Real>(
    q0: &[T],
    q1: &[T],
    d: [W; 2],
    mo: &MoSetup<T>,
    i: usize,
    j: usize,
) -> Result<T, E> {
    let (a, b) = (
        mo.sec_intensities[mo.sec_assignments[i]],
        mo.sec_intensities[mo.sec_assignments[j]],
    );
    let t = (d[0] / (d[0] - d[1])).to_f64();
    let same = a.same_value_and_risk(&b);
    let common = mo.sys_intensity;
    if ![q0[i], q0[j], q1[i], q1[j]]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
        && (same
            || ![common, a, b]
                .iter()
                .any(Real::has_nonzero_derivative_lanes))
    {
        return Ok(T::from_f64(t));
    }
    let delta = |q: &[T]| {
        let (p, r) = (q[i], q[j]);
        let gap = if p.val() >= r.val() {
            ((p - r) / (T::one() - p)).ln_1p()
        } else {
            -((r - p) / (T::one() - r)).ln_1p()
        };
        if same {
            return gap;
        }
        let (base, rate) = if a.val() >= b.val() { (p, a) } else { (r, b) };
        gap + ql_math::scaled_math::mul_ratio(-(-base).ln_1p(), b - a, T::one() + common + rate)
    };
    let scale = W::from_f64(1.) + W::from_f64(common.val()) + W::from_f64(a.val().min(b.val()));
    let [l, r] = d.map(|v| v * scale);
    let inv = W::from_f64(1.) / (l - r);
    let d2 = inv * inv;
    let d3 = d2 * inv;
    let cut = T::lift_jet2_fn(
        &[delta(q0), delta(q1)],
        t,
        |i| [-r * d2, l * d2][i],
        |i, j| match (i, j) {
            (0, 0) => r * d3 * 2.,
            (1, 1) => l * d3 * 2.,
            _ => -(l + r) * d3,
        },
    );
    if cut.all_lanes_finite() {
        Ok(cut)
    } else {
        Err(risk())
    }
}

struct Clock<'a, T: Real> {
    start: &'a [MoMarks<T>],
    increment: &'a [MoMarks<T>],
    trigger: &'a [MoMarks<T>],
    mo: &'a MoSetup<T>,
    lgd: &'a [T],
    rank: usize,
    uniform: Option<GaussLegendreRule>,
    close: BTreeMap<(usize, usize), [W; 2]>,
}
impl<T: Real> Clock<'_, T> {
    fn gap(&self, i: usize, j: usize) -> Option<[W; 2]> {
        if i > j {
            self.close.get(&(i, j)).copied()
        } else {
            self.close.get(&(j, i)).map(|d| [-d[0], -d[1]])
        }
    }
    fn aligned(&self, i: usize, j: usize) -> bool {
        if let Some(d) = self.gap(i, j) {
            d[0].is_zero() && d[1].is_zero()
        } else {
            self.start[i].private.val() == self.start[j].private.val()
                && self.mo.marks[i].private.val() == self.mo.marks[j].private.val()
        }
    }
    fn compare(&self, i: usize, j: usize, u: f64) -> Ordering {
        if let Some([a, b]) = self.gap(i, j) {
            return (a * (1. - u) + b * u)
                .hi
                .partial_cmp(&0.)
                .unwrap_or(Ordering::Equal);
        }
        let a = self.start[i].private.val() - self.start[j].private.val();
        let b = self.mo.marks[i].private.val() - self.mo.marks[j].private.val();
        (a * (1. - u) + b * u)
            .partial_cmp(&0.)
            .unwrap_or(Ordering::Equal)
    }
    fn layout(&self, mid: f64) -> MoLayout {
        let n = self.start.len();
        let mut order: Vec<_> = (0..n).collect();
        let grouped = zero(self.mo.sys_intensity) && !self.close.is_empty();
        order.sort_by(|&i, &j| {
            if grouped && self.mo.sec_assignments[i] != self.mo.sec_assignments[j] {
                self.mo.sec_assignments[i].cmp(&self.mo.sec_assignments[j])
            } else {
                self.compare(i, j, mid)
            }
        });
        MoLayout::new(
            order,
            &self.mo.sec_assignments,
            self.mo.sec_intensities.len(),
        )
    }
    fn flux(&self, layout: &MoLayout, u: T) -> [T; 2] {
        let MoLayout {
            order,
            pos,
            sectors,
        } = layout;
        let n = order.len();
        let x: Vec<_> = (0..n)
            .map(|i| self.start[i].advance(self.increment[i], u))
            .collect();
        let probs: Vec<_> = x
            .iter()
            .map(|m| ((-m.private).exp(), -(-m.private).exp_m1()))
            .collect();
        let mut cash = T::zero();
        let mut trigger = T::zero();
        for i in 0..n {
            let gi = self.mo.sec_assignments[i];
            let sys = self.mo.sys_intensity;
            let dx = self.trigger[i];
            if zero(dx.hazard) {
                continue;
            }
            // The first cause's density is survival times its own hazard
            // increment. Keep this product in the units of the paying clock.
            let survival = (-x[i].hazard).exp();
            for (cause, change) in [
                (Cause::Idio, dx.private),
                (Cause::Sector, dx.sector),
                (Cause::System, dx.system),
            ] {
                if zero(change) {
                    continue;
                }
                let bands = |members: &[usize],
                             driver: Cause,
                             lam: T,
                             floor: Option<usize>,
                             fixed: bool| {
                    if fixed || zero(lam) {
                        return vec![(n, T::one())];
                    }
                    let at = |i: usize| {
                        if driver == Cause::System {
                            x[i].system
                        } else {
                            x[i].sector
                        }
                    };
                    let distance = |to: usize, from: Option<usize>| {
                        let Some(j) = from else { return at(to) };
                        let delta = at(to) - at(j);
                        if let Some([a, b]) = self.gap(to, j) {
                            let d = (a * (1. - u.val()) + b * u.val()) * lam.val();
                            (delta - delta.val()) + d.to_f64()
                        } else {
                            delta
                        }
                    };
                    let mut v = Vec::new();
                    let mut last = floor;
                    let mut alive = T::one();
                    for &j in members {
                        if j == i || floor.is_some_and(|s| pos[j] <= pos[s] || self.aligned(j, s)) {
                            continue;
                        }
                        let d = distance(j, last);
                        let mass = alive * (-(-d).exp_m1());
                        if !zero(mass) {
                            v.push((pos[j], mass))
                        }
                        alive = (-distance(j, floor)).exp();
                        last = Some(j);
                    }
                    v.push((n, alive));
                    v
                };
                let system = bands(order, Cause::System, sys, Some(i), cause == Cause::System);
                let sector: Vec<_> = sectors
                    .iter()
                    .enumerate()
                    .filter_map(|(g, row)| {
                        let positions: Vec<_> = row
                            .iter()
                            .copied()
                            .filter(|&j| j != i)
                            .map(|j| pos[j])
                            .collect();
                        if positions.is_empty() {
                            return None;
                        }
                        let mut weights = vec![T::zero(); positions.len() + 1];
                        let forced = cause == Cause::Sector && g == gi;
                        for (cut, w) in bands(
                            row,
                            Cause::Sector,
                            self.mo.sec_intensities[g],
                            (g == gi).then_some(i),
                            forced,
                        ) {
                            weights[positions.partition_point(|&j| j < cut)] += w;
                        }
                        Some((positions, weights, forced || cause == Cause::System))
                    })
                    .collect();
                let tied = |j: usize| {
                    j != i
                        && self.aligned(i, j)
                        && (cause == Cause::System
                            || cause == Cause::Sector && self.mo.sec_assignments[j] == gi)
                };
                let uniform = self.uniform.as_ref().filter(|_| (0..n).any(tied));
                let count = |q: f64| {
                    let mut tables = Vec::with_capacity(sector.len());
                    for (positions, weights, fixed) in &sector {
                        let probs: Vec<_> = positions
                            .iter()
                            .map(|&k| {
                                let j = order[k];
                                if *fixed && !self.aligned(i, j) && k > pos[i] {
                                    (T::zero(), T::one())
                                } else if tied(j) {
                                    let u = if uniform.is_some() {
                                        q
                                    } else {
                                        f64::from(j < i)
                                    };
                                    (probs[j].0 * (1. - u), probs[j].0 * u + probs[j].1)
                                } else {
                                    probs[j]
                                }
                            })
                            .collect();
                        tables.push((positions, sector_counts(self.rank, &probs, weights)));
                    }
                    let mut prob = T::zero();
                    for &(global, wp) in &system {
                        let mut all = vec![T::zero(); self.rank];
                        all[0] = T::one();
                        for (positions, table) in &tables {
                            let cnt = positions.partition_point(|&j| j < global);
                            let acc = &table[cnt];
                            let deg = (self.rank - 1).min(positions.len());
                            for k in (0..self.rank).rev() {
                                all[k] = (0..=k.min(deg))
                                    .fold(T::zero(), |z, l| z + acc[l] * all[k - l]);
                            }
                        }
                        prob += wp * all[self.rank - 1];
                    }
                    prob
                };
                let prob = if let Some(rule) = uniform {
                    rule.nodes()
                        .iter()
                        .zip(rule.weights())
                        .fold(T::zero(), |s, (&z, &w)| {
                            s + count(0.5 * (z + 1.)) * (w * 0.5)
                        })
                } else {
                    count(0.)
                };
                let event = change * survival * prob;
                trigger += event;
                cash += event * self.lgd[i];
            }
        }
        [cash, trigger]
    }
}

// If the systemic mark leaves m names unforced and the sector mark leaves j,
// precisely the min(m,j) prefix retains its Bernoulli law. One prefix scan
// supplies every conditional sector count distribution without enumerating pairs.
fn sector_counts<T: Real>(rank: usize, probs: &[(T, T)], weights: &[T]) -> Vec<Vec<T>> {
    let n = probs.len();
    let mut surv = weights.to_vec();
    for i in (0..n).rev() {
        surv[i] = surv[i] + surv[i + 1];
    }
    let mut cum = vec![T::zero(); rank];
    let mut bern = cum.clone();
    bern[0] = T::one();
    let mut table = Vec::with_capacity(n + 1);
    for m in 0..=n {
        let forced = n - m;
        let mut current = cum.clone();
        for k in forced..rank.min(n + 1) {
            let p = bern[k - forced];
            current[k] += surv[m] * p;
            cum[k] += weights[m] * p;
        }
        table.push(current);
        if let Some(&(a, p)) = probs.get(m) {
            for k in (1..rank.min(m + 2)).rev() {
                bern[k] = a.mul_add(bern[k], p * bern[k - 1]);
            }
            bern[0] *= a;
        }
    }
    table
}
pub(super) fn interval<T: Real>(
    q0: &[T],
    q1: &[T],
    copula: &FactorCopulaFamily<T>,
    rank: usize,
    lgd: &[T],
    tie: MoRankSettlement,
) -> Result<(T, T), E> {
    let FactorCopulaFamily::MarshallOlkin {
        systemic_intensity,
        sector_intensities,
        sector_assignments,
    } = copula
    else {
        return Err(invalid());
    };
    let n = q0.len();
    if n == 0
        || q1.len() != n
        || lgd.len() != n
        || rank == 0
        || rank > n
        || tie == MoRankSettlement::LegacyMarginalAverage
        || lgd.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.)
        || q0.iter().zip(q1).any(|(a, b)| {
            !a.all_lanes_finite()
                || !b.all_lanes_finite()
                || a.val() < 0.
                || b.val() < a.val()
                || b.val() >= 1.
        })
    {
        return Err(invalid());
    }
    let mo = prepare_marshall_olkin(
        q1,
        *systemic_intensity,
        sector_intensities,
        sector_assignments,
    )?;
    let mut start = Vec::with_capacity(n);
    let mut increment = Vec::with_capacity(n);
    for (i, (&a, &b)) in q0.iter().zip(q1).enumerate() {
        start.push(mo.clocks(i, -(-a).ln_1p())?);
        // Keep a small change between large cumulative hazards.
        let dh = ((b - a) / (T::one() - b)).ln_1p();
        increment.push(mo.clocks(i, dh)?);
    }
    let steep = increment.iter().map(|m| m.hazard.val()).sum::<f64>();
    // Integrate small cause probabilities before rounding individual
    // quadrature terms to subnormals. The clocks themselves stay unchanged.
    let scaled;
    let (trigger, scale) = if steep < 1e-140 && steep > 0. {
        let scale = 2.0_f64.powi(512);
        scaled = increment
            .iter()
            .enumerate()
            .map(|(i, m)| mo.clocks(i, m.hazard * scale))
            .collect::<Result<Vec<_>, _>>()?;
        (&scaled, scale)
    } else {
        (&increment, 1.)
    };
    let mut frame = Clock {
        trigger,
        increment: &increment,
        start: &start,
        mo: &mo,
        lgd,
        rank,
        uniform: (tie == MoRankSettlement::UniformTie).then(|| gauss_legendre(n.div_ceil(2))),
        close: BTreeMap::new(),
    };
    let mut cuts = vec![T::zero(), T::one()];
    for i in 0..n {
        for j in 0..i {
            if zero(mo.sys_intensity)
                && (mo.sec_assignments[i] != mo.sec_assignments[j]
                    || zero(mo.sec_intensities[mo.sec_assignments[i]]))
            {
                continue;
            }
            let d = [
                separation(q0, &start, &mo, i, j)?,
                separation(q1, &mo.marks, &mo, i, j)?,
            ];
            if d[0].hi.signum() != d[1].hi.signum() && !d[0].is_zero() && !d[1].is_zero() {
                cuts.push(crossing(q0, q1, d, &mo, i, j)?);
            }
            if d[0] != W::from_f64(start[i].private.val() - start[j].private.val())
                || d[1] != W::from_f64(mo.marks[i].private.val() - mo.marks[j].private.val())
            {
                frame.close.insert((i, j), d);
            }
        }
    }
    cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
    if cuts
        .windows(2)
        .any(|c| c[0].val() == c[1].val() && !c[0].same_value_and_risk(&c[1]))
    {
        return Err(risk());
    }
    cuts.dedup_by(|a, b| a.val() == b.val());
    let low = gauss_legendre(8);
    let high = gauss_legendre(16);
    let mut out = [T::zero(); 2];
    for c in cuts.windows(2) {
        let mid = c[0].val().midpoint(c[1].val());
        let layout = frame.layout(mid);
        let quad = |l: T, h: T, rule: &GaussLegendreRule| {
            let half = (h - l) * 0.5;
            let mut z = [T::zero(); 2];
            for (&p, &w) in rule.nodes().iter().zip(rule.weights()) {
                let v = frame.flux(&layout, l + half * (p + 1.));
                for i in 0..2 {
                    z[i] += v[i] * w;
                }
            }
            [z[0] * half, z[1] * half]
        };
        let mut todo = vec![(c[0], c[1], 0)];
        while let Some((l, h, depth)) = todo.pop() {
            if (h.val() - l.val()) * steep <= 8. {
                let a = TapeScope::probe(|| quad(l, h, &low).map(|x| x.val()));
                let accepted = TapeScope::rollback_on_err(|| {
                    let b = quad(l, h, &high);
                    if b.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.) {
                        return Err(Some(invalid()));
                    }
                    if (0..2).all(|j| {
                        (a[j] - b[j].val()).abs() <= 5e-12 * b[j].val() + f64::from_bits(16)
                    }) {
                        Ok(b)
                    } else {
                        Err(None)
                    }
                });
                match accepted {
                    Ok(b) => {
                        for j in 0..2 {
                            out[j] += b[j];
                        }
                        continue;
                    }
                    Err(Some(e)) => return Err(e),
                    Err(None) => (),
                }
            }
            let m = (l + h) * 0.5;
            if depth >= 20 || m.val() == l.val() || m.val() == h.val() {
                return Err(E::SolverFailed(
                    "Marshall-Olkin rank quadrature did not converge".into(),
                ));
            }
            todo.push((m, h, depth + 1));
            todo.push((l, m, depth + 1));
        }
    }
    if !out.iter().all(Real::all_lanes_finite) {
        return Err(invalid());
    }
    if scale != 1. {
        out = out.map(|z| z * (1. / scale));
    }
    Ok((out[0], out[1]))
}
