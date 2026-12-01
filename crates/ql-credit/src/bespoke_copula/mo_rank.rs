//! Cause-specific rank cash in the hierarchical shock copula. Operational hazard
//! clocks are affine between the supplied endpoints, not re-sampled by interval.
use super::{BespokeCopulaError as E, FactorCopulaFamily, MoSetup, prepare_marshall_olkin};
use ql_ad::Real;
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};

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
struct Clock<'a, T: Real> {
    start: &'a [T],
    end: &'a [T],
    increment: &'a [T],
    mo: &'a MoSetup<T>,
    lgd: &'a [T],
    rank: usize,
    tie: MoRankSettlement,
    uniform: GaussLegendreRule,
}
impl<T: Real> Clock<'_, T> {
    fn aligned(&self, i: usize, j: usize) -> bool {
        self.start[i].val() == self.start[j].val() && self.end[i].val() == self.end[j].val()
    }
    fn delta(&self, i: usize, j: usize, u: T) -> T {
        (self.end[i] - self.end[j]) * u + (self.start[i] - self.start[j]) * (T::one() - u)
    }
    fn flux(&self, order: &[usize], u: T) -> [T; 2] {
        let n = order.len();
        let mut pos = vec![0; n];
        let mut sectors = vec![vec![]; self.mo.n_sectors];
        for (j, &i) in order.iter().enumerate() {
            pos[i] = j;
            sectors[self.mo.sec_assignments[i]].push(i);
        }
        let x: Vec<_> = (0..n)
            .map(|i| self.start[i] + self.increment[i] * u)
            .collect();
        let probs: Vec<_> = x.iter().map(|&v| ((-v).exp(), -(-v).exp_m1())).collect();
        let mut cash = T::zero();
        let mut trigger = T::zero();
        for i in 0..n {
            let gi = self.mo.sec_assignments[i];
            let sys = self.mo.sys_intensity;
            let sec = self.mo.sec_intensities[gi];
            let dx = self.increment[i];
            if zero(dx) {
                continue;
            }
            // Conditional on source c firing at x_i, its other drivers survive
            // x_i and retain independent, memoryless exponential residual marks.
            let density = (-(T::one() + sys + sec) * x[i]).exp() * dx;
            for (cause, rate) in [
                (Cause::Idio, T::one()),
                (Cause::Sector, sec),
                (Cause::System, sys),
            ] {
                if zero(rate) {
                    continue;
                }
                let bands = |members: &[usize], lam: T, floor: Option<usize>, fixed: bool| {
                    if fixed {
                        return vec![(n, T::one())];
                    }
                    if zero(lam) {
                        return vec![(n, T::one())];
                    }
                    let distance = |to, from| {
                        if let Some(j) = from {
                            self.delta(to, j, u)
                        } else {
                            x[to]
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
                        let mass = alive * (-(-lam * d).exp_m1());
                        if !zero(mass) {
                            v.push((pos[j], mass))
                        }
                        alive = (-lam * distance(j, floor)).exp();
                        last = Some(j);
                    }
                    v.push((n, alive));
                    v
                };
                let system = bands(order, sys, Some(i), cause == Cause::System);
                let sector: Vec<_> = sectors
                    .iter()
                    .enumerate()
                    .map(|(g, row)| {
                        bands(
                            row,
                            self.mo.sec_intensities[g],
                            (g == gi).then_some(i),
                            cause == Cause::Sector && g == gi,
                        )
                    })
                    .collect();
                let tied = |j: usize| {
                    j != i
                        && self.aligned(i, j)
                        && (cause == Cause::System
                            || cause == Cause::Sector && self.mo.sec_assignments[j] == gi)
                };
                let uniform = self.tie == MoRankSettlement::UniformTie && (0..n).any(tied);
                let count = |q: f64| {
                    let mut tables = Vec::with_capacity(sectors.len());
                    for (g, row) in sectors.iter().enumerate() {
                        let names: Vec<_> = row.iter().copied().filter(|&j| j != i).collect();
                        if names.is_empty() {
                            continue;
                        }
                        let probs: Vec<_> = names
                            .iter()
                            .map(|&j| {
                                let fixed =
                                    cause == Cause::System || (cause == Cause::Sector && g == gi);
                                if fixed && !self.aligned(i, j) && pos[j] > pos[i] {
                                    (T::zero(), T::one())
                                } else if tied(j) {
                                    let u = if uniform { q } else { f64::from(j < i) };
                                    (probs[j].0 * (1. - u), probs[j].0 * u + probs[j].1)
                                } else {
                                    probs[j]
                                }
                            })
                            .collect();
                        let positions: Vec<_> = names.iter().map(|&j| pos[j]).collect();
                        let mut weights = vec![T::zero(); names.len() + 1];
                        for &(cut, w) in &sector[g] {
                            weights[positions.partition_point(|&j| j < cut)] += w;
                        }
                        tables.push((positions, sector_counts(self.rank, &probs, &weights)));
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
                let prob = if uniform {
                    self.uniform
                        .nodes()
                        .iter()
                        .zip(self.uniform.weights())
                        .fold(T::zero(), |s, (&z, &w)| {
                            s + count(0.5 * (z + 1.)) * (w * 0.5)
                        })
                } else {
                    count(0.)
                };
                let event = rate * density * prob;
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
    let rate = |i: usize| T::one() + mo.sys_intensity + mo.sec_intensities[mo.sec_assignments[i]];
    if (0..n).any(|i| !rate(i).all_lanes_finite()) {
        return Err(invalid());
    }
    let clock = |i: usize, q: T| {
        if zero(q) {
            T::zero()
        } else {
            -(-q).ln_1p() / rate(i)
        }
    };
    let s0: Vec<_> = q0.iter().enumerate().map(|(i, &q)| clock(i, q)).collect();
    let s1: Vec<_> = q1.iter().enumerate().map(|(i, &q)| clock(i, q)).collect();
    // log((1-q0)/(1-q1)), retaining small increments between two large clocks.
    let dx: Vec<_> = (0..n)
        .map(|i| ((q1[i] - q0[i]) / (T::one() - q1[i])).ln_1p() / rate(i))
        .collect();
    if s0
        .iter()
        .chain(&s1)
        .chain(&dx)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(invalid());
    }
    let frame = Clock {
        increment: &dx,
        start: &s0,
        end: &s1,
        mo: &mo,
        lgd,
        rank,
        tie,
        uniform: gauss_legendre(n.div_ceil(2)),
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
            let a = s0[i] - s0[j];
            let b = s1[i] - s1[j];
            if a.val() == 0. && a.has_nonzero_derivative_lanes()
                || b.val() == 0. && b.has_nonzero_derivative_lanes()
            {
                return Err(risk());
            }
            if a.val().signum() != b.val().signum() && a.val() != 0. && b.val() != 0. {
                cuts.push(a / (a - b));
            }
        }
    }
    cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
    if cuts
        .windows(2)
        .any(|c| c[0].val() == c[1].val() && (c[1] - c[0]).has_nonzero_derivative_lanes())
    {
        return Err(risk());
    }
    cuts.dedup_by(|a, b| a.val() == b.val());
    let steep = s0
        .iter()
        .zip(&s1)
        .enumerate()
        .map(|(i, (a, b))| {
            (b.val() - a.val())
                * (1. + mo.sys_intensity.val() + mo.sec_intensities[mo.sec_assignments[i]].val())
        })
        .sum::<f64>();
    let low = gauss_legendre(8);
    let high = gauss_legendre(16);
    let mut out = [T::zero(); 2];
    for c in cuts.windows(2) {
        let mid = (c[0] + c[1]) * 0.5;
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| {
            frame
                .delta(i, j, mid)
                .val()
                .partial_cmp(&0.)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let quad = |l: T, h: T, rule: &GaussLegendreRule| {
            let half = (h - l) * 0.5;
            let mut z = [T::zero(); 2];
            for (&p, &w) in rule.nodes().iter().zip(rule.weights()) {
                let v = frame.flux(&order, l + half * (p + 1.));
                for i in 0..2 {
                    z[i] += v[i] * w;
                }
            }
            [z[0] * half, z[1] * half]
        };
        let mut todo = vec![(c[0], c[1], 0)];
        while let Some((l, h, depth)) = todo.pop() {
            if (h.val() - l.val()) * steep <= 8. {
                let a = quad(l, h, &low);
                let b = quad(l, h, &high);
                if b.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.) {
                    return Err(invalid());
                }
                if (0..2).all(|j| {
                    (a[j].val() - b[j].val()).abs() <= 5e-12 * b[j].val() + f64::from_bits(16)
                }) {
                    for j in 0..2 {
                        out[j] += b[j]
                    }
                    continue;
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
    Ok((out[0], out[1]))
}
