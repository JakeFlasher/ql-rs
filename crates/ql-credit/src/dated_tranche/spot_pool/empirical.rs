//! Empirical loss amounts are fractions of original pool face. Equal scenario
//! weights do not assume IID draws or imply a sampling confidence interval.
use super::{DatedSpotRankPanel, LossSum, TrancheError as E, rank::MARK_SCALE};
use crate::LossTail;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpotLossBasis {
    /// Future cash against residual original strikes after realized losses.
    /// Counts only new defaults; no renormalization to surviving collateral.
    Additional,
    /// All original defaults and losses through the observation date.
    Cumulative,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpotLayerTie {
    /// Published original issuer index within a proven simultaneous block.
    IssuerOrder,
    /// Divide the increment absorbed from a simultaneous block pro rata to
    /// its realized name losses. This is not a random-order average.
    ProRata,
    /// Average over all orders. Budget for nontrivial subset marginal
    /// evaluations across the entire profile; analytic cases need no budget.
    Uniform { max_terms: usize },
}
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SpotLossBuildError {
    #[error(transparent)]
    Loss(#[from] E),
    #[error("exact simultaneous loss allocation exceeds the {max_terms}-term budget")]
    TieBudget { max_terms: usize },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLossAtom {
    pub loss: f64,
    pub paths: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotJointLossAtom {
    pub defaults: usize,
    pub loss: f64,
    pub paths: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SpotTailReport {
    pub var: f64,
    pub expected_shortfall: f64,
    /// Mean chronological name write-downs on the VaR atom (not gradients).
    pub var_contributions: Vec<f64>,
    /// Name write-downs in the same worst probability mass used for ES.
    pub es_contributions: Vec<f64>,
}

type Sum = LossSum<f64>;
type Result<T> = std::result::Result<T, E>;
type Build<T> = std::result::Result<T, SpotLossBuildError>;

#[derive(Clone, Debug)]
pub struct EmpiricalSpotLossLaw {
    atoms: Vec<SpotLossAtom>,
    joint: Vec<SpotJointLossAtom>,
    prefix: Vec<usize>,
    // Unconditional sums *within* each exact atom, in enlarged loss units.
    by_name: Vec<Vec<(usize, f64)>>,
    // Fixed allocations are shared by all paths, rather than replicated in each atom.
    fixed: Vec<f64>,
    n: usize,
}
#[derive(Default)]
struct Bin {
    paths: usize,
    names: BTreeMap<usize, Sum>,
}
#[derive(Default)]
struct Bins {
    loss: BTreeMap<u64, Bin>,
    joint: BTreeMap<(usize, u64), usize>,
}
impl Bins {
    fn add(&mut self, loss: f64, count: usize, multiplicity: usize, names: &[(usize, f64)]) {
        let key = if loss == 0. { 0 } else { loss.to_bits() };
        *self.joint.entry((count, key)).or_default() += multiplicity;
        let b = self.loss.entry(key).or_default();
        b.paths += multiplicity;
        for &(j, v) in names {
            if v != 0. {
                let x = b.names.entry(j).or_insert_with(Sum::zero);
                *x = x.add(v * multiplicity as f64);
            }
        }
    }
    fn finish(self, fixed: Vec<f64>, n: usize) -> EmpiricalSpotLossLaw {
        let mut atoms = Vec::with_capacity(self.loss.len());
        let mut by_name = Vec::with_capacity(self.loss.len());
        let mut prefix = vec![0];
        for (k, b) in self.loss {
            atoms.push(SpotLossAtom {
                loss: f64::from_bits(k),
                paths: b.paths,
            });
            prefix.push(prefix.last().unwrap() + b.paths);
            by_name.push(b.names.into_iter().map(|(i, s)| (i, s.value())).collect());
        }
        let joint = self
            .joint
            .into_iter()
            .map(|((defaults, k), paths)| SpotJointLossAtom {
                defaults,
                loss: f64::from_bits(k),
                paths,
            })
            .collect();
        EmpiricalSpotLossLaw {
            atoms,
            joint,
            prefix,
            by_name,
            fixed,
            n,
        }
    }
}
impl EmpiricalSpotLossLaw {
    pub fn path_count(&self) -> usize {
        self.n
    }
    pub fn loss_atoms(&self) -> &[SpotLossAtom] {
        &self.atoms
    }
    /// Joint (number of defaults, layer loss) atoms, sorted in that order.
    pub fn joint_atoms(&self) -> &[SpotJointLossAtom] {
        &self.joint
    }
    pub fn cdf(&self, x: f64) -> Result<f64> {
        if !x.is_finite() {
            return Err(E::Domain);
        }
        let i = self.atoms.partition_point(|a| a.loss <= x);
        Ok(self.prefix[i] as f64 / self.n as f64)
    }
    pub fn tail_probability(&self, x: f64, comparison: LossTail) -> Result<f64> {
        if !x.is_finite() {
            return Err(E::Domain);
        }
        let i = self.atoms.partition_point(|a| match comparison {
            LossTail::Inclusive => a.loss < x,
            LossTail::Strict => a.loss <= x,
        });
        Ok((self.n - self.prefix[i]) as f64 / self.n as f64)
    }
    fn boundary(&self, alpha: f64) -> Result<(usize, f64, f64)> {
        if !(0. ..=1.).contains(&alpha) {
            return Err(E::Domain);
        }
        let (k, r) = rank_position(self.n, alpha);
        let i = self.prefix[1..].partition_point(|&h| h < k);
        let boundary = (self.prefix[i + 1] - k) as f64 + r;
        let tail = (self.n - k) as f64 + r;
        Ok((i, boundary, tail))
    }
    /// Lower generalized inverse, with sampled extrema at zero and one.
    pub fn quantile(&self, alpha: f64) -> Result<f64> {
        Ok(self.atoms[self.boundary(alpha)?.0].loss)
    }
    pub fn expected_shortfall(&self, alpha: f64) -> Result<f64> {
        let (i, h, n) = self.boundary(alpha)?;
        Ok(self.es(i, h, n))
    }
    fn es(&self, i: usize, h: f64, n: f64) -> f64 {
        if i + 1 == self.atoms.len() {
            return self.atoms[i].loss;
        }
        let mut sum = Sum::zero().add((self.atoms[i].loss * MARK_SCALE) * h);
        for a in &self.atoms[i + 1..] {
            sum = sum.add((a.loss * MARK_SCALE) * a.paths as f64);
        }
        (sum.value() / n) / MARK_SCALE
    }
    fn at(&self, i: usize) -> Vec<f64> {
        let mut result = self.fixed.clone();
        let n = self.atoms[i].paths as f64;
        for &(j, s) in &self.by_name[i] {
            result[j] += s / n;
        }
        result.into_iter().map(|v| v / MARK_SCALE).collect()
    }
    /// Mean name write-downs conditional on an exact represented layer loss.
    /// An absent atom returns Unidentified. For a subnormal total, if the
    /// correctly rounded components cannot add to it in binary64, return
    /// Numerical rather than assigning a rounding unit to an arbitrary name.
    pub fn contributions_at_loss(&self, x: f64) -> Result<Vec<f64>> {
        if !x.is_finite() {
            return Err(E::Domain);
        }
        let i = self.atoms.partition_point(|a| a.loss < x);
        if self.atoms.get(i).is_none_or(|a| a.loss != x) {
            return Err(E::Unidentified);
        }
        shares(self.atoms[i].loss, self.at(i))
    }
    /// Uses uniform mass across the complete VaR atom. The same final-unit
    /// representability condition as contributions_at_loss applies.
    pub fn tail_report(&self, alpha: f64) -> Result<SpotTailReport> {
        let (i, h, n) = self.boundary(alpha)?;
        let var = self.atoms[i].loss;
        let vs = shares(var, self.at(i))?;
        let es = if i + 1 == self.atoms.len() {
            vs.clone()
        } else {
            let mut s = vec![Sum::zero(); self.fixed.len()];
            let g = h / self.atoms[i].paths as f64;
            for (b, group) in self.by_name[i..].iter().enumerate() {
                let weight = if b == 0 { g } else { 1. };
                for &(j, v) in group {
                    s[j] = s[j].add(weight * v);
                }
            }
            s.into_iter()
                .zip(&self.fixed)
                .map(|(v, &c)| (v.value() / n + c) / MARK_SCALE)
                .collect()
        };
        let expected_shortfall = self.es(i, h, n);
        Ok(SpotTailReport {
            var,
            expected_shortfall,
            var_contributions: vs,
            es_contributions: shares(expected_shortfall, es)?,
        })
    }
}

fn shares(total: f64, values: Vec<f64>) -> Result<Vec<f64>> {
    if total < f64::MIN_POSITIVE {
        // Nonnegative subnormals have an exact integer count of 2^-1074
        // units. E.g. two equal half-units cannot both be published in f64.
        if values
            .iter()
            .map(|&x| if x == 0. { 0 } else { u128::from(x.to_bits()) })
            .sum::<u128>()
            != u128::from(total.to_bits())
        {
            return Err(E::Numerical);
        }
    }
    Ok(values)
}

// ceil(nα) and ceil(nα)−nα without rounding nα across an integer.
fn rank_position(n: usize, alpha: f64) -> (usize, f64) {
    if alpha == 0. {
        return (0, 0.);
    }
    let bits = alpha.to_bits();
    let e = (bits >> 52) as u32;
    let m = (bits & ((1u64 << 52) - 1)) | if e == 0 { 0 } else { 1u64 << 52 };
    let p = n as u128 * u128::from(m);
    let shift = 1075 - e.max(1);
    if shift >= 128 {
        return (1, 1. - alpha * n as f64);
    }
    let den = 1u128 << shift;
    let whole = (p >> shift) as usize;
    let rem = p & (den - 1);
    if rem == 0 {
        (whole, 0.)
    } else {
        (whole + 1, (den - rem) as f64 / den as f64)
    }
}

#[derive(Clone, Copy)]
struct Piece {
    issuer: usize,
    amount: Sum,
}
impl Piece {
    fn new(issuer: usize, w: f64, lgd: f64) -> Self {
        let scaled = w * MARK_SCALE;
        let hi = scaled * lgd;
        Self {
            issuer,
            amount: Sum {
                hi,
                lo: scaled.mul_add(lgd, -hi),
            },
        }
    }
}
#[derive(Clone, Copy)]
struct Band {
    a: f64,
    d: f64,
}
fn plus(s: Sum, x: Sum) -> Sum {
    s.add(x.hi).add(x.lo)
}
impl Band {
    // Length of [before, before+mark] intersect [a,d]. Do not subtract two
    // nearly saturated cumulative tranche losses or two rounded residual strikes.
    fn absorbs(self, before: Sum, mark: Sum) -> f64 {
        let after = plus(before, mark);
        ((after.hi - self.a) + after.lo)
            .min((self.d - before.hi) - before.lo)
            .min(self.d - self.a)
            .min(mark.value())
            .max(0.)
    }
    fn sequential(self, mut before: Sum, marks: &[Piece], out: &mut Vec<(usize, f64)>) {
        for m in marks {
            let v = self.absorbs(before, m.amount);
            if v > 0. {
                out.push((m.issuer, v));
            }
            before = plus(before, m.amount);
        }
    }
    fn block(
        self,
        before: Sum,
        marks: &[Piece],
        ties: SpotLayerTie,
        budget: &mut usize,
        out: &mut Vec<(usize, f64)>,
    ) -> Build<Sum> {
        let total = marks.iter().fold(Sum::zero(), |s, m| plus(s, m.amount));
        let end = plus(before, total);
        let credit = self.absorbs(before, total);
        if credit == 0. {
            return Ok(total);
        }
        if marks.len() == 1 || ties == SpotLayerTie::IssuerOrder {
            self.sequential(before, marks, out);
            return Ok(total);
        }
        if (before.hi - self.a) + before.lo >= 0. && (self.d - end.hi) - end.lo >= 0. {
            out.extend(
                marks
                    .iter()
                    .filter(|m| m.amount.hi > 0.)
                    .map(|m| (m.issuer, m.amount.value())),
            );
            return Ok(total);
        }
        let live: Vec<_> = marks
            .iter()
            .copied()
            .filter(|m| m.amount.value() > 0.)
            .collect();
        if live
            .iter()
            .all(|m| m.amount.hi == live[0].amount.hi && m.amount.lo == live[0].amount.lo)
        {
            let each = credit / live.len() as f64;
            out.extend(live.iter().map(|m| (m.issuer, each)));
            return Ok(total);
        }
        if ties == SpotLayerTie::ProRata {
            let g = total.value();
            for m in live {
                let x = m.amount.value();
                out.push((m.issuer, (x.max(credit) / g) * x.min(credit)));
            }
        } else if let SpotLayerTie::Uniform { max_terms } = ties {
            let m = live.len();
            let cost = m
                .checked_sub(1)
                .and_then(|b| u32::try_from(b).ok())
                .and_then(|b| 1usize.checked_shl(b))
                .and_then(|v| m.checked_mul(v));
            *budget = cost
                .and_then(|n| budget.checked_sub(n))
                .ok_or(SpotLossBuildError::TieBudget { max_terms })?;
            uniform(self, before, &live, out);
        }
        Ok(total)
    }
}
// In a uniform permutation a particular predecessor subset S has weight
// 1/[m·C(m−1,|S|)]. Depth-first traversal uses O(m) auxiliary storage.
fn uniform(band: Band, before: Sum, marks: &[Piece], out: &mut Vec<(usize, f64)>) {
    let m = marks.len();
    let mut choose = 1u128;
    let mut w = Vec::with_capacity(m);
    for s in 0..m {
        w.push(1. / (m as f64 * choose as f64));
        choose = choose * (m - 1 - s) as u128 / (s + 1) as u128;
    }
    struct Subsets<'a> {
        band: Band,
        marks: &'a [Piece],
        weights: Vec<f64>,
        by: Vec<Sum>,
    }
    impl Subsets<'_> {
        fn each(&mut self, i: usize, before: Sum, missing: usize) {
            if i < self.marks.len() {
                self.each(i + 1, before, missing);
                self.each(
                    i + 1,
                    plus(before, self.marks[i].amount),
                    missing & !(1 << i),
                );
            } else if missing != 0 {
                let weight = self.weights[self.marks.len() - missing.count_ones() as usize];
                let mut bits = missing;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    self.by[j] =
                        self.by[j].add(weight * self.band.absorbs(before, self.marks[j].amount));
                    bits &= bits - 1;
                }
            }
        }
    }
    let mut subsets = Subsets {
        band,
        marks,
        weights: w,
        by: vec![Sum::zero(); m],
    };
    subsets.each(0, before, (1 << m) - 1);
    out.extend(
        marks
            .iter()
            .zip(subsets.by)
            .map(|(m, s)| (m.issuer, s.value())),
    );
}
impl DatedSpotRankPanel {
    /// Distribution through date in fractional units of original pool face.
    /// Only true simultaneous future defaults use the given tie convention.
    pub fn loss_distribution(
        &self,
        date: ql_time::Date,
        attachment: f64,
        detachment: f64,
        basis: SpotLossBasis,
        ties: SpotLayerTie,
    ) -> Build<EmpiricalSpotLossLaw> {
        super::super::checked_strikes(attachment, detachment)?;
        if date < self.as_of() || date > self.horizon() {
            return Err(E::Date.into());
        }
        let band = Band {
            a: attachment * MARK_SCALE,
            d: detachment * MARK_SCALE,
        };
        let cumulative = basis == SpotLossBasis::Cumulative;
        let mut hist = Sum::zero();
        let mut fixed = vec![0.; self.name_count()];
        for e in self.observed() {
            let m = Piece::new(e.issuer, self.weights[e.issuer], e.loss_given_default).amount;
            if cumulative {
                fixed[e.issuer] = band.absorbs(hist, m);
            }
            hist = plus(hist, m);
        }
        let known = if cumulative { self.observed().len() } else { 0 };
        let mut bins = Bins::default();
        let mut budget = match ties {
            SpotLayerTie::Uniform { max_terms } => max_terms,
            _ => 0,
        };
        let base = if cumulative {
            band.absorbs(Sum::zero(), hist)
        } else {
            0.
        };
        if date == self.as_of() || self.paths.is_empty() {
            bins.add(base / MARK_SCALE, known, self.path_count(), &[]);
        } else {
            let mut parts = Vec::new();
            let mut names = Vec::new();
            for path in &self.paths {
                let n = path.partition_point(|e| e.date <= date);
                let mut i = 0;
                let mut future = Sum::zero();
                names.clear();
                while i < n {
                    parts.clear();
                    let mut j = i + 1;
                    while j < n && path[j].tied_to_previous {
                        j += 1;
                    }
                    for e in &path[i..j] {
                        parts.push(Piece::new(
                            e.issuer,
                            self.weights[e.issuer],
                            e.loss_given_default,
                        ));
                    }
                    let increment =
                        band.block(plus(hist, future), &parts, ties, &mut budget, &mut names)?;
                    future = plus(future, increment);
                    i = j;
                }
                let y = if cumulative {
                    band.absorbs(Sum::zero(), plus(hist, future))
                } else {
                    band.absorbs(hist, future)
                };
                bins.add(y / MARK_SCALE, known + n, 1, &names);
            }
        }
        Ok(bins.finish(fixed, self.path_count()))
    }
}
