//! Marked order statistics on the original spot panel, conditional on its as-of.
use super::{DatedSpotLossPool, LossSum, Mark, Result, TrancheError as E, hazard_cut};
use crate::SurvivalProbabilityCurve;
use ql_time::{Date, DayCounter};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObservedSpotDefault {
    pub issuer: usize,
    pub event: Date,
    pub order: u32,
    pub settlement: Date,
    pub loss_given_default: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotDefaultEvent {
    pub issuer: usize,
    /// First eligible end-of-day date, with an intraday crossing at
    /// `date - 1 day + day_fraction`. A tiny positive fraction may round to zero.
    pub date: Date,
    pub day_fraction: f64,
    pub loss_given_default: f64,
    /// Same identified time as the preceding event, not merely the same day.
    pub tied_to_previous: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpotRankTie {
    /// Earlier original issuer index wins the earlier truly simultaneous rank.
    IssuerOrder,
    /// All permutations of the truly simultaneous block are equally likely.
    Uniform,
}

#[derive(Clone, Debug)]
pub struct DatedSpotRankPanel {
    as_of: Date,
    horizon: Date,
    names: usize,
    observed: Vec<ObservedSpotDefault>,
    path_count: usize,
    pub(super) paths: Vec<Vec<SpotDefaultEvent>>,
    pub(super) weights: Vec<f64>,
    // Sparse weighted residuals when the reported severity rounds to one.
    // None marks an observed name, Some(p) an additional default on path p.
    pub(super) adjustments: BTreeMap<(Option<usize>, usize), f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotRankMass {
    pub date: Date,
    pub issuer: usize,
    pub probability: f64,
    /// E[LGD of the name × indicator that this name wins on this date].
    /// Multiply by the contractual claim, not by an implicit pool weight.
    pub marked_loss: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SpotRankTotals {
    pub probability: f64,
    pub winner_probabilities: Vec<f64>,
    pub winner_losses: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct SpotRankDistribution {
    as_of: Date,
    horizon: Date,
    names: usize,
    mass: Vec<SpotRankMass>,
    scaled_marks: Vec<f64>,
    // Integer hit counts are independent of any fractional tie allocation.
    prefix: Vec<usize>,
    path_count: usize,
}
// A finite positive f64 LGD remains normal after division by even two
// usize-sized tie/path counts; sums of at most usize::MAX scaled unit LGDs fit.
pub(super) const MARK_SCALE: f64 = f64::from_bits(1535u64 << 52); // 2^512
impl SpotRankDistribution {
    /// Chronological, then original issuer order; suitable for one cash sweep.
    pub fn events(&self) -> &[SpotRankMass] {
        &self.mass
    }
    pub(crate) fn marked_amount(&self, i: usize) -> ql_ad::ScaledJetCoeff {
        ql_ad::ScaledJetCoeff::from_f64(self.scaled_marks[i]).scale_exp2(-512)
    }
    pub(crate) fn probabilities(&self, date: Date) -> Result<(f64, f64)> {
        if date < self.as_of || date > self.horizon {
            return Err(E::Date);
        }
        let i = self.mass.partition_point(|m| m.date <= date);
        let hit = self.prefix[i];
        let n = self.path_count;
        Ok((hit as f64 / n as f64, (n - hit) as f64 / n as f64))
    }
    pub fn cumulative(&self, date: Date) -> Result<SpotRankTotals> {
        self.interval(self.as_of, date)
    }
    /// Winner mass over (from,to]; both endpoints must lie in the panel.
    pub fn interval(&self, from: Date, to: Date) -> Result<SpotRankTotals> {
        if from < self.as_of || to < from || to > self.horizon {
            return Err(E::Date);
        }
        let start = self.mass.partition_point(|m| m.date <= from);
        let end = self.mass.partition_point(|m| m.date <= to);
        let mut ps = vec![LossSum::zero(); self.names];
        let mut ls = ps.clone();
        for (m, &mark) in self.mass[start..end]
            .iter()
            .zip(&self.scaled_marks[start..end])
        {
            ps[m.issuer] = ps[m.issuer].add(m.probability);
            ls[m.issuer] = ls[m.issuer].add(mark);
        }
        Ok(SpotRankTotals {
            probability: (self.prefix[end] - self.prefix[start]) as f64 / self.path_count as f64,
            winner_probabilities: ps.into_iter().map(LossSum::value).collect(),
            winner_losses: ls.into_iter().map(|l| l.value() / MARK_SCALE).collect(),
        })
    }
}
impl DatedSpotRankPanel {
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn horizon(&self) -> Date {
        self.horizon
    }
    pub fn name_count(&self) -> usize {
        self.names
    }
    pub fn path_count(&self) -> usize {
        self.path_count
    }
    /// Actual, already fixed events in contractual (date, observed order).
    pub fn observed(&self) -> &[ObservedSpotDefault] {
        &self.observed
    }
    /// Only defaults after as_of; order uses a common calendar coordinate.
    pub fn path_events(&self, path: usize) -> Result<&[SpotDefaultEvent]> {
        if path >= self.path_count {
            return Err(E::Shape);
        }
        Ok(self.paths.get(path).map_or(&[], Vec::as_slice))
    }
    /// kth *additional* default among survivors. A known original kth event is
    /// obtained from observed(); otherwise subtract the number already known.
    pub fn additional_rank(&self, k: usize, tie: SpotRankTie) -> Result<SpotRankDistribution> {
        if k == 0 || k > self.names - self.observed.len() {
            return Err(E::Domain);
        }
        let mut by = BTreeMap::<(Date, usize), (LossSum<f64>, LossSum<f64>, usize)>::new();
        for path in &self.paths {
            if path.len() < k {
                continue;
            }
            let mut l = k - 1;
            let mut r = k;
            if tie == SpotRankTie::Uniform {
                while path[l].tied_to_previous {
                    l -= 1;
                }
                while r < path.len() && path[r].tied_to_previous {
                    r += 1;
                }
            }
            let n = (r - l) as f64;
            for (i, x) in path[l..r].iter().enumerate() {
                let b = by
                    .entry((x.date, x.issuer))
                    .or_insert_with(|| (LossSum::zero(), LossSum::zero(), 0));
                b.2 += usize::from(i == 0);
                b.0 = b.0.add(1. / n);
                b.1 = b.1.add((x.loss_given_default * MARK_SCALE) / n);
            }
        }
        let count = self.path_count as f64;
        let mut prefix = vec![0];
        let mut scaled_marks = Vec::with_capacity(by.len());
        let mass = by
            .into_iter()
            .map(|((date, issuer), (p, l, hits))| {
                prefix.push(prefix.last().copied().unwrap_or(0) + hits);
                let scaled = l.value() / count;
                scaled_marks.push(scaled);
                SpotRankMass {
                    date,
                    issuer,
                    probability: p.value() / count,
                    marked_loss: scaled / MARK_SCALE,
                }
            })
            .collect();
        Ok(SpotRankDistribution {
            names: self.names,
            as_of: self.as_of,
            horizon: self.horizon,
            mass,
            scaled_marks,
            prefix,
            path_count: self.path_count,
        })
    }
    /// Empirical Pearson correlation of the two named default indicators by
    /// date. A known default or any other constant indicator is unidentified.
    pub fn default_correlation(&self, date: Date, i: usize, j: usize) -> Result<f64> {
        if date < self.as_of || date > self.horizon {
            return Err(E::Date);
        }
        if i >= self.names || j >= self.names {
            return Err(E::Shape);
        }
        if self.observed.iter().any(|e| e.issuer == i || e.issuer == j) {
            return Err(E::Unidentified);
        }
        let mut counts = [0u128; 4];
        for p in &self.paths {
            let mut b = 0;
            for e in p.iter().take_while(|e| e.date <= date) {
                if e.issuer == i {
                    b |= 1;
                }
                if e.issuer == j {
                    b |= 2;
                }
            }
            counts[b] += 1;
        }
        let [a, b, c, d] = counts;
        let den = [a + b, c + d, a + c, b + d]
            .map(|n| n as f64)
            .iter()
            .product::<f64>()
            .sqrt();
        if den == 0. {
            return Err(E::Unidentified);
        }
        if i == j {
            return Ok(1.);
        }
        let (x, y) = (a * d, b * c);
        let num = if x >= y {
            (x - y) as f64
        } else {
            -((y - x) as f64)
        };
        Ok((num / den).clamp(-1., 1.))
    }
}

// Two crossings sharing this affine day hazard use exactly the same monotone
// transform of Y: identical draws are ties, adjacent distinct draws are not.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Segment {
    offset: f64,
    hazard: f64,
    rate: f64,
    day_width: f64,
}
#[derive(Clone, Copy)]
struct Hit {
    event: SpotDefaultEvent,
    key: f64,
    latent: f64,
    segment: Segment,
}
struct Clock<'a> {
    curve: &'a SurvivalProbabilityCurve,
    dc: &'a DayCounter,
    origin: f64,
    as_of: Date,
    horizon: Date,
}
impl Clock<'_> {
    fn time(&self, d: Date) -> Result<f64> {
        let t = self
            .dc
            .try_year_fraction(self.curve.reference_date, d, None, None)
            .map_err(|_| E::Date)?;
        if !t.is_finite() || t < self.origin {
            Err(E::Unidentified)
        } else {
            Ok(t)
        }
    }
    fn hazard(&self, t: f64) -> f64 {
        self.curve.integrated_hazard(self.origin, t)
    }
    // Standard calendars are monotone by construction. For other provisioned
    // day counters verify monotonicity on the requested window before searching.
    fn validate(&self) -> Result<()> {
        if !self.dc.is_linear_in_days()
            && !matches!(
                self.dc,
                DayCounter::Act365NoLeap | DayCounter::ActActIsda | DayCounter::Business252(_)
            )
        {
            let mut prev = self.origin;
            for serial in i64::from(self.as_of.days()) + 1..=i64::from(self.horizon.days()) {
                let next = self.time(Date::from_days(serial as i32))?;
                if next < prev {
                    return Err(E::Unidentified);
                }
                prev = next;
            }
        }
        Ok(())
    }
    fn hit(&self, m: &Mark, issuer: usize) -> Result<Hit> {
        let lo = i64::from(self.as_of.days());
        let hi = i64::from(self.horizon.days());
        let (mut l, mut r) = (lo, hi);
        while r - l > 1 {
            let mid = l + (r - l) / 2;
            let d = Date::from_days(mid as i32);
            if reached(m, hazard_cut(self.hazard(self.time(d)?))?) {
                r = mid;
            } else {
                l = mid;
            }
        }
        let date = Date::from_days(r as i32);
        let (start, end) = (self.time(Date::from_days(l as i32))?, self.time(date)?);
        if end <= start {
            return Err(E::Unidentified);
        }
        let width = end - start;
        let mut left = start;
        let mut h0 = self.hazard(left);
        let k = self.curve.pillar_times.partition_point(|&t| t <= left);
        for right in self.curve.pillar_times[k..]
            .iter()
            .copied()
            .take_while(|&t| t < end)
            .chain(std::iter::once(end))
        {
            let h1 = self.hazard(right);
            if reached(m, hazard_cut(h1)?) {
                let rate = self.curve.hazard_rate(right);
                if rate <= 0. || reached(m, hazard_cut(h0)?) {
                    return Err(E::Unidentified);
                }
                let offset = (left - start) / width;
                let scale = rate.ln() + width.ln();
                // Log distances to both day ends retain narrow gaps even at
                // the limits of the physical [0,1] coordinate.
                let a = log_add(offset.ln(), log_gap(m.default_cut, h0) - scale);
                let b = log_add(
                    ((end - right) / width).ln(),
                    log_gap(m.default_cut, h1) - scale,
                );
                if a.is_nan() || b.is_nan() || a > 1e-10 || b > 1e-10 {
                    return Err(E::Unidentified);
                }
                let (key, u) = if a <= b {
                    (a + std::f64::consts::LN_2, a.exp())
                } else {
                    (-(b + std::f64::consts::LN_2), -b.exp_m1())
                };
                return Ok(Hit {
                    event: SpotDefaultEvent {
                        issuer,
                        date,
                        day_fraction: u,
                        loss_given_default: m.lgd,
                        tied_to_previous: false,
                    },
                    key,
                    latent: m.latent,
                    segment: Segment {
                        offset,
                        hazard: h0,
                        rate,
                        day_width: width,
                    },
                });
            }
            left = right;
            h0 = h1;
        }
        Err(E::Unidentified)
    }
}
fn reached(m: &Mark, cut: f64) -> bool {
    cut != f64::NEG_INFINITY && m.default_cut <= cut
}
fn log_add(a: f64, b: f64) -> f64 {
    let h = a.max(b);
    if h == f64::NEG_INFINITY {
        h
    } else {
        h + ((a.min(b) - h).exp()).ln_1p()
    }
}
// log |E(Y)−h| for E=−log(1−Φ(Y)). In the lower tail form the
// difference of the two log PDs before converting back to hazard space.
fn log_gap(c: f64, h: f64) -> f64 {
    if c > 0. {
        return (c - h).abs().ln();
    }
    let eh = -(-c.exp()).ln_1p();
    if h > std::f64::consts::LN_2 {
        return (h - eh).ln();
    }
    let p = (-(-h).exp_m1()).ln();
    let hi = c.max(p);
    if c == p {
        return f64::NEG_INFINITY;
    }
    let x = hi + (-(c.min(p) - hi).exp_m1()).ln() + h.max(eh);
    if x < -36. { x } else { x.exp().ln_1p().ln() }
}
impl DatedSpotLossPool<'_> {
    /// In each calendar day the name's curve time is interpolated linearly;
    /// its piecewise hazard rates and knots on that clock remain intact. Fail
    /// with Unidentified if distinct clock laws cannot order a rounded tie.
    pub fn rank_panel(&self, horizon: Date) -> Result<DatedSpotRankPanel> {
        let as_of = self.history().as_of();
        if horizon < as_of {
            return Err(E::Date);
        }
        let n = self.survivor_indices().len();
        let mut panel = DatedSpotRankPanel {
            as_of,
            horizon,
            names: n + self.observed.len(),
            path_count: self.paths,
            observed: self.observed.clone(),
            paths: Vec::new(),
            weights: self.state.original_weights().to_vec(),
            adjustments: self
                .observed
                .iter()
                .filter_map(|e| {
                    self.history()
                        .adjustments
                        .get(&(e.event, e.order))
                        .map(|&low| ((None, e.issuer), low))
                })
                .collect(),
        };
        if n == 0 || horizon == as_of {
            return Ok(panel);
        }
        let mut rows = Vec::<Vec<Hit>>::new();
        rows.try_reserve_exact(self.paths)
            .map_err(|_| E::Numerical)?;
        rows.resize_with(self.paths, Vec::new);
        for (j, (curve, dc, origin)) in self.state.clocks().enumerate() {
            let clock = Clock {
                curve,
                dc,
                origin,
                as_of,
                horizon,
            };
            clock.validate()?;
            let end = hazard_cut(clock.hazard(clock.time(horizon)?))?;
            for (p, row) in rows.iter_mut().enumerate() {
                let mark = &self.marks[p * n + j];
                if reached(mark, end) {
                    let issuer = self.survivor_indices()[j];
                    if mark.lgd == 1. && mark.recovered != 0. {
                        panel.adjustments.insert((Some(p), issuer), -mark.recovered);
                    }
                    row.push(clock.hit(mark, issuer)?);
                }
            }
        }
        panel
            .paths
            .try_reserve_exact(rows.len())
            .map_err(|_| E::Numerical)?;
        for mut row in rows {
            row.sort_by(|a, b| {
                a.event
                    .date
                    .cmp(&b.event.date)
                    .then_with(|| a.key.total_cmp(&b.key))
                    .then_with(|| a.latent.partial_cmp(&b.latent).expect("finite latent"))
                    .then(a.event.issuer.cmp(&b.event.issuer))
            });
            for i in 1..row.len() {
                let (a, b) = (row[i - 1], row[i]);
                if a.event.date != b.event.date {
                    continue;
                }
                if a.segment == b.segment {
                    if a.latent > b.latent {
                        return Err(E::Unidentified);
                    }
                    row[i].event.tied_to_previous = a.latent == b.latent;
                } else if a.key == b.key
                    || (a.key - b.key).abs()
                        <= 16. * f64::EPSILON * a.key.abs().max(b.key.abs()).max(1.)
                {
                    return Err(E::Unidentified);
                }
            }
            // The right-hand distance estimate can differ by an ulp when a
            // different hazard knot lies *after* a proven simultaneous hit.
            // Neither the published order nor the reported time should depend
            // on that irrelevant knot.
            let mut first = 0;
            while first < row.len() {
                let mut end = first + 1;
                while end < row.len() && row[end].event.tied_to_previous {
                    end += 1;
                }
                if end > first + 1 {
                    let time = row[first].event.day_fraction;
                    row[first..end].sort_unstable_by_key(|h| h.event.issuer);
                    for (i, h) in row[first..end].iter_mut().enumerate() {
                        h.event.tied_to_previous = i != 0;
                        h.event.day_fraction = time;
                    }
                }
                first = end;
            }
            panel.paths.push(row.into_iter().map(|v| v.event).collect());
        }
        Ok(panel)
    }
}
