//! Piecewise-linear capped portfolio losses. Their strike slopes are the
//! survival probabilities of cumulative *new* loss, not copula correlations.
use super::{TrancheError, TrancheLossLaw, checked_strikes, finite, plus};
use ql_ad::{Real, TapeScope};
use ql_time::Date;

/// One marginal in original pool units: `base_losses[i] = E[min(L, K_i)]`.
/// The anchors (0, 0) and (max_loss, index_loss) need not be repeated.
#[derive(Clone, Debug)]
pub struct EtlPillar<T: Real = f64> {
    pub date: Date,
    pub detachments: Vec<f64>,
    pub base_losses: Vec<T>,
    pub index_loss: T,
}

#[derive(Clone, Debug)]
struct Marginal<T> {
    knots: Vec<f64>,
    tails: Vec<T>,
}

// Only roundoff in the comparison of two secants, not an absolute loss floor.
fn exceeds(a: f64, b: f64) -> bool {
    a > b && a - b > 64. * f64::EPSILON * a.abs().max(b.abs())
}

pub(super) fn live_difference<T: Real>(a: T, b: T) -> bool {
    // Market quotes may differ from a bound by roundoff. In that case
    // the caller wants only the difference in sensitivities.
    if a.val() == b.val() {
        !a.same_value_and_risk(&b)
    } else {
        (a - b).has_nonzero_derivative_lanes()
    }
}

fn same_anchor<T: Real>(a: T, b: T) -> Result<(), TrancheError> {
    if a.val() != b.val() {
        Err(TrancheError::InconsistentLoss)
    } else if live_difference(a, b) {
        Err(TrancheError::UndefinedRisk)
    } else {
        Ok(())
    }
}

impl<T: Real> Marginal<T> {
    fn new(p: EtlPillar<T>, cap: f64) -> Result<Self, TrancheError> {
        if p.detachments.len() != p.base_losses.len() {
            return Err(TrancheError::Shape);
        }
        if !p.index_loss.all_lanes_finite()
            || !(0. ..=cap).contains(&p.index_loss.val())
            || p.detachments.windows(2).any(|ks| ks[0] >= ks[1])
        {
            return Err(TrancheError::Domain);
        }
        let mut knots = vec![0.];
        let mut levels = vec![T::zero()];
        for (k, b) in p.detachments.into_iter().zip(p.base_losses) {
            if !(0. ..=cap).contains(&k) || !b.all_lanes_finite() {
                return Err(TrancheError::Domain);
            }
            if k == 0. {
                same_anchor(b, T::zero())?;
            } else if k == cap {
                same_anchor(b, p.index_loss)?;
            } else {
                knots.push(k);
                levels.push(b);
            }
        }
        if cap > 0. {
            knots.push(cap);
            levels.push(p.index_loss);
        } else {
            same_anchor(p.index_loss, T::zero())?;
        }
        Self::from_layers(knots, levels.windows(2).map(|p| p[1] - p[0]))
    }

    fn from_layers(knots: Vec<f64>, layers: impl Iterator<Item = T>) -> Result<Self, TrancheError> {
        let mut tails = Vec::with_capacity(knots.len() - 1);
        let mut previous = 1.;
        for (ks, loss) in knots.windows(2).zip(layers) {
            let s = loss / (ks[1] - ks[0]);
            if !s.all_lanes_finite() {
                return Err(TrancheError::Numerical);
            }
            if s.val() < 0. || exceeds(s.val(), 1.) || exceeds(s.val(), previous) {
                return Err(TrancheError::InconsistentLoss);
            }
            previous = s.val();
            tails.push(s);
        }
        Ok(Self { knots, tails })
    }

    fn cells<'a>(&'a self, union: &'a [f64]) -> impl Iterator<Item = T> + 'a {
        let mut i = 0;
        union.windows(2).map(move |ks| {
            if ks[0] >= self.knots[i + 1] {
                i += 1;
            }
            self.tails[i]
        })
    }

    // Integrate over [a, d] directly: differencing rounded equity prices
    // can erase all of a narrow senior layer's expected loss.
    fn layer(&self, a: T, d: T) -> T {
        let start = self.knots.partition_point(|&k| k <= a.val()) - 1;
        let end = self
            .knots
            .partition_point(|&k| k < d.val())
            .min(self.tails.len());
        let mut sum = T::zero();
        for i in start..end {
            let lo = if i == start {
                a
            } else {
                T::from_f64(self.knots[i])
            };
            let hi = if self.knots[i + 1] >= d.val() {
                d
            } else {
                T::from_f64(self.knots[i + 1])
            };
            sum = self.tails[i].mul_add(hi - lo, sum);
        }
        sum
    }

    // Downward jump in the strike slope; zero uses its right derivative
    // on the contractual [0,1] range, and beyond the support the tail is zero.
    fn jump(&self, k: f64) -> T {
        let i = self.knots.partition_point(|&x| x < k);
        if i > 0 && self.knots.get(i) == Some(&k) {
            self.tails[i - 1] - self.tails.get(i).copied().unwrap_or_else(T::zero)
        } else {
            T::zero()
        }
    }
}

/// A dated law of new cumulative loss with bounded support. Each strike
/// polygon is increasing and concave; every later polygon's tail probabilities
/// dominate the preceding ones on the union of their strikes. This admits
/// nondecreasing loss paths but does not identify issuer default dynamics.
#[derive(Clone, Debug)]
pub struct DatedEtlSurface<T: Real = f64> {
    rows: Vec<Marginal<T>>,
    clock: Vec<(Date, T)>,
    // Index-clock knots at which full marginals are known (includes reference).
    pillars: Vec<usize>,
}

fn fraction(start: Date, t: Date, end: Date) -> f64 {
    let days = |a: Date, b: Date| (i64::from(b.days()) - i64::from(a.days())) as f64;
    days(start, t) / days(start, end)
}

#[derive(Clone, Copy)]
enum Weight<T> {
    Days(f64),
    Index { elapsed: T, total: T },
}

impl<T: Real> Weight<T> {
    fn blend(self, a: T, b: T) -> T {
        let gap = b - a;
        match self {
            Self::Days(w) => gap.mul_add(T::from_f64(w), a),
            Self::Index { elapsed, total } => {
                let w = elapsed / total;
                if w.all_lanes_finite() {
                    gap.mul_add(w, a)
                } else {
                    // For a tiny index increment the derivative of the weight
                    // alone can overflow, even though the layer share does not.
                    elapsed.mul_add(gap / total, a)
                }
            }
        }
    }
}

impl<T: Real> DatedEtlSurface<T> {
    /// No loss before the reference, no date extrapolation. Extra index marks
    /// specify a piecewise-linear (calendar-day) index EL clock; pillar means
    /// are always part of it. With no intervening marks, interpolate in days.
    pub fn new(
        as_of: Date,
        max_loss: f64,
        pillars: Vec<EtlPillar<T>>,
        index_clock: &[(Date, T)],
    ) -> Result<Self, TrancheError> {
        TapeScope::rollback_on_err(|| {
            let last = pillars.last().ok_or(TrancheError::Shape)?.date;
            if !(0. ..=1.).contains(&max_loss) {
                return Err(TrancheError::Domain);
            }
            if pillars[0].date <= as_of
                || pillars.windows(2).any(|p| p[0].date >= p[1].date)
                || index_clock.windows(2).any(|p| p[0].0 >= p[1].0)
                || index_clock.iter().any(|&(d, _)| d < as_of || d > last)
            {
                return Err(TrancheError::Date);
            }
            if index_clock
                .iter()
                .any(|&(_, m)| !m.all_lanes_finite() || !(0. ..=max_loss).contains(&m.val()))
            {
                return Err(TrancheError::Domain);
            }
            let anchors = std::iter::once((as_of, T::zero()))
                .chain(pillars.iter().map(|p| (p.date, p.index_loss)));
            let mut clock = Vec::with_capacity(index_clock.len() + pillars.len() + 1);
            let mut offsets = Vec::with_capacity(pillars.len() + 1);
            let mut marks = index_clock.iter().copied().peekable();
            for (d, m) in anchors {
                while let Some(mark) = marks.next_if(|&(date, _)| date < d) {
                    clock.push(mark);
                }
                if let Some((_, v)) = marks.next_if(|&(date, _)| date == d) {
                    same_anchor(v, m)?;
                }
                offsets.push(clock.len());
                clock.push((d, m));
            }
            if clock.windows(2).any(|w| w[0].1.val() > w[1].1.val()) {
                return Err(TrancheError::InconsistentLoss);
            }
            let mut rows = vec![Marginal::new(
                EtlPillar {
                    date: as_of,
                    detachments: vec![],
                    base_losses: vec![],
                    index_loss: T::zero(),
                },
                max_loss,
            )?];
            for p in pillars {
                rows.push(Marginal::new(p, max_loss)?);
            }
            Self {
                rows,
                clock,
                pillars: offsets,
            }
            .check_order()
        })
    }

    // Commercial inversion already identifies adjacent losses. A round trip
    // through cumulative base losses can erase an entire narrow tranche.
    pub(super) fn with_layer_losses(
        mut self,
        strikes: &[f64],
        levels: &[Vec<T>],
    ) -> Result<Self, TrancheError> {
        if levels.len() + 1 != self.rows.len()
            || levels.iter().any(|r| r.len() + 1 != strikes.len())
        {
            return Err(TrancheError::Shape);
        }
        for (row, losses) in self.rows[1..].iter_mut().zip(levels) {
            *row = Marginal::from_layers(strikes.to_vec(), losses.iter().copied())?;
        }
        self.check_order()
    }

    fn check_order(self) -> Result<Self, TrancheError> {
        let mut union: Vec<_> = self
            .rows
            .iter()
            .flat_map(|r| r.knots.iter().copied())
            .collect();
        union.sort_unstable_by(f64::total_cmp);
        union.dedup();
        for (rs, ix) in self.rows.windows(2).zip(self.pillars.windows(2)) {
            let flat = self.clock[ix[0]].1.val() == self.clock[ix[1]].1.val();
            for (s, t) in rs[0].cells(&union).zip(rs[1].cells(&union)) {
                if exceeds(s.val(), t.val()) || (flat && exceeds(t.val(), s.val())) {
                    return Err(TrancheError::InconsistentLoss);
                }
            }
        }
        Ok(self)
    }

    fn bracket(&self, date: Date) -> Result<(usize, usize), TrancheError> {
        match self.clock.binary_search_by_key(&date, |v| v.0) {
            Ok(j) => Ok((j, j)),
            Err(j) if j > 0 && j < self.clock.len() => Ok((j - 1, j)),
            _ => Err(TrancheError::Date),
        }
    }

    fn on_clock(&self, date: Date, (l, r): (usize, usize), f: impl Fn(T) -> T) -> T {
        if l == r {
            return f(self.clock[l].1);
        }
        let nearest = fraction(self.clock[l].0, date, self.clock[r].0);
        if nearest <= 0.5 {
            Weight::Days(nearest).blend(f(self.clock[l].1), f(self.clock[r].1))
        } else {
            let w = fraction(self.clock[r].0, date, self.clock[l].0);
            Weight::Days(w).blend(f(self.clock[r].1), f(self.clock[l].1))
        }
    }

    pub fn index_loss(&self, date: Date) -> Result<T, TrancheError> {
        TapeScope::rollback_on_err(|| finite(self.on_clock(date, self.bracket(date)?, |m| m)))
    }

    fn between(
        &self,
        date: Date,
        br: (usize, usize),
        i: usize,
    ) -> Result<(usize, usize, Weight<T>), TrancheError> {
        let (l, r) = (self.pillars[i - 1], self.pillars[i]);
        let ((dl, ml), (dr, mr)) = (self.clock[l], self.clock[r]);
        if r == l + 1 || mr.val() == ml.val() {
            // Equal means and tail dominance imply identical marginals. No
            // ratio is needed. An independent moving mark in a flat clock,
            // however, does not identify an interpolated loss distribution.
            if r != l + 1
                && self.clock[l + 1..=r]
                    .iter()
                    .any(|&(_, m)| live_difference(m, ml))
            {
                return Err(TrancheError::UndefinedRisk);
            }
            let w = fraction(dl, date, dr);
            return Ok(if w <= 0.5 {
                (i - 1, i, Weight::Days(w))
            } else {
                (i, i - 1, Weight::Days(fraction(dr, date, dl)))
            });
        }
        // Subtract the pillar from each clock mark *before* interpolating.
        // This retains tiny elapsed loss next to a large existing mean.
        let total = mr - ml;
        let elapsed = self.on_clock(date, br, |m| m - ml);
        let left = self.on_clock(date, br, |m| mr - m);
        Ok(if elapsed.val() <= left.val() {
            (i - 1, i, Weight::Index { elapsed, total })
        } else {
            (
                i,
                i - 1,
                Weight::Index {
                    elapsed: left,
                    total,
                },
            )
        })
    }

    /// Interpolates original-unit layer amounts (pillar 0 is the reference)
    /// on the verified index clock, also used for individual cash-quote trials.
    pub(super) fn interpolate_layer(
        &self,
        date: Date,
        level: impl Fn(usize) -> Result<T, TrancheError>,
    ) -> Result<T, TrancheError> {
        let br = self.bracket(date)?;
        let i = self.pillars.partition_point(|&j| self.clock[j].0 < date);
        if self.clock[self.pillars[i]].0 == date {
            level(i)
        } else {
            let (j, k, w) = self.between(date, br, i)?;
            finite(w.blend(level(j)?, level(k)?))
        }
    }

    /// Expected loss on (attachment, detachment] in original pool units.
    /// Positive strike knots with a tail jump have no two-sided strike risk.
    pub fn expected_layer_loss(&self, date: Date, a: T, d: T) -> Result<T, TrancheError> {
        TapeScope::rollback_on_err(|| {
            checked_strikes(a, d)?;
            if a.val() == d.val() {
                self.bracket(date)?;
                return plus(d - a);
            }
            let cap = self.rows[0].knots.last().copied().unwrap();
            if date == self.clock[0].0 || cap == 0. || a.val() > cap {
                self.bracket(date)?;
                return Ok(T::zero());
            }
            if a.val() == 0.
                && !a.has_nonzero_derivative_lanes()
                && (d.val() > cap || (d.val() == cap && !d.has_nonzero_derivative_lanes()))
            {
                return self.index_loss(date);
            }
            for s in [a, d] {
                if s.has_nonzero_derivative_lanes() && s.val() != 0. {
                    let jump = self.interpolate_layer(date, |i| Ok(self.rows[i].jump(s.val())))?;
                    if jump.val() != 0.
                        || (T::needs_second_order()
                            && jump.has_nonzero_derivative_lanes()
                            && ((s - s.val()) * jump).has_nonzero_derivative_lanes())
                    {
                        return Err(TrancheError::UndefinedRisk);
                    }
                }
            }
            self.interpolate_layer(date, |i| finite(self.rows[i].layer(a, d)))
        })
    }
}

impl<T: Real> TrancheLossLaw<T> for DatedEtlSurface<T> {
    fn reference_date(&self) -> Date {
        self.clock[0].0
    }
    fn expected_layer_loss(&self, date: Date, a: T, d: T) -> Result<T, TrancheError> {
        self.expected_layer_loss(date, a, d)
    }
}
