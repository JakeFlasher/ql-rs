//! Hard dated multi-equity cashflows. Contractual observations, not the
//! numerical path grid, determine when a name is retired or a return is locked.
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{DatedEquityIndex, EquityFixings, EquityReturnType};
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1};
use ql_time::Date;
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountainAsset {
    pub index: DatedEquityIndex,
    /// Unit of each submitted price level, e.g. USD per contractual share.
    /// No implicit currency or share conversion is performed.
    pub quote_unit: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HimalayaReference {
    Inception,
    Previous,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HimalayaFloor {
    Global,
    Local,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MountainPayoff {
    /// Call on the mean absolute selected price. Ranking uses each original
    /// anchor. Both the strike and averaged levels are in a common quote unit.
    HimalayaPrice { strike: f64, units: f64 },
    /// Notional times the sum (not the mean) of locked net returns. Rank and
    /// lock against the named reference; floor each return or the sum at zero.
    HimalayaReturn {
        notional: f64,
        reference: HimalayaReference,
        floor: HimalayaFloor,
    },
    /// Funded cash = notional × (minimum terminal gross return + guarantee).
    /// The guarantee is additive, not a principal floor or an option strike.
    Everest { notional: f64, guarantee: f64 },
    /// Participation times `[0, roof]`-clipped sum of period returns, each
    /// weighted by its initial price divided by the original name count.
    Pagoda { roof: f64, participation: f64 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountainToday {
    /// Today's required fixing must be published in the corresponding history.
    Published,
    /// Today is still a path observation, never implicitly reset to a historical anchor.
    Path,
}
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MountainError {
    #[error("invalid mountain payoff terms, duplicate name, or incomparable price units")]
    Terms,
    #[error("invalid anchor, observation schedule, fixing calendar, or payment date")]
    Dates,
    #[error("asset history does not match the ordered price indices")]
    History,
    #[error("missing fixing for issuer {asset} on {date}")]
    MissingFixing { asset: usize, date: Date },
    #[error("wrong observation date or path dimensions")]
    Path,
    #[error("invalid or unrepresentable price or cash")]
    Value,
}
type Result<T> = std::result::Result<T, MountainError>;

#[derive(Clone, Debug, PartialEq)]
pub struct DatedMountain {
    assets: Vec<MountainAsset>,
    dates: Vec<Date>,
    payment: Date,
    payoff: MountainPayoff,
}
impl DatedMountain {
    /// A single leading observation on the anchor date denotes the baseline,
    /// not a lock. All subsequent observation dates are strictly increasing.
    pub fn new(
        assets: Vec<MountainAsset>,
        anchor: Date,
        observations: Vec<Date>,
        payment: Date,
        payoff: MountainPayoff,
    ) -> Result<Self> {
        let valid_n = |x: f64| x.is_finite() && x > 0.;
        let mut unique = BTreeSet::new();
        if assets.is_empty()
            || assets.iter().any(|a| {
                a.quote_unit.trim().is_empty()
                    || a.index.return_type() != EquityReturnType::Price
                    || !unique.insert(a.index.name())
            })
        {
            return Err(MountainError::Terms);
        }
        let valid = match payoff {
            MountainPayoff::HimalayaPrice { strike, units } => strike.is_finite() && valid_n(units),
            MountainPayoff::HimalayaReturn { notional, .. } => valid_n(notional),
            MountainPayoff::Everest {
                notional,
                guarantee,
            } => valid_n(notional) && guarantee.is_finite(),
            MountainPayoff::Pagoda {
                roof,
                participation,
            } => roof.is_finite() && roof >= 0. && participation.is_finite() && participation >= 0.,
        };
        if !valid
            || matches!(
                payoff,
                MountainPayoff::HimalayaPrice { .. } | MountainPayoff::Pagoda { .. }
            ) && assets.iter().any(|a| a.quote_unit != assets[0].quote_unit)
        {
            return Err(MountainError::Terms);
        }
        if observations.windows(2).any(|w| w[0] >= w[1])
            || observations.first().is_none_or(|d| *d < anchor)
            || observations.last().is_none_or(|d| *d > payment)
        {
            return Err(MountainError::Dates);
        }
        let mut dates = vec![anchor];
        dates.extend(observations.into_iter().filter(|&d| d != anchor));
        if dates.len() < 2
            || matches!(payoff, MountainPayoff::Everest { .. }) && dates.len() != 2
            || dates
                .iter()
                .any(|&d| assets.iter().any(|a| !a.index.is_valid_fixing_date(d)))
        {
            return Err(MountainError::Dates);
        }
        Ok(Self {
            assets,
            dates,
            payment,
            payoff,
        })
    }
    pub fn assets(&self) -> &[MountainAsset] {
        &self.assets
    }
    pub fn anchor_date(&self) -> Date {
        self.dates[0]
    }
    /// All positive-time contractual dates, including any surplus dates after
    /// a Himalaya has retired its whole basket.
    pub fn observation_dates(&self) -> &[Date] {
        &self.dates[1..]
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn payoff(&self) -> MountainPayoff {
        self.payoff
    }
    fn end(&self) -> usize {
        match self.payoff {
            MountainPayoff::HimalayaPrice { .. } | MountainPayoff::HimalayaReturn { .. } => {
                self.dates.len().min(self.assets.len() + 1)
            }
            _ => self.dates.len(),
        }
    }
    fn start(&self, as_of: Date, paid: bool) -> MountainState<'_> {
        let flat = matches!(self.payoff,MountainPayoff::Pagoda{roof,..} if roof==0.)
            || matches!(self.payoff,MountainPayoff::Pagoda{participation,..} if participation==0.);
        MountainState {
            trade: self,
            as_of,
            projection: None,
            next: 0,
            anchor: Vec::new(),
            prev: Vec::new(),
            live: vec![true; self.assets.len()],
            locked: Vec::new(),
            sum: Wide::ZERO,
            cash: (paid || flat).then_some(0.),
            paid,
        }
    }
    /// Resolve a paid, fully fixed pending, or live contract without consulting
    /// a stochastic market. Histories are ordered by asset. They may be omitted
    /// when no published fixing is needed; future entries are never used.
    pub fn resolve(
        &self,
        as_of: Date,
        include_payment_today: bool,
        today: MountainToday,
        histories: &[EquityFixings],
    ) -> Result<MountainState<'_>> {
        let mut st = self.start(
            as_of,
            self.payment < as_of || self.payment == as_of && !include_payment_today,
        );
        if st.fixed_cash().is_some() {
            return Ok(st);
        }
        let dates = st.remaining_dates();
        let past = dates
            .partition_point(|&d| d < as_of || d == as_of && today == MountainToday::Published);
        if (past > 0 || !histories.is_empty())
            && (histories.len() != self.assets.len()
                || histories
                    .iter()
                    .zip(&self.assets)
                    .any(|(x, a)| x.index() != &a.index))
        {
            return Err(MountainError::History);
        }
        let mut row = vec![0.; self.assets.len()];
        for &date in &self.dates[..past] {
            for (i, h) in histories.iter().enumerate() {
                if st.live[i] {
                    row[i] = h
                        .get(date)
                        .ok_or(MountainError::MissingFixing { asset: i, date })?;
                }
            }
            st.observe(date, &row)?;
        }
        Ok(st)
    }
    /// Undiscounted cash on a time-major path: initial anchor row followed by
    /// each positive-time contractual observation (no intermediate market nodes).
    pub fn path_cash(&self, rows: &[Vec<f64>]) -> Result<f64> {
        if rows.len() != self.dates.len() || rows.iter().any(|r| r.len() != self.assets.len()) {
            return Err(MountainError::Path);
        }
        let mut s = self.start(self.anchor_date(), false);
        for (&d, r) in self.dates.iter().zip(rows) {
            if s.fixed_cash().is_some() {
                break;
            }
            s.observe(d, r)?;
        }
        s.fixed_cash().ok_or(MountainError::Path)
    }
}

#[derive(Clone, Debug)]
pub struct MountainState<'a> {
    trade: &'a DatedMountain,
    as_of: Date,
    next: usize,
    anchor: Vec<Wide>,
    prev: Vec<Wide>,
    projection: Option<Projection>,
    live: Vec<bool>,
    locked: Vec<usize>,
    sum: Wide,
    cash: Option<f64>,
    paid: bool,
}
#[derive(Clone, Debug)]
struct Projection {
    levels: Vec<Wide>,
    // As-of spot / original anchor, or one if the anchor itself is simulated.
    base: Vec<Wide>,
    logs: Vec<Wide>,
    previous_fixing: bool,
}
struct SimFix<'a> {
    base: &'a [Wide],
    logs: &'a [Wide],
    period: &'a [Wide],
    // On the first projected period the preceding contractual fixing can
    // differ from the market starting spot.
    before_reset: Option<&'a [Wide]>,
    contrast: Option<&'a dyn Fn(usize, usize) -> Wide>,
}
impl SimFix<'_> {
    fn gross(&self, i: usize) -> Wide {
        self.base[i] * growth_two(self.logs[i]).0
    }
    fn net(&self, i: usize) -> Wide {
        let one = Wide::from_f64(1.);
        grown_difference(self.base[i], self.logs[i], one)
    }
    fn compare(&self, i: usize, j: usize) -> std::cmp::Ordering {
        compare_growth(
            self.base[i],
            self.base[j],
            self.contrast
                .map_or_else(|| self.logs[i] - self.logs[j], |f| f(i, j)),
        )
    }
}
fn compare_growth(left: Wide, right: Wide, g: Wide) -> std::cmp::Ordering {
    let b = left - right;
    // Equal growth cancels the scale exactly: do not compare separately
    // rounded currency levels to settle a genuine same-factor tie.
    if g.is_zero() {
        return sign(b);
    }
    if b.is_zero() {
        return sign(g);
    }
    if g.hi > 0. {
        sign(-grown_difference(right, -g, left))
    } else {
        sign(grown_difference(left, g, right))
    }
}

// Most comparisons are far apart. Re-evaluate the exponential with its
// low part only when cancellation can change the ranking or locked cash.
fn grown_difference(base: Wide, log: Wide, reference: Wide) -> Wide {
    let (gross, net) = growth_two(log);
    if log.to_f64().abs() < 0.5 {
        let move_amount = base * net;
        let diff = (base - reference) + move_amount;
        if !log.is_zero() && (diff.is_zero() || diff.exp2 < move_amount.exp2 - 26) {
            return (base - reference) + base * scaled_exp_m1(log);
        }
        diff
    } else {
        let diff = base * gross - reference;
        if !reference.is_zero() && (diff.is_zero() || diff.exp2 < reference.exp2 - 26) {
            return base * scaled_exp(log) - reference;
        }
        diff
    }
}

impl<'a> MountainState<'a> {
    pub fn contract(&self) -> &'a DatedMountain {
        self.trade
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    /// Only fixings still required by the payoff, including an unfixed anchor.
    pub fn remaining_dates(&self) -> &'a [Date] {
        if self.cash.is_some() {
            &[]
        } else {
            &self.trade.dates[self.next..self.trade.end()]
        }
    }
    pub fn locked_assets(&self) -> &[usize] {
        &self.locked
    }
    /// None while a cash amount still depends on future observations.
    pub fn fixed_cash(&self) -> Option<f64> {
        self.cash
    }
    /// A payment deemed settled has zero remaining cash, not a new option.
    pub fn is_paid(&self) -> bool {
        self.paid
    }

    /// Submit an actual price row, in original asset order. Retired entries
    /// are ignored. Raw rows cannot be interleaved with a live log projection.
    pub fn observe(&mut self, date: Date, levels: &[f64]) -> Result<()> {
        if self.projection.is_some() {
            return Err(MountainError::Path);
        }
        self.check_row(date, levels, true)?;
        let q: Vec<_> = levels.iter().copied().map(Wide::from_f64).collect();
        self.apply(&q, None)
    }

    /// Seed the simulation at the valuation date, without changing any
    /// original anchor, published fixing, locked return or removed name.
    pub fn start_projection(&mut self, as_of_spots: &[f64]) -> Result<()> {
        if self.projection.is_some()
            || self.cash.is_some()
            || self.next > 0 && self.trade.dates[self.next - 1] > self.as_of
            || self
                .remaining_dates()
                .first()
                .is_none_or(|&d| d < self.as_of)
            || as_of_spots.len() != self.live.len()
        {
            return Err(MountainError::Path);
        }
        if as_of_spots
            .iter()
            .zip(&self.live)
            .any(|(&s, &live)| live && (!s.is_finite() || s <= 0.))
        {
            return Err(MountainError::Value);
        }
        let levels: Vec<_> = as_of_spots.iter().copied().map(Wide::from_f64).collect();
        let base = levels
            .iter()
            .zip(&self.anchor)
            .zip(&self.live)
            .map(|((&x, &a), &live)| if live { x / a } else { Wide::ZERO })
            .collect();
        self.projection = Some(Projection {
            levels,
            base,
            logs: vec![Wide::ZERO; self.live.len()],
            previous_fixing: false,
        });
        Ok(())
    }

    /// Apply one simulated fixing. Log growth runs from the valuation spot
    /// for the first row, and from the preceding simulated fixing thereafter.
    /// A contractual observation today has zero elapsed log growth.
    pub fn observe_log_step(&mut self, date: Date, log_step: &[f64]) -> Result<()> {
        self.check_row(date, log_step, false)?;
        self.observe_step(date, log_step, None)
    }
    pub(crate) fn observe_step(
        &mut self,
        date: Date,
        rows: &[f64],
        contrast: Option<&dyn Fn(usize, usize) -> Wide>,
    ) -> Result<()> {
        if self.remaining_dates().first() != Some(&date)
            || !rows.len().is_multiple_of(self.live.len())
        {
            return Err(MountainError::Path);
        }
        let mut p = self.projection.take().ok_or(MountainError::Path)?;
        let result = (|| {
            let mut next = Vec::with_capacity(p.levels.len());
            let mut logs = Vec::with_capacity(p.levels.len());
            let mut returns = Vec::with_capacity(p.levels.len());
            let anchor = self.next == 0;
            let mut direct = !self.prev.is_empty();
            let reset = matches!(
                self.trade.payoff,
                MountainPayoff::HimalayaReturn {
                    reference: HimalayaReference::Previous,
                    ..
                }
            );
            for (i, &live) in self.live.iter().enumerate() {
                if !live {
                    next.push(Wide::ZERO);
                    returns.push(Wide::ZERO);
                    logs.push(Wide::ZERO);
                    continue;
                }
                let g = if rows.len() == self.live.len() {
                    Wide::from_f64(rows[i])
                } else {
                    rows.chunks_exact(self.live.len())
                        .fold(Wide::ZERO, |s, row| s + Wide::from_f64(row[i]))
                };
                if !g.hi.is_finite() {
                    return Err(MountainError::Value);
                }
                if date == self.as_of && !g.is_zero() {
                    return Err(MountainError::Path);
                }
                let (factor, net) = growth_two(g);
                let old = p.levels[i];
                let level = old * factor;
                if !level.hi.is_finite() || level.hi <= 0. {
                    return Err(MountainError::Value);
                }
                next.push(level);
                logs.push(if anchor {
                    Wide::ZERO
                } else if reset {
                    g
                } else {
                    p.logs[i] + g
                });
                // A seasoned first period starts at its published reset, not
                // valuation spot. Subsequent tiny returns come from the step.
                returns.push(if self.prev.is_empty() {
                    Wide::ZERO
                } else if p.previous_fixing || old == self.prev[i] {
                    net
                } else {
                    direct = false;
                    grown_difference(old, g, self.prev[i]) / self.prev[i]
                });
            }
            let sim = (!anchor).then_some(SimFix {
                base: &p.base,
                logs: &logs,
                period: &returns,
                before_reset: (!direct).then_some(p.levels.as_slice()),
                contrast,
            });
            self.apply(&next, sim)?;
            if anchor {
                p.base = vec![Wide::from_f64(1.); next.len()];
            }
            p.levels = next;
            p.logs = logs;
            p.previous_fixing = true;
            Ok(())
        })();
        self.projection = Some(p);
        result
    }
    fn check_row(&self, date: Date, values: &[f64], prices: bool) -> Result<()> {
        if self.remaining_dates().first() != Some(&date) || values.len() != self.live.len() {
            return Err(MountainError::Path);
        }
        if values
            .iter()
            .zip(&self.live)
            .any(|(&v, &live)| live && (!v.is_finite() || prices && v <= 0.))
        {
            return Err(MountainError::Value);
        }
        Ok(())
    }
    // Explicit simulated returns supply the same contractual transition with
    // extra precision. Observed fixings always use their actual quoted levels.
    fn apply(&mut self, levels: &[Wide], sim: Option<SimFix<'_>>) -> Result<()> {
        if self.next == 0 {
            self.anchor = levels.to_vec();
            if matches!(
                self.trade.payoff,
                MountainPayoff::HimalayaReturn {
                    reference: HimalayaReference::Previous,
                    ..
                } | MountainPayoff::Pagoda { .. }
            ) {
                self.prev = levels.to_vec();
            }
            self.next += 1;
            return Ok(());
        }
        let last = self.next + 1 == self.trade.end();
        let of = Wide::from_f64;
        let mut sum = self.sum;
        let mut lock = None;
        let anchor_winner = |best| {
            select(&self.live, best, |i, j| match &sim {
                Some(p) => p.compare(i, j),
                None => sign(levels[i] * self.anchor[j] - levels[j] * self.anchor[i]),
            })
        };
        let cash = match self.trade.payoff {
            MountainPayoff::HimalayaPrice { strike, units } => {
                let j = anchor_winner(true);
                lock = Some(j);
                // Sum excess prices directly, so a nearby strike is not lost
                // inside a rounded mean of large absolute levels.
                let excess = levels[j] - of(strike);
                let excess = if let Some(p) = &sim
                    && (excess.is_zero() || excess.exp2 < levels[j].exp2 - 26)
                {
                    grown_difference(self.anchor[j] * p.base[j], p.logs[j], of(strike))
                } else {
                    excess
                };
                sum = sum + excess;
                last.then(|| positive(sum) / (self.next as f64) * units)
            }
            MountainPayoff::HimalayaReturn {
                reference,
                floor,
                notional,
            } => {
                let (j, r) = match reference {
                    HimalayaReference::Inception => {
                        let j = anchor_winner(true);
                        (
                            j,
                            sim.as_ref().map_or_else(
                                || (levels[j] - self.anchor[j]) / self.anchor[j],
                                |p| p.net(j),
                            ),
                        )
                    }
                    HimalayaReference::Previous => {
                        let j = select(&self.live, true, |i, j| match &sim {
                            Some(p) => {
                                let log = p
                                    .contrast
                                    .map_or_else(|| p.logs[i] - p.logs[j], |f| f(i, j));
                                match p.before_reset {
                                    None => sign(log),
                                    Some(o) => compare_growth(
                                        o[i] * self.prev[j],
                                        o[j] * self.prev[i],
                                        log,
                                    ),
                                }
                            }
                            None => sign(levels[i] * self.prev[j] - levels[j] * self.prev[i]),
                        });
                        (
                            j,
                            sim.as_ref().map_or_else(
                                || (levels[j] - self.prev[j]) / self.prev[j],
                                |p| p.period[j],
                            ),
                        )
                    }
                };
                lock = Some(j);
                sum = sum
                    + if floor == HimalayaFloor::Local {
                        positive(r)
                    } else {
                        r
                    };
                last.then(|| positive(sum) * notional)
            }
            MountainPayoff::Everest {
                notional,
                guarantee,
            } => {
                let j = anchor_winner(false);
                let funded = sim.as_ref().map_or_else(
                    || levels[j] / self.anchor[j] + of(guarantee),
                    |p| {
                        if guarantee < 0. {
                            grown_difference(p.base[j], p.logs[j], of(-guarantee))
                        } else {
                            p.gross(j) + of(guarantee)
                        }
                    },
                );
                Some(funded * notional)
            }
            MountainPayoff::Pagoda {
                roof,
                participation,
            } => {
                for (i, &s) in levels.iter().enumerate() {
                    let r = sim
                        .as_ref()
                        .map_or_else(|| (s - self.prev[i]) / self.prev[i], |p| p.period[i]);
                    sum = sum + r * self.anchor[i];
                }
                last.then(|| {
                    let m = positive(sum / (levels.len() as f64));
                    if (m - of(roof)).hi > 0. {
                        of(roof) * participation
                    } else {
                        m * participation
                    }
                })
            }
        };
        let cash = cash.map(Wide::to_f64);
        if cash.is_some_and(|c| !c.is_finite()) {
            return Err(MountainError::Value);
        }
        if let Some(j) = lock {
            self.live[j] = false;
            self.locked.push(j);
        }
        if !self.prev.is_empty() {
            self.prev.copy_from_slice(levels);
        }
        self.sum = sum;
        self.cash = cash;
        self.next += 1;
        Ok(())
    }
}
fn positive(v: Wide) -> Wide {
    if v.hi > 0. { v } else { Wide::ZERO }
}
fn growth(g: f64) -> (Wide, Wide) {
    let one = Wide::from_f64(1.);
    if g.abs() < 0.5 {
        let r = Wide::from_f64(g.exp_m1());
        (one + r, r)
    } else {
        let f = Wide::from_log_product(1., g);
        (f, f - one)
    }
}
fn growth_two(g: Wide) -> (Wide, Wide) {
    let h = g.to_f64();
    if g.is_zero() {
        return (Wide::from_f64(1.), Wide::ZERO);
    }
    if h.abs() < 1e-16 {
        let r = scaled_exp_m1(g);
        return (Wide::from_f64(1.) + r, r);
    }
    let (f, net) = growth(h);
    if g.lo == 0. && h.is_normal() {
        return (f, net);
    }
    if !h.is_finite() || f.is_zero() || !f.hi.is_finite() {
        return (f, net);
    }
    let rem = (g - Wide::from_f64(h)).to_f64();
    let delta = f * rem.exp_m1();
    (f + delta, net + delta)
}
fn sign(v: Wide) -> std::cmp::Ordering {
    if v.hi > 0. {
        std::cmp::Ordering::Greater
    } else if v.hi < 0. {
        std::cmp::Ordering::Less
    } else {
        std::cmp::Ordering::Equal
    }
}
fn select(live: &[bool], best: bool, cmp: impl Fn(usize, usize) -> std::cmp::Ordering) -> usize {
    let mut ids = live
        .iter()
        .enumerate()
        .filter_map(|(i, &on)| on.then_some(i));
    let mut winner = ids.next().expect("required observation has a live name");
    for i in ids {
        let c = cmp(i, winner);
        if (best && !c.is_lt()) || (!best && c.is_lt()) {
            winner = i;
        }
    }
    winner
}
