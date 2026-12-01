use super::DatedCatError as E;
use ql_time::Date;
#[derive(Debug, Clone, Copy)]
pub enum CatLossRule {
    OccurrenceDigital {
        threshold: f64,
    },
    AggregateDigital {
        threshold: f64,
    },
    AggregateLayer {
        attachment: f64,
        exhaustion: f64,
    },
    /// Sum each occurrence's normalized layer loss against original face, no reinstatement.
    OccurrenceLayer {
        attachment: f64,
        exhaustion: f64,
    },
}
#[derive(Debug, Clone, Copy)]
pub struct CatCover {
    pub start: Date,
    pub end: Date,
    pub rule: CatLossRule,
}
impl CatCover {
    pub(super) fn validate(self, mat: Date) -> Result<(), E> {
        let valid = match self.rule {
            CatLossRule::OccurrenceDigital { threshold }
            | CatLossRule::AggregateDigital { threshold } => {
                threshold.is_finite() && threshold > 0.
            }
            CatLossRule::OccurrenceLayer {
                attachment,
                exhaustion,
            }
            | CatLossRule::AggregateLayer {
                attachment,
                exhaustion,
            } => {
                attachment.is_finite()
                    && exhaustion.is_finite()
                    && attachment >= 0.
                    && exhaustion > attachment
            }
        };
        if !valid || self.start > self.end || self.end > mat {
            return Err(E::Terms("invalid insurance layer or occurrence window"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatEvent {
    pub occurred: Date,
    pub recognized: Date,
    pub severity: f64,
}
impl CatEvent {
    fn valid(self) -> bool {
        self.recognized >= self.occurred && self.severity.is_finite() && self.severity >= 0.
    }
}
#[derive(Debug, Clone)]
pub struct WeightedCatPath {
    pub weight: f64,
    pub events: Vec<CatEvent>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatAsOf {
    BeforeToday,
    ThroughToday,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatMeasure {
    Physical,
    Pricing,
}
/// Common observed occurrences plus mutually exclusive, conditional future histories.
#[derive(Debug, Clone)]
pub struct CatScenarioBook {
    as_of: Date,
    measure: CatMeasure,
    known: Vec<CatEvent>,
    future: Vec<WeightedCatPath>,
}
impl CatScenarioBook {
    pub fn new(
        as_of: Date,
        cutoff: CatAsOf,
        measure: CatMeasure,
        known: Vec<CatEvent>,
        mut future: Vec<WeightedCatPath>,
    ) -> Result<Self, E> {
        let seen = |d| d < as_of || (d == as_of && cutoff == CatAsOf::ThroughToday);
        if known.iter().any(|e| !e.valid() || !seen(e.occurred))
            || future.iter().any(|p| {
                !p.weight.is_finite()
                    || p.weight < 0.
                    || p.events.iter().any(|e| !e.valid() || seen(e.occurred))
            })
        {
            return Err(E::Terms("bad scenario weight, loss, or information cutoff"));
        }
        let max = future.iter().map(|p| p.weight).fold(0., f64::max);
        if max == 0. {
            return Err(E::Terms("positive total scenario weight required"));
        }
        future.retain(|p| p.weight > 0.);
        let scale = future.iter().map(|p| p.weight / max).sum::<f64>();
        for p in &mut future {
            p.weight = (p.weight / max) / scale;
            if p.weight == 0. {
                return Err(E::Value);
            }
        }
        Ok(Self {
            as_of,
            measure,
            known,
            future,
        })
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn measure(&self) -> CatMeasure {
        self.measure
    }
    pub(super) fn paths(&self, c: CatCover) -> Vec<(f64, LossPath)> {
        self.future
            .iter()
            .map(|p| {
                (
                    p.weight,
                    LossPath::new(c, self.known.iter().chain(&p.events)),
                )
            })
            .collect()
    }
}
#[derive(Default, Debug, Clone, Copy)]
pub struct CatLossSummary {
    /// Positive severity incurred in the original risk window (may never attach).
    pub insured_event_probability: f64,
    pub loss_probability: f64,
    pub exhaustion_probability: f64,
    /// Lifetime fraction of original face impaired, even after redemption.
    pub eventual_loss_fraction: f64,
    pub recognized_loss_fraction_at_valuation: f64,
    pub loss_fraction_at_final_redemption: f64,
}
pub(super) struct LossPath {
    events: Vec<(Date, f64)>, // cumulative fraction lost at each distinct recognition date
    insured: bool,
}
impl LossPath {
    fn new<'a>(c: CatCover, ev: impl Iterator<Item = &'a CatEvent>) -> Self {
        let mut es: Vec<_> = ev
            .filter(|e| e.occurred >= c.start && e.occurred <= c.end && e.severity > 0.)
            .collect();
        es.sort_by_key(|e| e.recognized);
        let insured = !es.is_empty();
        let mut events = vec![];
        let mut sum = 0.;
        let mut loss: f64 = 0.;
        for e in es {
            let layer = |s: f64, a: f64, b: f64| {
                if s <= a {
                    0.
                } else if s >= b {
                    1.
                } else {
                    (s - a) / (b - a)
                }
            };
            let add = |a: f64, b: f64, cap: f64| if b >= cap - a { cap } else { a + b };
            let next = match c.rule {
                CatLossRule::OccurrenceDigital { threshold } => {
                    loss.max(f64::from(e.severity >= threshold))
                }
                CatLossRule::AggregateDigital { threshold } => {
                    sum = add(sum, e.severity, threshold);
                    f64::from(sum >= threshold)
                }
                CatLossRule::AggregateLayer {
                    attachment,
                    exhaustion,
                } => {
                    sum = add(sum, e.severity, exhaustion);
                    layer(sum, attachment, exhaustion)
                }
                CatLossRule::OccurrenceLayer {
                    attachment,
                    exhaustion,
                } => add(loss, layer(e.severity, attachment, exhaustion), 1.),
            };
            if next > loss {
                if let Some((day, level)) = events.last_mut()
                    && *day == e.recognized
                {
                    *level = next
                } else {
                    events.push((e.recognized, next))
                }
                loss = next;
                if loss == 1. {
                    break;
                }
            }
        }
        Self { events, insured }
    }
    pub fn loss(&self, d: Date) -> f64 {
        let n = self.events.partition_point(|e| e.0 <= d);
        if n == 0 { 0. } else { self.events[n - 1].1 }
    }
    pub fn fraction(&self, d: Date) -> f64 {
        1. - self.loss(d)
    }
    /// Actual-calendar-day mean of opening outstanding over [start,end).
    pub fn accrual(&self, start: Date, end: Date) -> f64 {
        let days = |a: Date, b: Date| f64::from(b.days()) - f64::from(a.days());
        let mut last = start;
        let mut running = self.fraction(start);
        let mut area = 0.;
        let n = self.events.partition_point(|e| e.0 <= start);
        for &(day, loss) in self.events[n..].iter().take_while(|e| e.0 < end) {
            area += running * days(last, day);
            last = day;
            running = 1. - loss;
        }
        (area + running * days(last, end)) / days(start, end)
    }
    pub fn accumulate(&self, v: &mut CatLossSummary, w: f64, a: Date, mat: Date) {
        let l = self.events.last().map_or(0., |e| e.1);
        v.insured_event_probability += w * f64::from(self.insured);
        v.loss_probability += w * f64::from(l > 0.);
        v.exhaustion_probability += w * f64::from(l == 1.);
        v.eventual_loss_fraction += w * l;
        v.recognized_loss_fraction_at_valuation += w * self.loss(a);
        v.loss_fraction_at_final_redemption += w * self.loss(mat);
    }
}
