use super::DatedCatError as E;
use ql_ad::{ScaledJetCoeff as Wide, sum_products};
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
// Keep the scenario order. Compensate both the normalizer and the
// expectation so a large sample of identical paths still has unit mass.
fn sum(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut value, mut error) = (0., 0.);
    for term in terms {
        let y = term - error;
        let next = value + y;
        error = (next - value) - y;
        value = next;
    }
    value
}

/// Common observed occurrences plus mutually exclusive, conditional future histories.
#[derive(Debug, Clone)]
pub struct CatScenarioBook {
    as_of: Date,
    measure: CatMeasure,
    known: Vec<CatEvent>,
    future: Vec<WeightedCatPath>,
    total: f64,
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
        let total = sum(future.iter().map(|p| p.weight / max));
        for p in &mut future {
            p.weight /= max;
            if p.weight / total == 0. {
                return Err(E::Value);
            }
        }
        Ok(Self {
            as_of,
            measure,
            known,
            future,
            total,
        })
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn measure(&self) -> CatMeasure {
        self.measure
    }
    pub(super) fn paths(&self, c: CatCover) -> LossPaths {
        let paths = self
            .future
            .iter()
            .map(|p| {
                (
                    p.weight,
                    LossPath::new(c, self.known.iter().chain(&p.events)),
                )
            })
            .collect();
        LossPaths {
            paths,
            total: self.total,
        }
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
pub(super) struct LossPaths {
    paths: Vec<(f64, LossPath)>,
    total: f64,
}
impl LossPaths {
    pub fn average(&self, f: impl Fn(&LossPath) -> f64) -> f64 {
        (sum(self.paths.iter().map(|(w, p)| w * f(p))) / self.total).clamp(0., 1.)
    }
    pub fn summary(&self, as_of: Date, maturity: Date) -> CatLossSummary {
        CatLossSummary {
            insured_event_probability: self.average(|p| f64::from(p.insured)),
            loss_probability: self.average(|p| f64::from(!p.events.is_empty())),
            exhaustion_probability: self.average(|p| f64::from(p.exhausted)),
            eventual_loss_fraction: self.average(|p| p.events.last().map_or(0., |e| e.1)),
            recognized_loss_fraction_at_valuation: self.average(|p| p.loss(as_of)),
            loss_fraction_at_final_redemption: self.average(|p| p.loss(maturity)),
        }
    }
}

pub(super) struct LossPath {
    // Recognition date, fraction lost and surviving fraction. Near either
    // boundary one of the two fractions can round to one independently.
    events: Vec<(Date, f64, f64)>,
    insured: bool,
    exhausted: bool,
}
// A rounded tie on an aggregate digital can change the entire redemption.
// Recompute the signed cash gap with a binary expansion near the barrier.
fn cash_gap(prefix: &[&CatEvent], total: Wide, level: f64, deductible: f64) -> Wide {
    let w = Wide::from_f64;
    let gap = total - (w(level) - w(deductible));
    if prefix.len() < 3 || gap.to_f64().abs() > level * f64::EPSILON {
        return gap;
    }
    let mut terms = vec![(-w(level), []), (w(deductible), [])];
    for event in prefix.iter().filter(|e| e.severity > deductible) {
        terms.push((w(event.severity), []));
        if deductible > 0. {
            terms.push((-w(deductible), []));
        }
    }
    w(sum_products::<f64, 0>(&terms))
}

impl LossPath {
    fn new<'a>(c: CatCover, ev: impl Iterator<Item = &'a CatEvent>) -> Self {
        let mut es: Vec<_> = ev
            .filter(|e| e.occurred >= c.start && e.occurred <= c.end && e.severity > 0.)
            .collect();
        es.sort_by_key(|e| e.recognized);
        let mut path = Self {
            events: vec![],
            insured: !es.is_empty(),
            exhausted: false,
        };
        // Accumulate in loss currency before testing the threshold. In an
        // occurrence layer only the excess over each deductible is additive.
        let w = Wide::from_f64;
        let mut sum = Wide::ZERO;
        for (i, e) in es.iter().enumerate() {
            let prefix = &es[..=i];
            let (debit, remaining) = match c.rule {
                CatLossRule::OccurrenceDigital { threshold } => {
                    if e.severity < threshold {
                        continue;
                    }
                    (w(1.), Wide::ZERO)
                }
                CatLossRule::AggregateDigital { threshold } => {
                    sum = sum + w(e.severity);
                    if cash_gap(prefix, sum, threshold, 0.).hi < 0. {
                        continue;
                    }
                    (w(1.), Wide::ZERO)
                }
                CatLossRule::AggregateLayer {
                    attachment,
                    exhaustion,
                } => {
                    sum = sum + w(e.severity);
                    (
                        cash_gap(prefix, sum, attachment, 0.),
                        -cash_gap(prefix, sum, exhaustion, 0.),
                    )
                }
                CatLossRule::OccurrenceLayer {
                    attachment,
                    exhaustion,
                } => {
                    if e.severity <= attachment {
                        continue;
                    }
                    sum = sum + (w(e.severity) - w(attachment));
                    (sum, -cash_gap(prefix, sum, exhaustion, attachment))
                }
            };
            if debit.hi <= 0. {
                continue;
            }
            path.exhausted = remaining.hi <= 0.;
            let (loss, left) = if path.exhausted {
                (1., 0.)
            } else {
                let width = debit + remaining;
                ((debit / width).to_f64(), (remaining / width).to_f64())
            };
            let level = (e.recognized, loss, left);
            if let Some(last) = path.events.last_mut()
                && last.0 == e.recognized
            {
                *last = level;
            } else {
                path.events.push(level);
            }
            if path.exhausted {
                break;
            }
        }
        path
    }
    fn state(&self, d: Date) -> (f64, f64) {
        let n = self.events.partition_point(|e| e.0 <= d);
        if n == 0 {
            (0., 1.)
        } else {
            let (_, lost, left) = self.events[n - 1];
            (lost, left)
        }
    }
    pub fn loss(&self, d: Date) -> f64 {
        self.state(d).0
    }
    pub fn fraction(&self, d: Date) -> f64 {
        self.state(d).1
    }
    /// Actual-calendar-day mean of opening outstanding over [start,end).
    pub fn accrual(&self, start: Date, end: Date) -> f64 {
        let days = |a: Date, b: Date| f64::from(b.days()) - f64::from(a.days());
        let mut last = start;
        let mut running = self.fraction(start);
        let mut area = 0.;
        let n = self.events.partition_point(|e| e.0 <= start);
        for &(day, _, left) in self.events[n..].iter().take_while(|e| e.0 < end) {
            area += running * days(last, day);
            last = day;
            running = left;
        }
        (area + running * days(last, end)) / days(start, end)
    }
}
