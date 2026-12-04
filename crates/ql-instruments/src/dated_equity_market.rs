//! Fixed cash ex-dates and deterministic equity discount, carry and Black variance curves.
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_time::{Date, DayCounter};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid dated equity market: {0}")]
pub struct DatedEquityMarketError(pub &'static str);

#[derive(Clone, Copy)]
enum Ordinate {
    Discount,
    LogDiscount,
    Variance,
}

#[derive(Clone, Debug)]
struct Knots<T: Real> {
    origin: Date,
    clock: DayCounter,
    dates: Vec<Date>,
    times: Vec<f64>,
    values: Vec<T>,
}
impl<T: Real> Knots<T> {
    fn new(
        origin: Date,
        clock: DayCounter,
        knots: Vec<(Date, T)>,
        kind: Ordinate,
    ) -> Result<Self, DatedEquityMarketError> {
        if knots.is_empty() || clock.year_fraction(origin, origin, None, None) != 0. {
            return Err(DatedEquityMarketError(
                "empty curve or invalid reference clock",
            ));
        }
        let mut dates = vec![origin];
        let mut times = vec![0.];
        let mut values = vec![T::zero()];
        for (d, y) in knots {
            let t = clock.year_fraction(origin, d, None, None);
            if d <= *dates.last().unwrap()
                || !t.is_finite()
                || t <= *times.last().unwrap()
                || !y.all_lanes_finite()
                || match kind {
                    Ordinate::Variance => y.val() < values.last().unwrap().val(),
                    Ordinate::Discount => y.val() <= 0.,
                    Ordinate::LogDiscount => false,
                }
            {
                return Err(DatedEquityMarketError("dated equity curve knots"));
            }
            dates.push(d);
            times.push(t);
            values.push(if matches!(kind, Ordinate::Discount) {
                y.ln()
            } else {
                y
            });
        }
        Ok(Self {
            origin,
            clock,
            dates,
            times,
            values,
        })
    }
    fn time(&self, date: Date) -> Result<f64, DatedEquityMarketError> {
        if date < self.origin || date > *self.dates.last().unwrap() {
            return Err(DatedEquityMarketError("date outside equity curve"));
        }
        let t = self.clock.year_fraction(self.origin, date, None, None);
        if !t.is_finite() || t < 0. || t > *self.times.last().unwrap() {
            return Err(DatedEquityMarketError("equity curve clock"));
        }
        Ok(t)
    }
    fn increment(&self, from: Date, to: Date) -> Result<T, DatedEquityMarketError> {
        self.increment_in_units(from, to, None)
    }
    fn increment_in_units(
        &self,
        from: Date,
        to: Date,
        unit: Option<Wide>,
    ) -> Result<T, DatedEquityMarketError> {
        if to < from {
            return Err(DatedEquityMarketError("reversed equity curve interval"));
        }
        let (mut t, end) = (self.time(from)?, self.time(to)?);
        if end < t {
            return Err(DatedEquityMarketError("decreasing curve clock"));
        }
        let mut i = self.times.partition_point(|&x| x <= t);
        let (mut sum, mut rem) = (T::zero(), T::zero());
        while t < end {
            let stop = end.min(self.times[i]);
            let w = (stop - t) / (self.times[i] - self.times[i - 1]);
            let dy = if let Some(unit) = unit {
                let c = unit * w;
                sum_products(&[(c, [self.values[i]]), (-c, [self.values[i - 1]])])
            } else {
                let delta = self.values[i] - self.values[i - 1];
                if delta.all_lanes_finite() {
                    delta * w
                } else {
                    self.values[i] * w - self.values[i - 1] * w
                }
            };
            let next = sum + dy;
            rem += if sum.val().abs() >= dy.val().abs() {
                (sum - next) + dy
            } else {
                (dy - next) + sum
            };
            sum = next;
            i += 1;
            t = stop;
        }
        let inc = sum + rem;
        if inc.all_lanes_finite() {
            Ok(inc)
        } else {
            Err(DatedEquityMarketError("unrepresentable curve increment"))
        }
    }
    fn at(&self, date: Date) -> Result<T, DatedEquityMarketError> {
        let t = self.time(date)?;
        let i = self.times.partition_point(|z| *z < t).max(1);
        if t == self.times[i] {
            return Ok(self.values[i]);
        }
        let w = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1]);
        Ok((self.values[i] - self.values[i - 1]).mul_add(T::from_f64(w), self.values[i - 1]))
    }
}

/// Positive discount factors log-linearly interpolated on their own date clock.
/// The implicit factor on the reference date is one; later knots must cover expiry.
#[derive(Clone, Debug)]
pub struct EquityDiscountCurve<T: Real = f64>(Knots<T>);
impl<T: Real> EquityDiscountCurve<T> {
    pub fn new(
        reference: Date,
        clock: DayCounter,
        knots: Vec<(Date, T)>,
    ) -> Result<Self, DatedEquityMarketError> {
        Ok(Self(Knots::new(
            reference,
            clock,
            knots,
            Ordinate::Discount,
        )?))
    }
    /// Supply log factors directly when a small carry would round its
    /// discount factor to one. The log factor is zero at the reference.
    pub fn from_log_discounts(
        reference: Date,
        clock: DayCounter,
        knots: Vec<(Date, T)>,
    ) -> Result<Self, DatedEquityMarketError> {
        Ok(Self(Knots::new(
            reference,
            clock,
            knots,
            Ordinate::LogDiscount,
        )?))
    }
    /// log D(to)−log D(from), accumulating only the intervening curve segments.
    pub fn log_discount_change(&self, from: Date, to: Date) -> Result<T, DatedEquityMarketError> {
        self.0.increment(from, to)
    }
    pub fn reference_date(&self) -> Date {
        self.0.origin
    }
    pub fn clock(&self) -> &DayCounter {
        &self.0.clock
    }
    pub fn knot_dates(&self) -> &[Date] {
        &self.0.dates
    }
    pub fn relative_discount(&self, from: Date, to: Date) -> Result<T, DatedEquityMarketError> {
        if from > to {
            return Err(DatedEquityMarketError("discount interval"));
        }
        let df = self.log_discount_change(from, to)?.exp();
        (df.all_lanes_finite() && df.val() > 0.)
            .then_some(df)
            .ok_or(DatedEquityMarketError("unrepresentable equity discount"))
    }
    pub fn discount_factor(&self, date: Date) -> Result<T, DatedEquityMarketError> {
        self.relative_discount(self.reference_date(), date)
    }
}
/// Nondecreasing accumulated Black variance from the reference date (zero there).
#[derive(Clone, Debug)]
pub struct EquityVarianceCurve<T: Real = f64>(Knots<T>);
impl<T: Real> EquityVarianceCurve<T> {
    pub fn new(
        reference: Date,
        clock: DayCounter,
        knots: Vec<(Date, T)>,
    ) -> Result<Self, DatedEquityMarketError> {
        Ok(Self(Knots::new(
            reference,
            clock,
            knots,
            Ordinate::Variance,
        )?))
    }
    pub fn reference_date(&self) -> Date {
        self.0.origin
    }
    pub fn clock(&self) -> &DayCounter {
        &self.0.clock
    }
    pub fn knot_dates(&self) -> &[Date] {
        &self.0.dates
    }
    pub fn variance_increment(&self, from: Date, to: Date) -> Result<T, DatedEquityMarketError> {
        if from > to {
            return Err(DatedEquityMarketError("variance interval"));
        }
        let dv = self.0.increment(from, to)?;
        (dv.val() >= 0. && dv.all_lanes_finite())
            .then_some(dv)
            .ok_or(DatedEquityMarketError("decreasing equity variance"))
    }
    /// Weight the intervening variance before narrowing a short or subnormal increment.
    pub fn weighted_variance_increment(
        &self,
        from: Date,
        to: Date,
        weight: Wide,
    ) -> Result<T, DatedEquityMarketError> {
        if weight.hi < 0. || !weight.hi.is_finite() {
            return Err(DatedEquityMarketError("invalid variance units"));
        }
        let v = self.0.increment_in_units(from, to, Some(weight))?;
        (v.val() >= 0.)
            .then_some(v)
            .ok_or(DatedEquityMarketError("decreasing equity variance"))
    }
    pub fn total_variance(&self, date: Date) -> Result<T, DatedEquityMarketError> {
        self.0.at(date)
    }
}
#[derive(Clone, Debug)]
pub struct DatedEquityMarket<T: Real = f64> {
    pub risk_free: EquityDiscountCurve<T>,
    pub carry: EquityDiscountCurve<T>,
    pub variance: EquityVarianceCurve<T>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquityDividendModel {
    /// Each payment removes min(cash, stock); zero is absorbing.
    SpotLiquidator,
    /// The diffusing equity is the spot less a deterministic remaining dividend reserve.
    Escrowed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquitySpotSide {
    Cum,
    Ex,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquityExercise<'a> {
    European,
    Bermudan(&'a [Date]),
    American { from: Date },
}

#[derive(Clone, Copy, Debug)]
pub struct DatedEquityOption<'a> {
    pub valuation: Date,
    pub maturity: Date,
    pub spot: f64,
    pub strike: f64,
    pub is_call: bool,
    /// Fixed cash on ex-date. Equal dates aggregate; out-of-life entries are not owed.
    pub dividends: &'a [(Date, f64)],
    pub exercise: EquityExercise<'a>,
    pub model: EquityDividendModel,
    /// Is a valuation-date dividend still embedded in the supplied spot?
    pub today: EquitySpotSide,
    /// Side of a maturity dividend on which final settlement is measured. An
    /// explicit exercise right on that date can act on cum spot before the jump.
    pub maturity_cash: EquitySpotSide,
}

impl DatedEquityOption<'_> {
    /// Validate and coalesce cash retained by this model. A spot-liquidator
    /// contract settling cum does not jump at maturity. Escrowed cash remains
    /// in the reserve through maturity, including for cum settlement.
    pub fn active_cash(&self) -> Result<Vec<(Date, f64)>, DatedEquityMarketError> {
        let a = self.valuation;
        let end = self.maturity;
        if end < a
            || !self.spot.is_finite()
            || self.spot <= 0.
            || !self.strike.is_finite()
            || self.strike <= 0.
        {
            return Err(DatedEquityMarketError("dated equity option"));
        }

        match self.exercise {
            EquityExercise::American { from } if from > end => {
                return Err(DatedEquityMarketError("American exercise window"));
            }
            EquityExercise::Bermudan(d)
                if d.windows(2).any(|w| w[0] >= w[1]) || d.iter().any(|&t| t > end) =>
            {
                return Err(DatedEquityMarketError("Bermudan exercise dates"));
            }
            _ => {}
        }
        let mut amounts = BTreeMap::new();
        for &(d, v) in self.dividends {
            if !v.is_finite() || v < 0. {
                return Err(DatedEquityMarketError("equity cash dividend"));
            }
            if a == end
                && d == a
                && v > 0.
                && self.today == EquitySpotSide::Ex
                && self.maturity_cash == EquitySpotSide::Cum
            {
                return Err(DatedEquityMarketError(
                    "cum settlement precedes ex spot snapshot",
                ));
            }
            if d < a
                || d > end
                || v == 0.
                || d == a && self.today == EquitySpotSide::Ex
                || d == end
                    && self.model == EquityDividendModel::SpotLiquidator
                    && self.maturity_cash == EquitySpotSide::Cum
            {
                continue;
            }
            let sum = amounts.entry(d).or_insert(0.);
            *sum += v;
            if !sum.is_finite() {
                return Err(DatedEquityMarketError("equity cash dividend sum"));
            }
        }
        Ok(amounts.into_iter().collect())
    }
}
