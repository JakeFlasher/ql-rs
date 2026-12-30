use super::EnergyError;
use crate::CommodityFuturesCurve;
use ql_ad::{Real, TapeScope};
use ql_curves::TodayFixing;
use ql_time::{Date, DayCounter};

/// Physical (not price) units. Cross-dimension conversion would require separately
/// contracted density/heat content and is not inferred here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyUnit {
    Barrel,
    UsGallon,
    Litre,
    MetricTonne,
    MegawattHour,
    KilowattHour,
}
impl EnergyUnit {
    // Exact integer scales in nanolitres (0), 100-nanograms (1), and centijoules (2).
    pub(super) fn scale(self) -> (u8, f64) {
        match self {
            Self::Barrel => (0, 158_987_294_928.),
            Self::UsGallon => (0, 3_785_411_784.),
            Self::Litre => (0, 1_000_000_000.),
            Self::MetricTonne => (1, 10_000_000_000_000.),
            Self::MegawattHour => (2, 360_000_000_000.),
            Self::KilowattHour => (2, 360_000_000.),
        }
    }
    /// Number of target units in one source unit.
    pub fn units_in(self, target: Self) -> Result<f64, EnergyError> {
        let (a, x) = self.scale();
        let (b, y) = target.scale();
        if a == b {
            Ok(x / y)
        } else {
            Err(EnergyError::IncompatibleUnits)
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyPriceDomain {
    Signed,
    StrictlyPositive,
}
impl EnergyPriceDomain {
    pub(super) fn check<T: Real>(self, x: T) -> Result<T, EnergyError> {
        if x.all_lanes_finite() && (self == Self::Signed || x.val() > 0.) {
            Ok(x)
        } else {
            Err(EnergyError::InvalidPrice)
        }
    }
}
pub(super) fn label(x: &str) -> bool {
    !x.is_empty() && x == x.trim()
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnergyIndex {
    name: String,
    currency: String,
    unit: EnergyUnit,
    domain: EnergyPriceDomain,
}
impl EnergyIndex {
    pub fn new(
        name: impl Into<String>,
        currency: impl Into<String>,
        unit: EnergyUnit,
        domain: EnergyPriceDomain,
    ) -> Result<Self, EnergyError> {
        let (name, currency) = (name.into(), currency.into());
        if !label(&name) || !label(&currency) {
            return Err(EnergyError::InvalidTerms);
        }
        Ok(Self {
            name,
            currency,
            unit,
            domain,
        })
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn currency(&self) -> &str {
        &self.currency
    }
    pub fn unit(&self) -> EnergyUnit {
        self.unit
    }
    pub fn domain(&self) -> EnergyPriceDomain {
        self.domain
    }
}
#[derive(Clone, Debug)]
pub struct EnergyFixings {
    index: EnergyIndex,
    values: Vec<(Date, f64)>,
}
impl EnergyFixings {
    pub fn new(index: EnergyIndex, mut values: Vec<(Date, f64)>) -> Result<Self, EnergyError> {
        values.sort_by_key(|r| r.0);
        if values.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(EnergyError::InvalidTerms);
        }
        for &(_, x) in &values {
            index.domain.check(x)?;
        }
        Ok(Self { index, values })
    }
}
pub trait EnergyForwardCurve<T: Real> {
    fn index(&self) -> &EnergyIndex;
    fn forward_price(&self, date: Date) -> Result<T, EnergyError>;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyExtrapolation {
    Reject,
    Flat,
}
/// Left-constant forward prices, in the index's price currency per one index unit.
#[derive(Debug, Clone)]
pub struct DatedCommodityPrices<T: Real = f64> {
    index: EnergyIndex,
    dates: Vec<Date>,
    levels: Vec<T>,
    outside: EnergyExtrapolation,
}
impl<T: Real> DatedCommodityPrices<T> {
    pub fn new(
        index: EnergyIndex,
        dates: Vec<Date>,
        levels: Vec<T>,
        outside: EnergyExtrapolation,
    ) -> Result<Self, EnergyError> {
        if dates.is_empty() || dates.len() != levels.len() || dates.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(EnergyError::InvalidTerms);
        }
        for &x in &levels {
            index.domain.check(x)?;
        }
        Ok(Self {
            index,
            dates,
            levels,
            outside,
        })
    }
}
impl<T: Real> EnergyForwardCurve<T> for DatedCommodityPrices<T> {
    fn index(&self) -> &EnergyIndex {
        &self.index
    }
    fn forward_price(&self, d: Date) -> Result<T, EnergyError> {
        if self.outside == EnergyExtrapolation::Reject
            && (d < self.dates[0] || d > self.dates[self.dates.len() - 1])
        {
            return Err(EnergyError::CurveRange(d));
        }
        Ok(self.levels[self.dates.partition_point(|&x| x <= d).saturating_sub(1)])
    }
}
/// Adapter to the existing positive log-price/seasonal futures curve. Its own
/// extrapolation holds the deseasonalized level, not necessarily the all-in price.
pub struct DatedLogFutures<'a, T: Real = f64> {
    index: EnergyIndex,
    reference: Date,
    clock: DayCounter,
    curve: &'a CommodityFuturesCurve<T>,
}
impl<'a, T: Real> DatedLogFutures<'a, T> {
    pub fn new(
        index: EnergyIndex,
        reference: Date,
        clock: DayCounter,
        curve: &'a CommodityFuturesCurve<T>,
    ) -> Result<Self, EnergyError> {
        let s = &curve.seasonal;
        if ![s.a1, s.b1, s.a2, s.b2]
            .iter()
            .all(|x| x.all_lanes_finite())
            || curve.times.is_empty()
            || curve.times.len() != curve.log_base_forwards.len()
            || curve
                .times
                .iter()
                .any(|t| !t.all_lanes_finite() || t.val() < 0.)
            || curve.times.windows(2).any(|w| w[0].val() >= w[1].val())
            || curve
                .log_base_forwards
                .iter()
                .any(|f| !f.all_lanes_finite())
        {
            return Err(EnergyError::InvalidTerms);
        }
        Ok(Self {
            index,
            reference,
            clock,
            curve,
        })
    }
}
impl<T: Real> EnergyForwardCurve<T> for DatedLogFutures<'_, T> {
    fn index(&self) -> &EnergyIndex {
        &self.index
    }
    fn forward_price(&self, date: Date) -> Result<T, EnergyError> {
        let t = ql_curves::curve_time(&self.clock, self.reference, date);
        if date < self.reference || !t.is_finite() || t < 0. {
            return Err(EnergyError::CurveRange(date));
        }
        TapeScope::rollback_on_err(|| {
            EnergyPriceDomain::StrictlyPositive.check(self.curve.futures_price(T::from_f64(t)))
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyPriceSource {
    Fixed,
    Known,
    Forecast,
}
pub struct EnergyIndexMarket<'a, T: Real = f64> {
    pub history: Option<&'a EnergyFixings>,
    pub forward: Option<&'a dyn EnergyForwardCurve<T>>,
    pub today: TodayFixing,
}
impl<T: Real> EnergyIndexMarket<'_, T> {
    pub(super) fn price(
        &self,
        index: &EnergyIndex,
        d: Date,
        asof: Date,
    ) -> Result<(T, EnergyPriceSource), EnergyError> {
        if d < asof || (d == asof && self.today != TodayFixing::Forecast) {
            if let Some(h) = self.history {
                if h.index != *index {
                    return Err(EnergyError::WrongIndex);
                }
                if let Ok(i) = h.values.binary_search_by_key(&d, |r| r.0) {
                    return Ok((T::from_f64(h.values[i].1), EnergyPriceSource::Known));
                }
            }
            if d < asof || self.today == TodayFixing::Require {
                return Err(EnergyError::MissingFixing(index.name.clone(), d));
            }
        }
        let f = self.forward.ok_or(EnergyError::MissingMarket)?;
        if f.index() != index {
            return Err(EnergyError::WrongIndex);
        }
        Ok((
            index.domain.check(f.forward_price(d)?)?,
            EnergyPriceSource::Forecast,
        ))
    }
}
