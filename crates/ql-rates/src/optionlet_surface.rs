//! Dated annual vols: market cap/floor quotes use tensor natural splines;
//! stripped optionlet quotes use linear interpolation in strike and fixing time.
use ql_math::{InterpolationError, Interpolator1D, LinearInterpolator, NaturalCubicSpline};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, TimeError};
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum OptionletSurfaceError {
    #[error("need a rectangular volatility grid with at least two distinct dates and strikes")]
    InvalidGrid,
    #[error("volatility must be finite and nonnegative")]
    InvalidVolatility,
    #[error("volatility query outside the allowed time or strike domain")]
    OutOfRange,
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

type Fit<I> = fn(Vec<f64>, Vec<f64>) -> Result<I, InterpolationError>;

/// An immutable rectangular grid. Each row is an annual volatility smile.
#[derive(Debug, Clone)]
pub struct DatedAnnualVolSurface<I> {
    reference: Date,
    clock: DayCounter,
    dates: Vec<Date>,
    times: Vec<f64>,
    strikes: Vec<f64>,
    smiles: Vec<I>,
    fit: Fit<I>,
}
/// Market flat cap/floor volatilities by option tenor date and strike.
pub type CapTermVolSurface = DatedAnnualVolSurface<NaturalCubicSpline<f64>>;
/// Individual optionlet volatilities by fixing date and strike.
pub type StrippedOptionletSurface = DatedAnnualVolSurface<LinearInterpolator<f64>>;

impl<I: Interpolator1D<f64>> DatedAnnualVolSurface<I> {
    fn build(
        reference: Date,
        clock: DayCounter,
        dates: Vec<Date>,
        strikes: Vec<f64>,
        rows: Vec<Vec<f64>>,
        fit: Fit<I>,
    ) -> Result<Self, OptionletSurfaceError> {
        if dates.len() < 2
            || dates[0] <= reference
            || dates.windows(2).any(|w| w[0] >= w[1])
            || dates.len() != rows.len()
            || strikes.len() < 2
            || strikes.iter().any(|x| !x.is_finite())
            || strikes.windows(2).any(|w| w[0] >= w[1])
            || rows.iter().any(|row| row.len() != strikes.len())
        {
            return Err(OptionletSurfaceError::InvalidGrid);
        }
        if rows.iter().flatten().any(|x| !x.is_finite() || *x < 0.) {
            return Err(OptionletSurfaceError::InvalidVolatility);
        }
        let times: Vec<_> = dates
            .iter()
            .map(|d| clock.year_fraction(reference, *d, None, None))
            .collect();
        if times[0] <= 0.
            || times.iter().any(|t| !t.is_finite())
            || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(OptionletSurfaceError::InvalidGrid);
        }
        let smiles = rows
            .into_iter()
            .map(|row| fit(strikes.clone(), row))
            .collect::<Result<_, _>>()
            .map_err(|_| OptionletSurfaceError::InvalidGrid)?;
        Ok(Self {
            reference,
            clock,
            dates,
            times,
            strikes,
            smiles,
            fit,
        })
    }
    pub fn reference_date(&self) -> Date {
        self.reference
    }
    pub fn clock(&self) -> &DayCounter {
        &self.clock
    }
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
    pub fn times(&self) -> &[f64] {
        &self.times
    }
    pub fn strikes(&self) -> &[f64] {
        &self.strikes
    }

    pub fn volatility(
        &self,
        date: Date,
        strike: f64,
        extrapolate: bool,
    ) -> Result<f64, OptionletSurfaceError> {
        if date < self.reference || (!extrapolate && date > self.dates[self.dates.len() - 1]) {
            return Err(OptionletSurfaceError::OutOfRange);
        }
        self.volatility_at_time(
            self.clock.year_fraction(self.reference, date, None, None),
            strike,
            extrapolate,
        )
    }
    /// As in QuantLib, dates from the reference date to the first knot are
    /// allowed by default. Extrapolation extends the boundary polynomial.
    pub fn volatility_at_time(
        &self,
        t: f64,
        strike: f64,
        extrapolate: bool,
    ) -> Result<f64, OptionletSurfaceError> {
        if !t.is_finite()
            || t < 0.
            || !strike.is_finite()
            || (!extrapolate
                && (t > self.times[self.times.len() - 1]
                    || strike < self.strikes[0]
                    || strike > self.strikes[self.strikes.len() - 1]))
        {
            return Err(OptionletSurfaceError::OutOfRange);
        }
        let section = self.smiles.iter().map(|smile| smile.eval(strike)).collect();
        let vol = (self.fit)(self.times.clone(), section)
            .map_err(|_| OptionletSurfaceError::InvalidVolatility)?
            .eval(t);
        if vol.is_finite() && vol >= 0. {
            Ok(vol)
        } else {
            Err(OptionletSurfaceError::InvalidVolatility)
        }
    }
}

impl CapTermVolSurface {
    pub fn new(
        reference: Date,
        clock: DayCounter,
        dates: Vec<Date>,
        strikes: Vec<f64>,
        rows: Vec<Vec<f64>>,
    ) -> Result<Self, OptionletSurfaceError> {
        Self::build(
            reference,
            clock,
            dates,
            strikes,
            rows,
            NaturalCubicSpline::try_new,
        )
    }
    /// Tenors advance from the volatility reference date, not the first swap spot date.
    pub fn from_tenors(
        reference: Date,
        clock: DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        tenors: &[Period],
        strikes: Vec<f64>,
        rows: Vec<Vec<f64>>,
    ) -> Result<Self, OptionletSurfaceError> {
        if tenors
            .first()
            .is_none_or(|&p| Period::Days(0).compare_length(p) != Some(std::cmp::Ordering::Less))
            || tenors
                .windows(2)
                .any(|w| w[0].compare_length(w[1]) != Some(std::cmp::Ordering::Less))
        {
            return Err(OptionletSurfaceError::InvalidGrid);
        }
        let dates = tenors
            .iter()
            .map(|&tenor| calendar.try_advance(reference, tenor, convention, false))
            .collect::<Result<_, _>>()?;
        Self::new(reference, clock, dates, strikes, rows)
    }
}

impl StrippedOptionletSurface {
    pub fn new(
        reference: Date,
        clock: DayCounter,
        fixing_dates: Vec<Date>,
        strikes: Vec<f64>,
        rows: Vec<Vec<f64>>,
    ) -> Result<Self, OptionletSurfaceError> {
        Self::build(
            reference,
            clock,
            fixing_dates,
            strikes,
            rows,
            LinearInterpolator::try_new,
        )
    }
}
