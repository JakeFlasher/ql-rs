use super::{MonthlyYoyCurve, MonthlyYoyCurveError as Error, MonthlyYoyTerms};
use crate::{CpiInterpolation, DatedYoyError, DatedYoySwap, YoyHistory, cpi_month_offset};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real};
use ql_curves::{FrozenDiscount, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter, days_in_month};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonthlyYoyPillar {
    /// Last monthly rate the final coupon can actually use.
    LastUsed,
    /// QuantLib LastRelevantDate: pass the explicit helper start date, or
    /// the maturity date for a relative-start helper. Ties favor the left month.
    DominantAt(Date),
}

#[derive(Clone, Debug)]
pub struct DatedYoyRateHelper {
    trade: DatedYoySwap,
    quote: f64,
    pillar: Date,
    earliest: Date,
    latest: Date,
}
impl DatedYoyRateHelper {
    pub fn new(trade: DatedYoySwap, quote: f64, mode: MonthlyYoyPillar) -> Result<Self, Error> {
        if !quote.is_finite() || quote <= -1. {
            return Err(Error::InvalidLadder);
        }
        let end = trade
            .yoy_leg()
            .last()
            .ok_or(Error::InvalidLadder)?
            .observation;
        let earliest = end.first_month();
        let latest = if trade.interpolation() == CpiInterpolation::Linear {
            cpi_month_offset(earliest, 1)?
        } else {
            earliest
        };
        let pillar = match mode {
            MonthlyYoyPillar::LastUsed => end.latest_month(),
            MonthlyYoyPillar::DominantAt(d) => {
                let (y, m, day) = d.ymd();
                if (day - 1) * 2 > days_in_month(y, m) {
                    latest
                } else {
                    earliest
                }
            }
        };
        Ok(Self {
            trade,
            quote,
            pillar,
            earliest,
            latest,
        })
    }
    pub fn quote(&self) -> f64 {
        self.quote
    }
    pub fn earliest_date(&self) -> Date {
        self.earliest
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    pub fn implied_quote<T: Real>(
        &self,
        c: &MonthlyYoyCurve<T>,
        m: &MonthlyYoyMarket<'_>,
    ) -> Result<T, Error> {
        // Only YoY-rate knots vary. Nominal DFs, observed prints and optional
        // zero-CPI projection belong to the exogenous market.
        let mut cpi = |d| -> Result<T, Error> {
            let f = m
                .forecast_cpi
                .ok_or(DatedYoyError::MissingCpiProjection(d))?;
            Ok(T::from_f64(f(d)?))
        };
        self.trade
            .price(
                m.as_of,
                m.history,
                &FrozenDiscount(m.discount),
                m.discount_clock,
                m.dates,
                T::zero(),
                T::zero(),
                |d| c.monthly_rate(d),
                Some(&mut cpi),
            )?
            .fair_fixed_rate
            .ok_or(Error::InvalidLadder)
    }
}
pub struct MonthlyYoyMarket<'a> {
    pub as_of: Date,
    pub history: YoyHistory<'a>,
    pub discount: &'a dyn YieldTermStructure<f64>,
    pub discount_clock: &'a DayCounter,
    pub dates: SwapValuationDates,
    /// Supplemental CPI projection for historical-ratio interpolation only.
    pub forecast_cpi: Option<&'a dyn Fn(Date) -> Result<f64, Error>>,
}

#[derive(Clone, Debug)]
pub struct MonthlyYoyCalibration {
    pub curve: MonthlyYoyCurve,
    /// D(non-base YoY knots)/D(par quotes), holding all exogenous inputs fixed.
    pub quote_sensitivity: DMatrix<f64>,
}
impl MonthlyYoyCalibration {
    pub fn fit(
        terms: MonthlyYoyTerms,
        m: &MonthlyYoyMarket<'_>,
        helpers: &[DatedYoyRateHelper],
    ) -> Result<Self, Error> {
        let n = helpers.len();
        if n == 0
            || helpers[0].pillar <= terms.base_month
            || helpers.windows(2).any(|h| h[0].pillar >= h[1].pillar)
        {
            return Err(Error::InvalidLadder);
        }
        let pillars: Vec<_> = helpers.iter().map(|h| h.pillar).collect();
        // The par quotes are affine in the YoY knots. Measure the actual
        // discounted swap matrix at a regular flat curve, not at the origin
        // of an approximate time-grid swap.
        let mut rhs = DVector::zeros(n);
        let mut jac = DMatrix::zeros(n, n);
        for col in 0..n {
            let seed: Vec<_> = (0..n)
                .map(|i| Dual {
                    val: terms.base_rate,
                    d: [f64::from(i == col)],
                })
                .collect();
            let c = MonthlyYoyCurve::new(terms.clone(), &pillars, &seed)?;
            for (i, h) in helpers.iter().enumerate() {
                let q = h.implied_quote(&c, m)?;
                jac[(i, col)] = q.d[0];
                if col == 0 {
                    rhs[i] = h.quote - q.val;
                }
            }
        }
        let lu = crate::quote_lu(jac).ok_or(Error::InvalidLadder)?;
        let rates = lu
            .solve(&rhs)
            .ok_or(Error::InvalidLadder)?
            .add_scalar(terms.base_rate);
        let inv = lu.try_inverse().ok_or(Error::InvalidLadder)?;
        let curve = MonthlyYoyCurve::new(terms, &pillars, rates.as_slice())?;
        if !inv.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidLadder);
        }
        for h in helpers {
            if (h.implied_quote(&curve, m)? - h.quote).abs() > 1e-12 * (1. + h.quote.abs()) {
                return Err(Error::InvalidLadder);
            }
        }
        Ok(Self {
            curve,
            quote_sensitivity: inv,
        })
    }
}
