//! Spot-starting cap quotes exclude their first reset. The remaining legs must
//! be true prefixes before marginal optionlet prices can be extracted.
use crate::{
    CapTermVolSurface, DatedStripPeriod, OptionletModel, OptionletStripError,
    OptionletSurfaceError, StrippedOptionletSurface, strip_dated_optionlets,
};
use ql_curves::{RateIndex, RateIndexError, YieldTermStructure};
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, IborCoupon, IborCouponConvention, IborCouponError,
    IborCouponForecast, IndexMarket,
};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MarketCapStripError {
    #[error("cap quote schedule is not an increasing nested ladder")]
    InvalidLadder,
    #[error("market date or projection does not describe a live optionlet")]
    InvalidMarket,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Overnight(#[from] ql_instruments::OvernightCouponError),
    #[error(transparent)]
    Surface(#[from] OptionletSurfaceError),
    #[error(transparent)]
    Strip(#[from] OptionletStripError),
}

#[derive(Clone, Debug)]
pub struct SpotIborCapLadder {
    as_of: Date,
    quote_dates: Vec<Date>,
    coupons: Vec<IborCoupon>,
}

impl SpotIborCapLadder {
    /// Each pair gives the expiry date used to look up the *term quote* and
    /// its actual accrual schedule. Start with two scheduled periods, then add
    /// one per benchmark. Term expiry, last fixing and last payment need not coincide.
    pub fn from_schedules(
        as_of: Date,
        index: Arc<RateIndex>,
        benchmarks: &[(Date, Schedule)],
        payment_lag: u32,
        forecast: IborCouponForecast,
    ) -> Result<Self, MarketCapStripError> {
        let lag = i32::try_from(payment_lag).map_err(|_| MarketCapStripError::InvalidLadder)?;
        if benchmarks.is_empty() || index.is_overnight() {
            return Err(MarketCapStripError::InvalidLadder);
        }
        let spot = index.value_date(
            index
                .fixing_calendar()
                .try_adjust(as_of, BusinessDayConvention::Following)?,
        )?;
        let mut coupons = Vec::with_capacity(benchmarks.len());
        let mut quote_dates = Vec::with_capacity(benchmarks.len());
        for (i, (date, sched)) in benchmarks.iter().enumerate() {
            if *date <= as_of
                || quote_dates.last().is_some_and(|d| d >= date)
                || sched.dates().first() != Some(&spot)
                || sched.len() != i + 3
            {
                return Err(MarketCapStripError::InvalidLadder);
            }
            let refs = sched.floating_coupon_reference_periods(index.tenor(), sched.convention)?;
            for (j, (w, r)) in sched.dates().windows(2).zip(refs).skip(1).enumerate() {
                let pay = sched.calendar.try_advance(
                    w[1],
                    Period::Days(lag),
                    index.business_day_convention(),
                    false,
                )?;
                let coupon = IborCoupon::resolve(
                    index.clone(),
                    w[0],
                    w[1],
                    pay,
                    index.day_counter().clone(),
                    Some(r),
                    IborCouponConvention {
                        forecast,
                        ..Default::default()
                    },
                )?;
                if j == i {
                    coupons.push(coupon)
                } else if coupons[j] != coupon {
                    return Err(MarketCapStripError::InvalidLadder);
                }
            }
            quote_dates.push(*date);
        }
        Ok(Self {
            as_of,
            quote_dates,
            coupons,
        })
    }
    pub fn coupons(&self) -> &[IborCoupon] {
        &self.coupons
    }
    /// Resolve actual index forwards and payment DFs, sample the term smile
    /// at each cap length, then strip each strike on the common dated ladder.
    pub fn calibrate<F: YieldTermStructure<f64> + ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        terms: &CapTermVolSurface,
        model: OptionletModel<f64>,
    ) -> Result<StrippedOptionletSurface, MarketCapStripError> {
        if market.as_of != self.as_of {
            return Err(MarketCapStripError::InvalidMarket);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, discount.reference_date())?;
        let mut periods = Vec::with_capacity(self.coupons.len());
        for c in &self.coupons {
            let fixing = c.fixing_date();
            if fixing <= self.as_of
                || fixing <= terms.reference_date()
                || c.payment_date() <= discount.reference_date()
            {
                return Err(MarketCapStripError::InvalidMarket);
            }
            periods.push(DatedStripPeriod {
                fixing,
                payment: c.payment_date(),
                expiry: terms
                    .clock()
                    .year_fraction(terms.reference_date(), fixing, None, None),
                accrual: c.accrual_fraction(),
                forward: c.value(market, 1., 1., 0.)?.fixing,
                discount: disc.at(c.payment_date())?,
            });
        }
        strip_market_surface(terms, model, &periods, &self.quote_dates)
    }
}

pub(crate) fn strip_market_surface(
    terms: &CapTermVolSurface,
    model: OptionletModel,
    periods: &[DatedStripPeriod],
    quote_dates: &[Date],
) -> Result<StrippedOptionletSurface, MarketCapStripError> {
    let mut rows = vec![Vec::with_capacity(terms.strikes().len()); periods.len()];
    for &strike in terms.strikes() {
        let quotes = quote_dates
            .iter()
            .map(|&d| terms.volatility(d, strike, true))
            .collect::<Result<Vec<_>, _>>()?;
        // Put-call parity leaves the marginal time value (and thus the vol)
        // invariant to the choice of cap or floor at a strike.
        for (row, node) in rows.iter_mut().zip(strip_dated_optionlets(
            model, periods, &quotes, strike, true,
        )?) {
            row.push(node.volatility);
        }
    }
    Ok(StrippedOptionletSurface::new(
        terms.reference_date(),
        terms.clock().clone(),
        periods.iter().map(|p| p.fixing).collect(),
        terms.strikes().to_vec(),
        rows,
    )?)
}
