//! Strip effective annual volatilities on dated compounded overnight coupons.
//! Each cap length includes the first coupon of one common forward schedule.
use crate::market_cap_strip::strip_market_surface;
use crate::{
    CapTermVolSurface, DatedStripPeriod, MarketCapStripError, OptionletModel,
    StrippedOptionletSurface,
};
use ql_curves::{RateIndex, YieldTermStructure};
use ql_instruments::{CashflowDiscount, IndexMarket, OvernightCoupon};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct OvernightCapLadder {
    reference: Date,
    quote_dates: Vec<Date>,
    coupons: Vec<OvernightCoupon>,
}

impl OvernightCapLadder {
    /// Start on the term-volatility reference date. Frequency and lag are in
    /// the quote market's calendar; the overnight index owns its fixing days.
    /// Each length must add exactly one coupon. At least two fixing nodes are
    /// needed by the stripped surface.
    pub fn new(
        reference: Date,
        index: Arc<RateIndex>,
        calendar: Arc<BitsetCalendar>,
        convention: BusinessDayConvention,
        frequency: Period,
        count: u32,
        payment_lag: u32,
    ) -> Result<Self, MarketCapStripError> {
        use MarketCapStripError::InvalidLadder;
        if !index.is_overnight() || count < 2 {
            return Err(InvalidLadder);
        }
        let count = i32::try_from(count).map_err(|_| InvalidLadder)?;
        let lag = i32::try_from(payment_lag).map_err(|_| InvalidLadder)?;
        let date = |n: i32| {
            let scale = |v: i32| v.checked_mul(n).filter(|v| *v > 0).ok_or(InvalidLadder);
            let length = match frequency {
                Period::Days(v) => Period::Days(scale(v)?),
                Period::Weeks(v) => Period::Weeks(scale(v)?),
                Period::Months(v) => Period::Months(scale(v)?),
                Period::Years(v) => Period::Years(scale(v)?),
                Period::Frequency(v, f) => Period::Frequency(scale(v)?, f),
            };
            Ok::<_, MarketCapStripError>(
                calendar.try_advance(reference, length, convention, false)?,
            )
        };
        let schedule = ScheduleBuilder::new(reference, date(count)?, frequency, calendar.clone())
            .convention(convention)
            .rule(DateGenerationRule::Forward)
            .try_build()?;
        if schedule.len() - 1 != count as usize {
            return Err(InvalidLadder);
        }
        let mut coupons = Vec::with_capacity(count as usize);
        let mut quote_dates = Vec::with_capacity(count as usize);
        for (w, n) in schedule.dates().windows(2).zip(1..=count) {
            let maturity = date(n)?;
            if w[1] != maturity {
                return Err(InvalidLadder);
            }
            let pay = calendar.try_advance(w[1], Period::Days(lag), convention, false)?;
            coupons.push(OvernightCoupon::resolve(
                index.clone(),
                w[0],
                w[1],
                pay,
                index.day_counter().clone(),
                Default::default(),
            )?);
            quote_dates.push(maturity);
        }
        Ok(Self {
            reference,
            coupons,
            quote_dates,
        })
    }
    pub fn coupons(&self) -> &[OvernightCoupon] {
        &self.coupons
    }

    /// Calibrate on flat cap/floor term quotes; the resulting model volatility
    /// is effective to each coupon's last applied fixing, not a daily-reset or
    /// instantaneous quotation. Interpolate sparse term vols onto dense cap lengths;
    /// an off-grid quote on a stub-ending cap need not be replicated exactly.
    pub fn calibrate<F: YieldTermStructure<f64> + ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        terms: &CapTermVolSurface,
        model: OptionletModel<f64>,
    ) -> Result<StrippedOptionletSurface, MarketCapStripError> {
        if terms.reference_date() != self.reference
            || self.quote_dates.last() > terms.dates().last()
        {
            return Err(MarketCapStripError::InvalidLadder);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, discount.reference_date())?;
        let mut periods = Vec::with_capacity(self.coupons.len());
        for c in &self.coupons {
            let fixing = c
                .resets()
                .last()
                .expect("resolved overnight coupon has resets")
                .observation
                .fixing_date;
            let pay = c.payment_date();
            if fixing <= market.as_of
                || fixing <= self.reference
                || pay <= discount.reference_date()
            {
                return Err(MarketCapStripError::InvalidMarket);
            }
            let (v, all_known) = c.value_with_status(market, 1., 1., 0.)?;
            if all_known {
                return Err(MarketCapStripError::InvalidMarket);
            }
            periods.push(DatedStripPeriod {
                fixing,
                payment: pay,
                expiry: terms
                    .clock()
                    .year_fraction(self.reference, fixing, None, None),
                forward: v.effective_index_rate,
                accrual: c.accrual_fraction(),
                discount: disc.at(pay)?,
            });
        }
        strip_market_surface(terms, model, &periods, &self.quote_dates)
    }
}
