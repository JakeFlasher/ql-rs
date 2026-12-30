//! Resolve fixed-coupon bullet bonds from an accrual schedule and payment calendar.
use super::{
    DatedFixedBond, DatedFixedBondError, DatedFixedCoupon, DatedPrincipal, FixedRateBondSpec,
};
use ql_curves::{Compounding, InterestRate};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, DateGenerationRule, Frequency, Period, Schedule,
    ScheduleBuilder,
};

/// Payment lag and ex-coupon offsets are in business days. Redemption shares
/// the final coupon's payment date but never its ex-coupon treatment.
#[derive(Clone, Copy, Debug)]
pub struct FixedBondPayments<'a> {
    pub calendar: &'a BitsetCalendar,
    pub convention: BusinessDayConvention,
    pub payment_lag_days: u32,
    pub ex_coupon_days: Option<(&'a BitsetCalendar, u32)>,
    pub redemption_per_100: f64,
}

impl DatedFixedBond {
    /// Coupon references follow the supplied schedule's regularity flags. The
    /// tenor is explicit because a resolved Schedule does not retain it.
    pub fn from_schedule(
        schedule: &Schedule,
        tenor: Period,
        rate: InterestRate<f64>,
        face: f64,
        pay: FixedBondPayments<'_>,
    ) -> Result<Self, DatedFixedBondError> {
        use DatedFixedBondError::{InvalidDates, InvalidNotional};
        let dates = schedule.dates();
        if !face.is_finite()
            || face <= 0.0
            || !pay.redemption_per_100.is_finite()
            || pay.redemption_per_100 < 0.0
        {
            return Err(InvalidNotional);
        }
        let references = schedule
            .coupon_reference_periods(tenor)
            .map_err(|_| InvalidDates)?;
        let lag = i32::try_from(pay.payment_lag_days).map_err(|_| InvalidDates)?;
        let mut coupons = Vec::with_capacity(dates.len() - 1);
        for (i, w) in dates.windows(2).enumerate() {
            let (start, end) = (w[0], w[1]);
            let payment_date = pay
                .calendar
                .try_advance(end, Period::Days(lag), pay.convention, false)
                .map_err(|_| InvalidDates)?;
            let ex_coupon_date = match pay.ex_coupon_days {
                Some((cal, n)) if n > 0 => Some(
                    cal.try_advance(
                        payment_date,
                        Period::Days(-i32::try_from(n).map_err(|_| InvalidDates)?),
                        BusinessDayConvention::Preceding,
                        false,
                    )
                    .map_err(|_| InvalidDates)?,
                ),
                _ => None,
            };
            let (rs, re) = references[i];
            coupons.push(DatedFixedCoupon {
                accrual_start: start,
                accrual_end: end,
                reference_start: rs,
                reference_end: re,
                payment_date,
                ex_coupon_date,
                notional: face,
                rate: rate.clone(),
            });
        }
        let payment_date = coupons.last().ok_or(InvalidDates)?.payment_date;
        Self::try_new(
            dates[0],
            coupons,
            vec![DatedPrincipal {
                payment_date,
                face_repaid: face,
                amount: ql_math::scaled_math::mul_ratio(face, pay.redemption_per_100, 100.),
            }],
        )
    }
}

impl FixedRateBondSpec {
    /// Resolve day-count-based fixed coupons for clean/dirty quote and yield
    /// analytics. The legacy `resolve` uses equal coupon amounts per period.
    pub fn try_resolve_dated(&self) -> Result<DatedFixedBond, DatedFixedBondError> {
        if matches!(self.frequency, Frequency::Once | Frequency::NoFrequency) {
            return Err(DatedFixedBondError::InvalidDates);
        }
        let tenor = self.frequency.into();
        let schedule = ScheduleBuilder::new(
            self.effective_date,
            self.maturity_date,
            tenor,
            self.calendar.clone(),
        )
        .convention(self.bdc)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .map_err(|_| DatedFixedBondError::InvalidDates)?;
        let rate = InterestRate::try_new(
            self.coupon_rate,
            self.day_counter.clone(),
            Compounding::Simple,
        )?;
        DatedFixedBond::from_schedule(
            &schedule,
            tenor,
            rate,
            self.notional,
            FixedBondPayments {
                calendar: &self.calendar,
                convention: self.bdc,
                payment_lag_days: 0,
                ex_coupon_days: None,
                redemption_per_100: 100.,
            },
        )
    }
}
