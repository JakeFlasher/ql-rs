//! Unrounded conventional real prices per 100 par. No projected CPI, nominal
//! bond yield, floor premium or settlement-invoice rounding enters these quotes.
use crate::CpiBondQuote;
use ql_ad::{Dual2, Real, try_ift_lift_1d};
use ql_instruments::DatedBondPrice;
use ql_math::brent_solve;
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, Period, TimeError, days_in_month};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkerRealYieldTerms {
    /// Start of interest accrual; for TIPS this is the dated date, not reopening.
    pub dated_date: Date,
    /// Original issue/delivery date. Settlement cannot precede it.
    pub issue_date: Date,
    pub first_coupon: Date,
    pub maturity: Date,
    /// Annual real coupon as a decimal (0.0125 = 1.25%).
    pub annual_real_coupon: f64,
}
#[derive(Clone, Copy, Debug)]
pub enum LinkerRealMarket<'a> {
    /// Modern 3-month-lag gilt. The calendar counts UK business days backwards
    /// from the dividend; settlement *on* the DMO ex-dividend date is still cum.
    UkThreeMonth {
        calendar: &'a BitsetCalendar,
        final_rpi_published: bool,
    },
    /// Conventional US TIPS with a regular first coupon from the dated date.
    UsTips,
}
#[derive(Debug, PartialEq, Error)]
pub enum LinkerRealYieldError {
    #[error("invalid issue, settlement, coupon or unadjusted semiannual schedule")]
    InvalidTerms,
    #[error(
        "the final UK RPI was published: the DMO final known-cash formula uses a nominal yield"
    )]
    FinalIndexedCashKnown,
    #[error("invalid yield, index ratio or unrepresentable price")]
    InvalidValue,
    #[error("positive dirty price and monotone finite-price bracket required")]
    NoYield,
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkerRealPrice<T: Real = f64> {
    pub dirty_per_100: T,
    pub clean_per_100: T,
    pub accrued_per_100: T,
}
impl<T: Real> LinkerRealPrice<T> {
    /// Multiply by the supplied settlement index ratio. This does not round
    /// statutory reference CPI, auction price, accrued interest or invoice cash.
    pub fn to_indexed(&self, ratio: T) -> Result<CpiBondQuote<T>, LinkerRealYieldError> {
        if !ratio.all_lanes_finite() || ratio.val() <= 0. {
            return Err(LinkerRealYieldError::InvalidValue);
        }
        let (dirty, clean, accrued) = (
            self.dirty_per_100 * ratio,
            self.clean_per_100 * ratio,
            self.accrued_per_100 * ratio,
        );
        if ![dirty, clean, accrued].iter().all(|v| v.all_lanes_finite()) {
            return Err(LinkerRealYieldError::InvalidValue);
        }
        Ok(CpiBondQuote {
            dirty_per_100: dirty,
            clean_per_100: clean,
            accrued_per_100: accrued,
        })
    }
}

/// One settlement's real principal and coupon entitlements. Only an initial
/// short UK coupon is supported in addition to regular semiannual periods;
/// no long first, odd final, varying coupon, EOM-switch or 8-month UK convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkerRealYield {
    fraction_to_next: f64,
    next_coupon: f64,
    later_count: u32,
    regular_coupon: f64,
    accrued: f64,
    simple_first: bool,
}
fn month(d: Date) -> i32 {
    d.year() * 12 + i32::from(d.month()) - 1
}

impl LinkerRealYield {
    pub fn resolve(
        t: LinkerRealYieldTerms,
        settlement: Date,
        market: LinkerRealMarket<'_>,
    ) -> Result<Self, LinkerRealYieldError> {
        use LinkerRealYieldError::InvalidTerms;
        if t.dated_date > t.issue_date
            || t.issue_date >= t.first_coupon
            || t.first_coupon > t.maturity
            || settlement < t.issue_date
            || settlement >= t.maturity
            || !t.annual_real_coupon.is_finite()
            || t.annual_real_coupon < 0.
            || t.first_coupon.day() != t.maturity.day()
            || (month(t.maturity) - month(t.first_coupon)) % 6 != 0
        {
            return Err(InvalidTerms);
        }
        let start = month(t.first_coupon);
        let day = t.first_coupon.day();
        let date = |m: i32| Date::from_ymd(m.div_euclid(12), (m.rem_euclid(12) + 1) as u8, day);
        // A regular roll day must exist in both coupon months every year.
        if day
            > days_in_month(2001, t.first_coupon.month())
                .min(days_in_month(2001, ((start - 6).rem_euclid(12) + 1) as u8))
        {
            return Err(InvalidTerms);
        }
        let first_prev = date(start - 6)?;
        if t.dated_date < first_prev || t.dated_date >= t.first_coupon {
            return Err(InvalidTerms);
        }
        let mut m = start + 6 * ((month(settlement) - start) / 6).max(0);
        if date(m)? <= settlement {
            m += 6;
        }
        let (next, prev) = (date(m)?, date(m - 6)?);
        let (simple_first, cum) = match market {
            LinkerRealMarket::UkThreeMonth {
                calendar,
                final_rpi_published,
            } => {
                if final_rpi_published {
                    return Err(LinkerRealYieldError::FinalIndexedCashKnown);
                }
                let last_cum = calendar.try_advance(
                    next,
                    Period::Days(-7),
                    BusinessDayConvention::Preceding,
                    false,
                )?;
                (false, settlement <= last_cum)
            }
            LinkerRealMarket::UsTips => {
                if t.dated_date != first_prev || day != 15 {
                    return Err(InvalidTerms);
                }
                (true, true)
            }
        };
        let den = f64::from(next - prev);
        let accrued_from = prev.max(t.dated_date);
        let regular_coupon = 50. * t.annual_real_coupon;
        let current = regular_coupon * (f64::from(next - accrued_from) / den);
        let accrued = regular_coupon
            * (if cum {
                f64::from(settlement - accrued_from)
            } else {
                -f64::from(next - settlement)
            } / den);
        if !current.is_finite() || !accrued.is_finite() {
            return Err(InvalidTerms);
        }
        Ok(Self {
            fraction_to_next: f64::from(next - settlement) / den,
            next_coupon: if cum { current } else { 0. },
            later_count: ((month(t.maturity) - m) / 6) as u32,
            regular_coupon,
            accrued,
            simple_first,
        })
    }

    /// Real price at a semiannually compounded annual real yield in decimals.
    pub fn price<T: Real>(
        &self,
        real_yield: T,
    ) -> Result<LinkerRealPrice<T>, LinkerRealYieldError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !real_yield.all_lanes_finite() || real_yield.val() <= -2. {
                return Err(LinkerRealYieldError::InvalidValue);
            }
            let half = real_yield * 0.5;
            let v = T::one() / (T::one() + half);
            let first_df = if self.simple_first {
                T::one() / (T::one() + half * self.fraction_to_next)
            } else {
                (-half.ln_1p() * self.fraction_to_next).exp()
            };
            // Accumulate v^n and v+...+v^n without division by yield at par.
            let (mut power, mut sum) = (T::one(), T::zero());
            let (mut block, mut coupons) = (v, v);
            let mut n = self.later_count;
            while n > 0 {
                if n & 1 != 0 {
                    sum += power * coupons;
                    power *= block;
                }
                n >>= 1;
                if n != 0 {
                    coupons *= T::one() + block;
                    block *= block;
                }
            }
            let dirty = (sum * self.regular_coupon + power * 100. + self.next_coupon) * first_df;
            let clean = dirty - self.accrued;
            if !dirty.all_lanes_finite() || dirty.val() <= 0. || !clean.all_lanes_finite() {
                return Err(LinkerRealYieldError::InvalidValue);
            }
            Ok(LinkerRealPrice {
                dirty_per_100: dirty,
                clean_per_100: clean,
                accrued_per_100: T::from_f64(self.accrued),
            })
        })
    }
    /// Invert a real clean or dirty price per 100. Price sensitivities follow
    /// the implicit function theorem, not the root solver's control flow.
    pub fn yield_from_price<T: Real>(
        &self,
        price: DatedBondPrice<T>,
        bracket: (f64, f64),
    ) -> Result<T, LinkerRealYieldError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            use LinkerRealYieldError::NoYield;
            let target = match price {
                DatedBondPrice::Clean(x) => x + self.accrued,
                DatedBondPrice::Dirty(x) => x,
            };
            let (a, b) = bracket;
            if !target.all_lanes_finite()
                || target.val() <= 0.
                || !a.is_finite()
                || !b.is_finite()
                || a >= b
                || a <= -2.
            {
                return Err(NoYield);
            }
            let fa = self.price(a)?.dirty_per_100;
            let fb = self.price(b)?.dirty_per_100;
            if fa <= fb || target.val() > fa || target.val() < fb {
                return Err(NoYield);
            }
            let y = brent_solve(
                |v| {
                    self.price(v)
                        .map_or(f64::NAN, |p| p.dirty_per_100 - target.val())
                },
                a,
                b,
                1e-14,
                160,
            )
            .map_err(|_| NoYield)?;
            let jet = self.price(Dual2::<1>::variable(y, 0))?.dirty_per_100;
            if jet.d1[0] >= 0. {
                return Err(NoYield);
            }
            try_ift_lift_1d(
                y,
                |v: T| {
                    self.price(v)
                        .map_or(T::from_f64(f64::NAN), |p| p.dirty_per_100 - target)
                },
                T::from_f64(jet.d1[0]),
                jet.d2[0][0],
            )
            .map_err(|_| NoYield)
        })
    }
}
