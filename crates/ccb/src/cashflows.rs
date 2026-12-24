use crate::calendar::ChinaExchangeCalendar;
use crate::contract::{CouponKind, DayCountConvention, ValidatedContractSpec};
use crate::errors::CbContractError;
use ql_time::{BusinessDayConvention, Date, DayCounter, Frequency};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedCoupon {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
    pub rate: Option<f64>,
    pub amount: Option<f64>,
    pub ex_coupon_date: Option<Date>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AccruedInterest {
    pub amount: f64,
    pub fraction: f64,
    pub clean_price: f64,
    pub dirty_price: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForwardRateCurve {
    pub times: Vec<f64>,
    pub rates: Vec<f64>,
}

impl ForwardRateCurve {
    pub fn new(times: Vec<f64>, rates: Vec<f64>) -> Result<Self, CbContractError> {
        let curve = Self { times, rates };
        curve.validate()?;
        Ok(curve)
    }

    pub fn validate(&self) -> Result<(), CbContractError> {
        if self.times.is_empty()
            || self.times.len() != self.rates.len()
            || self
                .times
                .iter()
                .any(|time| !time.is_finite() || *time < 0.0)
            || self.rates.iter().any(|rate| !rate.is_finite())
            || self.times.windows(2).any(|window| window[1] <= window[0])
        {
            return Err(CbContractError::InvalidNumber {
                field: "forward curve".into(),
                rule: "finite, ordered, and non-empty".into(),
            });
        }
        Ok(())
    }

    pub fn rate_at(&self, time: f64) -> f64 {
        if self.times.is_empty() || self.times.len() != self.rates.len() {
            return 0.0;
        }
        let index = self.times.partition_point(|pillar| *pillar <= time);
        if index == 0 {
            return self.rates[0];
        }
        if index >= self.rates.len() {
            return *self.rates.last().unwrap_or(&0.0);
        }
        let left = index - 1;
        let weight = (time - self.times[left]) / (self.times[index] - self.times[left]);
        self.rates[left] + weight * (self.rates[index] - self.rates[left])
    }

    pub fn bumped(&self, shift: f64) -> Result<Self, CbContractError> {
        if !shift.is_finite() {
            return Err(CbContractError::InvalidNumber {
                field: "forward curve bump".into(),
                rule: "finite".into(),
            });
        }
        Self::new(
            self.times.clone(),
            self.rates.iter().map(|rate| rate + shift).collect(),
        )
    }
}

/// Realized historical rate fixing for a floating coupon index on a specific date.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoricalRateFixing {
    pub index: String,
    pub fixing_date: Date,
    pub rate: f64,
}

/// Checked table of realized historical floating-index fixings keyed by `(index, fixing_date)`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HistoricalFixingTable {
    pub fixings: Vec<HistoricalRateFixing>,
}

impl HistoricalFixingTable {
    pub fn new(fixings: Vec<HistoricalRateFixing>) -> Result<Self, CbContractError> {
        let table = Self { fixings };
        table.validate()?;
        Ok(table)
    }

    pub fn validate(&self) -> Result<(), CbContractError> {
        for (i, entry) in self.fixings.iter().enumerate() {
            if entry.index.trim().is_empty() {
                return Err(CbContractError::InvalidNumber {
                    field: "historical fixing index".into(),
                    rule: "non-empty identifier".into(),
                });
            }
            if !entry.rate.is_finite() {
                return Err(CbContractError::InvalidNumber {
                    field: "historical fixing rate".into(),
                    rule: "finite".into(),
                });
            }
            for later in &self.fixings[(i + 1)..] {
                if entry.index == later.index
                    && entry.fixing_date == later.fixing_date
                    && (entry.rate - later.rate).abs() > 0.0
                {
                    return Err(CbContractError::InvalidNumber {
                        field: "historical fixing table".into(),
                        rule: "consistent rate for duplicate (index, fixing_date)".into(),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn rate_for(&self, index: &str, fixing_date: Date) -> Option<f64> {
        self.fixings
            .iter()
            .find(|entry| entry.index == index && entry.fixing_date == fixing_date)
            .map(|entry| entry.rate)
    }
}

pub fn resolve_coupons(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
) -> Result<Vec<ResolvedCoupon>, CbContractError> {
    resolve_coupons_with_curve(spec, calendar, None)
}

pub fn resolve_coupons_with_curve(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    forward_curve: Option<&ForwardRateCurve>,
) -> Result<Vec<ResolvedCoupon>, CbContractError> {
    let accrual_start_date = spec.spec.accrual_start_date.unwrap_or(spec.spec.issue_date);
    resolve_coupons_with_curve_at(spec, calendar, accrual_start_date, forward_curve)
}

/// Legacy compatibility entry point that resolves floating coupons against a
/// forward curve at `reference_date`, clamping historical fixings
/// (`fixing_date < reference_date`) to `curve.rate_at(0.0)`.
///
/// Prefer [`resolve_coupons_with_fixings_at`] whenever historical fixings must
/// be preserved rather than overwritten by today's spot curve.
pub fn resolve_coupons_with_curve_at(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    reference_date: Date,
    forward_curve: Option<&ForwardRateCurve>,
) -> Result<Vec<ResolvedCoupon>, CbContractError> {
    resolve_coupons_inner(spec, calendar, reference_date, forward_curve, None, true)
}

/// Checked coupon resolution using an explicit `reference_date`, a
/// [`HistoricalFixingTable`] for seasoned floating fixings
/// (`fixing_date < reference_date`), and an optional [`ForwardRateCurve`] for
/// current/future resets (`fixing_date >= reference_date`).
///
/// Historical floating resets are never silently overwritten with
/// `curve.rate_at(0.0)`: if a past fixing is missing from `historical_fixings`,
/// this returns [`CbContractError::UnsupportedClause`]. If a realized fixing is
/// supplied on `fixing_date == reference_date`, it takes precedence over the
/// forward curve.
pub fn resolve_coupons_with_fixings_at(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    reference_date: Date,
    forward_curve: Option<&ForwardRateCurve>,
    historical_fixings: Option<&HistoricalFixingTable>,
) -> Result<Vec<ResolvedCoupon>, CbContractError> {
    resolve_coupons_inner(
        spec,
        calendar,
        reference_date,
        forward_curve,
        historical_fixings,
        false,
    )
}

fn resolve_coupons_inner(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    reference_date: Date,
    forward_curve: Option<&ForwardRateCurve>,
    historical_fixings: Option<&HistoricalFixingTable>,
    allow_legacy_past_spot_clamp: bool,
) -> Result<Vec<ResolvedCoupon>, CbContractError> {
    if let Some(curve) = forward_curve {
        curve.validate()?;
    }
    if let Some(fixings) = historical_fixings {
        fixings.validate()?;
    }
    let mut coupons = Vec::with_capacity(spec.spec.coupons.len());
    for period in &spec.spec.coupons {
        let payment_date =
            calendar.adjust(period.payment_date, BusinessDayConvention::Following)?;
        let day_counter = day_counter(&period.day_count, period.start_date, period.end_date);
        let accrual_fraction = day_counter.year_fraction(
            period.start_date,
            period.end_date,
            Some(period.start_date),
            Some(period.end_date),
        );
        let (rate, amount) = match &period.kind {
            CouponKind::Fixed { rate } => {
                if !rate.is_finite() {
                    return Err(CbContractError::InvalidNumber {
                        field: "coupon rate".into(),
                        rule: "finite".into(),
                    });
                }
                (
                    Some(*rate),
                    Some(spec.spec.face_per_unit * *rate * accrual_fraction),
                )
            }
            CouponKind::Floating { index, spread } => {
                if index.trim().is_empty() {
                    return Err(CbContractError::InvalidNumber {
                        field: "floating coupon index".into(),
                        rule: "non-empty identifier".into(),
                    });
                }
                if !spread.is_finite() {
                    return Err(CbContractError::InvalidNumber {
                        field: "floating coupon spread".into(),
                        rule: "finite".into(),
                    });
                }
                let fixing_date = period.fixing_date.unwrap_or(period.start_date);
                let accrual_start_date =
                    spec.spec.accrual_start_date.unwrap_or(spec.spec.issue_date);
                if fixing_date < accrual_start_date || fixing_date > period.end_date {
                    return Err(CbContractError::InvalidChronology {
                        field: "floating coupon fixing date".into(),
                    });
                }
                let base_rate = if fixing_date < reference_date {
                    if let Some(fixed) =
                        historical_fixings.and_then(|table| table.rate_for(index, fixing_date))
                    {
                        fixed
                    } else if allow_legacy_past_spot_clamp {
                        let curve = forward_curve.ok_or_else(|| {
                            CbContractError::UnsupportedClause(
                                "floating coupon requires an explicit forward curve".into(),
                            )
                        })?;
                        curve.rate_at(0.0)
                    } else {
                        return Err(CbContractError::UnsupportedClause(format!(
                            "missing historical floating fixing for index {index} on {fixing_date}"
                        )));
                    }
                } else if fixing_date == reference_date {
                    if let Some(fixed) =
                        historical_fixings.and_then(|table| table.rate_for(index, fixing_date))
                    {
                        fixed
                    } else {
                        let curve = forward_curve.ok_or_else(|| {
                            CbContractError::UnsupportedClause(
                                "floating coupon requires an explicit forward curve".into(),
                            )
                        })?;
                        curve.rate_at(0.0)
                    }
                } else {
                    let curve = forward_curve.ok_or_else(|| {
                        CbContractError::UnsupportedClause(
                            "floating coupon requires an explicit forward curve".into(),
                        )
                    })?;
                    let fixing_time =
                        day_counter.year_fraction(reference_date, fixing_date, None, None);
                    curve.rate_at(fixing_time.max(0.0))
                };
                let rate = base_rate + *spread;
                (
                    Some(rate),
                    Some(spec.spec.face_per_unit * rate * accrual_fraction),
                )
            }
        };
        if rate.is_some_and(|value| !value.is_finite())
            || amount.is_some_and(|value| !value.is_finite())
        {
            return Err(CbContractError::InvalidNumber {
                field: "resolved coupon".into(),
                rule: "finite rate and amount".into(),
            });
        }
        let ex_coupon_date = if period.ex_coupon_days == 0 {
            None
        } else {
            let mut date = payment_date;
            let mut remaining = period.ex_coupon_days;
            while remaining > 0 {
                date = date.add_days(-1);
                if calendar.is_business_day(date)? {
                    remaining -= 1;
                }
            }
            Some(date)
        };
        coupons.push(ResolvedCoupon {
            accrual_start: period.start_date,
            accrual_end: period.end_date,
            payment_date,
            accrual_fraction,
            rate,
            amount,
            ex_coupon_date,
        });
    }
    Ok(coupons)
}

pub fn accrued_interest(
    coupon: &ResolvedCoupon,
    valuation_date: Date,
    face_per_unit: f64,
) -> AccruedInterest {
    accrued_interest_with_day_counter(
        coupon,
        valuation_date,
        face_per_unit,
        &DayCounter::Act365Fixed,
    )
}

pub fn accrued_interest_with_day_counter(
    coupon: &ResolvedCoupon,
    valuation_date: Date,
    face_per_unit: f64,
    day_counter: &DayCounter,
) -> AccruedInterest {
    if valuation_date <= coupon.accrual_start {
        return AccruedInterest {
            amount: 0.0,
            fraction: 0.0,
            clean_price: 0.0,
            dirty_price: 0.0,
        };
    }
    if valuation_date >= coupon.payment_date {
        return AccruedInterest {
            // Once the payment date has passed the period is no longer the
            // current accrual.  A full-period amount here made clean/dirty
            // conversion jump at the payment boundary and returned a
            // contradictory dirty price of zero.
            amount: 0.0,
            fraction: 0.0,
            clean_price: 0.0,
            dirty_price: 0.0,
        };
    }
    if valuation_date >= coupon.accrual_end {
        let amount = coupon.amount.unwrap_or(0.0);
        return AccruedInterest {
            amount,
            fraction: 1.0,
            clean_price: 0.0,
            dirty_price: amount / face_per_unit * 100.0,
        };
    }
    let full_yf = day_counter.year_fraction(
        coupon.accrual_start,
        coupon.accrual_end,
        Some(coupon.accrual_start),
        Some(coupon.accrual_end),
    );
    let elapsed_yf = day_counter.year_fraction(
        coupon.accrual_start,
        valuation_date,
        Some(coupon.accrual_start),
        Some(coupon.accrual_end),
    );
    let fraction = if full_yf > 0.0 {
        (elapsed_yf / full_yf).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let amount = coupon.amount.unwrap_or(0.0) * fraction;
    AccruedInterest {
        amount,
        fraction,
        clean_price: 0.0,
        dirty_price: amount / face_per_unit * 100.0,
    }
}

/// Accrued cash amount used when a clean call/put quote is lowered into an
/// exercise settlement event.  On or after the ex-coupon date the holder is
/// not entitled to the pending coupon, so no accrued amount is added.
pub fn exercise_accrued_amount(
    coupons: &[ResolvedCoupon],
    exercise_date: Date,
    face_per_unit: f64,
) -> f64 {
    coupons
        .iter()
        .filter(|coupon| {
            exercise_date > coupon.accrual_start
                && exercise_date < coupon.payment_date
                && coupon
                    .ex_coupon_date
                    .is_none_or(|ex_date| exercise_date < ex_date)
        })
        .map(|coupon| accrued_interest(coupon, exercise_date, face_per_unit).amount)
        .sum()
}

pub fn clean_dirty_from_amount(
    clean_price: f64,
    accrued_amount: f64,
    face_per_unit: f64,
) -> Result<(f64, f64), CbContractError> {
    if !clean_price.is_finite()
        || !accrued_amount.is_finite()
        || !face_per_unit.is_finite()
        || face_per_unit <= 0.0
    {
        return Err(CbContractError::InvalidNumber {
            field: "clean/dirty price".into(),
            rule: "finite with positive face".into(),
        });
    }
    let dirty = clean_price + accrued_amount / face_per_unit * 100.0;
    if !dirty.is_finite() {
        return Err(CbContractError::InvalidNumber {
            field: "dirty price".into(),
            rule: "finite".into(),
        });
    }
    Ok((clean_price, dirty))
}

fn day_counter(kind: &DayCountConvention, start_date: Date, end_date: Date) -> DayCounter {
    match kind {
        DayCountConvention::Act365Fixed => DayCounter::Act365Fixed,
        DayCountConvention::Act360 => DayCounter::Act360,
        DayCountConvention::ActActIcma => DayCounter::ActActIcma {
            frequency: {
                let days = end_date - start_date;
                if days >= 300 {
                    Frequency::Annual
                } else if days >= 135 {
                    Frequency::Semiannual
                } else if days >= 60 {
                    Frequency::Quarterly
                } else {
                    Frequency::Monthly
                }
            },
        },
    }
}
