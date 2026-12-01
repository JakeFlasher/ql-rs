//! Bootstrap market CDS contracts in their native quotes, retaining actual pillar dates.

use super::{DatedCds, DatedCdsValue, IsdaDiscount, price_dated_isda_cds_flags};
use crate::{CreditError, ProtectionSide, SurvivalProbabilityCurve};
use nalgebra::DMatrix;
use ql_ad::{Dual, Real};
use ql_math::brent_solve;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, Period, ScheduleBuilder,
    cds_maturity,
};
use std::sync::Arc;

/// Both annual running spreads and cash upfronts use decimal fractions (not bp or points).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DatedCdsQuote {
    ParSpread(f64),
    Upfront { coupon: f64, fraction: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatedCdsBenchmark {
    pub cds: DatedCds,
    pub quote: DatedCdsQuote,
}

impl DatedCdsBenchmark {
    /// Quarterly CDS2015 benchmark with spot protection, ACT/360 (inclusive
    /// last coupon), accrued rebate, and T+3 business-day cash settlement.
    pub fn standard(
        trade_date: Date,
        tenor: Period,
        calendar: Arc<BitsetCalendar>,
        quote: DatedCdsQuote,
    ) -> Result<Self, CreditError> {
        let rule = DateGenerationRule::Cds2015;
        let convention = BusinessDayConvention::Following;
        let maturity = cds_maturity(trade_date, tenor, rule)
            .ok()
            .flatten()
            .ok_or(CreditError::InvalidInput)?;
        let schedule =
            ScheduleBuilder::new(trade_date, maturity, Period::Months(3), calendar.clone())
                .rule(rule)
                .convention(convention)
                .termination_convention(BusinessDayConvention::Unadjusted)
                .try_build()
                .map_err(|_| CreditError::InvalidInput)?;
        let cash = calendar
            .try_advance(trade_date, Period::Days(3), convention, false)
            .map_err(|_| CreditError::InvalidInput)?;
        Ok(Self {
            cds: DatedCds::try_new(
                &schedule, &calendar, convention, trade_date, trade_date, cash, true, true,
            )?,
            quote,
        })
    }

    fn terms(&self) -> (f64, f64) {
        match self.quote {
            DatedCdsQuote::ParSpread(s) => (s, 0.),
            DatedCdsQuote::Upfront { coupon, fraction } => (coupon, fraction),
        }
    }

    fn market_quote(&self) -> f64 {
        match self.quote {
            DatedCdsQuote::ParSpread(s) => s,
            DatedCdsQuote::Upfront { fraction, .. } => fraction,
        }
    }

    fn price<T: Real>(
        &self,
        discount: &IsdaDiscount<T>,
        curve: &SurvivalProbabilityCurve<T>,
        recovery: f64,
    ) -> Result<DatedCdsValue<T>, CreditError> {
        let (s, u) = self.terms();
        // QuantLib's upfront helper includes cash on evaluation, not a premium
        // due exactly on the (later) effective protection start.
        price_dated_isda_cds_flags(
            &self.cds,
            ProtectionSide::Buyer,
            1.,
            T::from_f64(s),
            T::from_f64(u),
            T::from_f64(recovery),
            discount,
            curve,
            false,
            matches!(self.quote, DatedCdsQuote::Upfront { .. }),
        )
    }

    fn implied<T: Real>(&self, v: DatedCdsValue<T>) -> Result<T, CreditError> {
        match self.quote {
            DatedCdsQuote::ParSpread(_) => v.fair_spread.ok_or(CreditError::ZeroRiskyAnnuity),
            DatedCdsQuote::Upfront { .. } => v.fair_upfront.ok_or(CreditError::InvalidInput),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DatedCdsCalibration {
    pub curve: SurvivalProbabilityCurve<f64>,
    pub pillar_dates: Vec<Date>,
    pub implied_quotes: Vec<f64>,
    /// Row i is d(hazard_i)/d(native quotes). A zero hazard is on the
    /// nonnegativity boundary and does not have an unrestricted two-sided Jacobian.
    pub hazard_quote_jacobian: Option<DMatrix<f64>>,
}

fn failed(s: &str) -> CreditError {
    CreditError::Solver(s.into())
}

/// Sequentially calibrate backward-flat intensities to spot-market par-spread
/// and upfront quotes on the supplied contracts. The discount curve is fixed.
/// The market branch is the first nonnegative bracket reached from zero, with
/// positive local native-quote slope. This is not a global uniqueness theorem
/// for arbitrary nonmonotone term structures. A visibly reversing large-hazard
/// scenario or inconsistent quote is rejected, never fitted by a negative hazard.
pub fn bootstrap_dated_cds(
    discount: &IsdaDiscount<f64>,
    recovery: f64,
    benchmarks: &[DatedCdsBenchmark],
) -> Result<DatedCdsCalibration, CreditError> {
    let n = benchmarks.len();
    if n == 0 || !(0.0..1.0).contains(&recovery) {
        return Err(CreditError::InvalidInput);
    }
    let eval = discount.reference_date();
    let mut pillars = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n);
    for b in benchmarks {
        // ISDA helpers use the final adjusted payment + one calendar day. A
        // quote is triangular only if its entire exposure fits in its own pillar.
        let pay = b.cds.latest_payment_date();
        let pillar = Date::from_days(pay.days().checked_add(1).ok_or(CreditError::InvalidInput)?);
        let (coupon, upfront) = b.terms();
        if pillar <= eval
            || pillars.last().is_some_and(|&t| t >= pillar)
            || b.cds.maturity() > pillar
            || b.cds.maturity() <= eval
            || b.cds.trade_date() > eval
            || b.cds.protection_start() > eval.add_days(1)
            || !coupon.is_finite()
            || coupon < 0.
            || !upfront.is_finite()
            || (matches!(b.quote, DatedCdsQuote::Upfront { .. }) && b.cds.cash_settlement() < eval)
        {
            return Err(CreditError::InvalidInput);
        }
        pillars.push(pillar);
        times.push((i64::from(pillar.days()) - i64::from(eval.days())) as f64 / 365.);
    }
    let mut curve = SurvivalProbabilityCurve::try_new(eval, times, vec![0.; n])?;
    let mut implied_quotes = Vec::with_capacity(n);
    for (i, b) in benchmarks.iter().enumerate() {
        let guess = if i == 0 {
            0.02
        } else {
            curve.hazard_rates[i - 1].max(0.02)
        };
        let mut residual = |h: f64| {
            curve.hazard_rates[i] = h;
            Ok::<_, CreditError>(b.price(discount, &curve, recovery)?.npv)
        };
        let f0 = residual(0.)?;
        let root = if f0 == 0. {
            0.
        } else {
            if f0 > 0. {
                return Err(failed("CDS quote below nonnegative hazard branch"));
            }
            let mut hi = guess;
            let mut lo = 0.;
            loop {
                let fh = residual(hi)?;
                if fh >= 0. {
                    break;
                }
                lo = hi;
                hi *= 2.;
                if !hi.is_finite() {
                    return Err(failed("CDS quote not bracketed"));
                }
            }
            brent_solve(|h| residual(h).unwrap_or(f64::NAN), lo, hi, 0., 300)
                .map_err(|_| failed("CDS hazard root did not converge"))?
        };
        curve.hazard_rates[i] = root;
        let implied = b.implied(b.price(discount, &curve, recovery)?)?;
        let target = b.market_quote();
        if (implied - target).abs() > 1e-12 * (1.0 + target.abs()) {
            return Err(failed("CDS native quote did not reprice"));
        }
        // An inverted discount curve can make high upfront quotes multi-valued:
        // even the first perfectly repricing positive-slope root need not be unique.
        // A *finite* larger hazard with materially negative buyer PV contradicts
        // a unique increasing crossing. Do not infer anything from a nonfinite
        // stress evaluation or from a vanishing residual at extreme intensities.
        let stress = root.max(1.) / f64::EPSILON;
        if stress.is_finite() {
            curve.hazard_rates[i] = stress;
            let later = b.price(discount, &curve, recovery);
            curve.hazard_rates[i] = root;
            if let Ok(v) = later {
                let cash_scale = v.protection.abs()
                    + v.scheduled_premium.abs()
                    + v.accrual_on_default.abs()
                    + v.rebate.abs()
                    + v.upfront.abs();
                if v.npv < -64. * f64::EPSILON * cash_scale {
                    return Err(failed("ambiguous high-intensity CDS quote"));
                }
            }
        }
        implied_quotes.push(implied);
    }
    let dual_discount = discount.map(Dual::<1>::from_value);
    let mut dual = curve.to_ad(
        &curve
            .hazard_rates
            .iter()
            .map(|&h| Dual::<1>::from_value(h))
            .collect::<Vec<_>>(),
    );
    let mut inverse = DMatrix::<f64>::zeros(n, n);
    for (i, b) in benchmarks.iter().enumerate() {
        let mut row = Vec::with_capacity(i + 1);
        for j in 0..=i {
            dual.hazard_rates[j].d[0] = 1.;
            row.push(b.implied(b.price(&dual_discount, &dual, recovery)?)?.d[0]);
            dual.hazard_rates[j].d[0] = 0.;
        }
        if row[i] <= 0. || !row[i].is_finite() {
            return Err(failed("unidentified hazard pillar"));
        }
        for j in 0..=i {
            let correction = (j..i).map(|k| row[k] * inverse[(k, j)]).sum::<f64>();
            let v = (f64::from(j == i) - correction) / row[i];
            if !v.is_finite() {
                return Err(failed("nonfinite quote sensitivity"));
            }
            inverse[(i, j)] = v;
        }
    }
    let interior = curve.hazard_rates.iter().all(|&h| h > 0.);
    Ok(DatedCdsCalibration {
        curve,
        pillar_dates: pillars,
        implied_quotes,
        hazard_quote_jacobian: interior.then_some(inverse),
    })
}
