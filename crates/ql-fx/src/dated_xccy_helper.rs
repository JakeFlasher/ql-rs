//! Calibrate the discount curve of one currency under the other currency's collateral.
use crate::{DatedXccyError, DatedXccyMarket, DatedXccySwap, FxFixings, XccyLeg};
use ql_ad::{Dual, Dual2, Real};
use ql_curves::{
    DiscountCurve, FixingPolicy, FrozenDiscount, IndexFixings, SingleCurveHelper,
    SingleCurveJet2Evaluator, SwapValuationDates, TodayFixing, YieldTermStructure,
};
use ql_instruments::IndexMarket;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, ScheduleBuilder, TimeError,
};
use std::{any::Any, sync::Arc};
use thiserror::Error;

#[derive(Clone)]
pub struct XccyProjection {
    pub forward: Arc<dyn YieldTermStructure<f64>>,
    pub clock: DayCounter,
    pub history: IndexFixings,
    pub policy: FixingPolicy,
}
/// The calibration uses both index forecasts as observed, external inputs.
/// Only the discount curve opposite `collateral_leg` varies in a trial.
#[derive(Clone)]
pub struct XccyBasisMarket {
    pub as_of: Date,
    pub base: XccyProjection,
    pub quote: XccyProjection,
    pub collateral_leg: XccyLeg,
    pub collateral_curve: Arc<dyn YieldTermStructure<f64>>,
    pub collateral_clock: DayCounter,
    pub trial_clock: DayCounter,
    /// Quote currency per unit of base currency, delivered on spot_date.
    pub spot: f64,
    pub spot_date: Date,
    pub fx_history: FxFixings,
    pub fx_today: TodayFixing,
}
#[derive(Debug, Error)]
pub enum XccyBasisError {
    #[error("invalid basis quote, spot, or curve dates")]
    InvalidMarket,
    #[error("no identifiable basis spread for the selected leg")]
    NoBasis,
    #[error(transparent)]
    Trade(#[from] DatedXccyError),
    #[error(transparent)]
    Date(#[from] TimeError),
}
/// Common spot and schedule conventions of a cross-currency basis quote.
/// Coupon and principal payment lags still belong to each resolved leg.
#[derive(Clone)]
pub struct XccyQuoteSchedule {
    pub settlement_days: u32,
    pub calendar: Arc<BitsetCalendar>,
    pub convention: BusinessDayConvention,
    pub end_of_month: bool,
}
impl XccyQuoteSchedule {
    /// The schedule's effective date is not a replacement for the FX spot
    /// value date in the discount/FX market.
    pub fn effective_date(&self, as_of: Date) -> Result<Date, TimeError> {
        let start = self
            .calendar
            .try_adjust(as_of, BusinessDayConvention::Following)?;
        let days = i32::try_from(self.settlement_days).map_err(|_| TimeError::OutOfRange)?;
        self.calendar
            .try_advance(start, Period::Days(days), self.convention, false)
    }
    pub fn leg(
        &self,
        as_of: Date,
        tenor: Period,
        frequency: Period,
    ) -> Result<ql_time::Schedule, TimeError> {
        ScheduleBuilder::from_tenor(
            self.effective_date(as_of)?,
            tenor,
            frequency,
            self.calendar.clone(),
        )?
        .convention(self.convention)
        .end_of_month(self.end_of_month)
        .try_build()
    }
}
#[derive(Clone)]
pub struct DatedXccyBasisHelper {
    swap: DatedXccySwap,
    market: Arc<XccyBasisMarket>,
    basis_leg: XccyLeg,
    quote: f64,
}
impl DatedXccyBasisHelper {
    /// The market quote replaces the entire spread on the selected leg; the
    /// other leg pays its index without a spread. The quote is an annual decimal.
    pub fn new(
        swap: DatedXccySwap,
        market: Arc<XccyBasisMarket>,
        basis_leg: XccyLeg,
        quote: f64,
    ) -> Result<Self, XccyBasisError> {
        if !quote.is_finite()
            || !market.spot.is_finite()
            || market.spot <= 0.
            || market.spot_date < market.as_of.max(market.collateral_curve.reference_date())
        {
            return Err(XccyBasisError::InvalidMarket);
        }
        if swap.last_payment_date() < market.as_of.max(market.collateral_curve.reference_date()) {
            return Err(XccyBasisError::NoBasis);
        }
        Ok(Self {
            swap,
            market,
            basis_leg,
            quote,
        })
    }
    /// Resolve a spot-starting IBOR quotation on two backward schedules.
    /// For independent calendars or bespoke/seasoned trades use `new`.
    pub fn from_tenor(
        tenor: Period,
        schedule: &XccyQuoteSchedule,
        terms: crate::DatedXccyTerms<'_>,
        market: Arc<XccyBasisMarket>,
        basis_leg: XccyLeg,
        quote: f64,
    ) -> Result<Self, XccyBasisError> {
        Self::from_mixed_tenor(tenor, schedule, terms, market, basis_leg, quote)
    }
    /// Spot quotation with each leg's explicit term or overnight conventions.
    /// For an overnight index, the leg tenor is its coupon payment frequency.
    pub fn from_mixed_tenor<
        B: Into<crate::XccyCouponConvention>,
        Q: Into<crate::XccyCouponConvention>,
    >(
        tenor: Period,
        schedule: &XccyQuoteSchedule,
        terms: crate::DatedXccyTerms<'_, B, Q>,
        market: Arc<XccyBasisMarket>,
        basis_leg: XccyLeg,
        quote: f64,
    ) -> Result<Self, XccyBasisError> {
        let base = schedule.leg(market.as_of, tenor, terms.base.tenor)?;
        let second = schedule.leg(market.as_of, tenor, terms.quote.tenor)?;
        Self::new(
            DatedXccySwap::from_mixed_schedules(&base, &second, terms)?,
            market,
            basis_leg,
            quote,
        )
    }
    pub fn swap(&self) -> &DatedXccySwap {
        &self.swap
    }
    /// Trial discount dependence: interest-rate index maturities beyond the
    /// final exchange belong to separate, frozen projection curves.
    pub fn latest_relevant_date(&self) -> Date {
        self.swap
            .last_payment_date()
            .max(self.swap.maturity_date())
            .max(self.market.spot_date)
    }
    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, XccyBasisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let m = &self.market;
            let settlement = m
                .as_of
                .max(m.collateral_curve.reference_date())
                .max(trial.reference_date());
            if trial.reference_date() > m.spot_date || self.swap.last_payment_date() < settlement {
                return Err(XccyBasisError::InvalidMarket);
            }
            let base_fwd = FrozenDiscount(m.base.forward.as_ref());
            let quote_fwd = FrozenDiscount(m.quote.forward.as_ref());
            let collateral = FrozenDiscount(m.collateral_curve.as_ref());
            let (base, quote, base_dc, quote_dc): (
                &dyn YieldTermStructure<T>,
                &dyn YieldTermStructure<T>,
                _,
                _,
            ) = match m.collateral_leg {
                XccyLeg::Base => (&collateral, trial, &m.collateral_clock, &m.trial_clock),
                XccyLeg::Quote => (trial, &collateral, &m.trial_clock, &m.collateral_clock),
            };
            let market = DatedXccyMarket {
                base_rates: IndexMarket {
                    as_of: m.as_of,
                    history: &m.base.history,
                    policy: m.base.policy,
                    forward: &base_fwd,
                    curve_clock: &m.base.clock,
                },
                quote_rates: IndexMarket {
                    as_of: m.as_of,
                    history: &m.quote.history,
                    policy: m.quote.policy,
                    forward: &quote_fwd,
                    curve_clock: &m.quote.clock,
                },
                base_discount: base,
                base_discount_clock: base_dc,
                quote_discount: quote,
                quote_discount_clock: quote_dc,
                spot: T::from_f64(m.spot),
                spot_date: m.spot_date,
                fx_history: &m.fx_history,
                fx_today: m.fx_today,
            };
            let value = self.swap.price(
                &market,
                SwapValuationDates {
                    settlement,
                    // At the FX spot value date conversion is the observed spot, not
                    // a product of cancelling trial DFs. In particular, two known
                    // claims paid on that date cannot supply a discount-curve pillar.
                    npv_date: m.spot_date,
                    include_settlement_payments: true,
                },
                T::zero(),
                T::zero(),
            )?;
            match self.basis_leg {
                XccyLeg::Base => value.fair_base_spread,
                XccyLeg::Quote => value.fair_quote_spread,
            }
            .ok_or(XccyBasisError::NoBasis)
        })
    }
    pub fn residual<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, XccyBasisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let diff = self.implied_quote(trial)? - self.quote;
            diff.all_lanes_finite()
                .then_some(diff)
                .ok_or(XccyBasisError::InvalidMarket)
        })
    }
}
impl SingleCurveHelper for DatedXccyBasisHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.market.trial_clock.year_fraction(
            reference_date,
            self.latest_relevant_date(),
            None,
            None,
        )
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.residual(c).unwrap_or(f64::NAN)
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(c)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }
    fn residual_curve_jet2(
        &self,
        c: &DiscountCurve<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let out = match self.implied_quote(c) {
            Ok(imp) => {
                let diff = imp - quote;
                if diff.all_lanes_finite() {
                    diff
                } else {
                    Dual2::from_value(f64::NAN)
                }
            }
            Err(_) => Dual2::from_value(f64::NAN),
        };
        Some(out)
    }
    fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            <Self as SingleCurveHelper>::residual_curve_jet2(&this, curve, quote)
                .unwrap_or_else(|| Dual2::from_value(f64::NAN))
        }))
    }
    fn residual_yts(&self, c: &dyn YieldTermStructure<f64>) -> Option<f64> {
        Some(self.residual(&c).unwrap_or(f64::NAN))
    }
    fn residual_yts_dual(&self, c: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
        Some(
            self.residual(&c)
                .unwrap_or_else(|_| Dual::from_value(f64::NAN)),
        )
    }
    fn residual_yts_jet2(
        &self,
        c: &dyn YieldTermStructure<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let out = match self.implied_quote(&c) {
            Ok(imp) => {
                let diff = imp - quote;
                if diff.all_lanes_finite() {
                    diff
                } else {
                    Dual2::from_value(f64::NAN)
                }
            }
            Err(_) => Dual2::from_value(f64::NAN),
        };
        Some(out)
    }
    fn boxed_yts_jet2_evaluator(&self) -> Option<ql_curves::SingleCurveYtsJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            <Self as SingleCurveHelper>::residual_yts_jet2(&this, curve, quote)
                .unwrap_or_else(|| Dual2::from_value(f64::NAN))
        }))
    }
}
