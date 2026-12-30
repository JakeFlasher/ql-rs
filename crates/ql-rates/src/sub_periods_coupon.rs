//! ORE-style sub-periods coupons, legs, and fixed-vs-sub-periods swaps (`QuantExt::SubPeriodsCoupon1`,
//! `QuantExt::SubPeriodsLeg1`), supporting IBOR and overnight RFR sub-period observations,
//! front/back short and long sub-period stubs, compounded (`IncludeSpread` / `ExcludeSpread`)
//! and time-weighted averaged rate modes, optional Hull-White / GSR payment-delay convexity
//! adjustments, and AD-exact valuation across `f64`, `Dual`, `Dual2`, and `TapeVar`.

use crate::{DatedGsrError, DatedGsrModel};
use ql_ad::{Dual, Real, ScaledJetCoeff as Wide, TapeScope, try_ift_lift_1d_fallible};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, RateIndex, RateIndexError,
    SwapPayment, SwapValuationDates, YieldTermStructure, forecast_log_growth,
};
use ql_instruments::{
    IborCouponForecast, IndexMarket, OvernightAveraging, OvernightConvention, OvernightCoupon,
    OvernightCouponError, SwapType,
};
use ql_math::ou_moments::decay_moment2;
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::OrderedSum;
use ql_math::solve_monotone_spread_brent;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SubPeriodsError {
    #[error("invalid sub-periods coupon, leg, or swap terms")]
    InvalidTerms,
    #[error("invalid valuation, settlement, or model reference dates")]
    InvalidDates,
    #[error("non-positive compounding factor or non-finite valuation")]
    InvalidValue,
    #[error("failed to bracket or identify fair par sub-period spread")]
    NoParSpread,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
}

/// Aggregation mode across the $m \ge 1$ sub-periods of a [`DatedSubPeriodsCoupon`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubPeriodsRateMode {
    /// Time-weighted arithmetic average $R = g \frac{\sum_j \delta_j r_j}{\sum_j \delta_j} + s$.
    Averaged,
    /// Sub-period compounding over $j = 1, \dots, m$.
    #[default]
    Compounded,
}

/// Spread placement under [`SubPeriodsRateMode::Compounded`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubPeriodsSpreadMode {
    /// Compound spread inside each sub-period:
    /// $R = \frac{1}{\tau_{\text{cpn}}}\bigl(\prod_{j=1}^m (1 + \delta_j (g r_j + s)) - 1\bigr)$.
    IncludeSpread,
    /// Compound index rate first, then apply gearing and add spread externally:
    /// $R = g \cdot \frac{1}{\tau_{\text{cpn}}}\bigl(\prod_{j=1}^m (1 + \delta_j r_j) - 1\bigr) + s$.
    #[default]
    ExcludeSpread,
}

/// Sub-period schedule stub placement when `[accrual_start, accrual_end]` is not an exact
/// multiple of the sub-period tenor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubPeriodsStubRule {
    /// Backward roll from `accrual_end` with a short initial sub-period if irregular
    /// (matches ORE `SubPeriodsCoupon1` default).
    #[default]
    ShortFront,
    /// Backward roll coalescing an irregular initial stub into a long front sub-period.
    LongFront,
    /// Forward roll from `accrual_start` with a short final sub-period if irregular.
    ShortBack,
    /// Forward roll coalescing an irregular final stub into a long back sub-period.
    LongBack,
}

/// Optional 1F Hull-White / GSR payment-delay timing adjustment for unfixed in-advance
/// sub-periods paid at coupon payment date $T_{\text{pay}} > t_{j,\text{end}}$.
///
/// For compounded IBOR and ordinary compounded overnight returns the
/// joint Gaussian adjustment is exact for unshifted gross products and for
/// two stochastic factors. With three or more shifted factors (e.g. spread
/// inside compounding) it is second order in the log covariances. In a
/// four-reset, 1.5x-geared example with a 25 bp spread, the annualized error
/// versus exact enumeration was below 0.000001 bp at 2% volatility and
/// 0.001 bp at 8%. Longer, more highly geared coupons can have larger errors.
/// Arithmetic overnight observations, lookbacks, lockouts and payments before
/// forecast maturity retain the individual timing adjustments only.
#[derive(Clone, Debug, PartialEq)]
pub enum SubPeriodsTiming<T: Real = f64> {
    HullWhite {
        reversion: T,
        volatility: T,
        model_clock: DayCounter,
    },
    Gsr(DatedGsrModel<T>),
}

impl<T: Real> SubPeriodsTiming<T> {
    fn resolve_gsr(
        &self,
        reference_date: Date,
        horizon_date: Date,
    ) -> Result<DatedGsrModel<T>, SubPeriodsError> {
        match self {
            Self::HullWhite {
                reversion,
                volatility,
                model_clock,
            } => {
                if !reversion.all_lanes_finite()
                    || !volatility.all_lanes_finite()
                    || volatility.val() < 0.0
                {
                    return Err(SubPeriodsError::InvalidTerms);
                }
                let raw_h = model_clock
                    .year_fraction(reference_date, horizon_date, None, None)
                    .max(1.0);
                Ok(DatedGsrModel::constant(
                    reference_date,
                    model_clock.clone(),
                    *reversion,
                    *volatility,
                    raw_h + 1.0,
                )?)
            }
            Self::Gsr(m) => {
                if m.reference_date() != reference_date {
                    return Err(SubPeriodsError::InvalidDates);
                }
                Ok(m.clone())
            }
        }
    }
}

/// Exact integrated GSR short-rate expectation shift
/// $\int_{t_s}^{t_e} (\mathbb{E}_0^{\mathbb{Q}^{T_{\text{pay}}}}[r_u] - f(0, u))\,du
/// = -\int_{t_s}^{t_e} G(u, T_{\text{pay}})\,y(u)\,du$
/// for $0 \le t_s \le t_e \le T_{\text{pay}}$.
fn gsr_arithmetic_overnight_shift<T: Real>(
    gsr: &DatedGsrModel<T>,
    t_s: f64,
    t_e: f64,
    t_pay: f64,
) -> T {
    if t_e <= t_s {
        return T::zero();
    }
    let gl = gauss_legendre(16);
    let nodes = gl.nodes();
    let weights = gl.weights();

    let mut cuts = Vec::with_capacity(gsr.step_times().len() + 2);
    cuts.push(t_s);
    for &tau in gsr.step_times() {
        if tau > t_s && tau < t_e {
            cuts.push(tau);
        }
    }
    cuts.push(t_e);

    let mut integral = T::zero();
    for w in cuts.windows(2) {
        let a = w[0];
        let b = w[1];
        let dt = b - a;
        if dt <= 0.0 {
            continue;
        }
        let k_abs = gsr.reversion_at(0.5 * (a + b)).val().abs();
        let n_panels = ((k_abs * dt).ceil().min(64.0) as usize).max(1);
        let h = dt / n_panels as f64;
        for p in 0..n_panels {
            let lo = a + p as f64 * h;
            let hi = if p + 1 == n_panels { b } else { lo + h };
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * (hi - lo);
            let mut sub = T::zero();
            for (&xi, &wi) in nodes.iter().zip(weights) {
                let u = mid + half * xi;
                sub += gsr.g_factor(u, t_pay) * gsr.state_variance(u) * wi;
            }
            integral -= sub * half;
        }
    }
    integral
}

#[derive(Clone, Debug, PartialEq)]
enum SubPeriodKernel {
    Ibor {
        fixing_date: Date,
        value_date: Date,
        forecast_end: Date,
        forecast_tau: f64,
        deposit_end: Date,
        deposit_tau: f64,
    },
    Overnight {
        coupon: OvernightCoupon,
    },
}

/// Resolved sub-period slice inside a [`DatedSubPeriodsCoupon`].
#[derive(Clone, Debug, PartialEq)]
pub struct SubPeriodSlice {
    pub start_date: Date,
    pub end_date: Date,
    pub fixing_date: Date,
    pub accrual_fraction: f64,
    kernel: SubPeriodKernel,
}

impl SubPeriodSlice {
    pub fn deposit_end_date(&self) -> Date {
        match &self.kernel {
            SubPeriodKernel::Ibor { deposit_end, .. } => *deposit_end,
            SubPeriodKernel::Overnight { .. } => self.end_date,
        }
    }
}

/// Schedule and observation conventions for constructing a [`DatedSubPeriodsCoupon`].
#[derive(Clone, Debug)]
pub struct DatedSubPeriodsCouponConfig {
    /// Sub-period tenor. `None` uses `index.tenor()` for term IBOR indices.
    pub sub_tenor: Option<Period>,
    /// Calendar used to roll sub-periods. `None` uses `index.fixing_calendar()`.
    pub calendar: Option<Arc<BitsetCalendar>>,
    pub convention: BusinessDayConvention,
    pub stub_rule: SubPeriodsStubRule,
    /// Coupon accrual day counter ($\tau_{\text{cpn}}$). `None` uses `index.day_counter()`.
    pub coupon_dc: Option<DayCounter>,
    /// Sub-period accrual day counter ($\delta_j$). `None` uses `index.day_counter()`.
    pub sub_period_dc: Option<DayCounter>,
    pub reference_period: Option<(Date, Date)>,
    pub fixing_days: Option<u32>,
    pub ibor_forecast: IborCouponForecast,
    pub overnight_convention: OvernightConvention,
}

impl Default for DatedSubPeriodsCouponConfig {
    fn default() -> Self {
        Self {
            sub_tenor: None,
            calendar: None,
            convention: BusinessDayConvention::ModifiedFollowing,
            stub_rule: SubPeriodsStubRule::ShortFront,
            coupon_dc: None,
            sub_period_dc: None,
            reference_period: None,
            fixing_days: None,
            ibor_forecast: IborCouponForecast::AtPar,
            overnight_convention: OvernightConvention::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedSubPeriodsCouponValue<T: Real = f64> {
    pub sub_period_rates: Vec<T>,
    /// Marginal rates under the payment measure, before joint compounding.
    pub adjusted_sub_period_rates: Vec<T>,
    pub effective_index_rate: T,
    pub rate: T,
    pub amount: T,
}

// A log gross return's loading on the previous state and covariance
// with its own end state. Carry propagates all earlier covariances.
struct TimingLink<T> {
    loading: T,
    carry: T,
    covariance: T,
    accrual_ratio: f64,
}

struct SubRates<T> {
    effective: T,
    adjusted: Vec<T>,
    links: Vec<TimingLink<T>>,
}

type PricedCoupon<'a, T> = (&'a DatedSubPeriodsCoupon<T>, T, SubRates<T>);
type DiscountedCash<T> = Vec<(Wide, [T; 3])>;

/// Dated floating coupon whose accrual period `[accrual_start, accrual_end]` is divided into
/// $m \ge 1$ IBOR or overnight RFR sub-periods.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedSubPeriodsCoupon<T: Real = f64> {
    index: Arc<RateIndex>,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: DayCounter,
    sub_period_dc: DayCounter,
    reference: (Date, Date),
    accrual: f64,
    sum_sub_accruals: f64,
    sub_periods: Vec<SubPeriodSlice>,
    notional: f64,
    gearing: T,
    spread: T,
    rate_mode: SubPeriodsRateMode,
    spread_mode: SubPeriodsSpreadMode,
}

fn build_sub_period_dates(
    start: Date,
    end: Date,
    sub_tenor: Period,
    calendar: Arc<BitsetCalendar>,
    convention: BusinessDayConvention,
    stub_rule: SubPeriodsStubRule,
) -> Result<Vec<Date>, SubPeriodsError> {
    if start >= end {
        return Err(SubPeriodsError::InvalidTerms);
    }
    let rule = match stub_rule {
        SubPeriodsStubRule::ShortFront | SubPeriodsStubRule::LongFront => {
            DateGenerationRule::Backward
        }
        SubPeriodsStubRule::ShortBack | SubPeriodsStubRule::LongBack => DateGenerationRule::Forward,
    };
    let sched = ScheduleBuilder::new(start, end, sub_tenor, calendar)
        .convention(convention)
        .termination_convention(convention)
        .rule(rule)
        .try_build()?;
    let raw_dates = sched.dates();
    let is_reg = sched.is_regular();
    if raw_dates.len() < 2 {
        return Err(SubPeriodsError::InvalidTerms);
    }
    let mut dates = Vec::with_capacity(raw_dates.len());
    dates.push(start);
    for &d in &raw_dates[1..raw_dates.len() - 1] {
        if d > *dates.last().unwrap() && d < end {
            dates.push(d);
        }
    }
    dates.push(end);

    if dates.len() >= 3 {
        match stub_rule {
            SubPeriodsStubRule::LongFront if is_reg.first() == Some(&false) => {
                dates.remove(1);
            }
            SubPeriodsStubRule::LongBack if is_reg.last() == Some(&false) => {
                let penult = dates.len() - 2;
                dates.remove(penult);
            }
            _ => {}
        }
    }
    if dates.len() < 2 || dates.windows(2).any(|w| w[0] >= w[1]) {
        return Err(SubPeriodsError::InvalidTerms);
    }
    Ok(dates)
}

impl<T: Real> DatedSubPeriodsCoupon<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        index: Arc<RateIndex>,
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        notional: f64,
        gearing: T,
        spread: T,
        rate_mode: SubPeriodsRateMode,
        spread_mode: SubPeriodsSpreadMode,
        config: DatedSubPeriodsCouponConfig,
    ) -> Result<Self, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            if accrual_start >= accrual_end
                || payment_date <= accrual_start
                || !notional.is_finite()
                || notional < 0.0
                || !gearing.all_lanes_finite()
                || !spread.all_lanes_finite()
            {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let reference = config
                .reference_period
                .unwrap_or((accrual_start, accrual_end));
            if reference.0 >= reference.1 {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let sub_tenor = match config.sub_tenor {
                Some(p) => p,
                None if !index.is_overnight() => index.tenor(),
                None => return Err(SubPeriodsError::InvalidTerms),
            };
            let calendar = config
                .calendar
                .unwrap_or_else(|| Arc::new(index.fixing_calendar().clone()));
            let value_dates = build_sub_period_dates(
                accrual_start,
                accrual_end,
                sub_tenor,
                calendar,
                config.convention,
                config.stub_rule,
            )?;
            Self::resolve_from_sub_period_dates(
                index,
                &value_dates,
                payment_date,
                notional,
                gearing,
                spread,
                rate_mode,
                spread_mode,
                config.coupon_dc,
                config.sub_period_dc,
                Some(reference),
                config.fixing_days,
                config.ibor_forecast,
                config.overnight_convention,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_from_sub_period_dates(
        index: Arc<RateIndex>,
        value_dates: &[Date],
        payment_date: Date,
        notional: f64,
        gearing: T,
        spread: T,
        rate_mode: SubPeriodsRateMode,
        spread_mode: SubPeriodsSpreadMode,
        coupon_dc: Option<DayCounter>,
        sub_period_dc: Option<DayCounter>,
        reference_period: Option<(Date, Date)>,
        fixing_days: Option<u32>,
        ibor_forecast: IborCouponForecast,
        overnight_convention: OvernightConvention,
    ) -> Result<Self, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            if value_dates.len() < 2
                || value_dates.windows(2).any(|w| w[0] >= w[1])
                || !notional.is_finite()
                || notional < 0.0
                || !gearing.all_lanes_finite()
                || !spread.all_lanes_finite()
            {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let start = value_dates[0];
            let end = *value_dates.last().unwrap();
            let reference = reference_period.unwrap_or((start, end));
            if payment_date <= start || reference.0 >= reference.1 {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let coupon_dc = coupon_dc.unwrap_or_else(|| index.day_counter().clone());
            let sub_period_dc = sub_period_dc.unwrap_or_else(|| index.day_counter().clone());
            let accrual = coupon_dc.year_fraction(start, end, Some(reference.0), Some(reference.1));
            if !accrual.is_finite() || accrual <= 0.0 {
                return Err(SubPeriodsError::InvalidTerms);
            }

            let m = value_dates.len() - 1;
            let mut sub_periods = Vec::with_capacity(m);
            let mut sum_sub = 0.0;

            if index.is_overnight() {
                for w in value_dates.windows(2) {
                    let dt = sub_period_dc.year_fraction(w[0], w[1], None, None);
                    if !dt.is_finite() || dt <= 0.0 {
                        return Err(SubPeriodsError::InvalidTerms);
                    }
                    let ov = OvernightCoupon::resolve_with_periods(
                        Arc::clone(&index),
                        w[0],
                        w[1],
                        payment_date,
                        sub_period_dc.clone(),
                        overnight_convention,
                        Some((w[0], w[1])),
                        None,
                    )?;
                    let fixing_date = ov
                        .resets()
                        .last()
                        .ok_or(SubPeriodsError::InvalidTerms)?
                        .observation
                        .fixing_date;
                    sum_sub += dt;
                    sub_periods.push(SubPeriodSlice {
                        start_date: w[0],
                        end_date: w[1],
                        fixing_date,
                        accrual_fraction: dt,
                        kernel: SubPeriodKernel::Overnight { coupon: ov },
                    });
                }
            } else {
                let cal = index.fixing_calendar();
                let coupon_lag = i32::try_from(fixing_days.unwrap_or(index.fixing_days()))
                    .map_err(|_| SubPeriodsError::InvalidTerms)?;
                let index_lag = i32::try_from(index.fixing_days())
                    .map_err(|_| SubPeriodsError::InvalidTerms)?;

                for w in value_dates.windows(2) {
                    let dt = sub_period_dc.year_fraction(w[0], w[1], None, None);
                    if !dt.is_finite() || dt <= 0.0 {
                        return Err(SubPeriodsError::InvalidTerms);
                    }
                    let fixing_date = if coupon_lag == 0 {
                        cal.try_adjust(w[0], BusinessDayConvention::Preceding)?
                    } else {
                        cal.try_advance(
                            w[0],
                            Period::Days(-coupon_lag),
                            BusinessDayConvention::Preceding,
                            false,
                        )?
                    };
                    if !cal.is_business_day(fixing_date) {
                        return Err(RateIndexError::InvalidFixingDate(fixing_date).into());
                    }
                    let value_date = cal.try_advance(
                        fixing_date,
                        Period::Days(index_lag),
                        BusinessDayConvention::Following,
                        false,
                    )?;
                    let deposit_end = index.maturity_date(value_date)?;
                    let forecast_end = if ibor_forecast == IborCouponForecast::Indexed {
                        deposit_end
                    } else {
                        let next_fix = cal.try_advance(
                            w[1],
                            Period::Days(-coupon_lag),
                            BusinessDayConvention::Following,
                            false,
                        )?;
                        let next_val = cal.try_advance(
                            next_fix,
                            Period::Days(index_lag),
                            BusinessDayConvention::Following,
                            false,
                        )?;
                        next_val.max(Date::from_days(
                            value_date
                                .days()
                                .checked_add(1)
                                .ok_or(TimeError::OutOfRange)?,
                        ))
                    };
                    let forecast_tau =
                        index
                            .day_counter()
                            .year_fraction(value_date, forecast_end, None, None);
                    let deposit_tau =
                        index
                            .day_counter()
                            .year_fraction(value_date, deposit_end, None, None);
                    if !forecast_tau.is_finite()
                        || forecast_tau <= 0.0
                        || !deposit_tau.is_finite()
                        || deposit_tau <= 0.0
                    {
                        return Err(SubPeriodsError::InvalidTerms);
                    }
                    sum_sub += dt;
                    sub_periods.push(SubPeriodSlice {
                        start_date: w[0],
                        end_date: w[1],
                        fixing_date,
                        accrual_fraction: dt,
                        kernel: SubPeriodKernel::Ibor {
                            fixing_date,
                            value_date,
                            forecast_end,
                            forecast_tau,
                            deposit_end,
                            deposit_tau,
                        },
                    });
                }
            }

            if !sum_sub.is_finite() || sum_sub <= 0.0 {
                return Err(SubPeriodsError::InvalidTerms);
            }

            Ok(Self {
                index,
                start,
                end,
                payment: payment_date,
                ex_coupon: None,
                coupon_dc,
                sub_period_dc,
                reference,
                accrual,
                sum_sub_accruals: sum_sub,
                sub_periods,
                notional,
                gearing,
                spread,
                rate_mode,
                spread_mode,
            })
        })
    }

    pub fn with_ex_coupon_date(mut self, ex_coupon: Date) -> Result<Self, SubPeriodsError> {
        if ex_coupon > self.payment {
            return Err(SubPeriodsError::InvalidTerms);
        }
        self.ex_coupon = Some(ex_coupon);
        Ok(self)
    }

    pub fn with_spread(&self, spread: T) -> Result<Self, SubPeriodsError> {
        if !spread.all_lanes_finite() {
            return Err(SubPeriodsError::InvalidTerms);
        }
        let mut out = self.clone();
        out.spread = spread;
        Ok(out)
    }

    pub fn with_gearing(&self, gearing: T) -> Result<Self, SubPeriodsError> {
        if !gearing.all_lanes_finite() {
            return Err(SubPeriodsError::InvalidTerms);
        }
        let mut out = self.clone();
        out.gearing = gearing;
        Ok(out)
    }

    pub fn index(&self) -> &RateIndex {
        &self.index
    }
    pub fn accrual_start(&self) -> Date {
        self.start
    }
    pub fn accrual_end(&self) -> Date {
        self.end
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.ex_coupon
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn gearing(&self) -> T {
        self.gearing
    }
    pub fn spread(&self) -> T {
        self.spread
    }
    pub fn rate_mode(&self) -> SubPeriodsRateMode {
        self.rate_mode
    }
    pub fn spread_mode(&self) -> SubPeriodsSpreadMode {
        self.spread_mode
    }
    pub fn sub_periods(&self) -> &[SubPeriodSlice] {
        &self.sub_periods
    }
    pub fn num_sub_periods(&self) -> usize {
        self.sub_periods.len()
    }
    pub fn fixing_date(&self) -> Date {
        self.sub_periods.last().expect("m >= 1").fixing_date
    }

    fn observe_sub_rates<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        timing: Option<&SubPeriodsTiming<T>>,
        report_rates: bool,
    ) -> Result<(Vec<T>, SubRates<T>), SubPeriodsError> {
        if self.index.as_ref() != market.history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        let gsr_opt = match timing {
            Some(tm) => Some(tm.resolve_gsr(market.as_of, self.payment)?),
            None => None,
        };

        // A cash-only query with passive zero gearing may still compound
        // the spread. A diagnostic query always reports the actual rates.
        if !report_rates && self.gearing.val() == 0. && !self.gearing.has_nonzero_derivative_lanes()
        {
            return Ok((
                Vec::new(),
                SubRates {
                    effective: T::zero(),
                    adjusted: vec![T::zero(); self.sub_periods.len()],
                    links: Vec::new(),
                },
            ));
        }
        let mut raw_rates = report_rates.then(|| Vec::with_capacity(self.sub_periods.len()));
        let mut adj_rates = Vec::with_capacity(self.sub_periods.len());
        let joint = gsr_opt.is_some()
            && self.rate_mode == SubPeriodsRateMode::Compounded
            && self.sub_periods.len() > 1
            && self.sub_periods.iter().all(|sp| match &sp.kernel {
                SubPeriodKernel::Ibor { forecast_end, .. } => self.payment >= *forecast_end,
                SubPeriodKernel::Overnight { coupon } => {
                    let conv = coupon.convention();
                    self.payment >= sp.end_date
                        && conv.averaging == OvernightAveraging::Compounded
                        && conv.lockout_days == 0
                        && self.index.fixing_days() == 0
                        && conv.lookback_days.unwrap_or(0) == 0
                }
            });
        let mut links = Vec::new();
        let mut previous = 0.;
        for sp in &self.sub_periods {
            let mut link = TimingLink {
                loading: T::zero(),
                carry: T::one(),
                covariance: T::zero(),
                accrual_ratio: 0.,
            };
            let (raw, adjusted) = match &sp.kernel {
                SubPeriodKernel::Ibor {
                    fixing_date,
                    value_date,
                    forecast_end,
                    forecast_tau,
                    ..
                } => {
                    if let Some(hist) = self.index.historical_fixing(
                        *fixing_date,
                        market.as_of,
                        market.policy,
                        market.history,
                    )? {
                        let r = T::from_f64(hist);
                        (r, r)
                    } else {
                        let r = forecast_log_growth(
                            *value_date,
                            *forecast_end,
                            market.forward,
                            market.curve_clock,
                        )?
                        .exp_m1()
                            / *forecast_tau;
                        if !r.all_lanes_finite() {
                            return Err(SubPeriodsError::InvalidValue);
                        }
                        let r_adj = if let Some(gsr) = &gsr_opt
                            && *fixing_date > market.as_of
                            && (joint || self.payment > *forecast_end)
                        {
                            let t_fix = gsr.time_from_reference(*fixing_date)?;
                            let t_s = gsr.time_from_reference(*value_date)?;
                            let t_e = gsr.time_from_reference(*forecast_end)?;
                            let t_pay = gsr.time_from_reference(self.payment)?;
                            // Integrate each loading over its own interval. Long
                            // reversion tails can round both cumulative Gs equal.
                            let dg_rate =
                                gsr.mean_reversion_decay(t_fix, t_s) * gsr.g_factor(t_s, t_e);
                            let dg_delay =
                                gsr.mean_reversion_decay(t_fix, t_e) * gsr.g_factor(t_e, t_pay);
                            let y_fix = gsr.state_variance(t_fix);
                            if joint {
                                let carry = gsr.mean_reversion_decay(previous, t_fix);
                                link = TimingLink {
                                    loading: dg_rate * carry,
                                    carry,
                                    covariance: dg_rate * y_fix,
                                    accrual_ratio: sp.accrual_fraction / forecast_tau,
                                };
                                previous = t_fix;
                            }
                            let c_j = dg_rate * dg_delay * y_fix;
                            let adjusted = r + (r + 1.0 / *forecast_tau) * (-c_j).exp_m1();
                            if !adjusted.all_lanes_finite() {
                                return Err(SubPeriodsError::InvalidValue);
                            }
                            adjusted
                        } else {
                            r
                        };
                        (r, r_adj)
                    }
                }
                SubPeriodKernel::Overnight { coupon } => {
                    let (val, known) =
                        coupon.value_with_status(market, 1.0, T::one(), T::zero())?;
                    let r = val.effective_index_rate;
                    let r_adj = if let Some(gsr) = &gsr_opt
                        && !known
                        && sp.end_date > market.as_of
                        && self.payment >= sp.end_date
                    {
                        let eff_start = sp.start_date.max(market.as_of);
                        let t_s = gsr.time_from_reference(eff_start)?;
                        let t_e = gsr.time_from_reference(sp.end_date)?;
                        let t_pay = gsr.time_from_reference(self.payment)?;
                        let adjusted = match coupon.convention().averaging {
                            OvernightAveraging::Compounded => {
                                let covariance = gsr.expectation_rn(t_s, T::zero(), t_e);
                                let tau_comp = coupon.compounding_fraction()?;
                                if joint {
                                    link = TimingLink {
                                        loading: gsr.mean_reversion_decay(previous, t_s)
                                            * gsr.g_factor(t_s, t_e),
                                        carry: gsr.mean_reversion_decay(previous, t_e),
                                        covariance,
                                        accrual_ratio: sp.accrual_fraction / tau_comp,
                                    };
                                    previous = t_e;
                                }
                                let delay = gsr.g_factor(t_e, t_pay) * covariance;
                                r + (r + 1.0 / tau_comp) * (-delay).exp_m1()
                            }
                            OvernightAveraging::Arithmetic => {
                                // Exact in-arrears + payment-delay short-rate shift under Q^{T_pay}:
                                // (1 / delta) * int_{t_s}^{t_e} (E_0^{T_pay}[r_u] - f(0, u)) du.
                                let shift = gsr_arithmetic_overnight_shift(gsr, t_s, t_e, t_pay)
                                    / sp.accrual_fraction;
                                r + shift
                            }
                        };
                        if !adjusted.all_lanes_finite() {
                            return Err(SubPeriodsError::InvalidValue);
                        }
                        adjusted
                    } else {
                        r
                    };
                    (r, r_adj)
                }
            };
            if let Some(raw_rates) = &mut raw_rates {
                raw_rates.push(raw);
            }
            adj_rates.push(adjusted);
            if joint {
                links.push(link);
            }
        }
        let effective = match self.rate_mode {
            SubPeriodsRateMode::Averaged => {
                let mut sum = OrderedSum::default();
                for (sp, &r) in self.sub_periods.iter().zip(&adj_rates) {
                    sum.add(r * sp.accrual_fraction);
                }
                sum.value() / self.sum_sub_accruals
            }
            SubPeriodsRateMode::Compounded => {
                self.compounded_return(&adj_rates, &links, T::one(), T::zero(), |x| x)?
                    / self.accrual
            }
        };
        if !effective.all_lanes_finite() {
            return Err(SubPeriodsError::InvalidValue);
        }
        Ok((
            raw_rates.unwrap_or_default(),
            SubRates {
                effective,
                adjusted: adj_rates,
                links,
            },
        ))
    }

    fn compounds_spread(&self) -> bool {
        self.rate_mode == SubPeriodsRateMode::Compounded
            && self.spread_mode == SubPeriodsSpreadMode::IncludeSpread
    }

    fn compounded_return<U: Real>(
        &self,
        adjusted: &[T],
        links: &[TimingLink<T>],
        gearing: U,
        spread: U,
        lift: impl Fn(T) -> U + Copy,
    ) -> Result<U, SubPeriodsError> {
        let mut log_product = None;
        let mut linear = OrderedSum::<U>::default();
        let mut cross = U::zero();
        let (mut full_x, mut full_z) = (U::zero(), U::zero());
        let (mut weight, mut x, mut z) = (U::one(), U::zero(), U::zero());
        let (mut xx, mut xz, mut zz) = (U::zero(), U::zero(), U::zero());
        for (i, sp) in self.sub_periods.iter().enumerate() {
            let rate = lift(adjusted[i]);
            let delta = gearing.mul_add(rate, spread) * sp.accrual_fraction;
            if !delta.all_lanes_finite() || delta.val() <= -1.0 {
                return Err(SubPeriodsError::InvalidValue);
            }
            // Around zero, ln(1+x)+ln(1−x) can round to zero even
            // though the paired product has a material −x² term.
            if let Some(log) = &mut log_product {
                *log += delta.ln_1p();
            } else {
                let prior = linear.value() + cross;
                if delta.val().abs() < 0.125 && prior.val().abs() < 0.5 {
                    cross = prior.mul_add(delta, cross);
                    linear.add(delta);
                } else {
                    log_product = Some(prior.ln_1p() + delta.ln_1p());
                }
            }
            let Some(link) = links.get(i) else {
                continue;
            };
            let (d, l, c) = (lift(link.carry), lift(link.loading), lift(link.covariance));
            let p = U::one() + delta;
            let b = gearing * (rate * sp.accrual_fraction + link.accrual_ratio);

            // Expand each shifted factor as (p - b) + b*R with E[R] = 1.
            // Selecting R extends a subset's log-covariance sum Z by l*X,
            // then carries its state covariance X to d*X+c (else d*X).
            // Propagate the weighted moments of X and Z in linear time.
            full_z += l * full_x;
            full_x = d * full_x + c;
            zz = p * zz + b * l * (xz * 2. + l * xx);
            xz = p * d * xz + b * (c * z + l * (d * xx + c * x));
            xx = p * d * d * xx + b * c * (d * x * 2. + c * weight);
            z = p * z + b * l * x;
            x = p * d * x + b * c * weight;
            weight *= p;
        }
        let net = log_product.map_or_else(|| linear.value() + cross, Real::exp_m1);
        if links.is_empty() {
            return Ok(net);
        }
        // Approximate exp(Z) through second order, matching it exactly at
        // both endpoints Z=0 and Z=full_z. The latter is the unshifted
        // product, where every stochastic gross return enters the payoff.
        Ok(net + z + zz * decay_moment2(-full_z))
    }

    fn eval_from_sub_rates<U: Real>(
        &self,
        rates: &SubRates<T>,
        spread: U,
        lift: impl Fn(T) -> U + Copy,
    ) -> Result<(U, U), SubPeriodsError> {
        let gearing = lift(self.gearing);
        let rate = if self.compounds_spread() {
            self.compounded_return(&rates.adjusted, &rates.links, gearing, spread, lift)?
                / self.accrual
        } else {
            gearing.mul_add(lift(rates.effective), spread)
        };
        let amount = U::sum_products(&[(Wide::from_f64(self.notional) * self.accrual, [rate])]);
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
            return Err(SubPeriodsError::InvalidValue);
        }
        Ok((rate, amount))
    }

    fn add_discounted<U: Real>(
        &self,
        rates: &SubRates<T>,
        spread: U,
        lift: impl Fn(T) -> U + Copy,
        df: U,
        terms: &mut DiscountedCash<U>,
    ) -> Result<(), SubPeriodsError> {
        let (rate, _) = self.eval_from_sub_rates(rates, spread, lift)?;
        let n = Wide::from_f64(self.notional);
        // A single reset is linear even with spread inside the factor.
        // Keep the index separate when a fixed payment offsets the spread.
        let (fraction, index) = if !self.compounds_spread() {
            (self.accrual, rates.effective)
        } else if let [sp] = self.sub_periods.as_slice() {
            (sp.accrual_fraction, rates.adjusted[0])
        } else {
            terms.push((n * self.accrual, [U::one(), rate, df]));
            return Ok(());
        };
        terms.push((n * fraction, [lift(self.gearing), lift(index), df]));
        terms.push((n * fraction, [U::one(), spread, df]));
        Ok(())
    }

    pub fn value<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
    ) -> Result<DatedSubPeriodsCouponValue<T>, SubPeriodsError> {
        self.value_with_timing(market, None)
    }

    pub fn value_with_timing<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        timing: Option<&SubPeriodsTiming<T>>,
    ) -> Result<DatedSubPeriodsCouponValue<T>, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            let (raw_rates, adj_rates) = self.observe_sub_rates(market, timing, true)?;
            let (rate, amount) = self.eval_from_sub_rates(&adj_rates, self.spread, |x| x)?;
            Ok(DatedSubPeriodsCouponValue {
                sub_period_rates: raw_rates,
                adjusted_sub_period_rates: adj_rates.adjusted,
                effective_index_rate: adj_rates.effective,
                rate,
                amount,
            })
        })
    }
}

/// Sequence of [`DatedSubPeriodsCoupon`] cashflows (`QuantExt::SubPeriodsLeg1`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedSubPeriodsLeg<T: Real = f64> {
    coupons: Vec<DatedSubPeriodsCoupon<T>>,
}

#[derive(Clone, Debug)]
pub struct DatedSubPeriodsLegTerms<'a, T: Real = f64> {
    pub notionals: &'a [f64],
    pub gearings: &'a [T],
    pub spreads: &'a [T],
    pub payment: SwapPayment<'a>,
    pub rate_mode: SubPeriodsRateMode,
    pub spread_mode: SubPeriodsSpreadMode,
    pub coupon_config: DatedSubPeriodsCouponConfig,
}

impl<T: Real> DatedSubPeriodsLeg<T> {
    pub fn new(coupons: Vec<DatedSubPeriodsCoupon<T>>) -> Result<Self, SubPeriodsError> {
        if coupons.is_empty() {
            return Err(SubPeriodsError::InvalidTerms);
        }
        let first_idx = coupons[0].index();
        if coupons.iter().any(|c| c.index() != first_idx) {
            return Err(SubPeriodsError::InvalidTerms);
        }
        Ok(Self { coupons })
    }

    pub fn from_schedule(
        schedule: &Schedule,
        index: Arc<RateIndex>,
        terms: DatedSubPeriodsLegTerms<'_, T>,
    ) -> Result<Self, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            let dates = schedule.dates();
            if dates.len() < 2 {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let n = dates.len() - 1;
            if (terms.notionals.len() != 1 && terms.notionals.len() != n)
                || (terms.gearings.len() != 1 && terms.gearings.len() != n)
                || (terms.spreads.len() != 1 && terms.spreads.len() != n)
            {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let mut coupons = Vec::with_capacity(n);
            for (i, w) in dates.windows(2).enumerate() {
                let pay = terms.payment.pay(w[1])?;
                let nom = if terms.notionals.len() == 1 {
                    terms.notionals[0]
                } else {
                    terms.notionals[i]
                };
                let g = if terms.gearings.len() == 1 {
                    terms.gearings[0]
                } else {
                    terms.gearings[i]
                };
                let s = if terms.spreads.len() == 1 {
                    terms.spreads[0]
                } else {
                    terms.spreads[i]
                };
                let mut cfg = terms.coupon_config.clone();
                if cfg.reference_period.is_none() {
                    cfg.reference_period = Some((w[0], w[1]));
                }
                coupons.push(DatedSubPeriodsCoupon::resolve(
                    Arc::clone(&index),
                    w[0],
                    w[1],
                    pay,
                    nom,
                    g,
                    s,
                    terms.rate_mode,
                    terms.spread_mode,
                    cfg,
                )?);
            }
            Self::new(coupons)
        })
    }

    pub fn coupons(&self) -> &[DatedSubPeriodsCoupon<T>] {
        &self.coupons
    }

    pub fn npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        timing: Option<&SubPeriodsTiming<T>>,
    ) -> Result<T, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(SubPeriodsError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut terms = Vec::new();
            for c in &self.coupons {
                if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                    let (_, adj_rates) = c.observe_sub_rates(market, timing, false)?;
                    c.add_discounted(
                        &adj_rates,
                        c.spread(),
                        |x| x,
                        disc.at(c.payment_date())?,
                        &mut terms,
                    )?;
                }
            }
            let total = T::sum_products(&terms);
            total
                .all_lanes_finite()
                .then_some(total)
                .ok_or(SubPeriodsError::InvalidValue)
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubPeriodsFixedCoupon<T: Real = f64> {
    pub period: FixedCouponPeriod,
    pub notional: f64,
    pub fixed_rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSubPeriodsSwapValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub floating_leg_npv: T,
    pub fixed_annuity: T,
    pub floating_annuity: T,
    pub fair_fixed_rate: Option<T>,
    pub fair_spread: Option<T>,
}

/// Fixed-vs-sub-periods swap pairing a fixed coupon leg against a [`DatedSubPeriodsLeg`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedSubPeriodsSwap<T: Real = f64> {
    side: SwapType,
    fixed_leg: Vec<SubPeriodsFixedCoupon<T>>,
    floating_leg: DatedSubPeriodsLeg<T>,
}

pub struct DatedSubPeriodsSwapTerms<'a, T: Real = f64> {
    pub side: SwapType,
    pub notional: f64,
    pub fixed_rate: T,
    pub fixed_tenor: Period,
    pub fixed_clock: DayCounter,
    pub fixed_payment: SwapPayment<'a>,
    pub gearing: T,
    pub spread: T,
    pub float_payment: SwapPayment<'a>,
    pub rate_mode: SubPeriodsRateMode,
    pub spread_mode: SubPeriodsSpreadMode,
    pub coupon_config: DatedSubPeriodsCouponConfig,
}

impl<T: Real> DatedSubPeriodsSwap<T> {
    pub fn new(
        side: SwapType,
        fixed_leg: Vec<SubPeriodsFixedCoupon<T>>,
        floating_leg: DatedSubPeriodsLeg<T>,
    ) -> Result<Self, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            if fixed_leg.is_empty() {
                return Err(SubPeriodsError::InvalidTerms);
            }
            for f in &fixed_leg {
                if !f.notional.is_finite()
                    || f.notional < 0.0
                    || f.period.accrual_start >= f.period.accrual_end
                    || f.period.reference_start >= f.period.reference_end
                    || f.period.payment_date <= f.period.accrual_start
                    || !f.period.fraction.is_finite()
                    || f.period.fraction <= 0.0
                    || !f.fixed_rate.all_lanes_finite()
                {
                    return Err(SubPeriodsError::InvalidTerms);
                }
            }
            Ok(Self {
                side,
                fixed_leg,
                floating_leg,
            })
        })
    }

    pub fn from_schedules(
        fixed_schedule: &Schedule,
        floating_schedule: &Schedule,
        index: Arc<RateIndex>,
        terms: DatedSubPeriodsSwapTerms<'_, T>,
    ) -> Result<Self, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            if !terms.notional.is_finite()
                || terms.notional <= 0.0
                || !terms.fixed_rate.all_lanes_finite()
                || !terms.gearing.all_lanes_finite()
                || !terms.spread.all_lanes_finite()
            {
                return Err(SubPeriodsError::InvalidTerms);
            }
            let fixed_periods = terms.fixed_payment.fixed_accruals(
                fixed_schedule,
                terms.fixed_tenor,
                &terms.fixed_clock,
            )?;
            let fixed_leg = fixed_periods
                .into_iter()
                .map(|period| SubPeriodsFixedCoupon {
                    period,
                    notional: terms.notional,
                    fixed_rate: terms.fixed_rate,
                })
                .collect();
            let floating_leg = DatedSubPeriodsLeg::from_schedule(
                floating_schedule,
                index,
                DatedSubPeriodsLegTerms {
                    notionals: std::slice::from_ref(&terms.notional),
                    gearings: std::slice::from_ref(&terms.gearing),
                    spreads: std::slice::from_ref(&terms.spread),
                    payment: terms.float_payment,
                    rate_mode: terms.rate_mode,
                    spread_mode: terms.spread_mode,
                    coupon_config: terms.coupon_config,
                },
            )?;
            Self::new(terms.side, fixed_leg, floating_leg)
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn fixed_leg(&self) -> &[SubPeriodsFixedCoupon<T>] {
        &self.fixed_leg
    }
    pub fn floating_leg(&self) -> &DatedSubPeriodsLeg<T> {
        &self.floating_leg
    }

    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        timing: Option<&SubPeriodsTiming<T>>,
    ) -> Result<DatedSubPeriodsSwapValue<T>, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(SubPeriodsError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;

            let mut fixed_annuity = T::zero();
            let mut terms = Vec::new();
            for f in &self.fixed_leg {
                if dates.entitled(f.period.payment_date) {
                    let df = disc.at(f.period.payment_date)?;
                    let pv01 = df * (f.period.fraction * f.notional);
                    fixed_annuity += pv01;
                    terms.push((
                        Wide::from_f64(-f.notional) * f.period.fraction,
                        [T::one(), f.fixed_rate, df],
                    ));
                }
            }

            let fixed_count = terms.len();
            let fixed_cash = -T::sum_products(&terms);
            let mut floating_annuity = T::zero();
            let mut active_coupons = Vec::new();

            for c in self.floating_leg.coupons() {
                if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                    let df = disc.at(c.payment_date())?;
                    let pv01 = df * (c.accrual_fraction() * c.notional());
                    floating_annuity += pv01;
                    let (_, adj_rates) = c.observe_sub_rates(market, timing, false)?;
                    c.add_discounted(&adj_rates, c.spread(), |x| x, df, &mut terms)?;
                    active_coupons.push((c, df, adj_rates));
                }
            }

            let sign = if self.side == SwapType::Payer {
                1.0
            } else {
                -1.0
            };
            let float_cash = T::sum_products(&terms[fixed_count..]);
            let npv = T::sum_products(&terms) * sign;
            let fair_fixed_rate = (fixed_annuity.val() > 0.0).then(|| float_cash / fixed_annuity);
            let fair_spread = if active_coupons.is_empty() || floating_annuity.val() <= 0.0 {
                None
            } else {
                Some(self.solve_fair_spread(&active_coupons, fixed_cash, floating_annuity)?)
            };

            if ![npv, fixed_cash, float_cash, fixed_annuity, floating_annuity]
                .iter()
                .all(Real::all_lanes_finite)
                || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
                || fair_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(SubPeriodsError::InvalidValue);
            }

            Ok(DatedSubPeriodsSwapValue {
                npv,
                fixed_leg_npv: fixed_cash * (-sign),
                floating_leg_npv: float_cash * sign,
                fixed_annuity,
                floating_annuity,
                fair_fixed_rate,
                fair_spread,
            })
        })
    }

    pub fn npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        timing: Option<&SubPeriodsTiming<T>>,
    ) -> Result<T, SubPeriodsError> {
        Ok(self
            .price(market, discount, discount_clock, dates, timing)?
            .npv)
    }

    pub fn fair_fixed_rate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        timing: Option<&SubPeriodsTiming<T>>,
    ) -> Result<T, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            self.price(market, discount, discount_clock, dates, timing)?
                .fair_fixed_rate
                .ok_or(SubPeriodsError::InvalidTerms)
        })
    }

    pub fn fair_spread<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        timing: Option<&SubPeriodsTiming<T>>,
    ) -> Result<T, SubPeriodsError> {
        TapeScope::rollback_on_err(|| {
            self.price(market, discount, discount_clock, dates, timing)?
                .fair_spread
                .ok_or(SubPeriodsError::NoParSpread)
        })
    }

    fn floating_cash<U: Real>(
        active: &[PricedCoupon<'_, T>],
        spread: U,
        lift: impl Fn(T) -> U + Copy,
    ) -> Result<U, SubPeriodsError> {
        let mut terms = Vec::new();
        for (c, df, rates) in active {
            c.add_discounted(rates, spread, lift, lift(*df), &mut terms)?;
        }
        Ok(U::sum_products(&terms))
    }

    /// Solve for the uniform replacement spread $s^*$ across all entitled floating coupons
    /// that prices the swap to zero NPV.
    fn solve_fair_spread(
        &self,
        active: &[PricedCoupon<'_, T>],
        fixed_cash: T,
        floating_annuity: T,
    ) -> Result<T, SubPeriodsError> {
        if active.iter().all(|(c, _, _)| !c.compounds_spread()) {
            let zero_spread_cash = Self::floating_cash(active, T::zero(), |x| x)?;
            return Ok((fixed_cash - zero_spread_cash) / floating_annuity);
        }

        // At least one coupon uses `Compounded` + `IncludeSpread`: solve h(s) = float_cash(s) - fixed_cash = 0.
        let target0 = fixed_cash.val();
        let scalar_cash = |s: f64| {
            let value = Self::floating_cash(active, s, |x| x.val()).ok()? - target0;
            value.is_finite().then_some(value)
        };
        let (anchor, initial) = if let Some(value) = scalar_cash(0.) {
            (0., value)
        } else {
            // If zero is outside the domain, the largest booked inside
            // spread is admissible for every positive daily factor.
            let anchor = active
                .iter()
                .filter(|(c, _, _)| c.compounds_spread())
                .map(|(c, _, _)| c.spread().val())
                .fold(f64::NEG_INFINITY, f64::max);
            (
                anchor,
                scalar_cash(anchor).ok_or(SubPeriodsError::NoParSpread)?,
            )
        };
        let shift = solve_monotone_spread_brent(
            initial,
            -initial.signum(),
            200,
            SubPeriodsError::NoParSpread,
            |x| Ok(scalar_cash(anchor + x)),
        )?;
        let root = anchor + shift;

        let slope = Self::floating_cash(active, Dual::<1>::variable(root, 0), |x| {
            Dual::from_value(x.val())
        })?
        .d[0];
        let quote = try_ift_lift_1d_fallible(
            root,
            slope,
            |s| Ok(Self::floating_cash(active, s, |x| x)? - fixed_cash),
            |_| SubPeriodsError::NoParSpread,
        )?;
        (quote.all_lanes_finite() && scalar_cash(quote.val()).is_some())
            .then_some(quote)
            .ok_or(SubPeriodsError::NoParSpread)
    }
}
