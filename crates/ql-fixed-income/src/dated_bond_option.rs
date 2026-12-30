//! Dated European bond options (`BlackBondOptionEngine` / `BachelierBondOptionEngine`) and
//! deliverable-basket bond future options (`DatedBondFutureOption`) with clean/dirty strike
//! conversion, yield-volatility to price-volatility duration mapping, and `Dual`/`Dual2`/`TapeVar` AD.

use ql_ad::{Real, TapeScope};
use ql_curves::{Compounding, InterestRate, YieldTermStructure, curve_time};
use ql_instruments::{
    DatedFixedBond, FixedBondPayments, FixedRateBondSpec, YieldCashflow, YieldCouponDates,
};
use ql_math::{scaled_math::mul_ratio, solve_monotone_spread_brent};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder, TimeError,
};
use ql_vol::{bachelier_price, black76_price_with_difference};
use std::collections::BTreeSet;
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DatedBondOptionError {
    #[error("invalid option, settlement, delivery, or bond cashflow dates")]
    InvalidDates,
    #[error("invalid notional, strike, coupon, conversion factor, or non-finite input")]
    InvalidInput,
    #[error("option volatility must be finite and non-negative")]
    InvalidVolatility,
    #[error("displaced forward/strike or lognormal yield must be strictly positive")]
    InvalidStrikeOrShift,
    #[error("forward bond yield inversion failed")]
    YieldSolveFailed,
    #[error("deliverable basket has an exact or near-exact cheapest-to-deliver tie")]
    AmbiguousCtdTie,
    #[error(transparent)]
    Time(#[from] TimeError),
}

/// Strike quotation convention for [`DatedBondOption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondOptionStrikeType {
    CleanPrice,
    DirtyPrice,
}

/// Volatility quotation convention for [`DatedBondOption`] and [`DatedBondFutureOption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BondOptionVolQuote<T: Real = f64> {
    /// Shifted lognormal volatility on forward bond/futures price (`F + shift`, `K + shift`).
    ForwardPriceBlack { vol: T, shift: T },
    /// Bachelier normal volatility on forward bond/futures price (in price points per `sqrt(yr)`).
    ForwardPriceNormal { vol: T },
    /// Black lognormal volatility on forward bond yield, mapped via forward modified duration.
    ForwardYieldBlack { yield_vol: T },
    /// Bachelier normal volatility on forward bond yield, mapped via forward modified duration.
    ForwardYieldNormal { yield_vol: T },
}

/// Explicit dated fixed-coupon period per 100 face value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBondCouponRow {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub coupon_per_100: f64,
}

/// Dated fixed-rate bond specification for [`DatedBondOption`] and [`DatedBondFutureOption`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFixedBondSpec {
    pub effective_date: Date,
    pub maturity_date: Date,
    pub coupon_rate: f64,
    pub frequency: Frequency,
    pub redemption_per_100: f64,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub day_counter: DayCounter,
}

impl DatedFixedBondSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        effective_date: Date,
        maturity_date: Date,
        coupon_rate: f64,
        frequency: Frequency,
        redemption_per_100: f64,
        calendar: Arc<BitsetCalendar>,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            effective_date,
            maturity_date,
            coupon_rate,
            frequency,
            redemption_per_100,
            calendar,
            bdc,
            day_counter,
        }
    }
}

impl From<FixedRateBondSpec> for DatedFixedBondSpec {
    fn from(spec: FixedRateBondSpec) -> Self {
        Self {
            effective_date: spec.effective_date,
            maturity_date: spec.maturity_date,
            coupon_rate: spec.coupon_rate,
            frequency: spec.frequency,
            redemption_per_100: 100.0,
            calendar: spec.calendar,
            bdc: spec.bdc,
            day_counter: spec.day_counter,
        }
    }
}

/// Resolved underlying fixed-rate bond cashflows normalized per 100 face value.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondTerms {
    coupons: Vec<DatedBondCouponRow>,
    // Contractual accrual can be nonlinear even without an ex-coupon period.
    fixed_source: Option<Arc<DatedFixedBond>>,
    redemption_date: Date,
    redemption_per_100: f64,
    coupon_dc: DayCounter,
    yield_compounding: Compounding,
}

impl DatedBondTerms {
    pub fn try_new(
        coupons: Vec<DatedBondCouponRow>,
        redemption_date: Date,
        redemption_per_100: f64,
        coupon_dc: DayCounter,
        yield_compounding: Compounding,
    ) -> Result<Self, DatedBondOptionError> {
        if !redemption_per_100.is_finite() || redemption_per_100 <= 0.0 {
            return Err(DatedBondOptionError::InvalidInput);
        }
        match yield_compounding {
            Compounding::Continuous => {}
            Compounding::Compounded(freq) => {
                if matches!(freq, Frequency::NoFrequency | Frequency::Once) {
                    return Err(DatedBondOptionError::InvalidInput);
                }
            }
            _ => return Err(DatedBondOptionError::InvalidInput),
        }
        if coupons
            .windows(2)
            .any(|w| w[0].payment_date > w[1].payment_date)
        {
            return Err(DatedBondOptionError::InvalidDates);
        }
        for c in &coupons {
            if c.accrual_start >= c.accrual_end
                || c.accrual_start >= c.payment_date
                || c.payment_date > redemption_date
            {
                return Err(DatedBondOptionError::InvalidDates);
            }
            if !c.coupon_per_100.is_finite() || c.coupon_per_100 < 0.0 {
                return Err(DatedBondOptionError::InvalidInput);
            }
            let full = coupon_dc.year_fraction(
                c.accrual_start,
                c.accrual_end,
                Some(c.accrual_start),
                Some(c.accrual_end),
            );
            if !full.is_finite() || full <= 0.0 {
                return Err(DatedBondOptionError::InvalidDates);
            }
        }
        Ok(Self {
            coupons,
            fixed_source: None,
            redemption_date,
            redemption_per_100,
            coupon_dc,
            yield_compounding,
        })
    }

    pub fn try_from_schedule(
        schedule: &[(Date, Date, Date, f64)],
        redemption_date: Date,
        redemption_per_100: f64,
        coupon_dc: DayCounter,
        yield_compounding: Compounding,
    ) -> Result<Self, DatedBondOptionError> {
        let rows = schedule
            .iter()
            .map(
                |&(accrual_start, accrual_end, payment_date, coupon_per_100)| DatedBondCouponRow {
                    accrual_start,
                    accrual_end,
                    payment_date,
                    coupon_per_100,
                },
            )
            .collect();
        Self::try_new(
            rows,
            redemption_date,
            redemption_per_100,
            coupon_dc,
            yield_compounding,
        )
    }

    pub fn try_from_spec(spec: &DatedFixedBondSpec) -> Result<Self, DatedBondOptionError> {
        if spec.effective_date >= spec.maturity_date
            || !spec.coupon_rate.is_finite()
            || spec.coupon_rate < 0.0
            || !spec.redemption_per_100.is_finite()
            || spec.redemption_per_100 <= 0.0
        {
            return Err(DatedBondOptionError::InvalidInput);
        }
        if matches!(spec.frequency, Frequency::Once | Frequency::NoFrequency) {
            return Err(DatedBondOptionError::InvalidInput);
        }
        let sched = ScheduleBuilder::new(
            spec.effective_date,
            spec.maturity_date,
            Period::from(spec.frequency),
            spec.calendar.clone(),
        )
        .convention(spec.bdc)
        .termination_convention(spec.bdc)
        .rule(DateGenerationRule::Backward)
        .try_build()?;
        let rate = InterestRate::try_new(
            spec.coupon_rate,
            spec.day_counter.clone(),
            Compounding::Simple,
        )
        .map_err(|_| DatedBondOptionError::InvalidInput)?;
        let bond = DatedFixedBond::from_schedule(
            &sched,
            Period::from(spec.frequency),
            rate,
            100.,
            FixedBondPayments {
                calendar: &spec.calendar,
                convention: spec.bdc,
                payment_lag_days: 0,
                ex_coupon_days: None,
                redemption_per_100: spec.redemption_per_100,
            },
        )
        .map_err(|_| DatedBondOptionError::InvalidDates)?;
        Self::try_from_dated_fixed_bond(
            &bond,
            bond.issue_date(),
            spec.day_counter.clone(),
            Compounding::Compounded(spec.frequency),
        )
    }

    /// Convert remaining cash per 100 outstanding face. Keep unpaid coupons
    /// until the actual delivery date determines which ones the buyer owns.
    pub fn try_from_dated_fixed_bond(
        bond: &DatedFixedBond,
        reference_settlement: Date,
        coupon_dc: DayCounter,
        yield_compounding: Compounding,
    ) -> Result<Self, DatedBondOptionError> {
        let face = bond
            .outstanding_face(reference_settlement)
            .map_err(|_| DatedBondOptionError::InvalidDates)?;
        if !face.is_finite() || face <= 0.0 {
            return Err(DatedBondOptionError::InvalidInput);
        }
        let principals = bond.principal_payments();
        let first = principals.partition_point(|p| p.payment_date <= reference_settlement);
        let [redemption] = &principals[first..] else {
            return Err(DatedBondOptionError::InvalidInput);
        };
        let fixed = bond.fixed_coupons();
        let active = &fixed[fixed.partition_point(|c| c.payment_date <= reference_settlement)..];
        let flows = bond
            .cashflows()
            .iter()
            .filter(|f| f.coupon.is_some() && f.payment_date > reference_settlement);
        let coupons = active
            .iter()
            .zip(flows)
            .map(|(c, flow)| DatedBondCouponRow {
                accrual_start: c.accrual_start,
                accrual_end: c.accrual_end,
                payment_date: c.payment_date,
                coupon_per_100: mul_ratio(flow.amount, 100., face),
            })
            .collect();
        let mut terms = Self::try_new(
            coupons,
            redemption.payment_date,
            mul_ratio(redemption.amount, 100., face),
            coupon_dc,
            yield_compounding,
        )?;
        if !active.is_empty() {
            terms.fixed_source = Some(Arc::new(bond.clone()));
        }
        Ok(terms)
    }

    pub fn coupons(&self) -> &[DatedBondCouponRow] {
        &self.coupons
    }

    pub(super) fn has_ex_coupons(&self) -> bool {
        self.coupon_claims()
            .any(|(detach, f)| detach < f.payment_date)
    }

    fn coupon_claims(&self) -> impl Iterator<Item = (Date, YieldCashflow)> {
        let source = self.fixed_source.as_ref().map_or(&[][..], |bond| {
            let rows = bond.fixed_coupons();
            &rows[rows.len() - self.coupons.len()..]
        });
        self.coupons.iter().enumerate().map(move |(i, c)| {
            let fixed = source.get(i);
            let ex = fixed.and_then(|row| row.ex_coupon_date);
            let f = YieldCashflow {
                payment_date: c.payment_date,
                amount: c.coupon_per_100,
                coupon: Some(YieldCouponDates {
                    accrual_start: c.accrual_start,
                    reference_start: fixed.map_or(c.accrual_start, |row| row.reference_start),
                    reference_end: fixed.map_or(c.accrual_end, |row| row.reference_end),
                    ex_coupon_date: ex,
                }),
            };
            (ex.unwrap_or(c.payment_date), f)
        })
    }

    /// (Entitlement cutoff, payment date, cash per 100) in payment order.
    pub(super) fn coupons_in_window(
        &self,
        start: Date,
        end: Date,
    ) -> impl Iterator<Item = (Date, Date, f64)> {
        self.coupon_claims()
            .filter(move |(detach, f)| start < *detach && *detach <= end && f.amount > 0.0)
            .map(|(detach, f)| (detach, f.payment_date, f.amount))
    }

    pub(super) fn cashflows_in_window(
        &self,
        start: Date,
        end: Date,
    ) -> impl Iterator<Item = (Date, Date, f64)> {
        let coupons = self.coupons_in_window(start, end);
        let date = self.redemption_date;
        coupons.chain((start < date && date <= end).then_some((
            date,
            date,
            self.redemption_per_100,
        )))
    }

    pub fn redemption_date(&self) -> Date {
        self.redemption_date
    }

    pub fn redemption_per_100(&self) -> f64 {
        self.redemption_per_100
    }

    pub fn coupon_dc(&self) -> &DayCounter {
        &self.coupon_dc
    }

    pub fn yield_compounding(&self) -> Compounding {
        self.yield_compounding
    }

    /// Accrued interest per 100 face at `settlement_date`.
    pub fn accrued_per_100(&self, settlement_date: Date) -> Result<f64, DatedBondOptionError> {
        if settlement_date >= self.redemption_date {
            return Err(DatedBondOptionError::InvalidDates);
        }
        if let Some(bond) = &self.fixed_source {
            if self
                .coupons
                .iter()
                .all(|c| settlement_date <= c.accrual_start)
            {
                return Ok(0.);
            }
            return bond
                .accrued_per_100(settlement_date)
                .map_err(|_| DatedBondOptionError::InvalidInput);
        }
        let mut ai = 0.0;
        for c in &self.coupons {
            if c.payment_date > settlement_date && c.accrual_start < settlement_date {
                let stop = settlement_date.min(c.accrual_end);
                if stop > c.accrual_start {
                    let full = self.coupon_dc.year_fraction(
                        c.accrual_start,
                        c.accrual_end,
                        Some(c.accrual_start),
                        Some(c.accrual_end),
                    );
                    let part = self.coupon_dc.year_fraction(
                        c.accrual_start,
                        stop,
                        Some(c.accrual_start),
                        Some(c.accrual_end),
                    );
                    if !full.is_finite() || full <= 0.0 || !part.is_finite() || part < 0.0 {
                        return Err(DatedBondOptionError::InvalidDates);
                    }
                    ai += c.coupon_per_100 * (part / full);
                }
            }
        }
        ai.is_finite()
            .then_some(ai)
            .ok_or(DatedBondOptionError::InvalidInput)
    }

    fn entitled_flows_from_settlement(
        &self,
        settlement_date: Date,
    ) -> Result<Vec<(Date, f64, f64)>, DatedBondOptionError> {
        if settlement_date >= self.redemption_date {
            return Err(DatedBondOptionError::InvalidDates);
        }
        let principal = YieldCashflow {
            payment_date: self.redemption_date,
            amount: self.redemption_per_100,
            coupon: None,
        };
        let mut out = Vec::with_capacity(self.coupons.len() + 1);
        let mut last = settlement_date;
        let mut tau = 0.;
        // A detached coupon still closes its yield interval. Even a zero
        // interval can contain entitled cash on a later calendar date.
        for (_, f) in self
            .coupon_claims()
            .chain(std::iter::once((self.redemption_date, principal)))
            .filter(|(_, f)| f.payment_date > settlement_date)
        {
            tau += f.step_time(&self.coupon_dc, last, settlement_date);
            if !tau.is_finite() || tau < 0. {
                return Err(DatedBondOptionError::InvalidDates);
            }
            if f.amount > 0. && !f.is_ex_coupon(settlement_date) {
                out.push((f.payment_date, tau, f.amount));
            }
            last = f.payment_date;
        }
        Ok(out)
    }

    fn forward_dirty_price_and_durations<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement_date: Date,
        curve: &C,
        curve_dc: &DayCounter,
        repo_spread: T,
    ) -> Result<(T, T, T, T, T), DatedBondOptionError> {
        let as_of = curve.reference_date();
        if settlement_date < as_of {
            return Err(DatedBondOptionError::InvalidDates);
        }
        let t_settle = curve_time(curve_dc, as_of, settlement_date);
        if !t_settle.is_finite() || t_settle < 0.0 || !repo_spread.all_lanes_finite() {
            return Err(DatedBondOptionError::InvalidDates);
        }
        let df_settle = if t_settle == 0.0 {
            T::one()
        } else {
            curve.discount_factor(t_settle)
        };
        if !df_settle.all_lanes_finite() || df_settle.val() <= 0.0 {
            return Err(DatedBondOptionError::InvalidInput);
        }
        let flows = self.entitled_flows_from_settlement(settlement_date)?;
        let dirty_fwd =
            Self::forward_dirty_price(&flows, curve, curve_dc, t_settle, df_settle, repo_spread)?;
        let (y_fwd, mac_dur, mod_dur) =
            self.solve_forward_yield_and_durations(&flows, dirty_fwd)?;
        Ok((df_settle, dirty_fwd, y_fwd, mac_dur, mod_dur))
    }

    fn forward_dirty_price<T: Real, C: YieldTermStructure<T> + ?Sized>(
        flows: &[(Date, f64, f64)],
        curve: &C,
        curve_dc: &DayCounter,
        t_settle: f64,
        df_settle: T,
        repo_spread: T,
    ) -> Result<T, DatedBondOptionError> {
        let as_of = curve.reference_date();
        let df_repo = df_settle * (-repo_spread * t_settle).exp();
        if !df_repo.all_lanes_finite() || df_repo.val() <= 0.0 {
            return Err(DatedBondOptionError::InvalidInput);
        }

        let mut dirty_fwd = T::zero();
        for &(pay_date, _, cf) in flows {
            let t_pay = curve_time(curve_dc, as_of, pay_date);
            if !t_pay.is_finite() || t_pay < t_settle {
                return Err(DatedBondOptionError::InvalidDates);
            }
            let df_pay = curve.discount_factor(t_pay);
            if !df_pay.all_lanes_finite() || df_pay.val() <= 0.0 {
                return Err(DatedBondOptionError::InvalidInput);
            }
            dirty_fwd += mul_ratio(T::from_f64(cf), df_pay, df_repo);
        }
        if !dirty_fwd.all_lanes_finite() || dirty_fwd.val() <= 0.0 {
            return Err(DatedBondOptionError::InvalidInput);
        }

        Ok(dirty_fwd)
    }

    fn solve_forward_yield_and_durations<T: Real>(
        &self,
        flows: &[(Date, f64, f64)],
        target_dirty: T,
    ) -> Result<(T, T, T), DatedBondOptionError> {
        use DatedBondOptionError::YieldSolveFailed;
        let target = target_dirty.val();
        if !target.is_finite() || target <= 0. || !flows.iter().any(|f| f.1 > 0.) {
            return Err(YieldSolveFailed);
        }
        // Both yield conventions have the same continuous-equivalent
        // discount. Its price derivatives are the first two time moments.
        let price = |z: f64| {
            flows
                .iter()
                .fold(0., |p, &(_, t, cash)| p + cash * (-z * t).exp())
        };
        let at_zero = price(0.) - target;
        let root =
            solve_monotone_spread_brent(at_zero, at_zero.signum(), 160, YieldSolveFailed, |z| {
                Ok(Some(price(z) - target))
            })?;
        let (mut d1, mut d2) = (0., 0.);
        for &(_, t, cash) in flows {
            let w = cash * (-root * t).exp() / target;
            d1 -= t * w;
            d2 += t * t * w;
        }
        if d1 >= 0. || (price(root) - target).abs() > 1e-10 * target {
            return Err(YieldSolveFailed);
        }
        let z = ql_instruments::try_lift_cashflow_rate(
            root,
            || T::one() - target_dirty / target,
            T::from_f64(d1),
            d2,
            |z| {
                let price = flows
                    .iter()
                    .fold(T::zero(), |p, &(_, t, cash)| p + (-z * t).exp() * cash);
                Ok((price - target_dirty) / target)
            },
            |_| YieldSolveFailed,
        )?;
        let mac = flows.iter().fold(T::zero(), |sum, &(_, t, cash)| {
            sum + ((-z * t).exp() * cash / target_dirty) * t
        });
        let (y, modified) = match self.yield_compounding {
            Compounding::Continuous => (z, mac),
            Compounding::Compounded(freq) => {
                let m = f64::from(freq.periods_per_year());
                let y = (z / m).exp_m1() * m;
                let factor = T::one() + y / m;
                if factor.val() <= 0.
                    || (price(m * (y.val() / m).ln_1p()) - target).abs() > 1e-10 * target
                {
                    return Err(YieldSolveFailed);
                }
                (y, mac / factor)
            }
            _ => return Err(DatedBondOptionError::InvalidInput),
        };
        if ![y, mac, modified].iter().all(Real::all_lanes_finite) {
            return Err(YieldSolveFailed);
        }
        Ok((y, mac, modified))
    }
}

fn option_amounts<T: Real>(discount: T, notional: T, price: impl Fn(T) -> T) -> (T, T) {
    let points = price(discount);
    let hundred = T::from_f64(100.);
    // The per-100 price can vanish before a large lot restores a
    // representable premium. Let the scaled option kernel carry the lot.
    let npv = if notional.val() <= 100. || points.val().abs() >= f64::MIN_POSITIVE {
        mul_ratio(points, notional, hundred)
    } else if (discount.val() * (notional.val() / 100.)).is_finite() {
        price(mul_ratio(discount, notional, hundred))
    } else {
        // Keep a finite discount even if discount times lot size overflows.
        let lots = (0.5 * f64::MAX / discount.val()).max(1.);
        mul_ratio(price(discount * lots), notional, hundred * lots)
    };
    (points, npv)
}

impl<T: Real> BondOptionVolQuote<T> {
    // Yield volatility is scaled by the dirty bond duration and, for
    // futures, the selected deliverable's conversion factor.
    #[allow(clippy::too_many_arguments)]
    fn price(
        self,
        forward: T,
        strike: T,
        gap: T,
        expiry: f64,
        discount: T,
        notional: T,
        call: bool,
        yield_and_sensitivity: impl FnOnce() -> Result<(T, T), DatedBondOptionError>,
    ) -> Result<(T, T, T), DatedBondOptionError> {
        use DatedBondOptionError::{InvalidStrikeOrShift, InvalidVolatility};
        let vol = match self {
            Self::ForwardPriceBlack { vol, .. } | Self::ForwardPriceNormal { vol } => vol,
            Self::ForwardYieldBlack { yield_vol } | Self::ForwardYieldNormal { yield_vol } => {
                yield_vol
            }
        };
        if !vol.all_lanes_finite() || vol.val() < 0. {
            return Err(InvalidVolatility);
        }
        let t = T::from_f64(expiry);
        let normal = |sigma| {
            let (points, npv) = option_amounts(discount, notional, |d| {
                bachelier_price(gap, T::zero(), sigma, t, d, call)
            });
            (points, npv, sigma)
        };
        let black = |f: T, k: T, sigma| {
            if f.val() <= 0. || k.val() <= 0. {
                return Err(InvalidStrikeOrShift);
            }
            let (points, npv) = option_amounts(discount, notional, |d| {
                black76_price_with_difference(f, k, gap, sigma, t, d, call)
            });
            Ok((points, npv, sigma))
        };
        match self {
            Self::ForwardPriceBlack { shift, .. } => {
                if !shift.all_lanes_finite() {
                    return Err(InvalidStrikeOrShift);
                }
                black(forward + shift, strike + shift, vol)
            }
            Self::ForwardPriceNormal { .. } => Ok(normal(vol)),
            Self::ForwardYieldBlack { .. } => {
                if forward.val() <= 0. || strike.val() <= 0. {
                    return Err(InvalidStrikeOrShift);
                }
                let (y, sensitivity) = yield_and_sensitivity()?;
                if y.val() <= 0. {
                    return Err(InvalidStrikeOrShift);
                }
                black(forward, strike, sensitivity / forward * y * vol)
            }
            Self::ForwardYieldNormal { .. } => Ok(normal(yield_and_sensitivity()?.1 * vol)),
        }
    }
}

/// Valuation report for [`DatedBondOption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBondOptionValuation<T: Real = f64> {
    /// Discounted option NPV at `as_of` in `notional` currency units (`(notional / 100) * price_per_100`).
    pub npv: T,
    /// Discounted option value at `as_of` per 100 bond face value.
    pub price_per_100: T,
    /// Discount factor from `as_of` to `settlement_date`.
    pub settlement_discount_factor: T,
    /// Accrued interest per 100 face at `settlement_date`.
    pub settlement_accrued_per_100: f64,
    /// Forward dirty bond price per 100 face at `settlement_date`.
    pub forward_dirty_price: T,
    /// Forward clean bond price per 100 face at `settlement_date`.
    pub forward_clean_price: T,
    /// Clean strike price per 100 face at `settlement_date`.
    pub clean_strike: T,
    /// Dirty strike price per 100 face at `settlement_date`.
    pub dirty_strike: T,
    /// Implied forward yield to maturity at `settlement_date`.
    pub forward_yield: T,
    /// Forward Macaulay duration at `settlement_date`.
    pub forward_macaulay_duration: T,
    /// Forward modified duration at `settlement_date`.
    pub forward_modified_duration: T,
    /// Effective model volatility passed to shifted Black76 (relative) or Bachelier (normal points).
    pub effective_price_vol: T,
}

/// Dated European option on a fixed-rate bond (`BlackBondOptionEngine` / `BachelierBondOptionEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondOption<T: Real = f64> {
    bond: DatedBondTerms,
    expiry_date: Date,
    settlement_date: Date,
    strike: T,
    strike_type: BondOptionStrikeType,
    is_call: bool,
    notional: T,
}

impl<T: Real> DatedBondOption<T> {
    pub fn try_new(
        bond: DatedBondTerms,
        expiry_date: Date,
        settlement_date: Date,
        strike: T,
        strike_type: BondOptionStrikeType,
        is_call: bool,
        notional: T,
    ) -> Result<Self, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            if settlement_date < expiry_date || settlement_date >= bond.redemption_date() {
                return Err(DatedBondOptionError::InvalidDates);
            }
            if !strike.all_lanes_finite() || !notional.all_lanes_finite() || notional.val() <= 0.0 {
                return Err(DatedBondOptionError::InvalidInput);
            }
            let _ = bond.accrued_per_100(settlement_date)?;
            Ok(Self {
                bond,
                expiry_date,
                settlement_date,
                strike,
                strike_type,
                is_call,
                notional,
            })
        })
    }

    pub fn try_from_spec(
        spec: &DatedFixedBondSpec,
        expiry_date: Date,
        settlement_date: Date,
        strike: T,
        strike_type: BondOptionStrikeType,
        is_call: bool,
        notional: T,
    ) -> Result<Self, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            let terms = DatedBondTerms::try_from_spec(spec)?;
            Self::try_new(
                terms,
                expiry_date,
                settlement_date,
                strike,
                strike_type,
                is_call,
                notional,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_from_schedule(
        schedule: &[(Date, Date, Date, f64)],
        redemption_date: Date,
        redemption_per_100: f64,
        coupon_dc: DayCounter,
        yield_compounding: Compounding,
        expiry_date: Date,
        settlement_date: Date,
        strike: T,
        strike_type: BondOptionStrikeType,
        is_call: bool,
        notional: T,
    ) -> Result<Self, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            let terms = DatedBondTerms::try_from_schedule(
                schedule,
                redemption_date,
                redemption_per_100,
                coupon_dc,
                yield_compounding,
            )?;
            Self::try_new(
                terms,
                expiry_date,
                settlement_date,
                strike,
                strike_type,
                is_call,
                notional,
            )
        })
    }

    pub fn bond(&self) -> &DatedBondTerms {
        &self.bond
    }

    pub fn expiry_date(&self) -> Date {
        self.expiry_date
    }

    pub fn settlement_date(&self) -> Date {
        self.settlement_date
    }

    pub fn strike(&self) -> T {
        self.strike
    }

    pub fn strike_type(&self) -> BondOptionStrikeType {
        self.strike_type
    }

    pub fn is_call(&self) -> bool {
        self.is_call
    }

    pub fn notional(&self) -> T {
        self.notional
    }

    /// Price the bond option on `discount_curve` with optional repo financing spread `repo_spread`.
    pub fn price<C: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &C,
        curve_dc: &DayCounter,
        vol_quote: BondOptionVolQuote<T>,
        repo_spread: T,
    ) -> Result<DatedBondOptionValuation<T>, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            let as_of = discount_curve.reference_date();
            if self.expiry_date < as_of || self.settlement_date < self.expiry_date {
                return Err(DatedBondOptionError::InvalidDates);
            }
            let t_exp = curve_time(curve_dc, as_of, self.expiry_date);
            if !t_exp.is_finite() || t_exp < 0.0 {
                return Err(DatedBondOptionError::InvalidDates);
            }

            let settlement_accrued_per_100 = self.bond.accrued_per_100(self.settlement_date)?;
            let (
                settlement_discount_factor,
                forward_dirty_price,
                forward_yield,
                forward_macaulay_duration,
                forward_modified_duration,
            ) = self.bond.forward_dirty_price_and_durations(
                self.settlement_date,
                discount_curve,
                curve_dc,
                repo_spread,
            )?;

            let forward_clean_price = forward_dirty_price - settlement_accrued_per_100;
            let (clean_strike, dirty_strike) = match self.strike_type {
                BondOptionStrikeType::CleanPrice => {
                    (self.strike, self.strike + settlement_accrued_per_100)
                }
                BondOptionStrikeType::DirtyPrice => {
                    (self.strike - settlement_accrued_per_100, self.strike)
                }
            };
            let gap = match self.strike_type {
                BondOptionStrikeType::CleanPrice => forward_clean_price - self.strike,
                BondOptionStrikeType::DirtyPrice => forward_dirty_price - self.strike,
            };
            let (price_per_100, npv, effective_price_vol) = vol_quote.price(
                forward_dirty_price,
                dirty_strike,
                gap,
                t_exp,
                settlement_discount_factor,
                self.notional,
                self.is_call,
                || {
                    Ok((
                        forward_yield,
                        forward_modified_duration * forward_dirty_price,
                    ))
                },
            )?;

            if ![
                npv,
                price_per_100,
                settlement_discount_factor,
                forward_dirty_price,
                forward_clean_price,
                clean_strike,
                dirty_strike,
                forward_yield,
                forward_macaulay_duration,
                forward_modified_duration,
                effective_price_vol,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(DatedBondOptionError::InvalidInput);
            }

            Ok(DatedBondOptionValuation {
                npv,
                price_per_100,
                settlement_discount_factor,
                settlement_accrued_per_100,
                forward_dirty_price,
                forward_clean_price,
                clean_strike,
                dirty_strike,
                forward_yield,
                forward_macaulay_duration,
                forward_modified_duration,
                effective_price_vol,
            })
        })
    }
}

/// Deliverable fixed-rate bond entry in a [`DatedBondFutureOption`] basket.
#[derive(Clone, Debug, PartialEq)]
pub struct BondFutureDeliverable {
    pub bond_id: u32,
    pub bond: DatedBondTerms,
    pub conversion_factor: f64,
}

impl BondFutureDeliverable {
    pub fn try_new(
        bond_id: u32,
        bond: DatedBondTerms,
        conversion_factor: f64,
    ) -> Result<Self, DatedBondOptionError> {
        if !conversion_factor.is_finite() || conversion_factor <= 0.0 {
            return Err(DatedBondOptionError::InvalidInput);
        }
        Ok(Self {
            bond_id,
            bond,
            conversion_factor,
        })
    }

    pub fn try_from_spec(
        bond_id: u32,
        spec: &DatedFixedBondSpec,
        conversion_factor: f64,
    ) -> Result<Self, DatedBondOptionError> {
        let terms = DatedBondTerms::try_from_spec(spec)?;
        Self::try_new(bond_id, terms, conversion_factor)
    }
}

/// Valuation report for [`DatedBondFutureOption`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondFutureOptionValuation<T: Real = f64> {
    /// Discounted option NPV at `as_of` in `contract_notional` currency units.
    pub npv: T,
    /// Discounted option price per 100 contract face.
    pub price_per_100: T,
    /// Discount factor from `as_of` to `option_settlement_date`.
    pub option_discount_factor: T,
    /// Index in `deliverables` of the primal cheapest-to-deliver (CTD) bond.
    pub ctd_index: usize,
    /// Identifier `bond_id` of the primal CTD bond.
    pub ctd_bond_id: u32,
    /// Conversion factor of the CTD bond.
    pub ctd_conversion_factor: f64,
    /// Forward clean price per 100 of the CTD bond at `delivery_date`.
    pub ctd_forward_clean_price: T,
    /// Forward dirty price per 100 of the CTD bond at `delivery_date`.
    pub ctd_forward_dirty_price: T,
    /// Accrued interest per 100 of the CTD bond at `delivery_date`.
    pub ctd_delivery_accrued_per_100: f64,
    /// Quoted futures forward price `B_{CTD,clean,fwd} / CF_{CTD}`.
    pub futures_forward_price: T,
    /// Adjusted forward quotes `(dirty_fwd_i - ai_delivery_i) / cf_i` across all deliverables.
    pub deliverable_futures_quotes: Vec<T>,
    /// Effective volatility passed to shifted Black76 or Bachelier on the futures price.
    pub effective_futures_vol: T,
}

/// European option on a deliverable-basket fixed-rate bond future (`DatedBondFutureOption`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondFutureOption<T: Real = f64> {
    deliverables: Vec<BondFutureDeliverable>,
    delivery_date: Date,
    expiry_date: Date,
    option_settlement_date: Date,
    futures_strike: T,
    is_call: bool,
    contract_notional: T,
}

impl<T: Real> DatedBondFutureOption<T> {
    pub fn try_new(
        deliverables: Vec<BondFutureDeliverable>,
        delivery_date: Date,
        expiry_date: Date,
        futures_strike: T,
        is_call: bool,
        contract_notional: T,
    ) -> Result<Self, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            if deliverables.is_empty() {
                return Err(DatedBondOptionError::InvalidInput);
            }
            if delivery_date < expiry_date {
                return Err(DatedBondOptionError::InvalidDates);
            }
            if !futures_strike.all_lanes_finite()
                || !contract_notional.all_lanes_finite()
                || contract_notional.val() <= 0.0
            {
                return Err(DatedBondOptionError::InvalidInput);
            }
            let mut ids = BTreeSet::new();
            for d in &deliverables {
                if !ids.insert(d.bond_id)
                    || !d.conversion_factor.is_finite()
                    || d.conversion_factor <= 0.0
                {
                    return Err(DatedBondOptionError::InvalidInput);
                }
                if delivery_date >= d.bond.redemption_date() {
                    return Err(DatedBondOptionError::InvalidDates);
                }
                let _ = d.bond.accrued_per_100(delivery_date)?;
            }
            Ok(Self {
                deliverables,
                delivery_date,
                expiry_date,
                option_settlement_date: expiry_date,
                futures_strike,
                is_call,
                contract_notional,
            })
        })
    }

    /// Override the cash settlement date of the option payoff (defaults to `expiry_date`).
    pub fn with_option_settlement_date(
        mut self,
        option_settlement_date: Date,
    ) -> Result<Self, DatedBondOptionError> {
        if option_settlement_date < self.expiry_date {
            return Err(DatedBondOptionError::InvalidDates);
        }
        self.option_settlement_date = option_settlement_date;
        Ok(self)
    }

    pub fn deliverables(&self) -> &[BondFutureDeliverable] {
        &self.deliverables
    }

    pub fn delivery_date(&self) -> Date {
        self.delivery_date
    }

    pub fn expiry_date(&self) -> Date {
        self.expiry_date
    }

    pub fn option_settlement_date(&self) -> Date {
        self.option_settlement_date
    }

    pub fn futures_strike(&self) -> T {
        self.futures_strike
    }

    pub fn is_call(&self) -> bool {
        self.is_call
    }

    pub fn contract_notional(&self) -> T {
        self.contract_notional
    }

    /// Price the bond future option on `discount_curve` using a common `repo_spread` across
    /// all basket deliverables.
    pub fn price<C: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &C,
        curve_dc: &DayCounter,
        vol_quote: BondOptionVolQuote<T>,
        repo_spread: T,
    ) -> Result<DatedBondFutureOptionValuation<T>, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            if !repo_spread.all_lanes_finite() {
                return Err(DatedBondOptionError::InvalidInput);
            }
            let spreads = vec![repo_spread; self.deliverables.len()];
            self.price_with_repo_spreads(discount_curve, curve_dc, vol_quote, &spreads)
        })
    }

    /// Price the bond future option on `discount_curve` with issue-specific `repo_spreads`.
    pub fn price_with_repo_spreads<C: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &C,
        curve_dc: &DayCounter,
        vol_quote: BondOptionVolQuote<T>,
        repo_spreads: &[T],
    ) -> Result<DatedBondFutureOptionValuation<T>, DatedBondOptionError> {
        TapeScope::rollback_on_err(|| {
            if repo_spreads.len() != self.deliverables.len()
                || repo_spreads.iter().any(|s| !s.all_lanes_finite())
            {
                return Err(DatedBondOptionError::InvalidInput);
            }
            let as_of = discount_curve.reference_date();
            if self.expiry_date < as_of
                || self.delivery_date < self.expiry_date
                || self.option_settlement_date < self.expiry_date
            {
                return Err(DatedBondOptionError::InvalidDates);
            }
            let t_exp = curve_time(curve_dc, as_of, self.expiry_date);
            let t_opt_pay = curve_time(curve_dc, as_of, self.option_settlement_date);
            let t_deliv = curve_time(curve_dc, as_of, self.delivery_date);
            if !t_exp.is_finite()
                || t_exp < 0.0
                || !t_opt_pay.is_finite()
                || t_opt_pay < t_exp
                || !t_deliv.is_finite()
                || t_deliv < t_exp
            {
                return Err(DatedBondOptionError::InvalidDates);
            }

            let option_discount_factor = if t_opt_pay == 0.0 {
                T::one()
            } else {
                discount_curve.discount_factor(t_opt_pay)
            };
            if !option_discount_factor.all_lanes_finite() || option_discount_factor.val() <= 0.0 {
                return Err(DatedBondOptionError::InvalidInput);
            }
            let df_deliv = if t_deliv == 0.0 {
                T::one()
            } else {
                discount_curve.discount_factor(t_deliv)
            };
            if !df_deliv.all_lanes_finite() || df_deliv.val() <= 0.0 {
                return Err(DatedBondOptionError::InvalidInput);
            }

            let mut deliverable_futures_quotes = Vec::with_capacity(self.deliverables.len());
            let mut dirty_fwds = Vec::with_capacity(self.deliverables.len());
            let mut clean_fwds = Vec::with_capacity(self.deliverables.len());
            let mut accrued_vec = Vec::with_capacity(self.deliverables.len());

            for (d, &s_repo) in self.deliverables.iter().zip(repo_spreads) {
                let ai = d.bond.accrued_per_100(self.delivery_date)?;
                let flows = d.bond.entitled_flows_from_settlement(self.delivery_date)?;
                let dirty_fwd = DatedBondTerms::forward_dirty_price(
                    &flows,
                    discount_curve,
                    curve_dc,
                    t_deliv,
                    df_deliv,
                    s_repo,
                )?;
                let clean_fwd = dirty_fwd - ai;
                let adj_quote = clean_fwd / d.conversion_factor;
                if !clean_fwd.all_lanes_finite() || !adj_quote.all_lanes_finite() {
                    return Err(DatedBondOptionError::InvalidInput);
                }
                accrued_vec.push(ai);
                dirty_fwds.push(dirty_fwd);
                clean_fwds.push(clean_fwd);
                deliverable_futures_quotes.push(adj_quote);
            }

            let mut ctd_index = 0usize;
            let mut min_q = deliverable_futures_quotes[0].val();
            for (idx, q) in deliverable_futures_quotes.iter().enumerate().skip(1) {
                if q.val() < min_q {
                    min_q = q.val();
                    ctd_index = idx;
                }
            }
            let tie_tol = 1e-12 * min_q.abs().max(1.0);
            for (idx, q) in deliverable_futures_quotes.iter().enumerate() {
                if idx != ctd_index && (q.val() - min_q).abs() <= tie_tol {
                    return Err(DatedBondOptionError::AmbiguousCtdTie);
                }
            }

            let ctd = &self.deliverables[ctd_index];
            let ctd_cf = ctd.conversion_factor;
            let ctd_forward_dirty_price = dirty_fwds[ctd_index];
            let ctd_forward_clean_price = clean_fwds[ctd_index];
            let ctd_delivery_accrued_per_100 = accrued_vec[ctd_index];
            let futures_forward_price = deliverable_futures_quotes[ctd_index];
            let (price_per_100, npv, effective_futures_vol) = vol_quote.price(
                futures_forward_price,
                self.futures_strike,
                futures_forward_price - self.futures_strike,
                t_exp,
                option_discount_factor,
                self.contract_notional,
                self.is_call,
                || {
                    let flows = ctd
                        .bond
                        .entitled_flows_from_settlement(self.delivery_date)?;
                    let (y, _, duration) = ctd
                        .bond
                        .solve_forward_yield_and_durations(&flows, ctd_forward_dirty_price)?;
                    Ok((y, duration * ctd_forward_dirty_price / ctd_cf))
                },
            )?;

            if ![
                npv,
                price_per_100,
                option_discount_factor,
                ctd_forward_clean_price,
                ctd_forward_dirty_price,
                futures_forward_price,
                effective_futures_vol,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(DatedBondOptionError::InvalidInput);
            }

            Ok(DatedBondFutureOptionValuation {
                npv,
                price_per_100,
                option_discount_factor,
                ctd_index,
                ctd_bond_id: ctd.bond_id,
                ctd_conversion_factor: ctd_cf,
                ctd_forward_clean_price,
                ctd_forward_dirty_price,
                ctd_delivery_accrued_per_100,
                futures_forward_price,
                deliverable_futures_quotes,
                effective_futures_vol,
            })
        })
    }
}
