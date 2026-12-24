//! Survival-conditional fixed-bond asset swaps, credit benchmark bootstrap,
//! and annuity-measure quoted spread options.
//!
//! In a standard par or market asset swap, the interest-rate swap continues on
//! default of the underlying bond issuer; derivative swap cashflows are not
//! haircutted by issuer survival. Issuer credit enters through the conditional
//! delivery mark [`price_dated_frp_bond`] at the swap's upfront settlement date.

use crate::{
    DatedFrpBenchmark, FrpBondError, FrpBondValue, IsdaDiscount, SurvivalProbabilityCurve,
    bootstrap_dated_frp, price_dated_frp_bond,
};
use ql_ad::{Dual, Real};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError, RateIndex,
    SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    DatedFixedBond, DatedFixedBondError, DatedFixedCoupon, DatedPrincipal, IborCoupon,
    IborCouponConvention, IborCouponError, IndexMarket,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Period,
    Schedule, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatedAswSide {
    /// Buyer pays the bond's promised fixed cashflows and receives IBOR + spread.
    PayBond,
    /// Seller receives the bond's promised fixed cashflows and pays IBOR + spread.
    ReceiveBond,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatedAswBasis {
    /// Floating notional equals remaining bond face; `(dirty - 100)` is settled upfront.
    Par,
    /// Floating notional equals dirty value `dirty * face / 100` with no par upfront exchange.
    Market,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatedAswIncome {
    /// Exclude coupons already ex-dividend on the swap's original upfront date.
    BondHolder,
    /// Manufacture all scheduled coupons paying after upfront, subject to valuation ex-dates.
    Scheduled,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedAswRepayment<T: Real = f64> {
    /// Bond's scheduled terminal redemption cash paid on the swap's final date.
    LastScheduled,
    /// Outstanding face after any separately exchanged interim principal.
    RemainingFace,
    /// Explicit final bond-leg cash payment in bond-face currency units.
    Cash(T),
}

#[derive(Clone, Debug)]
pub struct DatedAswTerms {
    pub index: Arc<RateIndex>,
    pub float_tenor: Period,
    pub float_clock: DayCounter,
    pub coupon_convention: IborCouponConvention,
    pub side: DatedAswSide,
    pub basis: DatedAswBasis,
    pub income: DatedAswIncome,
    /// Optional contractual unadjusted break date (accrued on break, paid `Following`).
    pub break_date: Option<Date>,
}

/// Schedule and day-count conventions for a freshly par-struck benchmark bond.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedAswParSpec {
    pub fixed_schedule: Schedule,
    pub fixed_day_counter: DayCounter,
    pub payment_convention: Bdc,
}

/// Underlying bond specification distinguishing an already-issued fixed-coupon
/// bond from a freshly par-struck benchmark helper.
#[derive(Clone, Debug, PartialEq)]
pub enum DatedAswUnderlier {
    /// Already-issued bond whose contractual coupon rate stays fixed when rates relink.
    Issued(DatedFixedBond),
    /// Freshly par-struck bullet benchmark of face 100 whose fixed coupon re-strikes
    /// to `(D(start) - D(end)) / A_fixed(D)` on the active discount curve.
    ParStruck(Box<DatedAswParSpec>),
}

impl DatedAswUnderlier {
    pub fn par_struck(
        fixed_schedule: Schedule,
        fixed_day_counter: DayCounter,
        payment_convention: Bdc,
    ) -> Self {
        Self::ParStruck(Box::new(DatedAswParSpec {
            fixed_schedule,
            fixed_day_counter,
            payment_convention,
        }))
    }
}

impl From<DatedFixedBond> for DatedAswUnderlier {
    fn from(bond: DatedFixedBond) -> Self {
        Self::Issued(bond)
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum DatedAswError {
    #[error("invalid risky asset-swap terms, schedules, dates or volatility")]
    InvalidTerms,
    #[error("nonfinite or inadmissible asset-swap valuation")]
    InvalidValue,
    #[error("asset-swap spread or clean price is not identifiable at valuation")]
    Unidentified,
    #[error(transparent)]
    Frp(#[from] FrpBondError),
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    Dates(#[from] TimeError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedRiskyAswValue<T: Real = f64> {
    /// Survival-conditional FRP bond mark at the swap's upfront delivery date.
    pub frp_bond: FrpBondValue<T>,
    /// Dynamically struck par fixed coupon when [`DatedAswUnderlier::ParStruck`] is used.
    pub par_coupon: Option<T>,
    /// Swap NPV in currency for the requested `notional`, without issuer-default haircut on swap legs.
    pub npv: T,
    pub bond_leg_npv: T,
    pub floating_leg_npv: T,
    /// Unscaled floating-leg spread annuity `sum_k alpha_k D_npv(p_k)`.
    pub unit_float_annuity: T,
    /// Currency floating-leg spread PV01 per unit annual spread (`float_notional * unit_float_annuity`).
    pub float_annuity: T,
    /// Fair additive IBOR spread matching the conditional FRP delivery mark.
    pub fair_spread: Option<T>,
    /// Clean price per 100 implied by the swap alone at `contractual_spread`.
    pub swap_implied_clean_per_100: Option<T>,
}

#[derive(Clone, Debug)]
struct SwapCashLeg {
    side: DatedAswSide,
    basis: DatedAswBasis,
    upfront: Date,
    end: Date,
    face: f64,
    accrued: f64,
    scheduled_redemption: f64,
    remaining_face: f64,
    bond_flows: Vec<(Date, f64, Option<Date>)>,
    floating: Vec<IborCoupon>,
}

/// Resolve the IBOR floating leg of an asset swap on `float_schedule` with optional break truncation.
pub fn resolve_asw_floating_leg(
    float_schedule: &Schedule,
    index: Arc<RateIndex>,
    float_tenor: Period,
    float_clock: DayCounter,
    coupon_convention: IborCouponConvention,
    break_date: Option<Date>,
) -> Result<(Date, Vec<IborCoupon>), DatedAswError> {
    let dates = float_schedule.dates();
    if dates.len() < 2
        || float_schedule.is_regular.len() != dates.len() - 1
        || dates.windows(2).any(|w| w[0] >= w[1])
        || index.is_overnight()
        || coupon_convention.in_arrears
    {
        return Err(DatedAswError::InvalidTerms);
    }
    let up = dates[0];
    let last = dates[dates.len() - 1];
    let mat = break_date.unwrap_or(last);
    if mat <= up || mat > last {
        return Err(DatedAswError::InvalidTerms);
    }
    let end = float_schedule.calendar.try_adjust(mat, Bdc::Following)?;
    let mut schedule = float_schedule.clone();
    if end < last {
        let keep = dates.partition_point(|&d| d <= end);
        schedule.dates.truncate(keep);
        schedule.is_regular.truncate(keep - 1);
        if dates[keep - 1] != end {
            schedule.dates.push(end);
            schedule.is_regular.push(false);
        }
    }
    let refs = schedule.floating_coupon_reference_periods(float_tenor, Bdc::Following)?;
    let mut floating = Vec::with_capacity(refs.len());
    for (w, rr) in schedule.dates().windows(2).zip(refs) {
        let pay = schedule.calendar.try_adjust(w[1], Bdc::Following)?;
        floating.push(IborCoupon::resolve(
            index.clone(),
            w[0],
            w[1],
            pay,
            float_clock.clone(),
            Some(rr),
            coupon_convention,
        )?);
    }
    Ok((end, floating))
}

struct SwapCashValuation<T> {
    npv: T,
    bond_leg_npv: T,
    floating_leg_npv: T,
    unit_float_annuity: T,
    float_annuity: T,
    fair_spread: Option<T>,
    implied_clean: Option<T>,
}

impl SwapCashLeg {
    fn resolve(
        bond: &DatedFixedBond,
        float_schedule: &Schedule,
        t: &DatedAswTerms,
    ) -> Result<Self, DatedAswError> {
        let dates = float_schedule.dates();
        if dates.is_empty() {
            return Err(DatedAswError::InvalidTerms);
        }
        let up = dates[0];
        let last = dates[dates.len() - 1];
        let mat = t.break_date.unwrap_or(last);
        let principal = bond.principal_payments();
        let bond_end = principal
            .last()
            .ok_or(DatedAswError::InvalidTerms)?
            .payment_date;
        let final_boundary = bond
            .fixed_coupons()
            .last()
            .map_or(bond_end, |c| bond_end.max(c.accrual_end));
        if mat <= up || mat > last || mat > final_boundary {
            return Err(DatedAswError::InvalidTerms);
        }
        let (end, floating) = resolve_asw_floating_leg(
            float_schedule,
            t.index.clone(),
            t.float_tenor,
            t.float_clock.clone(),
            t.coupon_convention,
            t.break_date,
        )?;
        let face = bond.outstanding_face(up)?;
        let accrued = bond.accrued_per_100(up)?;
        let mut flows = Vec::new();
        for (c, f) in bond
            .fixed_coupons()
            .iter()
            .zip(bond.cashflows().iter().filter(|f| f.coupon.is_some()))
        {
            if c.payment_date <= up
                || c.payment_date > mat
                || t.income == DatedAswIncome::BondHolder
                    && c.ex_coupon_date.is_some_and(|ex| ex <= up)
            {
                continue;
            }
            flows.push((c.payment_date, f.amount, c.ex_coupon_date));
        }
        let mut scheduled_redemption = 0.0;
        let mut final_face = 0.0;
        for p in principal {
            if p.payment_date == bond_end {
                scheduled_redemption += p.amount;
                final_face += p.face_repaid;
            } else if p.payment_date > up && p.payment_date <= mat {
                flows.push((p.payment_date, p.amount, None));
            }
        }
        if !scheduled_redemption.is_finite() {
            return Err(DatedAswError::InvalidTerms);
        }
        let remaining_face = if mat < bond_end {
            let n = bond.outstanding_face(mat)?;
            let stub = n * (bond.accrued_per_100(mat)? / 100.0);
            if !stub.is_finite() {
                return Err(DatedAswError::InvalidTerms);
            }
            if stub != 0.0 {
                flows.push((end, stub, None));
            }
            n
        } else {
            final_face
        };
        flows.sort_by_key(|p| p.0);
        Ok(Self {
            side: t.side,
            basis: t.basis,
            upfront: up,
            end,
            face,
            accrued,
            scheduled_redemption,
            remaining_face,
            bond_flows: flows,
            floating,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_with_dirty_and_bond_leg<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        clean_price: T,
        accrued_per_100: T,
        bond_flows_pv_override: Option<T>,
        gearing: T,
        spread: T,
        repayment: DatedAswRepayment<T>,
        notional_currency: f64,
    ) -> Result<SwapCashValuation<T>, DatedAswError> {
        let dirty = clean_price + accrued_per_100;
        let repay = match repayment {
            DatedAswRepayment::Cash(x) => x,
            DatedAswRepayment::LastScheduled => T::from_f64(self.scheduled_redemption),
            DatedAswRepayment::RemainingFace => T::from_f64(self.remaining_face),
        };
        if !dates.valid(market.as_of, discount.reference_date())
            || !notional_currency.is_finite()
            || notional_currency <= 0.0
            || ![clean_price, accrued_per_100, dirty, gearing, spread, repay]
                .iter()
                .all(|v| v.all_lanes_finite())
            || dirty.val() <= 0.0
            || repay.val() < 0.0
        {
            return Err(DatedAswError::InvalidTerms);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let scale = notional_currency / self.face;
        let par = self.basis == DatedAswBasis::Par;
        let sign = if self.side == DatedAswSide::PayBond {
            1.0
        } else {
            -1.0
        };
        let float_face = if par {
            T::from_f64(self.face)
        } else {
            dirty * (self.face / 100.0)
        };
        if !float_face.all_lanes_finite() || float_face.val() <= 0.0 {
            return Err(DatedAswError::InvalidValue);
        }
        let bond_coupons_pv = if let Some(pv) = bond_flows_pv_override {
            pv
        } else {
            let mut sum = T::zero();
            for &(pay, amt, ex) in &self.bond_flows {
                if dates.entitled(pay) && ex.is_none_or(|d| d > dates.settlement) {
                    sum += disc.at(pay)? * amt;
                }
            }
            sum
        };
        let end_df = if dates.entitled(self.end) {
            disc.at(self.end)?
        } else {
            T::zero()
        };
        let up_df = if par && dates.entitled(self.upfront) {
            disc.at(self.upfront)?
        } else {
            T::zero()
        };
        let bond_leg_face = (bond_coupons_pv + repay * end_df) * (-sign);
        let mut unit_ann = T::zero();
        let mut unit = end_df;
        for c in self
            .floating
            .iter()
            .filter(|c| dates.entitled(c.payment_date()))
        {
            let a = disc.at(c.payment_date())? * c.accrual_fraction();
            unit_ann += a;
            if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                unit += a * gearing * c.value(market, 1.0, T::one(), T::zero())?.fixing;
            }
        }
        unit += unit_ann * spread;
        let float_leg_face =
            (float_face * unit + up_df * (dirty - 100.0) * (self.face / 100.0)) * sign;
        let npv_face = bond_leg_face + float_leg_face;
        let spread_slope_face = unit_ann * float_face * sign;
        let clean_slope_face = (if par { up_df } else { unit }) * (sign * self.face / 100.0);

        let fair_spread = if spread_slope_face.val() == 0.0 {
            None
        } else {
            let z = spread - npv_face / spread_slope_face;
            z.all_lanes_finite().then_some(z)
        };
        let implied_clean = if clean_slope_face.val() == 0.0 {
            None
        } else {
            let p = clean_price - npv_face / clean_slope_face;
            (p.all_lanes_finite() && (p + accrued_per_100).val() > 0.0).then_some(p)
        };

        let npv = npv_face * scale;
        let bond_leg_npv = bond_leg_face * scale;
        let floating_leg_npv = float_leg_face * scale;
        let float_annuity = unit_ann * float_face * scale;
        if ![npv, bond_leg_npv, floating_leg_npv, unit_ann, float_annuity]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(DatedAswError::InvalidValue);
        }
        Ok(SwapCashValuation {
            npv,
            bond_leg_npv,
            floating_leg_npv,
            unit_float_annuity: unit_ann,
            float_annuity,
            fair_spread,
            implied_clean,
        })
    }
}

struct ResolvedParStruck<T: Real> {
    par_coupon: T,
    bond_c0: DatedFixedBond,
    bond_c0_plus_1: Option<DatedFixedBond>,
    accrued_unit_per_100: f64,
    swap_bond_flows_pv: T,
}

fn build_bullet_fixed_bond(
    fixed_schedule: &Schedule,
    fixed_day_counter: &DayCounter,
    payment_convention: Bdc,
    coupon_rate: f64,
) -> Result<DatedFixedBond, DatedAswError> {
    let ds = fixed_schedule.dates();
    if ds.len() < 2 || ds.windows(2).any(|w| w[0] >= w[1]) {
        return Err(DatedAswError::InvalidTerms);
    }
    let issue = ds[0];
    let mut coupons = Vec::with_capacity(ds.len() - 1);
    for w in ds.windows(2) {
        let pay = fixed_schedule
            .calendar
            .try_adjust(w[1], payment_convention)?;
        let rate =
            InterestRate::try_new(coupon_rate, fixed_day_counter.clone(), Compounding::Simple)?;
        coupons.push(DatedFixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            reference_start: w[0],
            reference_end: w[1],
            payment_date: pay,
            ex_coupon_date: None,
            notional: 100.0,
            rate,
        });
    }
    let end_pay = coupons
        .last()
        .ok_or(DatedAswError::InvalidTerms)?
        .payment_date;
    Ok(DatedFixedBond::try_new(
        issue,
        coupons,
        vec![DatedPrincipal {
            payment_date: end_pay,
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )?)
}

fn resolve_par_struck<T: Real>(
    fixed_schedule: &Schedule,
    fixed_day_counter: &DayCounter,
    payment_convention: Bdc,
    delivery: Date,
    terms: &DatedAswTerms,
    dates: SwapValuationDates,
    discount: &IsdaDiscount<T>,
) -> Result<ResolvedParStruck<T>, DatedAswError> {
    let ds = fixed_schedule.dates();
    if ds.len() < 2 || ds.windows(2).any(|w| w[0] >= w[1]) || delivery < ds[0] {
        return Err(DatedAswError::InvalidTerms);
    }
    let disc = CashflowDiscount::new(discount, &DayCounter::Act365Fixed, dates.npv_date)?;
    let start_df = disc.at(ds[0])?;
    let mut fixed_annuity = T::zero();
    let mut coupon_terms = Vec::with_capacity(ds.len() - 1);
    let mut end_pay = ds[ds.len() - 1];
    for w in ds.windows(2) {
        let pay = fixed_schedule
            .calendar
            .try_adjust(w[1], payment_convention)?;
        let tau = fixed_day_counter.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
        if !tau.is_finite() || tau <= 0.0 {
            return Err(DatedAswError::InvalidTerms);
        }
        let df_pay = disc.at(pay)?;
        fixed_annuity += df_pay * tau;
        coupon_terms.push((pay, tau, df_pay));
        end_pay = pay;
    }
    if !fixed_annuity.all_lanes_finite() || fixed_annuity.val() <= 0.0 {
        return Err(DatedAswError::InvalidValue);
    }
    let end_df = disc.at(end_pay)?;
    let par_coupon = (start_df - end_df) / fixed_annuity;
    if !par_coupon.all_lanes_finite() {
        return Err(DatedAswError::InvalidValue);
    }
    let c0 = par_coupon.val();
    let bond_c0 =
        build_bullet_fixed_bond(fixed_schedule, fixed_day_counter, payment_convention, c0)?;
    let (bond_c0_plus_1, accrued_unit_per_100) = if par_coupon.has_nonzero_derivative_lanes() {
        let b1 = build_bullet_fixed_bond(
            fixed_schedule,
            fixed_day_counter,
            payment_convention,
            c0 + 1.0,
        )?;
        let acc_diff = b1.accrued_per_100(delivery)? - bond_c0.accrued_per_100(delivery)?;
        (Some(b1), acc_diff)
    } else {
        (None, 0.0)
    };

    let mat = terms.break_date.unwrap_or(end_pay);
    let mut swap_bond_flows_pv = T::zero();
    for &(pay, tau, df_pay) in &coupon_terms {
        if pay > delivery && pay <= mat && dates.entitled(pay) {
            swap_bond_flows_pv += df_pay * par_coupon * (100.0 * tau);
        }
    }
    if mat < end_pay {
        let end_rolled = fixed_schedule.calendar.try_adjust(mat, Bdc::Following)?;
        if dates.entitled(end_rolled) {
            let unit_bond = build_bullet_fixed_bond(
                fixed_schedule,
                fixed_day_counter,
                payment_convention,
                1.0,
            )?;
            let stub_unit = unit_bond.accrued_per_100(mat)?;
            if stub_unit != 0.0 {
                swap_bond_flows_pv += disc.at(end_rolled)? * par_coupon * stub_unit;
            }
        }
    }
    Ok(ResolvedParStruck {
        par_coupon,
        bond_c0,
        bond_c0_plus_1,
        accrued_unit_per_100,
        swap_bond_flows_pv,
    })
}

fn eval_frp_for_underlier<T: Real>(
    bond_c0: &DatedFixedBond,
    par_extra: Option<(&DatedFixedBond, T, f64)>,
    delivery: Date,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
    recovery: T,
) -> Result<(FrpBondValue<T>, T), DatedAswError> {
    let base = price_dated_frp_bond(bond_c0, delivery, discount, credit, recovery)?;
    let Some((bond_c1, par_coupon, acc_unit)) = par_extra else {
        let acc = T::from_f64(base.accrued_per_100);
        return Ok((base, acc));
    };
    let dc = par_coupon - T::from_f64(par_coupon.val());
    if !dc.has_nonzero_derivative_lanes() {
        let acc = T::from_f64(base.accrued_per_100);
        return Ok((base, acc));
    }
    let shifted = price_dated_frp_bond(bond_c1, delivery, discount, credit, recovery)?;
    let promised_pv = base.promised_pv + dc * (shifted.promised_pv - base.promised_pv);
    let pv_at_reference = promised_pv + base.recovery_pv;
    let conditional_dirty_cash = base.conditional_dirty_cash
        + dc * (shifted.conditional_dirty_cash - base.conditional_dirty_cash);
    let dirty_per_100 = base.dirty_per_100 + dc * (shifted.dirty_per_100 - base.dirty_per_100);
    let acc_t = T::from_f64(base.accrued_per_100) + dc * acc_unit;
    let clean_per_100 = dirty_per_100 - acc_t;
    Ok((
        FrpBondValue {
            promised_pv,
            recovery_pv: base.recovery_pv,
            pv_at_reference,
            discount_to_delivery: base.discount_to_delivery,
            survival_to_delivery: base.survival_to_delivery,
            conditional_dirty_cash,
            dirty_per_100,
            accrued_per_100: base.accrued_per_100,
            clean_per_100,
        },
        acc_t,
    ))
}

/// Price a survival-conditional risky asset swap at alive delivery, keeping IBOR
/// projection (`market`), swap/bond discounting (`discount`), and issuer credit (`credit`) separate.
#[allow(clippy::too_many_arguments)]
pub fn price_dated_risky_asw<T: Real, F: YieldTermStructure<T> + ?Sized>(
    underlier: &DatedAswUnderlier,
    float_schedule: &Schedule,
    terms: &DatedAswTerms,
    market: &IndexMarket<'_, F>,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
    dates: SwapValuationDates,
    notional: f64,
    contractual_spread: T,
    recovery: T,
) -> Result<DatedRiskyAswValue<T>, DatedAswError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let delivery = *float_schedule
            .dates()
            .first()
            .ok_or(DatedAswError::InvalidTerms)?;
        match underlier {
            DatedAswUnderlier::Issued(bond) => {
                let swap = SwapCashLeg::resolve(bond, float_schedule, terms)?;
                let frp_bond = price_dated_frp_bond(bond, delivery, discount, credit, recovery)?;
                let sv = swap.price_with_dirty_and_bond_leg(
                    market,
                    discount,
                    &DayCounter::Act365Fixed,
                    dates,
                    frp_bond.clean_per_100,
                    T::from_f64(swap.accrued),
                    None,
                    T::one(),
                    contractual_spread,
                    DatedAswRepayment::LastScheduled,
                    notional,
                )?;
                Ok(DatedRiskyAswValue {
                    frp_bond,
                    par_coupon: None,
                    npv: sv.npv,
                    bond_leg_npv: sv.bond_leg_npv,
                    floating_leg_npv: sv.floating_leg_npv,
                    unit_float_annuity: sv.unit_float_annuity,
                    float_annuity: sv.float_annuity,
                    fair_spread: sv.fair_spread,
                    swap_implied_clean_per_100: sv.implied_clean,
                })
            }
            DatedAswUnderlier::ParStruck(spec) => {
                let resolved = resolve_par_struck(
                    &spec.fixed_schedule,
                    &spec.fixed_day_counter,
                    spec.payment_convention,
                    delivery,
                    terms,
                    dates,
                    discount,
                )?;
                let swap = SwapCashLeg::resolve(&resolved.bond_c0, float_schedule, terms)?;
                let extra = resolved
                    .bond_c0_plus_1
                    .as_ref()
                    .map(|b1| (b1, resolved.par_coupon, resolved.accrued_unit_per_100));
                let (frp_bond, acc_t) = eval_frp_for_underlier(
                    &resolved.bond_c0,
                    extra,
                    delivery,
                    discount,
                    credit,
                    recovery,
                )?;
                let sv = swap.price_with_dirty_and_bond_leg(
                    market,
                    discount,
                    &DayCounter::Act365Fixed,
                    dates,
                    frp_bond.clean_per_100,
                    acc_t,
                    Some(resolved.swap_bond_flows_pv),
                    T::one(),
                    contractual_spread,
                    DatedAswRepayment::LastScheduled,
                    notional,
                )?;
                Ok(DatedRiskyAswValue {
                    frp_bond,
                    par_coupon: Some(resolved.par_coupon),
                    npv: sv.npv,
                    bond_leg_npv: sv.bond_leg_npv,
                    floating_leg_npv: sv.floating_leg_npv,
                    unit_float_annuity: sv.unit_float_annuity,
                    float_annuity: sv.float_annuity,
                    fair_spread: sv.fair_spread,
                    swap_implied_clean_per_100: sv.implied_clean,
                })
            }
        }
    })
}

/// Typed asset-swap credit benchmark for sequential backward-flat hazard calibration.
#[derive(Clone, Debug)]
pub struct DatedAswBenchmark<T: Real = f64> {
    pub underlier: DatedAswUnderlier,
    pub float_schedule: Schedule,
    pub terms: DatedAswTerms,
    pub dates: SwapValuationDates,
    /// Quoted market asset-swap spread (decimal annual rate, e.g. `0.0080` for 80bp).
    pub spread: T,
    /// Nonnegative ACT/365F hazard bracket `(lo, hi)` selecting the downward price crossing.
    pub hazard_bracket: (f64, f64),
}

impl<T: Real> DatedAswBenchmark<T> {
    /// Construct a standard spot-settled par-struck ASW helper (re-striking its fixed
    /// coupon when the discount curve moves, unlike QuantLib's cached `AssetSwapHelper`).
    #[allow(clippy::too_many_arguments)]
    pub fn par_helper(
        evaluation_date: Date,
        settlement_days: u32,
        tenor: Period,
        calendar: Arc<BitsetCalendar>,
        fixed_period: Period,
        fixed_convention: Bdc,
        fixed_day_counter: DayCounter,
        float_period: Period,
        float_convention: Bdc,
        float_day_counter: DayCounter,
        index: Arc<RateIndex>,
        spread: T,
        hazard_bracket: (f64, f64),
    ) -> Result<Self, DatedAswError> {
        let lag = i32::try_from(settlement_days).map_err(|_| DatedAswError::InvalidTerms)?;
        let start =
            calendar.try_advance(evaluation_date, Period::Days(lag), Bdc::Following, false)?;
        let unadjusted_end = start.add_period(tenor, false);
        if unadjusted_end <= start {
            return Err(DatedAswError::InvalidTerms);
        }
        let fixed_schedule =
            ScheduleBuilder::new(start, unadjusted_end, fixed_period, calendar.clone())
                .rule(DateGenerationRule::Forward)
                .convention(fixed_convention)
                .termination_convention(fixed_convention)
                .try_build()?;
        let float_schedule = ScheduleBuilder::new(start, unadjusted_end, float_period, calendar)
            .rule(DateGenerationRule::Forward)
            .convention(float_convention)
            .termination_convention(float_convention)
            .try_build()?;
        Ok(Self {
            underlier: DatedAswUnderlier::par_struck(
                fixed_schedule,
                fixed_day_counter,
                fixed_convention,
            ),
            float_schedule,
            terms: DatedAswTerms {
                index,
                float_tenor: float_period,
                float_clock: float_day_counter,
                coupon_convention: IborCouponConvention::default(),
                side: DatedAswSide::PayBond,
                basis: DatedAswBasis::Par,
                income: DatedAswIncome::Scheduled,
                break_date: None,
            },
            dates: SwapValuationDates {
                settlement: evaluation_date,
                npv_date: evaluation_date,
                include_settlement_payments: true,
            },
            spread,
            hazard_bracket,
        })
    }

    /// Construct a benchmark from an already-issued [`DatedFixedBond`].
    pub fn issued_bond(
        bond: DatedFixedBond,
        float_schedule: Schedule,
        terms: DatedAswTerms,
        dates: SwapValuationDates,
        spread: T,
        hazard_bracket: (f64, f64),
    ) -> Self {
        Self {
            underlier: DatedAswUnderlier::Issued(bond),
            float_schedule,
            terms,
            dates,
            spread,
            hazard_bracket,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedAswCalibration<T: Real = f64> {
    pub curve: SurvivalProbabilityCurve<T>,
    pub pillar_dates: Vec<Date>,
    /// Par fixed coupon for `ParStruck` benchmarks (`None` for `Issued` bonds).
    pub par_coupons: Vec<Option<T>>,
    /// Swap-implied clean delivery prices per 100 face fed into FRP calibration.
    pub implied_clean_prices_per_100: Vec<T>,
    /// Re-priced fair ASW spreads on the calibrated hazard curve.
    pub implied_spreads: Vec<T>,
}

/// Sequentially calibrate a piecewise-constant ACT/365F [`SurvivalProbabilityCurve`] to
/// par or market asset-swap spread benchmarks via [`bootstrap_dated_frp`], preserving
/// exact first- and second-order quote, forwarding, and discount sensitivities.
pub fn bootstrap_dated_asw<T: Real, F: YieldTermStructure<T> + ?Sized>(
    market: &IndexMarket<'_, F>,
    discount: &IsdaDiscount<T>,
    recovery: T,
    benchmarks: &[DatedAswBenchmark<T>],
) -> Result<DatedAswCalibration<T>, DatedAswError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if benchmarks.is_empty() {
            return Err(DatedAswError::InvalidTerms);
        }
        let origin = discount.reference_date();
        let n = benchmarks.len();
        let mut bonds_c0 = Vec::with_capacity(n);
        let mut par_extras: Vec<Option<(DatedFixedBond, T, f64)>> = Vec::with_capacity(n);
        let mut deliveries = Vec::with_capacity(n);
        let mut pillar_dates = Vec::with_capacity(n);
        let mut par_coupons = Vec::with_capacity(n);
        let mut implied_clean = Vec::with_capacity(n);
        let mut any_dynamic_par_coupon = false;

        for b in benchmarks {
            let delivery = *b
                .float_schedule
                .dates()
                .first()
                .ok_or(DatedAswError::InvalidTerms)?;
            if delivery < origin {
                return Err(DatedAswError::InvalidTerms);
            }
            match &b.underlier {
                DatedAswUnderlier::Issued(bond) => {
                    let swap = SwapCashLeg::resolve(bond, &b.float_schedule, &b.terms)?;
                    // Probe at clean = 100 to solve the affine zero-NPV swap clean price.
                    let sv = swap.price_with_dirty_and_bond_leg(
                        market,
                        discount,
                        &DayCounter::Act365Fixed,
                        b.dates,
                        T::from_f64(100.0),
                        T::from_f64(swap.accrued),
                        None,
                        T::one(),
                        b.spread,
                        DatedAswRepayment::LastScheduled,
                        100.0,
                    )?;
                    let clean = sv.implied_clean.ok_or(DatedAswError::Unidentified)?;
                    let pillar = bond
                        .principal_payments()
                        .last()
                        .ok_or(DatedAswError::InvalidTerms)?
                        .payment_date;
                    bonds_c0.push(bond.clone());
                    par_extras.push(None);
                    deliveries.push(delivery);
                    pillar_dates.push(pillar);
                    par_coupons.push(None);
                    implied_clean.push(clean);
                }
                DatedAswUnderlier::ParStruck(spec) => {
                    let resolved = resolve_par_struck(
                        &spec.fixed_schedule,
                        &spec.fixed_day_counter,
                        spec.payment_convention,
                        delivery,
                        &b.terms,
                        b.dates,
                        discount,
                    )?;
                    let swap =
                        SwapCashLeg::resolve(&resolved.bond_c0, &b.float_schedule, &b.terms)?;
                    let dc = resolved.par_coupon - T::from_f64(resolved.par_coupon.val());
                    let acc_t = T::from_f64(swap.accrued) + dc * resolved.accrued_unit_per_100;
                    let sv = swap.price_with_dirty_and_bond_leg(
                        market,
                        discount,
                        &DayCounter::Act365Fixed,
                        b.dates,
                        T::from_f64(100.0),
                        acc_t,
                        Some(resolved.swap_bond_flows_pv),
                        T::one(),
                        b.spread,
                        DatedAswRepayment::LastScheduled,
                        100.0,
                    )?;
                    let clean = sv.implied_clean.ok_or(DatedAswError::Unidentified)?;
                    let pillar = resolved
                        .bond_c0
                        .principal_payments()
                        .last()
                        .ok_or(DatedAswError::InvalidTerms)?
                        .payment_date;
                    if let Some(b1) = resolved.bond_c0_plus_1 {
                        any_dynamic_par_coupon = true;
                        par_extras.push(Some((
                            b1,
                            resolved.par_coupon,
                            resolved.accrued_unit_per_100,
                        )));
                    } else {
                        par_extras.push(None);
                    }
                    bonds_c0.push(resolved.bond_c0);
                    deliveries.push(delivery);
                    pillar_dates.push(pillar);
                    par_coupons.push(Some(resolved.par_coupon));
                    implied_clean.push(clean);
                }
            }
        }

        let curve = if !any_dynamic_par_coupon {
            let frp_quotes: Vec<DatedFrpBenchmark<'_, T>> = (0..n)
                .map(|i| DatedFrpBenchmark {
                    bond: &bonds_c0[i],
                    delivery: deliveries[i],
                    clean_per_100: implied_clean[i],
                    hazard_bracket: benchmarks[i].hazard_bracket,
                })
                .collect();
            bootstrap_dated_frp(discount, recovery, &frp_quotes)?
        } else {
            let dp = discount.map(|v| v.val());
            let dd = discount.map(|v| Dual::<1>::from_value(v.val()));
            let primal_quotes: Vec<DatedFrpBenchmark<'_, f64>> = (0..n)
                .map(|i| DatedFrpBenchmark {
                    bond: &bonds_c0[i],
                    delivery: deliveries[i],
                    clean_per_100: implied_clean[i].val(),
                    hazard_bracket: benchmarks[i].hazard_bracket,
                })
                .collect();
            let primal_curve = bootstrap_dated_frp(&dp, recovery.val(), &primal_quotes)?;
            let mut lifted = SurvivalProbabilityCurve::try_new(
                origin,
                primal_curve.pillar_times.clone(),
                primal_curve
                    .hazard_rates
                    .iter()
                    .map(|&h| T::from_f64(h))
                    .collect(),
            )
            .map_err(|_| FrpBondError::InvalidTerms)?;

            let mut slopes_curve = SurvivalProbabilityCurve::new(
                origin,
                primal_curve.pillar_times.clone(),
                primal_curve
                    .hazard_rates
                    .iter()
                    .map(|&h| Dual::<1>::from_value(h))
                    .collect(),
            );
            for i in 0..n {
                let h = primal_curve.hazard_rates[i];
                slopes_curve.hazard_rates[i] = Dual::variable(h, 0);
                let slope = price_dated_frp_bond(
                    &bonds_c0[i],
                    deliveries[i],
                    &dd,
                    &slopes_curve,
                    Dual::from_value(recovery.val()),
                )?
                .dirty_per_100
                .d[0];
                slopes_curve.hazard_rates[i] = Dual::from_value(h);
                if !slope.is_finite() || slope >= 0.0 {
                    return Err(FrpBondError::Unidentified.into());
                }
                let extra_ref = par_extras[i].as_ref().map(|(b1, pc, au)| (b1, *pc, *au));
                for _ in 0..if T::needs_second_order() { 2 } else { 1 } {
                    let (frp_v, acc_t) = eval_frp_for_underlier(
                        &bonds_c0[i],
                        extra_ref,
                        deliveries[i],
                        discount,
                        &lifted,
                        recovery,
                    )?;
                    let target_dirty = implied_clean[i] + acc_t;
                    let err = frp_v.dirty_per_100 - target_dirty;
                    if err.val().abs() / target_dirty.val() > 2e-12 {
                        return Err(FrpBondError::Unidentified.into());
                    }
                    let risk = (err - err.val()) / slope;
                    if !risk.all_lanes_finite() {
                        return Err(FrpBondError::Unidentified.into());
                    }
                    if h == 0.0 && risk.has_nonzero_derivative_lanes() {
                        return Err(FrpBondError::BoundaryRisk.into());
                    }
                    lifted.hazard_rates[i] -= risk;
                }
            }
            lifted
        };

        let mut implied_spreads = Vec::with_capacity(n);
        for b in benchmarks {
            let v = price_dated_risky_asw(
                &b.underlier,
                &b.float_schedule,
                &b.terms,
                market,
                discount,
                &curve,
                b.dates,
                100.0,
                b.spread,
                recovery,
            )?;
            let z = v.fair_spread.ok_or(DatedAswError::Unidentified)?;
            if (z.val() - b.spread.val()).abs() > 2e-12 * (1.0 + b.spread.val().abs()) {
                return Err(DatedAswError::Unidentified);
            }
            implied_spreads.push(z);
        }

        Ok(DatedAswCalibration {
            curve,
            pillar_dates,
            par_coupons,
            implied_clean_prices_per_100: implied_clean,
            implied_spreads,
        })
    })
}

/// Annuity-measure Bachelier option on a quoted asset-swap spread.
///
/// This values a normal (Bachelier) call/put on the quoted ASW spread scaled by
/// the floating-leg spread annuity; it is not an intensity-model option on a
/// physical defaultable bond package and includes no survival gate or front-end
/// default cashflow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedAswSpreadOption<T: Real = f64> {
    pub expiry: Date,
    pub notional: f64,
    /// `true` (fixed payer / bond buyer) prices a Bachelier spread call `(F - K)+`;
    /// `false` prices a spread put `(K - F)+`.
    pub fixed_payer: bool,
    /// Forward/market ASW spread `F` (decimal annual rate).
    pub market_spread: T,
    /// Contractual strike ASW spread `K` (decimal annual rate).
    pub strike_spread: T,
    /// Annual normal (additive) spread volatility (decimal annual rate, e.g. `0.003` for 30bp).
    pub spread_volatility: T,
    /// When `true`, include only remaining physical float coupons paying strictly after `expiry`.
    /// When `false`, retain QuantLib's legacy full-schedule float annuity.
    pub remaining_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedAswSpreadOptionValue<T: Real = f64> {
    pub npv: T,
    pub unit_annuity: T,
    pub annuity: T,
    pub expiry_time: f64,
    pub std_dev: T,
}

/// Price an annuity-measure Bachelier ASW spread option on `floating_leg`.
pub fn price_dated_asw_spread_option<T: Real, D: YieldTermStructure<T> + ?Sized>(
    floating_leg: &[IborCoupon],
    discount: &D,
    discount_clock: &DayCounter,
    opt: &DatedAswSpreadOption<T>,
) -> Result<DatedAswSpreadOptionValue<T>, DatedAswError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if floating_leg.is_empty()
            || !opt.notional.is_finite()
            || opt.notional <= 0.0
            || !opt.market_spread.all_lanes_finite()
            || !opt.strike_spread.all_lanes_finite()
            || !opt.spread_volatility.all_lanes_finite()
            || opt.spread_volatility.val() < 0.0
        {
            return Err(DatedAswError::InvalidTerms);
        }
        let origin = discount.reference_date();
        if opt.expiry <= origin {
            return Ok(DatedAswSpreadOptionValue {
                npv: T::zero(),
                unit_annuity: T::zero(),
                annuity: T::zero(),
                expiry_time: 0.0,
                std_dev: T::zero(),
            });
        }
        let disc = CashflowDiscount::new(discount, discount_clock, origin)?;
        let mut unit_annuity = T::zero();
        for c in floating_leg {
            let keep = if opt.remaining_only {
                c.payment_date() > opt.expiry && c.ex_coupon_date().is_none_or(|ex| ex > opt.expiry)
            } else {
                c.payment_date() > origin && c.ex_coupon_date().is_none_or(|ex| ex > origin)
            };
            if keep {
                unit_annuity += disc.at(c.payment_date())? * c.accrual_fraction();
            }
        }
        if !unit_annuity.all_lanes_finite() || unit_annuity.val() <= 0.0 {
            return Err(DatedAswError::InvalidTerms);
        }
        let annuity = unit_annuity * opt.notional;
        let expiry_time = discount_clock.year_fraction(origin, opt.expiry, None, None);
        if !expiry_time.is_finite() || expiry_time <= 0.0 {
            return Err(DatedAswError::InvalidTerms);
        }
        let sqrt_t = expiry_time.sqrt();
        let std_dev = opt.spread_volatility * sqrt_t;
        let diff = if opt.fixed_payer {
            opt.market_spread - opt.strike_spread
        } else {
            opt.strike_spread - opt.market_spread
        };
        let unit_option = if std_dev.val() == 0.0 {
            if diff.val() == 0.0 && !diff.has_nonzero_derivative_lanes() {
                std_dev * FRAC_1_SQRT_2PI
            } else {
                diff.max_val(T::zero())
            }
        } else {
            let z = diff / std_dev;
            diff * z.norm_cdf() + std_dev * z.norm_pdf()
        };
        let npv = annuity * unit_option;
        if !npv.all_lanes_finite() || npv.val() < 0.0 {
            return Err(DatedAswError::InvalidValue);
        }
        Ok(DatedAswSpreadOptionValue {
            npv,
            unit_annuity,
            annuity,
            expiry_time,
            std_dev,
        })
    })
}
