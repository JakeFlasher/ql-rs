//! Dated income and principal cash of a fixed-bond/IBOR asset swap. Clean price
//! is the original forward quote per 100 outstanding, not today's bond mark.
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    DatedFixedBond, DatedFixedBondError, IborCoupon, IborCouponConvention, IborCouponError,
    IndexMarket,
};
use ql_time::{BusinessDayConvention as Bdc, Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetSwapSide {
    PayBond,
    ReceiveBond,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetSwapBasis {
    Par,
    Market,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetSwapIncome {
    /// Exclude coupons already detached when the original buyer takes delivery.
    BondHolder,
    /// Manufacture all coupons paying after start (QuantLib). At valuation,
    /// each scheduled coupon's ex date still controls settlement entitlement.
    Scheduled,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AssetSwapRepayment<T: Real = f64> {
    /// The bond's original terminal redemption cash, paid on the swap's final date.
    LastScheduled,
    /// Outstanding face after separately exchanged interim principal.
    RemainingFace,
    /// Replacement bond-leg final payment in currency, not a price per 100.
    Cash(T),
}
#[derive(Clone, Debug)]
pub struct AssetSwapTerms {
    pub index: Arc<RateIndex>,
    pub float_tenor: Period,
    pub float_clock: DayCounter,
    pub coupon_convention: IborCouponConvention,
    pub side: AssetSwapSide,
    pub basis: AssetSwapBasis,
    pub income: AssetSwapIncome,
    /// Contractual unadjusted break, accrued on this date, paid Following.
    pub break_date: Option<Date>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssetSwapQuote<T: Real = f64> {
    pub clean_price: T,
    pub gearing: T,
    /// Annual additive spread on the floating coupon, not spread on its index deposit.
    pub spread: T,
    pub repayment: AssetSwapRepayment<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AssetSwapFair<T: Real = f64> {
    Value(T),
    /// No remaining PV exposure to this contractual input.
    Unidentifiable,
    /// No finite root satisfying the price or repayment domain.
    Inadmissible,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedAssetSwapValue<T: Real = f64> {
    pub npv: T,
    pub bond_leg_npv: T,
    pub floating_leg_npv: T,
    /// Signed 1bp times owned coupon annuities, excluding all simple payments.
    pub bond_leg_bps: T,
    pub floating_leg_bps: T,
    pub dirty_price: T,
    pub float_notional: T,
    /// Signed PV slopes per one clean price point and per unit of final repayment cash.
    pub clean_price_slope: T,
    pub repayment_slope: T,
    pub fair_spread: AssetSwapFair<T>,
    /// For market ASWs this reprices a *rescaled original notional*, not a
    /// change in the observed position's already contractual financing amount.
    pub fair_clean_price: AssetSwapFair<T>,
    pub fair_final_cash: AssetSwapFair<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AssetSwapBondCash {
    pub payment_date: Date,
    pub amount: f64,
    pub coupon_bps: f64,
    pub ex_coupon_date: Option<Date>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct DatedAssetSwap {
    side: AssetSwapSide,
    basis: AssetSwapBasis,
    upfront: Date,
    end: Date,
    face: f64,
    accrued: f64,
    scheduled_redemption: f64,
    remaining_face: f64,
    bond: Vec<AssetSwapBondCash>,
    floating: Vec<IborCoupon>,
}
#[derive(Debug, Error, PartialEq)]
pub enum DatedAssetSwapError {
    #[error("invalid asset swap terms, dates, dirty quote or cash repayment")]
    InvalidTerms,
    #[error("unrepresentable asset swap value or sensitivity")]
    InvalidValue,
    #[error(transparent)]
    Dates(#[from] TimeError),
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}
impl DatedAssetSwap {
    /// The supplied independent float schedule is truncated at the rolled break.
    /// Fixed coupons/interim principal cut off on the *contractual* break, then
    /// a market-accrued termination adjustment (possibly negative) is paid in
    /// cash on the rolled date. No coupon payable after the break is manufactured.
    pub fn resolve(
        bond: &DatedFixedBond,
        float_schedule: &Schedule,
        t: AssetSwapTerms,
    ) -> Result<Self, DatedAssetSwapError> {
        let dates = float_schedule.dates();
        if dates.len() < 2
            || float_schedule.is_regular.len() != dates.len() - 1
            || dates.windows(2).any(|w| w[0] >= w[1])
            || t.index.is_overnight()
            || t.coupon_convention.in_arrears
        {
            return Err(DatedAssetSwapError::InvalidTerms);
        }
        let up = dates[0];
        let last = dates[dates.len() - 1];
        let mat = t.break_date.unwrap_or(last);
        let principal = bond.principal_payments();
        let bond_end = principal
            .last()
            .ok_or(DatedAssetSwapError::InvalidTerms)?
            .payment_date;
        let final_boundary = bond
            .fixed_coupons()
            .last()
            .map_or(bond_end, |c| bond_end.max(c.accrual_end));
        if mat <= up || mat > last || mat > final_boundary {
            return Err(DatedAssetSwapError::InvalidTerms);
        }
        let end = float_schedule.calendar.try_adjust(mat, Bdc::Following)?;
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
                || t.income == AssetSwapIncome::BondHolder
                    && c.ex_coupon_date.is_some_and(|ex| ex <= up)
            {
                continue;
            }
            let tau = c.rate.day_counter().year_fraction(
                c.accrual_start,
                c.accrual_end,
                Some(c.reference_start),
                Some(c.reference_end),
            );
            let bps = c.notional * 0.0001 * tau;
            if !bps.is_finite() || bps < 0. {
                return Err(DatedAssetSwapError::InvalidTerms);
            }
            flows.push(AssetSwapBondCash {
                payment_date: c.payment_date,
                amount: f.amount,
                coupon_bps: bps,
                ex_coupon_date: c.ex_coupon_date,
            });
        }
        let mut scheduled_redemption = 0.;
        let mut final_face = 0.;
        for p in principal {
            if p.payment_date == bond_end {
                scheduled_redemption += p.amount;
                final_face += p.face_repaid;
            } else if p.payment_date > up && p.payment_date <= mat {
                flows.push(AssetSwapBondCash {
                    payment_date: p.payment_date,
                    amount: p.amount,
                    coupon_bps: 0.,
                    ex_coupon_date: None,
                });
            }
        }
        if !scheduled_redemption.is_finite() {
            return Err(DatedAssetSwapError::InvalidTerms);
        }
        let remaining_face = if mat < bond_end {
            let n = bond.outstanding_face(mat)?;
            let stub = n * (bond.accrued_per_100(mat)? / 100.);
            if !stub.is_finite() {
                return Err(DatedAssetSwapError::InvalidTerms);
            }
            if stub != 0. {
                flows.push(AssetSwapBondCash {
                    payment_date: end,
                    amount: stub,
                    coupon_bps: 0.,
                    ex_coupon_date: None,
                });
            }
            n
        } else {
            final_face
        };
        flows.sort_by_key(|p| p.payment_date); // coupons before principal at the same date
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
        let refs = schedule.floating_coupon_reference_periods(t.float_tenor, Bdc::Following)?;
        let mut floating = Vec::with_capacity(refs.len());
        for (w, rr) in schedule.dates().windows(2).zip(refs) {
            let pay = schedule.calendar.try_adjust(w[1], Bdc::Following)?;
            floating.push(IborCoupon::resolve(
                t.index.clone(),
                w[0],
                w[1],
                pay,
                t.float_clock.clone(),
                Some(rr),
                t.coupon_convention,
            )?);
        }
        Ok(Self {
            side: t.side,
            basis: t.basis,
            upfront: up,
            end,
            face,
            accrued,
            scheduled_redemption,
            remaining_face,
            bond: flows,
            floating,
        })
    }
    pub fn upfront_date(&self) -> Date {
        self.upfront
    }
    pub fn final_date(&self) -> Date {
        self.end
    }
    pub fn accrued_per_100_at_start(&self) -> f64 {
        self.accrued
    }
    /// Resolved coupon, interim principal and break-adjustment cash before
    /// valuation-date entitlement. The separately quoted final cash is excluded.
    pub fn bond_cashflows(&self) -> &[AssetSwapBondCash] {
        &self.bond
    }
    pub fn floating_leg(&self) -> &[IborCoupon] {
        &self.floating
    }
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        q: AssetSwapQuote<T>,
    ) -> Result<DatedAssetSwapValue<T>, DatedAssetSwapError> {
        use DatedAssetSwapError::{InvalidTerms, InvalidValue};
        let dirty = q.clean_price + self.accrued;
        let repay = match q.repayment {
            AssetSwapRepayment::Cash(x) => x,
            AssetSwapRepayment::LastScheduled => T::from_f64(self.scheduled_redemption),
            AssetSwapRepayment::RemainingFace => T::from_f64(self.remaining_face),
        };
        if !dates.valid(market.as_of, discount.reference_date())
            || ![q.clean_price, q.gearing, q.spread, repay, dirty]
                .iter()
                .all(|v| v.all_lanes_finite())
            || dirty.val() <= 0.
            || repay.val() < 0.
        {
            return Err(InvalidTerms);
        }
        let par = self.basis == AssetSwapBasis::Par;
        let sign = if self.side == AssetSwapSide::PayBond {
            1.
        } else {
            -1.
        };
        let notional = if par {
            T::from_f64(self.face)
        } else {
            dirty * (self.face / 100.)
        };
        if !notional.all_lanes_finite() || notional.val() <= 0. {
            return Err(InvalidValue);
        }
        let mut cache = None;
        let mut df = |d| -> Result<T, DatedAssetSwapError> {
            let disc = match &mut cache {
                Some(x) => x,
                None => cache.insert(CashflowDiscount::new(
                    discount,
                    discount_clock,
                    dates.npv_date,
                )?),
            };
            Ok(disc.at(d)?)
        };
        let mut bond = T::zero();
        let mut bps = T::zero();
        for p in self.bond.iter().filter(|p| {
            dates.entitled(p.payment_date)
                && p.ex_coupon_date.is_none_or(|ex| ex > dates.settlement)
        }) {
            let d = df(p.payment_date)?;
            bond += d * p.amount;
            bps += d * p.coupon_bps;
        }
        let end = if dates.entitled(self.end) {
            df(self.end)?
        } else {
            T::zero()
        };
        let up = if par && dates.entitled(self.upfront) {
            df(self.upfront)?
        } else {
            T::zero()
        };
        let bond_leg_npv = (bond + repay * end) * (-sign);
        let mut ann = T::zero();
        let mut unit = end;
        for c in self
            .floating
            .iter()
            .filter(|c| dates.entitled(c.payment_date()))
        {
            let a = df(c.payment_date())? * c.accrual_fraction();
            ann += a;
            if q.gearing.val() != 0. || q.gearing.has_nonzero_derivative_lanes() {
                unit += a * q.gearing * c.value(market, 1., T::one(), T::zero())?.fixing;
            }
        }
        unit += ann * q.spread;
        let floating_leg_npv = (notional * unit + up * (dirty - 100.) * (self.face / 100.)) * sign;
        let npv = bond_leg_npv + floating_leg_npv;
        let spread_slope = ann * notional * sign;
        let clean_price_slope = (if par { up } else { unit }) * (sign * self.face / 100.);
        let repayment_slope = end * (-sign);
        let bond_leg_bps = bps * (-sign);
        let floating_leg_bps = spread_slope * 0.0001;
        if ![
            npv,
            bond_leg_npv,
            floating_leg_npv,
            bond_leg_bps,
            floating_leg_bps,
            spread_slope,
            clean_price_slope,
            repayment_slope,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(InvalidValue);
        }
        Ok(DatedAssetSwapValue {
            npv,
            bond_leg_npv,
            floating_leg_npv,
            bond_leg_bps,
            floating_leg_bps,
            dirty_price: dirty,
            float_notional: notional,
            clean_price_slope,
            repayment_slope,
            fair_spread: fair(q.spread, npv, spread_slope, |_| true),
            fair_clean_price: fair(q.clean_price, npv, clean_price_slope, |p| {
                p + self.accrued > 0.
            }),
            fair_final_cash: fair(repay, npv, repayment_slope, |p| p >= 0.),
        })
    }
}
fn fair<T: Real>(
    quote: T,
    npv: T,
    slope: T,
    acceptable: impl FnOnce(f64) -> bool,
) -> AssetSwapFair<T> {
    if slope.val() == 0. {
        return AssetSwapFair::Unidentifiable;
    }
    let root = quote - npv / slope;
    if !root.all_lanes_finite() || !acceptable(root.val()) {
        AssetSwapFair::Inadmissible
    } else {
        AssetSwapFair::Value(root)
    }
}
