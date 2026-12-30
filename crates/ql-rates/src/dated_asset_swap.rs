//! Dated bond income and principal against IBOR funding. Clean price
//! is the original forward quote per 100 outstanding, not today's bond mark.
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, SwapPayment, SwapValuationDates,
    YieldTermStructure,
};
use ql_instruments::{
    BondIncomeDate, BondIncomeKind, BondIncomeSource, DatedFixedBond, DatedFixedBondError,
    DatedIborError, IborCoupon, IborCouponConvention, IborCouponError, IndexMarket,
    OvernightConvention, OvernightCoupon, OvernightCouponError, resolve_ibor_leg,
};
use ql_time::{BusinessDayConvention as Bdc, Date, DayCounter, Period, Schedule, TimeError};
use std::{convert::Infallible, sync::Arc};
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
    /// At an early break this projects that terminal claim; use RemainingFace
    /// or Cash for a par or previously agreed close-out.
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
    /// Root in the original quote units, rounded to the available scalar.
    /// A quote-grid step can span more than one currency unit on a large face.
    Value(T),
    /// No remaining PV exposure to this contractual input.
    Unidentifiable,
    /// No finite root satisfying the price or repayment domain.
    Inadmissible,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedAssetSwapValue<T: Real = f64> {
    /// Net PV is calculated before rounding the two gross principal exchanges.
    pub npv: T,
    pub bond_leg_npv: T,
    pub floating_leg_npv: T,
    /// Signed coupon-only BPS, excluding delivery, break accrued and principal.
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
pub struct AssetSwapBondCash<T: Real = f64> {
    pub payment_date: Date,
    pub amount: T,
    pub coupon_bps: T,
    pub ex_coupon_date: Option<Date>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct DatedAssetSwap {
    swap: ProjectedAssetSwap,
    face: f64,
    accrued: f64,
    scheduled_redemption: Amount<f64>,
    remaining_face: f64,
    bond: Vec<AssetSwapBondCash>,
}

/// Dated financing terms; the bond cash source is supplied at valuation so
/// shocks can change live coupons, break accrued and scheduled redemption.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedAssetSwap {
    side: AssetSwapSide,
    basis: AssetSwapBasis,
    income: AssetSwapIncome,
    upfront: Date,
    contractual_end: Date,
    end: Date,
    funding: AssetSwapFundingLeg,
}
/// Overnight coupons can have their own lagged payment calendar. The
/// financing principal still pays Following on the contractual break.
#[derive(Clone, Debug)]
pub struct OvernightAssetSwapTerms<'a> {
    pub index: Arc<RateIndex>,
    pub tenor: Period,
    pub accrual_clock: DayCounter,
    pub convention: OvernightConvention,
    pub payment: SwapPayment<'a>,
    pub side: AssetSwapSide,
    pub basis: AssetSwapBasis,
    pub income: AssetSwapIncome,
    pub break_date: Option<Date>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum AssetSwapFundingLeg {
    Ibor(Vec<IborCoupon>),
    Overnight(Vec<OvernightCoupon>),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AssetSwapInvoice<T: Real = f64> {
    /// Project nominal accrued at delivery; quoted clean is nominal per 100.
    NominalClean,
    /// Also project the nominal price points per real point at delivery.
    RealClean,
    /// Contractual conversion and signed nominal accrued on the original
    /// deal; subsequent curve shifts must not change its funding notional.
    Booked {
        nominal_per_quote: T,
        accrued_per_100: T,
    },
}
#[derive(Debug, Error, PartialEq)]
pub enum ProjectedAssetSwapError<E> {
    #[error(transparent)]
    Swap(#[from] DatedAssetSwapError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
    #[error("bond income projection failed: {0}")]
    Source(E),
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
mod claims;
mod funding;
mod net;
use ProjectedAssetSwapError::Source;
use claims::BondClaims;
use net::Amount;

fn funding_schedule(
    float_schedule: &Schedule,
    break_date: Option<Date>,
) -> Result<(Schedule, Date, Date, Date), DatedAssetSwapError> {
    let dates = float_schedule.dates();
    if dates.len() < 2
        || float_schedule.is_regular.len() != dates.len() - 1
        || dates.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(DatedAssetSwapError::InvalidTerms);
    }
    let up = dates[0];
    let last = dates[dates.len() - 1];
    let mat = break_date.unwrap_or(last);
    if mat <= up || mat > last {
        return Err(DatedAssetSwapError::InvalidTerms);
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
    Ok((schedule, up, mat, end))
}

impl ProjectedAssetSwap {
    pub fn from_schedule(
        float_schedule: &Schedule,
        t: AssetSwapTerms,
    ) -> Result<Self, DatedAssetSwapError> {
        if t.index.is_overnight() || t.coupon_convention.in_arrears {
            return Err(DatedAssetSwapError::InvalidTerms);
        }
        let (schedule, up, mat, end) = funding_schedule(float_schedule, t.break_date)?;
        let floating = resolve_ibor_leg(
            &schedule,
            t.float_tenor,
            &t.float_clock,
            SwapPayment {
                calendar: &schedule.calendar,
                convention: Bdc::Following,
                lag_business_days: 0,
            },
            t.index,
            t.coupon_convention,
        )
        .map_err(|e| match e {
            DatedIborError::Calendar(e) => DatedAssetSwapError::Dates(e),
            DatedIborError::Coupon(e) => DatedAssetSwapError::Coupon(e),
            DatedIborError::InvalidTerms => DatedAssetSwapError::InvalidTerms,
            DatedIborError::InvalidValue => DatedAssetSwapError::InvalidValue,
        })?;
        Ok(Self {
            side: t.side,
            basis: t.basis,
            income: t.income,
            upfront: up,
            contractual_end: mat,
            end,
            funding: AssetSwapFundingLeg::Ibor(floating),
        })
    }
    pub fn from_overnight_schedule(
        float_schedule: &Schedule,
        t: OvernightAssetSwapTerms<'_>,
    ) -> Result<Self, ProjectedAssetSwapError<Infallible>> {
        if !t.index.is_overnight() {
            return Err(DatedAssetSwapError::InvalidTerms.into());
        }
        let (schedule, upfront, contractual_end, end) =
            funding_schedule(float_schedule, t.break_date)?;
        let refs = schedule
            .floating_coupon_reference_periods(t.tenor, t.payment.convention)
            .map_err(DatedAssetSwapError::from)?;
        let coupons = schedule
            .dates()
            .windows(2)
            .zip(refs)
            .map(|(w, reference)| {
                let pay = t.payment.pay(w[1]).map_err(DatedAssetSwapError::from)?;
                Ok(OvernightCoupon::resolve_with_periods(
                    t.index.clone(),
                    w[0],
                    w[1],
                    pay,
                    t.accrual_clock.clone(),
                    t.convention,
                    Some(reference),
                    None,
                )?)
            })
            .collect::<Result<Vec<_>, ProjectedAssetSwapError<Infallible>>>()?;
        Ok(Self {
            side: t.side,
            basis: t.basis,
            income: t.income,
            upfront,
            contractual_end,
            end,
            funding: AssetSwapFundingLeg::Overnight(coupons),
        })
    }
    pub fn upfront_date(&self) -> Date {
        self.upfront
    }
    pub fn final_date(&self) -> Date {
        self.end
    }
    pub fn funding_leg(&self) -> &AssetSwapFundingLeg {
        &self.funding
    }

    /// Price with independently marked bond and funding markets at one as-of.
    /// Returned dirty price is always nominal per 100; fair clean price and
    /// its slope are in the *input* quote units. Coupon BPS excludes changes
    /// to accrued, financing and terminal principal.
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        S: BondIncomeSource<T>,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        source: &mut S,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        q: AssetSwapQuote<T>,
        invoice: AssetSwapInvoice<T>,
    ) -> Result<DatedAssetSwapValue<T>, ProjectedAssetSwapError<S::Error>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let invalid = DatedAssetSwapError::InvalidTerms;
            if source.valuation_date().is_some_and(|d| d != market.as_of)
                || !dates.valid(market.as_of, discount.reference_date())
            {
                return Err(invalid.into());
            }
            let claims = BondClaims::new(self, source.cash_dates())?;
            let face = source.outstanding_face(self.upfront).map_err(Source)?;
            let remaining = claims.remaining_face(self, source)?;
            let (scale, accrued) = match invoice {
                AssetSwapInvoice::Booked {
                    nominal_per_quote,
                    accrued_per_100,
                } => (nominal_per_quote, accrued_per_100),
                AssetSwapInvoice::NominalClean => (
                    T::one(),
                    source.accrued_per_100(self.upfront).map_err(Source)?,
                ),
                AssetSwapInvoice::RealClean => (
                    source
                        .nominal_per_real(self.upfront)
                        .map_err(Source)?
                        .ok_or(invalid)?,
                    source.accrued_per_100(self.upfront).map_err(Source)?,
                ),
            };
            let repay = match q.repayment {
                AssetSwapRepayment::Cash(c) => Amount::of(c),
                AssetSwapRepayment::RemainingFace => Amount::of(T::from_f64(remaining)),
                AssetSwapRepayment::LastScheduled if dates.entitled(self.end) => {
                    claims.redemption(source)?
                }
                AssetSwapRepayment::LastScheduled => Amount::zero(),
            };
            let cash = claims.mark(self, source, remaining, Some(dates))?;
            self.value(
                market,
                discount,
                discount_clock,
                dates,
                q,
                InvoiceMark {
                    face,
                    accrued,
                    scale,
                    repay,
                },
                cash.into_iter(),
            )
        })
    }
}

impl DatedAssetSwap {
    /// Fixed-bond convenience which resolves known cash once. A break is
    /// accrued on the contractual day and paid on the Following final date.
    pub fn resolve(
        mut bond: &DatedFixedBond,
        float_schedule: &Schedule,
        t: AssetSwapTerms,
    ) -> Result<Self, DatedAssetSwapError> {
        let swap = ProjectedAssetSwap::from_schedule(float_schedule, t)?;
        let claims = BondClaims::new(&swap, BondIncomeSource::<f64>::cash_dates(&bond))?;
        let face = (*bond).outstanding_face(swap.upfront)?;
        let accrued = (*bond).accrued_per_100(swap.upfront)?;
        let resolve = |e: ProjectedAssetSwapError<DatedFixedBondError>| match e {
            Source(e) => DatedAssetSwapError::Bond(e),
            ProjectedAssetSwapError::Swap(e) => e,
            ProjectedAssetSwapError::Overnight(_) => DatedAssetSwapError::InvalidTerms,
        };
        let remaining_face = claims
            .remaining_face::<f64, _>(&swap, &bond)
            .map_err(resolve)?;
        let scheduled_redemption = claims.redemption(&mut bond).map_err(resolve)?;
        let flows = claims
            .mark(&swap, &mut bond, remaining_face, None)
            .map_err(resolve)?;
        Ok(Self {
            swap,
            face,
            accrued,
            scheduled_redemption,
            remaining_face,
            bond: flows,
        })
    }
    pub fn upfront_date(&self) -> Date {
        self.swap.upfront
    }
    pub fn final_date(&self) -> Date {
        self.swap.end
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
        match &self.swap.funding {
            AssetSwapFundingLeg::Ibor(c) => c,
            AssetSwapFundingLeg::Overnight(_) => {
                unreachable!("fixed-bond convenience resolved IBOR")
            }
        }
    }
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        q: AssetSwapQuote<T>,
    ) -> Result<DatedAssetSwapValue<T>, DatedAssetSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let repay = match q.repayment {
                AssetSwapRepayment::Cash(x) => Amount::of(x),
                AssetSwapRepayment::LastScheduled => self.scheduled_redemption.lift(),
                AssetSwapRepayment::RemainingFace => Amount::of(T::from_f64(self.remaining_face)),
            };
            self.swap
                .value(
                    market,
                    discount,
                    discount_clock,
                    dates,
                    q,
                    InvoiceMark {
                        face: self.face,
                        accrued: T::from_f64(self.accrued),
                        scale: T::one(),
                        repay,
                    },
                    self.bond.iter().map(|p| AssetSwapBondCash {
                        payment_date: p.payment_date,
                        ex_coupon_date: p.ex_coupon_date,
                        amount: T::from_f64(p.amount),
                        coupon_bps: T::from_f64(p.coupon_bps),
                    }),
                )
                .map_err(|e: ProjectedAssetSwapError<Infallible>| match e {
                    ProjectedAssetSwapError::Swap(e) => e,
                    ProjectedAssetSwapError::Overnight(_) => DatedAssetSwapError::InvalidTerms,
                    Source(v) => match v {},
                })
        })
    }
}
#[derive(Copy, Clone)]
struct InvoiceMark<T: Real> {
    face: f64,
    accrued: T,
    scale: T,
    repay: Amount<T>,
}
impl ProjectedAssetSwap {
    #[allow(clippy::too_many_arguments)]
    fn value<T: Real, E, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        q: AssetSwapQuote<T>,
        mark: InvoiceMark<T>,
        cash: impl Iterator<Item = AssetSwapBondCash<T>> + Clone,
    ) -> Result<DatedAssetSwapValue<T>, ProjectedAssetSwapError<E>> {
        // Preserve fair price/rate identification even when currency per point
        // rounds to zero. A binary rescaling does not alter the marked deal.
        if mark.face > 0. && !(mark.face / 100.).is_normal() {
            let unit = f64::from_bits(511_u64 << 52); // 2^-512
            if ql_ad::TapeScope::probe(|| {
                mark.repay.times(T::from_f64(1. / unit)).finite()
                    && cash.clone().all(|p| {
                        (p.amount / unit).all_lanes_finite()
                            && (p.coupon_bps / unit).all_lanes_finite()
                    })
            }) {
                match ql_ad::TapeScope::rollback_on_err(|| {
                    let wide = InvoiceMark {
                        face: mark.face / unit,
                        repay: mark.repay.times(T::from_f64(1. / unit)),
                        ..mark
                    };
                    let scaled = cash.clone().map(|p| AssetSwapBondCash {
                        amount: p.amount / unit,
                        coupon_bps: p.coupon_bps / unit,
                        ..p
                    });
                    self.value_in_units(market, discount, discount_clock, dates, q, wide, scaled)
                }) {
                    Ok(mut v) => {
                        v.npv = v.npv * unit;
                        v.bond_leg_npv = v.bond_leg_npv * unit;
                        v.floating_leg_npv = v.floating_leg_npv * unit;
                        v.bond_leg_bps = v.bond_leg_bps * unit;
                        v.floating_leg_bps = v.floating_leg_bps * unit;
                        v.clean_price_slope = v.clean_price_slope * unit;
                        v.float_notional = v.float_notional * unit;
                        if let AssetSwapFair::Value(x) = v.fair_final_cash {
                            v.fair_final_cash = AssetSwapFair::Value(x * unit);
                        }
                        if v.float_notional.val() <= 0. {
                            return Err(DatedAssetSwapError::InvalidValue.into());
                        }
                        return Ok(v);
                    }
                    Err(ProjectedAssetSwapError::Swap(DatedAssetSwapError::InvalidValue)) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        self.value_in_units(market, discount, discount_clock, dates, q, mark, cash)
    }
    #[allow(clippy::too_many_arguments)]
    fn value_in_units<
        T: Real,
        E,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        q: AssetSwapQuote<T>,
        mark: InvoiceMark<T>,
        cash: impl Iterator<Item = AssetSwapBondCash<T>>,
    ) -> Result<DatedAssetSwapValue<T>, ProjectedAssetSwapError<E>> {
        use DatedAssetSwapError::{InvalidTerms, InvalidValue};
        let InvoiceMark {
            face,
            accrued,
            scale,
            repay,
        } = mark;
        let of = Amount::of;
        let dirty_mark = of(q.clean_price).times(scale) + of(accrued);
        let dirty = dirty_mark.value();
        if !dates.valid(market.as_of, discount.reference_date())
            || ![
                q.clean_price,
                q.gearing,
                q.spread,
                repay.value(),
                dirty,
                accrued,
                scale,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            || dirty.val() <= 0.
            || !face.is_finite()
            || face <= 0.
            || scale.val() <= 0.
            || (repay.value().val() < 0.
                && !matches!(q.repayment, AssetSwapRepayment::LastScheduled))
        {
            return Err(InvalidTerms.into());
        }
        let par = self.basis == AssetSwapBasis::Par;
        let sign = if self.side == AssetSwapSide::PayBond {
            1.
        } else {
            -1.
        };
        let per_100 = Amount::of(face).over(100.).lift();
        let face = of(T::from_f64(face));
        let notional = if par {
            face
        } else if dirty.val() == 100. {
            // A par invoice has exactly the contractual principal. Keep
            // sub-ulp accrued income and active price differences separately.
            face + (dirty_mark - of(T::from_f64(100.))) * per_100
        } else {
            dirty_mark * per_100
        };
        if !notional.finite() || notional.value().val() <= 0. {
            return Err(InvalidValue.into());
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
        let mut bond = Amount::zero();
        let mut bps = Amount::zero();
        for p in cash.filter(|p| dates.entitled_coupon(p.payment_date, p.ex_coupon_date)) {
            let d = df(p.payment_date)?;
            bond = bond + of(p.amount).times(d);
            bps = bps + of(p.coupon_bps).times(d);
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
        let funding = self
            .funding
            .project(market, dates, q.gearing, q.spread, &mut df)?;
        let coupon_cash = funding.coupon_cash(notional, q.spread);
        let dirty_slope = if par {
            per_100.times(up)
        } else {
            per_100.times(end) + funding.coupon_cash(per_100, q.spread)
        };
        let clean_slope = dirty_slope.times(scale);
        let upfront = if par && dates.entitled(self.upfront) {
            (dirty_mark - of(T::from_f64(100.))) * per_100.times(up)
        } else {
            Amount::zero()
        };
        let gross_bond = bond + repay.times(end);
        let gross_float = notional.times(end) + coupon_cash + upfront;
        let net_capital = (notional - repay).times(end) + upfront;
        let coupon_target = bond - net_capital;
        let net = coupon_cash - coupon_target;
        let (npv, bond_leg_npv, floating_leg_npv) = (
            net.value() * sign,
            gross_bond.value() * (-sign),
            gross_float.value() * sign,
        );
        let (clean_price_slope, repayment_slope) = (clean_slope.value() * sign, end * (-sign));
        let bond_leg_bps = bps.value() * (-sign);
        let floating_leg_bps = funding.bps(notional).value() * sign;
        // Solve each affine parameter from its own intercept. Subtracting
        // NPV/slope from the trial quote can erase the entire fair value.
        let price_intercept = if par {
            gross_bond + face * (of(up) - of(end)) - coupon_cash
        } else {
            gross_bond
        };
        let fair_clean_price = (price_intercept - dirty_slope.times(accrued))
            .root(clean_slope, |p| p.mul_add(scale.val(), accrued.val()) > 0.);
        if ![
            npv,
            bond_leg_npv,
            floating_leg_npv,
            bond_leg_bps,
            floating_leg_bps,
            clean_price_slope,
            repayment_slope,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(InvalidValue.into());
        }
        Ok(DatedAssetSwapValue {
            npv,
            bond_leg_npv,
            floating_leg_npv,
            bond_leg_bps,
            floating_leg_bps,
            dirty_price: dirty,
            float_notional: notional.value(),
            clean_price_slope,
            repayment_slope,
            fair_spread: funding.fair_spread(notional, coupon_target),
            fair_clean_price,
            fair_final_cash: (gross_float - bond).root(of(end), |p| p >= 0.),
        })
    }
}
fn times_face<T: Real>(points: T, face: f64) -> T {
    if (face / 100.).is_normal() {
        points * (face / 100.)
    } else {
        (points / 100.) * face
    }
}
