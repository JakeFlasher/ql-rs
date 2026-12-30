//! Pure embedded option extraction (`StrippedCappedFlooredCouponLeg`) on dated IBOR and CMS
//! coupons (`ql/experimental/coupons/strippedcapflooredcoupon.{hpp,cpp}`) and multi-period
//! single/double sticky & ratchet floating coupon schedules (`DoubleStickyRatchetPayoff`,
//! `DatedStickyRatchetLeg`, `ql/instruments/stickyratchet.{hpp,cpp}`).

use crate::dated_capfloor::coupon_gap;
use crate::dated_hw_swaption::{LinearWeights, expectation};
use crate::gaussian1d_capfloor::{bond_loading, payment_shift};
use crate::{
    CmsError, CmsLinearTsr, CmsPayoff, DatedCapFloor, DatedCapFloorError, DatedCapFloorStrike,
    DatedCapFloorlet, DatedCmsCoupon, DatedGsrError, DatedGsrModel, DatedSwapIndexMarket,
    Gaussian1dCapFloorEngine, Gaussian1dCapFloorError, Gaussian1dRateModel, HwSwaptionGrid,
    OptionletError, OptionletModel, SwaptionVolQuery, SwaptionVolQuote,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndexError, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{IborCoupon, IborCouponError, IborTiming, IndexMarket};
use ql_math::{
    PhiloxRng,
    sample_moments::{AntitheticMean, AntitheticStats, OrderedRiskSum, OrderedSum},
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StrippedStickyError {
    #[error("invalid stripped coupon or sticky/ratchet payoff parameters")]
    InvalidTerms,
    #[error("invalid valuation, settlement, fixing, or payment dates")]
    InvalidDates,
    #[error("invalid Monte Carlo path count, LSMC basis, tree grid or GSR transition")]
    InvalidSimulation,
    #[error("non-finite coupon rate, option cashflow, or leg NPV")]
    Numerical,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    CapFloor(#[from] DatedCapFloorError),
    #[error(transparent)]
    Gaussian1d(#[from] Gaussian1dCapFloorError),
    #[error(transparent)]
    Cms(#[from] CmsError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
}

// =============================================================================
// 1. StrippedCappedFlooredCouponLeg (Dated IBOR & CMS)
// =============================================================================

/// Sign convention for [`StrippedCappedFlooredCouponLeg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StrippedOptionSign {
    /// Matches `QuantLib::StrippedCappedFlooredCoupon::performCalculations()`:
    /// - Capped-only coupon: `+caplet`,
    /// - Floored-only coupon: `+floorlet`,
    /// - Collared coupon: `floorlet - caplet`,
    /// - Plain un-capped/un-floored coupon: passes through `naked_coupon`.
    #[default]
    QuantLib,
    /// Exact additive difference `naked_coupon - capped_floored_coupon = +caplet - floorlet`
    /// (`capped_floored_npv + stripped_npv == naked_npv` for all caps, floors, and collars).
    NakedMinusCappedFloored,
    /// Investor's embedded option position `capped_floored_coupon - naked_coupon = +floorlet - caplet`
    /// (`naked_npv + stripped_npv == capped_floored_npv`).
    CappedFlooredMinusNaked,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrippedCappedFlooredIborItem<T: Real = f64> {
    pub coupon: IborCoupon,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    /// `None` represents an un-capped, un-floored floating coupon in a mixed leg.
    pub bounds: Option<DatedCapFloorStrike<T>>,
    pub timing: Option<IborTiming<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrippedCouponRowValue<T: Real = f64> {
    pub naked_npv: T,
    pub capped_floored_npv: T,
    pub caplet_npv: T,
    pub floorlet_npv: T,
    pub stripped_rate: Option<T>,
    pub stripped_npv: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrippedCappedFlooredLegValue<T: Real = f64> {
    pub naked_leg_npv: T,
    pub capped_floored_leg_npv: T,
    pub stripped_npv: T,
    pub coupons: Vec<StrippedCouponRowValue<T>>,
}

/// Leg of capped/floored dated IBOR or CMS coupons that extracts the pure embedded option
/// cashflows (`QuantLib::StrippedCappedFlooredCouponLeg`), generic over `T: Real`.
#[derive(Clone, Debug)]
pub enum StrippedCappedFlooredCouponLeg<T: Real = f64> {
    Ibor {
        items: Vec<StrippedCappedFlooredIborItem<T>>,
        sign: StrippedOptionSign,
    },
    Cms {
        coupons: Vec<DatedCmsCoupon<T>>,
        sign: StrippedOptionSign,
    },
}

impl<T: Real> StrippedCappedFlooredLegValue<T> {
    fn from_coupons(coupons: Vec<StrippedCouponRowValue<T>>) -> Result<Self, StrippedStickyError> {
        let mut totals = [
            OrderedRiskSum::default(),
            OrderedRiskSum::default(),
            OrderedRiskSum::default(),
        ];
        for row in &coupons {
            totals[0].add(row.naked_npv);
            totals[1].add(row.capped_floored_npv);
            totals[2].add(row.stripped_npv);
        }
        let values = totals.map(|s| s.value());
        if !values.iter().all(Real::all_lanes_finite) {
            return Err(StrippedStickyError::Numerical);
        }
        let [naked_leg_npv, capped_floored_leg_npv, stripped_npv] = values;
        Ok(Self {
            naked_leg_npv,
            capped_floored_leg_npv,
            stripped_npv,
            coupons,
        })
    }

    fn expired(count: usize) -> Self {
        Self {
            naked_leg_npv: T::zero(),
            capped_floored_leg_npv: T::zero(),
            stripped_npv: T::zero(),
            coupons: vec![StrippedCouponRowValue::expired(); count],
        }
    }
}

impl<T: Real> StrippedCouponRowValue<T> {
    fn expired() -> Self {
        Self {
            naked_npv: T::zero(),
            capped_floored_npv: T::zero(),
            caplet_npv: T::zero(),
            floorlet_npv: T::zero(),
            stripped_rate: None,
            stripped_npv: T::zero(),
        }
    }
}

impl<T: Real> StrippedCappedFlooredIborItem<T> {
    fn entitled(&self, dates: SwapValuationDates) -> bool {
        dates.entitled_coupon(self.coupon.payment_date(), self.coupon.ex_coupon_date())
    }

    fn option(
        &self,
        strikes: DatedCapFloorStrike<T>,
    ) -> Result<DatedCapFloor<T>, DatedCapFloorError> {
        DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon: self.coupon.clone(),
            notional: self.notional,
            gearing: self.gearing,
            spread: self.spread,
            strikes,
            timing: self.timing,
        }])
    }
}

fn stripped_options<T: Real>(
    bounds: Option<DatedCapFloorStrike<T>>,
    mut price: impl FnMut(T, bool) -> Result<T, StrippedStickyError>,
) -> Result<(T, T), StrippedStickyError> {
    use DatedCapFloorStrike::{Cap, Collar, Floor};
    Ok(match bounds {
        None => (T::zero(), T::zero()),
        Some(Cap(k)) => (price(k, true)?, T::zero()),
        Some(Floor(k)) => (T::zero(), price(k, false)?),
        Some(Collar { cap, floor }) => (price(cap, true)?, price(floor, false)?),
    })
}

fn single_strike<T: Real>(k: T, is_cap: bool) -> DatedCapFloorStrike<T> {
    if is_cap {
        DatedCapFloorStrike::Cap(k)
    } else {
        DatedCapFloorStrike::Floor(k)
    }
}

impl<T: Real> StrippedCappedFlooredCouponLeg<T> {
    pub fn from_ibor(
        items: Vec<StrippedCappedFlooredIborItem<T>>,
        sign: StrippedOptionSign,
    ) -> Result<Self, StrippedStickyError> {
        Self::validate_ibor(&items)?;
        Ok(Self::Ibor { items, sign })
    }

    fn validate_ibor(
        items: &[StrippedCappedFlooredIborItem<T>],
    ) -> Result<(), StrippedStickyError> {
        if items.is_empty() {
            return Err(StrippedStickyError::InvalidTerms);
        }
        for row in items {
            if row.coupon.index() != items[0].coupon.index()
                || !row.notional.is_finite()
                || row.notional <= 0.0
                || !row.gearing.all_lanes_finite()
                || row.gearing.val() == 0.0
                || !row.spread.all_lanes_finite()
                || row.bounds.is_some_and(|b| !b.valid_bound())
            {
                return Err(StrippedStickyError::InvalidTerms);
            }
        }
        Ok(())
    }

    pub fn from_cap_floor(
        cap_floor: &DatedCapFloor<T>,
        sign: StrippedOptionSign,
    ) -> Result<Self, StrippedStickyError> {
        let items = cap_floor
            .optionlets()
            .iter()
            .map(|let_row| StrippedCappedFlooredIborItem {
                coupon: let_row.coupon.clone(),
                notional: let_row.notional,
                gearing: let_row.gearing,
                spread: let_row.spread,
                bounds: Some(let_row.strikes),
                timing: let_row.timing,
            })
            .collect();
        Self::from_ibor(items, sign)
    }

    pub fn from_cms(
        coupons: Vec<DatedCmsCoupon<T>>,
        sign: StrippedOptionSign,
    ) -> Result<Self, StrippedStickyError> {
        if coupons.is_empty() {
            return Err(StrippedStickyError::InvalidTerms);
        }
        Ok(Self::Cms { coupons, sign })
    }

    pub fn with_sign(mut self, new_sign: StrippedOptionSign) -> Self {
        match &mut self {
            Self::Ibor { sign, .. } | Self::Cms { sign, .. } => *sign = new_sign,
        }
        self
    }

    /// Price an IBOR `StrippedCappedFlooredCouponLeg` under Black / Bachelier optionlet volatility.
    #[allow(clippy::too_many_arguments)]
    pub fn price_ibor_optionlet<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        mut vol: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<StrippedCappedFlooredLegValue<T>, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let Self::Ibor { items, sign } = self else {
                return Err(StrippedStickyError::InvalidTerms);
            };
            Self::validate_ibor(items)?;
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(StrippedStickyError::InvalidDates);
            }
            if !items.iter().any(|item| item.entitled(dates)) {
                return Ok(StrippedCappedFlooredLegValue::expired(items.len()));
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut out = Vec::with_capacity(items.len());

            for item in items {
                let c = &item.coupon;
                if !item.entitled(dates) {
                    out.push(StrippedCouponRowValue::expired());
                    continue;
                }
                let df = disc.at(c.payment_date())?;
                let val_plain = c.value_with_timing(
                    market,
                    item.notional,
                    item.gearing,
                    item.spread,
                    item.timing,
                )?;
                let naked_npv = val_plain.amount * df;
                let denom = df * (item.notional * c.accrual_fraction());

                let row = assemble_stripped_row(
                    naked_npv,
                    denom,
                    item.bounds,
                    *sign,
                    |k| {
                        Some(
                            coupon_gap(item.gearing, val_plain.adjusted_fixing, item.spread, k)
                                * denom,
                        )
                    },
                    |k, cap| {
                        Ok(item
                            .option(single_strike(k, cap))?
                            .price(
                                market,
                                discount,
                                discount_clock,
                                dates,
                                model,
                                vol_reference,
                                vol_clock,
                                &mut vol,
                            )?
                            .npv)
                    },
                )?;
                out.push(row);
            }
            StrippedCappedFlooredLegValue::from_coupons(out)
        })
    }

    /// Price an IBOR `StrippedCappedFlooredCouponLeg` under a 1-factor Gaussian short-rate model
    /// (`DatedGsrModel` or `DatedMarkovFunctional`) via [`Gaussian1dCapFloorEngine`].
    pub fn price_ibor_gaussian1d<
        M: Gaussian1dRateModel<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        engine: &Gaussian1dCapFloorEngine,
        model: &M,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<StrippedCappedFlooredLegValue<T>, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let Self::Ibor { items, sign } = self else {
                return Err(StrippedStickyError::InvalidTerms);
            };
            Self::validate_ibor(items)?;
            let origin = model.reference_date();
            if discount.reference_date() != origin || !dates.valid(market.as_of, origin) {
                return Err(StrippedStickyError::InvalidDates);
            }
            if !items.iter().any(|item| item.entitled(dates)) {
                return Ok(StrippedCappedFlooredLegValue::expired(items.len()));
            }
            let grid = engine.rule.prepare::<T>()?;
            let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let num0 = model.numeraire_on_curve(discount, discount_clock, origin, T::zero())?;

            let mut out = Vec::with_capacity(items.len());

            for item in items {
                let c = &item.coupon;
                if !item.entitled(dates) {
                    out.push(StrippedCouponRowValue::expired());
                    continue;
                }
                let df = disc_npv.at(c.payment_date())?;
                let denom = df * (item.notional * c.accrual_fraction());
                // GSR has an exact payment-measure expectation. Other
                // models use the same grid as their embedded options.
                let fixing = c.fixing_date();
                let projection = if fixing <= market.as_of || fixing <= origin {
                    let vp = c.value_with_timing(market, 1., T::one(), T::zero(), item.timing)?;
                    Some((vp.adjusted_fixing, T::zero()))
                } else if let Some(gsr) = model.as_gsr() {
                    let f = c
                        .value_with_timing(market, 1., T::one(), T::zero(), item.timing)?
                        .fixing;
                    Some((f, payment_shift(gsr, c, f)?))
                } else {
                    None
                };
                let gap = |f, shift, k| {
                    item.gearing
                        .mul_add(shift, coupon_gap(item.gearing, f, item.spread, k))
                        * denom
                };
                let naked_npv = if let Some((f, shift)) = projection {
                    gap(f, shift, T::zero())
                } else {
                    let pv_origin = grid.integrate(
                        model,
                        market,
                        (discount, discount_clock),
                        c,
                        None,
                        |fwd, df| {
                            (item.gearing * fwd + item.spread)
                                * (item.notional * c.accrual_fraction())
                                * df
                        },
                    )? * num0;
                    pv_origin * npv_scale
                };

                let row = assemble_stripped_row(
                    naked_npv,
                    denom,
                    item.bounds,
                    *sign,
                    |k| {
                        Some(match projection {
                            Some((f, shift)) => gap(f, shift, k),
                            None => (-k).mul_add(denom, naked_npv),
                        })
                    },
                    |k, cap| {
                        let cf = item.option(single_strike(k, cap))?;
                        Ok(engine
                            .price(&cf, model, market, discount, discount_clock, dates)?
                            .npv)
                    },
                )?;
                out.push(row);
            }
            StrippedCappedFlooredLegValue::from_coupons(out)
        })
    }

    /// Price a CMS `StrippedCappedFlooredCouponLeg` under [`CmsLinearTsr`] replication.
    pub fn price_cms_linear_tsr<D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        cfg: CmsLinearTsr<'_, T>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<StrippedCappedFlooredLegValue<T>, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let Self::Cms { coupons, sign } = self else {
                return Err(StrippedStickyError::InvalidTerms);
            };
            if coupons.is_empty() {
                return Err(StrippedStickyError::InvalidTerms);
            }
            if !dates.valid(market.ibor.as_of, discount.reference_date()) {
                return Err(StrippedStickyError::InvalidDates);
            }
            if !coupons
                .iter()
                .any(|c| dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()))
            {
                return Ok(StrippedCappedFlooredLegValue::expired(coupons.len()));
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut out = Vec::with_capacity(coupons.len());

            for c in coupons {
                if !dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                    out.push(StrippedCouponRowValue::expired());
                    continue;
                }
                let df = disc.at(c.payment_date())?;
                let denom = df * (c.notional() * c.accrual_fraction());
                let (plain, weight) =
                    c.with_payoff(CmsPayoff::Plain)
                        .cash_and_weight(market, cfg, &mut lookup)?;
                let bounds = weight.map(|w| w.bounds);
                let fixing = plain.adjusted_fixing.unwrap_or_else(T::zero);
                let bounds_opt = match c.payoff() {
                    CmsPayoff::Plain => None,
                    CmsPayoff::Covered(st) | CmsPayoff::Naked(st) => Some(st),
                };
                let row = assemble_stripped_row(
                    plain.amount * df,
                    denom,
                    bounds_opt,
                    *sign,
                    |k| {
                        (bounds.is_none() || c.inside_parity_bounds(k, bounds))
                            .then(|| coupon_gap(c.gearing(), fixing, c.spread(), k) * denom)
                    },
                    |k, cap| {
                        Ok(c.with_payoff(CmsPayoff::Naked(single_strike(k, cap)))
                            .cash(market, cfg, &mut lookup)?
                            .amount
                            * df)
                    },
                )?;
                out.push(row);
            }
            StrippedCappedFlooredLegValue::from_coupons(out)
        })
    }
}

// Price each strike once. Use the complementary option for a binding
// bound when the model gives cap−floor = naked−strike PV.
fn assemble_stripped_row<T: Real>(
    naked_npv: T,
    denom: T,
    bounds: Option<DatedCapFloorStrike<T>>,
    sign: StrippedOptionSign,
    gap: impl Fn(T) -> Option<T>,
    mut price: impl FnMut(T, bool) -> Result<T, StrippedStickyError>,
) -> Result<StrippedCouponRowValue<T>, StrippedStickyError> {
    let mut base = naked_npv;
    let mut correction = T::zero();
    let mut binding_gap = T::zero();
    let common = bounds
        .and_then(DatedCapFloorStrike::common_strike)
        .is_some();
    let (caplet_npv, floorlet_npv) = stripped_options(bounds, |k, cap| {
        let intrinsic = gap(k).map(|d| if cap { d } else { -d });
        // Use the same option side when common bounds meet at the kink.
        let binding = intrinsic.filter(|v| v.val() > 0. || common && !cap && v.val() == 0.);
        let value = price(k, cap != binding.is_some())?;
        correction += if cap { -value } else { value };
        if let Some(itm) = binding {
            base = k * denom;
            binding_gap = if cap { itm } else { -itm };
            Ok(itm + value)
        } else {
            Ok(value)
        }
    })?;
    let capped_floored_npv = base + correction;
    // For a common strike the two time values can dwarf the net cash.
    // Difference them first, retaining both independent quote sensitivities.
    let net = if matches!(bounds, Some(DatedCapFloorStrike::Collar { cap, floor }) if cap.val() == floor.val())
    {
        binding_gap - correction
    } else {
        caplet_npv - floorlet_npv
    };
    let stripped_npv = match (sign, bounds) {
        (StrippedOptionSign::QuantLib, None) => naked_npv,
        (StrippedOptionSign::QuantLib, Some(DatedCapFloorStrike::Cap(_))) => caplet_npv,
        (StrippedOptionSign::QuantLib, Some(DatedCapFloorStrike::Floor(_))) => floorlet_npv,
        (StrippedOptionSign::NakedMinusCappedFloored, _) => net,
        (StrippedOptionSign::QuantLib, Some(DatedCapFloorStrike::Collar { .. }))
        | (StrippedOptionSign::CappedFlooredMinusNaked, _) => -net,
    };
    let stripped_rate = if denom.val().abs() > 0.0 {
        Some(stripped_npv / denom)
    } else {
        None
    };
    if stripped_rate.is_some_and(|x| !x.all_lanes_finite())
        || ![
            naked_npv,
            capped_floored_npv,
            caplet_npv,
            floorlet_npv,
            stripped_npv,
        ]
        .iter()
        .all(Real::all_lanes_finite)
    {
        return Err(StrippedStickyError::Numerical);
    }
    Ok(StrippedCouponRowValue {
        naked_npv,
        capped_floored_npv,
        caplet_npv,
        floorlet_npv,
        stripped_rate,
        stripped_npv,
    })
}

// =============================================================================
// 2. DoubleStickyRatchetPayoff & DatedStickyRatchetLeg
// =============================================================================

/// Exact single/double nested sticky or ratchet coupon payoff (`QuantLib::DoubleStickyRatchetPayoff`).
///
/// For index fixing `forward` and reference coupon anchors `(initial_value_1, initial_value_2)`:
/// $$\text{swaplet} = g_3 \cdot \text{forward} + s_3, \quad K_1 = g_1 I_1 + s_1, \quad K_2 = g_2 I_2 + s_2,$$
/// $$K_3 = \tau_1 \tau_2 \max\bigl(\tau_2 (\text{swaplet} - K_2), 0\bigr),$$
/// $$\text{rate} = \text{swaplet} - \tau_1 \max\bigl(\tau_1 (\text{swaplet} - K_1), K_3\bigr),$$
/// where $\tau_1, \tau_2 \in \{-1, 0, +1\}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleStickyRatchetPayoff<T: Real = f64> {
    pub type1: i8,
    pub type2: i8,
    pub gearing1: T,
    pub gearing2: T,
    pub gearing3: T,
    pub spread1: T,
    pub spread2: T,
    pub spread3: T,
}

impl<T: Real> DoubleStickyRatchetPayoff<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        type1: i8,
        type2: i8,
        gearing1: T,
        gearing2: T,
        gearing3: T,
        spread1: T,
        spread2: T,
        spread3: T,
    ) -> Result<Self, StrippedStickyError> {
        let result = Self {
            type1,
            type2,
            gearing1,
            gearing2,
            gearing3,
            spread1,
            spread2,
            spread3,
        };
        if !result.valid() {
            return Err(StrippedStickyError::InvalidTerms);
        }
        Ok(result)
    }

    fn valid(&self) -> bool {
        matches!(self.type1, -1..=1)
            && matches!(self.type2, -1..=1)
            && [
                self.gearing1,
                self.gearing2,
                self.gearing3,
                self.spread1,
                self.spread2,
                self.spread3,
            ]
            .iter()
            .all(Real::all_lanes_finite)
    }

    /// Single `RatchetPayoff`: $\max(g_2 F + s_2,\; g_1 I_1 + s_1)$.
    pub fn ratchet(
        gearing1: T,
        gearing2: T,
        spread1: T,
        spread2: T,
    ) -> Result<Self, StrippedStickyError> {
        Self::new(
            -1,
            0,
            gearing1,
            T::zero(),
            gearing2,
            spread1,
            T::zero(),
            spread2,
        )
    }

    /// Single `StickyPayoff`: $\min(g_2 F + s_2,\; g_1 I_1 + s_1)$.
    pub fn sticky(
        gearing1: T,
        gearing2: T,
        spread1: T,
        spread2: T,
    ) -> Result<Self, StrippedStickyError> {
        Self::new(
            1,
            0,
            gearing1,
            T::zero(),
            gearing2,
            spread1,
            T::zero(),
            spread2,
        )
    }

    /// Double `RatchetMaxPayoff` ($\tau_1 = -1, \tau_2 = -1$).
    pub fn ratchet_max(
        gearing1: T,
        gearing2: T,
        gearing3: T,
        spread1: T,
        spread2: T,
        spread3: T,
    ) -> Result<Self, StrippedStickyError> {
        Self::new(
            -1, -1, gearing1, gearing2, gearing3, spread1, spread2, spread3,
        )
    }

    /// Double `RatchetMinPayoff` ($\tau_1 = -1, \tau_2 = +1$).
    pub fn ratchet_min(
        gearing1: T,
        gearing2: T,
        gearing3: T,
        spread1: T,
        spread2: T,
        spread3: T,
    ) -> Result<Self, StrippedStickyError> {
        Self::new(
            -1, 1, gearing1, gearing2, gearing3, spread1, spread2, spread3,
        )
    }

    /// Double `StickyMaxPayoff` ($\tau_1 = +1, \tau_2 = -1$).
    pub fn sticky_max(
        gearing1: T,
        gearing2: T,
        gearing3: T,
        spread1: T,
        spread2: T,
        spread3: T,
    ) -> Result<Self, StrippedStickyError> {
        Self::new(
            1, -1, gearing1, gearing2, gearing3, spread1, spread2, spread3,
        )
    }

    /// Double `StickyMinPayoff` ($\tau_1 = +1, \tau_2 = +1$).
    pub fn sticky_min(
        gearing1: T,
        gearing2: T,
        gearing3: T,
        spread1: T,
        spread2: T,
        spread3: T,
    ) -> Result<Self, StrippedStickyError> {
        Self::new(
            1, 1, gearing1, gearing2, gearing3, spread1, spread2, spread3,
        )
    }

    /// Coupon rate before multiplying by `accrual_factor`.
    #[inline]
    pub fn coupon_rate(&self, forward: T, initial_value_1: T, initial_value_2: T) -> T {
        let swaplet = self.gearing3.mul_add(forward, self.spread3);
        if self.type1 == 0 {
            return swaplet;
        }
        // Apply the inner bound first. At equality the original maximum
        // selects the corresponding strike, including its derivative.
        let bound = |kind: i8, strike: T, value: T| match kind {
            1 => strike.min_val(value),
            -1 => strike.max_val(value),
            _ => value,
        };
        let first = self.gearing1.mul_add(initial_value_1, self.spread1);
        let second = self.gearing2.mul_add(initial_value_2, self.spread2);
        bound(self.type1, first, bound(self.type2, second, swaplet))
    }

    /// Exact `QuantLib::DoubleStickyRatchetPayoff::operator()(forward)` (`accrual_factor * coupon_rate`).
    #[inline]
    pub fn evaluate(
        &self,
        forward: T,
        initial_value_1: T,
        initial_value_2: T,
        accrual_factor: f64,
    ) -> T {
        self.coupon_rate(forward, initial_value_1, initial_value_2) * accrual_factor
    }
}

/// Evolution rule for the second reference state $I_{2, k}$ across a multi-period schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StickyRatchetSecondState<T: Real = f64> {
    /// $I_{2, k} = I_{1, k} = R_{k-1}$ (e.g. sticky-ratchet corridor $[g_1 R_{k-1} + s_1,\; g_2 R_{k-1} + s_2]$).
    SameAsFirst,
    /// Two-period lag $I_{2, k} = R_{k-2}$ initialized at `initial_2`.
    TwoPeriodLag(T),
    /// Constant global cap/floor anchor $I_{2, k} \equiv \text{constant}$.
    Constant(T),
}

/// Initial reference coupon specification before the first scheduled sticky/ratchet period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StickyRatchetInitialReset<T: Real = f64> {
    /// Explicit initial coupon rate $R_{-1}$.
    Rate(T),
    /// Historical index fixing on `Date`, transformed via `gearing * fixing + spread`.
    HistoricalFixing {
        fixing_date: Date,
        gearing: T,
        spread: T,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedStickyRatchetPeriod<T: Real = f64> {
    pub coupon: IborCoupon,
    pub notional: f64,
    pub payoff: DoubleStickyRatchetPayoff<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StickyRatchetCouponValue<T: Real = f64> {
    pub forward: T,
    pub coupon_rate: T,
    pub amount: T,
    pub npv: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedStickyRatchetValue<T: Real = f64> {
    pub npv: T,
    pub coupons: Vec<StickyRatchetCouponValue<T>>,
}

/// Multi-period path-dependent single/double sticky & ratchet floating coupon leg,
/// supporting deterministic forward-curve intrinsic valuation, 1F `DatedGsrModel`
/// antithetic Monte Carlo, LSMC Bermudan callable valuation, and 2D `(state, coupon_rate)`
/// lattice rollback. The stochastic engines use the right limit for active
/// zero volatility over a single segment. A singular transition involving
/// multiple active zero-volatility segments returns
/// [`StrippedStickyError::InvalidSimulation`].
#[derive(Clone, Debug)]
pub struct DatedStickyRatchetLeg<T: Real = f64> {
    periods: Vec<DatedStickyRatchetPeriod<T>>,
    initial_reset: StickyRatchetInitialReset<T>,
    second_state: StickyRatchetSecondState<T>,
}

impl<T: Real> DatedStickyRatchetPeriod<T> {
    fn entitled(&self, dates: SwapValuationDates) -> bool {
        dates.entitled_coupon(self.coupon.payment_date(), self.coupon.ex_coupon_date())
    }

    fn payment(&self, rate: T, df: T) -> T {
        let tau = self.coupon.accrual_fraction();
        let scale = self.notional * tau;
        if scale.is_normal() && (df.val() * scale).is_normal() {
            rate * (df * scale)
        } else {
            T::sum_products(&[(
                ql_ad::ScaledJetCoeff::from_f64(self.notional) * tau,
                [rate, df],
            )])
        }
    }
}

fn path_shocks(rng: PhiloxRng, path: usize, n: usize) -> impl Iterator<Item = f64> {
    (0..)
        .flat_map(move |block| rng.normal4(path as u64, block))
        .take(n)
}

struct RatchetSimulation<'a, T: Real> {
    initial: (T, T),
    det_npv: T,
    live: &'a [DatedStickyRatchetPeriod<T>],
    steps: Vec<RatchetStep<T>>,
}

impl<T: Real> RatchetSimulation<'_, T> {
    fn fixed_resets(&self) -> bool {
        let zero = |x: T| x.val() == 0. && !x.has_nonzero_derivative_lanes();
        self.live
            .iter()
            .zip(&self.steps)
            .all(|(p, step)| zero(p.payoff.gearing3) || zero(step.loading))
    }
}

// One affine log-deposit and two payment factors per fixing, shared by
// every draw and lattice state. Each factor is in reporting-date units.
struct RatchetStep<T> {
    rho: T,
    sd: T,
    log_growth: T,
    drift: T,
    loading: T,
    tau: f64,
    payment: (T, T),
    fee: (T, T),
}
impl<T: Real> RatchetStep<T> {
    fn forward(&self, z: T) -> Result<T, StrippedStickyError> {
        let f = (self.log_growth + self.loading * z + self.drift).exp_m1() / self.tau;
        f.all_lanes_finite()
            .then_some(f)
            .ok_or(StrippedStickyError::Numerical)
    }
    fn value((pv, load): (T, T), z: T) -> T {
        pv * (load * (z - load * 0.5)).exp()
    }
    fn deflator(&self, z: T) -> T {
        Self::value(self.payment, z)
    }
}

impl<T: Real> DatedStickyRatchetLeg<T> {
    pub fn new(
        periods: Vec<DatedStickyRatchetPeriod<T>>,
        initial_reset: StickyRatchetInitialReset<T>,
        second_state: StickyRatchetSecondState<T>,
    ) -> Result<Self, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if periods.is_empty() {
                return Err(StrippedStickyError::InvalidTerms);
            }
            for (k, p) in periods.iter().enumerate() {
                if !p.notional.is_finite()
                    || p.notional <= 0.0
                    || p.coupon.index() != periods[0].coupon.index()
                    || !p.payoff.valid()
                {
                    return Err(StrippedStickyError::InvalidTerms);
                }
                if k > 0 && p.coupon.fixing_date() <= periods[k - 1].coupon.fixing_date() {
                    return Err(StrippedStickyError::InvalidDates);
                }
            }
            match initial_reset {
                StickyRatchetInitialReset::Rate(r) => {
                    if !r.all_lanes_finite() {
                        return Err(StrippedStickyError::InvalidTerms);
                    }
                }
                StickyRatchetInitialReset::HistoricalFixing {
                    gearing, spread, ..
                } => {
                    if !gearing.all_lanes_finite() || !spread.all_lanes_finite() {
                        return Err(StrippedStickyError::InvalidTerms);
                    }
                }
            }
            match second_state {
                StickyRatchetSecondState::SameAsFirst => {}
                StickyRatchetSecondState::TwoPeriodLag(v)
                | StickyRatchetSecondState::Constant(v) => {
                    if !v.all_lanes_finite() {
                        return Err(StrippedStickyError::InvalidTerms);
                    }
                }
            }
            Ok(Self {
                periods,
                initial_reset,
                second_state,
            })
        })
    }

    pub fn periods(&self) -> &[DatedStickyRatchetPeriod<T>] {
        &self.periods
    }

    fn resolve_initial_states<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
    ) -> Result<(T, T), StrippedStickyError> {
        let s1 = match self.initial_reset {
            StickyRatchetInitialReset::Rate(r) => r,
            StickyRatchetInitialReset::HistoricalFixing {
                fixing_date,
                gearing,
                spread,
            } => {
                let idx = self.periods[0].coupon.index();
                if let Some(h) =
                    idx.historical_fixing(fixing_date, market.as_of, market.policy, market.history)?
                {
                    gearing.mul_add(T::from_f64(h), spread)
                } else {
                    return Err(StrippedStickyError::InvalidDates);
                }
            }
        };
        let s2 = match self.second_state {
            StickyRatchetSecondState::SameAsFirst => s1,
            StickyRatchetSecondState::TwoPeriodLag(v) | StickyRatchetSecondState::Constant(v) => v,
        };
        Ok((s1, s2))
    }

    #[inline]
    fn advance_states(&self, prev_s1: T, _prev_s2: T, realized_rate: T) -> (T, T) {
        let next_s2 = match self.second_state {
            StickyRatchetSecondState::SameAsFirst => realized_rate,
            StickyRatchetSecondState::TwoPeriodLag(_) => prev_s1,
            StickyRatchetSecondState::Constant(c) => c,
        };
        (realized_rate, next_s2)
    }

    /// Deterministic forward-curve intrinsic valuation across all periods, rolling realized
    /// coupon resets pathwise along the projected forward curve.
    pub fn price_deterministic<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedStickyRatchetValue<T>, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(StrippedStickyError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let (mut s1, mut s2) = self.resolve_initial_states(market)?;
            let mut coupons = Vec::with_capacity(self.periods.len());
            let mut total = OrderedRiskSum::default();

            for p in &self.periods {
                let c = &p.coupon;
                let fwd = c.value(market, 1.0, T::one(), T::zero())?.adjusted_fixing;
                let rate = p.payoff.coupon_rate(fwd, s1, s2);
                let amount = crate::rfr::overnight_amount(rate, c.accrual_fraction(), p.notional);
                (s1, s2) = self.advance_states(s1, s2, rate);

                let npv = if p.entitled(dates) {
                    amount * disc.at(c.payment_date())?
                } else {
                    T::zero()
                };
                total.add(npv);
                if !rate.all_lanes_finite() || !amount.all_lanes_finite() || !npv.all_lanes_finite()
                {
                    return Err(StrippedStickyError::Numerical);
                }
                coupons.push(StickyRatchetCouponValue {
                    forward: fwd,
                    coupon_rate: rate,
                    amount,
                    npv,
                });
            }

            let npv = total.value();
            if !npv.all_lanes_finite() {
                return Err(StrippedStickyError::Numerical);
            }
            Ok(DatedStickyRatchetValue { npv, coupons })
        })
    }

    fn prepare_gsr<'a, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &'a self,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fee: f64,
    ) -> Result<RatchetSimulation<'a, T>, StrippedStickyError> {
        let origin = model.reference_date();
        if discount.reference_date() != origin || !dates.valid(market.as_of, origin) {
            return Err(StrippedStickyError::InvalidSimulation);
        }
        let Some(last) = self.periods.iter().rposition(|p| p.entitled(dates)) else {
            return Ok(RatchetSimulation {
                initial: (T::zero(), T::zero()),
                det_npv: T::zero(),
                live: &[],
                steps: Vec::new(),
            });
        };
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        // Past resets still determine later coupons even if their cash has settled.
        let (mut s1, mut s2) = self.resolve_initial_states(market)?;
        let mut settled = OrderedRiskSum::default();
        let mut live = &self.periods[..=last];
        while let Some((p, rest)) = live.split_first() {
            if p.coupon.fixing_date() > market.as_of.max(origin) {
                break;
            }
            let fwd = p
                .coupon
                .value(market, 1., T::one(), T::zero())?
                .adjusted_fixing;
            let rate = p.payoff.coupon_rate(fwd, s1, s2);
            (s1, s2) = self.advance_states(s1, s2, rate);
            if p.entitled(dates) {
                settled.add(p.payment(rate, disc.at(p.coupon.payment_date())?));
            }
            if !rate.all_lanes_finite() {
                return Err(StrippedStickyError::Numerical);
            }
            live = rest;
        }
        let det_npv = settled.value();
        if !det_npv.all_lanes_finite() {
            return Err(StrippedStickyError::Numerical);
        }
        let last_pay = live
            .iter()
            .map(|p| p.coupon.payment_date())
            .max()
            .unwrap_or(origin);
        let horizon = model
            .forward_measure_time()
            .max(model.time_from_reference(last_pay)?);
        // Constant volatility cancels from the standardized OU transition.
        // At active σ = 0 retain its limiting draw, with the original σ
        // still in the deposit and discount-factor loadings below.
        let active_zero = model.has_zero_vol_with_nonzero_derivatives()
            && live.iter().any(|p| {
                p.payoff.gearing3.val() != 0. || p.payoff.gearing3.has_nonzero_derivative_lanes()
            });
        let single_piece = model
            .step_dates()
            .first()
            .is_none_or(|&d| live.last().is_some_and(|p| p.coupon.fixing_date() <= d));
        let unit = (active_zero && single_piece)
            .then(|| model.with_volatilities(vec![T::one(); model.volatilities().len()]))
            .transpose()?;
        let mut prev_t = 0.;
        let mut steps = Vec::with_capacity(live.len());
        for p in live {
            let c = &p.coupon;
            if c.index() != market.history.index() {
                return Err(RateIndexError::WrongHistory.into());
            }
            let fix = c.fixing_date();
            let tf = model.time_from_reference(fix)?;
            // A business clock can put distinct resets at one model time.
            // Their state is unchanged and each still consumes its path draw.
            let (rho, sd) = if tf == prev_t {
                (T::one(), T::zero())
            } else {
                unit.as_ref()
                    .unwrap_or(model)
                    .standardized_transition(prev_t, tf)
                    .ok_or(StrippedStickyError::InvalidDates)?
            };
            if active_zero
                && sd.val() == 0.
                && model.deviation(prev_t, tf).has_nonzero_derivative_lanes()
            {
                // Independent zero widths have no unique standardized direction.
                return Err(StrippedStickyError::InvalidSimulation);
            }
            prev_t = tf;
            let start = c.fixing_value_date();
            let end = c.fixing_end_date();
            let tau = c
                .index()
                .day_counter()
                .year_fraction(start, end, None, None);
            let log_growth =
                ql_curves::forecast_log_growth(start, end, market.forward, market.curve_clock)?;
            let dev = model.deviation(0., tf);
            let loading_to = |a, b| bond_loading(model, tf, dev, a, b);
            let ts = model.time_from_reference(start)?;
            let te = model.time_from_reference(end)?;
            let loading = loading_to(ts, te);
            let drift = -loading * (loading * 0.5 + loading_to(te, horizon));
            // P(0,T*) / N(t,z) times P(t,pay,z) reduces to a single
            // exponential tilt. The remote terminal discount cancels.
            let payment = if p.entitled(dates) {
                let pay = c.payment_date();
                if pay < fix {
                    return Err(StrippedStickyError::InvalidDates);
                }
                (
                    disc.at(pay)?,
                    loading_to(model.time_from_reference(pay)?, horizon),
                )
            } else {
                (T::zero(), T::zero())
            };
            let fee = if fee == 0. {
                (T::zero(), T::zero())
            } else {
                (disc.at(fix)? * fee, model.g_factor(tf, horizon) * dev)
            };
            steps.push(RatchetStep {
                rho,
                sd,
                log_growth,
                drift,
                loading,
                tau,
                payment,
                fee,
            });
        }
        Ok(RatchetSimulation {
            initial: (s1, s2),
            det_npv,
            live,
            steps,
        })
    }

    // A known coupon is discounted once at the initial curve. Sampling
    // different conditional bond values for two offsetting fixed payments
    // would inject noise into a deterministic sum.
    fn known_prefix(
        &self,
        sim: &RatchetSimulation<'_, T>,
        n: usize,
    ) -> Result<((T, T), T), StrippedStickyError> {
        let mut initial = sim.initial;
        let mut known = OrderedRiskSum::default();
        known.add(sim.det_npv);
        for (p, step) in sim.live.iter().zip(&sim.steps).take(n) {
            let rate = p
                .payoff
                .coupon_rate(step.forward(T::zero())?, initial.0, initial.1);
            if !rate.all_lanes_finite() {
                return Err(StrippedStickyError::Numerical);
            }
            initial = self.advance_states(initial.0, initial.1, rate);
            known.add(p.payment(rate, step.payment.0));
        }
        let pv = known.value();
        pv.all_lanes_finite()
            .then_some((initial, pv))
            .ok_or(StrippedStickyError::Numerical)
    }

    /// Path-dependent Monte Carlo valuation under 1-factor [`DatedGsrModel`] using exact
    /// $T^*$-forward OU transitions. Each of the `num_paths` draws has equal weight.
    /// The standard error accounts for antithetic pairs and an optional final singleton.
    /// A fixed coupon schedule is discounted directly, with zero sampling error.
    #[allow(clippy::too_many_arguments)]
    pub fn price_gsr_mc<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        num_paths: usize,
        seed: u64,
    ) -> Result<(T, f64), StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if num_paths < 2 {
                return Err(StrippedStickyError::InvalidSimulation);
            }
            let sim = self.prepare_gsr(model, market, discount, discount_clock, dates, 0.)?;
            if sim.fixed_resets() {
                let (_, pv) = self.known_prefix(&sim, sim.live.len())?;
                return Ok((pv, 0.));
            }
            let pairs = num_paths.div_ceil(2);
            let rng = PhiloxRng::new(seed);
            let mut stats = AntitheticStats::new(true);
            let mut mean = AntitheticMean::new(true);
            let mut shocks = Vec::with_capacity(sim.live.len());
            for pair_i in 0..pairs {
                shocks.clear();
                shocks.extend(path_shocks(rng, pair_i, sim.live.len()));

                let signs: &[f64] = if 2 * pair_i + 1 < num_paths {
                    &[1.0, -1.0]
                } else {
                    &[1.0]
                };
                for &sgn in signs {
                    let mut z_curr = T::zero();
                    let (mut s1, mut s2) = sim.initial;
                    let mut path = OrderedRiskSum::default();
                    for ((p, step), &eps) in sim.live.iter().zip(&sim.steps).zip(&shocks) {
                        z_curr = step.rho * z_curr + step.sd * (sgn * eps);
                        let rate = p.payoff.coupon_rate(step.forward(z_curr)?, s1, s2);
                        (s1, s2) = self.advance_states(s1, s2, rate);
                        path.add(p.payment(rate, step.deflator(z_curr)));
                    }
                    let path_pv = path.value();
                    stats
                        .push(path_pv.val())
                        .map_err(|_| StrippedStickyError::Numerical)?;
                    mean.push(path_pv);
                }
            }

            let mc_live = mean.finish().map_err(|_| StrippedStickyError::Numerical)?;
            let (_, std_err) = stats.finish().map_err(|_| StrippedStickyError::Numerical)?;
            let total = sim.det_npv + mc_live;
            total
                .all_lanes_finite()
                .then_some((total, std_err))
                .ok_or(StrippedStickyError::Numerical)
        })
    }

    /// Two-dimensional `(standardized_state z, prior_coupon_rate R)` Hull–White / GSR backward
    /// lattice valuation for single-state (`SameAsFirst` or `Constant`) sticky/ratchet schedules.
    ///
    /// Noise-free, deterministic, and generic over `T: Real` (`f64`, `Dual`, `Dual2`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_gsr_tree<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        z_grid: HwSwaptionGrid,
        rate_points: usize,
        min_coupon_rate: f64,
        max_coupon_rate: f64,
    ) -> Result<T, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if matches!(self.second_state, StickyRatchetSecondState::TwoPeriodLag(_)) {
                return Err(StrippedStickyError::InvalidTerms);
            }
            if !crate::GsrSwaptionGrid::from_hw_grid(z_grid).valid_for::<T>()
                || !rate_points
                    .checked_mul(z_grid.points)
                    .is_some_and(|n| std::alloc::Layout::array::<T>(n).is_ok())
                || rate_points < 2
                || !min_coupon_rate.is_finite()
                || !max_coupon_rate.is_finite()
                || min_coupon_rate >= max_coupon_rate
            {
                return Err(StrippedStickyError::InvalidSimulation);
            }
            let sim = self.prepare_gsr(model, market, discount, discount_clock, dates, 0.)?;
            if sim.live.is_empty() {
                return Ok(sim.det_npv);
            }
            let nz = z_grid.points;
            let z_step = 2.0 * z_grid.std_devs / (nz - 1) as f64;
            let interp_z = |row: &[T], z_target: T| -> T {
                let idx_f = (z_target + z_grid.std_devs) / z_step;
                if idx_f.val() <= 0.0 {
                    row[0]
                } else if idx_f.val() >= (nz - 1) as f64 {
                    row[nz - 1]
                } else {
                    let idx0 = (idx_f.val().floor() as usize).min(nz - 2);
                    let w = idx_f - idx0 as f64;
                    row[idx0] * (T::one() - w) + row[idx0 + 1] * w
                }
            };
            let r_step = (max_coupon_rate - min_coupon_rate) / (rate_points - 1) as f64;
            if !r_step.is_finite()
                || min_coupon_rate + r_step <= min_coupon_rate
                || max_coupon_rate - r_step >= max_coupon_rate
            {
                return Err(StrippedStickyError::InvalidSimulation);
            }
            // The incoming reset is known through the first stochastic
            // fixing. Interpolation there can smooth a contractual bound.
            let first = if sim.fixed_resets() {
                sim.steps.len()
            } else {
                sim.steps.iter().take_while(|s| s.sd.val() == 0.).count()
            };
            let (initial, known) = self.known_prefix(&sim, first)?;
            if first == sim.steps.len() {
                return Ok(known);
            }
            let r_nodes: Vec<f64> = (0..rate_points)
                .map(|m| min_coupon_rate + (m as f64) * r_step)
                .collect();

            // Roll future cash back on the (incoming coupon, standardized state) grid.
            let mut next_surface: Option<Vec<Vec<T>>> = None;
            let mut weights = LinearWeights::for_grid(z_grid, z_step)
                .ok_or(StrippedStickyError::InvalidSimulation)?;
            for k in (first..sim.steps.len()).rev() {
                let (p, step) = (&sim.live[k], &sim.steps[k]);
                let cont_at_tf = if let Some(surf_next) = next_surface.take() {
                    let next = &sim.steps[k + 1];
                    let (rho, sd) = (next.rho, next.sd);
                    let mut rolled = vec![vec![T::zero(); nz]; rate_points];
                    for j in 0..nz {
                        let mean = rho * z_step.mul_add(j as f64, -z_grid.std_devs);
                        if sd.val() > 0. {
                            weights.set(mean, sd);
                        }
                        for (out, row) in rolled.iter_mut().zip(&surf_next) {
                            out[j] = if sd.val() <= 0. {
                                interp_z(row, mean)
                            } else {
                                weights.expectation(row)
                            };
                        }
                    }
                    Some(rolled)
                } else {
                    None
                };

                // The deposit and payment factors are common to all incoming rates.
                let mut fwds = Vec::with_capacity(nz);
                let mut pay_deflators = Vec::with_capacity(nz);
                for j in 0..nz {
                    let zj = T::from_f64(z_step.mul_add(j as f64, -z_grid.std_devs));
                    fwds.push(step.forward(zj)?);
                    pay_deflators.push(step.deflator(zj));
                }

                let count = if k == first { 1 } else { rate_points };
                let mut curr_surface = vec![vec![T::zero(); nz]; count];
                for m in 0..count {
                    let in_s1 = if k == first {
                        initial.0
                    } else {
                        T::from_f64(r_nodes[m])
                    };
                    let in_s2 = match self.second_state {
                        StickyRatchetSecondState::SameAsFirst => in_s1,
                        StickyRatchetSecondState::Constant(c) => c,
                        StickyRatchetSecondState::TwoPeriodLag(_) => unreachable!(),
                    };
                    for j in 0..nz {
                        let rk = p.payoff.coupon_rate(fwds[j], in_s1, in_s2);
                        let immediate = p.payment(rk, pay_deflators[j]);
                        let cont = if let Some(cont_at_tf) = &cont_at_tf {
                            if rk.val() <= r_nodes[0] {
                                cont_at_tf[0][j]
                            } else if rk.val() >= r_nodes[rate_points - 1] {
                                cont_at_tf[rate_points - 1][j]
                            } else {
                                let idx = r_nodes
                                    .partition_point(|&rv| rv <= rk.val())
                                    .saturating_sub(1)
                                    .min(rate_points - 2);
                                let w = (rk - r_nodes[idx]) / r_step;
                                cont_at_tf[idx][j] * (T::one() - w) + cont_at_tf[idx + 1][j] * w
                            }
                        } else {
                            T::zero()
                        };
                        curr_surface[m][j] = immediate + cont;
                    }
                }
                next_surface = Some(curr_surface);
            }

            let surface = next_surface.ok_or(StrippedStickyError::InvalidSimulation)?;
            let total =
                known + expectation(&surface[0], z_grid, z_step, T::zero(), sim.steps[first].sd);
            total
                .all_lanes_finite()
                .then_some(total)
                .ok_or(StrippedStickyError::Numerical)
        })
    }
}

impl DatedStickyRatchetLeg<f64> {
    /// Longstaff–Schwartz value of the cancellable leg under [`DatedGsrModel<f64>`].
    /// At each live fixing the holder may forgo the current and all later
    /// coupons and pay `cancellation_fee` at the fixing date. Ties continue.
    #[allow(clippy::too_many_arguments)]
    pub fn price_cancellable_gsr_lsmc<
        F: YieldTermStructure<f64> + ?Sized,
        D: YieldTermStructure<f64> + ?Sized,
    >(
        &self,
        model: &DatedGsrModel<f64>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        cancellation_fee: f64,
        num_paths: usize,
        seed: u64,
    ) -> Result<f64, StrippedStickyError> {
        if num_paths < 16 || !cancellation_fee.is_finite() {
            return Err(StrippedStickyError::InvalidSimulation);
        }
        let sim = self.prepare_gsr(
            model,
            market,
            discount,
            discount_clock,
            dates,
            cancellation_fee,
        )?;
        if sim.live.is_empty() {
            return Ok(sim.det_npv);
        }
        let n_steps = sim.live.len();
        if !num_paths
            .checked_mul(n_steps.max(10))
            .is_some_and(|n| std::alloc::Layout::array::<f64>(n).is_ok())
        {
            return Err(StrippedStickyError::InvalidSimulation);
        }

        // A common bond factor cancels from a zero-fee decision on a
        // fixed schedule. A positive fee is irrelevant when every suffix
        // is nonnegative. Other stochastic fee decisions still need LSM.
        let deterministic = sim.steps.iter().all(|s| s.sd == 0.);
        let common_payment = cancellation_fee >= 0.
            && sim.fixed_resets()
            && sim
                .live
                .iter()
                .all(|p| p.coupon.payment_date() == sim.live[0].coupon.payment_date());
        if deterministic || common_payment {
            let (mut s1, mut s2) = sim.initial;
            let mut payments = Vec::with_capacity(n_steps);
            for (p, step) in sim.live.iter().zip(&sim.steps) {
                let rate = p.payoff.coupon_rate(step.forward(0.)?, s1, s2);
                (s1, s2) = self.advance_states(s1, s2, rate);
                let cash = p.payment(rate, step.payment.0);
                let cancel = -step.fee.0;
                if !cash.is_finite() || !cancel.is_finite() {
                    return Err(StrippedStickyError::Numerical);
                }
                payments.push((cash, cancel));
            }
            let mut value = OrderedSum::default();
            let mut exact = true;
            for (cash, cancel) in payments.into_iter().rev() {
                value.add(cash);
                if !deterministic && cancellation_fee > 0. && value.value() < 0. {
                    exact = false;
                    break;
                }
                if cancel > value.value() {
                    value = OrderedSum::default();
                    value.add(cancel);
                }
            }
            if exact {
                value.add(sim.det_npv);
                let pv = value.value();
                return pv
                    .is_finite()
                    .then_some(pv)
                    .ok_or(StrippedStickyError::Numerical);
            }
        }

        // Keep the conditioning states and both cash alternatives on each path.
        let is_two_lag = matches!(self.second_state, StickyRatchetSecondState::TwoPeriodLag(_));
        let rng = PhiloxRng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut z_mat = vec![vec![0.0_f64; num_paths]; n_steps];
        let mut s1_mat = vec![vec![0.0_f64; num_paths]; n_steps];
        let mut s2_mat = if is_two_lag {
            vec![vec![0.0_f64; num_paths]; n_steps]
        } else {
            Vec::new()
        };
        let mut cf_deflated = vec![vec![0.0_f64; num_paths]; n_steps];
        let mut fee_deflated = vec![vec![0.0_f64; num_paths]; n_steps];

        for path in 0..num_paths {
            let mut z_curr = 0.0;
            let (mut s1, mut s2) = sim.initial;
            for (step, eps) in path_shocks(rng, path, n_steps).enumerate() {
                let kernel = &sim.steps[step];
                z_curr = kernel.rho * z_curr + kernel.sd * eps;
                let p = &sim.live[step];
                z_mat[step][path] = z_curr;
                s1_mat[step][path] = s1;
                if is_two_lag {
                    s2_mat[step][path] = s2;
                }

                let rate = p.payoff.coupon_rate(kernel.forward(z_curr)?, s1, s2);
                (s1, s2) = self.advance_states(s1, s2, rate);
                fee_deflated[step][path] = RatchetStep::value(kernel.fee, z_curr);
                cf_deflated[step][path] = p.payment(rate, kernel.deflator(z_curr));
                if !cf_deflated[step][path].is_finite() || !fee_deflated[step][path].is_finite() {
                    return Err(StrippedStickyError::Numerical);
                }
            }
        }

        // Backward LSMC induction for the holder's right to cancel remaining leg for `cancellation_fee`:
        // At step `k`, `cf_deflated[k]` is already F_{t_k}-measurable; regress strictly-future
        // `(rem_after, opt_val)` (`= 0` on the last step) on the quadratic basis in `(z, s1[, s2])`.
        let mut rem_after = vec![0.0_f64; num_paths];
        let mut opt_val = vec![0.0_f64; num_paths];
        // Retain the selected signed cash separately from the two regression
        // targets. Adding an offsetting option to a large leg can erase the fee.
        let mut value = vec![0.0_f64; num_paths];

        for step in (0..n_steps).rev() {
            if step == n_steps - 1 {
                for path in 0..num_paths {
                    let ex_payoff = -fee_deflated[step][path] - cf_deflated[step][path];
                    if ex_payoff > 0.0 {
                        opt_val[path] = ex_payoff;
                        value[path] = -fee_deflated[step][path];
                    } else {
                        value[path] = cf_deflated[step][path];
                    }
                    rem_after[path] += cf_deflated[step][path];
                }
                continue;
            }

            let n_basis = if is_two_lag { 10 } else { 6 };
            let mut x_mat = DMatrix::zeros(num_paths, n_basis);
            let mut y_rem = DVector::zeros(num_paths);
            let mut y_opt = DVector::zeros(num_paths);
            for path in 0..num_paths {
                let z = z_mat[step][path];
                let r1 = s1_mat[step][path];
                x_mat[(path, 0)] = 1.0;
                x_mat[(path, 1)] = z;
                x_mat[(path, 2)] = r1;
                x_mat[(path, 3)] = z * z;
                x_mat[(path, 4)] = z * r1;
                x_mat[(path, 5)] = r1 * r1;
                if is_two_lag {
                    let r2 = s2_mat[step][path];
                    x_mat[(path, 6)] = r2;
                    x_mat[(path, 7)] = z * r2;
                    x_mat[(path, 8)] = r1 * r2;
                    x_mat[(path, 9)] = r2 * r2;
                }
                y_rem[path] = rem_after[path];
                y_opt[path] = opt_val[path];
            }
            let xt = x_mat.transpose();
            let xtx = &xt * &x_mat + DMatrix::identity(n_basis, n_basis) * 1e-10;
            let lu = xtx.lu();
            let fit = |y: &DVector<f64>| {
                lu.solve(&(&xt * y))
                    .map(|beta| beta.transpose())
                    .ok_or(StrippedStickyError::Numerical)
            };
            let beta_rem = fit(&y_rem)?;
            let beta_opt = fit(&y_opt)?;

            for path in 0..num_paths {
                let row = x_mat.row(path);
                let est_rem_after = row.dot(&beta_rem);
                let est_cont_opt = row.dot(&beta_opt).max(0.0);
                if -fee_deflated[step][path] - cf_deflated[step][path] - est_rem_after
                    > est_cont_opt
                {
                    opt_val[path] =
                        -fee_deflated[step][path] - cf_deflated[step][path] - rem_after[path];
                    value[path] = -fee_deflated[step][path];
                } else {
                    value[path] += cf_deflated[step][path];
                }
                rem_after[path] += cf_deflated[step][path];
            }
        }

        let mut mean = AntitheticMean::new(false);
        for amount in value {
            mean.push(amount);
        }
        let pv = sim.det_npv + mean.finish().map_err(|_| StrippedStickyError::Numerical)?;
        pv.is_finite()
            .then_some(pv)
            .ok_or(StrippedStickyError::Numerical)
    }
}
