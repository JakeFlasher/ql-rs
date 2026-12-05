//! Pure embedded option extraction (`StrippedCappedFlooredCouponLeg`) on dated IBOR and CMS
//! coupons (`ql/experimental/coupons/strippedcapflooredcoupon.{hpp,cpp}`) and multi-period
//! single/double sticky & ratchet floating coupon schedules (`DoubleStickyRatchetPayoff`,
//! `DatedStickyRatchetLeg`, `ql/instruments/stickyratchet.{hpp,cpp}`).

use crate::dated_hw_swaption::expectation;
use crate::{
    CmsError, CmsLinearTsr, CmsPayoff, DatedCapFloor, DatedCapFloorError, DatedCapFloorStrike,
    DatedCapFloorlet, DatedCmsCoupon, DatedGsrError, DatedGsrModel, DatedSwapIndexMarket,
    Gaussian1dCapFloorEngine, Gaussian1dCapFloorError, Gaussian1dIntegrationRule,
    Gaussian1dRateModel, HwSwaptionGrid, OptionletError, OptionletModel, SwaptionVolQuery,
    SwaptionVolQuote,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndexError, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{IborCoupon, IborCouponError, IborTiming, IndexMarket};
use ql_math::{PhiloxRng, probabilist_gauss_hermite};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StrippedStickyError {
    #[error("invalid stripped coupon or sticky/ratchet payoff parameters")]
    InvalidTerms,
    #[error("invalid valuation, settlement, fixing, or payment dates")]
    InvalidDates,
    #[error("invalid Monte Carlo path count, LSMC basis, or auxiliary tree grid")]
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

impl<T: Real> StrippedCappedFlooredCouponLeg<T> {
    pub fn from_ibor(
        items: Vec<StrippedCappedFlooredIborItem<T>>,
        sign: StrippedOptionSign,
    ) -> Result<Self, StrippedStickyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if items.is_empty() {
                return Err(StrippedStickyError::InvalidTerms);
            }
            for row in &items {
                if row.coupon.index() != items[0].coupon.index()
                    || !row.notional.is_finite()
                    || row.notional <= 0.0
                    || !row.gearing.all_lanes_finite()
                    || row.gearing.val() == 0.0
                    || !row.spread.all_lanes_finite()
                {
                    return Err(StrippedStickyError::InvalidTerms);
                }
                if let Some(st) = row.bounds {
                    let ok = match st {
                        DatedCapFloorStrike::Cap(k) | DatedCapFloorStrike::Floor(k) => {
                            k.all_lanes_finite()
                        }
                        DatedCapFloorStrike::Collar { cap, floor } => {
                            cap.all_lanes_finite()
                                && floor.all_lanes_finite()
                                && floor.val() <= cap.val()
                        }
                    };
                    if !ok {
                        return Err(StrippedStickyError::InvalidTerms);
                    }
                }
            }
            Ok(Self::Ibor { items, sign })
        })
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
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(StrippedStickyError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut rows = Vec::with_capacity(items.len());
            let mut naked_sum = T::zero();
            let mut cf_sum = T::zero();
            let mut strip_sum = T::zero();

            for item in items {
                let c = &item.coupon;
                if !dates.entitled(c.payment_date())
                    || c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement)
                {
                    rows.push(StrippedCouponRowValue {
                        naked_npv: T::zero(),
                        capped_floored_npv: T::zero(),
                        caplet_npv: T::zero(),
                        floorlet_npv: T::zero(),
                        stripped_rate: None,
                        stripped_npv: T::zero(),
                    });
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

                let (caplet_npv, floorlet_npv) = match item.bounds {
                    None => (T::zero(), T::zero()),
                    Some(DatedCapFloorStrike::Cap(k)) => {
                        let cf = DatedCapFloor::new(vec![DatedCapFloorlet {
                            coupon: c.clone(),
                            notional: item.notional,
                            gearing: item.gearing,
                            spread: item.spread,
                            strikes: DatedCapFloorStrike::Cap(k),
                            timing: item.timing,
                        }])?;
                        let v = cf.price(
                            market,
                            discount,
                            discount_clock,
                            dates,
                            model,
                            vol_reference,
                            vol_clock,
                            &mut vol,
                        )?;
                        (v.npv, T::zero())
                    }
                    Some(DatedCapFloorStrike::Floor(k)) => {
                        let cf = DatedCapFloor::new(vec![DatedCapFloorlet {
                            coupon: c.clone(),
                            notional: item.notional,
                            gearing: item.gearing,
                            spread: item.spread,
                            strikes: DatedCapFloorStrike::Floor(k),
                            timing: item.timing,
                        }])?;
                        let v = cf.price(
                            market,
                            discount,
                            discount_clock,
                            dates,
                            model,
                            vol_reference,
                            vol_clock,
                            &mut vol,
                        )?;
                        (T::zero(), v.npv)
                    }
                    Some(DatedCapFloorStrike::Collar { cap, floor }) => {
                        let cf_cap = DatedCapFloor::new(vec![DatedCapFloorlet {
                            coupon: c.clone(),
                            notional: item.notional,
                            gearing: item.gearing,
                            spread: item.spread,
                            strikes: DatedCapFloorStrike::Cap(cap),
                            timing: item.timing,
                        }])?;
                        let cf_flr = DatedCapFloor::new(vec![DatedCapFloorlet {
                            coupon: c.clone(),
                            notional: item.notional,
                            gearing: item.gearing,
                            spread: item.spread,
                            strikes: DatedCapFloorStrike::Floor(floor),
                            timing: item.timing,
                        }])?;
                        let vc = cf_cap.price(
                            market,
                            discount,
                            discount_clock,
                            dates,
                            model,
                            vol_reference,
                            vol_clock,
                            &mut vol,
                        )?;
                        let vf = cf_flr.price(
                            market,
                            discount,
                            discount_clock,
                            dates,
                            model,
                            vol_reference,
                            vol_clock,
                            &mut vol,
                        )?;
                        (vc.npv, vf.npv)
                    }
                };

                let row = assemble_stripped_row(
                    naked_npv,
                    caplet_npv,
                    floorlet_npv,
                    denom,
                    item.bounds,
                    *sign,
                )?;
                naked_sum += row.naked_npv;
                cf_sum += row.capped_floored_npv;
                strip_sum += row.stripped_npv;
                rows.push(row);
            }

            Ok(StrippedCappedFlooredLegValue {
                naked_leg_npv: naked_sum,
                capped_floored_leg_npv: cf_sum,
                stripped_npv: strip_sum,
                coupons: rows,
            })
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
            let origin = model.reference_date();
            if discount.reference_date() != origin || !dates.valid(market.as_of, origin) {
                return Err(StrippedStickyError::InvalidDates);
            }
            let (gh_opt, z_grid) = match engine.rule {
                Gaussian1dIntegrationRule::CubicSplineGrid {
                    integration_points,
                    std_devs,
                    ..
                } => {
                    if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
                        return Err(Gaussian1dCapFloorError::InvalidTerms.into());
                    }
                    (
                        None,
                        crate::MfStateProcess::<T>::standard_y_grid(std_devs, integration_points),
                    )
                }
                Gaussian1dIntegrationRule::GaussHermite { order } => {
                    if order < 2 {
                        return Err(Gaussian1dCapFloorError::InvalidTerms.into());
                    }
                    (
                        Some(
                            probabilist_gauss_hermite(order)
                                .map_err(Gaussian1dCapFloorError::from)?,
                        ),
                        Vec::new(),
                    )
                }
            };
            let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let num0 = model.numeraire_on_curve(discount, discount_clock, origin, T::zero())?;

            let mut rows = Vec::with_capacity(items.len());
            let mut naked_sum = T::zero();
            let mut cf_sum = T::zero();
            let mut strip_sum = T::zero();

            for item in items {
                let c = &item.coupon;
                if !dates.entitled(c.payment_date())
                    || c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement)
                {
                    rows.push(StrippedCouponRowValue {
                        naked_npv: T::zero(),
                        capped_floored_npv: T::zero(),
                        caplet_npv: T::zero(),
                        floorlet_npv: T::zero(),
                        stripped_rate: None,
                        stripped_npv: T::zero(),
                    });
                    continue;
                }
                let df = disc_npv.at(c.payment_date())?;
                let denom = df * (item.notional * c.accrual_fraction());
                // Compute exact model-consistent naked coupon NPV under the Gaussian1d model
                // (so in-arrears / payment-lag convexity matches caplet - floorlet identically!).
                let fixing = c.fixing_date();
                let payment = c.payment_date();
                let naked_npv = if fixing <= market.as_of || fixing <= origin {
                    let vp = c.value_with_timing(
                        market,
                        item.notional,
                        item.gearing,
                        item.spread,
                        item.timing,
                    )?;
                    vp.amount * df
                } else {
                    let pv_origin = match engine.rule {
                        Gaussian1dIntegrationRule::CubicSplineGrid { extrapolation, .. } => {
                            let mut p = Vec::with_capacity(z_grid.len());
                            for &zj in &z_grid {
                                let zt = T::from_f64(zj);
                                let fwd_z = model.ibor_forward_rate(
                                    c.index(),
                                    market,
                                    fixing,
                                    fixing,
                                    zt,
                                )?;
                                let df_pay = model.zerobond_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    payment,
                                    zt,
                                )?;
                                let num_z = model.numeraire_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    zt,
                                )?;
                                let cash = (item.gearing * fwd_z + item.spread)
                                    * (item.notional * c.accrual_fraction())
                                    * df_pay;
                                p.push(cash / num_z);
                            }
                            let sp = crate::dated_markov_functional::QlMonotonicCubicSpline::new(
                                &z_grid, &p, true,
                            );
                            sp.integrate_gaussian(extrapolation, None) * num0
                        }
                        Gaussian1dIntegrationRule::GaussHermite { .. } => {
                            let gh = gh_opt.as_ref().unwrap();
                            let mut sum = T::zero();
                            for (&xh, &wh) in gh.nodes().iter().zip(gh.weights()) {
                                let zt = T::from_f64(xh);
                                let fwd_z = model.ibor_forward_rate(
                                    c.index(),
                                    market,
                                    fixing,
                                    fixing,
                                    zt,
                                )?;
                                let df_pay = model.zerobond_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    payment,
                                    zt,
                                )?;
                                let num_z = model.numeraire_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    zt,
                                )?;
                                let cash = (item.gearing * fwd_z + item.spread)
                                    * (item.notional * c.accrual_fraction())
                                    * df_pay;
                                sum += (cash / num_z) * wh;
                            }
                            sum * num0
                        }
                    };
                    pv_origin * npv_scale
                };

                let one_leg = |st: DatedCapFloorStrike<T>| -> Result<T, StrippedStickyError> {
                    let cf = DatedCapFloor::new(vec![DatedCapFloorlet {
                        coupon: c.clone(),
                        notional: item.notional,
                        gearing: item.gearing,
                        spread: item.spread,
                        strikes: st,
                        timing: item.timing,
                    }])?;
                    Ok(engine
                        .price(&cf, model, market, discount, discount_clock, dates)?
                        .npv)
                };

                let (caplet_npv, floorlet_npv) = match item.bounds {
                    None => (T::zero(), T::zero()),
                    Some(DatedCapFloorStrike::Cap(k)) => {
                        (one_leg(DatedCapFloorStrike::Cap(k))?, T::zero())
                    }
                    Some(DatedCapFloorStrike::Floor(k)) => {
                        (T::zero(), one_leg(DatedCapFloorStrike::Floor(k))?)
                    }
                    Some(DatedCapFloorStrike::Collar { cap, floor }) => (
                        one_leg(DatedCapFloorStrike::Cap(cap))?,
                        one_leg(DatedCapFloorStrike::Floor(floor))?,
                    ),
                };

                let row = assemble_stripped_row(
                    naked_npv,
                    caplet_npv,
                    floorlet_npv,
                    denom,
                    item.bounds,
                    *sign,
                )?;
                naked_sum += row.naked_npv;
                cf_sum += row.capped_floored_npv;
                strip_sum += row.stripped_npv;
                rows.push(row);
            }

            Ok(StrippedCappedFlooredLegValue {
                naked_leg_npv: naked_sum,
                capped_floored_leg_npv: cf_sum,
                stripped_npv: strip_sum,
                coupons: rows,
            })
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
            if !dates.valid(market.ibor.as_of, discount.reference_date()) {
                return Err(StrippedStickyError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut rows = Vec::with_capacity(coupons.len());
            let mut naked_sum = T::zero();
            let mut cf_sum = T::zero();
            let mut strip_sum = T::zero();

            for c in coupons {
                if !dates.entitled(c.payment_date())
                    || c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement)
                {
                    rows.push(StrippedCouponRowValue {
                        naked_npv: T::zero(),
                        capped_floored_npv: T::zero(),
                        caplet_npv: T::zero(),
                        floorlet_npv: T::zero(),
                        stripped_rate: None,
                        stripped_npv: T::zero(),
                    });
                    continue;
                }
                let df = disc.at(c.payment_date())?;
                let denom = df * (c.notional() * c.accrual_fraction());
                let plain_val = c.with_payoff(CmsPayoff::Plain).price(
                    market,
                    discount,
                    discount_clock,
                    dates,
                    cfg,
                    &mut lookup,
                )?;
                let bounds_opt = match c.payoff() {
                    CmsPayoff::Plain => None,
                    CmsPayoff::Covered(st) | CmsPayoff::Naked(st) => Some(st),
                };
                let (caplet_npv, floorlet_npv) = match bounds_opt {
                    None => (T::zero(), T::zero()),
                    Some(DatedCapFloorStrike::Cap(k)) => {
                        let vc = c
                            .with_payoff(CmsPayoff::Naked(DatedCapFloorStrike::Cap(k)))
                            .price(market, discount, discount_clock, dates, cfg, &mut lookup)?;
                        (vc.npv, T::zero())
                    }
                    Some(DatedCapFloorStrike::Floor(k)) => {
                        let vf = c
                            .with_payoff(CmsPayoff::Naked(DatedCapFloorStrike::Floor(k)))
                            .price(market, discount, discount_clock, dates, cfg, &mut lookup)?;
                        (T::zero(), vf.npv)
                    }
                    Some(DatedCapFloorStrike::Collar { cap, floor }) => {
                        let vc = c
                            .with_payoff(CmsPayoff::Naked(DatedCapFloorStrike::Cap(cap)))
                            .price(market, discount, discount_clock, dates, cfg, &mut lookup)?;
                        let vf = c
                            .with_payoff(CmsPayoff::Naked(DatedCapFloorStrike::Floor(floor)))
                            .price(market, discount, discount_clock, dates, cfg, &mut lookup)?;
                        (vc.npv, vf.npv)
                    }
                };

                let row = assemble_stripped_row(
                    plain_val.npv,
                    caplet_npv,
                    floorlet_npv,
                    denom,
                    bounds_opt,
                    *sign,
                )?;
                naked_sum += row.naked_npv;
                cf_sum += row.capped_floored_npv;
                strip_sum += row.stripped_npv;
                rows.push(row);
            }

            Ok(StrippedCappedFlooredLegValue {
                naked_leg_npv: naked_sum,
                capped_floored_leg_npv: cf_sum,
                stripped_npv: strip_sum,
                coupons: rows,
            })
        })
    }
}

fn assemble_stripped_row<T: Real>(
    naked_npv: T,
    caplet_npv: T,
    floorlet_npv: T,
    denom: T,
    bounds: Option<DatedCapFloorStrike<T>>,
    sign: StrippedOptionSign,
) -> Result<StrippedCouponRowValue<T>, StrippedStickyError> {
    let capped_floored_npv = naked_npv - caplet_npv + floorlet_npv;
    let stripped_npv = match (sign, bounds) {
        (StrippedOptionSign::QuantLib, None) => naked_npv,
        (StrippedOptionSign::QuantLib, Some(DatedCapFloorStrike::Cap(_))) => caplet_npv,
        (StrippedOptionSign::QuantLib, Some(DatedCapFloorStrike::Floor(_))) => floorlet_npv,
        (StrippedOptionSign::QuantLib, Some(DatedCapFloorStrike::Collar { .. })) => {
            floorlet_npv - caplet_npv
        }
        (StrippedOptionSign::NakedMinusCappedFloored, _) => caplet_npv - floorlet_npv,
        (StrippedOptionSign::CappedFlooredMinusNaked, _) => floorlet_npv - caplet_npv,
    };
    let stripped_rate = if denom.val().abs() > 0.0 {
        Some(stripped_npv / denom)
    } else {
        None
    };
    if ![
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
        if !matches!(type1, -1..=1)
            || !matches!(type2, -1..=1)
            || ![gearing1, gearing2, gearing3, spread1, spread2, spread3]
                .iter()
                .all(Real::all_lanes_finite)
        {
            return Err(StrippedStickyError::InvalidTerms);
        }
        Ok(Self {
            type1,
            type2,
            gearing1,
            gearing2,
            gearing3,
            spread1,
            spread2,
            spread3,
        })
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
        let t1 = self.type1 as f64;
        let t2 = self.type2 as f64;
        let swaplet = self.gearing3.mul_add(forward, self.spread3);
        let eff_strike_1 = self.gearing1.mul_add(initial_value_1, self.spread1);
        let eff_strike_2 = self.gearing2.mul_add(initial_value_2, self.spread2);
        let eff_strike_3 = ((swaplet - eff_strike_2) * t2).max_val(T::zero()) * (t1 * t2);
        swaplet - ((swaplet - eff_strike_1) * t1).max_val(eff_strike_3) * t1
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
/// lattice rollback.
#[derive(Clone, Debug)]
pub struct DatedStickyRatchetLeg<T: Real = f64> {
    periods: Vec<DatedStickyRatchetPeriod<T>>,
    initial_reset: StickyRatchetInitialReset<T>,
    second_state: StickyRatchetSecondState<T>,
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
            let mut total_npv = T::zero();

            for p in &self.periods {
                let c = &p.coupon;
                let fwd = c.value(market, 1.0, T::one(), T::zero())?.adjusted_fixing;
                let rate = p.payoff.coupon_rate(fwd, s1, s2);
                let amount = rate * (p.notional * c.accrual_fraction());
                (s1, s2) = self.advance_states(s1, s2, rate);

                let entitled = dates.entitled(c.payment_date())
                    && c.ex_coupon_date().is_none_or(|ex| ex > dates.settlement);
                let npv = if entitled {
                    amount * disc.at(c.payment_date())?
                } else {
                    T::zero()
                };
                if !rate.all_lanes_finite() || !npv.all_lanes_finite() {
                    return Err(StrippedStickyError::Numerical);
                }
                total_npv += npv;
                coupons.push(StickyRatchetCouponValue {
                    forward: fwd,
                    coupon_rate: rate,
                    amount,
                    npv,
                });
            }

            Ok(DatedStickyRatchetValue {
                npv: total_npv,
                coupons,
            })
        })
    }

    /// Path-dependent Monte Carlo valuation under 1-factor [`DatedGsrModel`] using exact
    /// $T^*$-forward OU transitions and antithetic variates (`num_paths` total paths, generic over `T: Real`).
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
            let origin = model.reference_date();
            if num_paths < 2
                || discount.reference_date() != origin
                || !dates.valid(market.as_of, origin)
            {
                return Err(StrippedStickyError::InvalidSimulation);
            }
            let last_pay = self.periods.last().unwrap().coupon.payment_date();
            let t_last = model.time_from_reference(last_pay.max(origin))?;
            let gsr = if t_last > model.forward_measure_time() {
                model.with_forward_measure_time(t_last)?
            } else {
                model.clone()
            };

            let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let p0_t_star = discount.discount_factor(gsr.forward_measure_time());

            let (mut s1_0, mut s2_0) = self.resolve_initial_states(market)?;
            let mut det_npv = T::zero();
            let mut live_idx = 0;

            while live_idx < self.periods.len() {
                let p = &self.periods[live_idx];
                let fix = p.coupon.fixing_date();
                if fix <= market.as_of || fix <= origin {
                    let fwd = p
                        .coupon
                        .value(market, 1.0, T::one(), T::zero())?
                        .adjusted_fixing;
                    let rate = p.payoff.coupon_rate(fwd, s1_0, s2_0);
                    (s1_0, s2_0) = self.advance_states(s1_0, s2_0, rate);
                    if dates.entitled(p.coupon.payment_date())
                        && p.coupon
                            .ex_coupon_date()
                            .is_none_or(|ex| ex > dates.settlement)
                    {
                        det_npv += rate
                            * (p.notional * p.coupon.accrual_fraction())
                            * disc_npv.at(p.coupon.payment_date())?;
                    }
                    live_idx += 1;
                } else {
                    break;
                }
            }

            let live = &self.periods[live_idx..];
            if live.is_empty() {
                return Ok((det_npv, 0.0));
            }

            // Precompute transition (rho_k, sd_k) across live fixing times
            let mut fix_times = Vec::with_capacity(live.len());
            let mut transitions = Vec::with_capacity(live.len());
            let mut prev_t = 0.0;
            for p in live {
                let tf = gsr.time_from_reference(p.coupon.fixing_date())?;
                let (rho, sd) = gsr
                    .standardized_transition(prev_t, tf)
                    .ok_or(StrippedStickyError::InvalidDates)?;
                fix_times.push(tf);
                transitions.push((rho, sd));
                prev_t = tf;
            }

            let pairs = num_paths.div_ceil(2);
            let rng = PhiloxRng::new(seed);
            let mut sum_pv = T::zero();
            let mut sum_sq_primal = 0.0_f64;

            for pair_i in 0..pairs {
                let mut shocks = Vec::with_capacity(live.len());
                let mut k = 0;
                let mut block = 0_u32;
                while k < live.len() {
                    let z4 = rng.normal4(pair_i as u64, block);
                    block += 1;
                    for &z in &z4 {
                        if k < live.len() {
                            shocks.push(z);
                            k += 1;
                        }
                    }
                }

                let mut pair_avg = T::zero();
                let signs: &[f64] = if 2 * pair_i + 1 < num_paths {
                    &[1.0, -1.0]
                } else {
                    &[1.0]
                };
                for &sgn in signs {
                    let mut z_curr = T::zero();
                    let mut s1 = s1_0;
                    let mut s2 = s2_0;
                    let mut path_deflated = T::zero();
                    for (step, p) in live.iter().enumerate() {
                        let (rho, sd) = transitions[step];
                        z_curr = rho * z_curr + sd * (sgn * shocks[step]);
                        let fix = p.coupon.fixing_date();
                        let pay = p.coupon.payment_date();
                        let fwd =
                            gsr.ibor_forward_rate(p.coupon.index(), market, fix, fix, z_curr)?;
                        let rate = p.payoff.coupon_rate(fwd, s1, s2);
                        (s1, s2) = self.advance_states(s1, s2, rate);

                        if dates.entitled(pay)
                            && p.coupon
                                .ex_coupon_date()
                                .is_none_or(|ex| ex > dates.settlement)
                        {
                            let zb_pay =
                                gsr.zerobond_at_dates(discount, discount_clock, fix, pay, z_curr)?;
                            let p0_fix = disc_origin.at(fix)?;
                            let num_fix = gsr.numeraire(p0_fix, p0_t_star, fix_times[step], z_curr);
                            let cash = rate * (p.notional * p.coupon.accrual_fraction());
                            path_deflated += cash * zb_pay / num_fix;
                        }
                    }
                    let path_pv = path_deflated * p0_t_star * npv_scale;
                    pair_avg += path_pv;
                }
                pair_avg = pair_avg / (signs.len() as f64);
                sum_pv += pair_avg;
                sum_sq_primal += pair_avg.val() * pair_avg.val();
            }

            let mc_live = sum_pv / (pairs as f64);
            let mean_p = mc_live.val();
            let var_p = ((sum_sq_primal / (pairs as f64)) - mean_p * mean_p).max(0.0);
            let std_err = (var_p / (pairs as f64).max(1.0)).sqrt();
            let total = det_npv + mc_live;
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
            let origin = model.reference_date();
            if z_grid.points < 3
                || !z_grid.std_devs.is_finite()
                || z_grid.std_devs <= 0.0
                || rate_points < 2
                || !min_coupon_rate.is_finite()
                || !max_coupon_rate.is_finite()
                || min_coupon_rate >= max_coupon_rate
                || discount.reference_date() != origin
                || !dates.valid(market.as_of, origin)
            {
                return Err(StrippedStickyError::InvalidSimulation);
            }

            let last_pay = self.periods.last().unwrap().coupon.payment_date();
            let t_last = model.time_from_reference(last_pay.max(origin))?;
            let gsr = if t_last > model.forward_measure_time() {
                model.with_forward_measure_time(t_last)?
            } else {
                model.clone()
            };

            let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let p0_t_star = discount.discount_factor(gsr.forward_measure_time());

            let (mut s1_0, mut s2_0) = self.resolve_initial_states(market)?;
            let mut det_npv = T::zero();
            let mut live_idx = 0;

            while live_idx < self.periods.len() {
                let p = &self.periods[live_idx];
                let fix = p.coupon.fixing_date();
                if fix <= market.as_of || fix <= origin {
                    let fwd = p
                        .coupon
                        .value(market, 1.0, T::one(), T::zero())?
                        .adjusted_fixing;
                    let rate = p.payoff.coupon_rate(fwd, s1_0, s2_0);
                    (s1_0, s2_0) = self.advance_states(s1_0, s2_0, rate);
                    if dates.entitled(p.coupon.payment_date())
                        && p.coupon
                            .ex_coupon_date()
                            .is_none_or(|ex| ex > dates.settlement)
                    {
                        det_npv += rate
                            * (p.notional * p.coupon.accrual_fraction())
                            * disc_npv.at(p.coupon.payment_date())?;
                    }
                    live_idx += 1;
                } else {
                    break;
                }
            }

            let live = &self.periods[live_idx..];
            if live.is_empty() {
                return Ok(det_npv);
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
            let r_nodes: Vec<f64> = (0..rate_points)
                .map(|m| min_coupon_rate + (m as f64) * r_step)
                .collect();

            // `next_surface[m][j]` = T*-deflated continuation value just BEFORE observing fixing `k + 1`
            // at state `z_j` (at fixing `k + 1`) and incoming prior coupon rate `r_nodes[m]`.
            let mut next_surface: Option<(f64, Vec<Vec<T>>)> = None;

            for p in live.iter().rev() {
                let fix = p.coupon.fixing_date();
                let pay = p.coupon.payment_date();
                let tf = gsr.time_from_reference(fix)?;
                let p0_fix = disc_origin.at(fix)?;
                let entitled = dates.entitled(pay)
                    && p.coupon
                        .ex_coupon_date()
                        .is_none_or(|ex| ex > dates.settlement);

                // First roll `next_surface` from `t_{next}` back to `(z_j at tf)` for each `r_nodes[m]`:
                let cont_at_tf: Vec<Vec<T>> = if let Some((t_next, ref surf_next)) = next_surface {
                    let (rho, sd) = gsr
                        .standardized_transition(tf, t_next)
                        .ok_or(StrippedStickyError::InvalidDates)?;
                    let mut rolled = Vec::with_capacity(rate_points);
                    for row_m in surf_next {
                        let mut z_row = Vec::with_capacity(nz);
                        for j in 0..nz {
                            let zj = z_step.mul_add(j as f64, -z_grid.std_devs);
                            let val = if sd.val() <= 0.0 {
                                interp_z(row_m, rho * zj)
                            } else {
                                expectation(row_m, z_grid, z_step, rho * zj, sd)
                            };
                            z_row.push(val);
                        }
                        rolled.push(z_row);
                    }
                    rolled
                } else {
                    vec![vec![T::zero(); nz]; rate_points]
                };

                // Precompute forward rate and payment discount/numeraire across `z_j` at `tf`:
                let mut fwds = Vec::with_capacity(nz);
                let mut pay_deflators = Vec::with_capacity(nz);
                for j in 0..nz {
                    let zj = T::from_f64(z_step.mul_add(j as f64, -z_grid.std_devs));
                    fwds.push(gsr.ibor_forward_rate(p.coupon.index(), market, fix, fix, zj)?);
                    if entitled {
                        let zb = gsr.zerobond_at_dates(discount, discount_clock, fix, pay, zj)?;
                        let num = gsr.numeraire(p0_fix, p0_t_star, tf, zj);
                        pay_deflators.push(zb / num * (p.notional * p.coupon.accrual_fraction()));
                    } else {
                        pay_deflators.push(T::zero());
                    }
                }

                // Evaluate `curr_surface[m][j]` for incoming prior coupon rate `r_nodes[m]`:
                let mut curr_surface = vec![vec![T::zero(); nz]; rate_points];
                for (m, &rm) in r_nodes.iter().enumerate() {
                    let in_s1 = T::from_f64(rm);
                    let in_s2 = match self.second_state {
                        StickyRatchetSecondState::SameAsFirst => in_s1,
                        StickyRatchetSecondState::Constant(c) => c,
                        StickyRatchetSecondState::TwoPeriodLag(_) => unreachable!(),
                    };
                    for j in 0..nz {
                        let rk = p.payoff.coupon_rate(fwds[j], in_s1, in_s2);
                        let immediate = rk * pay_deflators[j];
                        // Interpolate continuation `cont_at_tf[cdot][j]` at `rk`:
                        let cont = if next_surface.is_some() {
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
                next_surface = Some((tf, curr_surface));
            }

            // Roll back from first live fixing `t_0` to `t = 0` at actual initial state `s1_0`:
            let (t_first, surf_first) = next_surface.unwrap();
            let (_rho0, sd0) = gsr
                .standardized_transition(0.0, t_first)
                .ok_or(StrippedStickyError::InvalidDates)?;
            let eval_at_m = |m: usize| -> T {
                if sd0.val() <= 0.0 {
                    interp_z(&surf_first[m], T::zero())
                } else {
                    expectation(&surf_first[m], z_grid, z_step, T::zero(), sd0)
                }
            };
            let deflated0 = if s1_0.val() <= r_nodes[0] {
                eval_at_m(0)
            } else if s1_0.val() >= r_nodes[rate_points - 1] {
                eval_at_m(rate_points - 1)
            } else {
                let idx = r_nodes
                    .partition_point(|&rv| rv <= s1_0.val())
                    .saturating_sub(1)
                    .min(rate_points - 2);
                let w = (s1_0 - r_nodes[idx]) / r_step;
                eval_at_m(idx) * (T::one() - w) + eval_at_m(idx + 1) * w
            };

            let total = det_npv + deflated0 * p0_t_star * npv_scale;
            total
                .all_lanes_finite()
                .then_some(total)
                .ok_or(StrippedStickyError::Numerical)
        })
    }
}

impl DatedStickyRatchetLeg<f64> {
    /// Longstaff–Schwartz (LSMC) Bermudan cancellable sticky/ratchet leg option valuation
    /// under [`DatedGsrModel<f64>`], giving the holder the right at each live fixing date $k \ge 1$
    /// to enter/cancel the remaining sticky/ratchet leg against `redemption_fee` (`0.0` for zero-cost
    /// cancellation option: $\max(\text{continuation}, \text{remaining\_leg} - \text{fee})$).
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
        let origin = model.reference_date();
        if num_paths < 16
            || !cancellation_fee.is_finite()
            || discount.reference_date() != origin
            || !dates.valid(market.as_of, origin)
        {
            return Err(StrippedStickyError::InvalidSimulation);
        }
        let last_pay = self.periods.last().unwrap().coupon.payment_date();
        let t_last = model.time_from_reference(last_pay.max(origin))?;
        let gsr = if t_last > model.forward_measure_time() {
            model.with_forward_measure_time(t_last)?
        } else {
            model.clone()
        };
        let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
        let npv_scale = 1.0 / disc_origin.at(dates.npv_date)?;
        let p0_t_star = discount.discount_factor(gsr.forward_measure_time());

        let (mut s1_0, mut s2_0) = self.resolve_initial_states(market)?;
        let mut det_npv = 0.0;
        let mut live_idx = 0;
        while live_idx < self.periods.len() {
            let p = &self.periods[live_idx];
            let fix = p.coupon.fixing_date();
            if fix <= market.as_of || fix <= origin {
                let fwd = p.coupon.value(market, 1.0, 1.0, 0.0)?.adjusted_fixing;
                let rate = p.payoff.coupon_rate(fwd, s1_0, s2_0);
                (s1_0, s2_0) = self.advance_states(s1_0, s2_0, rate);
                if dates.entitled(p.coupon.payment_date())
                    && p.coupon
                        .ex_coupon_date()
                        .is_none_or(|ex| ex > dates.settlement)
                {
                    det_npv += rate
                        * (p.notional * p.coupon.accrual_fraction())
                        * disc_npv.at(p.coupon.payment_date())?;
                }
                live_idx += 1;
            } else {
                break;
            }
        }
        let live = &self.periods[live_idx..];
        if live.is_empty() {
            return Ok(det_npv);
        }

        let n_steps = live.len();
        let mut fix_times = Vec::with_capacity(n_steps);
        let mut transitions = Vec::with_capacity(n_steps);
        let mut prev_t = 0.0;
        for p in live {
            let tf = gsr.time_from_reference(p.coupon.fixing_date())?;
            let (rho, sd) = gsr
                .standardized_transition(prev_t, tf)
                .ok_or(StrippedStickyError::InvalidDates)?;
            fix_times.push(tf);
            transitions.push((rho, sd));
            prev_t = tf;
        }

        // Forward pass: simulate paths storing `(z_{p, k}, s1_{p, k}, s2_{p, k}, coupon_deflated_{p, k}, fee_deflated_{p, k})`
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
            let mut s1 = s1_0;
            let mut s2 = s2_0;
            let mut step = 0;
            let mut block = 0_u32;
            while step < n_steps {
                let z4 = rng.normal4(path as u64, block);
                block += 1;
                for &eps in &z4 {
                    if step < n_steps {
                        let (rho, sd) = transitions[step];
                        z_curr = rho * z_curr + sd * eps;
                        let p = &live[step];
                        let fix = p.coupon.fixing_date();
                        let pay = p.coupon.payment_date();
                        z_mat[step][path] = z_curr;
                        s1_mat[step][path] = s1;
                        if is_two_lag {
                            s2_mat[step][path] = s2;
                        }

                        let fwd =
                            gsr.ibor_forward_rate(p.coupon.index(), market, fix, fix, z_curr)?;
                        let rate = p.payoff.coupon_rate(fwd, s1, s2);
                        (s1, s2) = self.advance_states(s1, s2, rate);

                        let p0_fix = disc_origin.at(fix)?;
                        let num_fix = gsr.numeraire(p0_fix, p0_t_star, fix_times[step], z_curr);
                        fee_deflated[step][path] = cancellation_fee / num_fix;
                        if dates.entitled(pay)
                            && p.coupon
                                .ex_coupon_date()
                                .is_none_or(|ex| ex > dates.settlement)
                        {
                            let zb_pay =
                                gsr.zerobond_at_dates(discount, discount_clock, fix, pay, z_curr)?;
                            cf_deflated[step][path] =
                                rate * (p.notional * p.coupon.accrual_fraction()) * zb_pay
                                    / num_fix;
                        }
                        step += 1;
                    }
                }
            }
        }

        // Backward LSMC induction for the holder's right to cancel remaining leg for `cancellation_fee`:
        // At step `k`, `cf_deflated[k]` is already F_{t_k}-measurable; regress strictly-future
        // `(rem_after, opt_val)` (`= 0` on the last step) on the quadratic basis in `(z, s1[, s2])`.
        let mut rem_after = vec![0.0_f64; num_paths];
        let mut opt_val = vec![0.0_f64; num_paths];

        for step in (0..n_steps).rev() {
            if step == n_steps - 1 {
                for path in 0..num_paths {
                    let ex_payoff = -fee_deflated[step][path] - cf_deflated[step][path];
                    if ex_payoff > 0.0 {
                        opt_val[path] = ex_payoff;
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
            let xtx = x_mat.transpose() * &x_mat + DMatrix::identity(n_basis, n_basis) * 1e-10;
            let lu = xtx.lu();
            let beta_rem = lu
                .solve(&(x_mat.transpose() * &y_rem))
                .unwrap_or_else(|| DVector::zeros(n_basis));
            let beta_opt = lu
                .solve(&(x_mat.transpose() * &y_opt))
                .unwrap_or_else(|| DVector::zeros(n_basis));

            for path in 0..num_paths {
                let row = x_mat.row(path);
                let est_rem_after = row.dot(&beta_rem.transpose());
                let est_cont_opt = row.dot(&beta_opt.transpose()).max(0.0);
                if -fee_deflated[step][path] - cf_deflated[step][path] - est_rem_after
                    > est_cont_opt
                {
                    opt_val[path] =
                        -fee_deflated[step][path] - cf_deflated[step][path] - rem_after[path];
                }
                rem_after[path] += cf_deflated[step][path];
            }
        }

        // Value of cancellable leg = E[rem_leg + opt_val] * P(0, T*) * npv_scale
        let mean_deflated: f64 = (0..num_paths)
            .map(|p| rem_after[p] + opt_val[p])
            .sum::<f64>()
            / (num_paths as f64);
        let pv = det_npv + mean_deflated * p0_t_star * npv_scale;
        pv.is_finite()
            .then_some(pv)
            .ok_or(StrippedStickyError::Numerical)
    }
}
