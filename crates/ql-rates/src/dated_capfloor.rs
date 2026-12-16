//! Options on individual term-IBOR coupons. A collar is long the cap and
//! short the floor; it is not a bounded floating coupon.
use crate::{OptionletError, OptionletModel};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, IborCoupon, IborCouponError, IborTiming, IndexMarket,
    SwapValuationDates,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedCapFloorStrike<T: Real = f64> {
    Cap(T),
    Floor(T),
    Collar { cap: T, floor: T },
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCapFloorlet<T: Real = f64> {
    pub coupon: IborCoupon,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    /// Strikes on the geared coupon rate, including its spread.
    pub strikes: DatedCapFloorStrike<T>,
    /// Optional adjustment to the *forward fixing*. Independent of payoff volatility.
    pub timing: Option<IborTiming<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCapFloor<T: Real = f64> {
    lets: Vec<DatedCapFloorlet<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCapFloorletValue<T: Real = f64> {
    /// Adjusted index fixing, or None when the payment is not owned.
    pub forward: Option<T>,
    pub npv: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCapFloorValue<T: Real = f64> {
    pub npv: T,
    /// Includes zero entries for expired or ex-coupon payments, in input order.
    pub optionlets: Vec<DatedCapFloorletValue<T>>,
}

#[derive(Debug, Error, PartialEq)]
pub enum DatedCapFloorError {
    #[error("invalid dated floating option terms")]
    InvalidTerms,
    #[error("invalid settlement, reporting or volatility expiry time")]
    InvalidDates,
    #[error("invalid discount factor or nonfinite option price")]
    InvalidValue,
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

impl<T: Real> DatedCapFloor<T> {
    /// A long option leg on one index; strikes and floating terms may vary by coupon.
    pub fn new(lets: Vec<DatedCapFloorlet<T>>) -> Result<Self, DatedCapFloorError> {
        if lets.is_empty()
            || lets.iter().any(|row| {
                row.coupon.index() != lets[0].coupon.index()
                    || !row.notional.is_finite()
                    || row.notional <= 0.
                    || !row.gearing.all_lanes_finite()
                    || row.gearing.val() == 0.
                    || !row.spread.all_lanes_finite()
                    || match row.strikes {
                        DatedCapFloorStrike::Cap(k) | DatedCapFloorStrike::Floor(k) => {
                            !k.all_lanes_finite()
                        }
                        DatedCapFloorStrike::Collar { cap, floor } => {
                            !cap.all_lanes_finite() || !floor.all_lanes_finite()
                        }
                    }
            })
        {
            return Err(DatedCapFloorError::InvalidTerms);
        }
        Ok(Self { lets })
    }
    pub fn optionlets(&self) -> &[DatedCapFloorlet<T>] {
        &self.lets
    }

    /// PV to the option holder at the reporting date. Settlement controls
    /// payment entitlement, the market as-of controls historical observations.
    /// For live fixings strictly beyond both as-of and volatility reference,
    /// query annual volatility at each actual fixing date and effective index
    /// strike. Past/today observations have no remaining payoff variance.
    #[allow(clippy::too_many_arguments)]
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: OptionletModel<T>,
        vol_reference: Date,
        vol_clock: &DayCounter,
        mut vol: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedCapFloorValue<T>, DatedCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let origin = discount.reference_date();
            if !dates.valid(market.as_of, origin) {
                return Err(DatedCapFloorError::InvalidDates);
            }
            let mut discounting = None;
            let mut optionlets = Vec::with_capacity(self.lets.len());
            let mut npv = T::zero();
            for row in &self.lets {
                let c = &row.coupon;
                if !dates.entitled(c.payment_date())
                    || c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement)
                {
                    optionlets.push(DatedCapFloorletValue {
                        forward: None,
                        npv: T::zero(),
                    });
                    continue;
                }
                let disc = match &mut discounting {
                    Some(disc) => disc,
                    None => discounting.insert(CashflowDiscount::new(
                        discount,
                        discount_clock,
                        dates.npv_date,
                    )?),
                };
                let factor = disc.at(c.payment_date())?;
                let fixing = c.fixing_date();
                let forward = c
                    .value_with_timing(market, 1., T::one(), T::zero(), row.timing)?
                    .adjusted_fixing;
                let expiry = if fixing > vol_reference && fixing > market.as_of {
                    let t = vol_clock.year_fraction(vol_reference, fixing, None, None);
                    if !t.is_finite() || t < 0. {
                        return Err(DatedCapFloorError::InvalidDates);
                    }
                    t
                } else {
                    0.
                };
                let mut leg = |strike: T, is_cap: bool| -> Result<T, DatedCapFloorError> {
                    if expiry == 0. {
                        // A fixed payment has no model support restriction.
                        let rate = row.gearing.mul_add(forward, row.spread);
                        return Ok(
                            (if is_cap { rate - strike } else { strike - rate }).max_val(T::zero())
                        );
                    }
                    let k = (strike - row.spread) / row.gearing;
                    if !k.all_lanes_finite() {
                        return Err(DatedCapFloorError::InvalidTerms);
                    }
                    let sigma = vol(fixing, k)?;
                    Ok(row.gearing.abs()
                        * model.unit_price(
                            forward,
                            k,
                            expiry,
                            sigma,
                            is_cap == (row.gearing.val() > 0.),
                        )?)
                };
                let unit = match row.strikes {
                    DatedCapFloorStrike::Cap(k) => leg(k, true)?,
                    DatedCapFloorStrike::Floor(k) => leg(k, false)?,
                    DatedCapFloorStrike::Collar { cap, floor } => {
                        leg(cap, true)? - leg(floor, false)?
                    }
                };
                let pv = unit * (c.accrual_fraction() * row.notional) * factor;
                npv += pv;
                if !pv.all_lanes_finite() || !npv.all_lanes_finite() {
                    return Err(DatedCapFloorError::InvalidValue);
                }
                optionlets.push(DatedCapFloorletValue {
                    forward: Some(forward),
                    npv: pv,
                });
            }
            Ok(DatedCapFloorValue { npv, optionlets })
        })
    }
}
