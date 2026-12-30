//! Options on individual term-IBOR coupons. A collar is long the cap and
//! short the floor; it is not a bounded floating coupon.
use crate::{OptionletError, OptionletModel};
use ql_ad::{Real, ScaledJetCoeff};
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

impl<T: Real> DatedCapFloorStrike<T> {
    // A shared bound fixes a covered coupon. Equal levels with different
    // strike risks still require both options.
    pub(super) fn common_strike(self) -> Option<T> {
        match self {
            Self::Collar { cap, floor } if cap.same_value_and_risk(&floor) => Some(cap),
            _ => None,
        }
    }

    // A bounded coupon requires ordered strikes. A standalone cap minus
    // floor can be traded at any two finite strikes.
    pub(super) fn valid_bound(self) -> bool {
        match self {
            Self::Cap(k) | Self::Floor(k) => k.all_lanes_finite(),
            Self::Collar { cap, floor } => {
                cap.all_lanes_finite() && floor.all_lanes_finite() && floor.val() <= cap.val()
            }
        }
    }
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

impl<T: Real> DatedCapFloorlet<T> {
    // Keep the gearing, payment adjustment and notional in one cash
    // calculation. A rate or an index-equivalent gap alone can underflow.
    pub(super) fn discounted_gap(&self, forward: T, shift: T, strike: T, discount: T) -> T {
        let w = ScaledJetCoeff::from_f64(self.notional) * self.coupon.accrual_fraction();
        T::sum_products(&[
            (w, [discount, self.gearing, forward]),
            (w, [discount, self.gearing, shift]),
            (w, [discount, self.spread, T::one()]),
            (-w, [discount, strike, T::one()]),
        ])
    }

    pub(super) fn fixed_price(&self, forward: T, discount: T) -> T {
        let gap = |k| self.discounted_gap(forward, T::zero(), k, discount);
        let call = |k| gap(k).max_val(T::zero());
        let put = |k| (-gap(k)).max_val(T::zero());
        match self.strikes {
            st if let Some(k) = st.common_strike() => gap(k),
            DatedCapFloorStrike::Cap(k) => call(k),
            DatedCapFloorStrike::Floor(k) => put(k),
            DatedCapFloorStrike::Collar { cap, floor } => call(cap) - put(floor),
        }
    }

    fn live_price(
        &self,
        model: OptionletModel<T>,
        forward: T,
        expiry: f64,
        factor: T,
        vol: &mut impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<T, DatedCapFloorError> {
        let (cash, remaining) = crate::capfloor::option_factors(
            self.notional,
            self.coupon.accrual_fraction(),
            factor,
            self.gearing.abs(),
        );
        let mut parity = T::zero();
        let mut leg = |strike: T, is_cap: bool| -> Result<T, DatedCapFloorError> {
            let k = (strike - self.spread) / self.gearing;
            if !k.all_lanes_finite() {
                return Err(DatedCapFloorError::InvalidTerms);
            }
            let sigma = vol(self.coupon.fixing_date(), k)?;
            let gap = option_gap(self.gearing, forward, self.spread, strike, k);
            // Match option sides before adding put-call parity. Keep
            // both smile lookups and their independent risk lanes.
            let pair = !is_cap
                && matches!(
                    self.strikes,
                    DatedCapFloorStrike::Collar { cap, floor } if cap.val() == floor.val()
                        && (sigma.val() > 0. || cap.same_value_and_risk(&floor))
                );
            let positive = self.gearing.val() > 0.;
            if pair {
                parity = self.discounted_gap(forward, T::zero(), strike, factor);
            }
            Ok(coupon_option_price(
                model,
                forward,
                k,
                self.gearing,
                gap,
                expiry,
                sigma,
                cash,
                (is_cap || pair) == positive,
            )?)
        };
        let option = match self.strikes {
            DatedCapFloorStrike::Cap(k) => leg(k, true)?,
            DatedCapFloorStrike::Floor(k) => leg(k, false)?,
            DatedCapFloorStrike::Collar { cap, floor } => leg(cap, true)? - leg(floor, false)?,
        };
        Ok(option * remaining + parity)
    }
}

// Keep the unrounded coupon gap when mapping the strike to the index.
pub(super) fn coupon_gap<T: Real>(gearing: T, forward: T, spread: T, strike: T) -> T {
    let w = ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[
        (w, [gearing, forward]),
        (w, [spread, T::one()]),
        (-w, [strike, T::one()]),
    ])
}

// A small spread can disappear when the index strike rounds to the forward.
pub(super) fn option_gap<T: Real>(
    gearing: T,
    forward: T,
    spread: T,
    strike: T,
    index_strike: T,
) -> Option<T> {
    ((forward.val() - index_strike.val()).abs()
        <= (1e-6 * forward.val().abs()).max(f64::MIN_POSITIVE)
        && (spread.val() != 0. || gearing.val().abs() != 1.))
        .then(|| coupon_gap(gearing, forward, spread, strike))
}

// Keep the smile lookup in index units. If the paid coupon gap would lose
// precision there, price in larger rate units and divide the annuity by them.
#[allow(clippy::too_many_arguments)]
pub(super) fn coupon_option_price<T: Real>(
    model: OptionletModel<T>,
    forward: T,
    strike: T,
    gearing: T,
    paid_gap: Option<T>,
    time: f64,
    vol: T,
    cash: T,
    call: bool,
) -> Result<T, OptionletError> {
    let scale = gearing.val().abs();
    if let Some(gap) = paid_gap
        && scale > 1.
        && gap.val() != 0.
        && (gap.val() / scale).abs() < f64::MIN_POSITIVE
        && (cash.val() / scale).is_normal()
        && (forward.val() * scale).is_finite()
    {
        let (model, vol) = match model {
            OptionletModel::Normal => (model, vol * scale),
            OptionletModel::ShiftedLognormal { shift } => (
                OptionletModel::ShiftedLognormal {
                    shift: shift * scale,
                },
                vol,
            ),
        };
        let f = forward * scale;
        let d = gap / (gearing / scale);
        return model.discounted_price(f, f - d, Some(d), time, vol, cash / scale, call);
    }
    let gap = paid_gap.map(|d| d / gearing);
    model.discounted_price(forward, strike, gap, time, vol, cash, call)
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
            let mut total = ql_math::sample_moments::OrderedRiskSum::default();
            let mut signed = false;
            for row in &self.lets {
                let c = &row.coupon;
                if !dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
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
                let pv = if expiry == 0. {
                    row.fixed_price(forward, factor)
                } else {
                    row.live_price(model, forward, expiry, factor, &mut vol)?
                };
                if !pv.all_lanes_finite() {
                    return Err(DatedCapFloorError::InvalidValue);
                }
                signed |= pv.val() < 0.;
                total.add(pv);
                optionlets.push(DatedCapFloorletValue {
                    forward: Some(forward),
                    npv: pv,
                });
            }
            let npv = if signed {
                total.value()
            } else {
                total.uncompensated_value()
            };
            if !npv.all_lanes_finite() {
                return Err(DatedCapFloorError::InvalidValue);
            }
            Ok(DatedCapFloorValue { npv, optionlets })
        })
    }
}
