//! A global strike on the final annualized overnight rate, not on daily fixings.
use crate::dated_capfloor::{coupon_gap, coupon_option_price};
use crate::{DatedCapFloorStrike as Strike, OptionletError, OptionletModel};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, IndexMarket, OvernightCoupon, OvernightCouponError,
    SwapValuationDates,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OvernightOptionPosition {
    /// Underlying plus the floor and minus the cap (when present).
    Covered,
    /// A single cap or floor is long the option. A collar is long the floor, short the cap.
    Naked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OvernightVolInput {
    /// Annualized volatility of the aggregate rate, quoted at the last actual fixing date.
    Effective,
    /// Instantaneous volatility before accrual, with linear decay across the original fixing window.
    Instantaneous,
}

#[derive(Clone, Copy, Debug)]
pub struct OvernightOptionVol<'a, T: Real = f64> {
    pub model: OptionletModel<T>,
    pub input: OvernightVolInput,
    pub reference_date: Date,
    pub clock: &'a DayCounter,
}

#[derive(Debug, PartialEq, Error)]
pub enum OvernightOptionError {
    #[error("invalid global overnight option terms")]
    InvalidTerms,
    #[error("invalid settlement, reporting or volatility dates")]
    InvalidDates,
    #[error("unrepresentable global overnight option value")]
    InvalidValue,
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOvernightOption<T: Real = f64> {
    coupon: OvernightCoupon,
    notional: f64,
    gearing: T,
    spread: T,
    strikes: Strike<T>,
    position: OvernightOptionPosition,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightOptionCash<T: Real = f64> {
    /// None when the contractual bounds alone fix the cash amount.
    pub underlying_rate: Option<T>,
    /// True when no unresolved fixing is needed, including a fixed payoff.
    /// An unpublished fixing with zero model time is not a historical print.
    pub all_known: bool,
    pub rate: T,
    pub amount: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightOptionValue<T: Real = f64> {
    /// Absent if the investor does not own this coupon's cash.
    pub cash: Option<OvernightOptionCash<T>>,
    pub npv: T,
}

impl<T: Real> DatedOvernightOption<T> {
    /// Bounds apply to the net paid coupon rate. For a spread compounded daily,
    /// the quoted global model fixes its effective spread and requires unit gearing.
    pub fn new(
        coupon: OvernightCoupon,
        notional: f64,
        gearing: T,
        spread: T,
        strikes: Strike<T>,
        position: OvernightOptionPosition,
    ) -> Result<Self, OvernightOptionError> {
        if !strikes.valid_bound()
            || !notional.is_finite()
            || notional <= 0.
            || !gearing.all_lanes_finite()
            || gearing.val() == 0.
            || !spread.all_lanes_finite()
            || (coupon.convention().daily_spread
                && (gearing.val() != 1. || gearing.has_nonzero_derivative_lanes()))
        {
            return Err(OvernightOptionError::InvalidTerms);
        }
        Ok(Self {
            coupon,
            notional,
            gearing,
            spread,
            strikes,
            position,
        })
    }

    fn variance_horizon(
        &self,
        as_of: Date,
        vol: OvernightOptionVol<'_, T>,
    ) -> Result<Option<(Date, f64)>, OvernightOptionError> {
        let resets = self.coupon.resets();
        let first = resets[0].observation.fixing_date;
        let last = resets[resets.len() - 1].observation.fixing_date;
        if last <= as_of || last <= vol.reference_date {
            return Ok(None);
        }
        let time = |d| ql_curves::curve_time(vol.clock, vol.reference_date, d);
        let t1 = time(last);
        if !t1.is_finite() || t1 < 0. {
            return Err(OvernightOptionError::InvalidDates);
        }
        if t1 == 0. {
            return Ok(None);
        }
        if vol.input == OvernightVolInput::Effective {
            return Ok(Some((last, t1)));
        }
        let t0 = time(first);
        if !t0.is_finite() || t0 > t1 {
            return Err(OvernightOptionError::InvalidDates);
        }
        // Integrate squared linear decay from the volatility reference date.
        let t = crate::rfr_effective_variance_time(t0, t1, 1., crate::RfrRateType::BackwardLooking);
        Ok(Some((first.max(vol.reference_date.add_days(1)), t)))
    }

    /// Hypothetical cash, without payment entitlement. Payoff vol is looked up
    /// at the effective index strike. No vol or displaced-domain checks apply
    /// when the fixing is known or no modeled time remains.
    pub fn cash<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        vol: OvernightOptionVol<'_, T>,
        lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<OvernightOptionCash<T>, OvernightOptionError> {
        TapeScope::rollback_on_err(|| self.cash_inner(market, vol, lookup))
    }

    fn cash_inner<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        vol: OvernightOptionVol<'_, T>,
        mut lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<OvernightOptionCash<T>, OvernightOptionError> {
        let cash = |rate| {
            crate::rfr::overnight_amount(rate, self.coupon.accrual_fraction(), self.notional)
        };
        let covered = self.position == OvernightOptionPosition::Covered;
        let shared = self.strikes.common_strike();
        if covered && let Some(floor) = shared {
            let amount = cash(floor);
            if !amount.all_lanes_finite() {
                return Err(OvernightOptionError::InvalidValue);
            }
            return Ok(OvernightOptionCash {
                underlying_rate: None,
                all_known: true,
                rate: floor,
                amount,
            });
        }
        let (plain, all_known) =
            self.coupon
                .value_with_status(market, 1., self.gearing, self.spread)?;
        let horizon = if all_known {
            None
        } else {
            self.variance_horizon(market.as_of, vol)?
        };
        let rate = plain.rate;
        let forward = plain.effective_index_rate;
        let spread = plain.effective_spread;
        let gear = self.gearing;
        let paid_gap = |strike: T| {
            // The coupon already retains sub-ulp compound growth when its
            // outside spread nearly cancels the index. Otherwise combine
            // spread and strike with the fixing before rounding.
            if rate.val().abs() < 1e-8 * spread.val().abs() {
                rate - strike
            } else {
                coupon_gap(gear, forward, spread, strike)
            }
        };
        let mut option = |strike: T, gap: T, cap: bool| -> Result<_, OvernightOptionError> {
            let Some((date, t)) = horizon else {
                let v = (if cap { gap } else { -gap }).max_val(T::zero());
                return Ok((v, T::zero(), T::zero()));
            };
            let k = (strike - spread) / gear;
            if !k.all_lanes_finite() {
                return Err(OvernightOptionError::InvalidTerms);
            }
            let sigma = lookup(date, k)?;
            let price = |scale| {
                coupon_option_price(
                    vol.model,
                    forward,
                    k,
                    gear,
                    Some(gap),
                    t,
                    sigma,
                    scale,
                    cap == (gear.val() > 0.),
                )
            };
            let value = price(gear.abs())?;
            // In the far tail only the cash-scaled premium may survive.
            let extra = if !value.val().is_normal()
                && sigma.val() > 0.
                && self.notional * self.coupon.accrual_fraction() > 1.
            {
                let (annuity, remainder) = crate::capfloor::option_factors(
                    self.notional,
                    self.coupon.accrual_fraction(),
                    T::one(),
                    gear.abs(),
                );
                price(annuity)? * remainder - cash(value)
            } else {
                T::zero()
            };
            Ok((value, extra, sigma))
        };
        // At binding strikes value the opposite option against the bound.
        let (option_rate, extra) = match self.strikes {
            Strike::Cap(k) | Strike::Floor(k) => {
                let cap = matches!(self.strikes, Strike::Cap(_));
                let gap = paid_gap(k);
                let sign = if cap { 1. } else { -1. };
                let binding = covered && gap.val() * sign > 0.;
                let base = if binding { k } else { rate };
                if covered && horizon.is_none() {
                    (base, T::zero())
                } else {
                    let (v, extra, _) = option(k, gap, cap != binding)?;
                    if covered {
                        (base - v * sign, -extra * sign)
                    } else {
                        (v, extra)
                    }
                }
            }
            Strike::Collar { cap, floor } => {
                let lo = paid_gap(floor);
                let hi = paid_gap(cap);
                // A naked collar with a common strike pays K minus the
                // coupon. Compare like option sides for independent smile risk.
                let common = shared.is_some();
                let below = (covered || common) && lo.val() < 0.;
                let above = (covered && hi.val() > 0.) || (common && !below);
                let base = if common {
                    -lo
                } else if below {
                    floor
                } else if above {
                    cap
                } else if covered {
                    rate
                } else {
                    T::zero()
                };
                if (covered || common) && horizon.is_none() {
                    (base, T::zero())
                } else {
                    let (put, left, vl) = option(floor, lo, below)?;
                    let (call, right, vu) = option(cap, hi, !above)?;
                    if let Some((_, t)) = horizon
                        && let Some(spread) = narrow_call_spread(
                            vol.model,
                            forward,
                            gear,
                            lo,
                            cap - floor,
                            t,
                            [vl, vu],
                        )
                    {
                        ((if covered { floor } else { -lo }) + spread, T::zero())
                    } else {
                        (base + (put - call), left - right)
                    }
                }
            }
        };
        let amount = cash(option_rate) + extra;
        if !option_rate.all_lanes_finite() || !amount.all_lanes_finite() {
            return Err(OvernightOptionError::InvalidValue);
        }
        Ok(OvernightOptionCash {
            underlying_rate: Some(rate),
            all_known,
            rate: option_rate,
            amount,
        })
    }

    /// PV to the coupon holder at the reporting date; settled/ex-coupon cash
    /// is excluded before any fixing, discount factor or volatility is needed.
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        vol: OvernightOptionVol<'_, T>,
        lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<OvernightOptionValue<T>, OvernightOptionError> {
        if !dates.valid(market.as_of, discount.reference_date()) {
            return Err(OvernightOptionError::InvalidDates);
        }
        let pay = self.coupon.payment_date();
        if !dates.entitled_coupon(pay, self.coupon.ex_coupon_date()) {
            return Ok(OvernightOptionValue {
                cash: None,
                npv: T::zero(),
            });
        }
        TapeScope::rollback_on_err(|| {
            let cash = self.cash_inner(market, vol, lookup)?;
            let npv = cash.amount
                * CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(pay)?;
            if !npv.all_lanes_finite() {
                return Err(OvernightOptionError::InvalidValue);
            }
            Ok(OvernightOptionValue {
                cash: Some(cash),
                npv,
            })
        })
    }
}

// A narrow call spread is an integral of cash digitals along the line
// between quotes. Include the vega term for distinct smile sensitivities.
fn narrow_call_spread<T: Real>(
    law: OptionletModel<T>,
    forward: T,
    gear: T,
    lo: T,
    width: T,
    t: f64,
    [vl, vu]: [T; 2],
) -> Option<T> {
    let s = vl.val().min(vu.val()) * t.sqrt();
    let ds = (vu.val() - vl.val()).abs() * t.sqrt();
    if s <= 0. || ds > 0.001 * s.min(1.) {
        return None;
    }
    let level = match law {
        OptionletModel::Normal => gear,
        OptionletModel::ShiftedLognormal { shift } => gear * (forward + shift),
    };
    // Bound the change in normalized moneyness and log volatility.
    let w = level.val().abs() * s;
    if !w.is_normal()
        || width.val() > 0.001 * w
        || lo.val().abs() > 6. * w
        || matches!(law, OptionletModel::ShiftedLognormal { .. })
            && (lo.val().abs() + width.val()) > 0.5 * level.val().abs()
    {
        return None;
    }
    let sign = gear.val().signum();
    let slope = (vu - vl) * t.sqrt();
    let rule = ql_math::quadrature::gauss_legendre(4);
    let mut value = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let u = (1. + node) * 0.5;
        let sd = vl * t.sqrt() + slope * u;
        let x = (lo - width * u) / level;
        let (d1, d2) = match law {
            OptionletModel::Normal => (x / sd, x / sd),
            OptionletModel::ShiftedLognormal { .. } => {
                let d = -(-x).ln_1p() / sd;
                (d + sd * 0.5, d - sd * 0.5)
            }
        };
        value +=
            (width * (d2 * sign).norm_cdf() - slope * level.abs() * d1.norm_pdf()) * (0.5 * weight);
    }
    Some(value)
}
