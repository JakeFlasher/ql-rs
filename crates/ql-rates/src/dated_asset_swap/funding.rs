use super::*;
use ql_instruments::{DailySpreadAccrual, implied_daily_spread};

enum SpreadLaw<T: Real> {
    External {
        ann: Amount<T>,
        rates: Vec<(Amount<T>, T)>,
    },
    Compounded {
        coupon: Amount<T>,
        periods: Vec<(T, DailySpreadAccrual<T>)>,
    },
}

pub(super) struct FundingMark<T: Real> {
    gearing: T,
    bump: Amount<T>,
    spread: SpreadLaw<T>,
}

impl AssetSwapFundingLeg {
    pub(super) fn project<T: Real, F: YieldTermStructure<T> + ?Sized, E>(
        &self,
        market: &IndexMarket<'_, F>,
        dates: SwapValuationDates,
        gearing: T,
        spread: T,
        mut df: impl FnMut(Date) -> Result<T, DatedAssetSwapError>,
    ) -> Result<FundingMark<T>, ProjectedAssetSwapError<E>> {
        let live = gearing.val() != 0. || gearing.has_nonzero_derivative_lanes();
        let mut ann = Amount::zero();
        let mut rates = Vec::new();
        match self {
            Self::Ibor(coupons) => {
                for c in coupons
                    .iter()
                    .filter(|c| dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()))
                {
                    let a =
                        Amount::of(df(c.payment_date())?).times(T::from_f64(c.accrual_fraction()));
                    ann = ann + a;
                    if live {
                        rates.push((
                            a,
                            c.value(market, 1., T::one(), T::zero())
                                .map_err(DatedAssetSwapError::from)?
                                .fixing,
                        ));
                    }
                }
            }
            Self::Overnight(coupons)
                if coupons.first().is_some_and(|c| c.convention().daily_spread) =>
            {
                // Inside spread is part of every daily factor and is also geared.
                let mut periods = Vec::new();
                let (mut coupon, mut bump) = (Amount::zero(), Amount::zero());
                if live {
                    for c in coupons
                        .iter()
                        .filter(|c| dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()))
                    {
                        let disc = df(c.payment_date())?;
                        let period = c.daily_spread_accrual(market)?;
                        let value = period.cash_jet(spread)?.0;
                        coupon = coupon + Amount::of(disc).times(value);
                        bump = bump + Amount::of(disc).times(period.cash_change(spread, 0.0001)?);
                        periods.push((disc, period));
                    }
                }
                return Ok(FundingMark {
                    gearing,
                    bump,
                    spread: SpreadLaw::Compounded { coupon, periods },
                });
            }
            Self::Overnight(coupons) => {
                for c in coupons
                    .iter()
                    .filter(|c| dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()))
                {
                    let a =
                        Amount::of(df(c.payment_date())?).times(T::from_f64(c.accrual_fraction()));
                    ann = ann + a;
                    if live {
                        rates.push((
                            a,
                            c.value(market, 1., T::one(), T::zero())?
                                .effective_index_rate,
                        ));
                    }
                }
            }
        }
        Ok(FundingMark {
            gearing,
            bump: ann.times(T::from_f64(0.0001)),
            spread: SpreadLaw::External { ann, rates },
        })
    }
}
impl<T: Real> FundingMark<T> {
    pub(super) fn coupon_cash(&self, notional: Amount<T>, spread: T) -> Amount<T> {
        match &self.spread {
            SpreadLaw::External { ann, rates } => notional.funded(
                rates
                    .iter()
                    .map(|&(a, rate)| (a, rate, self.gearing))
                    .chain(std::iter::once((*ann, spread, T::one()))),
            ),
            SpreadLaw::Compounded { coupon, .. } => {
                notional.funded([(*coupon, self.gearing, T::one())])
            }
        }
    }

    pub(super) fn bps(&self, notional: Amount<T>) -> Amount<T> {
        match self.spread {
            SpreadLaw::External { .. } => notional * self.bump,
            SpreadLaw::Compounded { .. } => notional.funded([(self.bump, self.gearing, T::one())]),
        }
    }

    pub(super) fn fair_spread(
        &self,
        notional: Amount<T>,
        coupon_target: Amount<T>,
    ) -> AssetSwapFair<T> {
        let gear = self.gearing;
        let periods = match &self.spread {
            SpreadLaw::External { ann, .. } => {
                // Net coupons can be finite when the unit index and
                // spread components separately overflow in currency.
                if let Ok((index, slope)) = ql_ad::TapeScope::rollback_on_err(|| {
                    let index = self.coupon_cash(notional, T::zero());
                    let slope = notional * *ann;
                    (index.finite() && slope.finite())
                        .then_some((index, slope))
                        .ok_or(())
                }) {
                    return (coupon_target - index).root(slope, |_| true);
                }
                let unit = self.coupon_cash(Amount::of(T::one()), T::zero());
                return (coupon_target.over(notional.value()) - unit).root(*ann, |_| true);
            }
            SpreadLaw::Compounded { periods, .. } => periods,
        };
        use AssetSwapFair::{Inadmissible, Unidentifiable, Value};
        if periods.is_empty() || gear.val() == 0. {
            return Unidentifiable;
        }
        // Detach trial spreads, not the market at the final root. The unit
        // cash at the solution is fixed by the asset and principal exchanges,
        // independently of the trade's originally quoted spread.
        let target = if (notional.primal() * gear.val()).is_normal() {
            coupon_target.over(notional.times(gear).value()).value()
        } else {
            coupon_target.over(notional.value()).over(gear).value()
        };
        match implied_daily_spread(periods, target) {
            Ok(Some(root)) => Value(root),
            _ => Inadmissible,
        }
    }
}
