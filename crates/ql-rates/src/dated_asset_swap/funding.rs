use super::*;
use ql_instruments::{DailySpreadAccrual, implied_daily_spread};

enum SpreadLaw<T: Real> {
    External {
        ann: Amount<T>,
        base: Amount<T>,
    },
    Compounded {
        gearing: T,
        periods: Vec<(T, DailySpreadAccrual<T>)>,
    },
}

pub(super) struct FundingMark<T: Real> {
    pub(super) coupon: Amount<T>,
    pub(super) bump: Amount<T>,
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
        let (mut ann, mut index) = (Amount::zero(), Amount::zero());
        match self {
            Self::Ibor(coupons) => {
                for c in coupons.iter().filter(|c| dates.entitled(c.payment_date())) {
                    let a =
                        Amount::of(df(c.payment_date())?).times(T::from_f64(c.accrual_fraction()));
                    ann = ann + a;
                    if live {
                        index = index
                            + a.times(gearing).times(
                                c.value(market, 1., T::one(), T::zero())
                                    .map_err(DatedAssetSwapError::from)?
                                    .fixing,
                            );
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
                    for c in coupons.iter().filter(|c| dates.entitled(c.payment_date())) {
                        let disc = df(c.payment_date())?;
                        let period = c.daily_spread_accrual(market)?;
                        let value = period.cash_jet(spread)?.0;
                        coupon = coupon + Amount::of(disc).times(value);
                        bump = bump + Amount::of(disc).times(period.cash_change(spread, 0.0001)?);
                        periods.push((disc, period));
                    }
                }
                return Ok(FundingMark {
                    coupon: coupon.times(gearing),
                    bump: bump.times(gearing),
                    spread: SpreadLaw::Compounded { gearing, periods },
                });
            }
            Self::Overnight(coupons) => {
                for c in coupons.iter().filter(|c| dates.entitled(c.payment_date())) {
                    let a =
                        Amount::of(df(c.payment_date())?).times(T::from_f64(c.accrual_fraction()));
                    ann = ann + a;
                    if live {
                        index = index
                            + a.times(gearing).times(
                                c.value(market, 1., T::one(), T::zero())?
                                    .effective_index_rate,
                            );
                    }
                }
            }
        }
        Ok(FundingMark {
            coupon: ann.times(spread) + index,
            bump: ann.times(T::from_f64(0.0001)),
            spread: SpreadLaw::External { ann, base: index },
        })
    }
}
impl<T: Real> FundingMark<T> {
    pub(super) fn fair_spread(
        &self,
        notional: Amount<T>,
        coupon_target: Amount<T>,
    ) -> AssetSwapFair<T> {
        let (periods, gear) = match &self.spread {
            SpreadLaw::External { ann, base } => {
                return (coupon_target - notional * *base).root(notional * *ann, |_| true);
            }
            SpreadLaw::Compounded { gearing, periods } => (periods, *gearing),
        };
        use AssetSwapFair::{Inadmissible, Unidentifiable, Value};
        if periods.is_empty() || gear.val() == 0. {
            return Unidentifiable;
        }
        // Detach trial spreads, not the market at the final root. The unit
        // cash at the solution is fixed by the asset and principal exchanges,
        // independently of the trade's originally quoted spread.
        let target = coupon_target.over(notional.value()).over(gear).value();
        match implied_daily_spread(periods, target) {
            Ok(Some(root)) => Value(root),
            _ => Inadmissible,
        }
    }
}
