//! Shared internal helpers for convertible-bond domain analytics submodules.

use crate::cashflows::AccruedInterest;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;

#[inline]
pub(super) fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

pub(super) fn active_coupon_accrual(contract: &ResolvedConvertibleBond) -> Option<AccruedInterest> {
    contract
        .coupons
        .iter()
        .filter(|coupon| {
            contract.valuation_date >= coupon.accrual_start
                && contract.valuation_date < coupon.payment_date
                && coupon
                    .ex_coupon_date
                    .is_none_or(|ex| contract.valuation_date < ex)
        })
        .map(|coupon| {
            let accrued = crate::cashflows::accrued_interest(
                coupon,
                contract.valuation_date,
                contract.spec.spec.face_per_unit,
            );
            AccruedInterest {
                clean_price: 0.0,
                dirty_price: 0.0,
                ..accrued
            }
        })
        .reduce(|total, accrued| AccruedInterest {
            amount: total.amount + accrued.amount,
            fraction: total.fraction + accrued.fraction,
            clean_price: 0.0,
            dirty_price: 0.0,
        })
}

#[inline]
pub(super) fn analytics_spot(market: &ConvertibleMarketSnapshot) -> f64 {
    if market.cross_currency.is_some() {
        market.effective_spot()
    } else {
        market.spot
    }
}

#[inline]
pub(super) fn analytics_volatility(
    market: &ConvertibleMarketSnapshot,
    base_volatility: f64,
) -> f64 {
    if market.cross_currency.is_some() {
        market.effective_volatility(base_volatility)
    } else {
        base_volatility
    }
}

pub(super) fn log_price_ratio(numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    if ratio.is_finite() && ratio > 0.0 {
        ratio.ln()
    } else {
        numerator.ln() - denominator.ln()
    }
}
