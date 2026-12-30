//! Shared internal helpers for convertible-bond domain analytics submodules.

use crate::contract::IssuerCallWindow;
use crate::errors::CbPricingError;
use crate::events::{EventKind, ResolvedEvent};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ClauseOwner, ResolvedConvertibleBond, clause_owner};

pub(super) use super::evaluate_cb_unified_contract_analytics_bridge as validated_bridge;

#[inline]
pub(super) fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

// Compare monetary amounts as quoted, including one-fen differences such as
// 10.01 - 10.00. Outside the decimal ledger, sum before rounding to f64.
pub(super) fn cash_products<const N: usize, const K: usize>(legs: [[f64; K]; N]) -> f64 {
    use crate::governance::{ExactRatio, inst_decimal};
    let exact = || {
        let mut credits = ExactRatio::integer(0);
        let mut debits = ExactRatio::integer(0);
        for factors in legs {
            let mut negative = false;
            let mut amount = ExactRatio::integer(1);
            for x in factors {
                negative ^= x < 0.0;
                amount = amount.times(&inst_decimal(x.abs())?)?;
            }
            let side = if negative { &mut debits } else { &mut credits };
            *side = side.plus(&amount)?;
        }
        let negative = credits.checked_cmp(&debits)?.is_lt();
        let delta = if negative {
            debits.minus(&credits)?
        } else {
            credits.minus(&debits)?
        };
        let magnitude = delta.numerator as f64 / delta.denominator as f64;
        Ok::<_, CbPricingError>(if negative { -magnitude } else { magnitude })
    };
    exact().unwrap_or_else(|_| {
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        <f64 as ql_ad::Real>::sum_products(&legs.map(|x| (one, x)))
    })
}

/// Terminal breach, continuous touch and survival. Distance is positive on
/// the live side. For an upper barrier both log distance and drift reverse.
pub(super) fn barrier_probabilities<T: ql_ad::Real>(
    distance: T,
    log_drift: f64,
    sigma: f64,
    years: f64,
) -> Result<(T, T, T), CbPricingError> {
    let drift = log_drift * years;
    let width = sigma * years.sqrt();
    if !distance.val().is_finite() || !drift.is_finite() || !width.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    if width == 0. {
        let terminal = T::from_f64(f64::from(distance.val() + drift <= 0.));
        let hit = if distance.val() <= 0. {
            T::one()
        } else {
            terminal
        };
        return Ok((terminal, hit, T::one() - hit));
    }
    if distance.val() <= 0. {
        return Ok((
            (-(distance + drift) / width).norm_cdf(),
            T::one(),
            T::zero(),
        ));
    }
    let (hit, survival, terminal, _) = ql_instruments::single_barrier_probabilities(
        distance,
        T::from_f64(drift),
        T::from_f64(width),
        T::zero(),
        false,
    );
    Ok((terminal, hit, survival))
}

pub(super) fn upcoming_events(
    contract: &ResolvedConvertibleBond,
) -> impl Iterator<Item = &ResolvedEvent> {
    contract
        .live_events()
        .iter()
        .take_while(|e| !matches!(e.kind, EventKind::Default | EventKind::MandatoryConversion))
}

/// Read scenario quotes from the spec. Only a live event can establish
/// eligibility, and its own terms take precedence over overlapping windows.
pub(super) fn reported_call(
    contract: &ResolvedConvertibleBond,
) -> Result<(Option<&IssuerCallWindow>, Option<&ResolvedEvent>), CbPricingError> {
    let today = contract.valuation_date;
    let calls = &contract.spec.spec.issuer_calls;
    let current = |call: &&IssuerCallWindow| today >= call.start_date && today <= call.end_date;
    if let Some(event) = upcoming_events(contract)
        .take_while(|e| e.date == today)
        .find(|e| matches!(e.kind, EventKind::IssuerCall { .. }))
        && let ClauseOwner::Call(i) = clause_owner(contract, event)?
        && let Some(call) = calls.get(i).filter(current)
    {
        return Ok((Some(call), Some(event)));
    }
    Ok((calls.iter().find(current).or_else(|| calls.first()), None))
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

// Annual effective yield of the dated cash amounts at the supplied price.
pub(super) fn solve_yield(price: f64, cashflows: &[(f64, f64)]) -> Option<f64> {
    if cashflows.is_empty() || !price.is_finite() || price <= 0.0 {
        return None;
    }
    let horizon = cashflows
        .iter()
        .map(|(time, _)| *time)
        .filter(|time| time.is_finite() && *time > 0.0)
        .max_by(f64::total_cmp)?;
    let mut objective = |u: f64| {
        cashflows
            .iter()
            .map(|(time, cash)| *cash * (-u * *time).exp())
            .sum::<f64>()
            - price
    };
    let mut low_u = 0.05_f64.ln();
    let mut high_u = 6.0_f64.ln();
    let mut low = objective(low_u);
    let mut high = objective(high_u);
    let mut width = high_u - low_u;
    let mut iterations = 0;
    while low.is_finite() && high.is_finite() && low * high > 0.0 && iterations < 64 {
        if low > 0.0 && high > 0.0 {
            let next = (high_u + width).min(40.0);
            if next == high_u {
                break;
            }
            high_u = next;
            high = objective(high_u);
        } else if low < 0.0 && high < 0.0 {
            let next = (low_u - width).max(-20.0);
            if next == low_u {
                break;
            }
            low_u = next;
            low = objective(low_u);
        } else {
            break;
        }
        width *= 2.0;
        iterations += 1;
    }
    if !low.is_finite() || !high.is_finite() || low * high > 0.0 {
        return None;
    }
    let root = ql_math::brent_solve(&mut objective, low_u, high_u, 1e-13, 300).ok()?;
    if !root.is_finite() {
        return None;
    }
    let yield_rate = root.exp() - 1.0;
    // Financial plausibility bound and a post-solve residual check.  The
    // latter catches roots returned near a pole when cashflows are almost
    // coincident with the valuation date.
    // Keep the legacy short-horizon analytical quote available for callers
    // that explicitly request it; the ETL engine marks these observations as
    // NearMaturityOrUnboundedYtm and excludes them from calibration/metrics.
    // Explosive short-horizon values therefore never reach Gold.
    if horizon < 5.0 / 365.0 {
        return yield_rate.is_finite().then_some(yield_rate);
    }
    if !yield_rate.is_finite() || yield_rate.abs() > 5.0 {
        return None;
    }
    let residual = objective(root).abs();
    let scale = price.max(1.0);
    (residual.is_finite() && residual <= 1e-8 * scale).then_some(yield_rate)
}
