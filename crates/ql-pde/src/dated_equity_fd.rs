//! Dated cash-dividend vanilla options with deterministic carry and calendar-time variance.
use crate::hhw_fd::{BlackInputs, price_dated_black};
use crate::{
    HhwCashDividend, HhwDynamics, HhwExercise, HhwFdConfig, HhwFdValue, HhwOption, PdeError,
};
use ql_curves::{DiscountCurve, YieldTermStructure};
pub use ql_instruments::dated_equity_market::*;
use ql_time::{Date, DayCounter};
impl From<DatedEquityMarketError> for PdeError {
    fn from(e: DatedEquityMarketError) -> Self {
        Self::InvalidParameters(e.0)
    }
}
/// Price and spatial spot Greeks on the shared reduced HHW mesh. Physical time
/// is ACT/365F; every interval uses its own dated DF ratios and variance increment.
/// Escrowed theta is not reported (the diffusing state is not the quoted spot).
pub fn price_dated_equity(
    market: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    cfg: &HhwFdConfig,
) -> Result<HhwFdValue, PdeError> {
    let a = o.valuation;
    let end = o.maturity;
    let time = |d: Date| (i64::from(d.days()) - i64::from(a.days())) as f64 / 365.;
    let expiry = time(end);
    let amounts = o.active_cash()?;
    let mut dates = vec![a, end];
    dates.extend(amounts.iter().map(|&(d, _)| d));
    let mut berm = Vec::new();
    let exercise = match o.exercise {
        EquityExercise::European => HhwExercise::European,
        EquityExercise::American { from } => {
            dates.push(a.max(from));
            HhwExercise::American {
                from: time(a.max(from)),
            }
        }
        EquityExercise::Bermudan(ds) => {
            for &d in ds.iter().filter(|d| **d >= a) {
                dates.push(d);
                berm.push(time(d));
            }
            HhwExercise::Bermudan(&berm)
        }
    };
    let clocks = [
        market.risk_free.clock(),
        market.carry.clock(),
        market.variance.clock(),
    ];
    // On clocks with nonuniform calendar-day increments, keep each actual day
    // so intra-interval carry/variance is not silently changed at a leap/roll.
    if clocks
        .iter()
        .any(|c| !matches!(c, DayCounter::Act360 | DayCounter::Act365Fixed))
    {
        if i64::from(end.days()) - i64::from(a.days()) > 1_000_000 {
            return Err(PdeError::InvalidGrid);
        }
        dates.extend((a.days()..end.days()).map(Date::from_days));
    }
    for knots in [
        market.risk_free.knot_dates(),
        market.carry.knot_dates(),
        market.variance.knot_dates(),
    ] {
        dates.extend(knots.iter().copied().filter(|d| a < *d && *d < end));
    }
    dates.sort_unstable();
    dates.dedup();
    let ts: Vec<_> = dates.iter().map(|&d| time(d)).collect();
    let normalized = |c: &EquityDiscountCurve| -> Result<DiscountCurve, PdeError> {
        c.relative_discount(a, a)?;
        if dates.len() == 1 {
            return Ok(DiscountCurve::new(a, vec![1.], vec![1.]));
        }
        let factors = dates[1..]
            .iter()
            .map(|&d| c.relative_discount(a, d))
            .collect::<Result<Vec<_>, _>>()?;
        DiscountCurve::try_new(a, ts[1..].to_vec(), factors)
            .map_err(|_| PdeError::InvalidParameters("equity discount rescaling"))
    };
    let risk = normalized(&market.risk_free)?;
    let carry = normalized(&market.carry)?;
    let variance = dates
        .iter()
        .map(|&d| market.variance.total_variance(d))
        .collect::<Result<Vec<_>, _>>()?;
    if variance.windows(2).any(|w| w[0] > w[1]) {
        return Err(PdeError::InvalidParameters("decreasing equity variance"));
    }
    let avg = if expiry == 0. {
        0.
    } else {
        (variance[variance.len() - 1] - variance[0]) / expiry
    };
    let variance_rate = |t: f64, _: f64| {
        let i = ts.partition_point(|s| *s <= t);
        (variance[i] - variance[i - 1]) / (ts[i] - ts[i - 1])
    };
    let escrow = o.model == EquityDividendModel::Escrowed;
    let cash: Vec<_> = amounts
        .iter()
        .filter(|_| !escrow)
        .map(|&(d, amount)| HhwCashDividend {
            time: time(d),
            amount,
        })
        .collect();
    // Present-value suffixes; a same-date exercise sees the reserve cum cash.
    let mut suffix = Vec::new();
    let mut pv = 0.;
    if escrow {
        for &(d, amount) in amounts.iter().rev() {
            let t = time(d);
            pv += amount * (risk.discount_factor(t) / carry.discount_factor(t));
            if !pv.is_finite() {
                return Err(PdeError::InvalidParameters("equity dividend reserve"));
            }
            suffix.push((t, pv));
        }
        suffix.reverse();
    }
    let reserve = |t: f64| {
        suffix
            .get(suffix.partition_point(|(s, _)| *s < t))
            .map_or(0., |&(_, v)| {
                v * (carry.discount_factor(t) / risk.discount_factor(t))
            })
    };
    let post_reserve = |t: f64| {
        let j = amounts
            .binary_search_by(|(d, _)| time(*d).total_cmp(&t))
            .ok()?;
        Some(if escrow {
            suffix.get(j + 1).map_or(0., |&(_, v)| {
                v * (carry.discount_factor(t) / risk.discount_factor(t))
            })
        } else {
            0.
        })
    };
    let terminal_reserve = if escrow && o.maturity_cash == EquitySpotSide::Cum {
        amounts
            .last()
            .filter(|(d, _)| *d == end)
            .map_or(0., |(_, v)| *v)
    } else {
        0.
    };
    let spot = o.spot - pv;
    if spot <= 0. {
        return Err(PdeError::InvalidParameters("nonpositive escrowed spot"));
    }
    let m = HhwDynamics {
        spot,
        v0: avg,
        theta: avg,
        kappa: 0.,
        vol_of_vol: 0.,
        rate_reversion: 0.,
        rate_vol: 0.,
        rho_sv: 0.,
        rho_sr: 0.,
        rho_vr: 0.,
    };
    let opt = HhwOption {
        strike: o.strike,
        expiry,
        is_call: o.is_call,
        exercise,
        dividends: &cash,
    };
    let inputs = BlackInputs {
        variance_rate: &variance_rate,
        reserve: &reserve,
        post_reserve: &post_reserve,
        terminal_reserve,
    };
    let mut value = price_dated_black(&m, cfg, &opt, &risk, &carry, &inputs)?;
    if escrow {
        value.theta = None;
    }
    Ok(value)
}
