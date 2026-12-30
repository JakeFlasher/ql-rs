//! Dated cash-dividend vanilla options with deterministic carry and calendar-time variance.
use crate::hhw_fd::{BlackInputs, price_dated_black};
use crate::{
    HhwCashDividend, HhwDynamics, HhwExercise, HhwFdConfig, HhwFdValue, HhwOption, PdeError,
};
use ql_ad::ScaledJetCoeff;
use ql_curves::{DiscountCurve, YieldTermStructure};
pub use ql_instruments::dated_equity_market::*;
use ql_time::Date;
impl From<DatedEquityMarketError> for PdeError {
    fn from(e: DatedEquityMarketError) -> Self {
        Self::InvalidParameters(e.0)
    }
}

// Only a detached payment can expire a same-day cum right.
pub(crate) fn ex_dividend_snapshot(o: &DatedEquityOption<'_>) -> bool {
    o.today == EquitySpotSide::Ex
        && o.dividends
            .iter()
            .any(|&(d, amount)| d == o.valuation && amount > 0.)
}

// Keep dated discount, carry and variance knots on one physical time axis.
pub(crate) fn market_dates(
    market: &DatedEquityMarket,
    a: Date,
    end: Date,
) -> Result<Vec<Date>, PdeError> {
    let clocks = [
        market.risk_free.clock(),
        market.carry.clock(),
        market.variance.clock(),
    ];
    // On clocks with nonuniform calendar-day increments, keep each actual day
    // so intra-interval carry/variance is not silently changed at a leap/roll.
    if clocks.iter().any(|c| !c.is_linear_in_days()) {
        if i64::from(end.days()) - i64::from(a.days()) > 1_000_000 {
            return Err(PdeError::InvalidGrid);
        }
        return Ok((a.days()..=end.days()).map(Date::from_days).collect());
    }
    let mut dates = vec![a, end];
    for knots in [
        market.risk_free.knot_dates(),
        market.carry.knot_dates(),
        market.variance.knot_dates(),
    ] {
        dates.extend(knots.iter().copied().filter(|d| a < *d && *d < end));
    }
    Ok(dates)
}

// Annualize the interval movement before rounding. Subtracting separately
// rounded lifetime variances can erase a positive forward variance.
pub(crate) fn variance_rate(
    market: &DatedEquityMarket,
    from: Date,
    to: Date,
    dt: f64,
) -> Result<f64, PdeError> {
    Ok(market
        .variance
        .weighted_variance_increment(from, to, ScaledJetCoeff::from_f64(1.) / dt)?)
}

/// Price and spatial spot Greeks on the shared reduced HHW mesh. Physical time
/// is ACT/365F. Each interval uses dated DF ratios and a variance increment.
/// A Bermudan right coinciding with a dividend acts on the cum side, so it
/// expires at an ex-dividend snapshot. An American window remains open.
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
    let mut dates = market_dates(market, a, end)?;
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
            let ex = ex_dividend_snapshot(o);
            for &d in ds.iter().filter(|&&d| d > a || d == a && !ex) {
                dates.push(d);
                berm.push(time(d));
            }
            HhwExercise::Bermudan(&berm)
        }
    };
    dates.sort_unstable();
    dates.dedup();
    let ts: Vec<_> = dates.iter().map(|&d| time(d)).collect();
    let normalized = |c: &EquityDiscountCurve| -> Result<DiscountCurve, PdeError> {
        c.relative_discount(a, a)?;
        if dates.len() == 1 {
            return Ok(DiscountCurve::new(a, vec![1.], vec![1.]));
        }
        // All dates can lie after valuation while an interior calendar
        // day moves the curve clock backwards. Negative rates are valid.
        if !c.clock().is_linear_in_days() {
            for pair in dates.windows(2) {
                c.log_discount_change(pair[0], pair[1])?;
            }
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
    let rates = dates
        .windows(2)
        .zip(ts.windows(2))
        .map(|(d, t)| variance_rate(market, d[0], d[1], t[1] - t[0]))
        .collect::<Result<Vec<_>, _>>()?;
    let avg = match rates.as_slice() {
        [] => market.variance.variance_increment(a, end)?,
        [v] => *v,
        _ => variance_rate(market, a, end, expiry)?,
    };
    let variance_rate = |t: f64, _: f64| {
        let i = ts.partition_point(|s| *s <= t);
        rates[i - 1]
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
    let maturity_cash = if escrow {
        amounts
            .last()
            .filter(|(d, _)| *d == end)
            .map_or(0., |(_, v)| *v)
    } else {
        0.
    };
    let reserve = |t: f64| {
        if t == expiry {
            return maturity_cash;
        }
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
    let terminal_reserve = if o.maturity_cash == EquitySpotSide::Cum {
        maturity_cash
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
