//! European fixed-cash dividend options under deterministic carry and volatility.
use crate::choi_basket::{ChoiConfig, ChoiError, MAX_CHOI_DIM, try_price_choi_basket};
use ql_instruments::{
    DatedEquityMarket, DatedEquityMarketError, DatedEquityOption, EquityDividendModel,
    EquityExercise, EquitySpotSide, OptionType,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DividendEuropeanError {
    #[error("European exercise is required")]
    NotEuropean,
    #[error("nonpositive escrowed spot or unrepresentable dividend price")]
    InvalidValue,
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Basket(#[from] ChoiError),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CashDividendEuropeanValue {
    pub price: f64,
    /// On the spot model only: comparison price if the full dividend were
    /// paid even when it drove the stock negative. Calls coincide, puts need not.
    pub guaranteed_cash_price: Option<f64>,
}
fn finite(x: f64) -> Result<f64, DividendEuropeanError> {
    x.is_finite()
        .then_some(x)
        .ok_or(DividendEuropeanError::InvalidValue)
}
fn component(points: &mut Vec<(f64, f64)>, v: f64, f: f64) -> Result<(), DividendEuropeanError> {
    if finite(f)? <= 0. {
        return Err(DividendEuropeanError::InvalidValue);
    }
    if let Some((last, forward)) = points.last_mut()
        && *last == v
    {
        // Equal Brownian times represent the very same lognormal variable.
        *forward = finite(*forward + f)?;
    } else {
        if points.len() == MAX_CHOI_DIM {
            return Err(ChoiError::WorkLimit.into());
        }
        points.push((v, f));
    }
    Ok(())
}
fn basket(
    points: &[(f64, f64)],
    s: f64,
    df: f64,
    call: bool,
    cfg: ChoiConfig,
) -> Result<f64, DividendEuropeanError> {
    if points.is_empty() {
        return Ok(if call { 0. } else { finite(df * s)? });
    }
    let forwards = points.iter().map(|p| p.1).collect::<Vec<_>>();
    let cov = points
        .iter()
        .map(|a| points.iter().map(|b| a.0.min(b.0)).collect())
        .collect::<Vec<_>>();
    Ok(try_price_choi_basket(
        &forwards,
        &vec![1.; points.len()],
        &cov,
        s,
        df,
        if call {
            OptionType::Call
        } else {
            OptionType::Put
        },
        cfg,
    )?
    .price)
}

/// Under the stock numeraire the call is a put on the sum of the
/// discounted cash dividends and strike. Their log covariances are the
/// integrated variances up to the earlier date, on the volatility clock.
pub fn price_cash_dividend_european(
    m: &DatedEquityMarket,
    o: &DatedEquityOption<'_>,
    cfg: ChoiConfig,
) -> Result<CashDividendEuropeanValue, DividendEuropeanError> {
    if !matches!(o.exercise, EquityExercise::European) {
        return Err(DividendEuropeanError::NotEuropean);
    }
    cfg.validate()?;
    let cash = o.active_cash()?;
    let (a, t) = (o.valuation, o.maturity);
    let pr = m.risk_free.relative_discount(a, t)?;
    let pq = m.carry.relative_discount(a, t)?;
    let vt = m.variance.variance_increment(a, t)?;
    let mut points = Vec::new();
    let mut reserve = 0.;
    let mut final_cash = 0.;
    for (d, amount) in cash {
        let scaled = finite(
            amount * (m.risk_free.relative_discount(a, d)? / m.carry.relative_discount(a, d)?),
        )?;
        if o.model == EquityDividendModel::SpotLiquidator {
            component(&mut points, m.variance.variance_increment(a, d)?, scaled)?;
        } else {
            reserve = finite(reserve + scaled)?;
            if d == t && o.maturity_cash == EquitySpotSide::Cum {
                final_cash = amount
            }
        }
    }
    if o.model == EquityDividendModel::Escrowed {
        let state = o.spot - reserve;
        if state <= 0. {
            return Err(DividendEuropeanError::InvalidValue);
        }
        let k = o.strike - final_cash;
        let f = finite(state * (pq / pr))?;
        let pv = if k <= 0. {
            if o.is_call {
                state.mul_add(pq, -k * pr)
            } else {
                0.
            }
        } else {
            ql_vol::black76_price(f, k, vt.sqrt(), 1., pr, o.is_call)
        };
        return Ok(CashDividendEuropeanValue {
            price: finite(pv)?,
            guaranteed_cash_price: None,
        });
    }
    // max(K - max(S,0),0) = max(K-S,0) - max(-S,0) for K>=0.
    let shortfall = if o.is_call {
        0.
    } else {
        basket(&points, o.spot, pq, true, cfg)?
    };
    let discounted_strike = finite(o.strike * pr)?;
    let k = finite(o.strike * (pr / pq))?;
    let last = points.last().copied();
    component(&mut points, vt, k)?;
    let guaranteed = basket(&points, o.spot, pq, !o.is_call, cfg)?;
    let price = if !o.is_call && shortfall > 0.5 * guaranteed {
        // Avoid cancelling two enormous guaranteed payments for a nearly
        // bankrupt share: the physical put is K*Pr minus a bounded call spread.
        let call = basket(&points, o.spot, pq, false, cfg)?;
        if last.is_some_and(|(v, _)| v == vt) {
            *points.last_mut().unwrap() = last.unwrap()
        } else {
            points.pop();
        }
        let prepaid = basket(&points, o.spot, pq, false, cfg)?;
        finite(discounted_strike - (prepaid - call))?
    } else {
        finite(guaranteed - shortfall)?
    };
    let upper = if o.is_call {
        finite(o.spot * pq)?
    } else {
        discounted_strike
    };
    // Independently integrated basket terms can violate the payoff bound
    // at a coarse order. Report it rather than silently clipping the price.
    if price < 0. || (price > upper && price - upper > 16. * f64::EPSILON * upper) {
        return Err(ChoiError::NumericalFailure.into());
    }
    Ok(CashDividendEuropeanValue {
        price,
        guaranteed_cash_price: Some(guaranteed),
    })
}
