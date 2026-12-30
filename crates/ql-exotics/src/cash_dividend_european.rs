//! European fixed-cash dividend options under deterministic carry and volatility.
use crate::choi_basket::{
    ChoiBasketResult, ChoiConfig, ChoiError, MAX_CHOI_DIM, try_price_choi_basket,
};
use ql_ad::{ScaledJetCoeff, sum_products};
use ql_instruments::{
    DatedEquityMarket, DatedEquityMarketError, DatedEquityOption, EquityDividendModel,
    EquityExercise, EquitySpotSide, OptionType,
};
use ql_math::{
    norm_cdf,
    quadrature::gauss_legendre,
    scaled_math::{log_ratio, scaled_exp},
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
) -> Result<ChoiBasketResult, DividendEuropeanError> {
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
    )?)
}

// When the stock has only one stochastic cash date, the physical put is a
// put spread at D and D+K. Integrate its strike sensitivity across a narrow
// spread to avoid subtracting two almost equal Black prices.
fn terminal_put(s: f64, d: f64, gap: f64, k: f64, sd: f64, pq: f64, guaranteed: f64) -> f64 {
    if s <= 0. {
        return k * pq;
    }
    if d == 0. || sd == 0. {
        return guaranteed;
    }
    let width = k / d;
    if width <= 1. && width.ln_1p() <= sd {
        let log_m = if gap.abs() < 0.5 * s {
            (-gap / s).ln_1p()
        } else {
            log_ratio(d, s)
        };
        let z = log_m / sd + 0.5 * sd;
        let rule = gauss_legendre(16);
        let prob = rule
            .nodes()
            .iter()
            .zip(rule.weights())
            .map(|(&x, &w)| w * 0.5 * norm_cdf(z + (width * ((x + 1.) * 0.5)).ln_1p() / sd))
            .sum::<f64>();
        (k * pq) * prob
    } else if gap < 0. {
        let call =
            |strike, diff| ql_vol::black76_price_with_difference(s, strike, diff, sd, 1., pq, true);
        k * pq - (call(d, gap) - call(d + k, gap - k))
    } else {
        guaranteed - ql_vol::black76_price_with_difference(s, d, gap, sd, 1., pq, false)
    }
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
    let mut cash = o.active_cash()?;
    // The validated dates determine entitlement. Keep original amounts on
    // equal dates so their sub-ulp parts can still determine exercise.
    if cash.len() < o.dividends.len() {
        cash = o
            .dividends
            .iter()
            .copied()
            .filter(|&(d, amount)| amount > 0. && cash.binary_search_by_key(&d, |p| p.0).is_ok())
            .collect();
        cash.sort_by_key(|p| p.0);
    }
    let (a, t) = (o.valuation, o.maturity);
    let (pr, pq, growth) = crate::discount_carry(&m.risk_free, &m.carry, a, t)?;
    let vt = m.variance.variance_increment(a, t)?;
    let escrowed = o.model == EquityDividendModel::Escrowed;
    let w = ScaledJetCoeff::from_f64;
    let mut equity = vec![(w(1.), [o.spot])];
    let mut terminal = Vec::new();
    let mut points = Vec::new();
    for (d, amount) in cash {
        let (_, _, carry) = crate::discount_carry(&m.risk_free, &m.carry, a, d)?;
        let factor = scaled_exp(w(-carry));
        let v = if escrowed {
            0.
        } else {
            m.variance.variance_increment(a, d)?
        };
        if v == 0. {
            equity.push((-factor, [amount]));
            // Escrow includes the final cash reserve. Cum exercise adds it back.
            if escrowed && d == t && o.maturity_cash == EquitySpotSide::Cum {
                terminal.push((-factor, [amount]));
            }
        } else if v == vt {
            terminal.push((factor, [amount]));
        } else {
            component(&mut points, v, (factor * amount).to_f64())?;
        }
    }
    let s = finite(sum_products(&equity))?;
    if escrowed && s <= 0. {
        return Err(DividendEuropeanError::InvalidValue);
    }
    let end = finite(sum_products(&terminal))?;
    let strike_factor = scaled_exp(w(-growth));
    let k = finite((strike_factor * o.strike).to_f64())?;
    if points.is_empty() {
        equity.extend(terminal.iter().map(|&(factor, x)| (-factor, x)));
        let gap0 = finite(sum_products(&equity))?;
        equity.push((-strike_factor, [o.strike]));
        terminal.push((strike_factor, [o.strike]));
        let strike = finite(sum_products(&terminal))?;
        let gap = finite(sum_products(&equity))?;
        let value = finite(ql_vol::black76_price_with_difference(
            s,
            strike,
            gap,
            vt.sqrt(),
            1.,
            pq,
            o.is_call,
        ))?;
        let price = if !escrowed && !o.is_call {
            finite(terminal_put(s, end, gap0, k, vt.sqrt(), pq, value))?
        } else {
            value
        };
        return Ok(CashDividendEuropeanValue {
            price,
            guaranteed_cash_price: (!escrowed).then_some(value),
        });
    }

    if end > 0. {
        component(&mut points, vt, end)?;
    }
    let discounted_strike = finite(o.strike * pr)?;
    let (v1, d1) = points[0];
    let log_width = log_ratio(k, d1) - 0.5 * v1.min(1.).ln();
    let post = vt - v1;
    let midpoint = log_width + 1.5 * post <= 0.5 * f64::EPSILON.ln();
    let pair = points.len() == 1 && log_width + 2.5 * post <= 0.25 * f64::EPSILON.ln();
    let use_calls = points.iter().map(|p| p.1).sum::<f64>() > s;
    let mut price_at = |amount, call| {
        let last = points.len() - 1;
        if amount > 0. {
            component(&mut points, vt, amount)?;
        }
        let value = basket(&points, s, pq, call, cfg)?;
        if end > 0. {
            points[last].1 = end;
        } else {
            points.truncate(last + 1);
        }
        Ok::<_, DividendEuropeanError>(value)
    };
    let guaranteed = price_at(k, !o.is_call)?.price;
    let price = if o.is_call {
        guaranteed
    } else if s <= 0. {
        discounted_strike
    } else if midpoint || pair {
        // Integrate dC/dK, avoiding cancellation of the two prices. Conditioning
        // on the first stochastic dividend bounds the n-th derivative's scale
        // by width^n * exp(n(n+1) post/2). One point uses n=2. For a single
        // earlier dividend, a two-point rule (n=4) extends the narrow regime.
        let mut digital = |u| {
            let at = k * u;
            let value = price_at(if at > 0. { at } else { k }, true)?;
            Ok::<_, DividendEuropeanError>(value.forward_deltas[value.forward_deltas.len() - 1])
        };
        let average = if midpoint {
            digital(0.5)?
        } else {
            let z = 0.5 / 3.0_f64.sqrt();
            0.5 * (digital(0.5 - z)? + digital(0.5 + z)?)
        };
        finite(k * average)?
    } else {
        // max(K-max(S,0),0) = max(K-S,0) - max(-S,0).
        let shortfall = price_at(0., true)?.price;
        if use_calls && shortfall > 0.5 * guaranteed {
            let call = price_at(k, false)?.price;
            let prepaid = price_at(0., false)?.price;
            finite(discounted_strike - (prepaid - call))?
        } else {
            finite(guaranteed - shortfall)?
        }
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
