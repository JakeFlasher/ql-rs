use super::AsianFixing;
use crate::choi_basket::{ChoiConfig, ChoiError, MAX_CHOI_DIM, try_price_choi_basket};
use ql_instruments::OptionType;

// Keep n*K and the observations together until after cancellation.
fn residual(prices: impl Iterator<Item = f64>, strike: f64, n: f64) -> f64 {
    let w = ql_ad::ScaledJetCoeff::from_f64;
    let mut terms: Vec<_> = prices.map(|v| (w(-1.), [v])).collect();
    terms.push((w(n), [strike]));
    let sum = ql_ad::sum_products(&terms);
    if sum.is_finite() {
        return sum / n;
    }
    // A finite mean may have an unrepresentable running total.
    for (weight, _) in &mut terms {
        *weight = *weight / n;
    }
    ql_ad::sum_products(&terms)
}

/// Discounted arithmetic-average-price option under deterministic forwards and variance.
/// Historical prices and future fixings carry equal weight. Future dates must be strictly
/// increasing and no later than expiry; `discount` is to expiry, not the final fixing.
pub fn try_price_choi_arithmetic_asian(
    past_prices: &[f64],
    fixings: &[AsianFixing],
    strike: f64,
    expiry: f64,
    discount: f64,
    kind: OptionType,
    cfg: ChoiConfig,
) -> Result<f64, ChoiError> {
    cfg.validate()?;
    if !strike.is_finite()
        || !expiry.is_finite()
        || expiry < 0.0
        || !discount.is_finite()
        || discount <= 0.0
    {
        return Err(ChoiError::InvalidInput("strike, expiry or discount"));
    }
    let n = past_prices.len() as f64 + fixings.len() as f64;
    if n == 0.0 {
        return Err(ChoiError::InvalidInput("empty average"));
    }
    for &p in past_prices {
        if !p.is_finite() || p <= 0.0 {
            return Err(ChoiError::InvalidInput("historical fixing"));
        }
    }
    let mut previous: Option<&AsianFixing> = None;
    for p in fixings {
        p.validate()
            .map_err(|_| ChoiError::InvalidInput("fixing"))?;
        if p.time > expiry
            || previous.is_some_and(|q| p.time <= q.time || p.total_variance < q.total_variance)
        {
            return Err(ChoiError::InvalidInput("inconsistent fixing schedule"));
        }
        previous = Some(p);
    }
    let cut = fixings.partition_point(|p| p.total_variance == 0.);
    let stochastic = &fixings[cut..];
    let strike_left = |n_points| {
        residual(
            past_prices
                .iter()
                .copied()
                .chain(fixings[..n_points].iter().map(|p| p.forward)),
            strike,
            n,
        )
    };
    let residual_strike = strike_left(cut);
    if residual_strike <= 0. || stochastic.is_empty() {
        // The strictly positive stochastic basket cannot reverse exercise.
        let gap = if stochastic.is_empty() {
            -residual_strike
        } else {
            -strike_left(fixings.len())
        };
        let price = discount * if kind.is_call() { gap } else { -gap }.max(0.0);
        return price
            .is_finite()
            .then_some(price)
            .ok_or(ChoiError::NumericalFailure);
    }

    // With identical cumulative variances the lognormal multipliers are identical,
    // even when intervening carry changes the forwards.
    let mut variances = Vec::new();
    let mut forwards = Vec::new();
    let mut weights = Vec::new();
    for group in stochastic.chunk_by(|a, b| a.total_variance == b.total_variance) {
        if variances.len() == MAX_CHOI_DIM {
            return Err(ChoiError::WorkLimit);
        }
        let count = group.len() as f64;
        variances.push(group[0].total_variance);
        forwards.push(if group.len() == 1 {
            group[0].forward
        } else {
            -residual(group.iter().map(|p| p.forward), 0., count)
        });
        weights.push(count / n);
    }
    if variances.len() == 1 {
        let v = ql_vol::black76_price_with_difference(
            forwards[0] * weights[0],
            residual_strike,
            -strike_left(fixings.len()),
            variances[0].sqrt(),
            1.,
            discount,
            kind.is_call(),
        );
        return v
            .is_finite()
            .then_some(v)
            .ok_or(ChoiError::NumericalFailure);
    }
    let cov = variances
        .iter()
        .map(|&v| variances.iter().map(|&u| v.min(u)).collect())
        .collect::<Vec<_>>();
    Ok(try_price_choi_basket(
        &forwards,
        &weights,
        &cov,
        residual_strike,
        discount,
        kind,
        cfg,
    )?
    .price)
}
