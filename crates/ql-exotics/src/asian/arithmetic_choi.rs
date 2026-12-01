use super::AsianFixing;
use crate::choi_basket::{ChoiConfig, ChoiError, MAX_CHOI_DIM, try_price_choi_basket};
use ql_instruments::OptionType;

// Computing a mean directly avoids overflowing an intermediate sum of positive prices.
#[derive(Default)]
struct Mean {
    count: usize,
    value: f64,
}
impl Mean {
    fn add(&mut self, x: f64) {
        self.count += 1;
        self.value += (x - self.value) / self.count as f64;
    }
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
    let mut known = Mean::default();
    for &p in past_prices {
        if !p.is_finite() || p <= 0.0 {
            return Err(ChoiError::InvalidInput("historical fixing"));
        }
        known.add(p);
    }
    let mut remaining = Mean::default();
    let mut previous: Option<&AsianFixing> = None;
    for p in fixings {
        p.validate()
            .map_err(|_| ChoiError::InvalidInput("fixing"))?;
        if p.time > expiry
            || previous.is_some_and(|q| p.time <= q.time || p.total_variance < q.total_variance)
        {
            return Err(ChoiError::InvalidInput("inconsistent fixing schedule"));
        }
        if p.total_variance == 0.0 {
            known.add(p.forward);
        } else {
            remaining.add(p.forward);
        }
        previous = Some(p);
    }
    let residual = (-known.value).mul_add(known.count as f64 / n, strike);
    if residual <= 0.0 || remaining.count == 0 {
        // The strictly positive stochastic basket cannot reverse exercise.
        let gap = remaining
            .value
            .mul_add(remaining.count as f64 / n, -residual);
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
    let stochastic = &fixings[fixings.len() - remaining.count..];
    for group in stochastic.chunk_by(|a, b| a.total_variance == b.total_variance) {
        if variances.len() == MAX_CHOI_DIM {
            return Err(ChoiError::WorkLimit);
        }
        let mut f = Mean::default();
        for p in group {
            f.add(p.forward);
        }
        variances.push(group[0].total_variance);
        forwards.push(f.value);
        weights.push(f.count as f64 / n);
    }
    let cov = variances
        .iter()
        .map(|&v| variances.iter().map(|&u| v.min(u)).collect())
        .collect::<Vec<_>>();
    Ok(try_price_choi_basket(&forwards, &weights, &cov, residual, discount, kind, cfg)?.price)
}
