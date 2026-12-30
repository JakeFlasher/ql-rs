use ql_ad::{Real, ScaledJetCoeff};
use ql_instruments::OptionType;
use ql_math::scaled_math::{log_ratio, scaled_ln, scaled_ln_1p};
use ql_vol::black76_price_with_difference;

/// Valuation-time forward and cumulative log-return variance at a specific year fraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometricAsianFixing<T = f64> {
    pub time: f64,
    pub forward: T,
    pub total_variance: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GeometricAsianError {
    #[error("the average must contain at least one observation")]
    EmptyAverage,
    #[error("invalid Asian option market input: {0}")]
    InvalidInput(&'static str),
    #[error("fixing times and cumulative variances must be consistent with one term structure")]
    InvalidSchedule,
    #[error("non-finite Asian option valuation")]
    NonFiniteResult,
}

impl<T: Real> GeometricAsianFixing<T> {
    pub(super) fn validate(&self) -> Result<(), GeometricAsianError> {
        if !self.time.is_finite() || self.time < 0.0 {
            return Err(GeometricAsianError::InvalidInput("time"));
        }
        if !self.forward.all_lanes_finite() || self.forward.val() <= 0.0 {
            return Err(GeometricAsianError::InvalidInput("forward"));
        }
        if !self.total_variance.all_lanes_finite() || self.total_variance.val() < 0.0 {
            return Err(GeometricAsianError::InvalidInput("total variance"));
        }
        if self.time == 0.0 && self.total_variance.val() != 0.0 {
            return Err(GeometricAsianError::InvalidSchedule);
        }
        Ok(())
    }
}

// Opposite first-order returns can cancel down to the curvature of log.
pub(crate) fn fixing_log_ratio(value: f64, anchor: f64) -> ScaledJetCoeff {
    let base = ScaledJetCoeff::from_f64(anchor);
    let v = ScaledJetCoeff::from_f64(value);
    if (value - anchor).abs() < 0.125 * anchor {
        scaled_ln_1p((v - base) / base)
    } else {
        scaled_ln(v / base)
    }
}

fn refined_log_average<T: Real>(
    past: &[T],
    fixings: &[GeometricAsianFixing<T>],
    terminal: T,
) -> f64 {
    let w = ScaledJetCoeff::from_f64;
    let relative = |x: T| fixing_log_ratio(x.val(), terminal.val());
    let n = (past.len() + fixings.len()) as f64;
    let mut total = past
        .iter()
        .fold(ScaledJetCoeff::ZERO, |s, &p| s + relative(p));
    let mut prev = ScaledJetCoeff::ZERO;
    for (i, p) in fixings.iter().enumerate() {
        let variance = w(p.total_variance.val());
        let overlap = (past.len() + i) as f64 * (fixings.len() - i) as f64;
        total = total + relative(p.forward) - (variance - prev) * (0.5 * overlap) / n;
        prev = variance;
    }
    (total / n).to_f64()
}

/// Exact discrete geometric average-strike call, (S_T - G)^+, or put, (G - S_T)^+,
/// paid at expiry under lognormal dynamics with deterministic carry and variance.
/// Past prices and future fixing points enter G with equal weights. The terminal
/// point enters the average only when explicitly listed among the fixings.
///
/// Fixings must be chronological; repeated times must describe the same market.
/// Variance sensitivities at zero spread variance and an ATM payoff are not smooth.
pub fn try_price_discrete_geometric_average_strike<T: Real>(
    past_prices: &[T],
    fixings: &[GeometricAsianFixing<T>],
    terminal: GeometricAsianFixing<T>,
    discount: T,
    option_type: OptionType,
) -> Result<T, GeometricAsianError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if past_prices.is_empty() && fixings.is_empty() {
            return Err(GeometricAsianError::EmptyAverage);
        }
        if !discount.all_lanes_finite() || discount.val() <= 0.0 {
            return Err(GeometricAsianError::InvalidInput("discount"));
        }
        terminal.validate()?;
        let n = past_prices.len() as f64 + fixings.len() as f64;
        let mut log_relative_average = T::zero();
        let mut peak = 0f64;
        for &price in past_prices {
            if !price.all_lanes_finite() || price.val() <= 0.0 {
                return Err(GeometricAsianError::InvalidInput("past price"));
            }
            let term = log_ratio(price, terminal.forward) / n;
            peak = peak.max(term.val().abs());
            log_relative_average += term;
        }
        // Preserve the square root if weighting would underflow the variance.
        let scale = if terminal.total_variance.val() < f64::MIN_POSITIVE * n * n {
            2f64.powi(512)
        } else {
            1.
        };
        let mut ratio_variance = T::zero();
        let mut prev: Option<GeometricAsianFixing<T>> = None;
        for (i, point) in fixings.iter().chain(std::iter::once(&terminal)).enumerate() {
            point.validate()?;
            if let Some(p) = prev
                && (p.time > point.time
                    || p.total_variance.val() > point.total_variance.val()
                    || (p.time == point.time
                        && (point.forward.val() != p.forward.val()
                            || point.total_variance.val() != p.total_variance.val())))
            {
                return Err(GeometricAsianError::InvalidSchedule);
            }
            let dv = point.total_variance - prev.map_or_else(T::zero, |p| p.total_variance);
            // Of the N observations, the unfixed fraction w loads this interval's
            // Brownian shock in ln G; its complement loads the shock in ln(S_T/G).
            let unfixed = (fixings.len() - i) as f64 / n;
            let fixed = (past_prices.len() as f64 + i as f64) / n;
            ratio_variance += dv * (fixed * fixed * scale);
            if i < fixings.len() {
                let term = log_ratio(point.forward, terminal.forward) / n;
                peak = peak.max(term.val().abs());
                log_relative_average += term - dv * (0.5 * unfixed * fixed);
            }
            prev = Some(*point);
        }
        if !log_relative_average.all_lanes_finite() || !ratio_variance.all_lanes_finite() {
            return Err(GeometricAsianError::NonFiniteResult);
        }
        let f = terminal.forward;
        if log_relative_average.val().abs() < 1e-8 * peak {
            let value = refined_log_average(past_prices, fixings, f);
            log_relative_average = (log_relative_average - log_relative_average.val()) + value;
        }
        let (avg, gap) = if log_relative_average.val().abs() < 0.5 {
            (
                f * log_relative_average.exp(),
                -f * log_relative_average.exp_m1(),
            )
        } else {
            let avg = (f.ln() + log_relative_average).exp();
            (avg, f - avg)
        };
        let call = option_type.is_call();
        let price = if ratio_variance.val() == 0. {
            discount * (if call { gap } else { -gap }).max_val(T::zero())
        } else {
            let spread = ratio_variance.sqrt() / scale.sqrt();
            black76_price_with_difference(f, avg, gap, spread, T::one(), discount, call)
        };
        if price.all_lanes_finite() {
            Ok(price)
        } else {
            Err(GeometricAsianError::NonFiniteResult)
        }
    })
}
