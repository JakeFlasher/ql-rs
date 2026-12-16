use ql_ad::Real;
use ql_instruments::OptionType;
use ql_vol::black76_price;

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

// ln(x / base) without overflowing the ratio or losing nearby forwards.
fn log_relative<T: Real>(x: T, base: T) -> T {
    if (x.val() - base.val()).abs() <= 0.5 * base.val() {
        ((x - base) / base).ln_1p()
    } else {
        x.ln() - base.ln()
    }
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
        for &price in past_prices {
            if !price.all_lanes_finite() || price.val() <= 0.0 {
                return Err(GeometricAsianError::InvalidInput("past price"));
            }
            log_relative_average += log_relative(price, terminal.forward) / n;
        }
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
            ratio_variance += dv * (fixed * fixed);
            if i < fixings.len() {
                log_relative_average += log_relative(point.forward, terminal.forward) / n
                    - dv * (0.5 * unfixed * fixed);
            }
            prev = Some(*point);
        }
        if !log_relative_average.all_lanes_finite() || !ratio_variance.all_lanes_finite() {
            return Err(GeometricAsianError::NonFiniteResult);
        }
        let call = option_type.is_call();
        // Work in units of the terminal forward for nearby averages, avoiding
        // round-trip log/exp of the absolute market level at the deterministic kink.
        let f = terminal.forward;
        let price = if log_relative_average.val().abs() < 0.5 && ratio_variance.val() == 0.0 {
            let gap = f * log_relative_average.exp_m1();
            discount * (if call { -gap } else { gap }).max_val(T::zero())
        } else if ratio_variance.val() > 0.0
            && ratio_variance.val() < 1e-10
            && log_relative_average.val().abs() <= 8.0 * ratio_variance.val().sqrt()
        {
            // At very small ATM spreads two nearly identical Black CDFs round to
            // the same float. Integrate the normal density over [d2,d1] instead.
            // The omitted relative term here is O((1+|mid|^4)*spread^4/1920).
            let spread = ratio_variance.sqrt();
            let mid = -log_relative_average / spread;
            let d2 = mid - spread * 0.5;
            let width = spread
                * mid.norm_pdf()
                * (T::one() + (mid * mid - T::one()) * ratio_variance / 24.0);
            let cdf = if call {
                -d2.norm_cdf()
            } else {
                (-d2).norm_cdf()
            };
            discount * (f * (width + log_relative_average.exp_m1() * cdf))
        } else {
            let avg = if log_relative_average.val().abs() < 0.5 {
                f * log_relative_average.exp()
            } else {
                (f.ln() + log_relative_average).exp()
            };
            let spread = if ratio_variance.val() == 0.0 {
                T::zero()
            } else {
                ratio_variance.sqrt()
            };
            black76_price(f, avg, spread, T::one(), discount, call)
        };
        if price.all_lanes_finite() {
            Ok(price)
        } else {
            Err(GeometricAsianError::NonFiniteResult)
        }
    })
}
