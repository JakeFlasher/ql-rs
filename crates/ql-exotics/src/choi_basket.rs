//! Choi's factor-conditioned Gaussian quadrature for European arithmetic baskets.
//! Inputs are expiry forwards and their integrated log-return covariance.
use ql_ad::{ScaledJetCoeff, sum_products};
use ql_instruments::OptionType;
use ql_math::{brent_solve, norm_cdf, scaled_math::log_ratio};
use thiserror::Error;

mod factors;
pub(crate) const MAX_CHOI_DIM: usize = 1024;

/// Tensor quadrature accuracy scale and hard node budget. The budget
/// controls work, not the price error. Control variates use forward deltas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChoiConfig {
    pub lambda: f64,
    pub max_nodes: usize,
    pub control_variate: bool,
}

impl Default for ChoiConfig {
    fn default() -> Self {
        Self {
            lambda: 10.0,
            max_nodes: 4096,
            control_variate: false,
        }
    }
}

impl ChoiConfig {
    pub(crate) fn validate(self) -> Result<(), ChoiError> {
        if !self.lambda.is_finite() || self.lambda <= 0.0 || self.max_nodes == 0 {
            Err(ChoiError::InvalidInput("quadrature configuration"))
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ChoiError {
    #[error("invalid Choi basket input: {0}")]
    InvalidInput(&'static str),
    #[error("unsupported or indefinite covariance factorization")]
    Factorization,
    #[error("Choi integration or conditional exercise root failed")]
    NumericalFailure,
    #[error("Choi integration exceeds supported work or storage limits")]
    WorkLimit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiBasketResult {
    pub price: f64,
    /// Discounted conditional call forward deltas; puts use call minus the
    /// discounted weight. Not derivatives of adaptive order changes or the CV.
    pub forward_deltas: Vec<f64>,
    /// Zero for a deterministic payoff, one for a single analytic factor.
    pub integration_nodes: usize,
    /// Per residual factor in decreasing singular-value order.
    pub integration_orders: Vec<usize>,
}

fn checked(x: f64) -> Result<f64, ChoiError> {
    x.is_finite()
        .then_some(x)
        .ok_or(ChoiError::NumericalFailure)
}

// Test c² <= a*b without losing the sign of a one-ulp determinant at the
// Margrabe boundary. Power-of-two row scales keep the products representable.
fn valid_covariance_pair(a: f64, b: f64, c: f64) -> bool {
    if a == 0.0 || b == 0.0 {
        return c == 0.0;
    }
    let scale = |v: f64| f64::from_bits(v.sqrt().to_bits() & 0x7ff0_0000_0000_0000);
    let (s, t) = (scale(a), scale(b));
    let z = c / (s * t);
    if z.abs() > 4.0 {
        return false;
    }
    let zz = z * z;
    (a / (s * s)).mul_add(b / (t * t), -zz) >= z.mul_add(z, -zz)
}

// Each x_i exp(m_i + v_i z - v_i²/2) increases with z when x_i v_i > 0.
// Use unrounded exponential increments near the forward; outside this region
// normalize log magnitudes before exponentiating to bracket far-tail roots.
pub(super) fn boundary(
    x: &[f64],
    mult_log: &[f64],
    logs: &mut [f64],
    v: &[f64],
    k: f64,
    gap: f64,
    centered: bool,
) -> Result<f64, ChoiError> {
    let log_k = k.abs().ln();
    for (i, l) in logs.iter_mut().enumerate() {
        *l = checked(x[i].abs().ln() + mult_log[i] - 0.5 * v[i] * v[i])?;
    }
    let residual = |z: f64| {
        if centered && v.iter().all(|&b| (b * z).abs() < 0.5) {
            return (0..x.len()).fold(gap, |acc, i| {
                x[i].mul_add(v[i].mul_add(z - 0.5 * v[i], mult_log[i]).exp_m1(), acc)
            });
        }
        let m = logs
            .iter()
            .zip(v)
            .map(|(&l, &b)| b.mul_add(z, l))
            .fold(log_k, f64::max);
        logs.iter()
            .zip(v)
            .zip(x)
            .fold(-k.signum() * (log_k - m).exp(), |acc, ((&l, &b), a)| {
                acc + a.signum() * (b.mul_add(z, l) - m).exp()
            })
    };
    let at_zero = checked(residual(0.0))?;
    if at_zero == 0.0 {
        return Ok(0.0);
    }
    let mut end = -at_zero.signum();
    for _ in 0..1024 {
        let val = checked(residual(end))?;
        if val == 0.0 {
            return Ok(end);
        }
        if val.is_sign_positive() != at_zero.is_sign_positive() {
            return brent_solve(residual, end.min(0.0), end.max(0.0), 2e-14, 160)
                .map_err(|_| ChoiError::NumericalFailure);
        }
        end *= 2.;
    }
    Err(ChoiError::NumericalFailure)
}

/// Integrate a signed weighted sum of terminal lognormal levels. Deterministic
/// legs shift the strike. Multiple active stochastic legs require a positive
/// definite covariance, except for the two-asset zero-strike exchange reduction.
/// At a deterministic payoff kink the delta is half the
/// signed discounted weight. An enabled control variate can overcorrect a very
/// small premium; a negative estimate returns `NumericalFailure` rather than
/// clipping the price. Callers may retry without the control variate.
pub fn try_price_choi_basket(
    forwards: &[f64],
    weights: &[f64],
    covariance: &[Vec<f64>],
    strike: f64,
    discount: f64,
    kind: OptionType,
    cfg: ChoiConfig,
) -> Result<ChoiBasketResult, ChoiError> {
    cfg.validate()?;
    let n = weights.len();
    if n == 0
        || forwards.len() != n
        || covariance.len() != n
        || covariance.iter().any(|row| row.len() != n)
    {
        return Err(ChoiError::InvalidInput("basket dimensions"));
    }
    if n > MAX_CHOI_DIM {
        return Err(ChoiError::WorkLimit);
    }
    if !(strike.is_finite() && discount.is_finite() && discount > 0.)
        || weights.iter().any(|w| !w.is_finite())
        || forwards.iter().any(|&f| !f.is_finite() || f <= 0.)
    {
        return Err(ChoiError::InvalidInput(
            "forwards, weights, strike or discount",
        ));
    }
    for i in 0..n {
        if !covariance[i][i].is_finite() || covariance[i][i] < 0. {
            return Err(ChoiError::InvalidInput("variance"));
        }
        for j in 0..i {
            let c = covariance[i][j];
            if !c.is_finite()
                || c != covariance[j][i]
                || !valid_covariance_pair(covariance[i][i], covariance[j][j], c)
            {
                return Err(ChoiError::InvalidInput("covariance"));
            }
        }
    }
    let cp = if kind.is_call() { 1. } else { -1. };
    // A weight times its forward can be outside binary64 while the
    // discounted price and every delta remain finite. Shift units by a common
    // power of two only when a product or their sum needs the exponent range.
    let w = ScaledJetCoeff::from_f64;
    let (lo, hi) = weights
        .iter()
        .zip(forwards)
        .filter(|(a, _)| **a != 0.)
        .map(|(&a, &f)| (w(a) * f).exp2)
        .chain((strike != 0.).then(|| w(strike).exp2))
        .map(|e| (e, e))
        .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
        .unwrap_or_default();
    let de = w(discount).exp2;
    let headroom = i64::from((n + 1).next_power_of_two().ilog2());
    let min_shift = (hi + headroom - 1023).max(-1021 - de);
    let max_shift = (lo + 1021).min(1023 - de);
    let shift = if min_shift <= max_shift && (min_shift > 0 || max_shift < 0) {
        (-de).clamp(min_shift, max_shift)
    } else {
        0
    };
    let unit = |v| w(v).scale_exp2(-shift);
    let df = w(discount).scale_exp2(shift).to_f64();
    let mut fixed = Vec::new();
    let mut active = Vec::new();
    let mut x = Vec::new();
    for (i, &w) in weights.iter().enumerate() {
        if w == 0. {
            continue;
        }
        if covariance[i][i] == 0. {
            fixed.push((unit(-w), [forwards[i]]));
        } else {
            let a = checked((unit(w) * forwards[i]).to_f64())?;
            if a == 0. {
                return Err(ChoiError::NumericalFailure);
            }
            active.push(i);
            x.push(a);
        }
    }
    // Sum signed cashflows and the strike in one expansion. Even a very
    // small leg can set the entire residual after the large ones cancel.
    let k = if fixed.is_empty() {
        checked(unit(strike).to_f64())?
    } else {
        fixed.push((unit(strike), [1.]));
        checked(sum_products(&fixed))?
    };
    // Inactive stochastic legs don't enter the pricing projection, but cannot
    // make an indefinite market admissible. Test the full correlation when
    // there are unused risks; normalization avoids scale-dependent tolerances.
    if (0..n).any(|i| weights[i] == 0. && covariance[i][i] > 0.) {
        let ids: Vec<_> = (0..n).filter(|&i| covariance[i][i] > 0.).collect();
        let corr = nalgebra::DMatrix::from_fn(ids.len(), ids.len(), |i, j| {
            let (a, b) = (ids[i], ids[j]);
            covariance[a][b] / covariance[a][a].sqrt() / covariance[b][b].sqrt()
        });
        if corr
            .symmetric_eigenvalues()
            .iter()
            .any(|&v| !v.is_finite() || v < -64. * f64::EPSILON * (ids.len() as f64))
        {
            return Err(ChoiError::Factorization);
        }
    }
    let mut deltas = vec![0.; n];
    let full_gap = || {
        let mut terms: Vec<_> = weights
            .iter()
            .zip(forwards)
            .map(|(&a, &f)| (unit(a), [f]))
            .collect();
        terms.push((unit(-strike), [1.]));
        sum_products(&terms)
    };
    let exchange = x.len() == 2 && k == 0. && x[0].is_sign_positive() != x[1].is_sign_positive();
    if x.len() == 1 || exchange {
        // Reduce both a signed option on one name and a zero-strike
        // exchange to Black. Keep the unrounded weighted spread.
        let pos = usize::from(exchange && x[0] < 0.);
        let i = active[pos];
        let sign = x[pos].signum();
        let f = x[pos].abs();
        let (strike, sd, drift) = if exchange {
            let j = active[1 - pos];
            let (a, b, c) = (covariance[i][i], covariance[j][j], covariance[i][j]);
            let variance = (a - c) + (b - c);
            if variance < 0. {
                return Err(ChoiError::Factorization);
            }
            let sd = if variance.is_finite() {
                variance.sqrt()
            } else {
                2. * (0.25 * a + 0.25 * b - 0.5 * c).sqrt()
            };
            (-x[1 - pos], sd, 0.5 * (a - b))
        } else {
            (sign * k, covariance[i][i].sqrt(), 0.5 * covariance[i][i])
        };
        let gap = full_gap();
        let price = checked(ql_vol::black76_price_with_difference(
            f,
            strike,
            sign * gap,
            sd,
            1.,
            df,
            cp * sign > 0.,
        ))?;
        let (fixed_arg, upper, lower) = if sd == 0. || strike <= 0. {
            let d = if gap == 0. {
                0.
            } else {
                f64::INFINITY.copysign(cp * gap)
            };
            (d, d, d)
        } else {
            let m = if gap.abs() <= 0.5 * strike {
                (sign * gap / strike).ln_1p()
            } else {
                log_ratio(f, strike)
            };
            let side = cp * sign;
            (
                side * ((m - drift) / sd),
                side * (m / sd + 0.5 * sd),
                side * (m / sd - 0.5 * sd),
            )
        };
        for (j, &weight) in weights.iter().enumerate() {
            let d = if j == i {
                upper
            } else if covariance[j][j] == 0. {
                fixed_arg
            } else {
                lower
            };
            let p = if d < -37. && d.is_finite() {
                ql_math::scaled_math::scaled_normal_tail(ScaledJetCoeff::from_f64(-d)).0
            } else {
                ScaledJetCoeff::from_f64(norm_cdf(d))
            };
            deltas[j] = checked((p * (cp * weight) * discount).to_f64())?;
        }
        return Ok(ChoiBasketResult {
            price,
            forward_deltas: deltas,
            integration_nodes: usize::from(sd > 0. && strike > 0.),
            integration_orders: vec![],
        });
    }
    let mut orders = Vec::new();
    let mut nodes = 0;
    let mut value = 0.;
    let put = f64::from(!kind.is_call());
    let mut exercise_delta = 0.;
    let mut active_delta = vec![0.; x.len()];
    if active.is_empty() {
        value = (-cp * k).max(0.);
        exercise_delta = (if k < 0. {
            1.
        } else if k > 0. {
            0.
        } else {
            0.5
        }) - put;
    } else {
        let cov: Vec<Vec<f64>> = active
            .iter()
            .map(|&i| active.iter().map(|&j| covariance[i][j]).collect())
            .collect();
        let m = active.len();
        let factors = factors::factors(&x, &cov, cfg)?;
        let v = &factors.first;
        if v.iter().zip(&x).any(|(&b, &a)| {
            !b.is_finite() || b == 0. || a.is_sign_positive() != b.is_sign_positive()
        }) {
            return Err(ChoiError::Factorization);
        }
        let guaranteed = if k <= 0. && x.iter().all(|a| *a > 0.) {
            Some(true)
        } else if k >= 0. && x.iter().all(|a| *a < 0.) {
            Some(false)
        } else {
            None
        };
        if let Some(in_money) = guaranteed {
            exercise_delta = f64::from(in_money) - put;
            active_delta.fill(exercise_delta);
            if in_money == kind.is_call() {
                value = cp * full_gap();
            }
        } else {
            orders = factors.rules.iter().map(Vec::len).collect();
            nodes = orders
                .iter()
                .try_fold(1usize, |p, &o| p.checked_mul(o))
                .filter(|&p| p <= cfg.max_nodes)
                .ok_or(ChoiError::WorkLimit)?;
            let axes: Vec<_> = orders
                .iter()
                .enumerate()
                .filter(|&(_, o)| *o > 1)
                .map(|(i, _)| i)
                .collect();
            let drift: Vec<_> = factors
                .residual
                .iter()
                .map(|row| -0.5 * row.iter().map(|b| b * b).sum::<f64>())
                .collect();
            let gap = full_gap();
            let small_load = v.iter().all(|b| b.abs() < 1e-4);
            let mut mult_log = vec![0.; m];
            let mut mult = vec![0.; m];
            let mut fx = vec![0.; m];
            let mut logs = vec![0.; m];
            let mut z = vec![0.; axes.len()];
            let mut mean_excess = vec![0.; m];
            for node in 0..nodes {
                let mut idx = node;
                let mut wt = 1.;
                for (p, &j) in axes.iter().enumerate() {
                    let (point, w) = factors.rules[j][idx % orders[j]];
                    idx /= orders[j];
                    wt *= w;
                    z[p] = point;
                }
                for i in 0..m {
                    let log_mult = axes.iter().zip(&z).fold(drift[i], |sum, (&j, &point)| {
                        factors.residual[i][j].mul_add(point, sum)
                    });
                    mult_log[i] = log_mult;
                    mult[i] = checked(log_mult.exp())?;
                    fx[i] = checked(x[i] * mult[i])?;
                    if fx[i] == 0. {
                        return Err(ChoiError::NumericalFailure);
                    }
                }
                let centered =
                    gap.is_finite() && small_load && mult_log.iter().all(|x| x.abs() < 1e-4);
                let d = -boundary(&x, &mult_log, &mut logs, v, k, gap, centered)?;
                let n0 = norm_cdf(cp * d);
                exercise_delta += cp * wt * n0;
                let mut payoff = if centered { gap * n0 } else { -k * n0 };
                for i in 0..m {
                    let nd = norm_cdf(cp * (d + v[i]));
                    active_delta[i] += cp * wt * mult[i] * nd;
                    let excess = mult_log[i].exp_m1();
                    mean_excess[i] += wt * excess;
                    if centered {
                        payoff += x[i] * (excess * n0)
                            + fx[i] * ql_math::normal_cdf_increment(cp * d, cp * v[i]);
                    } else {
                        payoff += fx[i] * nd;
                    }
                }
                value += cp * wt * payoff;
            }
            if cfg.control_variate || !kind.is_call() {
                for i in 0..m {
                    // Call delta minus one = Q[mult]−1 − Q[mult Φ(−d−v)].
                    // Keep the genuine quadrature error from a coarse rule.
                    if !factors::unit_mean(&factors.residual[i], &orders) {
                        active_delta[i] += put * mean_excess[i];
                        if cfg.control_variate {
                            value -= x[i] * active_delta[i] * mean_excess[i];
                        }
                    }
                }
            }
        }
    }
    for i in 0..n {
        if covariance[i][i] == 0. {
            deltas[i] = checked((w(weights[i]) * discount * exercise_delta).to_f64())?;
        }
    }
    for (j, &i) in active.iter().enumerate() {
        deltas[i] = checked((w(weights[i]) * discount * active_delta[j]).to_f64())?;
    }
    let price = checked(df * value)?;
    if price < 0. {
        return Err(ChoiError::NumericalFailure);
    }
    Ok(ChoiBasketResult {
        price,
        forward_deltas: deltas,
        integration_nodes: nodes,
        integration_orders: orders,
    })
}
