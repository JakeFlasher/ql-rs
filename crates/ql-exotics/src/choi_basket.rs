//! Choi's factor-conditioned Gaussian quadrature for European arithmetic baskets.
//! Inputs are expiry forwards and their integrated log-return covariance.
use ql_instruments::OptionType;
use ql_math::{brent_solve, norm_cdf};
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

// Phi(x+h)-Phi(x) at a small signed width. Keeping h separate matters when
// x+h rounds to x. Outside the density expansion use the nearer CDF tail.
fn normal_interval(x: f64, h: f64) -> f64 {
    let mid = x + 0.5 * h;
    if h.abs() * (1. + mid.abs()) < 1e-4 {
        h * ql_math::norm_pdf(mid) * (1. + ((mid * h).powi(2) - h * h) / 24.)
    } else if x > 0. && x + h > 0. {
        norm_cdf(-x) - norm_cdf(-x - h)
    } else {
        norm_cdf(x + h) - norm_cdf(x)
    }
}

fn log_ratio(f: f64, k: f64) -> f64 {
    if (f - k).abs() < 0.5 * k {
        ((f - k) / k).ln_1p()
    } else {
        f.ln() - k.ln()
    }
}

// Forward Black price, with separate ATM-scale normal-CDF increments.
fn vanilla(f: f64, k: f64, b: f64, cp: f64) -> f64 {
    if b == 0. {
        return (cp * (f - k)).max(0.);
    }
    let log_fk = log_ratio(f, k);
    if b < 1e-5 && log_fk.abs() < 8. * b {
        let d2 = log_fk / b - b * 0.5;
        cp * ((f - k) * norm_cdf(cp * d2) + f * normal_interval(cp * d2, cp * b))
    } else {
        ql_vol::black76_undiscounted(f, k, b, 1., cp > 0.)
    }
}

// Each x_i exp(m_i + v_i z - v_i²/2) increases with z when x_i v_i > 0.
// Use unrounded exponential increments near the forward; outside this region
// normalize log magnitudes before exponentiating to bracket far-tail roots.
fn boundary(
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
    let mut k = strike;
    let mut active = Vec::new();
    let mut x = Vec::new();
    for (i, &w) in weights.iter().enumerate() {
        if w == 0. {
            continue;
        }
        let a = checked(w * forwards[i])?;
        if a == 0. {
            return Err(ChoiError::NumericalFailure);
        }
        if covariance[i][i] == 0. {
            k = checked(k - a)?;
        } else {
            active.push(i);
            x.push(a);
        }
    }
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
    let mut orders = Vec::new();
    let mut nodes = 0;
    let mut value = 0.;
    let mut call_prob = 0.;
    let mut call_delta = vec![0.; x.len()];
    if active.is_empty() {
        value = (-cp * k).max(0.);
        call_prob = if k < 0. {
            1.
        } else if k > 0. {
            0.
        } else {
            0.5
        };
    } else if x.len() == 2 && k == 0. && x[0].is_sign_positive() != x[1].is_sign_positive() {
        // Margrabe exchange option (also defined at perfect positive correlation).
        let pos = usize::from(x[0] < 0.);
        let neg = 1 - pos;
        let (a, b) = (x[pos], -x[neg]);
        let (i, j) = (active[pos], active[neg]);
        let c = covariance[i][j];
        let variance = checked((covariance[i][i] - c) + (covariance[j][j] - c))?;
        if variance < 0. {
            return Err(ChoiError::Factorization);
        }
        let sd = variance.sqrt();
        if sd == 0. {
            call_prob = if a > b {
                1.
            } else if a < b {
                0.
            } else {
                0.5
            };
            call_delta.fill(call_prob);
        } else {
            let log_fk = log_ratio(a, b);
            call_prob = norm_cdf((log_fk - 0.5 * (covariance[i][i] - covariance[j][j])) / sd);
            call_delta[pos] = norm_cdf(log_fk / sd + 0.5 * sd);
            call_delta[neg] = norm_cdf(log_fk / sd - 0.5 * sd);
        }
        value = vanilla(a, b, sd, cp);
        nodes = usize::from(sd > 0.);
    } else {
        let cov: Vec<Vec<f64>> = active
            .iter()
            .map(|&i| active.iter().map(|&j| covariance[i][j]).collect())
            .collect();
        let m = active.len();
        let factors = if m == 1 {
            factors::Factors {
                first: vec![cov[0][0].sqrt().copysign(x[0])],
                residual: vec![vec![]],
                rules: vec![],
            }
        } else {
            factors::factors(&x, &cov, cfg)?
        };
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
            call_prob = f64::from(in_money);
            call_delta.fill(call_prob);
            if in_money == kind.is_call() {
                value = cp * (x.iter().sum::<f64>() - k);
            }
        } else if m == 1 {
            let b = v[0];
            let f = x[0].abs();
            let strike_abs = k.abs();
            let d = log_ratio(f, strike_abs) / b - b * 0.5;
            call_prob = norm_cdf(d);
            call_delta[0] = norm_cdf(d + b);
            value = vanilla(f, strike_abs, b.abs(), cp * x[0].signum());
            nodes = 1;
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
            // Sum the strike with the legs. A small final component is still
            // material when the large legs span the strike exactly.
            let mut sum = -k;
            let mut lost = 0.;
            for &a in &x {
                let next = sum + a;
                lost += if sum.abs() >= a.abs() {
                    (sum - next) + a
                } else {
                    (a - next) + sum
                };
                sum = next;
            }
            let gap = sum + lost;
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
                call_prob += wt * norm_cdf(d);
                let n0 = norm_cdf(cp * d);
                let mut payoff = if centered { gap * n0 } else { -k * n0 };
                for i in 0..m {
                    let nd = norm_cdf(d + v[i]);
                    call_delta[i] += wt * mult[i] * nd;
                    let excess = mult_log[i].exp_m1();
                    mean_excess[i] += wt * excess;
                    if centered {
                        payoff += x[i] * (excess * n0) + fx[i] * normal_interval(cp * d, cp * v[i]);
                    } else {
                        payoff += fx[i]
                            * if kind.is_call() {
                                nd
                            } else {
                                norm_cdf(-d - v[i])
                            };
                    }
                }
                value += cp * wt * payoff;
            }
            if cfg.control_variate {
                for i in 0..m {
                    value -= x[i] * (call_delta[i] - f64::from(!kind.is_call())) * mean_excess[i];
                }
            }
        }
    }
    let put = f64::from(!kind.is_call());
    for i in 0..n {
        if covariance[i][i] == 0. {
            deltas[i] = checked(discount * weights[i] * (call_prob - put))?;
        }
    }
    for (j, &i) in active.iter().enumerate() {
        deltas[i] = checked(discount * weights[i] * (call_delta[j] - put))?;
    }
    let price = checked(discount * value)?;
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
