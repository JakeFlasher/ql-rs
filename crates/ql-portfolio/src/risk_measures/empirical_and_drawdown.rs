//! Empirical and parametric VaR/ES, EVaR, drawdown/CDaR optimization, multiple testing, and economic riskiness.

use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::sample_moments::{AntitheticMean, OrderedSum};
use ql_math::scaled_math::scaled_sqrt;

pub(crate) fn dot<T: Real>(x: &[T], y: &[T]) -> T {
    let terms: Vec<_> = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| (Wide::from_f64(1.), [a, b]))
        .collect();
    T::sum_products(&terms)
}

// Avoid scaling by an inactive exposure. Keep weights outside the
// square root until after summation for derivatives at zero weights.
pub(super) fn weighted_norm<T: Real, const N: usize>(terms: [(T, T); N]) -> T {
    let scale = terms
        .iter()
        .fold(0_f64, |m, (w, x)| m.max(w.val().sqrt() * x.val().abs()));
    if scale == 0. {
        return T::zero();
    }
    let factor = Wide::from_f64(1.) / scale / scale;
    T::sum_products(&terms.map(|(w, x)| (factor, [w, x, x]))).sqrt() * scale
}

pub(super) fn validate_confidence(confidence: f64) -> f64 {
    assert!(confidence > 0.5 && confidence < 1.0);
    1.0 - confidence
}

/// Population semi-variance conditional on observations below their mean,
/// with the same N/(N-1) correction used by QuantLib risk statistics.
pub fn semi_variance(returns: &[f64]) -> f64 {
    semi_variance_wide(returns).to_f64()
}

fn semi_variance_wide(returns: &[f64]) -> Wide {
    if returns.is_empty() {
        return Wide::ZERO;
    }
    let mut sample = AntitheticMean::new(false);
    for &x in returns {
        sample.push(x);
    }
    let mean = sample.finish().unwrap_or(f64::NAN);
    regret_wide(returns, mean)
}

pub fn semi_deviation(returns: &[f64]) -> f64 {
    scaled_sqrt(semi_variance_wide(returns)).to_f64()
}

pub fn downside_variance(returns: &[f64]) -> f64 {
    regret(returns, 0.0)
}

pub fn downside_deviation(returns: &[f64]) -> f64 {
    scaled_sqrt(regret_wide(returns, 0.)).to_f64()
}

pub fn regret(returns: &[f64], target: f64) -> f64 {
    regret_wide(returns, target).to_f64()
}

fn regret_wide(returns: &[f64], target: f64) -> Wide {
    if !target.is_finite() {
        return Wide::from_f64(f64::NAN);
    }
    let mut sum = Wide::ZERO;
    let mut count = 0usize;
    for &x in returns {
        if !x.is_finite() {
            return Wide::from_f64(f64::NAN);
        }
        if x < target {
            let gap = Wide::from_f64(x) - Wide::from_f64(target);
            sum = sum + gap * gap;
            count += 1;
        }
    }
    if count <= 1 {
        return Wide::ZERO;
    }
    sum / Wide::from_f64(count as f64 - 1.)
}

// Keep the mass on either side of an order statistic when n * tail
// rounds to an integer. The confidence check makes 1 - confidence exact.
pub(super) struct EmpiricalTail {
    whole: usize,
    fraction: f64,
    mass: Wide,
}

impl EmpiricalTail {
    pub(super) fn new(n: usize, tail: f64) -> Self {
        let n = n as f64;
        let mass = Wide::from_f64(n) * tail;
        let mut whole = mass.to_f64() as usize;
        if n.mul_add(tail, -(whole as f64)) < 0. {
            whole -= 1;
        }
        Self {
            whole,
            fraction: n.mul_add(tail, -(whole as f64)),
            mass,
        }
    }

    // Rows are already worst first. Retain the same order for each exposure.
    pub(super) fn average<R, T: Real>(&self, rows: &[R], value: impl Fn(&R) -> T) -> T {
        if self.whole == 0 {
            return value(&rows[0]);
        }
        let weight = Wide::from_f64(1.) / self.mass;
        let mut terms = Vec::with_capacity(self.whole + 1);
        // The common normalizer cancels across opposing cash flows only
        // if the fractional observation remains a separate factor.
        terms.extend(
            rows[..self.whole]
                .iter()
                .map(|r| (weight, [value(r), T::one()])),
        );
        if self.fraction != 0. {
            terms.push((
                weight,
                [value(&rows[self.whole]), T::from_f64(self.fraction)],
            ));
        }
        T::sum_products(&terms)
    }
}

/// Acerbi--Tasche fractional-tail empirical VaR, with returns interpreted as
/// PnL (negative observations are losses).
pub fn empirical_var(returns: &[f64], confidence: f64) -> f64 {
    let alpha = validate_confidence(confidence);
    assert!(!returns.is_empty());
    if returns.iter().any(|r| !r.is_finite()) {
        return f64::NAN;
    }
    let k = EmpiricalTail::new(returns.len(), alpha).whole;
    -*returns.to_vec().select_nth_unstable_by(k, f64::total_cmp).1
}

/// Coherent finite-sample expected shortfall using the exact fractional-tail
/// estimator from Acerbi--Tasche (2002), Eq. (13).
pub fn empirical_expected_shortfall(returns: &[f64], confidence: f64) -> f64 {
    empirical_var_and_es(returns, confidence).1
}

pub(crate) fn empirical_var_and_es(returns: &[f64], confidence: f64) -> (f64, f64) {
    sort_and_measure_tail(&mut returns.to_vec(), confidence, |&x| x)
}

/// Sort worst first, preserving scenario order for ties.
pub(crate) fn sort_and_measure_tail<R>(
    rows: &mut [R],
    confidence: f64,
    pnl: impl Fn(&R) -> f64,
) -> (f64, f64) {
    let tail = EmpiricalTail::new(rows.len(), validate_confidence(confidence));
    assert!(!rows.is_empty());
    if rows.iter().any(|r| !pnl(r).is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    rows.sort_by(|a, b| pnl(a).total_cmp(&pnl(b)));
    (-pnl(&rows[tail.whole]), -tail.average(rows, pnl))
}

pub fn value_at_risk(returns: &[f64], confidence: f64) -> f64 {
    empirical_var(returns, confidence)
}

pub fn expected_shortfall(returns: &[f64], confidence: f64) -> f64 {
    empirical_expected_shortfall(returns, confidence)
}

// Round the signed loss only after the volatility charge and cash offset combine.
fn location_scale_loss<T: Real>(mean: T, sigma: T, factor: T) -> T {
    if sigma.val() < 0. || !sigma.all_lanes_finite() || !mean.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    sigma.mul_add(factor, -mean)
}

pub fn gaussian_var<T: Real>(mean_pnl: T, std_pnl: T, confidence: f64) -> T {
    assert!(confidence > 0.5 && confidence < 1.0);
    location_scale_loss(
        mean_pnl,
        std_pnl,
        T::from_f64(ql_math::inv_norm_cdf(confidence)),
    )
}

pub fn gaussian_expected_shortfall<T: Real>(mean_pnl: T, std_pnl: T, confidence: f64) -> T {
    assert!(confidence > 0.5 && confidence < 1.0);
    let z = ql_math::inv_norm_cdf(confidence);
    let phi = std::f64::consts::TAU.sqrt().recip() * (-0.5 * z * z).exp();
    location_scale_loss(mean_pnl, std_pnl, T::from_f64(phi / (1.0 - confidence)))
}

pub fn cornish_fisher_var<T: Real>(
    mean_pnl: T,
    std_pnl: T,
    skew: T,
    excess_kurtosis: T,
    confidence: f64,
) -> T {
    assert!(confidence > 0.5 && confidence < 1.0);
    let z = T::from_f64(ql_math::inv_norm_cdf(confidence));
    let z2 = z * z;
    let z3 = z2 * z;
    let adjusted = z - (z2 - 1.0) * skew / 6.0 + (z3 - z * 3.0) * excess_kurtosis / 24.0
        - (z3 * 2.0 - z * 5.0) * skew * skew / 36.0;
    location_scale_loss(mean_pnl, std_pnl, adjusted)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmpiricalRiskStatistics;

impl EmpiricalRiskStatistics {
    pub fn semi_variance(x: &[f64]) -> f64 {
        semi_variance(x)
    }
    pub fn semi_deviation(x: &[f64]) -> f64 {
        semi_deviation(x)
    }
    pub fn downside_variance(x: &[f64]) -> f64 {
        downside_variance(x)
    }
    pub fn downside_deviation(x: &[f64]) -> f64 {
        downside_deviation(x)
    }
    pub fn regret(x: &[f64], target: f64) -> f64 {
        regret(x, target)
    }
    pub fn empirical_var(x: &[f64], confidence: f64) -> f64 {
        empirical_var(x, confidence)
    }
    pub fn empirical_expected_shortfall(x: &[f64], confidence: f64) -> f64 {
        empirical_expected_shortfall(x, confidence)
    }
    pub fn value_at_risk(x: &[f64], confidence: f64) -> f64 {
        empirical_var(x, confidence)
    }
    pub fn expected_shortfall(x: &[f64], confidence: f64) -> f64 {
        empirical_expected_shortfall(x, confidence)
    }
}

pub fn parametric_gaussian_evar<T: Real>(mean: T, std_dev: T, confidence: f64) -> T {
    let alpha = validate_confidence(confidence);
    location_scale_loss(mean, std_dev, T::from_f64((-2.0 * alpha.ln()).sqrt()))
}

// Near-coincident worst losses can require an unrepresentably large tilt.
// Change units at a proven lower bound, before the tilted variance underflows.
pub(crate) fn bracket_tilt<T: Real>(
    loss: &[T],
    high: T,
    mut unit: f64,
    mut residual: impl FnMut(&[T], f64) -> f64,
) -> Option<(Vec<T>, f64, f64, f64)> {
    let mut x: Vec<_> = loss
        .iter()
        .map(|l| T::from_f64((l.val() - high.val()) / unit))
        .collect();
    let (mut lo, mut hi) = (0., 1.);
    while residual(&x, hi) < 0. {
        if hi >= f64::EPSILON.recip() {
            unit /= hi;
            if unit == 0. {
                return None;
            }
            // In these units theta >= 1. Scores beyond this range have
            // zero exponential weight throughout the remaining bracket.
            hi = 1.;
            for (v, l) in x.iter_mut().zip(loss) {
                *v = T::from_f64(((l.val() - high.val()) / unit).max(-f64::EPSILON.recip()));
            }
        }
        lo = hi;
        hi *= 2.;
    }
    for (v, &l) in x.iter_mut().zip(loss) {
        if v.val() > -f64::EPSILON.recip() {
            *v = (l - high) / unit;
        }
    }
    Some((x, unit, lo, hi))
}

/// Compatibility adapter: invalid inputs or checked failures produce NaN
/// without panicking rather than fabricating an optimizer jet.
pub fn entropic_value_at_risk<T: Real>(returns: &[T], confidence: f64) -> T {
    try_entropic_value_at_risk_v16(returns, confidence).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Differentiate the optimal tilt on the interior branch.
pub fn try_entropic_value_at_risk_v16<T: Real>(
    returns: &[T],
    confidence: f64,
) -> Result<T, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if returns.is_empty() || !(confidence > 0.5 && confidence < 1.) {
            return Err("invalid EVaR input");
        }
        let mut losses = Vec::with_capacity(returns.len());
        for &r in returns {
            if !r.all_lanes_finite() {
                return Err("invalid EVaR input");
            }
            losses.push(-r);
        }
        let Some(&high) = losses.iter().max_by(|a, b| a.val().total_cmp(&b.val())) else {
            return Err("invalid EVaR input");
        };
        let low = losses.iter().map(|x| x.val()).fold(f64::INFINITY, f64::min);
        let alpha = 1.0 - confidence;
        let max_mass =
            losses.iter().filter(|x| x.val() == high.val()).count() as f64 / losses.len() as f64;
        // Boundary/tied maxima select an attained loss jet, not a smooth Hessian claim.
        if high.val() == low {
            return Ok(losses[0]);
        }
        if alpha <= max_mass {
            return Ok(high);
        }
        // Opposite extremes can have a finite risk even when their gap overflows.
        let (high, range, units) = if (high.val() - low).is_finite() {
            (high, high.val() - low, 1.)
        } else {
            for x in &mut losses {
                *x = *x * 0.5;
            }
            (high * 0.5, high.val() * 0.5 - low * 0.5, 2.)
        };
        let log_alpha = alpha.ln();
        let n = losses.len() as f64;
        // Uniform masses allow the KL residual to use just two ordered sums.
        fn stationarity<T: Real>(x: impl Iterator<Item = T>, z: T, n: f64, log_alpha: f64) -> T {
            let (mut mass, mut moment) = (T::zero(), T::zero());
            for v in x {
                let e = (z * v).exp();
                mass += e;
                moment += e * v;
            }
            z * (moment / mass) - (mass / n).ln() + log_alpha
        }
        let residual = |x: &[T], z| stationarity(x.iter().map(|v| v.val()), z, n, log_alpha);
        let (x, unit, lo, hi) =
            bracket_tilt(&losses, high, range, residual).ok_or("EVaR root not bracketed")?;
        let root = ql_math::brent_solve(|z| residual(&x, z), lo, hi, 0., 128)
            .map_err(|_| "EVaR root not bracketed")?;
        let jet = stationarity(
            x.iter().map(|v| ql_ad::Jet1::<f64>::constant(v.val())),
            ql_ad::Jet1::variable(root),
            n,
            log_alpha,
        );
        if jet.v.abs() > 1e-12 {
            return Err("EVaR stationarity residual");
        }
        let z = ql_ad::try_ift_lift_1d_iterated(root, jet.dv, |z| {
            stationarity(x.iter().copied(), z, n, log_alpha)
        })
        .map_err(|_| "EVaR implicit lift failed")?;
        let mass = x.iter().fold(T::zero(), |a, &v| a + (z * v).exp());
        let value = (high + ((mass / n).ln() - log_alpha) / z * unit) * units;
        if !value.all_lanes_finite() {
            return Err("non-finite EVaR output");
        }
        Ok(value)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct DrawdownRiskMetrics<T: Real> {
    pub cdar: T,
    pub max_drawdown: T,
    pub average_drawdown: T,
    pub drawdowns: Vec<T>,
}

/// Additive drawdown from the running peak, including the initial zero mark.
/// At tied peaks retain the earlier peak. Equal drawdowns enter the tail in path order.
/// A nonfinite return invalidates the path and its summary statistics.
pub fn conditional_drawdown_at_risk<T: Real>(
    period_returns: &[T],
    confidence: f64,
) -> DrawdownRiskMetrics<T> {
    assert!(!period_returns.is_empty());
    drawdown_tail(period_returns, validate_confidence(confidence)).0
}

fn drawdown_tail<T: Real>(period_returns: &[T], tail: f64) -> (DrawdownRiskMetrics<T>, T) {
    let n = period_returns.len();
    if period_returns.iter().any(|r| !r.all_lanes_finite()) {
        let nan = T::from_f64(f64::NAN);
        return (
            DrawdownRiskMetrics {
                cdar: nan,
                max_drawdown: nan,
                average_drawdown: nan,
                drawdowns: vec![nan; n],
            },
            nan,
        );
    }
    let mut drawdowns = Vec::with_capacity(n);
    let mut mean = AntitheticMean::new(false);
    let mut running = OrderedSum::default();
    for &r in period_returns {
        // d(t)=max(0,d(t−1)−r(t)) avoids subtracting two large peak levels.
        running.add(-r);
        if running.value().val() < 0. {
            running = OrderedSum::default();
        }
        let value = running.value();
        mean.push(value);
        drawdowns.push(value);
    }
    let mut sorted = drawdowns.clone();
    sorted.sort_by(|a, b| b.val().total_cmp(&a.val()));
    let tail = EmpiricalTail::new(n, tail);
    let threshold = sorted[tail.whole];
    let cdar = tail.average(&sorted, |&d| d);
    (
        DrawdownRiskMetrics {
            cdar,
            max_drawdown: sorted[0],
            average_drawdown: mean.finish().unwrap_or_else(|_| T::from_f64(f64::NAN)),
            drawdowns,
        },
        threshold,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeanCdarPortfolioSpec<T: Real = f64> {
    pub path_asset_returns: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub cdar_aversion: T,
    pub confidence: f64,
    pub smoothing_eps: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeanCdarPortfolioResult<T: Real> {
    pub weights: Vec<T>,
    pub cdar: T,
    pub dar_threshold: T,
    pub max_drawdown: T,
    pub expected_return: T,
    pub drawdown_path: Vec<T>,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum PathRisk {
    Drawdown,
    Expectile,
}

// The fitted simplex is common to the path and scenario objectives. Only
// the scalar fit and the transformation from returns into losses differ.
struct RiskFit<T> {
    rows: Vec<Vec<T>>,
    reward: Vec<T>,
    penalty: T,
    confidence: f64,
    width: f64,
    kind: PathRisk,
}

type Quadratic<T> = crate::allocation::BoxConstrainedMarkowitzSpec<T>;
type Failure = crate::allocation::AllocationError;

fn hinge<T: Real>(x: T, eps: T) -> (T, T, T) {
    let (h, p, r) = crate::allocation::smooth_hinge(x, eps);
    let z = eps / r;
    (h, p, z * z * 0.5 / r)
}

// The smoothed expectile balances τ h(u) against (1−τ) h(−u), with the
// constant removed so a constant loss is its own expectile.
fn expectile_residual<T: Real>(losses: impl Iterator<Item = T>, z: T, tau: f64, eps: T) -> (T, T) {
    let mut residual = T::zero();
    let mut density = T::zero();
    for l in losses {
        let u = l - z;
        let (h, p, _) = hinge(u, eps);
        residual += u * (1. - tau) + (h - eps * 0.5) * (2. * tau - 1.);
        density += T::from_f64(1. - tau) + p * (2. * tau - 1.);
    }
    (residual, density)
}

fn expectile_center<T: Real>(losses: &[T], tau: f64, eps: T) -> Result<T, Failure> {
    let lo = losses.iter().map(|x| x.val()).fold(f64::INFINITY, f64::min);
    let hi = losses
        .iter()
        .map(|x| x.val())
        .fold(f64::NEG_INFINITY, f64::max);
    let center = if lo == hi {
        lo
    } else {
        ql_math::brent_solve(
            |z| expectile_residual(losses.iter().map(|x| x.val()), z, tau, eps.val()).0,
            lo,
            hi,
            0.,
            256,
        )
        .map_err(|_| Failure::SingularCovariance)?
    };
    let mut z = T::from_f64(center);
    for _ in 0..2 {
        let (f, p) = expectile_residual(losses.iter().copied(), z, tau, eps);
        z += f / p;
    }
    Ok(z)
}

impl<T: Real> RiskFit<T> {
    // Return the marginal risk and the density for each loss. In both
    // cases eliminating the fitted level leaves a centered Gram matrix.
    fn derivatives(&self, losses: &[T]) -> Result<(Vec<T>, Vec<T>), Failure> {
        let eps = T::from_f64(self.width);
        let tau = self.confidence;
        let mut slopes = Vec::with_capacity(losses.len());
        let mut density = Vec::with_capacity(losses.len());
        let mass = match self.kind {
            PathRisk::Expectile => {
                let z = expectile_center(losses, tau, eps)?;
                let mut count = T::zero();
                for &l in losses {
                    let (_, p, h) = hinge(l - z, eps);
                    let slope = T::from_f64(1. - tau) + p * (2. * tau - 1.);
                    slopes.push(slope);
                    density.push(h * (2. * tau - 1.));
                    count += slope;
                }
                count
            }
            PathRisk::Drawdown if tau == 1. => {
                // Smooth maximum for the maximum-drawdown endpoint.
                let high = losses
                    .iter()
                    .map(|x| x.val())
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut count = T::zero();
                for &l in losses {
                    let p = ((l - high) / eps).exp();
                    slopes.push(p);
                    density.push(p / eps);
                    count += p;
                }
                count
            }
            PathRisk::Drawdown => {
                let count = T::from_f64(losses.len() as f64 * (1. - tau));
                let z = crate::allocation::smooth_cvar_threshold(losses, count, eps)?;
                for &l in losses {
                    let (_, p, h) = hinge(l - z, eps);
                    slopes.push(p);
                    density.push(h);
                }
                count
            }
        };
        for x in slopes.iter_mut().chain(&mut density) {
            *x *= self.penalty / mass;
        }
        Ok((slopes, density))
    }

    fn model(&self, w: &[T]) -> Result<(Quadratic<T>, Vec<T>), Failure> {
        let n = w.len();
        let mut loss = Vec::with_capacity(self.rows.len());
        let mut derivatives = Vec::with_capacity(self.rows.len());
        let mut path = Vec::new();
        let mut d = vec![T::zero(); n];
        let mut value = T::zero();
        for row in &self.rows {
            let l = -dot(row, w);
            if self.kind == PathRisk::Drawdown {
                let (h, p, b) = hinge(value + l, T::from_f64(self.width));
                value = h;
                for (g, &r) in d.iter_mut().zip(row) {
                    *g -= r;
                }
                path.push((d.clone(), p, b));
                for g in &mut d {
                    *g *= p;
                }
            } else {
                value = l;
                for (g, &r) in d.iter_mut().zip(row) {
                    *g = -r;
                }
            }
            loss.push(value);
            derivatives.push(d.clone());
        }
        let (slopes, density) = self.derivatives(&loss)?;
        let mut gradient: Vec<_> = self.reward.iter().map(|&x| -x).collect();
        let mut hessian = vec![vec![T::zero(); n]; n];
        let curvature_center = if self.kind == PathRisk::Expectile {
            &slopes
        } else {
            &density
        };
        let mass = curvature_center.iter().fold(T::zero(), |a, &x| a + x);
        let mut center = vec![T::zero(); n];
        for (t, row) in derivatives.iter().enumerate() {
            for j in 0..n {
                gradient[j] += slopes[t] * row[j];
                if mass.val() > 0. {
                    center[j] += curvature_center[t] / mass * row[j];
                }
            }
        }
        let mut outer = |d: &[T], a: T| {
            for i in 0..n {
                for j in 0..=i {
                    hessian[i][j] += a * d[i] * d[j];
                    hessian[j][i] = hessian[i][j];
                }
            }
        };
        for (row, b) in derivatives.iter_mut().zip(density) {
            for j in 0..n {
                row[j] -= center[j];
            }
            outer(row, b);
        }
        // Propagate the future dependence on each running drawdown once.
        let mut adjoint = T::zero();
        for (t, (d, p, b)) in path.iter().enumerate().rev() {
            adjoint += slopes[t];
            outer(d, adjoint * *b);
            adjoint *= *p;
        }
        let expected_returns = hessian
            .iter()
            .zip(&gradient)
            .map(|(h, &g)| dot(h, w) - g)
            .collect();
        Ok((
            Quadratic {
                covariance: hessian,
                expected_returns,
                risk_aversion: T::one(),
                lower_bounds: vec![T::zero(); n],
                upper_bounds: vec![T::one(); n],
            },
            gradient,
        ))
    }
}

impl RiskFit<f64> {
    fn minimize(&self) -> Result<Vec<f64>, Failure> {
        let n = self.reward.len();
        let mut w = vec![1. / n as f64; n];
        if n == 1 {
            return Ok(w);
        }
        for _ in 0..128 {
            let (mut model, grad) = self.model(&w)?;
            let buy = (0..n).min_by(|&i, &j| grad[i].total_cmp(&grad[j])).unwrap();
            let sell = (0..n)
                .filter(|&i| w[i] > 0.)
                .max_by(|&i, &j| grad[i].total_cmp(&grad[j]))
                .ok_or(Failure::SingularCovariance)?;
            let gap = grad[sell] - grad[buy];
            let h = (0..n).map(|j| model.covariance[j][j]).fold(0., f64::max);
            let scale = grad.iter().map(|x| x.abs()).fold(0., f64::max);
            if gap <= 1e-12 * scale + 32. * f64::EPSILON * h {
                return Ok(w);
            }
            // Damping is confined to the trial step. At a singular trial
            // use the best feasible pairwise transfer.
            let damp = 1e-9 * h.max(gap);
            for j in 0..n {
                model.covariance[j][j] += damp;
                model.expected_returns[j] += damp * w[j];
            }
            let mut candidate = crate::allocation::try_box_constrained_markowitz_weights(&model)
                .unwrap_or_else(|_| w.clone());
            let directional = |g: &[f64], target: &[f64]| {
                (0..n)
                    .map(|i| (g[i] - g[buy]) * (target[i] - w[i]))
                    .sum::<f64>()
            };
            if directional(&grad, &candidate) >= 0. {
                candidate.clone_from(&w);
                candidate[buy] += w[sell];
                candidate[sell] = 0.;
            }
            let step = |t: f64| -> Vec<f64> {
                w.iter()
                    .zip(&candidate)
                    .map(|(&x, &y)| (1. - t) * x + t * y)
                    .collect()
            };
            let derivative = |t: f64| {
                self.model(&step(t))
                    .map_or(f64::NAN, |(_, g)| directional(&g, &candidate))
            };
            if derivative(1.) <= 0. {
                w = candidate;
            } else {
                let t = ql_math::brent_solve(derivative, 0., 1., 0., 128)
                    .map_err(|_| Failure::SingularCovariance)?;
                w = step(t);
            }
        }
        Err(Failure::SingularCovariance)
    }
}

pub(super) fn scenario_weights<T: Real>(
    kind: PathRisk,
    rows: &[Vec<T>],
    reward: &[T],
    penalty: T,
    tau: f64,
    width: f64,
) -> Vec<T> {
    let n = reward.len();
    if !tau.is_finite()
        || !width.is_finite()
        || !penalty.all_lanes_finite()
        || rows
            .iter()
            .flatten()
            .chain(reward)
            .any(|x| !x.all_lanes_finite())
    {
        return vec![T::from_f64(f64::NAN); n];
    }
    let tau = tau.clamp(0.5, 1.);
    let unit = rows
        .iter()
        .flatten()
        .map(|x| x.val().abs())
        .fold(width, f64::max);
    let primal = RiskFit {
        rows: rows
            .iter()
            .map(|r| r.iter().map(|x| x.val() / unit).collect())
            .collect(),
        reward: reward
            .iter()
            .map(|x| (x.val() - reward[0].val()) / unit)
            .collect(),
        penalty: penalty.val(),
        confidence: tau,
        width: width / unit,
        kind,
    };
    let Ok(values) = primal.minimize() else {
        return vec![T::from_f64(f64::NAN); n];
    };
    let mut weights: Vec<_> = values.iter().map(|&v| T::from_f64(v)).collect();
    if values.iter().filter(|&&w| w > 0.).count() > 1
        && rows
            .iter()
            .flatten()
            .chain(reward)
            .chain([&penalty])
            .any(|x| x.has_nonzero_derivative_lanes())
    {
        let state: Vec<_> = values
            .iter()
            .map(|&v| if v > 0. { 0 } else { -1 })
            .collect();
        let result = ql_ad::TapeScope::rollback_on_err(|| {
            let scaled = RiskFit {
                rows: rows
                    .iter()
                    .map(|r| r.iter().map(|&x| x / unit).collect())
                    .collect(),
                reward: reward.iter().map(|&x| (x - reward[0]) / unit).collect(),
                penalty,
                confidence: tau,
                width: width / unit,
                kind,
            };
            let mut active = weights.clone();
            for _ in 0..2 {
                let (model, _) = scaled.model(&active)?;
                active = crate::allocation::solve_markowitz_partition(&model, &state)?;
            }
            Ok::<_, Failure>(active)
        });
        if let Ok(active) = result {
            for (w, a) in weights.iter_mut().zip(active) {
                *w += a - a.val();
            }
        }
    }
    weights
}

/// Maximize expected return minus the penalty times smoothed CDaR on
/// the long-only simplex. Allocation uses h(x)=(x+√(x²+ε²))/2 for both
/// running drawdown and tail excess. Confidence one uses a smooth maximum.
/// All reported drawdowns and the fractional tail use the actual path.
/// At ties keep path order and differentiate the selected active face.
/// A singular face keeps its primal allocation fixed. A failed primal fit
/// returns NaN weights. Nonpositive widths use 1e−5 in return units.
pub fn optimize_mean_cdar_portfolio<T: Real>(
    spec: &MeanCdarPortfolioSpec<T>,
) -> MeanCdarPortfolioResult<T> {
    let n = spec.expected_returns.len();
    if n == 0
        || spec.path_asset_returns.is_empty()
        || spec.path_asset_returns.iter().any(|r| r.len() != n)
    {
        return MeanCdarPortfolioResult {
            weights: Vec::new(),
            cdar: T::zero(),
            dar_threshold: T::zero(),
            max_drawdown: T::zero(),
            expected_return: T::zero(),
            drawdown_path: Vec::new(),
        };
    }
    let width = if spec.smoothing_eps > 0. {
        spec.smoothing_eps
    } else {
        1e-5
    };
    let weights = scenario_weights(
        PathRisk::Drawdown,
        &spec.path_asset_returns,
        &spec.expected_returns,
        spec.cdar_aversion.max_val(T::zero()),
        spec.confidence,
        width,
    );
    let series: Vec<_> = spec
        .path_asset_returns
        .iter()
        .map(|row| dot(row, &weights))
        .collect();
    let (risk, dar_threshold) = drawdown_tail(&series, 1. - spec.confidence.clamp(0.5, 1.));
    MeanCdarPortfolioResult {
        expected_return: dot(&spec.expected_returns, &weights),
        weights,
        cdar: risk.cdar,
        dar_threshold,
        max_drawdown: risk.max_drawdown,
        drawdown_path: risk.drawdowns,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaconOmegaSortinoBurkeDrawdownSpec<T: Real = f64> {
    pub period_returns: Vec<T>,
    pub mar_threshold: T,
    pub risk_free_rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaconOmegaSortinoBurkeDrawdownReport<T: Real = f64> {
    pub mean_return: T,
    pub upside_potential_lpm1: T,
    pub downside_shortfall_lpm1: T,
    pub keating_shadwick_omega_ratio: T,
    pub omega_put_call_parity_error: T,
    pub downside_deviation: T,
    pub sortino_ratio: T,
    pub kappa_three_ratio: T,
    pub ulcer_drawdown_index: T,
    pub martin_ulcer_ratio: T,
    pub burke_drawdown_ratio: T,
}

/// Per-period arithmetic returns, threshold and risk-free rate. The
/// partial moments divide by the full sample size. At a threshold tie
/// split the first derivative equally between the gain and shortfall.
/// If all observations equal the threshold, report neutral Omega (1)
/// and zero Sortino and Kappa. Gains with no shortfall give +∞.
///
/// For simple returns ≥ −1, Martin uses every period's relative drawdown
/// from the high-water mark including initial wealth. Burke uses one
/// trough per episode including the last open one (Bacon, 2023, §5,
/// eqs. 5.76–5.78). Both use mean excess return without annualizing.
/// With no drawdowns, use IEEE division. Empty samples return NaNs.
pub fn evaluate_bacon_omega_sortino_and_burke_drawdown<T: Real>(
    s: &BaconOmegaSortinoBurkeDrawdownSpec<T>,
) -> BaconOmegaSortinoBurkeDrawdownReport<T> {
    use ql_math::scaled_math::hypot;
    let n = s.period_returns.len() as f64;
    let mut returns = AntitheticMean::new(false);
    let mut over_target = AntitheticMean::new(false);
    let mut over_cash = AntitheticMean::new(false);
    let mut gains = AntitheticMean::new(false);
    let mut losses = AntitheticMean::new(false);
    let scale = s
        .period_returns
        .iter()
        .fold(0.0_f64, |a, r| a.max(s.mar_threshold.val() - r.val()));
    let (mut l2, mut l3) = (T::zero(), T::zero());
    let (mut underwater, mut troughs) = (T::zero(), T::zero());
    let (mut log_relative, mut trough) = (T::zero(), T::zero());
    for &r in &s.period_returns {
        returns.push(r);
        let x = r - s.mar_threshold;
        over_target.push(x);
        over_cash.push(r - s.risk_free_rate);
        let loss = if x.val() == 0. {
            -x * 0.5
        } else {
            (-x).max_val(T::zero())
        };
        gains.push(x + loss);
        losses.push(loss);
        if scale > 0. {
            let z = loss / scale;
            l2 += z * z;
            l3 += z * z * z;
        }

        // Log relative wealth never grows above zero. A total loss is absorbing.
        log_relative = if r.val() == -1. {
            T::from_f64(f64::NEG_INFINITY)
        } else {
            log_relative + r.ln_1p()
        };
        if log_relative.val() >= 0. {
            if trough.val() > 0. {
                troughs = hypot(troughs, trough);
                trough = T::zero();
            }
            log_relative = T::zero();
        } else {
            let dd = -log_relative.exp_m1();
            underwater = hypot(underwater, dd);
            trough = trough.max_val(dd);
        }
    }
    if trough.val() > 0. {
        troughs = hypot(troughs, trough);
    }
    let nan = T::from_f64(f64::NAN);
    let mean = returns.finish().unwrap_or(nan);
    let up = gains.finish().unwrap_or(nan);
    let dn = losses.finish().unwrap_or(nan);
    if scale > 0. || n == 0. {
        l2 = (l2 / n).sqrt() * scale;
        l3 = (l3 / n).powf(1. / 3.) * scale;
    }
    let flat = up.val() == 0. && dn.val() == 0.;
    let ui = underwater / n.sqrt();
    let ex = over_cash.finish().unwrap_or(nan);
    let excess = over_target.finish().unwrap_or(nan);
    BaconOmegaSortinoBurkeDrawdownReport {
        mean_return: mean,
        upside_potential_lpm1: up,
        downside_shortfall_lpm1: dn,
        keating_shadwick_omega_ratio: if flat { T::one() } else { up / dn },
        omega_put_call_parity_error: (up - dn - excess).abs(),
        downside_deviation: l2,
        sortino_ratio: if flat { T::zero() } else { excess / l2 },
        kappa_three_ratio: if flat { T::zero() } else { excess / l3 },
        ulcer_drawdown_index: ui,
        martin_ulcer_ratio: ex / ui,
        burke_drawdown_ratio: ex / troughs,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HarveyLiuZhuMultipleTestingSharpeSpec<T: Real = f64> {
    pub focal_sharpe_ratio: T,
    pub benchmark_sharpe_sr0: T,
    pub sample_length_t: usize,
    pub return_skewness: T,
    pub return_kurtosis_pearson: T,
    pub num_independent_trials_m: usize,
    pub cross_sectional_sharpe_std: T,
    pub confidence_z_alpha: T,
    pub candidate_t_stats: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HarveyLiuZhuMultipleTestingSharpeReport<T: Real = f64> {
    pub sharpe_standard_error: T,
    pub probabilistic_sharpe_ratio_psr: T,
    pub minimum_track_record_length_mintrl: T,
    pub expected_max_false_sharpe_sr0_star: T,
    pub deflated_sharpe_ratio_dsr: T,
    pub raw_two_sided_p_values: Vec<T>,
    pub bonferroni_adjusted_p_values: Vec<T>,
    pub holm_adjusted_p_values: Vec<T>,
    pub bhy_fdr_adjusted_p_values: Vec<T>,
    pub bhy_haircut_sharpe_ratios: Vec<T>,
}

/// Bailey–López de Prado probabilistic and deflated Sharpe ratios use
/// Pearson kurtosis (normal = 3) and T−1 degrees of freedom, with a
/// minimum of one. A Sharpe at or below the benchmark has infinite
/// minimum track-record length.
///
/// Normal two-sided tests use m=max(trials, supplied statistics). Treat
/// unreported tests as p=1. The adjusted magnitudes scale the focal Sharpe
/// by the ratio of adjusted to original absolute z, preserving caller order.
pub fn evaluate_harvey_liu_zhu_multiple_testing_and_mintrl<T: Real>(
    s: &HarveyLiuZhuMultipleTestingSharpeSpec<T>,
) -> HarveyLiuZhuMultipleTestingSharpeReport<T> {
    let sr = s.focal_sharpe_ratio;
    let variance = (T::one() - s.return_skewness * sr
        + (s.return_kurtosis_pearson - 1.) * 0.25 * sr * sr)
        .abs();
    let df = s.sample_length_t.saturating_sub(1).max(1) as f64;
    let se = (variance / df).sqrt();
    let gap = sr - s.benchmark_sharpe_sr0;
    let mintrl = if gap.val() > 0. {
        let ratio = s.confidence_z_alpha / gap;
        T::one() + variance * ratio * ratio
    } else {
        T::from_f64(f64::INFINITY)
    };
    let n = s.candidate_t_stats.len();
    let m = s.num_independent_trials_m.max(n).max(1);
    let count = m as f64;
    let maxfalse = if m == 1 {
        s.benchmark_sharpe_sr0
    } else {
        let gamma = std::f64::consts::EULER_GAMMA;
        let z1 = -ql_math::inv_norm_cdf(1. / count);
        let z2 = -ql_math::inv_norm_cdf(1. / (count * std::f64::consts::E));
        s.benchmark_sharpe_sr0 + s.cross_sectional_sharpe_std * ((1. - gamma) * z1 + gamma * z2)
    };
    let probability = |difference: T| {
        if se.val() == 0. {
            T::from_f64(if difference.val() == 0. {
                0.5
            } else if difference.val() > 0. {
                1.
            } else {
                0.
            })
        } else {
            (difference / se).norm_cdf()
        }
    };
    let raw: Vec<_> = s
        .candidate_t_stats
        .iter()
        .map(|z| (-z.abs()).norm_cdf() * 2.)
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| raw[a].val().total_cmp(&raw[b].val()));
    let c_m = if m == 1 {
        1.
    } else {
        crate::factor_and_shrinkage::harmonic_number(count)
    };
    let mut bon = vec![T::zero(); n];
    let mut holm = vec![T::zero(); n];
    let mut bhy = vec![T::zero(); n];
    let mut hair = vec![T::zero(); n];
    let mut running_holm = T::zero();
    for (rank, &idx) in order.iter().enumerate() {
        bon[idx] = (raw[idx] * count).min_val(T::one());
        let cand = (raw[idx] * (m - rank) as f64).min_val(T::one());
        running_holm = running_holm.max_val(cand);
        holm[idx] = running_holm;
    }
    let mut running_bhy = T::one();
    for (rank, &idx) in order.iter().enumerate().rev() {
        let cand = raw[idx] * (count * c_m / (rank + 1) as f64);
        running_bhy = running_bhy.min_val(cand);
        bhy[idx] = running_bhy;
        let z = s.candidate_t_stats[idx].abs();
        if z.val() > 0. {
            let adjusted = -ql_math::inv_norm_cdf(running_bhy * 0.5);
            hair[idx] = sr * (adjusted / z).min_val(T::one());
        }
    }
    HarveyLiuZhuMultipleTestingSharpeReport {
        sharpe_standard_error: se,
        probabilistic_sharpe_ratio_psr: probability(gap),
        minimum_track_record_length_mintrl: mintrl,
        expected_max_false_sharpe_sr0_star: maxfalse,
        deflated_sharpe_ratio_dsr: probability(sr - maxfalse),
        raw_two_sided_p_values: raw,
        bonferroni_adjusted_p_values: bon,
        holm_adjusted_p_values: holm,
        bhy_fdr_adjusted_p_values: bhy,
        bhy_haircut_sharpe_ratios: hair,
    }
}

/// Specification for the Aumann & Serrano (2008, *Journal of Political
/// Economy* 116(5), 810–836) Economic Index of Riskiness $R(g) = 1 / \alpha^*$,
/// defined as the reciprocal of the unique positive CARA risk-aversion
/// parameter $\alpha^* > 0$ at which an investor is indifferent between
/// accepting or rejecting gamble $g$:
/// $$\mathbb{E}\left[\exp\left(-\frac{g}{R(g)}\right)\right] = 1.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AumannSerranoEconomicRiskinessSpec<T: Real> {
    /// Positive expected gamble payoff $\mu_g > 0$ (e.g., `4.5`).
    pub expected_payoff_mu: T,
    /// Diffusive Gaussian payoff standard deviation $\sigma_g > 0$ (e.g., `11.0`).
    pub gaussian_payoff_volatility: T,
    /// Downside jump-loss arrival probability $p_{\text{loss}} \in (0, 1)$ (e.g., `0.06`).
    pub tail_loss_probability: T,
    /// Downside jump-loss severity $L_{\text{tail}} > 0$ (e.g., `18.0`).
    pub tail_loss_severity: T,
}

/// Analytics returned by [`evaluate_aumann_serrano_economic_riskiness_index`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AumannSerranoEconomicRiskinessAnalytics<T: Real> {
    /// Pure-Gaussian benchmark riskiness $R_{\text{Gauss}} = \sigma_g^2 / (2 \mu_g)$.
    pub gaussian_benchmark_riskiness: T,
    /// Aumann–Serrano Economic Index of Riskiness $R(g) > R_{\text{Gauss}}$.
    pub aumann_serrano_riskiness_index: T,
    /// Critical CARA acceptance threshold $\alpha^* = 1 / R(g)$.
    pub critical_cara_acceptance_alpha: T,
    /// Tail-loss amplification ratio $R(g) / R_{\text{Gauss}} > 1$.
    pub tail_riskiness_amplification_ratio: T,
}

/// Evaluates the Aumann & Serrano (2008) Economic Index of Riskiness $R(g)$
/// for the compensated jump-diffusion approximation, using the downside
/// probability as the one-period Poisson intensity.
#[inline]
pub fn evaluate_aumann_serrano_economic_riskiness_index<T: Real>(
    spec: &AumannSerranoEconomicRiskinessSpec<T>,
) -> AumannSerranoEconomicRiskinessAnalytics<T> {
    // Keep the legacy fallbacks outside the documented positive domain.
    let positive = |x: T, default| {
        if x.val() > 0. {
            x
        } else {
            T::from_f64(default)
        }
    };
    let mu = positive(spec.expected_payoff_mu, 0.1);
    let sig = positive(spec.gaussian_payoff_volatility, 0.5);
    let loss = positive(spec.tail_loss_severity, 0.5);
    let p = spec.tail_loss_probability;
    let p = if p.val() > 0. && p.val() < 1. {
        p
    } else {
        p.max_val(T::from_f64(0.001)).min_val(T::from_f64(0.5))
    };

    // Scale both the diffusion and the jump before squaring. Divide the
    // cumulant by x = alpha * unit to exclude its trivial root at zero.
    let (unit, sigma, jump) = if sig.val() > loss.val() {
        (sig, T::one(), loss / sig)
    } else {
        (loss, sig / loss, T::one())
    };
    let m = mu / unit;
    let v = sigma * sigma;
    fn residual<T: Real>(x: T, [m, v, p, jump]: [T; 4]) -> T {
        let y = x * jump;
        let premium = if y.val() > 700. {
            // The product p * jump * exp(y) / y can fit when exp(y) does not.
            (p.ln() + jump.ln() + y - y.ln()).exp() - p * jump * (T::one() + T::one() / y)
        } else if y.val() > 0.5 {
            jump * (p * (y.exp_m1() / y - 1.))
        } else {
            jump * (p * (y * ql_math::ou_moments::decay_moment2(-y)))
        };
        v * (x * 0.5) + premium - m
    }
    let params = [m, v, p, jump];
    let values = params.map(T::val);
    let solve = || {
        use ql_ad::Jet1;
        let mut hi = 1.;
        let f = |x: f64| {
            let g = residual(x, values);
            if g == f64::INFINITY { f64::MAX } else { g }
        };
        while hi < f64::MAX && f(hi) < 0. {
            hi = (hi * 2.).min(f64::MAX);
        }
        let root = ql_math::brent_solve(f, 0., hi, 0., 128).ok()?;
        let slope = residual(Jet1::<f64>::variable(root), values.map(Jet1::constant)).dv;
        ql_ad::try_ift_lift_1d_iterated(root, slope, |x| residual(x, params)).ok()
    };
    let x = solve().unwrap_or_else(|| T::from_f64(f64::NAN));
    let r_gauss = ql_math::scaled_math::mul_ratio(sig * 0.5, sig, mu);
    let alpha = x / unit;
    let r_as = unit / x;
    let amp_ratio = r_as / r_gauss;

    AumannSerranoEconomicRiskinessAnalytics {
        gaussian_benchmark_riskiness: r_gauss,
        aumann_serrano_riskiness_index: r_as,
        critical_cara_acceptance_alpha: alpha,
        tail_riskiness_amplification_ratio: amp_ratio,
    }
}

/// Configuration for Foster & Hart (2009) operational no-bankruptcy critical wealth riskiness measure.
///
/// Reference: Foster, D. P., & Hart, S. (2009), "An Operational Measure of Riskiness",
/// *Journal of Political Economy* 117(5), 785–814.
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct FosterHartOperationalNoBankruptcyRiskinessConfig<T: Real> {
    /// Positive upside gain `G_up > 0` of the gamble.
    pub upside_gain_amount: T,
    /// Probability `p_up` of the upside gain (`0 < p_up < 1`).
    pub upside_probability: T,
    /// Moderate loss `L_mid > 0` with probability `p_mid`.
    pub moderate_loss_amount: T,
    /// Probability `p_mid` of the moderate loss (`p_tail = 1 - p_up - p_mid > 0`).
    pub moderate_loss_probability: T,
    /// Severe maximum loss `L_max > L_mid` (determining the lower bound of critical wealth `R(g) > L_max`).
    pub maximum_loss_amount: T,
}

/// Newton-Raphson iteration point for [`FosterHartOperationalNoBankruptcyRiskinessReport`].
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct FosterHartNewtonIterationPoint<T: Real> {
    /// Iteration step `k`.
    pub iteration_step: usize,
    /// Critical wealth iterate `R_k`.
    pub critical_wealth_iterate: T,
    /// Logarithmic no-bankruptcy residual `E[\ln(1 + g / R_k)]`.
    pub log_wealth_residual: T,
}

/// Output report for [`evaluate_foster_hart_operational_no_bankruptcy_riskiness`].
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct FosterHartOperationalNoBankruptcyRiskinessReport<T: Real> {
    /// Expected monetary value `E[g] > 0` of the gamble.
    pub expected_gamble_payoff: T,
    /// Foster & Hart (2009) operational critical wealth `R_{\text{FH}}(g) > L_{\max}` solving `E[\ln(1 + g / R(g))] = 0`.
    pub foster_hart_critical_wealth_riskiness: T,
    /// Excess critical wealth cushion above maximum loss (`R_{\text{FH}}(g) - L_{\max} > 0`).
    pub critical_wealth_cushion_over_max_loss: T,
    /// Ratio of Foster-Hart operational riskiness to maximum loss (`R_{\text{FH}} / L_{\max}`).
    pub operational_to_max_loss_multiple: T,
    /// 4-step smooth Newton-Raphson convergence trace.
    pub newton_profile: [FosterHartNewtonIterationPoint<T>; 4],
}

/// Evaluates Foster & Hart (2009) operational critical wealth riskiness `E[\ln(1 + g / R(g))] = 0`.
#[inline]
pub fn evaluate_foster_hart_operational_no_bankruptcy_riskiness<T: Real>(
    cfg: &FosterHartOperationalNoBankruptcyRiskinessConfig<T>,
) -> FosterHartOperationalNoBankruptcyRiskinessReport<T> {
    let g_up = cfg.upside_gain_amount;
    let p_up = cfg.upside_probability;
    let l_mid = cfg.moderate_loss_amount;
    let p_mid = cfg.moderate_loss_probability;
    let l_max = cfg.maximum_loss_amount;

    let one = Wide::from_f64(1.);
    let p_tail = T::sum_products(&[(one, [T::one()]), (-one, [p_up]), (-one, [p_mid])]);
    // Expand the residual probability so a near-fair gain survives cancellation.
    let expected_gamble_payoff = T::sum_products(&[
        (one, [p_up, g_up]),
        (-one, [p_mid, l_mid]),
        (one, [p_up, l_max]),
        (one, [p_mid, l_max]),
        (-one, [T::one(), l_max]),
    ]);
    // t = -ln(1 - L_max / R) keeps the severe-loss log finite even when
    // R is very close to L_max. Divide by t to exclude the zero root.
    let gain = g_up / l_max;
    let loss = l_mid / l_max;
    let mean = expected_gamble_payoff / l_max;
    fn growth<T: Real>(t: T, g: T, l: T, mean: T, p: T, q: T, r: T) -> (T, T, T) {
        let x = -(-t).exp_m1();
        let up = x * g;
        let down = x * l;
        let (value, slope) = if up.val() < 0.1 && x.val() < 0.1 {
            // Near a fair gamble, isolate the tiny mean instead of subtracting
            // the linear terms in the three logarithms. h(z) = log1p(z)/z - 1.
            let h = |z: T| {
                (2..=17)
                    .rev()
                    .fold(T::zero(), |a, k| -z * (a + 1. / k as f64))
            };
            let value = x * (mean + p * g * h(up) - q * l * h(-down) - r * h(-x));
            let curvature =
                p * g * g / (T::one() + up) + q * l * l / (T::one() - down) + r / (T::one() - x);
            (value, (T::one() - x) * (mean - x * curvature))
        } else {
            let value = p * up.ln_1p() + q * (-down).ln_1p() - r * t;
            let slope = (-t).exp() * (p * g / (T::one() + up) - q * l / (T::one() - down)) - r;
            (value, slope)
        };
        (x, value, slope)
    }
    let scaled_residual = |t: f64| {
        if t == 0. {
            return mean.val();
        }
        growth(
            t,
            gain.val(),
            loss.val(),
            mean.val(),
            p_up.val(),
            p_mid.val(),
            p_tail.val(),
        )
        .1 / t
    };
    let upper = 2. * p_up.val() * gain.val().ln_1p() / p_tail.val();
    let root = ql_math::brent_solve(scaled_residual, 0., upper, 0., 128).unwrap_or(f64::NAN);
    let mut t = T::from_f64(root);
    let evaluate = |t| growth(t, gain, loss, mean, p_up, p_mid, p_tail);
    let (mut x, mut residual, mut slope) = evaluate(t);
    let newton_profile = core::array::from_fn(|i| {
        t -= residual / slope;
        (x, residual, slope) = evaluate(t);
        FosterHartNewtonIterationPoint {
            iteration_step: i + 1,
            critical_wealth_iterate: l_max / x,
            log_wealth_residual: residual,
        }
    });

    let foster_hart_critical_wealth_riskiness = newton_profile[3].critical_wealth_iterate;
    let critical_wealth_cushion_over_max_loss = foster_hart_critical_wealth_riskiness * (-t).exp();
    let operational_to_max_loss_multiple = T::one() / x;

    FosterHartOperationalNoBankruptcyRiskinessReport {
        expected_gamble_payoff,
        foster_hart_critical_wealth_riskiness,
        critical_wealth_cushion_over_max_loss,
        operational_to_max_loss_multiple,
        newton_profile,
    }
}
