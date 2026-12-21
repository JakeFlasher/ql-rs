//! Remaining copulas, special functions & probability distributions (incomplete gamma/beta,
//! central & non-central $\chi^2$, Poisson, Binomial, modified Bessel $I_\nu$ / $K_\nu$),
//! online Welford/Pébay `IncrementalStatistics`, and FFT `autocovariances` / `autocorrelations`
//! matching QuantLib `ql/math/{copulas,distributions,statistics,autocovariance.hpp}`.

use crate::sample_moments::magnitude_unit;
use crate::scaled_math::{Dd, dd_add_f64, dd_mul_f64};
use crate::solvers::{MathError, brent_solve};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};

// ============================================================================
// 1. Copulas (`Real`-generic CDFs matching `ql/math/copulas`)
// ============================================================================

#[inline]
fn check_unit_prob<T: Real>(u: T, v: T) -> Result<(), MathError> {
    if !u.all_lanes_finite() || !v.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if u.val() < 0.0 || u.val() > 1.0 || v.val() < 0.0 || v.val() > 1.0 {
        return Err(MathError::NotBracketed);
    }
    Ok(())
}

#[inline]
fn clamp_prob_closed<T: Real>(x: T) -> Option<T> {
    if !x.all_lanes_finite() {
        return None;
    }
    Some(x.max_val(T::zero()).min_val(T::one()))
}

#[inline]
fn check_param_range<T: Real>(theta: T, lo: f64, hi: f64) -> Result<(), MathError> {
    if !theta.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if theta.val() < lo || theta.val() > hi {
        return Err(MathError::NotBracketed);
    }
    Ok(())
}

#[inline]
fn eval_copula_checked<T: Real, F: FnOnce(T, T) -> T>(
    u: T,
    v: T,
    param_check: Result<(), MathError>,
    eval: F,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        check_unit_prob(u, v)?;
        param_check?;
        let out = eval(u, v);
        if !out.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        Ok(out)
    })
}

#[inline]
fn eval_copula_clamped<T: Real, F: FnOnce(T, T) -> T>(
    u: T,
    v: T,
    param_check: Result<(), MathError>,
    eval: F,
) -> T {
    if param_check.is_err() {
        return T::from_f64(f64::NAN);
    }
    let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
        return T::from_f64(f64::NAN);
    };
    eval(u, v)
}

/// Product / independence copula $C(u, v) = u v$ (`QuantLib::IndependentCopula`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IndependentCopula;

impl IndependentCopula {
    pub fn cdf<T: Real>(&self, u: T, v: T) -> T {
        eval_copula_clamped(u, v, Ok(()), |u, v| u * v)
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        eval_copula_checked(u, v, Ok(()), |u, v| u * v)
    }
}

/// Fréchet–Hoeffding lower bound (countermonotonic) copula $C(u, v) = \max(u + v - 1, 0)$
/// (`QuantLib::MinCopula`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MinCopula;

impl MinCopula {
    pub fn cdf<T: Real>(&self, u: T, v: T) -> T {
        eval_copula_clamped(u, v, Ok(()), |u, v| (u + v - T::one()).max_val(T::zero()))
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        eval_copula_checked(u, v, Ok(()), |u, v| (u + v - T::one()).max_val(T::zero()))
    }
}

/// Fréchet–Hoeffding upper bound (comonotonic) copula $C(u, v) = \min(u, v)$
/// (`QuantLib::MaxCopula`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MaxCopula;

impl MaxCopula {
    pub fn cdf<T: Real>(&self, u: T, v: T) -> T {
        eval_copula_clamped(u, v, Ok(()), |u, v| u.min_val(v))
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        eval_copula_checked(u, v, Ok(()), |u, v| u.min_val(v))
    }
}

mod plackett;

/// Bivariate copula with constant quadrant odds ratio `theta`.
/// Zero is the countermonotone limit and one gives independent marginals.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PlackettCopula<T: Real> {
    pub theta: T,
}

/// Ali–Mikhail–Haq Archimedean copula with parameter $\theta \in [-1, 1]$
/// (`QuantLib::AliMikhailHaqCopula`): $C(u, v) = \frac{u v}{1 - \theta (1 - u)(1 - v)}$.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AliMikhailHaqCopula<T: Real> {
    pub theta: T,
}

impl<T: Real> AliMikhailHaqCopula<T> {
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        let ok = check_param_range(self.theta, -1.0, 1.0);
        eval_copula_checked(u, v, ok, |u, v| self.eval_unchecked(u, v))
    }

    pub fn cdf(&self, u: T, v: T) -> T {
        let ok = check_param_range(self.theta, -1.0, 1.0);
        eval_copula_clamped(u, v, ok, |u, v| self.eval_unchecked(u, v))
    }

    fn eval_unchecked(&self, u: T, v: T) -> T {
        let denom = if self.theta.val() >= 0.0 {
            (T::one() - self.theta) + self.theta * (u + v - u * v)
        } else {
            T::one() - self.theta * (T::one() - u) * (T::one() - v)
        };
        if denom.val() <= 0.0 {
            T::zero()
        } else {
            (u * v) / denom
        }
    }
}

mod galambos;

/// Galambos negative-logistic copula (`QuantLib::GalambosCopula`). Zero
/// gives independence; complete dependence is the limit as θ tends to infinity.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GalambosCopula<T: Real> {
    pub theta: T,
}

mod husler_reiss;

/// Hüsler–Reiss extreme-value copula with parameter $\theta \ge 0$ (`QuantLib::HuslerReissCopula`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HuslerReissCopula<T: Real> {
    pub theta: T,
}

mod marshall_olkin;
pub use marshall_olkin::{
    MarshallOlkinAtom, MarshallOlkinBranch, MarshallOlkinDraw, MarshallOlkinQuantile,
};

/// Bivariate fatal-shock copula with common/marginal hazard fractions `a1,a2 ∈ [0,1]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MarshallOlkinCopula<T: Real> {
    pub a1: T,
    pub a2: T,
}

// ============================================================================
// 2. Special Functions & Probability Distributions
// ============================================================================

/// Natural logarithm of $|\Gamma(z)|$, delegating to `libm::lgamma`.
#[inline]
pub fn lgamma_f64(z: f64) -> f64 {
    libm::lgamma(z)
}

/// Exact Stirling remainder $\delta(a) = \ln\Gamma(a + 1) - (a + 1/2)\ln a + a - \frac{1}{2}\ln(2\pi)$
/// for $a \ge 10$.
#[inline]
fn stirling_error(a: f64) -> f64 {
    let inv_a = 1.0 / a;
    let inv_a2 = inv_a * inv_a;
    inv_a
        * (1.0 / 12.0
            + inv_a2
                * (-1.0 / 360.0
                    + inv_a2
                        * (1.0 / 1260.0
                            + inv_a2
                                * (-1.0 / 1680.0
                                    + inv_a2 * (1.0 / 1188.0 - inv_a2 * (691.0 / 360_360.0))))))
}

/// Loader's deviance $bd_0(a, x) = x - a - a \ln(x / a) \ge 0$, evaluated without
/// catastrophic cancellation near $x = a$.
#[inline]
fn loader_bd0(a: f64, x: f64) -> f64 {
    if (x - a).abs() <= 0.25 * a {
        let u = (x - a) / a;
        // u - ln(1 + u) = sum_{k=2}^24 (-1)^k u^k / k
        let mut p = 1.0 / 24.0;
        for k in (2..24).rev() {
            let coeff = if k % 2 == 0 { 1.0 } else { -1.0 } / k as f64;
            p = coeff + u * p;
        }
        a * u * u * p
    } else {
        x - a - a * (x / a).ln()
    }
}

// D(a, x) = exp(log_prefactor) / divisor. Keeping the exponent separate
// lets Bessel series combine two individually unrepresentable factors.
#[inline]
fn gamma_edge_parts(a: f64, x: f64) -> (f64, f64) {
    if a == 0.0 {
        (-x, 1.0)
    } else if a < 10.0 {
        (-x + a * x.ln() - libm::lgamma(a + 1.0), 1.0)
    } else {
        (-loader_bd0(a, x) - stirling_error(a), gamma_normalizer(a))
    }
}

fn gamma_normalizer(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    if a > f64::MAX / tau {
        tau.sqrt() * a.sqrt()
    } else {
        (tau * a).sqrt()
    }
}

#[inline]
fn gamma_edge_d(a: f64, x: f64) -> f64 {
    let (log, divisor) = gamma_edge_parts(a, x);
    log.exp() / divisor
}

// The CDF can underflow long before its derivatives. Evaluate the density
// directly, then use the previous shape near zero to avoid dividing by x.
fn gamma_density(a: f64, x: f64) -> f64 {
    if a >= 1.0 {
        gamma_edge_d(a - 1.0, x)
    } else {
        ((a - 1.0) * x.ln() - x - libm::lgamma(a)).exp()
    }
}

fn gamma_density_and_dx(a: f64, x: f64) -> (f64, f64) {
    let density = gamma_density(a, x);
    let slope = if a == 1.0 {
        -density
    } else if x < 0.5 * (a - 1.0) {
        gamma_density(a - 1.0, x) - density
    } else {
        density * ((a - 1.0 - x) / x)
    };
    (density, slope)
}

/// Digamma $\psi(a) = \frac{d}{da}\ln\Gamma(a)$ for $a > 0$.
fn digamma_pos(mut a: f64) -> f64 {
    let mut acc = 0.0;
    while a < 8.0 {
        acc -= 1.0 / a;
        a += 1.0;
    }
    let inv = 1.0 / a;
    let inv2 = inv * inv;
    acc + a.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))))
}

/// Compute both regularized lower $P(a, x)$ and upper $Q(a, x)$ incomplete gamma functions
/// in `f64` to $< 10^{-13}$ relative error across small and large shapes ($a$ up to $10^7+$).
pub fn try_incomplete_gamma_pq_f64(a: f64, x: f64) -> Result<(f64, f64), MathError> {
    if !a.is_finite() || a <= 0.0 || x.is_nan() || x < 0.0 {
        return Err(MathError::NotBracketed);
    }
    if x == 0.0 {
        return Ok((0.0, 1.0));
    }
    if x == f64::INFINITY {
        return Ok((1.0, 0.0));
    }

    // Use Temme's expansion where |mu| <= 1/64. A fixed number of standard
    // deviations leaves the lower-tail series arbitrarily slow as a grows.
    if a > 1.0e5 && (x - a).abs() <= a / 64.0 {
        let mu = (x - a) / a;
        // 0.5 * eta^2 = bd0(a, x) / a = mu - ln(1 + mu) = mu^2 * sum_{k=0} (-mu)^k / (k + 2)
        let mut s = 1.0 / 26.0;
        for k in (0..24).rev() {
            let c = if k % 2 == 0 { 1.0 } else { -1.0 } / (k + 2) as f64;
            s = c + mu * s;
        }
        let eta = mu * (2.0 * s).sqrt();
        // Smooth Taylor series for c0(eta) = 1/mu - 1/eta and c1(eta) around eta = 0.
        let c0 = if eta.abs() > 1e-3 {
            1.0 / mu - 1.0 / eta
        } else {
            // c0(eta) = -1/3 + eta/12 - 2*eta^2/135 + eta^3/864 + eta^4/2835 + ...
            -1.0 / 3.0
                + eta * (1.0 / 12.0 + eta * (-2.0 / 135.0 + eta * (1.0 / 864.0 + eta / 2835.0)))
        };
        let c1 = if eta.abs() > 1e-2 {
            1.0 / (eta * eta * eta) - (1.0 + mu) / (mu * mu * mu) - 1.0 / (12.0 * mu)
        } else {
            -1.0 / 540.0 + eta * (-1.0 / 288.0 + eta * (1.0 / 378.0 - 77.0 * eta / 77_760.0))
        };
        let z = eta * (0.5 * a).sqrt();
        let erfc_part = 0.5 * libm::erfc(z);
        let corr = (-0.5 * a * eta * eta).exp() / gamma_normalizer(a) * (c0 + c1 / a);
        let q = (erfc_part + corr).clamp(0.0, 1.0);
        let p = ((0.5 * libm::erfc(-z)) - corr).clamp(0.0, 1.0);
        return Ok((p, q));
    }

    let d_edge = gamma_edge_d(a, x);
    if d_edge == 0.0 {
        return if x < a {
            Ok((0.0, 1.0))
        } else {
            Ok((1.0, 0.0))
        };
    }

    const MAX_ITER: usize = 200_000;
    const EPS: f64 = 1e-15;

    if x < a + 1.0 {
        // Kahan-compensated positive-term power series: P(a, x) = D(a, x) * (1 + sum_{n=1} x^n / prod(a+j)).
        let mut ap = a;
        let mut del = 1.0;
        let mut sum = 1.0;
        let mut comp = 0.0;
        for _ in 1..=MAX_ITER {
            ap += 1.0;
            del *= x / ap;
            let y = del - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
            if del.abs() <= sum.abs() * EPS {
                let p = (d_edge * sum).clamp(0.0, 1.0);
                return Ok((p, 1.0 - p));
            }
        }
        Err(MathError::MaxIterations)
    } else {
        // Modified Lentz continued fraction: Q(a, x) = (a / x) * D(a, x) * x * CF = a * D(a, x) * CF.
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b.max(tiny);
        let mut h = d;
        for i in 1..=MAX_ITER {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= EPS {
                let q = (a * d_edge * h).clamp(0.0, 1.0);
                return Ok((1.0 - q, q));
            }
        }
        Err(MathError::MaxIterations)
    }
}

fn lift_partials<T: Real, const N: usize>(
    inputs: [T; N],
    value: f64,
    grad: [f64; N],
    hess: [[f64; N]; N],
) -> T {
    let term = Jet2Term {
        grad: grad.map(ScaledJetCoeff::from_f64),
        hess: hess.map(|row| row.map(ScaledJetCoeff::from_f64)),
    };
    T::lift_jet2(&inputs, value, &term)
}

fn lift_unary<T: Real>(x: T, value: f64, first: f64, second: f64) -> T {
    lift_partials([x], value, [first], [[second]])
}

fn lift_incomplete_gamma<T: Real>(a: T, x: T, upper: bool) -> Result<T, MathError> {
    if !a.all_lanes_finite() || !x.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    let av = a.val();
    let xv = x.val();
    let (p, q) = try_incomplete_gamma_pq_f64(av, xv)?;
    let val = if upper { q } else { p };
    if !a.has_nonzero_derivative_lanes() && !x.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(val));
    }
    let sgn = if upper { -1.0 } else { 1.0 };
    if xv == 0.0 {
        return Ok(if (av - 1.0).abs() <= 1e-15 {
            lift_unary(x, val, sgn, -sgn)
        } else if (av - 2.0).abs() <= 1e-15 {
            lift_unary(x, val, 0.0, sgn)
        } else {
            T::from_f64(val)
        });
    }
    let (density, slope) = gamma_density_and_dx(av, xv);
    let (dp_dx, d2p_dx2) = (sgn * density, sgn * slope);

    if !a.has_nonzero_derivative_lanes() {
        return Ok(lift_unary(x, val, dp_dx, d2p_dx2));
    }
    let (dp_da, d2p_da2, d2p_dadx) = {
        let h = 1e-5 * av.max(1e-3);
        let a_m = (av - h).max(0.5 * av);
        let a_p = av + (av - a_m);
        let step = 0.5 * (a_p - a_m);
        let (pm, qm) = try_incomplete_gamma_pq_f64(a_m, xv)?;
        let (pp, qp) = try_incomplete_gamma_pq_f64(a_p, xv)?;
        let vm = if upper { qm } else { pm };
        let vp = if upper { qp } else { pp };
        let da = (vp - vm) / (2.0 * step);
        let d2a = (vp - 2.0 * val + vm) / (step * step);
        let dadx = dp_dx * (xv.ln() - digamma_pos(av));
        (da, d2a, dadx)
    };
    Ok(lift_partials(
        [a, x],
        val,
        [dp_da, dp_dx],
        [[d2p_da2, d2p_dadx], [d2p_dadx, d2p_dx2]],
    ))
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\,dt$
/// (`QuantLib::CumulativeGammaDistribution` / `incompleteGammaFunction`).
pub fn incomplete_gamma_p<T: Real>(a: T, x: T) -> T {
    if !a.all_lanes_finite() || a.val() <= 0.0 || x.val().is_nan() {
        return T::from_f64(f64::NAN);
    }
    if x.val() == f64::INFINITY && !x.has_nonzero_derivative_lanes() {
        return T::one();
    }
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if x.val() < 0.0 {
        return T::zero();
    }
    lift_incomplete_gamma(a, x, false).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x) = \frac{1}{\Gamma(a)}\int_x^\infty t^{a-1}e^{-t}\,dt$.
pub fn incomplete_gamma_q<T: Real>(a: T, x: T) -> T {
    if !a.all_lanes_finite() || a.val() <= 0.0 || x.val().is_nan() {
        return T::from_f64(f64::NAN);
    }
    if x.val() == f64::INFINITY && !x.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if x.val() < 0.0 {
        return T::one();
    }
    lift_incomplete_gamma(a, x, true).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Central chi-square cumulative distribution function $F_{\chi^2_\nu}(x) = P(\nu/2, x/2)$
/// (`QuantLib::CumulativeChiSquareDistribution`).
pub fn chi_square_cdf<T: Real>(x: T, df: T) -> T {
    if !df.all_lanes_finite() || df.val() <= 0.0 || x.val().is_nan() {
        return T::from_f64(f64::NAN);
    }
    if x.val() == f64::INFINITY && !x.has_nonzero_derivative_lanes() {
        return T::one();
    }
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if x.val() < 0.0 {
        return T::zero();
    }
    incomplete_gamma_p(df * 0.5, x * 0.5)
}

fn try_inv_chi_square_cdf_f64(p: f64, df: f64) -> Result<f64, MathError> {
    if !p.is_finite() || !df.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !(0.0..1.0).contains(&p) || df <= 0.0 {
        return Err(MathError::NotBracketed);
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if df == 2.0 {
        return Ok(-2.0 * (-p).ln_1p());
    }
    let a = 0.5 * df;
    // Initial guess: small-x power asymptotic in deep lower tail, Wilson-Hilferty otherwise.
    let z = crate::distributions::inv_norm_cdf_f64(p);
    let wh_term = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    let mut x = if wh_term > 0.1 {
        df * wh_term * wh_term * wh_term
    } else {
        let log_y = (p.ln() + libm::lgamma(a + 1.0)) / a;
        if log_y < f64::MIN_POSITIVE.ln() {
            // The higher-order correction is negligible. Round only after scaling.
            return Ok((log_y + std::f64::consts::LN_2).exp());
        }
        2.0 * log_y.exp()
    };

    // Safeguarded bracketed Halley / log-bisection steps on P(a, x/2) - p = 0.
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let p_scale = p.min(1.0 - p);
    for _ in 0..64 {
        if !x.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let y = 0.5 * x;
        let (pv, qv) = try_incomplete_gamma_pq_f64(a, y)?;
        let err = if p <= 0.5 { pv - p } else { (1.0 - p) - qv };
        if err.abs() <= 4.0 * f64::EPSILON * p_scale {
            return Ok(x);
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if hi - lo <= 8.0 * f64::EPSILON * x || lo.next_up() >= hi {
            return Ok(x);
        }

        // Far out in a tail, a local step can jump many orders of magnitude
        // or barely move. Tighten the bracket until the tail scales agree.
        let pdf = 0.5 * gamma_density(a, y);
        if err.abs() <= 0.5 * p_scale && pdf > 0.0 && pdf.is_finite() {
            let step_n = err / pdf;
            let ratio = (a - 1.0) / x - 0.5;
            let denom_h = (1.0 - 0.5 * step_n * ratio).clamp(0.25, 4.0);
            let cand = x - step_n / denom_h;
            if cand == x {
                return Ok(x);
            }
            if cand > lo && cand < hi {
                x = cand;
                continue;
            }
        }
        x = if hi.is_infinite() {
            2.0 * x
        } else if lo > 0.0 && hi > 4.0 * lo {
            lo.sqrt() * hi.sqrt()
        } else {
            lo.midpoint(hi)
        };
    }
    Err(MathError::MaxIterations)
}

/// Inverse central chi-square quantile with analytic probability and finite-difference shape sensitivities.
pub fn inv_chi_square_cdf<T: Real>(p: T, df: T) -> T {
    if !p.all_lanes_finite() || !df.all_lanes_finite() || df.val() <= 0.0 {
        return T::from_f64(f64::NAN);
    }
    if p.val() == 0.0 {
        return T::zero();
    }
    if p.val() == 1.0 {
        return T::from_f64(f64::INFINITY);
    }
    if p.val() < 0.0 || p.val() > 1.0 {
        return T::from_f64(f64::NAN);
    }
    // At one degree of freedom x = (π/2) p² + O(p⁴). Keep the jet even
    // when the quantile rounds to zero and the density cannot be formed.
    if df.val() == 1.0 && !df.has_nonzero_derivative_lanes() && p.val() < f64::MIN_POSITIVE.sqrt() {
        return p * (p * std::f64::consts::FRAC_PI_2);
    }
    let Ok(x_star) = try_inv_chi_square_cdf_f64(p.val(), df.val()) else {
        return T::from_f64(f64::NAN);
    };
    if !df.has_nonzero_derivative_lanes() && !p.has_nonzero_derivative_lanes() {
        return T::from_f64(x_star);
    }
    let a = 0.5 * df.val();
    let y = 0.5 * x_star;
    let pdf = 0.5 * gamma_density(a, y);
    if pdf <= 0.0 || !pdf.is_finite() {
        return T::from_f64(x_star);
    }
    let dx_dp = 1.0 / pdf;
    let log_density_change = |dx| (a - 1.0) * dx / x_star - 0.5 * dx;
    let d2x_dp2 = -log_density_change(dx_dp) * dx_dp;

    if !df.has_nonzero_derivative_lanes() {
        return lift_unary(p, x_star, dx_dp, d2x_dp2);
    }
    let (dx_ddf, d2x_ddf2, d2x_dpddf) = {
        let h = 1e-5 * df.val().max(1e-3);
        let dm = (df.val() - h).max(0.5 * df.val());
        let dp_v = df.val() + (df.val() - dm);
        let step = 0.5 * (dp_v - dm);
        let xm = try_inv_chi_square_cdf_f64(p.val(), dm).unwrap_or(x_star);
        let xp = try_inv_chi_square_cdf_f64(p.val(), dp_v).unwrap_or(x_star);
        let d1 = (xp - xm) / (2.0 * step);
        let d2 = (xp - 2.0 * x_star + xm) / (step * step);
        // d/d(df) (dx/dp) = d/d(df) (1 / f(x(p, df), df)) = -(f_x x_df + f_df) / f^2
        let f_df_over_f = 0.5 * (y.ln() - digamma_pos(a));
        let dp_ddf = -dx_dp * (log_density_change(d1) + f_df_over_f);
        (d1, d2, dp_ddf)
    };
    lift_partials(
        [p, df],
        x_star,
        [dx_dp, dx_ddf],
        [[d2x_dp2, d2x_dpddf], [d2x_dpddf, d2x_ddf2]],
    )
}

/// Non-central chi-square density and its x derivative via the Poisson–Gamma mixture.
fn noncentral_chi_square_pdf_and_dx_f64(x: f64, df: f64, ncp: f64) -> (f64, f64) {
    if x <= 0.0 || !x.is_finite() || df <= 0.0 || ncp < 0.0 {
        return (0.0, 0.0);
    }
    let y = 0.5 * x;
    let a = 0.5 * df;
    let eval_term = |k: usize| {
        let (density, slope) = gamma_density_and_dx(a + k as f64, y);
        (0.5 * density, 0.25 * slope)
    };
    if ncp == 0.0 {
        return eval_term(0);
    }
    let lam = 0.5 * ncp;
    let k0_f = lam.floor();
    let k0 = k0_f as usize;
    let w0 = gamma_edge_d(k0_f, lam);

    let (g0, dg0) = eval_term(k0);
    let mut pdf = w0 * g0;
    let mut dpdf = w0 * dg0;

    // Forward sum k = k0 + 1, k0 + 2, ...
    let mut wk = w0;
    let max_span = (20.0 * lam.sqrt() + 200.0) as usize;
    for step in 1..=max_span {
        let k = k0 + step;
        wk *= lam / k as f64;
        if wk == 0.0 {
            break;
        }
        let (gk, dgk) = eval_term(k);
        pdf += wk * gk;
        dpdf += wk * dgk;
        if step > 8 && wk * gk <= 1e-16 * pdf && k as f64 > y - a {
            break;
        }
    }

    // Backward sum k = k0 - 1, ..., 0
    let mut wk_b = w0;
    for step in 1..=k0.min(max_span) {
        let k_prev = k0 - step + 1;
        let k = k0 - step;
        wk_b *= k_prev as f64 / lam;
        if wk_b == 0.0 {
            break;
        }
        let (gk, dgk) = eval_term(k);
        pdf += wk_b * gk;
        dpdf += wk_b * dgk;
        if step > 8 && wk_b * gk <= 1e-16 * pdf && (k as f64) < y - a {
            break;
        }
    }

    (pdf, dpdf)
}

// Keep the full 24-sigma Poisson window within two million terms per side.
const SANKARAN_THRESHOLD: f64 = 1.0e10;

/// Non-central chi-square CDF via mode-centered two-sided Poisson–Gamma summation.
/// Above a noncentrality of 1e10, use the Sankaran approximation.
pub fn try_noncentral_chi_square_cdf_f64(x: f64, df: f64, ncp: f64) -> Result<f64, MathError> {
    if !x.is_finite() || !df.is_finite() || !ncp.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if df <= 0.0 || ncp < 0.0 {
        return Err(MathError::NotBracketed);
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let y = 0.5 * x;
    let a = 0.5 * df;
    if ncp == 0.0 {
        return Ok(try_incomplete_gamma_pq_f64(a, y)?.0);
    }
    if ncp > SANKARAN_THRESHOLD {
        return Ok(noncentral_chi_square_sankaran_cdf(x, df, ncp));
    }

    // Chernoff upper-tail bound (matching QuantLib `chisquaredistribution.cpp` lines 92-100):
    // When x >> df + ncp, avoid unnecessary work when complementary probability < 1e-16.
    if x > df + ncp {
        let w = (df + (df * df + 4.0 * x * ncp).sqrt()) / (2.0 * x);
        if w > 0.0 {
            let log_bound = -0.5 * (1.0 - w) * x - 0.5 * df * w.ln() + 0.5 * ncp * (1.0 - w) / w;
            if log_bound < -37.0 {
                return Ok(1.0);
            }
        }
    }

    let lam = 0.5 * ncp;
    let k0_f = lam.floor();
    let k0 = k0_f as usize;
    let w0 = gamma_edge_d(k0_f, lam);

    // Choose complementary Q-summation when y >= a + k0 so probabilities near 1 retain full digits
    // and forward recurrence Q_{k+1} = Q_k + G_k is purely additive!
    let use_upper_q = y >= a + k0_f;
    let (p0, q0) = try_incomplete_gamma_pq_f64(a + k0_f, y)?;
    let g0 = gamma_edge_d(a + k0_f, y);

    let max_steps = (24.0 * lam.sqrt() + 500.0) as usize;
    let mut sum = w0 * if use_upper_q { q0 } else { p0 };
    let mut w_sum = w0;

    // 1. Forward summation: k = k0 + 1, k0 + 2, ...
    {
        let mut wk = w0;
        let mut pk = p0;
        let mut qk = q0;
        let mut gk = g0;
        for step in 1..=max_steps {
            let k = k0 + step;
            let ak_prev = a + (k - 1) as f64;
            wk *= lam / k as f64;
            if wk == 0.0 {
                break;
            }
            w_sum += wk;
            if use_upper_q {
                // Purely additive: Q(ak_prev + 1, y) = Q(ak_prev, y) + D(ak_prev, y)!
                if gk == 0.0 && qk < 0.999_999_999_999_999 {
                    let (_, q_fresh) = try_incomplete_gamma_pq_f64(ak_prev + 1.0, y)?;
                    qk = q_fresh;
                    gk = gamma_edge_d(ak_prev + 1.0, y);
                } else {
                    qk = (qk + gk).min(1.0);
                    gk *= y / (ak_prev + 1.0);
                }
                let term = wk * qk;
                sum += term;
                if step > 10 && wk <= 1e-16 * w0 && term <= 1e-16 * sum.max(1e-300) {
                    break;
                }
            } else {
                // P(ak_prev + 1, y) = P(ak_prev, y) - D(ak_prev, y); refresh if subtraction halves P.
                if gk == 0.0 || gk > 0.5 * pk {
                    let (p_fresh, _) = try_incomplete_gamma_pq_f64(ak_prev + 1.0, y)?;
                    pk = p_fresh;
                    gk = gamma_edge_d(ak_prev + 1.0, y);
                } else {
                    pk = (pk - gk).max(0.0);
                    gk *= y / (ak_prev + 1.0);
                }
                let term = wk * pk;
                sum += term;
                if step > 10 && wk <= 1e-16 * w0 && term <= 1e-16 * sum.max(1e-300) {
                    break;
                }
            }
        }
    }

    // 2. Backward summation: k = k0 - 1, k0 - 2, ..., 0
    if k0 > 0 {
        let mut wk = w0;
        let mut pk = p0;
        let mut qk = q0;
        let mut gk = g0;
        for step in 1..=k0.min(max_steps) {
            let k_curr = k0 - step + 1;
            let k = k0 - step;
            let ak = a + k as f64;
            wk *= k_curr as f64 / lam;
            if wk == 0.0 {
                break;
            }
            w_sum += wk;
            // G_{k} = G_{k+1} * (ak + 1) / y
            let gk_prev = if gk > 0.0 && gk < 1e290 {
                gk * (ak + 1.0) / y
            } else {
                gamma_edge_d(ak, y)
            };
            gk = gk_prev;

            if !use_upper_q {
                // Purely additive: P(ak, y) = P(ak + 1, y) + D(ak, y)!
                if gk == 0.0 && pk < 0.999_999_999_999_999 {
                    let (p_fresh, _) = try_incomplete_gamma_pq_f64(ak, y)?;
                    pk = p_fresh;
                    gk = gamma_edge_d(ak, y);
                } else {
                    pk = (pk + gk).min(1.0);
                }
                let term = wk * pk;
                sum += term;
                if step > 10 && wk <= 1e-16 * w0 && term <= 1e-16 * sum.max(1e-300) {
                    break;
                }
            } else {
                // Q(ak, y) = Q(ak + 1, y) - D(ak, y); refresh if subtraction halves Q.
                if gk == 0.0 || gk > 0.5 * qk {
                    let (_, q_fresh) = try_incomplete_gamma_pq_f64(ak, y)?;
                    qk = q_fresh;
                    gk = gamma_edge_d(ak, y);
                } else {
                    qk = (qk - gk).max(0.0);
                }
                let term = wk * qk;
                sum += term;
                if step > 10 && wk <= 1e-16 * w0 && term <= 1e-16 * sum.max(1e-300) {
                    break;
                }
            }
        }
    }

    // Normalize by w_sum (which equals 1 up to 1-2 ULPs) so upper/lower tail remains in [0, 1].
    let norm_sum = (sum / w_sum.max(1.0 - 1e-14)).clamp(0.0, 1.0);
    Ok(if use_upper_q {
        1.0 - norm_sum
    } else {
        norm_sum
    })
}

/// Non-central chi-square CDF with AD sensitivities. The Poisson mixture uses
/// finite differences for degrees of freedom. Above 1e10, differentiate Sankaran directly.
pub fn noncentral_chi_square_cdf<T: Real>(x: T, df: T, ncp: T) -> T {
    if !x.all_lanes_finite()
        || !df.all_lanes_finite()
        || !ncp.all_lanes_finite()
        || df.val() <= 0.0
        || ncp.val() < 0.0
    {
        return T::from_f64(f64::NAN);
    }
    if x.val() <= 0.0 {
        return T::zero();
    }
    let xv = x.val();
    let dfv = df.val();
    let ncpv = ncp.val();
    if ncpv > SANKARAN_THRESHOLD {
        return noncentral_chi_square_sankaran_cdf(x, df, ncp);
    }
    let Ok(val) = try_noncentral_chi_square_cdf_f64(xv, dfv, ncpv) else {
        return T::from_f64(f64::NAN);
    };

    // Exact analytical 1st and 2nd partials wrt (x, ncp):
    // F_x = f(x; df, ncp)
    // F_ncp = -f(x; df + 2, ncp)
    // F_xx = f_x(x; df, ncp)
    // F_x_ncp = 0.5 * (f(x; df + 2, ncp) - f(x; df, ncp))
    // F_ncp_ncp = 0.5 * (f(x; df + 2, ncp) - f(x; df + 4, ncp))
    let need_ad = x.has_nonzero_derivative_lanes()
        || df.has_nonzero_derivative_lanes()
        || ncp.has_nonzero_derivative_lanes();
    if !need_ad {
        return T::from_f64(val);
    }

    let (fx, fxx) = noncentral_chi_square_pdf_and_dx_f64(xv, dfv, ncpv);
    if !df.has_nonzero_derivative_lanes() && !ncp.has_nonzero_derivative_lanes() {
        return lift_unary(x, val, fx, fxx);
    }
    let (f2, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dfv + 2.0, ncpv);
    let (f4, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dfv + 4.0, ncpv);

    let fncp = -f2;
    let fx_ncp = 0.5 * (f2 - fx);
    let fncp_ncp = 0.5 * (f2 - f4);

    let (fdf, fdf_df, fx_df, fdf_ncp) = if df.has_nonzero_derivative_lanes() {
        let h = 1e-5 * dfv.max(1e-3);
        let dm = (dfv - h).max(0.5 * dfv);
        let dp = dfv + (dfv - dm);
        let step = 0.5 * (dp - dm);
        let vm = try_noncentral_chi_square_cdf_f64(xv, dm, ncpv).unwrap_or(val);
        let vp = try_noncentral_chi_square_cdf_f64(xv, dp, ncpv).unwrap_or(val);
        let d1 = (vp - vm) / (2.0 * step);

        let h2 = 2e-4 * dfv.max(0.05);
        let dm2 = (dfv - h2).max(0.5 * dfv);
        let dp2 = dfv + (dfv - dm2);
        let step2 = 0.5 * (dp2 - dm2);
        let vm2 = try_noncentral_chi_square_cdf_f64(xv, dm2, ncpv).unwrap_or(val);
        let vp2 = try_noncentral_chi_square_cdf_f64(xv, dp2, ncpv).unwrap_or(val);
        let d2 = (vp2 - 2.0 * val + vm2) / (step2 * step2);
        let (f0_m, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dm, ncpv);
        let (f0_p, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dp, ncpv);
        let (f2_m, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dm + 2.0, ncpv);
        let (f2_p, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dp + 2.0, ncpv);
        let dx_df = (f0_p - f0_m) / (2.0 * step);
        let dncp_df = -(f2_p - f2_m) / (2.0 * step);
        (d1, d2, dx_df, dncp_df)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    lift_partials(
        [x, df, ncp],
        val,
        [fx, fdf, fncp],
        [
            [fxx, fx_df, fx_ncp],
            [fx_df, fdf_df, fdf_ncp],
            [fx_ncp, fdf_ncp, fncp_ncp],
        ],
    )
}

/// Sankaran (1963) 3-moment normal power approximation to the non-central chi-square CDF
/// (`QuantLib::NonCentralCumulativeChiSquareSankaranApprox`).
pub fn noncentral_chi_square_sankaran_cdf<T: Real>(x: T, df: T, ncp: T) -> T {
    if !x.all_lanes_finite()
        || !df.all_lanes_finite()
        || !ncp.all_lanes_finite()
        || df.val() <= 0.0
        || ncp.val() < 0.0
    {
        return T::from_f64(f64::NAN);
    }
    if x.val() <= 0.0 {
        return T::zero();
    }
    // Scale before squaring and subtract the larger term first near the mean.
    let scale = df.val().max(ncp.val()).max(1.0);
    let (major, minor) = if df.val() >= ncp.val() {
        (df, ncp)
    } else {
        (ncp, df)
    };
    let offset = (x - major) / scale - minor / scale;
    if scale > SANKARAN_THRESHOLD && offset.val().abs() > 128.0 / scale.sqrt() {
        return if offset.val() > 0.0 {
            T::one()
        } else {
            T::zero()
        };
    }
    let sum1 = df / scale + ncp / scale;
    let sum2 = sum1 + ncp / scale;
    let sum3 = sum2 + ncp / scale;
    let h = T::one() - (sum1 * sum3 * 2.0) / (sum2 * sum2 * 3.0);
    let p = sum2 / (sum1 * sum1) / scale;
    let m = (h - T::one()) * (T::one() - h * 3.0);
    let power = if offset.val().abs() < 0.5 * sum1.val() {
        (h * (offset / sum1).ln_1p()).exp_m1()
    } else {
        (x / scale / sum1).pow(h) - T::one()
    };
    let num = power - h * p * (h - T::one() - (T::from_f64(2.0) - h) * m * p * 0.5);
    let den = h * (p * 2.0).sqrt() * (T::one() + m * p * 0.5);
    (num / den).norm_cdf()
}

/// Inverse non-central chi-square CDF matching `QuantLib::InverseNonCentralCumulativeChiSquareDistribution`.
pub fn inv_noncentral_chi_square_cdf(
    p: f64,
    df: f64,
    ncp: f64,
    tol: f64,
    max_evals: usize,
) -> Result<f64, MathError> {
    if !p.is_finite() || !df.is_finite() || !ncp.is_finite() || !tol.is_finite() || tol <= 0.0 {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !(0.0..1.0).contains(&p) || df <= 0.0 || ncp < 0.0 {
        if p == 0.0 && df > 0.0 && ncp >= 0.0 {
            return Ok(0.0);
        }
        return Err(MathError::NotBracketed);
    }
    let mut upper = (df + ncp).max(1.0);
    let mut lo = 0.0;
    let mut rem = max_evals.max(32);
    while try_noncentral_chi_square_cdf_f64(upper, df, ncp)? < p && rem > 0 {
        lo = upper;
        upper *= 2.0;
        rem -= 1;
    }
    brent_solve(
        |y| {
            try_noncentral_chi_square_cdf_f64(y, df, ncp)
                .map(|c| c - p)
                .unwrap_or(f64::NAN)
        },
        lo,
        upper,
        tol,
        rem.max(64),
    )
}

#[inline]
fn log_factorial_u64(k: u64) -> f64 {
    if k <= 1 {
        0.0
    } else {
        libm::lgamma(k as f64 + 1.0)
    }
}

// D(k, λ) is the Poisson mass. Use its log derivatives near the mode
// and adjacent masses near zero, where division by λ would lose the jet.
fn poisson_mass_jet(k: u64, rate: f64) -> (f64, f64, f64) {
    let n = k as f64;
    let mass = gamma_edge_d(n, rate);
    if k == 0 {
        return (mass, -mass, mass);
    }
    if rate >= 0.5 * n {
        let score = (n - rate) / rate;
        return (mass, mass * score, mass * (score * score - n / rate / rate));
    }
    let prev = gamma_edge_d(n - 1.0, rate);
    let prev2 = if k == 1 {
        0.0
    } else {
        gamma_edge_d(n - 2.0, rate)
    };
    (mass, prev - mass, prev2 - 2.0 * prev + mass)
}

/// Poisson probability mass function $P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$
/// (`QuantLib::PoissonDistribution`), generic over `T: Real`.
pub fn poisson_pmf<T: Real>(k: u64, lambda: T) -> T {
    if !lambda.all_lanes_finite() || lambda.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    let (mass, first, second) = poisson_mass_jet(k, lambda.val());
    lift_unary(lambda, mass, first, second)
}

/// Poisson cumulative distribution function $P(X \le k) = Q(k + 1, \lambda)$
/// (`QuantLib::CumulativePoissonDistribution`), generic over `T: Real`.
pub fn poisson_cdf<T: Real>(k: u64, lambda: T) -> T {
    if !lambda.all_lanes_finite() || lambda.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    let Ok((_, cdf)) = try_incomplete_gamma_pq_f64(k as f64 + 1.0, lambda.val()) else {
        return T::from_f64(f64::NAN);
    };
    let (mass, first, _) = poisson_mass_jet(k, lambda.val());
    lift_unary(lambda, cdf, -mass, -first)
}

/// Regularized incomplete beta function $I_x(a, b)$ in `f64` matching `QuantLib::incompleteBetaFunction`.
pub fn try_incomplete_beta_f64(a: f64, b: f64, x: f64) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !x.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&x) {
        return Err(MathError::NotBracketed);
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let bt =
        (libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b) + a * x.ln() + b * (-x).ln_1p())
            .exp();

    let betacf = |aa_in: f64, bb_in: f64, xx: f64| -> Result<f64, MathError> {
        let tiny = 1e-300;
        let qab = aa_in + bb_in;
        let qap = aa_in + 1.0;
        let qam = aa_in - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * xx / qap;
        if d.abs() < tiny {
            d = tiny;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=10_000 {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let mut aa = mf * (bb_in - mf) * xx / ((qam + m2) * (aa_in + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            h *= d * c;
            aa = -(aa_in + mf) * (qab + mf) * xx / ((aa_in + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                return Ok(h);
            }
        }
        Err(MathError::MaxIterations)
    };

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(a, b, x)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(b, a, 1.0 - x)? / b).clamp(0.0, 1.0))
    }
}

/// Binomial probability mass function $P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}$
/// (`QuantLib::BinomialDistribution`), generic over `T: Real`.
pub fn binomial_pmf<T: Real>(k: u64, n: u64, p: T) -> T {
    if !p.all_lanes_finite() || p.val() < 0.0 || p.val() > 1.0 {
        return T::from_f64(f64::NAN);
    }
    if k > n {
        return T::zero();
    }
    if n == 0 {
        return T::one();
    }
    if n <= 32 {
        let mut comb = 1.0_f64;
        let kk = k.min(n - k);
        for j in 1..=kk {
            comb = comb * (n - kk + j) as f64 / j as f64;
        }
        let pk = if k == 0 { T::one() } else { p.powf(k as f64) };
        let qnk = if k == n {
            T::one()
        } else {
            (T::one() - p).powf((n - k) as f64)
        };
        return pk * qnk * comb;
    }
    if p.val() == 0.0 {
        let nf = n as f64;
        return match k {
            0 => (T::one() - p).powf(nf),
            1 => p * (T::one() - p).powf(nf - 1.0) * nf,
            2 => p * p * (T::one() - p).powf(nf - 2.0) * (0.5 * nf * (nf - 1.0)),
            _ => T::zero(),
        };
    }
    if p.val() == 1.0 {
        let nf = n as f64;
        let q = T::one() - p;
        return match n - k {
            0 => p.powf(nf),
            1 => q * p.powf(nf - 1.0) * nf,
            2 => q * q * p.powf(nf - 2.0) * (0.5 * nf * (nf - 1.0)),
            _ => T::zero(),
        };
    }
    let log_comb = log_factorial_u64(n) - log_factorial_u64(k) - log_factorial_u64(n - k);
    (T::from_f64(log_comb) + p.ln() * (k as f64) + (-p).ln_1p() * ((n - k) as f64)).exp()
}

/// Binomial cumulative distribution function $P(X \le k) = 1 - I_p(k + 1, n - k)$
/// (`QuantLib::CumulativeBinomialDistribution`), generic over `T: Real`.
pub fn binomial_cdf<T: Real>(k: u64, n: u64, p: T) -> T {
    if !p.all_lanes_finite() || p.val() < 0.0 || p.val() > 1.0 {
        return T::from_f64(f64::NAN);
    }
    if k >= n {
        return T::one();
    }
    if p.val() == 0.0 {
        return if n <= 32 || k <= 2 {
            let mut acc = T::zero();
            for j in 0..=k {
                acc += binomial_pmf(j, n, p);
            }
            acc
        } else {
            T::one()
        };
    }
    if p.val() == 1.0 {
        return if n <= 32 {
            let mut acc = T::zero();
            for j in 0..=k {
                acc += binomial_pmf(j, n, p);
            }
            acc
        } else if n - k <= 2 {
            let mut upper_tail = T::zero();
            for j in (k + 1)..=n {
                upper_tail += binomial_pmf(j, n, p);
            }
            T::one() - upper_tail
        } else {
            T::zero()
        };
    }

    let a = (k + 1) as f64;
    let b = (n - k) as f64;
    let pv = p.val();
    let val = if pv < (a + 1.0) / (a + b + 2.0) {
        let Ok(ib) = try_incomplete_beta_f64(a, b, pv) else {
            return T::from_f64(f64::NAN);
        };
        1.0 - ib
    } else {
        let Ok(cdf) = try_incomplete_beta_f64(b, a, 1.0 - pv) else {
            return T::from_f64(f64::NAN);
        };
        cdf
    };
    // Exact derivatives wrt p: d/dp [1 - I_p(a, b)] = -p^{a-1} (1 - p)^{b-1} / B(a, b)
    let log_deriv = libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b)
        + (a - 1.0) * pv.ln()
        + (b - 1.0) * (-pv).ln_1p();
    let d1 = -log_deriv.exp();
    let d2 = d1 * ((a - 1.0) / pv - (b - 1.0) / (1.0 - pv));

    lift_unary(p, val, d1, d2)
}

// ============================================================================
// 3. Modified Bessel Functions I_nu(x) & K_nu(x) (`ql/math/modifiedbessel.cpp`)
// ============================================================================

/// Even Taylor coefficients `c_{2m}` of `1 / Gamma(1 + mu)` for `gamma_2(mu)`.
const INV_GAMMA_EVEN_COEFFS: [f64; 13] = [
    1.0,
    -6.558_780_715_202_539e-1,
    1.665_386_113_822_914_8e-1,
    -9.621_971_527_876_973e-3,
    -1.165_167_591_859_065_2e-3,
    1.280_502_823_881_162e-4,
    -1.250_493_482_142_670_6e-6,
    -2.056_338_416_977_607e-7,
    5.002_007_644_469_223e-9,
    1.043_426_711_691_100_5e-10,
    -3.696_805_618_642_206e-12,
    -2.058_326_053_566_506_6e-14,
    1.226_778_628_238_260_8e-15,
];

/// Negated odd Taylor coefficients `-c_{2m+1}` of `1 / Gamma(1 + mu)` for `gamma_1(mu)`.
const INV_GAMMA_NEG_ODD_COEFFS: [f64; 13] = [
    -f64::from_bits(0x3fe2_788c_fc6f_b619),
    4.200_263_503_409_524e-2,
    4.219_773_455_554_433e-2,
    -7.218_943_246_663_1e-3,
    2.152_416_741_149_509_8e-4,
    2.013_485_478_078_824e-5,
    -1.133_027_231_981_696e-6,
    -6.116_095_104_481_416e-9,
    1.181_274_570_487_02e-9,
    -7.782_263_439_905_071e-12,
    -5.100_370_287_454_476e-13,
    5.348_122_539_423_018e-15,
    1.181_259_301_697_458_8e-16,
];

// Direct derivatives of x^(-k-1/2) avoid cancellation between adjacent
// orders of exp(-x) I_nu(x). Limit the leading correction to four to bound
// cancellation in the alternating sum.
fn bessel_i_hankel(nu: f64, x: f64) -> Option<(f64, f64, f64)> {
    if x < 25.0 || nu > 2.0 * std::f64::consts::SQRT_2 * x.sqrt() {
        return None;
    }
    let mut term = 1.0;
    let (mut value, mut first, mut second) = (1.0, -0.5, 0.75);
    for k in 1..40 {
        let k = k as f64;
        let odd = 2.0 * k - 1.0;
        term *= (odd * odd / x - 4.0 * (nu / x) * nu) / (8.0 * k);
        value += term;
        first -= (k + 0.5) * term;
        second += (k + 0.5) * (k + 1.5) * term;
        if term.abs() * (k + 1.5).powi(2) <= f64::EPSILON * value.abs() {
            break;
        }
    }
    let scale = 1.0 / (std::f64::consts::TAU.sqrt() * x.sqrt());
    Some((value * scale, first * scale / x, second * scale / x / x))
}

// Outside the fixed-order regime the positive series widens as sqrt(x).
// Use Debye's uniform expansion through 1/hypot(x, nu)^3 for x >= 4096.
fn bessel_i_uniform<T: Real>(nu: f64, x: T, weighted: bool) -> T {
    if nu / x.val() > 2.0 {
        return T::zero(); // Even the unscaled exponential is below exp(-2600).
    }
    let z = T::from_f64(nu) / x;
    let r = (T::one() + z * z).sqrt();
    let inv = T::one() / r / x;
    let t = z / r;
    let u = t * t;
    let p1 = (T::from_f64(3.) - u * 5.) / 24.;
    let p2 = ((u * 385. - 462.) * u + 81.) / 1152.;
    let p3 = (((u * -425425. + 765765.) * u - 369603.) * u + 30375.) / 414720.;
    let series = T::one() + inv * (p1 + inv * (p2 + inv * p3));
    // z / (1 + r) = (r - 1) / z, keeping the small scaled exponent.
    let q = z / (T::one() + r);
    let a = q - (z + z * q).ln_1p();
    let exponent = if weighted {
        a * nu
    } else {
        a.mul_add(T::from_f64(nu), x)
    };
    let log_scale = (x.ln() + r.ln() + std::f64::consts::TAU.ln()) * 0.5;
    (exponent - log_scale).exp() * series
}

fn bessel_i_f64_impl(mut nu: f64, x: f64, exp_weighted: bool) -> Result<f64, MathError> {
    if !nu.is_finite() || x.is_nan() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if x < 0.0 {
        return Err(MathError::NotBracketed);
    }
    if nu < 0.0 && nu == nu.floor() {
        nu = -nu;
    }
    if x == 0.0 {
        return if nu == 0.0 {
            Ok(1.0)
        } else if nu > 0.0 {
            Ok(0.0)
        } else {
            Ok(f64::INFINITY)
        };
    }

    if nu < 0.0 {
        // Reflection with argument reduction near negative integer orders.
        let order = -nu;
        let n = order.round();
        let sin = (std::f64::consts::PI * (order - n)).sin();
        let sin = if n % 2.0 == 0.0 { sin } else { -sin };
        let i = bessel_i_f64_impl(order, x, exp_weighted)?;
        let k = bessel_k_f64_impl(order, x, exp_weighted)?;
        return Ok(i + std::f64::consts::FRAC_2_PI * sin * k);
    }

    if let Some((scaled, _, _)) = bessel_i_hankel(nu, x) {
        return Ok(if exp_weighted {
            scaled
        } else if x > 700.0 {
            (x + scaled.ln()).exp()
        } else {
            x.exp() * scaled
        });
    }
    if x >= 4096.0 {
        return Ok(bessel_i_uniform(nu, x, exp_weighted));
    }

    // exp(-x) I_nu(x) = sum_k D(k,x/2) D(k+nu,x/2). Sum relative to
    // the largest positive term, then restore the requested scaling once.
    let half = 0.5 * x;
    if half == 0.0 {
        return Ok((nu * (x.ln() - std::f64::consts::LN_2) - libm::lgamma(1.0 + nu)).exp());
    }
    let mode = (0.5 * (x.hypot(nu) - nu)).floor();
    let log_mass = |k| {
        let (log, divisor) = gamma_edge_parts(k, half);
        log - divisor.ln()
    };
    let log_peak = log_mass(mode) + log_mass(mode + nu) + if exp_weighted { 0.0 } else { x };
    let (mut lower, mut upper, mut sum) = (1.0, 1.0, 1.0);
    for step in 1..=4096 {
        let lo = mode - step as f64 + 1.0;
        let hi = mode + step as f64;
        if lo > 0.0 {
            lower *= (lo / half) * ((lo + nu) / half);
        } else {
            lower = 0.0;
        }
        upper *= (half / hi) * (half / (hi + nu));
        sum += lower + upper;
        if lower + upper <= sum * f64::EPSILON {
            return Ok((log_peak + sum.ln()).exp());
        }
    }
    Err(MathError::MaxIterations)
}

/// Temme (1975) cancellation-free small-`x` evaluation of `K_{|nu|}(x)` (or
/// `e^{-x} K_{|nu|}(x)`) for `0 < x < 2` and any real order `anu = |nu| >= 0`.
fn bessel_k_temme_small_x(anu: f64, x: f64, exp_weighted: bool) -> f64 {
    // For x < 2 and |nu| > 250, e^{-2} K_{250}(2) > 10^{489} >> f64::MAX.
    if anu > 250.0 {
        return f64::INFINITY;
    }
    let n = (anu + 0.5).floor() as usize;
    let mu = anu - n as f64;
    let mu2 = mu * mu;

    let mut gamma2 = 0.0_f64;
    for &c in INV_GAMMA_EVEN_COEFFS.iter().rev() {
        gamma2 = gamma2 * mu2 + c;
    }
    let mut gamma1 = 0.0_f64;
    for &c in INV_GAMMA_NEG_ODD_COEFFS.iter().rev() {
        gamma1 = gamma1 * mu2 + c;
    }

    let y = std::f64::consts::LN_2 - x.ln();
    let sigma = mu * y;
    let pimu_over_sin = if mu.abs() < 1e-4 {
        let pm = std::f64::consts::PI * mu;
        let pm2 = pm * pm;
        1.0 + pm2 * (1.0 / 6.0 + pm2 * (7.0 / 360.0 + pm2 * (31.0 / 15120.0)))
    } else {
        (std::f64::consts::PI * mu) / (std::f64::consts::PI * mu).sin()
    };
    let sinhc = if sigma.abs() < 1e-4 {
        let s2 = sigma * sigma;
        1.0 + s2 * (1.0 / 6.0 + s2 * (1.0 / 120.0 + s2 * (1.0 / 5040.0)))
    } else {
        sigma.sinh() / sigma
    };

    let mut f = pimu_over_sin * (gamma1 * sigma.cosh() + gamma2 * y * sinhc);
    let mut p = 0.5 * sigma.exp() / (gamma2 - mu * gamma1);
    let mut q = 0.5 * (-sigma).exp() / (gamma2 + mu * gamma1);

    let mut sum_k0 = f;
    let mut sum_k1 = p;
    let mut coeff = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..=100_usize {
        let kf = k as f64;
        f = (kf * f + p + q) / (kf * kf - mu2);
        p /= kf - mu;
        q /= kf + mu;
        coeff *= half_x_sq / kf;
        let term0 = coeff * f;
        let term1 = coeff * (p - kf * f);
        sum_k0 += term0;
        sum_k1 += term1;
        if k >= 3
            && term0.abs() <= 0.5 * f64::EPSILON * sum_k0.abs()
            && term1.abs() <= 0.5 * f64::EPSILON * sum_k1.abs()
        {
            break;
        }
    }

    let weight = if exp_weighted { (-x).exp() } else { 1.0 };
    let mut km_prev = sum_k0 * weight;
    if n == 0 {
        return km_prev;
    }
    let mut km_curr = (2.0 * sum_k1 * weight) / x;
    for j in 1..n {
        let km_next = km_prev + (2.0 * (mu + j as f64) / x) * km_curr;
        km_prev = km_curr;
        km_curr = km_next;
        if !km_curr.is_finite() {
            return f64::INFINITY;
        }
    }
    km_curr
}

fn bessel_k_f64_impl(nu: f64, x: f64, exp_weighted: bool) -> Result<f64, MathError> {
    if !nu.is_finite() || x.is_nan() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if x <= 0.0 {
        if x == 0.0 {
            return Ok(f64::INFINITY);
        }
        return Err(MathError::NotBracketed);
    }

    let anu = nu.abs();
    if x >= 2.0 {
        // Temme (1975) hypergeometric continued fraction (`bessik`) + forward-stable upward recurrence:
        // computes e^{+x} K_{|nu|}(x) with zero subtractive cancellation for all x >= 2, nu in R.
        let n = (anu + 0.5).floor() as usize;
        let mu = anu - n as f64;
        let a1 = 0.25 - mu * mu;
        let mut b = 2.0 * (1.0 + x);
        let mut d = 1.0 / b;
        let mut delh = d;
        let mut h_unit = delh;
        let mut q1 = 0.0_f64;
        let mut q2 = 1.0_f64;
        let mut q = a1;
        let mut c = a1;
        let mut a = -a1;
        let mut s = 1.0 + q * delh;
        if a1.abs() > 0.0 {
            for i in 2..=1_000_usize {
                a -= 2.0 * (i - 1) as f64;
                c = -a * c / i as f64;
                let qnew = (q1 - b * q2) / a;
                q1 = q2;
                q2 = qnew;
                q += c * qnew;
                b += 2.0;
                d = 1.0 / (b + a * d);
                delh *= b * d - 1.0;
                h_unit += delh;
                let dels = q * delh;
                s += dels;
                if dels.abs() <= 0.5 * f64::EPSILON * s.abs() {
                    break;
                }
            }
        }
        let h = a1 * h_unit;
        let km0_scaled = (std::f64::consts::PI / (2.0 * x)).sqrt() / s;
        let mut rem_exp = if exp_weighted { -2.0 * x } else { -x };
        let mut scaled_k = if n == 0 {
            km0_scaled
        } else {
            let mut km_prev = km0_scaled;
            let mut km_curr = km0_scaled * (mu + x + 0.5 - h) / x;
            for j in 1..n {
                let km_next = km_prev + (2.0 * (mu + j as f64) / x) * km_curr;
                km_prev = km_curr;
                km_curr = km_next;
                if km_curr > 1e150 && rem_exp < 0.0 {
                    let shift = rem_exp.max(-350.0);
                    let scale = shift.exp();
                    km_prev *= scale;
                    km_curr *= scale;
                    rem_exp -= shift;
                } else if !km_curr.is_finite() && rem_exp == 0.0 {
                    return Ok(f64::INFINITY);
                }
            }
            km_curr
        };
        while rem_exp < 0.0 && scaled_k > 0.0 && scaled_k.is_finite() {
            let shift = rem_exp.max(-350.0);
            scaled_k *= shift.exp();
            rem_exp -= shift;
        }
        return Ok(scaled_k);
    }

    Ok(bessel_k_temme_small_x(anu, x, exp_weighted))
}

#[derive(Clone, Copy, PartialEq)]
enum BesselKind {
    I,
    K,
}

fn modified_bessel<T: Real>(kind: BesselKind, nu: f64, x: T, weighted: bool) -> T {
    if !nu.is_finite() || !x.all_lanes_finite() || x.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    if kind == BesselKind::K && weighted && x.val() == 0.0 {
        return T::from_f64(f64::NAN);
    }
    let nu = if nu.fract() == 0.0 { nu.abs() } else { nu };
    if kind == BesselKind::I && weighted {
        // The reflection term exp(-x) K_|nu|(x) is negligible in these ranges.
        if let Some((value, first, second)) = bessel_i_hankel(nu.abs(), x.val()) {
            return lift_unary(x, value, first, second);
        }
        if x.val() >= 4096.0 && nu >= -x.val() {
            return bessel_i_uniform(nu.abs(), x, true);
        }
    }
    let eval = match kind {
        BesselKind::I => bessel_i_f64_impl,
        BesselKind::K => bessel_k_f64_impl,
    };
    let at = |order| eval(order, x.val(), weighted).unwrap_or(f64::NAN);
    let value = at(nu);
    // At zero, only integer I orders have a regular two-sided Taylor series.
    if !x.has_nonzero_derivative_lanes()
        || (x.val() == 0.0 && (kind == BesselKind::K || nu.fract() != 0.0))
    {
        return T::from_f64(value);
    }
    // I' is the average of adjacent orders. K' takes the opposite sign.
    let avg = at(nu - 1.0).midpoint(at(nu + 1.0));
    let first = if kind == BesselKind::I { avg } else { -avg };
    let second = if T::needs_second_order() {
        value.midpoint(at(nu - 2.0).midpoint(at(nu + 2.0)))
    } else {
        0.0
    };
    if weighted {
        lift_unary(x, value, first - value, second - 2.0 * first + value)
    } else {
        lift_unary(x, value, first, second)
    }
}

/// Modified Bessel function of the first kind $I_\nu(x)$.
pub fn modified_bessel_i<T: Real>(nu: f64, x: T) -> T {
    modified_bessel(BesselKind::I, nu, x, false)
}

/// Modified Bessel function of the second kind $K_\nu(x)$.
pub fn modified_bessel_k<T: Real>(nu: f64, x: T) -> T {
    modified_bessel(BesselKind::K, nu, x, false)
}

/// Exponentially weighted modified Bessel function $e^{-x} I_\nu(x)$.
pub fn modified_bessel_i_exp_weighted<T: Real>(nu: f64, x: T) -> T {
    modified_bessel(BesselKind::I, nu, x, true)
}

/// Exponentially weighted modified Bessel function $e^{-x} K_\nu(x)$.
pub fn modified_bessel_k_exp_weighted<T: Real>(nu: f64, x: T) -> T {
    modified_bessel(BesselKind::K, nu, x, true)
}

// ============================================================================
// 4. Online Welford/Pébay IncrementalStatistics (`ql/math/statistics`)
// ============================================================================

/// Streaming $O(1)$-memory weighted Welford/Pébay statistics accumulator matching
/// `QuantLib::IncrementalStatistics`.
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalStatistics {
    count: usize,
    weight_sum: f64,
    // Weighted central moments per unit weight, in power-of-two units.
    unit: f64,
    mean_val: Dd,
    m2: f64,
    m3: f64,
    m4: f64,
    min_val: f64,
    max_val: f64,
    downside_target: f64,
    downside_count: usize,
    downside_weight_sum: f64,
    downside_unit: f64,
    downside_m2: f64,
}

impl Default for IncrementalStatistics {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalStatistics {
    pub const fn new() -> Self {
        Self {
            count: 0,
            weight_sum: 0.0,
            unit: 0.0,
            mean_val: Dd(0., 0.),
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            downside_target: 0.0,
            downside_count: 0,
            downside_weight_sum: 0.0,
            downside_unit: 0.0,
            downside_m2: 0.0,
        }
    }

    pub const fn with_downside_target(mut self, target: f64) -> Self {
        self.downside_target = target;
        self
    }

    pub fn reset(&mut self) {
        let target = self.downside_target;
        *self = Self::new().with_downside_target(target);
    }

    /// Add an unweighted sample (`weight = 1.0`).
    pub fn add(&mut self, value: f64) -> Result<(), MathError> {
        self.add_weighted(value, 1.0)
    }

    /// Add a sample with non-negative weight (`QuantLib::IncrementalStatistics::add`).
    pub fn add_weighted(&mut self, value: f64, weight: f64) -> Result<(), MathError> {
        if !value.is_finite() || !weight.is_finite() || !self.downside_target.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if weight < 0.0 {
            return Err(MathError::NotBracketed);
        }
        let w_old = self.weight_sum;
        let w_new = w_old + weight;
        if !w_new.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or(MathError::NonFiniteEvaluation)?;
        if value < self.min_val {
            self.min_val = value;
        }
        if value > self.max_val {
            self.max_val = value;
        }

        if weight > 0.0 {
            let unit = magnitude_unit(value);
            if unit > self.unit {
                let ratio = self.unit / unit;
                self.mean_val = dd_mul_f64(self.mean_val, ratio);
                self.m2 *= ratio * ratio;
                self.m3 *= ratio.powi(3);
                self.m4 *= ratio.powi(4);
                self.unit = unit;
            }
            // Retain a fractional mean update even when the data are only one ULP apart.
            let x = value / self.unit;
            let delta = (x - self.mean_val.0) - self.mean_val.1;
            let (old, new) = (w_old / w_new, weight / w_new);
            let shift = new * delta;
            let cross = shift * delta;
            self.m4 = old
                * (self.m4 - 4. * shift * self.m3
                    + 6. * shift * shift * self.m2
                    + cross * delta * delta * (1. - 3. * new * old));
            self.m3 = old * (self.m3 - 3. * shift * self.m2 + cross * delta * (old - new));
            self.m2 = old * (self.m2 + cross);
            self.mean_val = if weight > w_old {
                dd_add_f64(Dd(x, 0.), -old * delta)
            } else {
                dd_add_f64(self.mean_val, shift)
            };
            self.weight_sum = w_new;
        }

        if value < self.downside_target {
            self.downside_count += 1;
            if weight > 0.0 {
                let unit = self
                    .downside_unit
                    .max(magnitude_unit(value))
                    .max(magnitude_unit(self.downside_target));
                let d = value / unit - self.downside_target / unit;
                let prev = self.downside_weight_sum;
                self.downside_weight_sum = prev + weight;
                self.downside_m2 = self.downside_m2
                    * (self.downside_unit / unit).powi(2)
                    * (prev / self.downside_weight_sum)
                    + d * d * (weight / self.downside_weight_sum);
                self.downside_unit = unit;
            }
        }
        Ok(())
    }

    pub fn add_sequence(&mut self, values: &[f64]) -> Result<(), MathError> {
        for &v in values {
            self.add(v)?;
        }
        Ok(())
    }

    pub fn add_weighted_sequence(
        &mut self,
        values: &[f64],
        weights: &[f64],
    ) -> Result<(), MathError> {
        if values.len() != weights.len() {
            return Err(MathError::NotBracketed);
        }
        for (&v, &w) in values.iter().zip(weights) {
            self.add_weighted(v, w)?;
        }
        Ok(())
    }

    #[inline]
    pub fn samples(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn weight_sum(&self) -> f64 {
        self.weight_sum
    }

    pub fn mean(&self) -> Result<f64, MathError> {
        if self.count == 0 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        finite_statistic(self.mean_val.to_f64() * self.unit)
    }

    fn scaled_variance(&self) -> Result<f64, MathError> {
        if self.count <= 1 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let n = self.count as f64;
        Ok((n / (n - 1.0)) * self.m2)
    }

    pub fn variance(&self) -> Result<f64, MathError> {
        finite_statistic(self.scaled_variance()? * self.unit * self.unit)
    }

    pub fn standard_deviation(&self) -> Result<f64, MathError> {
        finite_statistic(self.scaled_variance()?.sqrt() * self.unit)
    }

    pub fn error_estimate(&self) -> Result<f64, MathError> {
        finite_statistic((self.scaled_variance()? / self.count as f64).sqrt() * self.unit)
    }

    pub fn skewness(&self) -> Result<f64, MathError> {
        if self.count <= 2 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let sigma = self.scaled_variance()?.sqrt();
        if sigma <= 0.0 {
            return Err(MathError::Singular);
        }
        let n = self.count as f64;
        finite_statistic((self.m3 / sigma / sigma / sigma) * (n / (n - 1.0)) * (n / (n - 2.0)))
    }

    /// Fisher sample excess kurtosis matching `QuantLib::IncrementalStatistics::kurtosis()`.
    pub fn excess_kurtosis(&self) -> Result<f64, MathError> {
        if self.count <= 3 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        if self.m2 <= 0.0 {
            return Err(MathError::Singular);
        }
        let n = self.count as f64;
        let r1 = (n - 1.0) / (n - 2.0);
        let r2 = (n + 1.0) / (n - 3.0);
        let r3 = (n - 1.0) / (n - 3.0);
        finite_statistic(((self.m4 / self.m2 / self.m2) * r2 - 3.0 * r3) * r1)
    }

    /// Alias for [`Self::excess_kurtosis`] matching `QuantLib::IncrementalStatistics::kurtosis`.
    pub fn kurtosis(&self) -> Result<f64, MathError> {
        self.excess_kurtosis()
    }

    pub fn min(&self) -> Result<f64, MathError> {
        if self.count == 0 {
            return Err(MathError::NotBracketed);
        }
        Ok(self.min_val)
    }

    pub fn max(&self) -> Result<f64, MathError> {
        if self.count == 0 {
            return Err(MathError::NotBracketed);
        }
        Ok(self.max_val)
    }

    #[inline]
    pub fn downside_samples(&self) -> usize {
        self.downside_count
    }

    #[inline]
    pub fn downside_weight_sum(&self) -> f64 {
        self.downside_weight_sum
    }

    fn scaled_downside_variance(&self) -> Result<f64, MathError> {
        if self.downside_count <= 1 || self.downside_weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let nd = self.downside_count as f64;
        Ok((nd / (nd - 1.0)) * self.downside_m2)
    }

    pub fn downside_variance(&self) -> Result<f64, MathError> {
        finite_statistic(self.scaled_downside_variance()? * self.downside_unit * self.downside_unit)
    }

    pub fn downside_deviation(&self) -> Result<f64, MathError> {
        finite_statistic(self.scaled_downside_variance()?.sqrt() * self.downside_unit)
    }

    /// Downside semi-deviation below the configured target (`0.0` by default).
    pub fn semi_deviation(&self) -> Result<f64, MathError> {
        self.downside_deviation()
    }
}

fn finite_statistic(x: f64) -> Result<f64, MathError> {
    x.is_finite()
        .then_some(x)
        .ok_or(MathError::NonFiniteEvaluation)
}

// ============================================================================
// 5. FFT Convolutions, Autocovariances & Autocorrelations (`ql/math/autocovariance.hpp`)
// ============================================================================

#[derive(Copy, Clone)]
struct Cplx {
    re: f64,
    im: f64,
}

fn radix2_fft_in_place(buf: &mut [Cplx]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        // QuantLib FastFourierTransform uses exp(+2*pi*i*k/N); for real sequences,
        // input -> FFT -> |.|^2 -> FFT has identical real part under either sign!
        let ang = -std::f64::consts::TAU / len as f64;
        let wlen = Cplx {
            re: ang.cos(),
            im: ang.sin(),
        };
        for start in (0..n).step_by(len) {
            let mut w = Cplx { re: 1.0, im: 0.0 };
            for k in 0..half {
                let u = buf[start + k];
                let v0 = buf[start + k + half];
                let v = Cplx {
                    re: v0.re * w.re - v0.im * w.im,
                    im: v0.re * w.im + v0.im * w.re,
                };
                buf[start + k] = Cplx {
                    re: u.re + v.re,
                    im: u.im + v.im,
                };
                buf[start + k + half] = Cplx {
                    re: u.re - v.re,
                    im: u.im - v.im,
                };
                w = Cplx {
                    re: w.re * wlen.re - w.im * wlen.im,
                    im: w.re * wlen.im + w.im * wlen.re,
                };
            }
        }
        len <<= 1;
    }
}

#[derive(Clone, Copy)]
enum LagStatistic {
    Product,
    Covariance,
    Correlation,
    Normalized,
}

// Keep the transform in binary units until the requested normalization. Only
// a product or covariance needs to restore the squared scale of the observations.
fn lag_statistics(
    x: &[f64],
    max_lag: usize,
    remove_mean: bool,
    kind: LagStatistic,
) -> Result<(f64, Vec<f64>), MathError> {
    let n = x.len();
    let correlation = matches!(kind, LagStatistic::Correlation | LagStatistic::Normalized);
    if max_lag >= n || (correlation && n < 2) {
        return Err(MathError::NotBracketed);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let unit = magnitude_unit(x.iter().fold(0.0_f64, |peak, v| peak.max(v.abs())));
    let size = n.next_power_of_two() * 2;
    let mut buf = vec![Cplx { re: 0., im: 0. }; size];
    // Center relative to a nearby observation so a sub-ULP mean offset survives.
    let origin = if remove_mean
        && x.iter()
            .all(|v| v.is_sign_negative() == x[0].is_sign_negative())
    {
        x[0] / unit
    } else {
        0.
    };
    for (z, &v) in buf.iter_mut().zip(x) {
        z.re = v / unit - origin;
    }
    let mean = if remove_mean {
        let offset = buf[..n]
            .iter()
            .fold(Dd(0., 0.), |sum, z| dd_add_f64(sum, z.re))
            .to_f64()
            / n as f64;
        for z in &mut buf[..n] {
            z.re -= offset;
        }
        finite_statistic((origin + offset) * unit)?
    } else {
        0.
    };
    radix2_fft_in_place(&mut buf);
    for z in &mut buf {
        *z = Cplx {
            re: z.re * z.re + z.im * z.im,
            im: 0.,
        };
    }
    radix2_fft_in_place(&mut buf);
    let sum_squares = buf[0].re / size as f64;
    if correlation && sum_squares <= 0. {
        return Err(MathError::Singular);
    }
    let mut out = Vec::with_capacity(max_lag + 1);
    for (k, z) in buf[..=max_lag].iter().enumerate() {
        let product = z.re / size as f64;
        let v = match kind {
            LagStatistic::Product => product * unit * unit,
            LagStatistic::Covariance => product / (n - k) as f64 * unit * unit,
            LagStatistic::Correlation if k == 0 => product / (n - 1) as f64 * unit * unit,
            LagStatistic::Normalized if k == 0 => 1.,
            _ => product / (sum_squares / n as f64 * (n - k) as f64),
        };
        out.push(finite_statistic(v)?);
    }
    Ok((mean, out))
}

/// Non-circular lag inner products $c_k = \sum_{i=0}^{N-1-k} x_i x_{i+k}$ for $k = 0 \dots \text{max\_lag}$
/// via zero-padded FFT (`QuantLib::convolutions`).
pub fn convolutions(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    lag_statistics(x, max_lag, false, LagStatistic::Product).map(|(_, values)| values)
}

/// Unbiased lag autocovariances $\gamma_k = \frac{1}{N - k} \sum_{i=0}^{N-1-k} x_i x_{i+k}$
/// assuming `x` is already zero-centered (`QuantLib::autocovariances` 3-arg overload).
pub fn autocovariances_centered(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    lag_statistics(x, max_lag, false, LagStatistic::Covariance).map(|(_, values)| values)
}

/// Sample mean and unbiased lag autocovariances `(mean, acov[0..=max_lag])` via FFT,
/// matching `QuantLib::autocovariances(begin, end, out, maxLag, reuse)`.
pub fn autocovariances(x: &[f64], max_lag: usize) -> Result<(f64, Vec<f64>), MathError> {
    lag_statistics(x, max_lag, true, LagStatistic::Covariance)
}

/// Unbiased autocorrelations assuming `x` is already zero-centered (`QuantLib::autocorrelations`).
///
/// Note: following `QuantLib::autocorrelations` (`ql/math/autocovariance.hpp`), element `0`
/// is the unbiased sample variance $\frac{1}{N - 1}\sum x_i^2$, and elements `1..=max_lag`
/// are $\gamma_k / \gamma_0$. Use [`normalized_autocorrelations`] when `r[0] == 1.0` is desired.
pub fn autocorrelations_centered(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    lag_statistics(x, max_lag, false, LagStatistic::Correlation).map(|(_, values)| values)
}

/// Sample mean and QuantLib-convention unbiased autocorrelations `(mean, acorf[0..=max_lag])`
/// where `acorf[0]` is the unbiased sample variance and `acorf[k]` ($k \ge 1$) is the lag-$k$
/// autocorrelation (`QuantLib::autocorrelations`).
pub fn autocorrelations(x: &[f64], max_lag: usize) -> Result<(f64, Vec<f64>), MathError> {
    lag_statistics(x, max_lag, true, LagStatistic::Correlation)
}

/// Normalized lag autocorrelations `r[0..=max_lag]` with `r[0] == 1.0` and `r[k] = acov[k] / acov[0]`.
pub fn normalized_autocorrelations(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    lag_statistics(x, max_lag, true, LagStatistic::Normalized).map(|(_, values)| values)
}
