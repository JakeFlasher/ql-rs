//! Remaining copulas, special functions & probability distributions (incomplete gamma/beta,
//! central & non-central $\chi^2$, Poisson, Binomial, modified Bessel $I_\nu$ / $K_\nu$),
//! online Welford/Pébay `IncrementalStatistics`, and FFT `autocovariances` / `autocorrelations`
//! matching QuantLib `ql/math/{copulas,distributions,statistics,autocovariance.hpp}`.

use crate::sample_moments::magnitude_unit;
use crate::scaled_math::{Dd, dd_add_f64, dd_mul_f64};
use crate::solvers::MathError;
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
        eval_copula_clamped(u, v, Ok(()), |u, v| {
            crate::copulas::support_gap(u, v).max_val(T::zero())
        })
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        eval_copula_checked(u, v, Ok(()), |u, v| {
            crate::copulas::support_gap(u, v).max_val(T::zero())
        })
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
        let args = [self.theta, u, v];
        let [t, x, y] = args.map(Real::val);
        let d = if t >= 0. {
            (1. - t) + t * crate::copulas::margin_union(x, y)
        } else {
            1. - t * (1. - x) * (1. - y)
        };
        if d <= 0. {
            return T::zero();
        }
        let value = if x * y < f64::MIN_POSITIVE {
            x.min(y) * (x.max(y) / d)
        } else {
            x * y / d
        };
        if !args.iter().any(Real::has_nonzero_derivative_lanes) {
            return T::from_f64(value);
        }

        // Divide each margin before multiplying. The ordinary quotient
        // loses both C_theta and C_uv when xy underflows but d is tiny.
        let w = ScaledJetCoeff::from_f64;
        let [one, t, x, y] = [1., t, x, y].map(w);
        let (p, q, h) = (one - x, one - y, one - t);
        let d = h + t * (x + y - x * y);
        let (u, v) = (x / d, y / d);
        let ct = p * q * u * v;
        let cu = v * ((h + t * y) / d);
        let cv = u * ((h + t * x) / d);
        let ctt = ct * p * q * 2. / d;
        let cuu = -cu * t * q * 2. / d;
        let cvv = -cv * t * p * 2. / d;
        let cuv = (h / d + t * u * v * 2.) / d;
        // d-2x = h*(1-2x) + t*((y-x)-xy) keeps the diagonal limit.
        let ctu = v * q * (h * (one - x * 2.) + t * ((y - x) - x * y)) / d / d;
        let ctv = u * p * (h * (one - y * 2.) + t * ((x - y) - x * y)) / d / d;
        T::lift_jet2(
            &args,
            value,
            &Jet2Term {
                grad: [ct, cu, cv],
                hess: [[ctt, ctu, ctv], [ctu, cuu, cuv], [ctv, cuv, cvv]],
            },
        )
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
fn stirling_error<T: Real>(a: T) -> T {
    let inv_a = T::one() / a;
    let u = inv_a * inv_a;
    let q = u * (-691. / 360360.) + 1. / 1188.;
    let q = u * q - 1. / 1680.;
    let q = u * q + 1. / 1260.;
    inv_a * (u * (u * q - 1. / 360.) + 1. / 12.)
}

/// Loader's deviance $bd_0(a, x) = x - a - a \ln(x / a) \ge 0$, evaluated without
/// catastrophic cancellation near $x = a$.
#[inline]
fn loader_bd0(a: f64, x: f64) -> f64 {
    if (x - a).abs() <= 0.25 * a {
        loader_center(a, x - a)
    } else {
        x - a - a * (x / a).ln()
    }
}

fn loader_center(a: f64, d: f64) -> f64 {
    let u = d / a;
    // u - ln(1 + u) = sum_{k=2}^24 (-1)^k u^k / k
    let mut p = 1.0 / 24.0;
    for k in (2..24).rev() {
        let coeff = if k % 2 == 0 { 1.0 } else { -1.0 } / k as f64;
        p = coeff + u * p;
    }
    a * u * u * p
}

// D(a, x) = exp(log_prefactor) / divisor. Keeping the exponent separate
// lets Bessel series combine two individually unrepresentable factors.
#[inline]
fn gamma_edge_parts(a: f64, x: f64) -> (f64, f64) {
    if a == 0.0 {
        (-x, 1.0)
    } else if a < 10.0 {
        (-x + a * x.ln() - log_gamma1p(a), 1.0)
    } else {
        (-loader_bd0(a, x) - stirling_error(a), gamma_normalizer(a))
    }
}

fn gamma_normalizer<T: Real>(a: T) -> T {
    let tau = std::f64::consts::TAU;
    if a.val() > f64::MAX / tau {
        a.sqrt() * tau.sqrt()
    } else {
        (a * tau).sqrt()
    }
}

#[inline]
pub(crate) fn gamma_edge_d(a: f64, x: f64) -> f64 {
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

/// Series for ln Γ(1+a)/a, including its limit at zero. Callers must
/// restrict |a| to at most 1/16. The coefficients start at −γ and
/// continue with (−1)^k ζ(k)/k.
#[doc(hidden)]
pub fn log_gamma1p_ratio<T: Real>(a: T) -> T {
    const C: [f64; 16] = [
        -std::f64::consts::EULER_GAMMA,
        0.8224670334241132,
        -0.40068563438653143,
        0.27058080842778454,
        -0.20738555102867398,
        0.1695571769974082,
        -0.1440498967688461,
        0.12550966952474304,
        -0.11133426586956469,
        0.1000994575127818,
        -0.09095401714582904,
        0.083353840546109,
        -0.0769325164113522,
        0.07143294629536133,
        -0.06666870588242046,
        0.06250095514121304,
    ];
    C.iter().rev().fold(T::zero(), |p, &c| p * a + c)
}

fn log_gamma1p(a: f64) -> f64 {
    if a <= 0.0625 {
        a * log_gamma1p_ratio(a)
    } else {
        libm::lgamma(1. + a)
    }
}

// Shape derivatives of ln(x^a / Γ(a)). Differentiate the digamma
// recurrence once and center the logarithm when x is close to a.
fn gamma_log_derivative<T: Real>(mut t: T, x: f64) -> T {
    let mut score = T::zero();
    while t.val() < 12. {
        score += T::one() / t;
        t += T::one();
    }
    score += if (x - t.val()).abs() <= 0.25 * t.val() {
        ((T::from_f64(x) - t) / t).ln_1p()
    } else {
        T::from_f64(x.ln()) - t.ln()
    };
    let inv = T::one() / t;
    let s = inv * inv;
    score +=
        inv * 0.5 + s * (s * (s * (s * (s / 132. - 1. / 240.) + 1. / 252.) - 1. / 120.) + 1. / 12.);
    score
}

fn gamma_score(a: f64, x: f64) -> (f64, f64) {
    let s = gamma_log_derivative(ql_ad::Dual::<1>::variable(a, 0), x);
    (s.val, s.d[0])
}

/// Compute both regularized lower $P(a, x)$ and upper $Q(a, x)$ incomplete gamma functions.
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
    let (p, q) = gamma_pair(a, x, |term, sum| term.abs() <= sum.abs() * 1e-15)?;
    Ok((p.clamp(0., 1.), q.clamp(0., 1.)))
}

// At x=a the two leading second shape derivatives of P(a,a+d) cancel.
// Combine the linear and quadratic terms of the moving density before
// differentiating. DLMF 8.12.15–17 give P(a,a)=1/2+C(a)/√(2πa).
fn gamma_diagonal_change<T: Real>(a: T, x: T) -> T {
    let v = T::one() / a;
    let c = v * (3184811. / 3695155200.) - 101. / 155520.;
    let c = T::from_f64(1. / 3.) + v * ((v * (v * c - 25. / 6048.)) + 1. / 540.);
    let norm = gamma_normalizer(a);
    let st = stirling_error(a);
    let f = (-st).exp() / norm;
    let d = x - a;
    let width = d / a;
    let movement =
        density_ratio_change(width, true, [-T::one(), -T::one(), -a, T::zero()]) + width * 0.5;
    // R = 1 − f(a₀)/f(a) + (a−a₀)/(2a), with f(a)=D(a,a).
    let s = (a / a.val()).sqrt();
    let t = (a - a.val()) / a.val();
    let u = t / (s + 1.);
    let r = u * (u - t * 2.) * 0.5 / (s * s) - s * (st - st.val()).exp_m1();
    let factor = movement + r - (x - a.val()) / a * 0.5;
    let y = c / norm + d * (f * factor + f.val());
    y - y.val()
}

fn gamma_shape_partials(a: f64, x: f64) -> Result<(f64, f64), MathError> {
    // At integer a the fraction can terminate in value before its derivatives.
    let (p, _) = gamma_pair(ql_ad::Dual2::<1>::variable(a, 0), x, |term, sum| {
        term.val.abs() <= sum.val.abs() * 1e-15
            && term.d1[0].abs() <= sum.d1[0].abs().max(1.) * 1e-15
            && term.d2[0][0].abs() <= sum.d2[0][0].abs().max(1.) * 1e-15
    })?;
    Ok((p.d1[0], p.d2[0][0]))
}

// Temme's expansion around the mean, DLMF 8.12.3 and 8.12.7–10.
// P = erfc(−z)/2 − exp(−z²) c. Carry x−a as the moving coordinate
// so large, almost equal shape and observation risks cancel first.
fn gamma_temme<T: Real>(a: T, delta: T) -> (T, T) {
    let mu = delta / a;
    let eta = if mu.val().abs() <= 0.125 {
        let mut s = T::from_f64(1. / 26.);
        for k in (0..24).rev() {
            let c = if k % 2 == 0 { 1. } else { -1. } / (k + 2) as f64;
            s = mu * s + c;
        }
        mu * (s * 2.).sqrt()
    } else {
        ((mu - mu.ln_1p()) * 2.).sqrt() * mu.val().signum()
    };
    let z = eta * (a * 0.5).sqrt();
    // c₀(η) = 1/μ − 1/η. In the recurrence for cₙ₊₁, the pole
    // cancels exactly against the linear coefficient of cₙ.
    const C0: [f64; 16] = [
        -1. / 3.,
        1. / 12.,
        -2. / 135.,
        1. / 864.,
        1. / 2835.,
        -139. / 777600.,
        1. / 25515.,
        -571. / 261273600.,
        -281. / 151559100.,
        163879. / 197522841600.,
        -5221. / 29554024500.,
        5246819. / 782190452736000.,
        5459. / 531972441000.,
        -4.382036018453353e-9,
        9.14769958223679e-10,
        -2.5514193994946248e-11,
    ];
    let mut row = C0;
    let mut c = [T::zero(); 7];
    for (j, v) in c.iter_mut().enumerate() {
        let len = row.len() - 2 * j;
        *v = row[..len].iter().rev().fold(T::zero(), |u, &w| u * eta + w);
        let pole = row[1];
        for i in 0..len - 2 {
            row[i] = (i + 2) as f64 * row[i + 2] - pole * C0[i];
        }
    }
    let total = c.into_iter().rev().fold(T::zero(), |p, q| p / a + q);
    (z, total / gamma_normalizer(a))
}

// Keep |η| below 0.55 and include the representable normal tails.
fn gamma_transition(a: f64, x: f64) -> bool {
    a >= 256. && (x - a).abs() <= (a * 0.45).min(48. * a.sqrt())
}

// Factor exp(−z₀²) out of the CDF displacement, including in the tails.
fn gamma_temme_change<T: Real>(a: T, delta: T) -> (T, T) {
    let (z, c) = gamma_temme(a, delta);
    let dz = z - z.val();
    let s = std::f64::consts::SQRT_2;
    let w = crate::scaled_math::normal_shift_weight(z.val() * s, dz * s);
    let y =
        dz * w / std::f64::consts::PI.sqrt() - (c - c.val()) - c * (-dz * (z + z.val())).exp_m1();
    (z, y)
}

fn gamma_temme_pair<T: Real>(a: T, delta: T) -> (T, T) {
    let (z, c) = gamma_temme(a, delta);
    let corr = (-z * z).exp() * c;
    ((-z).erfc() * 0.5 - corr, z.erfc() * 0.5 + corr)
}

fn gamma_pair<T: Real>(a: T, x: f64, done: impl Fn(T, T) -> bool) -> Result<(T, T), MathError> {
    let av = a.val();
    if av <= 0.0625 && x <= 1.5 {
        // Gil, Segura & Temme (2012), (2.20)–(2.24). Separate n=0
        // so Q survives even when P rounds to one.
        let coefficient = T::from_f64(x.ln()) - log_gamma1p_ratio(a);
        let log = a * coefficient;
        let mut term = 1.;
        let mut sum = T::zero();
        for n in 1..=32 {
            term *= -x / n as f64;
            let add = T::from_f64(term) / (a + n as f64);
            sum += add;
            if done(add, sum) {
                break;
            }
        }
        let prefactor = log.exp();
        let q = if log.val().abs() < 1e-5 {
            let ratio = log * (log * (log / 24. + 1. / 6.) + 0.5) + 1.;
            -a * (coefficient * ratio + prefactor * sum)
        } else {
            -log.exp_m1() - prefactor * a * sum
        };
        return Ok((prefactor * (a * sum + 1.), q));
    }

    if av > 1e5 && (x - av).abs() <= av / 64. {
        return Ok(gamma_temme_pair(a, T::from_f64(x) - a));
    }

    let edge = gamma_edge_d(av, x);
    if edge == 0. {
        return Ok(if x < av {
            (T::zero(), T::one())
        } else {
            (T::one(), T::zero())
        });
    }
    let d_edge = if a.has_nonzero_derivative_lanes() {
        let (g, h) = gamma_score(av + 1., x);
        lift_unary(a, edge, edge * g, edge * (g * g + h))
    } else {
        T::from_f64(edge)
    };

    const MAX_ITER: usize = 200_000;
    if x < av + 1. {
        let p = d_edge * gamma_lower_series(a, x, done)?;
        return Ok((p, T::one() - p));
    } else {
        // Modified Lentz fraction for Q = a D(a,x) h.
        let tiny = T::from_f64(1e-300);
        let mut b = T::from_f64(x + 1.) - a;
        let mut c = T::from_f64(1e300);
        let mut d = T::one() / b.max_val(tiny);
        let mut h = d;
        for i in 1..=MAX_ITER {
            let fi = i as f64;
            let an = (a - fi) * fi;
            b += T::from_f64(2.);
            d = an * d + b;
            if d.val().abs() < 1e-300 {
                d = tiny;
            }
            c = b + an / c;
            if c.val().abs() < 1e-300 {
                c = tiny;
            }
            d = T::one() / d;
            let delta = d * c;
            h *= delta;
            if done(delta - 1., T::one()) {
                let q = a * d_edge * h;
                return Ok((T::one() - q, q));
            }
        }
    }
    Err(MathError::MaxIterations)
}

fn gamma_lower_series<T: Real>(a: T, x: f64, done: impl Fn(T, T) -> bool) -> Result<T, MathError> {
    const MAX_ITER: usize = 200_000;
    let mut ap = a;
    let mut del = T::one();
    let mut sum = T::one();
    let mut comp = T::zero();
    for _ in 1..=MAX_ITER {
        ap += T::one();
        del *= T::from_f64(x) / ap;
        let y = del - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
        if done(del, sum) {
            return Ok(sum);
        }
    }
    Err(MathError::MaxIterations)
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

// Restore the exponent before contracting active seeds in the tails.
fn gamma_density_coeff(a: f64, x: f64) -> ScaledJetCoeff {
    let v = gamma_density(a, x);
    if v.is_normal() {
        return ScaledJetCoeff::from_f64(v);
    }
    let (log, divisor) = if a >= 1. {
        gamma_edge_parts(a - 1., x)
    } else {
        ((a - 1.) * x.ln() - x - libm::lgamma(a), 1.)
    };
    ScaledJetCoeff::from_log_product(1., log) / divisor
}

fn gamma_log_slope(a: f64, x: f64) -> ScaledJetCoeff {
    let w = ScaledJetCoeff::from_f64;
    (w(a) - w(1.) - w(x)) / x
}

fn gamma_log_shape(a: f64, x: f64) -> ScaledJetCoeff {
    let w = ScaledJetCoeff::from_f64;
    if a < 1. {
        w(gamma_score(a + 1., x).0) + w(1.) / a
    } else {
        w(gamma_score(a, x).0)
    }
}

// For a local density with rational logarithmic derivative, successive
// Taylor coefficients obey (j+1)c[j+1] = (a+j da)c[j]+(b+j db)c[j−1].
pub(crate) fn density_ratio_change<T: Real>(u: T, cumulative: bool, [a, da, b, db]: [T; 4]) -> T {
    let (mut prev, mut term) = (T::zero(), T::one());
    let mut sum = T::zero();
    let k = usize::from(cumulative);
    for j in 0..T::derivative_order().saturating_sub(k) {
        let i = j as f64;
        let next = ((a + da * i) * term + (b + db * i) * prev * u) * u / (i + 1.);
        sum += if cumulative {
            next / ((j + 2) as f64)
        } else {
            next
        };
        prev = term;
        term = next;
    }
    sum
}

// Only the displacement is active. The integral of log x−ψ(1+a)
// gives the logarithm of D(a,x)/D(a₀,x). The order-(n−1) Taylor polynomial
// of that integrand is integrated exactly by ceil(n/2) nodes.
fn gamma_log_edge_change<T: Real>(a: T, x: f64) -> T {
    let da = a - a.val();
    let rule = crate::quadrature::gauss_legendre(T::derivative_order().div_ceil(2));
    let mut total = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let shape = da * (0.5 * (node + 1.)) + (1. + a.val());
        total += gamma_log_derivative(shape, x) * (0.5 * weight);
    }
    da * total
}

// Substitute t=x exp(y) and integrate away from the transformed mode.
// Shape derivatives become moments in y. The decay length in the
// transformed tail is of order 1/max(|x−a|, √x), including at x=a.
fn gamma_shape_increment<T: Real>(a: T, x: f64, relative: T) -> Result<T, MathError> {
    if x < 1. {
        let series = gamma_lower_series(a, x, |term, sum| {
            term.val().abs() <= 1e-30 * sum.val().abs()
        })?;
        let y = relative * series;
        return Ok(y - y.val());
    }
    let av = a.val();
    let scale = (x - av).abs().max(x.sqrt());
    let sign = if x >= av { 1. } else { -1. };
    let mut moments = vec![0.; T::derivative_order() + 1];
    let rule = crate::quadrature::gauss_legendre(24);
    let mut left = 0.;
    for right in [1., 4., 12., 32., 96.] {
        let half = 0.5 * (right - left);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = sign * (left + (node + 1.) * half);
            let y = u / scale;
            let rest = if y.abs() < 1e-3 {
                x * y * y * (0.5 + y * (1. / 6. + y * (1. / 24. + y * (1. / 120. + y / 720.))))
            } else {
                x * (y.exp_m1() - y)
            };
            let mut v = half * weight * ((av - x) * y - rest).exp();
            for (j, m) in moments.iter_mut().enumerate() {
                *m += v;
                v *= u / ((j + 1) as f64);
            }
        }
        left = right;
    }
    let dt = (a - av) / scale;
    let integral = moments.into_iter().rev().fold(T::zero(), |v, c| v * dt + c);
    let y = relative * (a / scale) * integral;
    Ok((y - y.val()) * (-sign))
}

fn gamma_shape_change<T: Real>(a: T, x: f64) -> Result<(T, T), MathError> {
    if !a.has_nonzero_derivative_lanes() {
        return Ok((T::one(), T::zero()));
    }
    let ratio = gamma_log_edge_change(a, x).exp();
    Ok((ratio, gamma_shape_increment(a, x, ratio)?))
}

fn gamma_density_change<T: Real>(a: T, x: f64, u: T) -> T {
    density_ratio_change(
        u,
        true,
        [a - x - 1., T::from_f64(-1.), T::from_f64(-x), T::zero()],
    )
}

fn nested_gamma<T: Real>(a: T, x: T, value: f64, sign: f64) -> Result<T, MathError> {
    let av = a.val();
    let xv = x.val();
    let n = T::derivative_order();
    if xv == 0. && (av.fract() != 0. || av > n as f64) {
        return Ok(T::from_f64(value));
    }
    if xv == 0.
        || (xv < 1e-8 && av.fract() == 0. && av <= n as f64 && !a.has_nonzero_derivative_lanes())
    {
        // Integer shape at the origin has a finite right-side Taylor series.
        let mut y = T::zero();
        let mut term = T::one();
        for j in 1..=n + av as usize {
            term = term * x / (j as f64);
            if j >= av as usize {
                y += term;
            }
        }
        let y = y * (-x).exp();
        return Ok(T::from_f64(value) + (y - y.val()) * sign);
    }
    let w = ScaledJetCoeff::from_f64;
    let (log, divisor) = gamma_edge_parts(av, xv);
    let edge = ScaledJetCoeff::from_log_product(sign, log) / divisor;
    if edge.is_zero() {
        return Ok(T::from_f64(value));
    }
    if !a.has_nonzero_derivative_lanes() {
        let mut c = vec![ScaledJetCoeff::ZERO; n + 1];
        c[1] = edge * av;
        for j in 1..n {
            let i = j as f64;
            c[j + 1] = ((w(av - i) - w(xv)) * c[j] - c[j - 1] * xv * (i - 1.) / i) / (i + 1.);
        }
        return Ok(relative_taylor(x, value, &c));
    }
    let (ratio, change) = gamma_shape_change(a, xv)?;
    let u = (x - xv) / xv;
    let p = gamma_density_change(a, xv, u);
    Ok(T::from_f64(value)
        + T::sum_products(&[(edge, [change]), (edge, [a * ratio * u * (p + 1.)])]))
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
    if a.has_nonzero_derivative_lanes() && av == xv && av >= 512. {
        return Ok(T::from_f64(val) + gamma_diagonal_change(a, x) * sgn);
    }
    if a.has_nonzero_derivative_lanes()
        && x.has_nonzero_derivative_lanes()
        && gamma_transition(av, xv)
    {
        let (z, dy) = gamma_temme_change(a, x - a);
        let c = ScaledJetCoeff::from_log_product(sgn, -z.val() * z.val());
        return Ok(T::from_f64(val) + T::sum_products(&[(c, [dy])]));
    }
    if T::derivative_order() > 2 {
        return ql_ad::TapeScope::rollback_on_err(|| nested_gamma(a, x, val, sgn));
    }
    if xv == 0.0 {
        return Ok(if (av - 1.0).abs() <= 1e-15 {
            lift_unary(x, val, sgn, -sgn)
        } else if (av - 2.0).abs() <= 1e-15 {
            lift_unary(x, val, 0.0, sgn)
        } else {
            T::from_f64(val)
        });
    }
    let density = gamma_density_coeff(av, xv);
    let dx = density * sgn;
    let dxx = if xv < 0.5 * (av - 1.) {
        (gamma_density_coeff(av - 1., xv) - density) * sgn
    } else {
        dx * gamma_log_slope(av, xv)
    };
    if !a.has_nonzero_derivative_lanes() {
        return Ok(T::lift_jet2(
            &[x],
            val,
            &Jet2Term {
                grad: [dx],
                hess: [[dxx]],
            },
        ));
    }
    let w = ScaledJetCoeff::from_f64;
    let (da, daa) = gamma_shape_partials(av, xv)?;
    let dax = dx * gamma_log_shape(av, xv);
    Ok(T::lift_jet2(
        &[a, x],
        val,
        &Jet2Term {
            grad: [w(da * sgn), dx],
            hess: [[w(daa * sgn), dax], [dax, dxx]],
        },
    ))
}

fn gamma_probability<T: Real>(a: T, x: T, upper: bool) -> T {
    if !a.all_lanes_finite() || a.val() <= 0. || x.val().is_nan() {
        return T::from_f64(f64::NAN);
    }
    if x.val() == f64::INFINITY && !x.has_nonzero_derivative_lanes() {
        return if upper { T::zero() } else { T::one() };
    }
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if x.val() < 0. {
        return if upper { T::one() } else { T::zero() };
    }
    lift_incomplete_gamma(a, x, upper).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\,dt$
/// (`QuantLib::CumulativeGammaDistribution` / `incompleteGammaFunction`).
pub fn incomplete_gamma_p<T: Real>(a: T, x: T) -> T {
    gamma_probability(a, x, false)
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x) = \frac{1}{\Gamma(a)}\int_x^\infty t^{a-1}e^{-t}\,dt$.
pub fn incomplete_gamma_q<T: Real>(a: T, x: T) -> T {
    gamma_probability(a, x, true)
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
        let log_y = (p.ln() + log_gamma1p(a)) / a;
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

fn centered_chi_quantile<T: Real>(p: T, df: T, root: f64) -> Result<T, MathError> {
    let a = df * 0.5;
    let av = a.val();
    let y = root * 0.5;
    let dp = p - p.val();
    if a.has_nonzero_derivative_lanes() && gamma_transition(av, y) {
        // Solve for the displacement from the mean. Near p=1/2
        // refine that displacement before rounding it to the scale of df.
        let mut d = y - av;
        if d.abs() < 1. {
            let (z, c) = gamma_temme(av, d);
            let den = gamma_normalizer(av) * stirling_error(av).exp();
            d -= ((0.5 * libm::erf(z) - (p.val() - 0.5)) * (z * z).exp() - c) * den * (1. + d / av);
        }
        let offset = T::from_f64(d);
        let (z, shift) = gamma_temme_change(a, offset);
        let inv = ScaledJetCoeff::from_log_product(1., z.val() * z.val());
        let delta = T::sum_products(&[(inv, [dp])]) - shift;
        let den = gamma_normalizer(a) * (offset / a + 1.);
        let target = delta * den * (stirling_error(a) + (z - z.val()) * (z + z.val())).exp();
        let base = a + d;
        let u = ql_ad::try_ift_lift_1d_iterated(0., 1., |u: T| {
            let change =
                density_ratio_change(u / base, true, [-offset - 1., -T::one(), -base, T::zero()]);
            (u - target) + u * change
        })
        .map_err(|_| MathError::NonFiniteEvaluation)?;
        return Ok(T::from_f64(root) + ((a - av) + u) * 2.);
    }

    if !df.has_nonzero_derivative_lanes() {
        if av == 1. {
            return Ok(T::from_f64(root) - (-dp / (1. - p.val())).ln_1p() * 2.);
        }
        if av == 0.5 && p.val() < 0.5 {
            // χ²₁ is a squared Gaussian, even if its rounded quantile vanishes.
            let z = if root < f64::MIN_POSITIVE {
                p.val() * std::f64::consts::FRAC_PI_2.sqrt()
            } else {
                root.sqrt()
            };
            let target = dp / (2. * z.norm_pdf());
            let dz = ql_ad::try_ift_lift_1d_iterated(0., 1., |u: T| {
                u * crate::scaled_math::normal_shift_weight(z, u) - target
            })
            .map_err(|_| MathError::NonFiniteEvaluation)?;
            return Ok(T::from_f64(root) + dz * (dz + z * 2.));
        }
    }
    if y < f64::MIN_POSITIVE {
        let log = (p.val().ln() + log_gamma1p(av)) / av;
        let leading = ScaledJetCoeff::from_log_product(2., log);
        if leading.is_zero() {
            return Ok(T::from_f64(root));
        }
        let shift = ((dp / p.val()).ln_1p() - gamma_log_edge_change(a, 1.) - (a - av) * log) / a;
        return Ok(T::from_f64(root) + T::sum_products(&[(leading, [shift.exp_m1()])]));
    }
    let (log, divisor) = gamma_edge_parts(av, y);
    let inv = ScaledJetCoeff::from_log_product(divisor, -log);
    let (ratio, shift) = gamma_shape_change(a, y)?;
    let target = (T::sum_products(&[(inv, [dp])]) - shift) / (a * ratio);
    let u = ql_ad::try_ift_lift_1d_iterated(0., 1., |u: T| {
        (u - target) + u * gamma_density_change(a, y, u)
    })
    .map_err(|_| MathError::NonFiniteEvaluation)?;
    Ok(T::from_f64(root) + u * root)
}

/// Inverse central chi-square quantile with implicit probability and shape sensitivities.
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
    // Once a single ulp of df spans an appreciable part of the central
    // density, evaluating the inverse derivatives at a rounded root loses
    // the quantile displacement. Use the large-shape expansion directly.
    if df.val() >= 1e14 {
        let a = df * 0.5;
        let root = a.sqrt();
        let z = crate::inv_norm_cdf(p);
        let s = z * z;
        let correction =
            (s - 1.) / 3. + z * (s - 7.) / root / 36. - (s * (s * 3. + 7.) - 16.) / a / 810.;
        return df + (root * z + correction) * 2.;
    }
    // At one degree of freedom x = (π/2) p² + O(p⁴). Keep the jet even
    // when the quantile rounds to zero and the density cannot be formed.
    if T::derivative_order() <= 2
        && df.val() == 1.0
        && !df.has_nonzero_derivative_lanes()
        && p.val() < f64::MIN_POSITIVE.sqrt()
    {
        return p * (p * std::f64::consts::FRAC_PI_2);
    }
    let Ok(x_star) = try_inv_chi_square_cdf_f64(p.val(), df.val()) else {
        return T::from_f64(f64::NAN);
    };
    if !df.has_nonzero_derivative_lanes() && !p.has_nonzero_derivative_lanes() {
        return T::from_f64(x_star);
    }
    if T::derivative_order() > 2
        || (df.has_nonzero_derivative_lanes() && gamma_transition(df.val() * 0.5, x_star * 0.5))
    {
        return ql_ad::TapeScope::rollback_on_err(|| centered_chi_quantile(p, df, x_star))
            .unwrap_or_else(|_| T::from_f64(f64::NAN));
    }
    let a = 0.5 * df.val();
    let y = 0.5 * x_star;
    let w = ScaledJetCoeff::from_f64;
    let (dp, dpp, dd, mixed, ddd) = if a < 1. && y < f64::MIN_POSITIVE {
        // y = [p Γ(1+a)]^(1/a) + O(y²). A rounded zero can still
        // carry nonzero probability derivatives.
        let log_y = (p.val().ln() + log_gamma1p(a)) / a;
        let x = ScaledJetCoeff::from_log_product(2., log_y);
        if x.is_zero() {
            return T::from_f64(x_star);
        }
        let dp = x / a / p.val();
        let dpp = dp * (1. - a) / a / p.val();
        let (g, h) = gamma_score(a + 1., 1.);
        let log_da = w(-g - log_y) / a;
        let dd = x * log_da * 0.5;
        let mixed = dp * (log_da - w(1.) / a) * 0.5;
        let ddd = x * (log_da * log_da - (log_da * 2. + w(h)) / a) * 0.25;
        (dp, dpp, dd, mixed, ddd)
    } else {
        // Differentiate P(df/2,x/2)=p in standardized gamma units.
        let inv = w(1.) / gamma_density_coeff(a, y);
        let slope = gamma_log_slope(a, y);
        let dp = inv * 2.;
        let dpp = -dp * inv * slope;
        if !df.has_nonzero_derivative_lanes() {
            return T::lift_jet2(
                &[p],
                x_star,
                &Jet2Term {
                    grad: [dp],
                    hess: [[dpp]],
                },
            );
        }
        let Ok((pa, paa)) = gamma_shape_partials(a, y) else {
            return T::from_f64(f64::NAN);
        };
        let shape = gamma_log_shape(a, y);
        let dd = -inv * pa;
        let mixed = -inv * (shape + slope * dd);
        let ddd = -(inv * paa + dd * (shape * 2. + slope * dd)) * 0.5;
        (dp, dpp, dd, mixed, ddd)
    };
    T::lift_jet2(
        &[p, df],
        x_star,
        &Jet2Term {
            grad: [dp, dd],
            hess: [[dpp, mixed], [mixed, ddd]],
        },
    )
}

mod noncentral_chi_square;
pub use noncentral_chi_square::{
    inv_noncentral_chi_square_cdf, noncentral_chi_square_cdf, noncentral_chi_square_sankaran_cdf,
    noncentral_chi_square_sf, try_noncentral_chi_square_cdf_f64, try_noncentral_chi_square_sf_f64,
};

// Form k−λ before rounding away the low bits of a large integer count.
fn poisson_gap(k: u64, rate: f64) -> ScaledJetCoeff {
    let w = ScaledJetCoeff::from_f64;
    w((k >> 32) as f64).scale_exp2(32) + w((k as u32) as f64) - w(rate)
}

fn poisson_parts(k: u64, rate: f64) -> (f64, f64) {
    let n = k as f64;
    if k > 1 << 53 && (rate - n).abs() <= 0.25 * n {
        let diff = -poisson_gap(k, rate).to_f64();
        (
            -loader_center(n, diff) - stirling_error(n),
            gamma_normalizer(n),
        )
    } else {
        gamma_edge_parts(n, rate)
    }
}

// F'_k = −P_k. Both functions use derivatives of the same mass.
fn poisson_lift<T: Real>(k: u64, lambda: T, cumulative: Option<f64>) -> T {
    let rate = lambda.val();
    let (log, divisor) = poisson_parts(k, rate);
    let pmf = log.exp() / divisor;
    let value = cumulative.unwrap_or(pmf);
    if !lambda.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let n = T::derivative_order().max(2);
    // Keep ordinary slopes and curvatures allocation-free. Reserve
    // exponent range for two powers of the relative displacement.
    if n == 2 && pmf > f64::MIN_POSITIVE / f64::EPSILON.powi(2) && k <= 1 << 53 {
        let count = k as f64;
        let (first, second) = if k == 0 {
            (-pmf, pmf)
        } else if rate < 0.25 {
            let prev = gamma_edge_d(count - 1., rate);
            let prev2 = if k == 1 {
                0.
            } else {
                gamma_edge_d(count - 2., rate)
            };
            (prev - pmf, prev2 - 2. * prev + pmf)
        } else {
            let gap = count - rate;
            let curvature = gap.mul_add(gap, -count);
            // For λ < k/2 the rounded difference can obscure a root.
            let correction = (count - gap) - rate;
            (
                pmf * (gap / rate),
                pmf * ((curvature + 2. * gap * correction) / rate / rate),
            )
        };
        return if cumulative.is_some() {
            lift_unary(lambda, value, -pmf, -first)
        } else {
            lift_unary(lambda, value, first, second)
        };
    }
    let w = ScaledJetCoeff::from_f64;
    let mass = |count: u64| {
        let (l, d) = if count == k {
            (log, divisor)
        } else {
            poisson_parts(count, rate)
        };
        ScaledJetCoeff::from_log_product(1., l) / d
    };
    let mut terms = vec![ScaledJetCoeff::ZERO; n + 1];
    let derivatives = &mut terms[usize::from(cumulative.is_some())..];
    if k != 0 && rate >= 0.25 {
        // Differentiate λP'_k = (k−λ)P_k. Factor P_k / λ^i from the
        // recurrence to keep polynomial zeros exact near the mode.
        let gap = poisson_gap(k, rate);
        let mut unit = mass(k);
        derivatives[0] = unit;
        let (mut previous, mut current) = (ScaledJetCoeff::ZERO, w(1.));
        for (i, p) in derivatives.iter_mut().enumerate().skip(1) {
            let j = (i - 1) as f64;
            let next = (gap - w(j)) * current - previous * rate * j;
            previous = current;
            current = next;
            unit = unit / rate;
            *p = unit * current;
        }
    } else {
        // Near zero use P'_k = P_{k−1}−P_k, including the right limit.
        for (i, p) in derivatives.iter_mut().enumerate() {
            if let Some(count) = k.checked_sub(i as u64) {
                *p = mass(count);
            }
        }
        for j in 1..derivatives.len() {
            for i in (j..derivatives.len()).rev() {
                derivatives[i] = derivatives[i] - derivatives[i - 1];
            }
        }
    }
    let sign = if cumulative.is_some() { -1. } else { 1. };
    if n == 2 {
        return T::lift_jet2_fn(
            &[lambda],
            value,
            |_| terms[1] * sign,
            |_, _| terms[2] * sign,
        );
    }
    let dx = vec![lambda - rate; n];
    let mut coeff = w(sign);
    let powers: Vec<_> = (1..=n)
        .map(|i| {
            coeff = coeff / i as f64;
            (terms[i] * coeff, &dx[..i])
        })
        .collect();
    T::from_f64(value) + T::sum_product_terms(&powers)
}

/// Poisson probability mass function $P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$
/// (`QuantLib::PoissonDistribution`), generic over `T: Real`.
pub fn poisson_pmf<T: Real>(k: u64, lambda: T) -> T {
    if !lambda.all_lanes_finite() || lambda.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    poisson_lift(k, lambda, None)
}

/// Poisson cumulative distribution function $P(X \le k) = Q(k + 1, \lambda)$
/// (`QuantLib::CumulativePoissonDistribution`), generic over `T: Real`.
pub fn poisson_cdf<T: Real>(k: u64, lambda: T) -> T {
    if !lambda.all_lanes_finite() || lambda.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    let shape = k as f64 + 1.;
    let cdf = if k >= 1 << 53 && gamma_transition(shape, lambda.val()) {
        let delta = (-poisson_gap(k, lambda.val()) - ScaledJetCoeff::from_f64(1.)).to_f64();
        gamma_temme_pair(shape, delta).1
    } else if let Ok((_, p)) = try_incomplete_gamma_pq_f64(shape, lambda.val()) {
        p
    } else {
        return T::from_f64(f64::NAN);
    };
    if lambda.has_nonzero_derivative_lanes() {
        poisson_lift(k, lambda, Some(cdf))
    } else {
        T::from_f64(cdf)
    }
}

// The beta edge x^a (1−x)^b / B(a,b) is a generalized binomial
// mass times ab/(a+b). Share Loader's centered Poisson factors.
pub(crate) fn log_binomial_mass(a: f64, b: f64, x: f64, delta: f64) -> f64 {
    if a == 0. {
        return b * (-x).ln_1p();
    }
    if b == 0. {
        return a * x.ln();
    }
    let n = a + b;
    if n < 10. {
        return log_gamma1p(n) - log_gamma1p(a) - log_gamma1p(b) + a * x.ln() + b * (-x).ln_1p();
    }
    let log_n = if n.is_finite() {
        n.ln()
    } else {
        a.max(b).ln() + (a.min(b) / a.max(b)).ln_1p()
    };
    let log_tau = std::f64::consts::TAU.ln();
    let component = |k: f64, d: f64, log_p: f64| {
        if k < 10. {
            let log_mean = if d > -0.5 * k {
                (k + d).ln()
            } else {
                log_n + log_p
            };
            k * log_mean - (k + d) - log_gamma1p(k)
        } else {
            let bd = if d.abs() <= 0.25 * k {
                loader_center(k, d)
            } else if d > -0.5 * k {
                d - k * (d / k).ln_1p()
            } else {
                d - k * (log_n + log_p - k.ln())
            };
            -bd - stirling_error(k) - 0.5 * (log_tau + k.ln())
        }
    };
    component(a, delta, x.ln())
        + component(b, -delta, (-x).ln_1p())
        + stirling_error(n)
        + 0.5 * (log_tau + log_n)
}

// When both shapes are large, integrate in z=((a+b)t−a)/scale.
// The transformed density stays O(1) even if the original support near
// its peak is narrower than one ulp in t.
fn central_beta_tail(a: f64, b: f64, scale: f64, z: f64) -> Result<f64, MathError> {
    // At |z|=50 each relative displacement is at most 1/2. Even
    // the smaller one-sided deviance bound exceeds 900.
    if z >= 50. {
        return Ok(0.);
    }
    let norm = (stirling_error(a + b) - stirling_error(a) - stirling_error(b)).exp()
        / std::f64::consts::TAU.sqrt();
    let dev = |k: f64, d: f64| {
        if d.abs() <= 0.25 * k {
            loader_center(k, d)
        } else {
            d - k * (d / k).ln_1p()
        }
    };
    crate::tanh_sinh_integrate(
        |t| {
            let d = scale * t;
            norm * (-dev(a, -d) - dev(b, d)).exp() / ((1. - d / a) * (1. + d / b))
        },
        z,
        50.,
        2e-15,
        11,
    )
}

// DiDonato–Morris continued fraction with the distance from the mean
// supplied separately. In particular 1−x may round to one.
fn beta_fraction(a: f64, b: f64, x: f64, lambda: f64) -> Result<f64, MathError> {
    let mut c = (a / (a + 1.)) * (lambda + 1.);
    let mut d = 0.;
    let mut frac = c;
    for i in 1..=10000 {
        let k = i as f64;
        let h = a + (2. * k - 1.);
        let bx = (b - k) * x;
        let u = k * ((a + (k - 1.)) / h) * (((a + (k - 1.)) * x + b * x) / h) * bx;
        let v = k * (1. + bx / h) + ((a + k) / (h + 2.)) * (lambda + 1. + k * (2. - x));
        d = 1. / (v + u * d);
        c = v + u / c;
        let step = c * d;
        frac *= step;
        if (step - 1.).abs() <= 1e-15 {
            return if frac > 0. && frac.is_finite() {
                Ok(frac)
            } else {
                Err(MathError::NonFiniteEvaluation)
            };
        }
    }
    Err(MathError::MaxIterations)
}

// Power series for I_x(a,b) when the small shape a makes it round
// to one. Evaluate ln Γ(1+b+a)−ln Γ(1+b) as the integral of ψ over
// the short interval by the two-point Gauss rule.
fn tiny_beta_shape(a: f64, b: f64, x: f64) -> (f64, f64) {
    let half = 0.5 * a;
    let mid = b + 1. + half;
    let gap = half / 3_f64.sqrt();
    let score = |t| {
        if x >= 1. / f64::MAX {
            -gamma_score(t, 1. / x).0
        } else {
            x.ln() - gamma_score(t, 1.).0
        }
    };
    let shape = 0.5 * (score(mid - gap) + score(mid + gap)) - log_gamma1p_ratio(a);
    let mut term = 1.;
    let mut sum = 0.;
    for i in 1..=64 {
        let n = i as f64;
        term *= (n - b) * x / n;
        let add = term / (n + a);
        sum += add;
        if add.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    let log_weight = if a <= b {
        -(a / b).ln_1p()
    } else {
        b.ln() - a.ln() - (b / a).ln_1p()
    };
    let log = log_weight + a * shape + (a * sum).ln_1p();
    (log.exp(), -log.exp_m1())
}

fn beta_pair(a: f64, b: f64, x: f64, delta: f64) -> Result<(f64, f64), MathError> {
    if a == 1. {
        let log = b * (-x).ln_1p();
        return Ok((-log.exp_m1(), log.exp()));
    }
    if b == 1. {
        let log = a * x.ln();
        return Ok((log.exp(), -log.exp_m1()));
    }
    if a == b && delta == 0. {
        return Ok((0.5, 0.5));
    }
    let small = a.min(b);
    let scale2 = small / (1. + small / a.max(b));
    let large = small >= 1e4;
    let flip = if large {
        delta > 0.
    } else {
        delta > 1. - 2. * x
    };
    let (u, v, p, lambda) = if flip {
        (b, a, 1. - x, delta)
    } else {
        (a, b, x, -delta)
    };
    if u < 1e-4 && p <= 0.501 && v * p <= 1.001 {
        let (lo, hi) = tiny_beta_shape(u, v, p);
        return Ok(if flip { (hi, lo) } else { (lo, hi) });
    }
    let tail = if large {
        let scale = scale2.sqrt();
        central_beta_tail(u, v, scale, lambda / scale)?
    } else {
        let log_mass = log_binomial_mass(a, b, x, delta);
        if log_mass < -800. {
            0.
        } else {
            let frac = beta_fraction(u, v, p, lambda)?;
            log_mass.exp() * (scale2 / frac)
        }
    };
    if !tail.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    let tail = tail.clamp(0., 1.);
    Ok(if flip {
        (1. - tail, tail)
    } else {
        (tail, 1. - tail)
    })
}

/// Regularized incomplete beta function $I_x(a, b)$ in `f64` matching `QuantLib::incompleteBetaFunction`.
pub fn try_incomplete_beta_f64(a: f64, b: f64, x: f64) -> Result<f64, MathError> {
    try_incomplete_beta_tails_f64(a, b, x).map(|p| p.0)
}

/// Lower and upper probabilities of a beta distribution at `x`.
/// Retain the directly computed tail when its complement rounds to one.
pub fn try_incomplete_beta_tails_f64(a: f64, b: f64, x: f64) -> Result<(f64, f64), MathError> {
    let delta = beta_delta(a, b, x)?;
    if x == 0.0 || x == 1.0 {
        return Ok((x, 1. - x));
    }
    beta_pair(a, b, x, delta)
}

/// Log of the beta recurrence term `x^a (1−x)^b / B(a,b)` for positive
/// shapes and interior `x`. Centering avoids subtracting large log-gammas.
pub fn try_log_beta_edge_f64(a: f64, b: f64, x: f64) -> Result<f64, MathError> {
    let delta = beta_delta(a, b, x)?;
    if x == 0. || x == 1. {
        return Err(MathError::NotBracketed);
    }
    let small = a.min(b);
    let log_edge = log_binomial_mass(a, b, x, delta) + small.ln() - (small / a.max(b)).ln_1p();
    if log_edge.is_nan() {
        return Err(MathError::NonFiniteEvaluation);
    }
    Ok(log_edge)
}

fn beta_delta(a: f64, b: f64, x: f64) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !x.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&x) {
        return Err(MathError::NotBracketed);
    }
    let w = ScaledJetCoeff::from_f64;
    Ok(((w(a) + w(b)) * x - w(a)).to_f64())
}

// Preserve each integer, including the central atom beyond 2^53.
fn count(n: u64) -> ScaledJetCoeff {
    let high = n as f64;
    ScaledJetCoeff::from_dd_exp2(high, (i128::from(n) - high as i128) as f64, 0)
}

fn binomial_jet(k: u64, n: u64, p: f64) -> [ScaledJetCoeff; 3] {
    let w = ScaledJetCoeff::from_f64;
    if p == 0. || p == 1. {
        let (j, sign) = if p == 0. { (k, 1.) } else { (n - k, -1.) };
        let f = count(n) * sign;
        let s = count(n) * count(n.saturating_sub(1));
        return match j {
            0 => [w(1.), -f, s],
            1 => [w(0.), f, -s * 2.],
            2 => [w(0.), w(0.), s],
            _ => [ScaledJetCoeff::ZERO; 3],
        };
    }
    let a = count(k);
    let b = count(n - k);
    let q = w(1.) - w(p);
    let delta = count(n) * p - a;
    let j = k.min(n - k);
    let mass = if j <= 2 {
        // Keep a small endpoint power out of the exponential. Its
        // derivatives can be large even when p² rounds to zero.
        let (u, log) = if k <= n - k {
            (w(p), (n - k) as f64 * (-p).ln_1p())
        } else {
            (q, k as f64 * p.ln())
        };
        let factor = match j {
            0 => w(1.),
            1 => u * count(n),
            _ => u * u * count(n) * count(n - 1) * 0.5,
        };
        ScaledJetCoeff::from_log_product(1., log) * factor
    } else {
        let log = log_binomial_mass(k as f64, (n - k) as f64, p, delta.to_f64());
        ScaledJetCoeff::from_log_product(1., log)
    };
    let score = -delta / p / q;
    let curvature = if k <= 1 || n - k <= 1 {
        // Avoid subtracting equal leading terms at either support edge.
        a * count(k.saturating_sub(1)) / p / p - a * b * 2. / p / q
            + b * count((n - k).saturating_sub(1)) / q / q
    } else {
        score * score - a / p / p - b / q / q
    };
    [mass, mass * score, mass * curvature]
}

/// Binomial probability mass function $P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}$
/// (`QuantLib::BinomialDistribution`), generic over `T: Real`.
pub fn binomial_pmf<T: Real>(k: u64, n: u64, p: T) -> T {
    if !p.all_lanes_finite() || !(0.0..=1.0).contains(&p.val()) {
        return T::from_f64(f64::NAN);
    }
    if k > n {
        return T::zero();
    }
    if n == 0 {
        return T::one();
    }
    let [mass, first, second] = binomial_jet(k, n, p.val());
    T::lift_jet2(
        &[p],
        mass.to_f64(),
        &Jet2Term {
            grad: [first],
            hess: [[second]],
        },
    )
}

/// Binomial cumulative distribution function $P(X \le k) = 1 - I_p(k + 1, n - k)$
/// (`QuantLib::CumulativeBinomialDistribution`), generic over `T: Real`.
pub fn binomial_cdf<T: Real>(k: u64, n: u64, p: T) -> T {
    if !p.all_lanes_finite() || !(0.0..=1.0).contains(&p.val()) {
        return T::from_f64(f64::NAN);
    }
    if k >= n {
        return T::one();
    }
    let pv = p.val();
    let value = if pv == 0. || pv == 1. {
        1. - pv
    } else {
        let a = count(k + 1);
        let b = count(n - k);
        let delta = ((a + b) * pv - a).to_f64();
        let Ok((_, cdf)) = beta_pair(a.to_f64(), b.to_f64(), pv, delta) else {
            return T::from_f64(f64::NAN);
        };
        cdf
    };
    if !p.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    // The derivative of the Bernstein sum telescopes to −n B_{k,n−1}.
    let [mass, first, _] = binomial_jet(k, n - 1, pv);
    T::lift_jet2(
        &[p],
        value,
        &Jet2Term {
            grad: [-count(n) * mass],
            hess: [[-count(n) * first]],
        },
    )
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
fn bessel_i_hankel(nu: f64, x: f64, mut term_at: impl FnMut(f64, f64)) -> Option<(f64, f64, f64)> {
    if x < 25.0 || nu > 2.0 * std::f64::consts::SQRT_2 * x.sqrt() {
        return None;
    }
    let mut term = 1.0;
    term_at(0., term);
    let (mut value, mut first, mut second) = (1.0, -0.5, 0.75);
    for k in 1..40 {
        let k = k as f64;
        let odd = 2.0 * k - 1.0;
        term *= (odd * odd / x - 4.0 * (nu / x) * nu) / (8.0 * k);
        term_at(k, term);
        value += term;
        first -= (k + 0.5) * term;
        second += (k + 0.5) * (k + 1.5) * term;
        if term.abs() * (k + 1.5).powi(2) <= f64::EPSILON * value.abs() {
            break;
        }
    }
    let scale = 1.0 / (std::f64::consts::TAU.sqrt() * x.sqrt());
    Some((value * scale, first * scale, second * scale))
}

/// Debye correction to the leading uniform asymptotic for I_nu(x).
/// For x > 0 and nu >= 0 pass inv = 1/hypot(x, nu) and t = nu*inv.
/// Use in the large-argument regime inv <= 1/4096.
#[doc(hidden)]
pub fn bessel_i_uniform_series<T: Real>(inv: T, t: T) -> T {
    let u = t * t;
    let p1 = (T::from_f64(3.) - u * 5.) / 24.;
    let p2 = ((u * 385. - 462.) * u + 81.) / 1152.;
    let p3 = (((u * -425425. + 765765.) * u - 369603.) * u + 30375.) / 414720.;
    T::one() + inv * (p1 + inv * (p2 + inv * p3))
}

// Outside the fixed-order regime the positive series widens as sqrt(x).
// Use Debye's uniform expansion through 1/hypot(x, nu)^3 for x >= 4096.
fn bessel_i_weighted_uniform<T: Real>(nu: f64, x: T) -> T {
    let z = T::from_f64(nu) / x;
    let r = (T::one() + z * z).sqrt();
    let inv = T::one() / r / x;
    let t = z / r;
    let series = bessel_i_uniform_series(inv, t);
    // z / (1 + r) = (r - 1) / z, keeping the small scaled exponent.
    let q = z / (T::one() + r);
    let a = q - (z + z * q).ln_1p();
    let exponent = a * nu;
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
        let i = bessel_i_f64_impl(order, x, exp_weighted)?;
        let k = bessel_k_f64_impl(order, x, exp_weighted)?;
        let f = bessel_i_reflection(order);
        return Ok(if k.is_infinite() {
            i + (bessel_k_coeff(order, x, exp_weighted) * f).to_f64()
        } else {
            i + f * k
        });
    }

    if let Some((scaled, _, _)) = bessel_i_hankel(nu, x, |_, _| {}) {
        return Ok(if exp_weighted {
            scaled
        } else if x > 700.0 {
            (x + scaled.ln()).exp()
        } else {
            x.exp() * scaled
        });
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
/// `e^{-x} K_{|nu|}(x)`) for `0 < x < 2` and `0 <= anu < 4096`.
fn bessel_k_temme_small_x(anu: f64, x: f64, exp_weighted: bool) -> ScaledJetCoeff {
    let w = ScaledJetCoeff::from_f64;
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
        return w(km_prev);
    }
    let numerator = 2.0 * sum_k1 * weight;
    let mut km_curr = numerator / x;
    let mut j = 1;
    while j < n && km_curr.is_finite() {
        let km_next = km_prev + (2.0 * (mu + j as f64) / x) * km_curr;
        if !km_next.is_finite() {
            break;
        }
        km_prev = km_curr;
        km_curr = km_next;
        j += 1;
    }
    // Complete an overflowing upward recurrence before contracting tiny seeds.
    let mut prev = w(km_prev);
    let mut curr = if km_curr.is_finite() {
        w(km_curr)
    } else {
        w(numerator) / x
    };
    for i in j..n {
        (prev, curr) = (curr, prev + curr * (2. * (mu + i as f64)) / x);
    }
    curr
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
        if anu >= 4096. {
            return Ok(bessel_uniform(BesselKind::K, anu, x, exp_weighted)
                .0
                .to_f64());
        }
        let (mut scaled_k, mut rem_exp) = bessel_k_basis(anu, x, exp_weighted);
        if rem_exp > 0. {
            return Ok(ScaledJetCoeff::from_log_product(scaled_k, rem_exp).to_f64());
        }
        while rem_exp < 0.0 && scaled_k > 0.0 && scaled_k.is_finite() {
            let shift = rem_exp.max(-350.0);
            scaled_k *= shift.exp();
            rem_exp -= shift;
        }
        return Ok(scaled_k);
    }

    // For x < 2 and |nu| > 250, e^{-2} K_{250}(2) > 10^{489}.
    Ok(if anu > 250. {
        f64::INFINITY
    } else {
        bessel_k_temme_small_x(anu, x, exp_weighted).to_f64()
    })
}

fn bessel_k_basis(anu: f64, x: f64, exp_weighted: bool) -> (f64, f64) {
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
    let scaled_k = if n == 0 {
        km0_scaled
    } else {
        let mut km_prev = km0_scaled;
        let mut km_curr = km0_scaled * (mu + x + 0.5 - h) / x;
        for j in 1..n {
            let km_next = km_prev + (2.0 * (mu + j as f64) / x) * km_curr;
            km_prev = km_curr;
            km_curr = km_next;
            if km_curr > 1e290 || (km_curr > 1e150 && rem_exp < 0.0) {
                let shift = if rem_exp < 0. {
                    rem_exp.max(-350.0)
                } else {
                    -350.
                };
                let scale = shift.exp();
                km_prev *= scale;
                km_curr *= scale;
                rem_exp -= shift;
            }
        }
        km_curr
    };
    (scaled_k, rem_exp)
}

// Avoid an order-sized upward recurrence. DLMF 10.41.3–4 use the
// same Debye polynomials with alternating signs. Evaluate x−νη in
// extended precision near the transition where the exponent vanishes.
fn bessel_uniform(
    kind: BesselKind,
    nu: f64,
    x: f64,
    weighted: bool,
) -> (ScaledJetCoeff, ScaledJetCoeff) {
    use crate::scaled_math::{scaled_exp, scaled_ln_1p, scaled_sqrt};
    let c = ScaledJetCoeff::from_f64;
    let (a, t) = (c(nu.abs()), c(x));
    let r = scaled_sqrt(a * a + t * t);
    let inv = c(1.) / r;
    let q = a / (r + t);
    let phase = a * (scaled_ln_1p((a / t) * (c(1.) + q)) - q);
    let (exp, scale, sign) = match kind {
        BesselKind::I => (
            if weighted { -phase } else { t - phase },
            inv / std::f64::consts::TAU,
            1.,
        ),
        BesselKind::K => (
            if weighted { phase - t * 2. } else { phase - t },
            inv * std::f64::consts::FRAC_PI_2,
            -1.,
        ),
    };
    // Differentiate the expansion in log x. At orders above 2^53 even
    // adjacent orders may have the same binary64 representation.
    let z = ql_ad::Dual::<1>::variable(1., 0);
    let p = bessel_i_uniform_series(z * (sign * inv.to_f64()), z * (a * inv).to_f64());
    let level = scaled_exp(exp) * scaled_sqrt(scale) * p.val;
    let rate = if weighted && kind == BesselKind::I {
        a * q
    } else {
        r * sign - if weighted { t } else { ScaledJetCoeff::ZERO }
    };
    let slope = level * (rate - (t * inv) * (t * inv) * (0.5 + p.d[0] / p.val));
    if kind == BesselKind::I && nu < 0. && nu.fract() != 0. {
        let (k, dk) = bessel_uniform(BesselKind::K, -nu, x, weighted);
        let c = bessel_i_reflection(-nu);
        (level + k * c, slope + dk * c)
    } else {
        (level, slope)
    }
}

// Coefficients in t=(x−x₀)/x₀. Contract scaled derivatives with the
// input before rounding them, including the curvature at tiny x₀.
fn relative_taylor<T: Real>(x: T, value: f64, terms: &[ScaledJetCoeff]) -> T {
    let base = x.val();
    if terms.len() <= 3 {
        return T::lift_jet2_fn(
            &[x],
            value,
            |_| terms[1] / base,
            |_, _| terms[2] * 2. / base / base,
        );
    }
    let dx = x - base;
    // Horner evaluation for ordinary arguments. Leave space for the
    // factorial of the requested order and contract extreme powers separately.
    if (1e-40..=1e40).contains(&base)
        && terms
            .iter()
            .all(|w| w.is_zero() || w.to_f64().is_normal() && w.exp2 < 960)
    {
        let t = dx / base;
        let y = terms[1..]
            .iter()
            .rev()
            .fold(T::zero(), |v, &c| (v + c.to_f64()) * t);
        return T::from_f64(value) + y;
    }
    let mut sum = T::from_f64(value);
    let mut power = T::one();
    let mut inv = ScaledJetCoeff::from_f64(1.);
    for (j, &c) in terms.iter().enumerate().skip(1) {
        inv = inv / base;
        let mut row = [T::one(); 4];
        row[..j.min(4)].fill(dx);
        if j > 4 {
            power *= dx;
            row[3] *= power;
        }
        sum += T::sum_products(&[(c * inv, row)]);
    }
    sum
}

fn bessel_k_coeff(n: f64, x: f64, weighted: bool) -> ScaledJetCoeff {
    if n >= 4096. {
        return bessel_uniform(BesselKind::K, n, x, weighted).0;
    }
    if x < 2. {
        return bessel_k_temme_small_x(n, x, weighted);
    }
    let (s, e) = bessel_k_basis(n, x, weighted);
    ScaledJetCoeff::from_log_product(s, e)
}

fn bessel_k_jet<T: Real>(nu: f64, x: T, weighted: bool, value: f64, factor: f64) -> T {
    let a = nu.abs();
    let b = x.val();
    let level = |n| bessel_k_coeff(n, b, weighted) * factor;
    let k = if value.is_normal() {
        ScaledJetCoeff::from_f64(value)
    } else {
        level(a)
    };
    // x K'ν = −ν Kν − x Kν−1 (DLMF 10.29.2).
    let first = -k * (a + if weighted { b } else { 0. }) - level((a - 1.).abs()) * b;
    bessel_ode(a, x, weighted, value, (k, first))
}

fn bessel_ode<T: Real>(
    a: f64,
    x: T,
    weighted: bool,
    value: f64,
    (k, first): (ScaledJetCoeff, ScaledJetCoeff),
) -> T {
    if k.is_zero() || !k.hi.is_finite() || !x.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let w = ScaledJetCoeff::from_f64;
    let b = x.val();
    let n = T::derivative_order().max(2);
    let mut c = vec![ScaledJetCoeff::ZERO; n + 1];
    let h = if weighted { b } else { 0. };
    let d = if weighted {
        ScaledJetCoeff::ZERO
    } else {
        w(b) * b
    };
    c[0] = k;
    c[1] = first;
    // Differentiate the ODE for higher terms (DLMF 10.25.1).
    for i in 0..n - 1 {
        let j = i as f64;
        let mut rhs = (w(a) * a + d - w(j * j + (4. * j + 1.) * h)) * c[i]
            - c[i + 1] * ((j + 1.) * (2. * j + 1. + 2. * h));
        if i >= 1 {
            rhs = rhs + (d * 2. - w((2. * j - 1.) * h)) * c[i - 1];
        }
        if i >= 2 {
            rhs = rhs + d * c[i - 2];
        }
        c[i + 2] = rhs / ((j + 1.) * (j + 2.));
    }
    relative_taylor(x, value, &c)
}

// For each (x/2)^(ν+2k) e^(−w), expand (1+t)^(ν+2k) e^(−wt)
// in t = Δx/x. The logarithmic derivative gives a two-term recurrence.
fn bessel_i_jet<T: Real>(nu: f64, x: T, weighted: bool, value: f64) -> T {
    let n = T::derivative_order().max(2);
    if x.val() == 0. {
        let mut y = T::zero();
        let m = nu as usize;
        if m <= n {
            let mut term = T::one();
            for j in 1..=m {
                term = term * x / (2. * (j as f64));
            }
            y = term;
            for k in 1..=(n - m) / 2 {
                term = term * x * x / (4. * k as f64 * (nu + k as f64));
                y += term;
            }
        }
        return if weighted { y * (-x).exp() } else { y };
    }
    let b = x.val();
    let w = ScaledJetCoeff::from_f64;
    let a = nu.abs();
    let damp = weighted && b < 1.;
    let h = if weighted && !damp { b } else { 0. };
    let mut c = vec![ScaledJetCoeff::ZERO; n + 1];
    let mut weight = ScaledJetCoeff::from_log_product(
        1.,
        a * (b.ln() - std::f64::consts::LN_2)
            - libm::lgamma(1. + a)
            - if weighted { b } else { 0. },
    );
    let half_sq = w(b) * b * 0.25;
    for k in 0..4096 {
        let kf = k as f64;
        let power = a + 2. * kf;
        let (mut prev, mut term) = (ScaledJetCoeff::ZERO, weight);
        c[0] = c[0] + term;
        for (j, v) in c.iter_mut().enumerate().skip(1) {
            let slope = w(power - (j - 1) as f64) - w(h);
            let next = (slope * term - prev * h) / (j as f64);
            *v = *v + next;
            prev = term;
            term = next;
        }
        // The differentiated terms grow by a polynomial in k. Keep
        // both limbs of the coefficient before stopping the positive series.
        if k > n && (weight.is_zero() || weight.exp2 + 108 < c[0].exp2) {
            break;
        }
        weight = weight * half_sq / ((kf + 1.) * (kf + 1. + a));
    }
    // For reflected orders add only the increments to the scalar value.
    // Either positive-order function can overflow before reflection.
    let anchor = if nu >= 0. {
        value
    } else if damp {
        c[0].to_f64()
    } else {
        0.
    };
    let mut y = relative_taylor(x, anchor, &c);
    if damp {
        y *= (T::from_f64(b) - x).exp();
    }
    if nu < 0. {
        let dk = bessel_k_jet(a, x, weighted, 0., bessel_i_reflection(a));
        T::from_f64(value) + (y - anchor) + dk
    } else {
        y
    }
}

fn bessel_i_reflection(order: f64) -> f64 {
    let n = order.round();
    let sin = (std::f64::consts::PI * (order - n)).sin();
    std::f64::consts::FRAC_2_PI * if n % 2. == 0. { sin } else { -sin }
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
        let n = T::derivative_order();
        let mut c = if n > 2 { vec![0.; n + 1] } else { Vec::new() };
        if let Some((value, first, second)) = bessel_i_hankel(nu.abs(), x.val(), |k, mut term| {
            for (j, v) in c.iter_mut().enumerate().skip(1) {
                term *= -(k + j as f64 - 0.5) / (j as f64);
                *v += term;
            }
        }) {
            // Large cancellations in the higher scaled derivatives are
            // cheaper to resolve with the positive series below the Debye range.
            if n > 2 && x.val() < 4096. && nu.abs() > 2. * x.val().sqrt() {
                return bessel_i_jet(nu, x, true, value);
            }
            if n > 2 {
                let t = (x - x.val()) / x.val();
                let delta = c[1..].iter().rev().fold(T::zero(), |p, &q| (p + q) * t);
                return T::from_f64(value)
                    + delta / (std::f64::consts::TAU.sqrt() * x.val().sqrt());
            }
            return T::lift_jet2_fn(
                &[x],
                value,
                |_| ScaledJetCoeff::from_f64(first) / x.val(),
                |_, _| ScaledJetCoeff::from_f64(second) / x.val() / x.val(),
            );
        }
        if x.val() >= 4096.0 && nu.abs() <= x.val() {
            return bessel_i_weighted_uniform(nu.abs(), x);
        }
    }
    if x.val() >= 4096. {
        let pair = bessel_uniform(kind, nu, x.val(), weighted);
        return bessel_ode(nu, x, weighted, pair.0.to_f64(), pair);
    }
    let eval = match kind {
        BesselKind::I => bessel_i_f64_impl,
        BesselKind::K => bessel_k_f64_impl,
    };
    let at = |order| eval(order, x.val(), weighted).unwrap_or(f64::NAN);
    let value = at(nu);
    // At zero, only integer I orders have a regular two-sided Taylor series.
    if !x.has_nonzero_derivative_lanes()
        || value.is_nan()
        || (x.val() == 0.0 && (kind == BesselKind::K || nu.fract() != 0.0))
    {
        return T::from_f64(value);
    }
    let expanded = || match kind {
        BesselKind::K => bessel_k_jet(nu, x, weighted, value, 1.),
        BesselKind::I => bessel_i_jet(nu, x, weighted, value),
    };
    if T::derivative_order() > 2 || (x.val() != 0. && !value.is_normal()) {
        return expanded();
    }
    // I' is the average of adjacent orders. K' takes the opposite sign.
    let avg = at(nu - 1.0).midpoint(at(nu + 1.0));
    let first = if kind == BesselKind::I { avg } else { -avg };
    let second = if T::needs_second_order() {
        value.midpoint(at(nu - 2.0).midpoint(at(nu + 2.0)))
    } else {
        0.0
    };
    if !first.is_finite() || !second.is_finite() {
        return expanded();
    }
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
