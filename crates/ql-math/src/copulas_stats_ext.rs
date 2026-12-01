//! Remaining copulas, special functions & probability distributions (incomplete gamma/beta,
//! central & non-central $\chi^2$, Poisson, Binomial, modified Bessel $I_\nu$ / $K_\nu$),
//! online Welford/Pébay `IncrementalStatistics`, and FFT `autocovariances` / `autocorrelations`
//! matching QuantLib `ql/math/{copulas,distributions,statistics,autocovariance.hpp}`.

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

/// Product / independence copula $C(u, v) = u v$ (`QuantLib::IndependentCopula`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IndependentCopula;

impl IndependentCopula {
    pub fn cdf<T: Real>(&self, u: T, v: T) -> T {
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        u * v
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        Ok(u * v)
    }
}

/// Fréchet–Hoeffding lower bound (countermonotonic) copula $C(u, v) = \max(u + v - 1, 0)$
/// (`QuantLib::MinCopula`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MinCopula;

impl MinCopula {
    pub fn cdf<T: Real>(&self, u: T, v: T) -> T {
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        (u + v - T::one()).max_val(T::zero())
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        Ok((u + v - T::one()).max_val(T::zero()))
    }
}

/// Fréchet–Hoeffding upper bound (comonotonic) copula $C(u, v) = \min(u, v)$
/// (`QuantLib::MaxCopula`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MaxCopula;

impl MaxCopula {
    pub fn cdf<T: Real>(&self, u: T, v: T) -> T {
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        u.min_val(v)
    }

    pub fn try_cdf<T: Real>(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        Ok(u.min_val(v))
    }
}

/// Plackett copula with parameter $\theta \ge 0$ (`QuantLib::PlackettCopula`).
///
/// Uses the rationalized quadratic form $2 u v \theta / (S + \sqrt{D})$ when $S \ge 0$
/// and $(S - \sqrt{D}) / (2(\theta - 1))$ when $S < 0$, eliminating catastrophic
/// cancellation and extending smoothly through independence $\theta = 1$ and $\theta = 0$.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PlackettCopula<T: Real> {
    pub theta: T,
}

impl<T: Real> PlackettCopula<T> {
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        if !self.theta.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if self.theta.val() < 0.0 {
            return Err(MathError::NotBracketed);
        }
        Ok(self.eval_unchecked(u, v))
    }

    pub fn cdf(&self, u: T, v: T) -> T {
        if !self.theta.all_lanes_finite() || self.theta.val() < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        self.eval_unchecked(u, v)
    }

    fn eval_unchecked(&self, u: T, v: T) -> T {
        let eta = self.theta - T::one();
        let s = T::one() + eta * (u + v);
        // Manifestly non-negative discriminant identity for theta >= 0, u, v in [0, 1]:
        // D = (1 - u - v)^2 + 2*theta*(u*(1 - u) + v*(1 - v)) + theta^2*(u - v)^2
        let p = T::one() - u - v;
        let diff = u - v;
        let disc = p * p
            + self.theta * (u * (T::one() - u) + v * (T::one() - v)) * 2.0
            + self.theta * self.theta * diff * diff;
        if disc.val() <= 0.0 {
            return (u + v - T::one()).max_val(T::zero());
        }
        let root_d = disc.sqrt();
        if s.val() >= 0.0 {
            let denom = s + root_d;
            if denom.val() == 0.0 {
                T::zero()
            } else {
                (u * v * self.theta * 2.0) / denom
            }
        } else {
            // Only reachable when 0 <= theta < 1 and S < 0, so eta <= -0.5 is far from zero
            // and S < 0, -root_d < 0 have the same sign (zero cancellation).
            (s - root_d) / (eta * 2.0)
        }
    }
}

/// Ali–Mikhail–Haq Archimedean copula with parameter $\theta \in [-1, 1]$
/// (`QuantLib::AliMikhailHaqCopula`): $C(u, v) = \frac{u v}{1 - \theta (1 - u)(1 - v)}$.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AliMikhailHaqCopula<T: Real> {
    pub theta: T,
}

impl<T: Real> AliMikhailHaqCopula<T> {
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        if !self.theta.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if self.theta.val() < -1.0 || self.theta.val() > 1.0 {
            return Err(MathError::NotBracketed);
        }
        Ok(self.eval_unchecked(u, v))
    }

    pub fn cdf(&self, u: T, v: T) -> T {
        if !self.theta.all_lanes_finite() || self.theta.val() < -1.0 || self.theta.val() > 1.0 {
            return T::from_f64(f64::NAN);
        }
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        self.eval_unchecked(u, v)
    }

    fn eval_unchecked(&self, u: T, v: T) -> T {
        let denom = T::one() - self.theta * (T::one() - u) * (T::one() - v);
        if denom.val() <= 0.0 {
            T::zero()
        } else {
            (u * v) / denom
        }
    }
}

/// Galambos extreme-value copula with parameter $\theta \ge 0$ (`QuantLib::GalambosCopula`):
/// $C(u, v) = u v \exp\big(((-\ln u)^{-\theta} + (-\ln v)^{-\theta})^{-1/\theta}\big)$.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GalambosCopula<T: Real> {
    pub theta: T,
}

impl<T: Real> GalambosCopula<T> {
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        if !self.theta.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if self.theta.val() < 0.0 {
            return Err(MathError::NotBracketed);
        }
        Ok(self.eval_unchecked(u, v))
    }

    pub fn cdf(&self, u: T, v: T) -> T {
        if !self.theta.all_lanes_finite() || self.theta.val() < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        self.eval_unchecked(u, v)
    }

    fn eval_unchecked(&self, u: T, v: T) -> T {
        if u.val() == 0.0 || v.val() == 0.0 {
            return T::zero();
        }
        if u.val() == 1.0 {
            return v;
        }
        if v.val() == 1.0 {
            return u;
        }
        let tv = self.theta.val();
        if tv == 0.0 {
            return u * v;
        }
        let x = -u.ln();
        let y = -v.ln();
        // When theta * max(|ln x|, |ln y|) is moderate, evaluate symmetrically so Dual2
        // diagonal Hessians at u == v have zero branch kink; for extreme theta off-diagonal,
        // factor min(x, y) to avoid overflow.
        let max_pow_arg = tv * x.val().ln().abs().max(y.val().ln().abs());
        let pickands_term = if max_pow_arg <= 200.0 {
            (x.pow(-self.theta) + y.pow(-self.theta)).pow(-T::one() / self.theta)
        } else {
            let (small, big) = if x.val() <= y.val() { (x, y) } else { (y, x) };
            let ratio = small / big;
            let q = ratio.pow(self.theta);
            small * (-q.ln_1p() / self.theta).exp()
        };
        u * v * pickands_term.exp()
    }
}

/// Hüsler–Reiss extreme-value copula with parameter $\theta \ge 0$ (`QuantLib::HuslerReissCopula`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HuslerReissCopula<T: Real> {
    pub theta: T,
}

impl<T: Real> HuslerReissCopula<T> {
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        check_unit_prob(u, v)?;
        if !self.theta.all_lanes_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if self.theta.val() < 0.0 {
            return Err(MathError::NotBracketed);
        }
        Ok(self.eval_unchecked(u, v))
    }

    pub fn cdf(&self, u: T, v: T) -> T {
        if !self.theta.all_lanes_finite() || self.theta.val() < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        self.eval_unchecked(u, v)
    }

    fn eval_unchecked(&self, u: T, v: T) -> T {
        if u.val() == 0.0 || v.val() == 0.0 {
            return T::zero();
        }
        if u.val() == 1.0 {
            return v;
        }
        if v.val() == 1.0 {
            return u;
        }
        if self.theta.val() == 0.0 {
            return u * v;
        }
        let neg_ln_u = -u.ln();
        let neg_ln_v = -v.ln();
        let half_theta_log = self.theta * (neg_ln_u / neg_ln_v).ln() * 0.5;
        let inv_theta = T::one() / self.theta;
        let p1 = (inv_theta + half_theta_log).norm_cdf();
        let p2 = (inv_theta - half_theta_log).norm_cdf();
        (-neg_ln_u * p1 - neg_ln_v * p2).exp()
    }
}

/// Marshall–Olkin shock-model copula with parameters $a_1, a_2 \ge 0$ (`QuantLib::MarshallOlkinCopula`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MarshallOlkinCopula<T: Real> {
    pub a1: T,
    pub a2: T,
}

impl<T: Real> MarshallOlkinCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        if !self.a1.all_lanes_finite()
            || !self.a2.all_lanes_finite()
            || self.a1.val() < 0.0
            || self.a2.val() < 0.0
        {
            return T::from_f64(f64::NAN);
        }
        let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
            return T::from_f64(f64::NAN);
        };
        if u.val() == 0.0 || v.val() == 0.0 {
            return T::zero();
        }
        let left = v * u.pow(T::one() - self.a1);
        let right = u * v.pow(T::one() - self.a2);
        left.min_val(right)
    }
}

// ============================================================================
// 2. Special Functions & Probability Distributions
// ============================================================================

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

/// Scaled gamma edge term $D(a, x) = \frac{x^a e^{-x}}{\Gamma(a + 1)}$ free of exponent
/// subtraction cancellation for all $a > 0, x > 0$ (including $a = 10^6$).
#[inline]
fn gamma_edge_d(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if a < 10.0 {
        (-x + a * x.ln() - libm::lgamma(a + 1.0)).exp()
    } else {
        let log_pref = -loader_bd0(a, x) - stirling_error(a);
        log_pref.exp() / (std::f64::consts::TAU * a).sqrt()
    }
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

    // Temme (1979) uniform asymptotic expansion for huge shape a > 1e5 near x ~ a.
    if a > 1.0e5 && (x - a).abs() <= 4.0 * a.sqrt() {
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
        let corr =
            (-0.5 * a * eta * eta).exp() / (std::f64::consts::TAU * a).sqrt() * (c0 + c1 / a);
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

fn lift_incomplete_gamma<T: Real>(a: T, x: T, upper: bool) -> Result<T, MathError> {
    if !a.all_lanes_finite() || !x.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    let av = a.val();
    let xv = x.val();
    let (p, q) = try_incomplete_gamma_pq_f64(av, xv)?;
    let val = if upper { q } else { p };
    let sgn = if upper { -1.0 } else { 1.0 };
    if xv == 0.0 {
        if !x.has_nonzero_derivative_lanes() && ql_ad::TapeScope::try_with_active(|_| ()).is_none()
        {
            return Ok(T::from_f64(val));
        }
        let (dp_dx0, d2p_dx2_0) = if (av - 1.0).abs() <= 1e-15 {
            (sgn, -sgn)
        } else if (av - 2.0).abs() <= 1e-15 {
            (0.0, sgn)
        } else {
            return Ok(T::from_f64(val));
        };
        let mut term = Jet2Term::<2>::zero();
        term.grad = [
            ScaledJetCoeff::from_f64(0.0),
            ScaledJetCoeff::from_f64(dp_dx0),
        ];
        term.hess = [
            [ScaledJetCoeff::from_f64(0.0), ScaledJetCoeff::from_f64(0.0)],
            [
                ScaledJetCoeff::from_f64(0.0),
                ScaledJetCoeff::from_f64(d2p_dx2_0),
            ],
        ];
        return Ok(T::lift_jet2(&[a, x], val, &term));
    }
    // dP/dx = (a / x) * D(a, x)
    let dp_dx = sgn * (av / xv) * gamma_edge_d(av, xv);
    let d2p_dx2 = dp_dx * ((av - 1.0) / xv - 1.0);

    let (dp_da, d2p_da2, d2p_dadx) = if a.has_nonzero_derivative_lanes()
        || ql_ad::TapeScope::try_with_active(|_| ()).is_some()
    {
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
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut term = Jet2Term::<2>::zero();
    term.grad = [
        ScaledJetCoeff::from_f64(dp_da),
        ScaledJetCoeff::from_f64(dp_dx),
    ];
    term.hess = [
        [
            ScaledJetCoeff::from_f64(d2p_da2),
            ScaledJetCoeff::from_f64(d2p_dadx),
        ],
        [
            ScaledJetCoeff::from_f64(d2p_dadx),
            ScaledJetCoeff::from_f64(d2p_dx2),
        ],
    ];
    Ok(T::lift_jet2(&[a, x], val, &term))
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
        if p == 0.0 && df > 0.0 {
            return Ok(0.0);
        }
        return Err(MathError::NotBracketed);
    }
    let a = 0.5 * df;
    // Initial guess: small-x power asymptotic in deep lower tail, Wilson-Hilferty otherwise.
    let z = crate::distributions::inv_norm_cdf_f64(p);
    let wh_term = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    let mut x = if wh_term > 0.1 {
        df * wh_term * wh_term * wh_term
    } else {
        let log_y = (p.ln() + libm::lgamma(a + 1.0)) / a;
        2.0 * log_y.exp().max(f64::MIN_POSITIVE)
    };
    x = x.max(f64::MIN_POSITIVE);

    // Safeguarded bracketed Halley / log-bisection steps on P(a, x/2) - p = 0.
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let p_scale = p.min(1.0 - p);
    for _ in 0..64 {
        let y = 0.5 * x;
        let (pv, qv) = try_incomplete_gamma_pq_f64(a, y)?;
        let err = if p <= 0.5 { pv - p } else { (1.0 - p) - qv };
        if err == 0.0 {
            return Ok(x);
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if err.abs() <= 4.0 * f64::EPSILON * p_scale {
            return Ok(x);
        }
        if hi.is_finite() && (hi - lo) <= 8.0 * f64::EPSILON * x.max(lo) {
            return Ok(x);
        }

        // PDF f(x) = 0.5 * (a / y) * D(a, y) = (a / x) * D(a, y)
        let pdf = (a / x) * gamma_edge_d(a, y);
        let x_next = if pdf > 0.0 && pdf.is_finite() {
            let step_n = err / pdf;
            let ratio = (a - 1.0) / x - 0.5;
            let denom_h = (1.0 - 0.5 * step_n * ratio).clamp(0.25, 4.0);
            let cand = x - step_n / denom_h;
            if cand > lo && cand < hi && cand.is_finite() {
                cand
            } else if hi.is_finite() {
                if lo > 0.0 && hi > 4.0 * lo {
                    (lo * hi).sqrt()
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                2.0 * x
            }
        } else if hi.is_finite() {
            if lo > 0.0 && hi > 4.0 * lo {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            }
        } else if err < 0.0 {
            2.0 * x
        } else {
            0.25 * x
        };

        let dx = (x_next - x).abs();
        x = x_next.max(f64::MIN_POSITIVE);
        if dx <= 8.0 * f64::EPSILON * x {
            return Ok(x);
        }
    }

    Ok(x)
}

/// Inverse central chi-square quantile function $F_{\chi^2_\nu}^{-1}(p)$ with exact AD jet.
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
    let Ok(x_star) = try_inv_chi_square_cdf_f64(p.val(), df.val()) else {
        return T::from_f64(f64::NAN);
    };
    let a = 0.5 * df.val();
    let y = 0.5 * x_star;
    let pdf = (a / x_star) * gamma_edge_d(a, y);
    if pdf <= 0.0 || !pdf.is_finite() {
        return T::from_f64(x_star);
    }
    let dx_dp = 1.0 / pdf;
    let f_prime_over_f = (a - 1.0) / x_star - 0.5;
    let d2x_dp2 = -f_prime_over_f * dx_dp * dx_dp;

    let (dx_ddf, d2x_ddf2, d2x_dpddf) = if df.has_nonzero_derivative_lanes()
        || ql_ad::TapeScope::try_with_active(|_| ()).is_some()
    {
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
        let dp_ddf = -dx_dp * (f_prime_over_f * d1 + f_df_over_f);
        (d1, d2, dp_ddf)
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut term = Jet2Term::<2>::zero();
    term.grad = [
        ScaledJetCoeff::from_f64(dx_dp),
        ScaledJetCoeff::from_f64(dx_ddf),
    ];
    term.hess = [
        [
            ScaledJetCoeff::from_f64(d2x_dp2),
            ScaledJetCoeff::from_f64(d2x_dpddf),
        ],
        [
            ScaledJetCoeff::from_f64(d2x_dpddf),
            ScaledJetCoeff::from_f64(d2x_ddf2),
        ],
    ];
    T::lift_jet2(&[p, df], x_star, &term)
}

/// Non-central chi-square density $f_{\chi^{\prime 2}}(x; \nu, \lambda)$ and its $x$-derivative
/// $\frac{\partial f}{\partial x}(x; \nu, \lambda)$, evaluated via mode-centered Poisson–Gamma
/// weights with zero underflow across arbitrarily large `ncp` and `x`.
fn noncentral_chi_square_pdf_and_dx_f64(x: f64, df: f64, ncp: f64) -> (f64, f64) {
    if x <= 0.0 || !x.is_finite() || df <= 0.0 || ncp < 0.0 {
        return (0.0, 0.0);
    }
    let y = 0.5 * x;
    let a = 0.5 * df;
    if ncp == 0.0 {
        let pdf = (a / x) * gamma_edge_d(a, y);
        let dpdf = pdf * ((a - 1.0) / x - 0.5);
        return (pdf, dpdf);
    }
    let lam = 0.5 * ncp;
    let k0_f = lam.floor();
    let k0 = k0_f as usize;
    let w0 = if k0 == 0 {
        (-lam).exp()
    } else {
        gamma_edge_d(k0_f, lam)
    };

    let eval_term = |k: usize| -> (f64, f64) {
        let ak = a + k as f64;
        // g_{df + 2k}(x) = (ak / x) * D(ak, y)
        let gk = (ak / x) * gamma_edge_d(ak, y);
        let dgk = gk * ((ak - 1.0) / x - 0.5);
        (gk, dgk)
    };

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

/// Exact non-central chi-square CDF $F(x; \nu, \lambda)$ in `f64` via Benton–Krishnamoorthy
/// mode-centered two-sided Poisson–Gamma summation with Chernoff tail bounds and refresh
/// guards (`QuantLib::NonCentralCumulativeChiSquareDistribution`).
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
    // If lam is so huge (> 1e12) that sqrt(lam) > 1e6, Sankaran/Cornish-Fisher normal limit
    // is accurate to < 1e-11 in O(1) time.
    if lam > 1.0e12 {
        return Ok(noncentral_chi_square_sankaran_cdf(x, df, ncp));
    }

    let k0_f = lam.floor();
    let k0 = k0_f as usize;
    let w0 = if k0 == 0 {
        (-lam).exp()
    } else {
        gamma_edge_d(k0_f, lam)
    };

    // Choose complementary Q-summation when y >= a + k0 so probabilities near 1 retain full digits
    // and forward recurrence Q_{k+1} = Q_k + G_k is purely additive!
    let use_upper_q = y >= a + k0_f;
    let (p0, q0) = try_incomplete_gamma_pq_f64(a + k0_f, y)?;
    let g0 = gamma_edge_d(a + k0_f, y);

    let max_steps = ((24.0 * lam.sqrt() + 500.0) as usize).min(2_000_000);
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

/// Non-central chi-square CDF $F_{\chi^{\prime 2}}(x; \text{df}, \text{ncp})$ with exact
/// first- and second-order AD (`Dual` / `Dual2` / `TapeVar`) sensitivities wrt `(x, df, ncp)`
/// for exact CEV & CIR pricing (`QuantLib::NonCentralCumulativeChiSquareDistribution`).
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
        || ncp.has_nonzero_derivative_lanes()
        || ql_ad::TapeScope::try_with_active(|_| ()).is_some();
    if !need_ad {
        return T::from_f64(val);
    }

    let (f0, df0_dx) = noncentral_chi_square_pdf_and_dx_f64(xv, dfv, ncpv);
    let (f2, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dfv + 2.0, ncpv);
    let (f4, _) = noncentral_chi_square_pdf_and_dx_f64(xv, dfv + 4.0, ncpv);

    let fx = f0;
    let fncp = -f2;
    let fxx = df0_dx;
    let fx_ncp = 0.5 * (f2 - f0);
    let fncp_ncp = 0.5 * (f2 - f4);

    let (fdf, fdf_df, fx_df, fdf_ncp) = if df.has_nonzero_derivative_lanes()
        || ql_ad::TapeScope::try_with_active(|_| ()).is_some()
    {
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

    let mut term = Jet2Term::<3>::zero();
    term.grad = [
        ScaledJetCoeff::from_f64(fx),
        ScaledJetCoeff::from_f64(fdf),
        ScaledJetCoeff::from_f64(fncp),
    ];
    term.hess = [
        [
            ScaledJetCoeff::from_f64(fxx),
            ScaledJetCoeff::from_f64(fx_df),
            ScaledJetCoeff::from_f64(fx_ncp),
        ],
        [
            ScaledJetCoeff::from_f64(fx_df),
            ScaledJetCoeff::from_f64(fdf_df),
            ScaledJetCoeff::from_f64(fdf_ncp),
        ],
        [
            ScaledJetCoeff::from_f64(fx_ncp),
            ScaledJetCoeff::from_f64(fdf_ncp),
            ScaledJetCoeff::from_f64(fncp_ncp),
        ],
    ];
    T::lift_jet2(&[x, df, ncp], val, &term)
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
    let sum1 = df + ncp;
    let sum2 = df + ncp * 2.0;
    let sum3 = df + ncp * 3.0;
    let h = T::one() - (sum1 * sum3 * 2.0) / (sum2 * sum2 * 3.0);
    let p = sum2 / (sum1 * sum1);
    let m = (h - T::one()) * (T::one() - h * 3.0);
    let num = (x / sum1).pow(h)
        - (T::one() + h * p * (h - T::one() - (T::from_f64(2.0) - h) * m * p * 0.5));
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

/// Poisson probability mass function $P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$
/// (`QuantLib::PoissonDistribution`), generic over `T: Real`.
pub fn poisson_pmf<T: Real>(k: u64, lambda: T) -> T {
    if !lambda.all_lanes_finite() || lambda.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    match k {
        0 => (-lambda).exp(),
        1 => lambda * (-lambda).exp(),
        2 => lambda * lambda * (-lambda).exp() * 0.5,
        _ => {
            if lambda.val() == 0.0 {
                T::zero()
            } else {
                (lambda.ln() * (k as f64) - lambda - T::from_f64(log_factorial_u64(k))).exp()
            }
        }
    }
}

/// Poisson cumulative distribution function $P(X \le k) = Q(k + 1, \lambda)$
/// (`QuantLib::CumulativePoissonDistribution`), generic over `T: Real`.
pub fn poisson_cdf<T: Real>(k: u64, lambda: T) -> T {
    if !lambda.all_lanes_finite() || lambda.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    if lambda.val() == 0.0 {
        return match k {
            0 => (-lambda).exp(),
            1 => (-lambda).exp() * (T::one() + lambda),
            2 => (-lambda).exp() * (T::one() + lambda + lambda * lambda * 0.5),
            _ => T::one(),
        };
    }
    incomplete_gamma_q(T::from_f64((k + 1) as f64), lambda)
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
    let Ok(ib) = try_incomplete_beta_f64(a, b, pv) else {
        return T::from_f64(f64::NAN);
    };
    let val = 1.0 - ib;
    // Exact derivatives wrt p: d/dp [1 - I_p(a, b)] = -p^{a-1} (1 - p)^{b-1} / B(a, b)
    let log_deriv = libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b)
        + (a - 1.0) * pv.ln()
        + (b - 1.0) * (-pv).ln_1p();
    let d1 = -log_deriv.exp();
    let d2 = d1 * ((a - 1.0) / pv - (b - 1.0) / (1.0 - pv));

    let mut term = Jet2Term::<1>::zero();
    term.grad = [ScaledJetCoeff::from_f64(d1)];
    term.hess = [[ScaledJetCoeff::from_f64(d2)]];
    T::lift_jet2(&[p], val, &term)
}

// ============================================================================
// 3. Modified Bessel Functions I_nu(x) & K_nu(x) (`ql/math/modifiedbessel.cpp`)
// ============================================================================

/// Reciprocal gamma $1 / \Gamma(z)$ valid for ALL real $z \in (-\infty, \infty)$
/// (including negative non-integers via Euler reflection $-\sin(\pi z)\Gamma(1 - z)/\pi$,
/// and exact $0$ at non-positive integer poles).
fn inv_tgamma_real(z: f64) -> f64 {
    if z <= 0.0 && z == z.floor() {
        return 0.0;
    }
    if z >= 0.5 {
        (-libm::lgamma(z)).exp()
    } else {
        // Gamma(z) * Gamma(1 - z) = pi / sin(pi * z)  =>  1 / Gamma(z) = sin(pi * z) * Gamma(1 - z) / pi
        let sin_pi_z = (std::f64::consts::PI * z).sin();
        if sin_pi_z == 0.0 {
            0.0
        } else {
            let log_g = libm::lgamma(1.0 - z);
            if log_g > 700.0 {
                sin_pi_z.signum() * f64::INFINITY
            } else {
                sin_pi_z * log_g.exp() / std::f64::consts::PI
            }
        }
    }
}

fn digamma_integer(m: usize) -> f64 {
    // Euler-Mascheroni constant gamma = -psi(1).
    let euler_mascheroni = f64::from_bits(0x3fe2_788c_fc6f_b619);
    let mut s = -euler_mascheroni;
    for j in 1..m {
        s += 1.0 / j as f64;
    }
    s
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

    if nu < 0.0 && x >= 2.0 {
        let anu = -nu;
        let i_pos = bessel_i_f64_impl(anu, x, exp_weighted)?;
        let sin_term = (std::f64::consts::PI * anu).sin();
        if sin_term == 0.0 {
            return Ok(i_pos);
        }
        let k_pos = bessel_k_f64_impl(anu, x, exp_weighted)?;
        return Ok(i_pos + (2.0 / std::f64::consts::PI) * sin_term * k_pos);
    }

    let cutoff = 25.0 + 0.5 * nu.abs();
    if x < cutoff {
        let half_x = 0.5 * x;
        let y = half_x * half_x;
        if nu >= 0.0 {
            let log_pref =
                nu * half_x.ln() - libm::lgamma(1.0 + nu) - if exp_weighted { x } else { 0.0 };
            if log_pref < -745.0 {
                return Ok(0.0);
            }
            let mut sum = 1.0_f64;
            let mut b_k = 1.0_f64;
            for k in 1..1000_usize {
                let denom = k as f64 * (k as f64 + nu);
                b_k *= y / denom;
                sum += b_k;
                if b_k <= sum * f64::EPSILON {
                    return Ok(log_pref.exp() * sum);
                }
            }
            Err(MathError::MaxIterations)
        } else {
            let inv_g = inv_tgamma_real(1.0 + nu);
            let alpha = half_x.powf(nu) * inv_g;
            let mut sum = alpha;
            let mut b_k = alpha;
            for k in 1..1000_usize {
                let denom = k as f64 * (k as f64 + nu);
                b_k *= y / denom;
                sum += b_k;
                if k as f64 > nu.abs() + 2.0 && b_k.abs() <= sum.abs() * f64::EPSILON {
                    let w = if exp_weighted { (-x).exp() } else { 1.0 };
                    return Ok(sum * w);
                }
            }
            Err(MathError::MaxIterations)
        }
    } else {
        // Hankel asymptotic expansion for large x >= 13 + 0.5 * |nu|.
        let mu = 4.0 * nu * nu;
        let mut na_k = 1.0;
        let mut da_k = 1.0;
        let mut sign = 1.0;
        let mut s1 = 1.0;
        let mut prev_abs = f64::INFINITY;
        for k in 1..40_usize {
            sign = -sign;
            let odd = 2.0 * k as f64 - 1.0;
            na_k *= mu - odd * odd;
            da_k *= 8.0 * k as f64 * x;
            let a_k = na_k / da_k;
            let cur_abs = a_k.abs();
            if k as f64 > nu.abs() + 2.0 && cur_abs > prev_abs {
                break;
            }
            s1 += sign * a_k;
            if cur_abs <= f64::EPSILON * s1.abs() {
                break;
            }
            prev_abs = cur_abs;
        }
        let pref = 1.0 / (std::f64::consts::TAU * x).sqrt();
        let w1 = if exp_weighted { 1.0 } else { x.exp() };
        Ok(pref * w1 * s1)
    }
}

fn bessel_k_integer_f64_impl(n: usize, x: f64, exp_weighted: bool) -> Result<f64, MathError> {
    let half = 0.5 * x;
    let y = half * half;

    let mut sum1 = 0.0;
    if n > 0 {
        // (1/2) (x/2)^{-n} sum_{k=0}^{n-1} ((n - k - 1)! / k!) (-x^2 / 4)^k
        let mut log_coeff = log_factorial_u64((n - 1) as u64);
        let mut log_k_fact = 0.0;
        let mut minus_y_pow = 1.0;
        for k in 0..n {
            if k > 0 {
                log_k_fact += (k as f64).ln();
                log_coeff -= ((n - k) as f64).ln();
                minus_y_pow *= -y;
            }
            sum1 += (log_coeff - log_k_fact).exp() * minus_y_pow;
        }
        sum1 *= 0.5 * half.powi(-(n as i32));
    }

    let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
    let i_n = bessel_i_f64_impl(n as f64, x, false)?;
    let sum2 = sign * half.ln() * i_n;

    let mut sum3 = 0.0;
    let mut y_pow = 1.0;
    let mut k_fact = 1.0;
    let mut nk_fact = 1.0;
    for j in 1..=n {
        nk_fact *= j as f64;
    }
    for k in 0..1000_usize {
        if k > 0 {
            k_fact *= k as f64;
            nk_fact *= (n + k) as f64;
            y_pow *= y;
        }
        let term =
            (digamma_integer(k + 1) + digamma_integer(n + k + 1)) * y_pow / (k_fact * nk_fact);
        sum3 += term;
        if k > 2 && term.abs() <= sum3.abs() * f64::EPSILON {
            break;
        }
    }
    sum3 *= -sign * 0.5 * half.powi(n as i32);

    let w = if exp_weighted { (-x).exp() } else { 1.0 };
    Ok((sum1 + sum2 + sum3) * w)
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
        let scaled_k = if n == 0 {
            km0_scaled
        } else {
            let mut km_prev = km0_scaled;
            let mut km_curr = km0_scaled * (mu + x + 0.5 - h) / x;
            for j in 1..n {
                let km_next = km_prev + (2.0 * (mu + j as f64) / x) * km_curr;
                km_prev = km_curr;
                km_curr = km_next;
            }
            km_curr
        };
        let exp_factor = if exp_weighted {
            (-2.0 * x).exp()
        } else {
            (-x).exp()
        };
        return Ok(scaled_k * exp_factor);
    }

    let nearest = (anu + 0.5).floor();
    if (anu - nearest).abs() < 1e-8 && nearest <= 100.0 {
        return bessel_k_integer_f64_impl(nearest as usize, x, exp_weighted);
    }

    let i_minus = bessel_i_f64_impl(-anu, x, exp_weighted)?;
    let i_plus = bessel_i_f64_impl(anu, x, exp_weighted)?;
    Ok(std::f64::consts::FRAC_PI_2 * (i_minus - i_plus) / (std::f64::consts::PI * anu).sin())
}

/// Modified Bessel function of the first kind $I_\nu(x)$ (`QuantLib::modifiedBesselFunction_i`),
/// generic over `T: Real` with exact closed-form `Dual` / `Dual2` jets wrt $x$.
pub fn modified_bessel_i<T: Real>(nu: f64, x: T) -> T {
    if !nu.is_finite() || !x.all_lanes_finite() || x.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    let xv = x.val();
    let Ok(val) = bessel_i_f64_impl(nu, xv, false) else {
        return T::from_f64(f64::NAN);
    };
    let need_ad =
        x.has_nonzero_derivative_lanes() || ql_ad::TapeScope::try_with_active(|_| ()).is_some();
    if !need_ad || xv == 0.0 {
        return T::from_f64(val);
    }
    // Exact recurrence identities:
    // I_nu'(x) = 0.5 * (I_{nu-1}(x) + I_{nu+1}(x))
    // I_nu''(x) = 0.25 * (I_{nu-2}(x) + 2*I_nu(x) + I_{nu+2}(x))
    let im1 = bessel_i_f64_impl(nu - 1.0, xv, false).unwrap_or(f64::NAN);
    let ip1 = bessel_i_f64_impl(nu + 1.0, xv, false).unwrap_or(f64::NAN);
    let im2 = bessel_i_f64_impl(nu - 2.0, xv, false).unwrap_or(f64::NAN);
    let ip2 = bessel_i_f64_impl(nu + 2.0, xv, false).unwrap_or(f64::NAN);
    let d1 = 0.5 * (im1 + ip1);
    let d2 = 0.25 * (im2 + 2.0 * val + ip2);

    let mut term = Jet2Term::<1>::zero();
    term.grad = [ScaledJetCoeff::from_f64(d1)];
    term.hess = [[ScaledJetCoeff::from_f64(d2)]];
    T::lift_jet2(&[x], val, &term)
}

/// Modified Bessel function of the second kind $K_\nu(x)$ (`QuantLib::modifiedBesselFunction_k`),
/// generic over `T: Real` with exact closed-form `Dual` / `Dual2` jets wrt $x$.
pub fn modified_bessel_k<T: Real>(nu: f64, x: T) -> T {
    if !nu.is_finite() || !x.all_lanes_finite() || x.val() <= 0.0 {
        return if x.all_lanes_finite() && x.val() == 0.0 && nu.is_finite() {
            T::from_f64(f64::INFINITY)
        } else {
            T::from_f64(f64::NAN)
        };
    }
    let xv = x.val();
    let Ok(val) = bessel_k_f64_impl(nu, xv, false) else {
        return T::from_f64(f64::NAN);
    };
    let need_ad =
        x.has_nonzero_derivative_lanes() || ql_ad::TapeScope::try_with_active(|_| ()).is_some();
    if !need_ad {
        return T::from_f64(val);
    }
    // Exact recurrence identities:
    // K_nu'(x) = -0.5 * (K_{nu-1}(x) + K_{nu+1}(x))
    // K_nu''(x) = 0.25 * (K_{nu-2}(x) + 2*K_nu(x) + K_{nu+2}(x))
    let km1 = bessel_k_f64_impl(nu - 1.0, xv, false).unwrap_or(f64::NAN);
    let kp1 = bessel_k_f64_impl(nu + 1.0, xv, false).unwrap_or(f64::NAN);
    let km2 = bessel_k_f64_impl(nu - 2.0, xv, false).unwrap_or(f64::NAN);
    let kp2 = bessel_k_f64_impl(nu + 2.0, xv, false).unwrap_or(f64::NAN);
    let d1 = -0.5 * (km1 + kp1);
    let d2 = 0.25 * (km2 + 2.0 * val + kp2);

    let mut term = Jet2Term::<1>::zero();
    term.grad = [ScaledJetCoeff::from_f64(d1)];
    term.hess = [[ScaledJetCoeff::from_f64(d2)]];
    T::lift_jet2(&[x], val, &term)
}

/// Exponentially weighted modified Bessel function $e^{-x} I_\nu(x)$
/// (`QuantLib::modifiedBesselFunction_i_exponentiallyWeighted`).
pub fn modified_bessel_i_exp_weighted<T: Real>(nu: f64, x: T) -> T {
    if !nu.is_finite() || !x.all_lanes_finite() || x.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    let xv = x.val();
    let Ok(val) = bessel_i_f64_impl(nu, xv, true) else {
        return T::from_f64(f64::NAN);
    };
    let need_ad =
        x.has_nonzero_derivative_lanes() || ql_ad::TapeScope::try_with_active(|_| ()).is_some();
    if !need_ad || xv == 0.0 {
        return T::from_f64(val);
    }
    let im1 = bessel_i_f64_impl(nu - 1.0, xv, true).unwrap_or(f64::NAN);
    let ip1 = bessel_i_f64_impl(nu + 1.0, xv, true).unwrap_or(f64::NAN);
    let im2 = bessel_i_f64_impl(nu - 2.0, xv, true).unwrap_or(f64::NAN);
    let ip2 = bessel_i_f64_impl(nu + 2.0, xv, true).unwrap_or(f64::NAN);
    // d/dx [e^{-x} I_nu] = e^{-x} (I_nu' - I_nu), d^2/dx^2 = e^{-x} (I_nu'' - 2*I_nu' + I_nu)
    let di = 0.5 * (im1 + ip1);
    let d2i = 0.25 * (im2 + 2.0 * val + ip2);
    let d1 = di - val;
    let d2 = d2i - 2.0 * di + val;

    let mut term = Jet2Term::<1>::zero();
    term.grad = [ScaledJetCoeff::from_f64(d1)];
    term.hess = [[ScaledJetCoeff::from_f64(d2)]];
    T::lift_jet2(&[x], val, &term)
}

/// Exponentially weighted modified Bessel function $e^{-x} K_\nu(x)$
/// (`QuantLib::modifiedBesselFunction_k_exponentiallyWeighted`).
pub fn modified_bessel_k_exp_weighted<T: Real>(nu: f64, x: T) -> T {
    if !nu.is_finite() || !x.all_lanes_finite() || x.val() <= 0.0 {
        return T::from_f64(f64::NAN);
    }
    let xv = x.val();
    let Ok(val) = bessel_k_f64_impl(nu, xv, true) else {
        return T::from_f64(f64::NAN);
    };
    let need_ad =
        x.has_nonzero_derivative_lanes() || ql_ad::TapeScope::try_with_active(|_| ()).is_some();
    if !need_ad {
        return T::from_f64(val);
    }
    let km1 = bessel_k_f64_impl(nu - 1.0, xv, true).unwrap_or(f64::NAN);
    let kp1 = bessel_k_f64_impl(nu + 1.0, xv, true).unwrap_or(f64::NAN);
    let km2 = bessel_k_f64_impl(nu - 2.0, xv, true).unwrap_or(f64::NAN);
    let kp2 = bessel_k_f64_impl(nu + 2.0, xv, true).unwrap_or(f64::NAN);
    let dk = -0.5 * (km1 + kp1);
    let d2k = 0.25 * (km2 + 2.0 * val + kp2);
    let d1 = dk - val;
    let d2 = d2k - 2.0 * dk + val;

    let mut term = Jet2Term::<1>::zero();
    term.grad = [ScaledJetCoeff::from_f64(d1)];
    term.hess = [[ScaledJetCoeff::from_f64(d2)]];
    T::lift_jet2(&[x], val, &term)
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
    mean_val: f64,
    s2: f64,
    s3: f64,
    s4: f64,
    min_val: f64,
    max_val: f64,
    downside_target: f64,
    downside_count: usize,
    downside_weight_sum: f64,
    downside_s2: f64,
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
            mean_val: 0.0,
            s2: 0.0,
            s3: 0.0,
            s4: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            downside_target: 0.0,
            downside_count: 0,
            downside_weight_sum: 0.0,
            downside_s2: 0.0,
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
        if !value.is_finite() || !weight.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if weight < 0.0 {
            return Err(MathError::NotBracketed);
        }
        self.count += 1;
        if value < self.min_val {
            self.min_val = value;
        }
        if value > self.max_val {
            self.max_val = value;
        }

        if weight > 0.0 {
            let w_old = self.weight_sum;
            let w_new = w_old + weight;
            let delta = value - self.mean_val;
            let delta_w = (weight / w_new) * delta;
            let term1 = w_old * delta_w;

            // Update 4th, 3rd, 2nd central sums in descending order (Pébay 2008).
            let delta2 = delta * delta;
            let ratio_w2 = (w_old * w_old - w_old * weight + weight * weight) / (w_new * w_new);
            self.s4 += term1 * delta * delta2 * ratio_w2 + 6.0 * delta_w * delta_w * self.s2
                - 4.0 * delta_w * self.s3;
            self.s3 += term1 * delta2 * ((w_old - weight) / w_new) - 3.0 * delta_w * self.s2;
            self.s2 += term1 * delta;
            self.mean_val += delta_w;
            self.weight_sum = w_new;
        }

        if value < self.downside_target {
            self.downside_count += 1;
            if weight > 0.0 {
                let d = value - self.downside_target;
                self.downside_weight_sum += weight;
                self.downside_s2 += weight * d * d;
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
        Ok(self.mean_val)
    }

    pub fn variance(&self) -> Result<f64, MathError> {
        if self.count <= 1 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let n = self.count as f64;
        Ok((n / (n - 1.0)) * (self.s2 / self.weight_sum))
    }

    pub fn standard_deviation(&self) -> Result<f64, MathError> {
        Ok(self.variance()?.sqrt())
    }

    pub fn error_estimate(&self) -> Result<f64, MathError> {
        let var = self.variance()?;
        Ok((var / self.count as f64).sqrt())
    }

    pub fn skewness(&self) -> Result<f64, MathError> {
        if self.count <= 2 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let sigma = self.standard_deviation()?;
        if sigma <= 0.0 {
            return Err(MathError::Singular);
        }
        let n = self.count as f64;
        let m3 = self.s3 / self.weight_sum;
        Ok((m3 / (sigma * sigma * sigma)) * (n / (n - 1.0)) * (n / (n - 2.0)))
    }

    /// Fisher sample excess kurtosis matching `QuantLib::IncrementalStatistics::kurtosis()`.
    pub fn excess_kurtosis(&self) -> Result<f64, MathError> {
        if self.count <= 3 || self.weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let m2 = self.s2 / self.weight_sum;
        if m2 <= 0.0 {
            return Err(MathError::Singular);
        }
        let m4 = self.s4 / self.weight_sum;
        let n = self.count as f64;
        let r1 = (n - 1.0) / (n - 2.0);
        let r2 = (n + 1.0) / (n - 3.0);
        let r3 = (n - 1.0) / (n - 3.0);
        Ok(((m4 / (m2 * m2)) * r2 - 3.0 * r3) * r1)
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

    pub fn downside_variance(&self) -> Result<f64, MathError> {
        if self.downside_count <= 1 || self.downside_weight_sum <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let nd = self.downside_count as f64;
        Ok((nd / (nd - 1.0)) * (self.downside_s2 / self.downside_weight_sum))
    }

    pub fn downside_deviation(&self) -> Result<f64, MathError> {
        Ok(self.downside_variance()?.sqrt())
    }

    /// Downside semi-deviation below the configured target (`0.0` by default).
    pub fn semi_deviation(&self) -> Result<f64, MathError> {
        self.downside_deviation()
    }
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

fn double_ft_real(x: &[f64]) -> Vec<f64> {
    let n_data = x.len();
    // Match QuantLib FastFourierTransform::min_order(nData) + 1 => >= 2 * next_power_of_two(nData).
    let m = n_data.next_power_of_two() << 1;
    let mut buf = vec![Cplx { re: 0.0, im: 0.0 }; m];
    for (i, &xi) in x.iter().enumerate() {
        buf[i].re = xi;
    }
    radix2_fft_in_place(&mut buf);
    for z in &mut buf {
        let norm_sq = z.re * z.re + z.im * z.im;
        *z = Cplx {
            re: norm_sq,
            im: 0.0,
        };
    }
    radix2_fft_in_place(&mut buf);
    let inv_m = 1.0 / m as f64;
    buf.into_iter().map(|z| z.re * inv_m).collect()
}

fn remove_mean_vec(x: &[f64]) -> (f64, Vec<f64>) {
    let mut mean = 0.0_f64;
    for (idx, &xi) in x.iter().enumerate() {
        let n = (idx + 1) as f64;
        mean = (mean * (n - 1.0) + xi) / n;
    }
    let centered = x.iter().map(|&xi| xi - mean).collect();
    (mean, centered)
}

/// Non-circular lag inner products $c_k = \sum_{i=0}^{N-1-k} x_i x_{i+k}$ for $k = 0 \dots \text{max\_lag}$
/// via zero-padded FFT (`QuantLib::convolutions`).
pub fn convolutions(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    if x.is_empty() || max_lag >= x.len() {
        return Err(MathError::NotBracketed);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let ft = double_ft_real(x);
    Ok(ft[..=max_lag].to_vec())
}

/// Unbiased lag autocovariances $\gamma_k = \frac{1}{N - k} \sum_{i=0}^{N-1-k} x_i x_{i+k}$
/// assuming `x` is already zero-centered (`QuantLib::autocovariances` 3-arg overload).
pub fn autocovariances_centered(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    let conv = convolutions(x, max_lag)?;
    let n = x.len();
    Ok(conv
        .into_iter()
        .enumerate()
        .map(|(k, ck)| ck / (n - k) as f64)
        .collect())
}

/// Sample mean and unbiased lag autocovariances `(mean, acov[0..=max_lag])` via FFT,
/// matching `QuantLib::autocovariances(begin, end, out, maxLag, reuse)`.
pub fn autocovariances(x: &[f64], max_lag: usize) -> Result<(f64, Vec<f64>), MathError> {
    if x.is_empty() || max_lag >= x.len() {
        return Err(MathError::NotBracketed);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let (mean, centered) = remove_mean_vec(x);
    let acov = autocovariances_centered(&centered, max_lag)?;
    Ok((mean, acov))
}

/// Unbiased autocorrelations assuming `x` is already zero-centered (`QuantLib::autocorrelations`).
///
/// Note: following `QuantLib::autocorrelations` (`ql/math/autocovariance.hpp`), element `0`
/// is the unbiased sample variance $\frac{1}{N - 1}\sum x_i^2$, and elements `1..=max_lag`
/// are $\gamma_k / \gamma_0$. Use [`normalized_autocorrelations`] when `r[0] == 1.0` is desired.
pub fn autocorrelations_centered(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    if x.len() <= 1 || max_lag >= x.len() {
        return Err(MathError::NotBracketed);
    }
    let conv = convolutions(x, max_lag)?;
    let n = x.len() as f64;
    let var_biased = conv[0] / n;
    if var_biased <= 0.0 || !var_biased.is_finite() {
        return Err(MathError::Singular);
    }
    let mut out = Vec::with_capacity(max_lag + 1);
    out.push(conv[0] / (n - 1.0));
    for (k, &ck) in conv.iter().enumerate().skip(1) {
        out.push(ck / (var_biased * (n - k as f64)));
    }
    Ok(out)
}

/// Sample mean and QuantLib-convention unbiased autocorrelations `(mean, acorf[0..=max_lag])`
/// where `acorf[0]` is the unbiased sample variance and `acorf[k]` ($k \ge 1$) is the lag-$k$
/// autocorrelation (`QuantLib::autocorrelations`).
pub fn autocorrelations(x: &[f64], max_lag: usize) -> Result<(f64, Vec<f64>), MathError> {
    if x.len() <= 1 || max_lag >= x.len() {
        return Err(MathError::NotBracketed);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let (mean, centered) = remove_mean_vec(x);
    let acorf = autocorrelations_centered(&centered, max_lag)?;
    Ok((mean, acorf))
}

/// Normalized lag autocorrelations `r[0..=max_lag]` with `r[0] == 1.0` and `r[k] = acov[k] / acov[0]`.
pub fn normalized_autocorrelations(x: &[f64], max_lag: usize) -> Result<Vec<f64>, MathError> {
    let (_, mut acorf) = autocorrelations(x, max_lag)?;
    acorf[0] = 1.0;
    Ok(acorf)
}
