//! Rebonato ABCD instantaneous volatility, analytical covariance/variance integrals,
//! L-BFGS-B + IFT ATM volatility calibration, and `AbcdAtmVolCurve`.
//!
//! References:
//! - Riccardo Rebonato, *Modern Pricing of Interest-Rate Derivatives*, Princeton University Press (2002).
//! - QuantLib `ql/math/abcdmathfunction.{hpp,cpp}`, `ql/termstructures/volatility/abcd.{hpp,cpp}`,
//!   `ql/termstructures/volatility/abcdcalibration.{hpp,cpp}`, and
//!   `ql/experimental/volatility/abcdatmvolcurve.{hpp,cpp}`.

use crate::forward_and_varswap::unit_mean;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::scaled_math::{mul_ratio, scaled_exp, scaled_sqrt};
use ql_math::{LbfgsbConfig, LbfgsbError, minimize_lbfgsb};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AbcdError {
    #[error("invalid ABCD parameters: {0}")]
    InvalidParameters(&'static str),
    #[error("invalid integration or time bounds: {0}")]
    InvalidBounds(&'static str),
    #[error("invalid ABCD calibration inputs: {0}")]
    InvalidCalibrationInput(&'static str),
    #[error("ABCD L-BFGS-B optimization failed: {0}")]
    OptimizationFailed(String),
}

fn checked_value<T: Real>(evaluate: impl FnOnce() -> Result<T, AbcdError>) -> Result<T, AbcdError> {
    TapeScope::rollback_on_err(|| {
        let value = evaluate()?;
        if !value.all_lanes_finite() {
            return Err(AbcdError::InvalidParameters("non-finite ABCD result"));
        }
        Ok(value)
    })
}

/// Computes $\frac{1}{\text{hi} - \text{lo}}\int_{\text{lo}}^{\text{hi}} (c_0 + c_1 x + c_2 x^2) e^{-r x}\,dx$
/// smoothly across $\text{hi} \to \text{lo}$ and $r \to 0$ for `f64`, `Dual`, `Dual2`, and `TapeVar`.
#[inline]
fn exp_poly_mean<T: Real>(c0: T, c1: T, c2: T, rate: T, lo: T, hi: T) -> T {
    use ql_math::ou_moments::{INV_FACTORIAL, decay_ratio, lift_maclaurin};
    // Shift to the left endpoint. M_j(x) = integral_0^1 u^j exp(-x u) du.
    // Small x uses the moment series for both value and curvature. For
    // large x integrate by parts in time units to avoid squaring dt.
    const M: [[f64; 27]; 2] = {
        let mut m = [[0.; 27]; 2];
        let mut i = 0;
        while i < 27 {
            m[0][i] = INV_FACTORIAL[i] / (i + 2) as f64;
            m[1][i] = INV_FACTORIAL[i] / (i + 3) as f64;
            i += 1;
        }
        m
    };
    let dt = hi - lo;
    let x = rate * dt;
    let q0 = c0 + (c1 + c2 * lo) * lo;
    let q1 = c1 + c2 * lo * 2.;
    let m0 = decay_ratio(x);
    let sum = if x.val() <= 1. {
        let m1 = lift_maclaurin(-x, &M[0]);
        let m2 = lift_maclaurin(-x, &M[1]);
        q0 * m0 + (q1 * dt) * m1 + (c2 * dt) * dt * m2
    } else {
        let e = (-x).exp();
        let m1 = (m0 - e) / rate;
        let m2 = (m1 * 2. - dt * e) / rate;
        q0 * m0 + q1 * m1 + c2 * m2
    };
    (-rate * lo).exp() * sum
}

// An exact binary rescaling preserves cancellation in a+d while avoiding
// an intermediate square outside the exponent range.
fn binary_unit(magnitude: f64) -> f64 {
    if magnitude == 0. || (1e-100..=1e100).contains(&magnitude) {
        1.
    } else {
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
    }
}

/// Rebonato's instantaneous volatility functional form $\sigma(u) = [a + b u] e^{-c u} + d$ for $u = T - t \ge 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbcdFunction<T: Real = f64> {
    pub a: T,
    pub b: T,
    pub c: T,
    pub d: T,
}

impl Default for AbcdFunction<f64> {
    fn default() -> Self {
        Self {
            a: -0.06,
            b: 0.17,
            c: 0.54,
            d: 0.17,
        }
    }
}

impl<T: Real> AbcdFunction<T> {
    /// Validates $a + d > 0$, $c > 0$, $d \ge 0$, and non-negativity at any interior stationary minimum ($b < 0$).
    pub fn validate(a: T, b: T, c: T, d: T) -> Result<(), AbcdError> {
        if ![a, b, c, d].iter().all(Real::all_lanes_finite) {
            return Err(AbcdError::InvalidParameters(
                "all ABCD parameters and derivative lanes must be finite",
            ));
        }
        if c.val() <= 0.0 {
            return Err(AbcdError::InvalidParameters("c must be strictly positive"));
        }
        if d.val() < 0.0 {
            return Err(AbcdError::InvalidParameters("d must be non-negative"));
        }
        if a.val() + d.val() <= 0.0 {
            return Err(AbcdError::InvalidParameters(
                "short-term volatility a + d must be strictly positive",
            ));
        }
        if b.val() < 0. {
            // At the minimum x = c u = 1 - c a / b, require
            // d >= (−b/c) exp(−x), independently of the volatility unit.
            let x = 1. - mul_ratio(c.val(), a.val(), b.val());
            if x > 0. {
                let bound = (-b.val() / c.val()) * (-x).exp();
                let violated = if d.val() == 0. {
                    true
                } else if x < 650.
                    && bound.is_normal()
                    && (d.val() - bound).abs() > 64. * f64::EPSILON * (1. + x) * bound
                {
                    d.val() < bound
                } else {
                    // Resolve the sign before rounding the stationary point
                    // or its minimum to a single binary64 increment.
                    let [a, b, c, d] = [a, b, c, d].map(|v| Wide::from_f64(v.val()));
                    (d + (b / c) * scaled_exp(c * a / b - Wide::from_f64(1.))).hi < 0.
                };
                if violated {
                    return Err(AbcdError::InvalidParameters(
                        "negative instantaneous volatility at interior stationary point",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn new(a: T, b: T, c: T, d: T) -> Result<Self, AbcdError> {
        Self::validate(a, b, c, d)?;
        Ok(Self { a, b, c, d })
    }

    #[inline]
    pub fn coefficients(&self) -> [T; 4] {
        [self.a, self.b, self.c, self.d]
    }

    // Keep exp(−cu) with the cash terms until their exponents cancel.
    // Only the relative change in the decay is needed on the tape.
    fn decay(&self, u: T, h: T) -> (Wide, T) {
        let exponent =
            -Wide::from_f64(self.c.val()) * (Wide::from_f64(u.val()) + Wide::from_f64(h.val()));
        let scale = scaled_exp(exponent);
        if scale.is_zero() {
            return (scale, T::one());
        }
        let x = self.c * (u + h);
        (scale, (T::from_f64(x.val()) - x).exp())
    }

    // At remaining time u + h write f = d + (A + Bh) exp(−ch).
    fn shifted(&self, u: T) -> Self {
        let (e, risk) = self.decay(u, T::zero());
        Self {
            a: T::sum_products(&[(e, [self.a, risk, T::one()]), (e, [self.b, u, risk])]),
            b: T::sum_products(&[(e, [self.b, risk])]),
            ..*self
        }
    }

    fn transient(&self, u: T) -> [T; 2] {
        let line = self.shifted(u);
        [line.a, mul_ratio(line.b, T::one(), self.c)]
    }

    // Keep a quadrature offset separate near a stationary minimum.
    // Rounding u + h can otherwise consume most of the residual.
    fn scaled_eval(&self, u: T, h: T) -> T {
        let (e, risk) = self.decay(u, h);
        let one = T::one();
        T::sum_products(&[
            (e, [self.a, risk, one]),
            (e, [self.b, u, risk]),
            (e, [self.b, h, risk]),
            (Wide::from_f64(1.), [self.d, one, one]),
        ])
    }

    /// Evaluates $f(u) = [a + b u] e^{-c u} + d$ for $u \ge 0$, and $0$ for $u < 0$.
    #[inline]
    pub fn eval(&self, u: T) -> T {
        self.eval_offset(u, T::zero())
    }

    fn eval_offset(&self, base: T, h: T) -> T {
        let u = base + h;
        if u.val() < 0.0 {
            return T::zero();
        }
        if self.c.val() * u.val() > 650. || !(self.a.val() + self.b.val() * u.val()).is_finite() {
            return self.scaled_eval(base, h);
        }
        let x = self.c * u;
        let decay = (-x).exp();
        let raw = (self.a + self.b * u) * decay + self.d;
        if raw.val().abs() > 0.25 * self.d.val() {
            return raw;
        }
        if self.b.val() < 0. {
            return if raw.val().abs() < 0.01 * (1. + x.val()) * self.d.val() {
                self.scaled_eval(base, h)
            } else {
                raw
            };
        }
        // In the cancellation region a<0, so these primals add.
        (self.a + self.d) + (self.b * u) * decay + self.a * (-x).exp_m1()
    }

    /// Short-term instantaneous volatility $f(0) = a + d$.
    #[inline]
    pub fn short_term_volatility(&self) -> T {
        self.a + self.d
    }

    /// Long-term asymptotic instantaneous volatility $\lim_{u \to \infty} f(u) = d$.
    #[inline]
    pub fn long_term_volatility(&self) -> T {
        self.d
    }

    /// First derivative $f'(u) = [(b - c a) - c b u] e^{-c u}$ for $u \ge 0$.
    #[inline]
    pub fn derivative(&self, u: T) -> T {
        if u.val() < 0.0 {
            return T::zero();
        }
        let x = self.c.val() * u.val();
        let ca = self.c.val() * self.a.val();
        let bx = self.b.val() * x;
        let scale = self.b.val().abs() + ca.abs() + bx.abs();
        if x <= 600. && (self.b.val() - ca - bx).abs() > 0.01 * scale {
            let x = self.c * u;
            return (self.b - self.c * self.a - self.b * x) * (-x).exp();
        }
        let (e, risk) = self.decay(u, T::zero());
        let one = T::one();
        T::sum_products(&[
            (e, [self.b, risk, one, one]),
            (-e, [self.c, self.a, risk, one]),
            (-e, [self.c, self.b, u, risk]),
        ])
    }

    /// Time-to-maturity $u^* \in [0, \infty]$ at which $f(u)$ attains its supremum on $[0, \infty)$.
    pub fn maximum_location(&self) -> f64 {
        let (a, b, c) = (self.a.val(), self.b.val(), self.c.val());
        if b <= 0.0 {
            if a >= 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            ((Wide::from_f64(b) - Wide::from_f64(c) * a) / b / c)
                .to_f64()
                .max(0.)
        }
    }

    /// Supremum $\sup_{u \ge 0} f(u)$ on $[0, \infty)$.
    pub fn maximum_volatility(&self) -> T {
        if self.b.val() > 0.0 {
            // x = c u* is finite even when the peak time overflows.
            let x = T::one() - mul_ratio(self.c, self.a, self.b);
            if x.val() > 0.0 {
                return mul_ratio(self.b, (-x).exp(), self.c) + self.d;
            }
            return self.a + self.d;
        }
        if self.maximum_location() == 0.0 {
            self.a + self.d
        } else {
            self.d
        }
    }

    /// Definite integral $\int_{t_1}^{t_2} f(u)\,du$ for $0 \le t_1 \le t_2$.
    pub fn definite_integral(&self, t1: T, t2: T) -> Result<T, AbcdError> {
        if !t1.all_lanes_finite() || !t2.all_lanes_finite() || t1.val() > t2.val() {
            return Err(AbcdError::InvalidBounds(
                "definite_integral requires finite t1 <= t2",
            ));
        }
        Self::validate(self.a, self.b, self.c, self.d)?;
        checked_value(|| {
            let lo = t1.max_val(T::zero());
            let hi = t2.max_val(T::zero());
            let dt = hi - lo;
            if dt.val() == 0.0 && !dt.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let base = lo;
            let (f, lo, hi) = if self.c.val() * lo.val() > 250. {
                (self.shifted(lo), T::zero(), dt)
            } else {
                (*self, lo, hi)
            };
            if f.c.val() * dt.val() > 1e100 {
                let [a, b] = f.transient(lo);
                let rate = mul_ratio(T::one(), T::from_f64(f.c.val()), f.c);
                let inv = Wide::from_f64(1.) / f.c.val();
                return Ok(T::sum_products(&[
                    (Wide::from_f64(1.), [f.d, dt]),
                    (inv, [a, rate]),
                    (inv, [b, rate]),
                ]));
            }
            let poly = exp_poly_mean(f.a, f.b, T::zero(), f.c, lo, hi);
            let mean = poly + f.d;
            let cancelled = mean.val().abs() < 0.125 * (poly.val().abs() + f.d.val().abs());
            Ok(dt
                * if cancelled && f.c.val() * dt.val() <= 4.0 {
                    unit_mean(16, |x| self.eval_offset(base, dt * x))
                } else {
                    mean
                })
        })
    }

    /// Instantaneous volatility $f(T - u)$ at calendar time $u$ for a rate fixing at $T$.
    #[inline]
    pub fn instantaneous_volatility(&self, u: T, t_fixing: T) -> T {
        self.eval(t_fixing - u)
    }

    /// Instantaneous variance $f(T - u)^2$ at calendar time $u$ for a rate fixing at $T$.
    #[inline]
    pub fn instantaneous_variance(&self, u: T, t_fixing: T) -> T {
        let v = self.eval(t_fixing - u);
        v * v
    }

    /// Instantaneous covariance $f(T - u) f(S - u)$ at calendar time $u$ between $T$- and $S$-fixing rates.
    #[inline]
    pub fn instantaneous_covariance(&self, u: T, t_fixing: T, s_fixing: T) -> T {
        self.eval(t_fixing - u) * self.eval(s_fixing - u)
    }

    // Anchor at the interval end. ut and us are the remaining fixing
    // times, dt is the integration length in the same time units.
    fn mean_product_valid(
        &self,
        other: &Self,
        dt: T,
        ut: T,
        us: T,
        integrand: impl Fn(f64) -> T,
    ) -> T {
        let endpoint = |f: &Self, u: T| {
            let z = (-f.c * u).exp();
            ((f.a + f.b * u) * z, f.b * z)
        };
        let ((at, bt), (as_, bs)) = (endpoint(self, ut), endpoint(other, us));
        let term_d2 = self.d * other.d;
        let cross = exp_poly_mean(
            at * other.d + as_ * self.d,
            bt * other.d + bs * self.d,
            T::zero(),
            self.c,
            T::zero(),
            dt,
        );
        let quad = exp_poly_mean(
            at * as_,
            at * bs + as_ * bt,
            bt * bs,
            self.c * 2.0,
            T::zero(),
            dt,
        );
        let mean = term_d2 + cross + quad;
        let norm = term_d2.val().abs() + cross.val().abs() + quad.val().abs();
        if mean.val().abs() < 0.125 * norm && self.c.val() * dt.val() <= 4.0 {
            unit_mean(16, integrand)
        } else {
            mean
        }
    }

    // A slope's contribution scales with time. Normalize both units
    // before forming b², which can overflow even with b*dt near zero.
    fn scaled_mean_product(&self, lo: T, hi: T, t: T, s: T) -> (T, f64, f64) {
        let (dt, ut, us) = (hi - lo, t - hi, s - hi);
        // FastTwoSum residuals of the remaining fixing times. A small
        // anchor error matters at a near-zero stationary minimum.
        let tails = [
            (t.val() - ut.val()) - hi.val(),
            (s.val() - us.val()) - hi.val(),
        ];
        // Distant fixings can be on very different volatility scales.
        // Absorb the starting exponential before scaling each leg.
        let shifted = self.c.val() * ut.val().max(us.val()) > 250.;
        let span = if shifted {
            dt.val()
        } else {
            t.val().max(s.val()) - lo.val()
        };
        let time = binary_unit(if span == 0. {
            1. / self.b.val().abs().max(1.)
        } else {
            span.min(1. / self.c.val())
        });
        let scale = |f: &Self| {
            let unit = binary_unit(
                f.a.val()
                    .abs()
                    .max((f.b.val() * time).abs())
                    .max(f.d.val().abs()),
            );
            let scaled = if unit == 1. && time == 1. {
                *f
            } else {
                Self {
                    a: f.a / unit,
                    b: f.b * time / unit,
                    c: f.c * time,
                    d: f.d / unit,
                }
            };
            (scaled, unit)
        };
        if shifted {
            let (left, u) = scale(&self.shifted(ut));
            let (right, v) = scale(&self.shifted(us));
            // The shifted intercept may round to exactly −d at a trough.
            // Re-evaluate the original function at each quadrature node.
            let mean = left.mean_product_valid(&right, dt / time, T::zero(), T::zero(), |x| {
                let h = dt * x;
                (self.eval_offset(ut, h + tails[0]) / u) * (self.eval_offset(us, h + tails[1]) / v)
            });
            return (mean, u, v);
        }
        let (f, unit) = scale(self);
        let (dt, ut, us, tails) = if time == 1. {
            (dt, ut, us, tails)
        } else {
            (dt / time, ut / time, us / time, tails.map(|t| t / time))
        };
        let mean = f.mean_product_valid(&f, dt, ut, us, |x| {
            let h = dt * x;
            f.eval_offset(ut, h + tails[0]) * f.eval_offset(us, h + tails[1])
        });
        (mean, unit, unit)
    }

    // For extreme horizons the upper exponential terms vanish even
    // after finite cash scaling. Integrate in z before dividing by time.
    // The first three moments against exp(−2z) are 1/2, 1/4 and 1/4.
    #[cold]
    fn long_product(&self, dt: T, ut: T, us: T, rms_time: Option<T>) -> T {
        let [a, b] = self.transient(ut);
        let [p, q] = self.transient(us);
        let w = Wide::from_f64;
        let denom = rms_time.map_or(1., Real::val);
        let inv = w(1.) / self.c.val() / denom;
        let unit = if rms_time.is_some() {
            let peak = a.val().abs().max(b.val().abs());
            binary_unit(self.d.val().abs().max((scaled_sqrt(inv) * peak).to_f64()))
        } else {
            1.
        };
        let d = self.d;
        let r = mul_ratio(T::one(), T::from_f64(self.c.val()), self.c);
        let k = inv / unit / unit;
        let integral = T::sum_products(&[
            (w(1.) / denom / unit / unit, [d, d, dt]),
            (k, [d, a, r]),
            (k, [d, b, r]),
            (k, [d, p, r]),
            (k, [d, q, r]),
            (k * 0.5, [a, p, r]),
            (k * 0.25, [a, q, r]),
            (k * 0.25, [b, p, r]),
            (k * 0.25, [b, q, r]),
        ]);
        if let Some(time) = rms_time {
            mul_ratio(integral, T::from_f64(denom), time).sqrt() * unit
        } else {
            integral
        }
    }

    fn rms_valid(&self, lo: T, hi: T, fixing: T) -> T {
        let end = hi.min_val(fixing);
        if self.c.val() * (end.val() - lo.val()) > 1e100 {
            return self.long_product(end - lo, fixing - end, fixing - end, Some(hi - lo));
        }
        let (mean, unit, _) = self.scaled_mean_product(lo, end, fixing, fixing);
        if !mean.all_lanes_finite() {
            return mean;
        }
        let root = mean.max_val(T::zero()).sqrt() * unit;
        if hi.val() > fixing.val() {
            root * ((end - lo).sqrt() / (hi - lo).sqrt())
        } else {
            root
        }
    }

    /// Integrated product $\int_{t_1}^{t_2} f(T - u) f(S - u)\,du$ on $0 \le t_1 \le t_2 \le \min(T, S)$.
    fn integrated_product_valid(&self, lo: T, hi: T, t_fixing: T, s_fixing: T) -> T {
        let dt = hi - lo;
        if self.c.val() * dt.val() > 1e100 {
            return self.long_product(dt, t_fixing - hi, s_fixing - hi, None);
        }
        if dt.val() <= 0.0
            && !dt.has_nonzero_derivative_lanes()
            && ql_ad::TapeScope::try_with_active(|_| ()).is_none()
        {
            return T::zero();
        }
        let (mean, u, v) = self.scaled_mean_product(lo, hi, t_fixing, s_fixing);
        if u == 1. && v == 1. {
            dt * mean
        } else {
            T::sum_products(&[(Wide::from_f64(u) * v, [dt, mean])])
        }
    }

    /// Primitive $\int_0^t f(T - u) f(S - u)\,du$ matching QuantLib `AbcdFunction::primitive(t, T, S)`.
    pub fn primitive(&self, t: T, t_fixing: T, s_fixing: T) -> T {
        if t.val() < 0.0 || t_fixing.val() < t.val() || s_fixing.val() < t.val() {
            return T::zero();
        }
        self.integrated_product_valid(T::zero(), t, t_fixing, s_fixing)
    }

    /// Integrated covariance $\int_{t_1}^{t_2} f(T - u) f(S - u)\,du$ between $T$- and $S$-fixing rates.
    pub fn covariance(&self, t1: T, t2: T, t_fixing: T, s_fixing: T) -> Result<T, AbcdError> {
        if ![t1, t2, t_fixing, s_fixing]
            .iter()
            .all(Real::all_lanes_finite)
            || t1.val() < 0.0
            || t1.val() > t2.val()
        {
            return Err(AbcdError::InvalidBounds(
                "covariance requires finite 0 <= t1 <= t2",
            ));
        }
        Self::validate(self.a, self.b, self.c, self.d)?;
        let cutoff = t_fixing.min_val(s_fixing);
        if t1.val() > cutoff.val() {
            return Ok(T::zero());
        }
        let hi = t2.min_val(cutoff);
        checked_value(|| Ok(self.integrated_product_valid(t1, hi, t_fixing, s_fixing)))
    }

    /// Integrated Black variance $\int_{t_{\min}}^{t_{\max}} f(T - u)^2\,du$ of the $T$-fixing rate.
    pub fn variance(&self, t_min: T, t_max: T, t_fixing: T) -> Result<T, AbcdError> {
        self.covariance(t_min, t_max, t_fixing, t_fixing)
    }

    /// RMS Black volatility $\sqrt{\frac{1}{t_{\max} - t_{\min}} \int_{t_{\min}}^{t_{\max}} f(T - u)^2\,du}$.
    pub fn volatility(&self, t_min: T, t_max: T, t_fixing: T) -> Result<T, AbcdError> {
        if ![t_min, t_max, t_fixing].iter().all(Real::all_lanes_finite) || t_min.val() < 0.0 {
            return Err(AbcdError::InvalidBounds(
                "volatility requires finite non-negative times",
            ));
        }
        if t_max.val() < t_min.val() {
            return Err(AbcdError::InvalidBounds("t_max must be >= t_min"));
        }
        Self::validate(self.a, self.b, self.c, self.d)?;
        if t_min.val() > t_fixing.val() {
            return Ok(T::zero());
        }
        checked_value(|| Ok(self.rms_valid(t_min, t_max, t_fixing)))
    }
}

/// Black ATM volatility $\sigma_{\text{Black}}(u) = \sqrt{\frac{1}{u} \int_0^u f(u - s)^2\,ds}$ at expiry $u$.
pub fn abcd_black_volatility<T: Real>(u: T, a: T, b: T, c: T, d: T) -> Result<T, AbcdError> {
    AbcdFunction::new(a, b, c, d)?.volatility(T::zero(), u, u)
}

#[inline]
fn abcd_model_vol_unchecked<T: Real>(u: f64, a: T, b: T, c: T, d: T) -> T {
    if u <= 0.0 {
        return a + d;
    }
    let u_t = T::from_f64(u);
    let fn_t = AbcdFunction { a, b, c, d };
    fn_t.rms_valid(T::zero(), u_t, u_t)
}

#[inline]
fn stationary_violation_penalty<T: Real>(a: T, b: T, c: T, d: T) -> T {
    if b.val() >= 0. {
        return T::zero();
    }
    let t_star = T::one() / c - a / b;
    if t_star.val() <= 0.0 {
        return T::zero();
    }
    let f_min = (b / c) * (-c * t_star).exp() + d;
    if f_min.val() >= 0.0 {
        T::zero()
    } else {
        let neg = -f_min;
        neg * neg * neg * neg * 1e6
    }
}

/// Configuration for [`AbcdCalibration`].
#[derive(Debug, Clone, PartialEq)]
pub struct AbcdCalibrationConfig {
    pub a_guess: f64,
    pub b_guess: f64,
    pub c_guess: f64,
    pub d_guess: f64,
    pub a_is_fixed: bool,
    pub b_is_fixed: bool,
    pub c_is_fixed: bool,
    pub d_is_fixed: bool,
    pub vega_weighted: bool,
    pub lbfgsb: LbfgsbConfig,
}

impl Default for AbcdCalibrationConfig {
    fn default() -> Self {
        Self {
            a_guess: -0.06,
            b_guess: 0.17,
            c_guess: 0.54,
            d_guess: 0.17,
            a_is_fixed: false,
            b_is_fixed: false,
            c_is_fixed: false,
            d_is_fixed: false,
            vega_weighted: false,
            lbfgsb: LbfgsbConfig {
                lower: Vec::new(),
                upper: Vec::new(),
                memory: 12,
                projected_gradient_tol: 1e-8,
                relative_f_tol: 1e-13,
                max_iterations: 2_000,
                max_line_search: 40,
                armijo_c1: 1e-4,
                wolfe_c2: 0.9,
            },
        }
    }
}

impl AbcdCalibrationConfig {
    pub fn with_vega_weighted(mut self, vega_weighted: bool) -> Self {
        self.vega_weighted = vega_weighted;
        self
    }

    pub fn with_guesses(mut self, a: f64, b: f64, c: f64, d: f64) -> Self {
        self.a_guess = a;
        self.b_guess = b;
        self.c_guess = c;
        self.d_guess = d;
        self
    }

    pub fn with_fixed(mut self, a: bool, b: bool, c: bool, d: bool) -> Self {
        self.a_is_fixed = a;
        self.b_is_fixed = b;
        self.c_is_fixed = c;
        self.d_is_fixed = d;
        self
    }
}

// Integrate f(u) ∂f(u)/∂θ when differentiating the stationarity condition.
fn vol_partials<T: Real>(t: f64, f: AbcdFunction<T>, vol: T) -> [T; 4] {
    let AbcdFunction { a, b, c, d } = f;
    let x = c * t;
    let grad = if x.val() <= 4. {
        // Also accurate when a + d or the initial slope nearly cancels.
        let gl = ql_math::quadrature::gauss_legendre(16);
        let mut g = [T::zero(); 4];
        for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
            let u = (1. + node) * 0.5 * t;
            let v = f.eval(T::from_f64(u)) * (weight * 0.5);
            let va = v * (-c * u).exp();
            g[0] += va;
            g[1] += va * u;
            g[2] -= va * u * (a + b * u);
            g[3] += v;
        }
        g
    } else {
        let q = ql_math::ou_moments::exponential_moments(x);
        let r = ql_math::ou_moments::exponential_moments(x * 2.);
        let moment = |i: usize| d * q[i] + a * r[i] + b * (r[i + 1] * t);
        let db = moment(1) * t;
        [
            moment(0),
            db,
            -a * db - b * t * (moment(2) * t),
            d + a * q[0] + b * (q[1] * t),
        ]
    };
    grad.map(|v| v / vol)
}

fn unpack_parameters<T: Real>(
    initial: [f64; 4],
    values: &[T],
    slots: &[usize],
    short_vol: bool,
) -> [T; 4] {
    let mut params = initial.map(T::from_f64);
    for (&slot, &x) in slots.iter().zip(values) {
        params[slot] = x;
    }
    if short_vol {
        params[0] -= params[3];
    }
    params
}

// Factor the physical free parameters (a,b,c,d), even when the optimizer
// used (a+d,b,c,d). The quote columns retain the caller's order.
fn calibration_system(
    params: [f64; 4],
    slots: &[usize],
    times: &[f64],
    vols: &[f64],
    weights: &[f64],
    vega_weighted: bool,
) -> Option<(IftSystemSensitivity, bool)> {
    let p = slots.len();
    let n = times.len();
    let mut seeded = params.map(Dual2::<4>::from_value);
    for (k, &slot) in slots.iter().enumerate() {
        seeded[slot] = Dual2::variable(params[slot], k);
    }
    let [a, b, c, d] = seeded;
    let mut exact = n == p;
    let mut loss = Dual2::<4>::zero();
    let mut jac = DMatrix::zeros(p, p);
    let mut jq = DMatrix::zeros(p, n);
    for i in 0..n {
        let diff = abcd_model_vol_unchecked(times[i], a, b, c, d) - vols[i];
        exact &= weights[i].is_normal() && diff.val.abs() <= 64. * f64::EPSILON * vols[i];
        loss += diff * diff * (0.5 * weights[i]);
        let slope = if vega_weighted {
            0.25 * vols[i] * times[i]
        } else {
            0.
        };
        for r in 0..p {
            if exact {
                jac[(r, i)] = diff.d1[r];
            }
            jq[(r, i)] = -weights[i] * (1. + slope * diff.val) * diff.d1[r];
        }
    }
    let h = DMatrix::from_fn(p, p, |r, c| loss.d2[r][c]);
    if exact {
        // The root equations have the same solution without squaring
        // the Jacobian's condition number. Preserve identifiability checks.
        if !crate::surface::check_loss_curvature(&h, p).ok()? {
            return None;
        }
        let s = IftSystemSensitivity::new(jac.transpose(), -DMatrix::identity(p, p));
        return s.lu.is_invertible().then_some((s, true));
    }
    if vega_weighted {
        // Differentiating normalized vega weights couples every quote to
        // the weighted loss gradient, d log(vega_i)/dq_i = -q_i t_i / 4.
        for i in 0..n {
            let slope = weights[i] * 0.25 * vols[i] * times[i];
            for r in 0..p {
                jq[(r, i)] += slope * loss.d1[r];
            }
        }
    }
    crate::surface::smile_sensitivity(h, jq, p)
        .ok()
        .map(|s| (s, false))
}

fn vega_weights<T: Real>(times: &[f64], vols: &[T]) -> Result<Vec<T>, AbcdError> {
    // The common Gaussian normalization cancels. Subtract the largest
    // log-weight first so a strip of small vegas can still be normalized.
    let mut weights = Vec::with_capacity(times.len());
    let mut peak = f64::NEG_INFINITY;
    for (&t, &v) in times.iter().zip(vols) {
        let z = v * (0.5 * t.sqrt());
        let log_weight = z * -0.5 * z;
        if !log_weight.all_lanes_finite() {
            return Err(AbcdError::InvalidCalibrationInput("non-finite log vega"));
        }
        peak = peak.max(log_weight.val());
        weights.push(log_weight);
    }
    let mut sum = T::zero();
    for w in &mut weights {
        *w = (*w - peak).exp();
        sum += *w;
    }
    for w in &mut weights {
        *w /= sum;
        if !w.all_lanes_finite() {
            return Err(AbcdError::InvalidCalibrationInput("non-finite vega weight"));
        }
    }
    Ok(weights)
}

// A large final correction to the parameters can cancel almost entirely
// in the query. Project the remaining residuals onto the query directly.
#[derive(Debug, Clone)]
struct AbcdProjection<T: Real> {
    before_correction: AbcdFunction<T>,
    residuals: [T; 4],
    slots: Vec<usize>,
    system: IftSystemSensitivity,
}

/// Constrained ABCD volatility calibrator using `ql_math::minimize_lbfgsb` with exact IFT/AD lifting.
#[derive(Debug, Clone)]
pub struct AbcdCalibration<T: Real = f64> {
    times: Vec<f64>,
    black_vols: Vec<T>,
    weights: Vec<T>,
    a: T,
    b: T,
    c: T,
    d: T,
    config: AbcdCalibrationConfig,
    converged: bool,
    identified: bool,
    projection: Option<Box<AbcdProjection<T>>>,
    iterations: usize,
}

impl<T: Real> AbcdCalibration<T> {
    /// Fits $(a, b, c, d)$ to `(times, black_vols)` with default unweighted configuration.
    pub fn fit(times: &[f64], black_vols: &[T], vega_weighted: bool) -> Result<Self, AbcdError> {
        Self::fit_with_config(
            times,
            black_vols,
            AbcdCalibrationConfig::default().with_vega_weighted(vega_weighted),
        )
    }

    /// Fits $(a, b, c, d)$ to `(times, black_vols)` using `ql_math::minimize_lbfgsb` and lifts sensitivities to `T`.
    pub fn fit_with_config(
        times: &[f64],
        black_vols: &[T],
        config: AbcdCalibrationConfig,
    ) -> Result<Self, AbcdError> {
        TapeScope::rollback_on_err(|| Self::fit_inner(times, black_vols, config))
    }

    fn fit_inner(
        times: &[f64],
        black_vols: &[T],
        config: AbcdCalibrationConfig,
    ) -> Result<Self, AbcdError> {
        if times.is_empty() || times.len() != black_vols.len() {
            return Err(AbcdError::InvalidCalibrationInput(
                "times and black_vols must be non-empty and have matching lengths",
            ));
        }
        if times.iter().any(|&t| !t.is_finite() || t <= 0.0) {
            return Err(AbcdError::InvalidCalibrationInput(
                "expiry times must be finite and strictly positive",
            ));
        }
        if black_vols
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() <= 0.0)
        {
            return Err(AbcdError::InvalidCalibrationInput(
                "market Black volatilities must be finite and strictly positive",
            ));
        }
        AbcdFunction::validate(
            config.a_guess,
            config.b_guess,
            config.c_guess,
            config.d_guess,
        )?;

        let n = times.len();
        let weights: Vec<T> = if config.vega_weighted {
            vega_weights(times, black_vols)?
        } else {
            vec![T::from_f64(1.0 / n as f64); n]
        };

        // If all 4 parameters are fixed, validate and return directly without optimization.
        if config.a_is_fixed && config.b_is_fixed && config.c_is_fixed && config.d_is_fixed {
            return Ok(Self {
                times: times.to_vec(),
                black_vols: black_vols.to_vec(),
                weights,
                a: T::from_f64(config.a_guess),
                b: T::from_f64(config.b_guess),
                c: T::from_f64(config.c_guess),
                d: T::from_f64(config.d_guess),
                config,
                converged: true,
                identified: false,
                projection: None,
                iterations: 0,
            });
        }

        let vols_f64: Vec<f64> = black_vols.iter().map(|v| v.val()).collect();
        let weights_f64: Vec<f64> = weights.iter().map(|w| w.val()).collect();

        // Map free optimization vector x <-> (a, b, c, d):
        // When both a and d are free, use s = a + d in [1e-6, 10.0] and d in [0.0, 10.0] (with a = s - d)
        // so the linear constraint a + d > 0 is an exact coordinate box bound!
        let use_short_vol_coord = !config.a_is_fixed && !config.d_is_fixed;
        let free_flags = [
            !config.a_is_fixed,
            !config.b_is_fixed,
            !config.c_is_fixed,
            !config.d_is_fixed,
        ];
        let mut active_slots = Vec::with_capacity(4);
        let mut lower = Vec::with_capacity(4);
        let mut upper = Vec::with_capacity(4);

        for (slot, &is_free) in free_flags.iter().enumerate() {
            if !is_free {
                continue;
            }
            active_slots.push(slot);
            match slot {
                0 => {
                    if use_short_vol_coord {
                        lower.push(1e-6);
                        upper.push(10.0);
                    } else {
                        // d is fixed at d_guess; require a >= -d_guess + 1e-6.
                        lower.push(-config.d_guess + 1e-6);
                        upper.push(10.0);
                    }
                }
                1 => {
                    lower.push(-10.0);
                    upper.push(10.0);
                }
                2 => {
                    lower.push(1e-5);
                    upper.push(50.0);
                }
                3 => {
                    if use_short_vol_coord {
                        lower.push(0.0);
                        upper.push(10.0);
                    } else {
                        // a is fixed at a_guess; require d >= max(0.0, -a_guess + 1e-6).
                        lower.push(0.0_f64.max(-config.a_guess + 1e-6));
                        upper.push(10.0);
                    }
                }
                _ => unreachable!(),
            }
        }

        let coordinates =
            |a: f64, b: f64, c: f64, d: f64| [if use_short_vol_coord { a + d } else { a }, b, c, d];
        let initial = coordinates(
            config.a_guess,
            config.b_guess,
            config.c_guess,
            config.d_guess,
        );
        let pack = |params: [f64; 4]| active_slots.iter().map(|&i| params[i]).collect::<Vec<_>>();
        let unpack_f64 =
            |x: &[f64]| unpack_parameters(initial, x, &active_slots, use_short_vol_coord);

        let mut lbfgs_cfg = config.lbfgsb.clone();
        lbfgs_cfg.lower = lower.clone();
        lbfgs_cfg.upper = upper.clone();

        let eval_obj = |x: &[f64]| -> Result<(f64, Vec<f64>), LbfgsbError> {
            let m = x.len();
            let mut xd = Vec::with_capacity(m);
            for (i, &xi) in x.iter().enumerate() {
                xd.push(Dual::<4>::variable(xi, i));
            }
            let [a, b, c, d] = unpack_parameters(initial, &xd, &active_slots, use_short_vol_coord);
            let mut loss = stationary_violation_penalty(a, b, c, d);
            for i in 0..n {
                let diff = abcd_model_vol_unchecked(times[i], a, b, c, d) - vols_f64[i];
                loss += diff * diff * (0.5 * weights_f64[i]);
            }
            let grad: Vec<f64> = loss.d.iter().copied().take(m).collect();
            Ok((loss.val, grad))
        };

        let run_trial = |start_x: Vec<f64>| {
            minimize_lbfgsb(&start_x, &lbfgs_cfg, eval_obj).or_else(|err| {
                if matches!(err, LbfgsbError::LineSearchFailed) {
                    let mut relaxed = lbfgs_cfg.clone();
                    relaxed.projected_gradient_tol = relaxed.projected_gradient_tol.max(1e-6);
                    relaxed.relative_f_tol = relaxed.relative_f_tol.max(1e-10);
                    ql_math::minimize_projected_lbfgs(&start_x, &relaxed, eval_obj)
                } else {
                    Err(err)
                }
            })
        };

        let x0 = pack(initial);
        let mut best_res =
            run_trial(x0).map_err(|e| AbcdError::OptimizationFailed(e.to_string()))?;

        // Multi-start refinement when initial L-BFGS-B stops in a flat c-valley.
        if best_res.objective > 1e-11 && !config.c_is_fixed {
            let mean_v = vols_f64.iter().sum::<f64>() / (n as f64);
            let first_v = vols_f64[0];
            let last_v = vols_f64[n - 1];
            for &(c_try, b_try) in &[(0.25, 0.10), (0.80, 0.20), (2.00, 0.05), (0.50, -0.05)] {
                let d_try = last_v.max(1e-4);
                let a_try = if config.a_is_fixed {
                    config.a_guess
                } else {
                    (first_v - d_try).max(-d_try + 1e-4)
                };
                let d_adj = if config.d_is_fixed {
                    config.d_guess
                } else {
                    d_try.max(-a_try + 1e-4)
                };
                let b_adj = if config.b_is_fixed {
                    config.b_guess
                } else {
                    b_try * mean_v.max(0.1) / 0.2
                };
                if AbcdFunction::validate(a_try, b_adj, c_try, d_adj).is_ok()
                    && let Ok(cand) = run_trial(pack(coordinates(a_try, b_adj, c_try, d_adj)))
                    && cand.objective < best_res.objective
                {
                    best_res = cand;
                }
            }
        }

        let mut x_star = best_res.solution;
        let converged = best_res.converged || best_res.objective <= 1e-14;
        let iterations = best_res.iterations;

        // A short tenor can have a tiny gradient even a full parameter unit away
        // from the optimum. Stop on the Newton step in parameter units.
        let m_free = active_slots.len();
        let interior =
            |x: &[f64]| (0..m_free).all(|k| x[k] > lower[k] + 1e-9 && x[k] < upper[k] - 1e-9);
        let mut identified = false;
        if interior(&x_star) {
            let loss_at = |x: &[f64]| {
                let seed: Vec<_> = x
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| Dual2::<4>::variable(v, i))
                    .collect();
                let [a, b, c, d] =
                    unpack_parameters(initial, &seed, &active_slots, use_short_vol_coord);
                let mut loss = Dual2::<4>::zero();
                for i in 0..n {
                    let diff = abcd_model_vol_unchecked(times[i], a, b, c, d) - vols_f64[i];
                    loss += diff * diff * (0.5 * weights_f64[i]);
                }
                loss
            };
            let mut obj_j = loss_at(&x_star);
            for _ in 0..8 {
                let h = DMatrix::from_fn(m_free, m_free, |i, j| obj_j.d2[i][j]);
                let scale = h.amax();
                let lu = h.lu();
                if lu.lu_internal().diagonal().amin() <= 64. * f64::EPSILON * scale {
                    break;
                }
                let Some(delta) = lu.solve(&DVector::from_column_slice(&obj_j.d1[..m_free])) else {
                    break;
                };
                if delta
                    .iter()
                    .zip(&x_star)
                    .all(|(step, x)| step.abs() <= 16. * f64::EPSILON * (1. + x.abs()))
                {
                    break;
                }
                let grad_norm = obj_j.d1[..m_free]
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                let mut trial = x_star.clone();
                for k in 0..m_free {
                    trial[k] = (x_star[k] - delta[k]).clamp(lower[k] + 1e-9, upper[k] - 1e-9);
                }
                let [a_t, b_t, c_t, d_t] = unpack_f64(&trial);
                if AbcdFunction::validate(a_t, b_t, c_t, d_t).is_ok()
                    && let Ok((f_new, g_new)) = eval_obj(&trial)
                {
                    let new_gnorm = g_new.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    if new_gnorm < grad_norm || f_new < obj_j.val {
                        x_star = trial;
                        obj_j = loss_at(&x_star);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if converged && interior(&x_star) {
                let h = DMatrix::from_fn(m_free, m_free, |i, j| obj_j.d2[i][j]);
                identified = crate::surface::check_loss_curvature(&h, m_free).map_err(|_| {
                    AbcdError::OptimizationFailed(
                        "invalid curvature at ABCD stationary point".into(),
                    )
                })? && n >= m_free;
            }
        }

        let [a_0, b_0, c_0, d_0] = unpack_f64(&x_star);
        AbcdFunction::validate(a_0, b_0, c_0, d_0)?;

        let base = [a_0, b_0, c_0, d_0];
        let mut params = base.map(T::from_f64);
        let mut projection = None;
        if black_vols.iter().any(Real::has_nonzero_derivative_lanes) {
            if !identified {
                return Err(AbcdError::OptimizationFailed(
                    "ABCD quote sensitivities require an identified interior optimum".into(),
                ));
            }
            let singular =
                || AbcdError::OptimizationFailed("singular ABCD quote sensitivity".into());
            let (system, exact) = calibration_system(
                base,
                &active_slots,
                times,
                &vols_f64,
                &weights_f64,
                config.vega_weighted,
            )
            .ok_or_else(singular)?;
            let j = system.jacobian_dtheta_dq();
            for (k, &slot) in active_slots.iter().enumerate() {
                for (i, &q) in black_vols.iter().enumerate() {
                    params[slot] += (q - q.val()) * j[(k, i)];
                }
            }
            let [a, b, c, d] = params;
            let mut before_correction = AbcdFunction { a, b, c, d };
            let mut gradient = [T::zero(); 4];
            if T::needs_second_order() {
                let inverse = system
                    .lu
                    .solve(&DMatrix::identity(m_free, m_free))
                    .ok_or_else(singular)?;
                // First order is already in params. The fixed inverse
                // recovers one further order from each new residual.
                for _ in 1..T::derivative_order() {
                    let [a, b, c, d] = params;
                    before_correction = AbcdFunction { a, b, c, d };
                    gradient.fill(T::zero());
                    for i in 0..n {
                        let v = abcd_model_vol_unchecked(times[i], a, b, c, d);
                        let diff = v - black_vols[i];
                        if exact {
                            gradient[i] = diff;
                        } else {
                            let grad = vol_partials(times[i], before_correction, v);
                            for (k, &slot) in active_slots.iter().enumerate() {
                                gradient[k] += diff * weights[i] * grad[slot];
                            }
                        }
                    }
                    for (k, &slot) in active_slots.iter().enumerate() {
                        for l in 0..m_free {
                            params[slot] -= (gradient[l] - gradient[l].val()) * inverse[(k, l)];
                        }
                    }
                }
            }
            if exact {
                projection = Some(Box::new(AbcdProjection {
                    before_correction,
                    residuals: gradient,
                    slots: active_slots,
                    system,
                }));
            }
        }
        let [a_t, b_t, c_t, d_t] = params;
        AbcdFunction::validate(a_t, b_t, c_t, d_t)?;

        Ok(Self {
            times: times.to_vec(),
            black_vols: black_vols.to_vec(),
            weights,
            a: a_t,
            b: b_t,
            c: c_t,
            d: d_t,
            config,
            converged,
            identified,
            projection,
            iterations,
        })
    }

    #[inline]
    pub fn a(&self) -> T {
        self.a
    }

    #[inline]
    pub fn b(&self) -> T {
        self.b
    }

    #[inline]
    pub fn c(&self) -> T {
        self.c
    }

    #[inline]
    pub fn d(&self) -> T {
        self.d
    }

    #[inline]
    pub fn converged(&self) -> bool {
        self.converged
    }

    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    #[inline]
    pub fn abcd_function(&self) -> AbcdFunction<T> {
        AbcdFunction {
            a: self.a,
            b: self.b,
            c: self.c,
            d: self.d,
        }
    }

    /// Evaluates calibrated ABCD Black ATM volatility at maturity `t >= 0`.
    pub fn value(&self, t: T) -> Result<T, AbcdError> {
        let Some(p) = &self.projection else {
            return self.abcd_function().volatility(T::zero(), t, t);
        };
        checked_value(|| {
            let f = p.before_correction;
            let mut v = f.volatility(T::zero(), t, t)?;
            if let Some(i) = self.times.iter().position(|&x| x == t.val()) {
                // The fitted quote jet is the identity here. Preserve a
                // moving expiry's slope, curvature and mixed derivatives.
                let q = self.black_vols[i];
                let mut at = (q - q.val()) + v.val();
                if t.has_nonzero_derivative_lanes() {
                    let frozen = T::from_f64(t.val());
                    at += v - f.volatility(T::zero(), frozen, frozen)?;
                }
                return Ok(at);
            }
            if T::needs_second_order() {
                let mut seed = f.coefficients().map(|x| Dual::<4>::from_value(x.val()));
                for (i, &slot) in p.slots.iter().enumerate() {
                    seed[slot] = Dual::variable(seed[slot].val, i);
                }
                let [a, b, c, d] = seed;
                let grad = abcd_model_vol_unchecked(t.val(), a, b, c, d).d;
                let weights = p.system.vjp(&grad[..p.slots.len()]);
                for (&residual, w) in p.residuals.iter().zip(weights) {
                    v -= (residual - residual.val()) * w;
                }
            }
            Ok(v)
        })
    }

    /// Multiplicative pillar adjustment factors $k_i = \sigma_i^{\text{mkt}} / \sigma_{\text{ABCD}}(t_i)$.
    pub fn k_factors(&self, times: &[f64], black_vols: &[T]) -> Result<Vec<T>, AbcdError> {
        if times.len() != black_vols.len() {
            return Err(AbcdError::InvalidCalibrationInput(
                "times and black_vols length mismatch in k_factors",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let mut out = Vec::with_capacity(times.len());
            for (&t, &v) in times.iter().zip(black_vols) {
                if !v.all_lanes_finite() || v.val() <= 0. {
                    return Err(AbcdError::InvalidCalibrationInput(
                        "invalid market volatility",
                    ));
                }
                let model = self.value(T::from_f64(t))?;
                if model.val() <= 0. {
                    return Err(AbcdError::InvalidCalibrationInput(
                        "zero ABCD model volatility",
                    ));
                }
                let factor = v / model;
                if !factor.all_lanes_finite() || factor.val() <= 0. {
                    return Err(AbcdError::InvalidCalibrationInput(
                        "invalid ABCD adjustment",
                    ));
                }
                out.push(factor);
            }
            Ok(out)
        })
    }

    /// QuantLib `AbcdCalibration::error()` ($\sqrt{\frac{n}{n-1}\sum w_i e_i^2}$ for $n > 1$).
    pub fn error(&self) -> T {
        let n = self.times.len();
        self.weighted_error(if n > 1 { n as f64 / (n - 1) as f64 } else { 1. })
    }

    /// Weighted root-mean-square error $\sqrt{\sum w_i (\sigma_{\text{ABCD}}(t_i) - \sigma_i)^2}$.
    pub fn rms_error(&self) -> T {
        self.weighted_error(1.)
    }

    fn residual(&self, i: usize) -> T {
        let (t, q) = (self.times[i], self.black_vols[i]);
        if self.projection.is_some() {
            // At a fitted pillar value() has the market quote's jet.
            // Retain numerical repricing error without differentiating it.
            let [a, b, c, d] = self.abcd_function().coefficients().map(Real::val);
            T::from_f64(abcd_model_vol_unchecked(t, a, b, c, d) - q.val())
        } else {
            abcd_model_vol_unchecked(t, self.a, self.b, self.c, self.d) - q
        }
    }

    fn weighted_error(&self, factor: f64) -> T {
        let mut unit = 1.;
        let mut peak = 0.;
        let mut sq = T::zero();
        for i in 0..self.times.len() {
            let mut e = self.residual(i);
            if !e.all_lanes_finite() {
                return T::from_f64(f64::NAN);
            }
            if e.val().abs() > peak {
                peak = e.val().abs();
                let next = binary_unit(peak);
                if unit != next {
                    let ratio = unit / next;
                    sq = sq * ratio * ratio;
                    unit = next;
                }
            }
            if unit != 1. {
                e = e / unit;
            }
            sq += e * e * self.weights[i];
        }
        (sq * factor).max_val(T::zero()).sqrt() * unit
    }

    /// Maximum absolute volatility fitting residual across input quotes.
    pub fn max_error(&self) -> T {
        let mut mx = T::zero();
        for i in 0..self.times.len() {
            let e = self.residual(i).abs();
            mx = mx.max_val(e);
        }
        mx
    }

    /// Weighted residual vector $r_i = (\sigma_{\text{ABCD}}(t_i) - \sigma_i)\sqrt{w_i}$.
    pub fn errors(&self) -> Vec<T> {
        (0..self.times.len())
            .map(|i| self.residual(i) * self.weights[i].sqrt())
            .collect()
    }
}

impl AbcdCalibration<f64> {
    /// Builds an explicit `IftSystemSensitivity` mapping market quote perturbations $\delta \sigma$
    /// to calibrated parameter tangents $\delta (a, b, c, d)$ (for the unconstrained free subset).
    /// The equations are exact pricing residuals on identified square
    /// interpolating fits and weighted stationarity otherwise.
    pub fn ift_sensitivity(&self) -> Option<IftSystemSensitivity> {
        let free = [
            !self.config.a_is_fixed,
            !self.config.b_is_fixed,
            !self.config.c_is_fixed,
            !self.config.d_is_fixed,
        ];
        let slots: Vec<usize> = (0..4).filter(|&i| free[i]).collect();
        if !self.identified {
            return None;
        }
        calibration_system(
            [self.a, self.b, self.c, self.d],
            &slots,
            &self.times,
            &self.black_vols,
            &self.weights,
            self.config.vega_weighted,
        )
        .map(|(s, _)| s)
    }
}

/// ABCD-interpolated at-the-money Black volatility curve with exact pillar repricing factors $k(t)$
/// (matching QuantLib `AbcdAtmVolCurve`).
#[derive(Debug, Clone)]
pub struct AbcdAtmVolCurve<T: Real = f64> {
    option_times: Vec<f64>,
    actual_times: Vec<f64>,
    k_pillars: Vec<T>,
    calibration: AbcdCalibration<T>,
}

impl<T: Real> AbcdAtmVolCurve<T> {
    /// Builds an `AbcdAtmVolCurve` from strictly increasing `option_times` and ATM `vols`.
    pub fn new(
        option_times: &[f64],
        vols: &[T],
        inclusion_flags: Option<&[bool]>,
        config: AbcdCalibrationConfig,
    ) -> Result<Self, AbcdError> {
        if option_times.is_empty() || option_times.len() != vols.len() {
            return Err(AbcdError::InvalidCalibrationInput(
                "option_times and vols must be non-empty with equal length",
            ));
        }
        if option_times.iter().any(|&t| !t.is_finite() || t <= 0.0)
            || option_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(AbcdError::InvalidCalibrationInput(
                "option_times must be finite, positive, and strictly increasing",
            ));
        }
        let flags: Vec<bool> = match inclusion_flags {
            None => vec![true; option_times.len()],
            Some([single]) => vec![*single; option_times.len()],
            Some(slice) if slice.len() == option_times.len() => slice.to_vec(),
            Some(_) => {
                return Err(AbcdError::InvalidCalibrationInput(
                    "inclusion_flags length must be 1 or match option_times",
                ));
            }
        };
        let mut actual_times = Vec::new();
        let mut actual_vols = Vec::new();
        for ((&t, &v), &inc) in option_times.iter().zip(vols).zip(&flags) {
            if inc {
                actual_times.push(t);
                actual_vols.push(v);
            }
        }
        if actual_times.len() < 2
            && !(config.a_is_fixed && config.b_is_fixed && config.c_is_fixed && config.d_is_fixed)
        {
            return Err(AbcdError::InvalidCalibrationInput(
                "at least two included option tenors are required for ABCD curve interpolation",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let calibration =
                AbcdCalibration::fit_with_config(&actual_times, &actual_vols, config)?;
            let k_pillars = calibration.k_factors(&actual_times, &actual_vols)?;
            Ok(Self {
                option_times: option_times.to_vec(),
                actual_times,
                k_pillars,
                calibration,
            })
        })
    }

    #[inline]
    pub fn option_times(&self) -> &[f64] {
        &self.option_times
    }

    #[inline]
    pub fn option_times_in_interpolation(&self) -> &[f64] {
        &self.actual_times
    }

    #[inline]
    pub fn k(&self) -> &[T] {
        &self.k_pillars
    }

    /// Linearly interpolated multiplicative adjustment factor $k(t)$ (flat outside pillar endpoints).
    pub fn k_at(&self, t: T) -> T {
        let m = self.actual_times.len();
        if m == 0 {
            return T::one();
        }
        if m == 1 || t.val() <= self.actual_times[0] {
            return self.k_pillars[0];
        }
        if t.val() >= self.actual_times[m - 1] {
            return self.k_pillars[m - 1];
        }
        let idx = self
            .actual_times
            .partition_point(|&x| x <= t.val())
            .saturating_sub(1)
            .min(m - 2);
        crate::piecewise_variance_surface::linear_segment(
            t,
            T::from_f64(self.actual_times[idx]),
            T::from_f64(self.actual_times[idx + 1]),
            self.k_pillars[idx],
            self.k_pillars[idx + 1],
        )
    }

    /// Spot ATM Black volatility $k(t) \cdot \sigma_{\text{ABCD}}(t)$ at expiry `t >= 0`.
    pub fn atm_vol(&self, t: T) -> Result<T, AbcdError> {
        checked_value(|| Ok(self.k_at(t) * self.calibration.value(t)?))
    }

    /// Spot ATM total Black variance $\text{atm\_vol}(t)^2 \cdot t$ at expiry `t >= 0`.
    pub fn atm_variance(&self, t: T) -> Result<T, AbcdError> {
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        checked_value(|| {
            let v = self.atm_vol(t)?;
            Ok(v * t * v)
        })
    }

    #[inline]
    pub fn calibration(&self) -> &AbcdCalibration<T> {
        &self.calibration
    }

    #[inline]
    pub fn a(&self) -> T {
        self.calibration.a()
    }

    #[inline]
    pub fn b(&self) -> T {
        self.calibration.b()
    }

    #[inline]
    pub fn c(&self) -> T {
        self.calibration.c()
    }

    #[inline]
    pub fn d(&self) -> T {
        self.calibration.d()
    }

    #[inline]
    pub fn rms_error(&self) -> T {
        self.calibration.rms_error()
    }

    #[inline]
    pub fn max_error(&self) -> T {
        self.calibration.max_error()
    }
}
