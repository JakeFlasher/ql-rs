//! Rebonato ABCD instantaneous volatility, analytical covariance/variance integrals,
//! L-BFGS-B + IFT ATM volatility calibration, and `AbcdAtmVolCurve`.
//!
//! References:
//! - Riccardo Rebonato, *Modern Pricing of Interest-Rate Derivatives*, Princeton University Press (2002).
//! - QuantLib `ql/math/abcdmathfunction.{hpp,cpp}`, `ql/termstructures/volatility/abcd.{hpp,cpp}`,
//!   `ql/termstructures/volatility/abcdcalibration.{hpp,cpp}`, and
//!   `ql/experimental/volatility/abcdatmvolcurve.{hpp,cpp}`.

use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real};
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

/// Computes $\frac{1}{\text{hi} - \text{lo}}\int_{\text{lo}}^{\text{hi}} (c_0 + c_1 x + c_2 x^2) e^{-r x}\,dx$
/// smoothly across $\text{hi} \to \text{lo}$ and $r \to 0$ for `f64`, `Dual`, `Dual2`, and `TapeVar`.
#[inline]
fn exp_poly_mean<T: Real>(c0: T, c1: T, c2: T, rate: T, lo: T, hi: T) -> T {
    let h = (hi - lo) * 0.5;
    let rh = rate * h;
    if rh.val().abs() <= 0.05 {
        let m = (lo + hi) * 0.5;
        let q0 = c0 + c1 * m + c2 * m * m;
        let q1 = c1 + c2 * m * 2.0;
        let rh2 = rh * rh;
        let mut sum = T::zero();
        let mut rh_pow = T::one();
        let mut fact_even = 1.0_f64;
        for k in 0..=6 {
            if k > 0 {
                rh_pow *= rh2;
                fact_even *= ((2 * k - 1) * (2 * k)) as f64;
            }
            let denom_q0 = fact_even * (2 * k + 1) as f64;
            let denom_c2 = fact_even * (2 * k + 3) as f64;
            let denom_q1 = fact_even * ((2 * k + 1) * (2 * k + 3)) as f64;
            let term = q0 / denom_q0 + (c2 * h * h) / denom_c2 - (q1 * h * rh) / denom_q1;
            sum += rh_pow * term;
        }
        (-rate * m).exp() * sum
    } else {
        let inv_r = T::one() / rate;
        let inv_r2 = inv_r * inv_r;
        let antideriv = |x: T| -> T {
            let poly = c0 + c1 * (x + inv_r) + c2 * (x * x + x * inv_r * 2.0 + inv_r2 * 2.0);
            -((-rate * x).exp() * inv_r) * poly
        };
        (antideriv(hi) - antideriv(lo)) / (hi - lo)
    }
}

// A fixed rule for cancellation-prone integrals on short decay intervals.
// With c*dt <= 4, the exponential arguments after centering vary by at most
// four even for a product; 16 nodes integrate degree 31 exactly.
fn unit_mean<T: Real>(f: impl Fn(f64) -> T) -> T {
    let rule = ql_math::quadrature::gauss_legendre(16);
    rule.nodes()
        .iter()
        .zip(rule.weights())
        .fold(T::zero(), |a, (&x, &w)| a + f((1.0 + x) * 0.5) * (w * 0.5))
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
        if b.val() < 0.0 {
            let zero_deriv = 1.0 / c.val() - a.val() / b.val();
            if zero_deriv >= 0.0 {
                let f_star = (b.val() / c.val()) * (-c.val() * zero_deriv).exp() + d.val();
                if f_star < -1e-15 {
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

    /// Evaluates $f(u) = [a + b u] e^{-c u} + d$ for $u \ge 0$, and $0$ for $u < 0$.
    #[inline]
    pub fn eval(&self, u: T) -> T {
        if u.val() < 0.0 {
            T::zero()
        } else {
            let x = self.c * u;
            let decay = (-x).exp();
            let raw = (self.a + self.b * u) * decay + self.d;
            if x.val() > 0.5 || raw.val().abs() > 0.25 * self.d.val() {
                return raw;
            }
            if self.b.val() >= 0.0 {
                // In the cancellation region a<0, so these primals add.
                return (self.a + self.d) + (self.b * u) * decay + self.a * (-x).exp_m1();
            }
            // Also preserve a cancelling initial slope. Factor exp(-x) and
            // expand only the small positive remainder exp(x) - 1 - x.
            let mut p = T::one();
            for k in (3..=20).rev() {
                p = T::one() + x * p / k as f64;
            }
            let linear = if (self.d.val() * self.c.val()).is_normal() {
                let slope = self.d.mul_add(self.c, self.b);
                (slope - slope.val() + self.d.val().mul_add(self.c.val(), self.b.val())) * u
            } else {
                self.b * u + self.d * x
            };
            ((self.a + self.d) + linear + (self.d * x) * (x * 0.5 * p)) * decay
        }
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
            T::zero()
        } else {
            ((self.b - self.c * self.a) - self.c * self.b * u) * (-self.c * u).exp()
        }
    }

    /// Time-to-maturity $u^* \in [0, \infty]$ at which $f(u)$ attains its supremum on $[0, \infty)$.
    pub fn maximum_location(&self) -> f64 {
        let (a, b, c) = (self.a.val(), self.b.val(), self.c.val());
        if b == 0.0 {
            if a >= 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            let t_star = 1.0 / c - a / b;
            if b > 0.0 {
                t_star.max(0.0)
            } else if t_star <= 0.0 {
                f64::INFINITY
            } else if a >= 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        }
    }

    /// Supremum $\sup_{u \ge 0} f(u)$ on $[0, \infty)$.
    pub fn maximum_volatility(&self) -> T {
        if self.b.val() > 0.0 {
            let t_star = T::one() / self.c - self.a / self.b;
            if t_star.val() > 0.0 {
                return self.eval(t_star);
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
        let lo = t1.max_val(T::zero());
        let hi = t2.max_val(T::zero());
        let dt = hi - lo;
        if dt.val() == 0.0 && !dt.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        let poly = exp_poly_mean(self.a, self.b, T::zero(), self.c, lo, hi);
        let mean = poly + self.d;
        let cancelled = mean.val().abs() < 0.125 * (poly.val().abs() + self.d.val().abs());
        Ok(dt
            * if cancelled && self.c.val() * dt.val() <= 4.0 {
                unit_mean(|x| self.eval(lo + dt * x))
            } else {
                mean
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

    /// Mean $\frac{1}{\text{hi} - \text{lo}}\int_{\text{lo}}^{\text{hi}} f(T - u) f(S - u)\,du$
    /// on $0 \le \text{lo} \le \text{hi} \le \min(T, S)$, smooth as $\text{hi} \to \text{lo}$.
    fn mean_product_valid(&self, lo: T, hi: T, t_fixing: T, s_fixing: T) -> T {
        let dt = hi - lo;
        // Anchor at the interval end. Expanding about the mean of two distant
        // fixing dates would subtract large polynomials even for positive a,b.
        let (ut, us) = (t_fixing - hi, s_fixing - hi);
        let endpoint = |u: T| {
            let z = (-self.c * u).exp();
            ((self.a + self.b * u) * z, self.b * z)
        };
        let ((at, bt), (as_, bs)) = (endpoint(ut), endpoint(us));
        let term_d2 = self.d * self.d;
        let cross = self.d * exp_poly_mean(at + as_, bt + bs, T::zero(), self.c, T::zero(), dt);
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
            unit_mean(|x| self.eval(ut + dt * x) * self.eval(us + dt * x))
        } else {
            mean
        }
    }

    /// Integrated product $\int_{t_1}^{t_2} f(T - u) f(S - u)\,du$ on $0 \le t_1 \le t_2 \le \min(T, S)$.
    fn integrated_product_valid(&self, lo: T, hi: T, t_fixing: T, s_fixing: T) -> T {
        let dt = hi - lo;
        if dt.val() <= 0.0
            && !dt.has_nonzero_derivative_lanes()
            && ql_ad::TapeScope::try_with_active(|_| ()).is_none()
        {
            return T::zero();
        }
        dt * self.mean_product_valid(lo, hi, t_fixing, s_fixing)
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
        let cutoff = t_fixing.min_val(s_fixing);
        if t1.val() > cutoff.val() {
            return Ok(T::zero());
        }
        let hi = t2.min_val(cutoff);
        Ok(self.integrated_product_valid(t1, hi, t_fixing, s_fixing))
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
        if t_min.val() > t_fixing.val() {
            return Ok(T::zero());
        }
        if t_max.val() <= t_fixing.val() {
            let mean_var = self.mean_product_valid(t_min, t_max, t_fixing, t_fixing);
            return Ok(mean_var.max_val(T::zero()).sqrt());
        }
        let var = self.variance(t_min, t_max, t_fixing)?;
        Ok((var / (t_max - t_min)).max_val(T::zero()).sqrt())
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
    let var = fn_t.integrated_product_valid(T::zero(), u_t, u_t, u_t);
    (var / u_t).max_val(T::from_f64(1e-30)).sqrt()
}

#[inline]
fn stationary_violation_penalty<T: Real>(a: T, b: T, c: T, d: T) -> T {
    if b.val() >= -1e-14 {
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

/// Second-order local parameter jet over `T: Real` for exact 2-step IFT Newton lifting of `(a, b, c, d)`.
#[derive(Clone, Copy)]
struct ParamJet2<T: Real, const P: usize> {
    v: T,
    g: [T; P],
    h: [[T; P]; P],
}

impl<T: Real, const P: usize> ParamJet2<T, P> {
    #[inline]
    fn constant(v: T) -> Self {
        Self {
            v,
            g: [T::zero(); P],
            h: [[T::zero(); P]; P],
        }
    }

    #[inline]
    fn variable(v: T, idx: usize) -> Self {
        let mut g = [T::zero(); P];
        g[idx] = T::one();
        Self {
            v,
            g,
            h: [[T::zero(); P]; P],
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut g = [T::zero(); P];
        let mut h = [[T::zero(); P]; P];
        for i in 0..P {
            g[i] = self.g[i] + rhs.g[i];
            for j in 0..P {
                h[i][j] = self.h[i][j] + rhs.h[i][j];
            }
        }
        Self {
            v: self.v + rhs.v,
            g,
            h,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut g = [T::zero(); P];
        let mut h = [[T::zero(); P]; P];
        for i in 0..P {
            g[i] = self.g[i] - rhs.g[i];
            for j in 0..P {
                h[i][j] = self.h[i][j] - rhs.h[i][j];
            }
        }
        Self {
            v: self.v - rhs.v,
            g,
            h,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut g = [T::zero(); P];
        let mut h = [[T::zero(); P]; P];
        for i in 0..P {
            g[i] = self.g[i] * rhs.v + self.v * rhs.g[i];
            for j in 0..P {
                h[i][j] = self.h[i][j] * rhs.v
                    + self.g[i] * rhs.g[j]
                    + self.g[j] * rhs.g[i]
                    + self.v * rhs.h[i][j];
            }
        }
        Self {
            v: self.v * rhs.v,
            g,
            h,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        let mut g = [T::zero(); P];
        let mut h = [[T::zero(); P]; P];
        for i in 0..P {
            g[i] = self.g[i] * s;
            for j in 0..P {
                h[i][j] = self.h[i][j] * s;
            }
        }
        Self {
            v: self.v * s,
            g,
            h,
        }
    }

    #[inline]
    fn unary(self, val: T, d1: T, d2: T) -> Self {
        let mut g = [T::zero(); P];
        let mut h = [[T::zero(); P]; P];
        for i in 0..P {
            g[i] = d1 * self.g[i];
            for j in 0..P {
                h[i][j] = d2 * self.g[i] * self.g[j] + d1 * self.h[i][j];
            }
        }
        Self { v: val, g, h }
    }

    #[inline]
    fn inv(self) -> Self {
        let inv1 = T::one() / self.v;
        let inv2 = inv1 * inv1;
        let inv3 = inv2 * inv1;
        self.unary(inv1, -inv2, inv3 * 2.0)
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.unary(e, e, e)
    }

    #[inline]
    fn sqrt(self) -> Self {
        let sq = self.v.sqrt();
        let inv = T::one() / sq;
        let d1 = inv * 0.5;
        let d2 = -(inv * inv * inv) * 0.25;
        self.unary(sq, d1, d2)
    }
}

fn abcd_vol_param_jet<T: Real>(
    u: f64,
    a: ParamJet2<T, 4>,
    b: ParamJet2<T, 4>,
    c: ParamJet2<T, 4>,
    d: ParamJet2<T, 4>,
) -> ParamJet2<T, 4> {
    if u <= 0.0 {
        return a.add(d);
    }
    let exp_poly_jet = |c0: ParamJet2<T, 4>,
                        c1: ParamJet2<T, 4>,
                        c2: ParamJet2<T, 4>,
                        rate: ParamJet2<T, 4>,
                        hi: f64|
     -> ParamJet2<T, 4> {
        let h = 0.5 * hi;
        let rh = rate.scale(h);
        if rh.v.val().abs() <= 0.05 {
            let m = 0.5 * hi;
            let q0 = c0.add(c1.scale(m)).add(c2.scale(m * m));
            let q1 = c1.add(c2.scale(2.0 * m));
            let rh2 = rh.mul(rh);
            let mut sum = ParamJet2::constant(T::zero());
            let mut rh_pow = ParamJet2::constant(T::one());
            let mut fact_even = 1.0_f64;
            for k in 0..=6 {
                if k > 0 {
                    rh_pow = rh_pow.mul(rh2);
                    fact_even *= ((2 * k - 1) * (2 * k)) as f64;
                }
                let denom_q0 = fact_even * (2 * k + 1) as f64;
                let denom_c2 = fact_even * (2 * k + 3) as f64;
                let denom_q1 = fact_even * ((2 * k + 1) * (2 * k + 3)) as f64;
                let term = q0
                    .scale(1.0 / denom_q0)
                    .add(c2.scale(h * h / denom_c2))
                    .sub(q1.mul(rh).scale(h / denom_q1));
                sum = sum.add(rh_pow.mul(term));
            }
            rate.scale(-m).exp().mul(sum).scale(2.0 * h)
        } else {
            let inv_r = rate.inv();
            let inv_r2 = inv_r.mul(inv_r);
            let anti = |x: f64| -> ParamJet2<T, 4> {
                let x_c = ParamJet2::constant(T::from_f64(x));
                let poly = c0.add(c1.mul(x_c.add(inv_r))).add(
                    c2.mul(
                        x_c.scale(x)
                            .add(inv_r.scale(2.0 * x))
                            .add(inv_r2.scale(2.0)),
                    ),
                );
                ParamJet2::constant(T::zero()).sub(rate.scale(-x).exp().mul(inv_r).mul(poly))
            };
            anti(hi).sub(anti(0.0))
        }
    };

    let zero_j = ParamJet2::constant(T::zero());
    let term_d2 = d.mul(d).scale(u);
    let cross = exp_poly_jet(a, b, zero_j, c, u);
    let term_cross = d.mul(cross).scale(2.0);
    let term_quad = exp_poly_jet(a.mul(a), a.mul(b).scale(2.0), b.mul(b), c.scale(2.0), u);
    let var = term_d2.add(term_cross).add(term_quad);
    var.scale(1.0 / u).sqrt()
}

/// Solves a small dense $m \times m$ ($m \le 4$) linear system $A x = b$ in generic `T: Real` via Gaussian elimination with primal partial pivoting.
fn solve_small_linear_t<T: Real>(a_in: &[[T; 4]; 4], b_in: &[T; 4], m: usize) -> Option<[T; 4]> {
    let mut a = *a_in;
    let mut b = *b_in;
    for col in 0..m {
        let mut piv = col;
        let mut best = a[col][col].val().abs();
        for (row, a_row) in a.iter().enumerate().take(m).skip(col + 1) {
            let v = a_row[col].val().abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if !best.is_finite() || best <= 1e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv_diag = T::one() / a[col][col];
        for row in (col + 1)..m {
            let factor = a[row][col] * inv_diag;
            a[row][col] = T::zero();
            for k in (col + 1)..m {
                let sub = factor * a[col][k];
                a[row][k] -= sub;
            }
            let sub_b = factor * b[col];
            b[row] -= sub_b;
        }
    }
    let mut x = [T::zero(); 4];
    for row in (0..m).rev() {
        let mut rhs = b[row];
        for k in (row + 1)..m {
            rhs -= a[row][k] * x[k];
        }
        x[row] = rhs / a[row][row];
        if !x[row].all_lanes_finite() {
            return None;
        }
    }
    Some(x)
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
            let mut raw = Vec::with_capacity(n);
            let mut w_sum = T::zero();
            for (&t, &v) in times.iter().zip(black_vols) {
                let half_std = v * (0.5 * t.sqrt());
                let w = half_std.norm_pdf();
                w_sum += w;
                raw.push(w);
            }
            raw.into_iter().map(|w| w / w_sum).collect()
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

        let pack_guess = |a: f64, b: f64, c: f64, d: f64| -> Vec<f64> {
            let mut x = Vec::with_capacity(active_slots.len());
            for &slot in &active_slots {
                let val = match slot {
                    0 => {
                        if use_short_vol_coord {
                            a + d
                        } else {
                            a
                        }
                    }
                    1 => b,
                    2 => c,
                    3 => d,
                    _ => unreachable!(),
                };
                x.push(val);
            }
            x
        };

        let unpack_dual = |x: &[Dual<4>]| -> (Dual<4>, Dual<4>, Dual<4>, Dual<4>) {
            let mut full = [
                Dual::from_f64(if use_short_vol_coord {
                    config.a_guess + config.d_guess
                } else {
                    config.a_guess
                }),
                Dual::from_f64(config.b_guess),
                Dual::from_f64(config.c_guess),
                Dual::from_f64(config.d_guess),
            ];
            for (k, &slot) in active_slots.iter().enumerate() {
                full[slot] = x[k];
            }
            let a = if use_short_vol_coord {
                full[0] - full[3]
            } else {
                full[0]
            };
            (a, full[1], full[2], full[3])
        };

        let unpack_f64 = |x: &[f64]| -> (f64, f64, f64, f64) {
            let mut full = [
                if use_short_vol_coord {
                    config.a_guess + config.d_guess
                } else {
                    config.a_guess
                },
                config.b_guess,
                config.c_guess,
                config.d_guess,
            ];
            for (k, &slot) in active_slots.iter().enumerate() {
                full[slot] = x[k];
            }
            let a = if use_short_vol_coord {
                full[0] - full[3]
            } else {
                full[0]
            };
            (a, full[1], full[2], full[3])
        };

        let mut lbfgs_cfg = config.lbfgsb.clone();
        lbfgs_cfg.lower = lower.clone();
        lbfgs_cfg.upper = upper.clone();

        let eval_obj = |x: &[f64]| -> Result<(f64, Vec<f64>), LbfgsbError> {
            let m = x.len();
            let mut xd = Vec::with_capacity(m);
            for (i, &xi) in x.iter().enumerate() {
                xd.push(Dual::<4>::variable(xi, i));
            }
            let (a, b, c, d) = unpack_dual(&xd);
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

        let x0 = pack_guess(
            config.a_guess,
            config.b_guess,
            config.c_guess,
            config.d_guess,
        );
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
                    && let Ok(cand) = run_trial(pack_guess(a_try, b_adj, c_try, d_adj))
                    && cand.objective < best_res.objective
                {
                    best_res = cand;
                }
            }
        }

        let mut x_star = best_res.solution;
        let converged = best_res.converged || best_res.objective <= 1e-14;
        let iterations = best_res.iterations;

        // Interior damped Newton polish on f64 so ||grad||_inf reaches ~1e-15 for exact IFT lifting.
        let m_free = active_slots.len();
        let all_strictly_interior =
            (0..m_free).all(|k| x_star[k] > lower[k] + 1e-9 && x_star[k] < upper[k] - 1e-9);
        if all_strictly_interior {
            for _ in 0..8 {
                let mut xj = Vec::with_capacity(m_free);
                for (k, &xk) in x_star.iter().enumerate() {
                    xj.push(ParamJet2::<f64, 4>::variable(xk, k));
                }
                let mut full_j = [
                    ParamJet2::constant(if use_short_vol_coord {
                        config.a_guess + config.d_guess
                    } else {
                        config.a_guess
                    }),
                    ParamJet2::constant(config.b_guess),
                    ParamJet2::constant(config.c_guess),
                    ParamJet2::constant(config.d_guess),
                ];
                for (k, &slot) in active_slots.iter().enumerate() {
                    full_j[slot] = xj[k];
                }
                let a_j = if use_short_vol_coord {
                    full_j[0].sub(full_j[3])
                } else {
                    full_j[0]
                };
                let mut obj_j = ParamJet2::<f64, 4>::constant(0.0);
                for i in 0..n {
                    let diff = abcd_vol_param_jet(times[i], a_j, full_j[1], full_j[2], full_j[3])
                        .sub(ParamJet2::constant(vols_f64[i]));
                    obj_j = obj_j.add(diff.mul(diff).scale(0.5 * weights_f64[i]));
                }
                let grad_norm = obj_j.g[..m_free]
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if grad_norm <= 1e-15 {
                    break;
                }
                let Some(delta) = solve_small_linear_t(&obj_j.h, &obj_j.g, m_free) else {
                    break;
                };
                let mut trial = x_star.clone();
                for k in 0..m_free {
                    trial[k] = (x_star[k] - delta[k]).clamp(lower[k] + 1e-9, upper[k] - 1e-9);
                }
                let (a_t, b_t, c_t, d_t) = unpack_f64(&trial);
                if AbcdFunction::validate(a_t, b_t, c_t, d_t).is_ok()
                    && let Ok((f_new, g_new)) = eval_obj(&trial)
                {
                    let new_gnorm = g_new.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    if new_gnorm < grad_norm || f_new < obj_j.v {
                        x_star = trial;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        let (a_0, b_0, c_0, d_0) = unpack_f64(&x_star);
        AbcdFunction::validate(a_0, b_0, c_0, d_0)?;

        // Lift x_star to T: Real via 2 exact Newton steps on nabla_x L(x, q) = 0 when inputs carry AD lanes!
        let has_ad = black_vols.iter().any(Real::has_nonzero_derivative_lanes);
        let mut x_t: Vec<T> = x_star.iter().map(|&v| T::from_f64(v)).collect();

        if has_ad && all_strictly_interior {
            for _ in 0..2 {
                let mut xj = Vec::with_capacity(m_free);
                for (k, &xk) in x_t.iter().enumerate() {
                    xj.push(ParamJet2::<T, 4>::variable(xk, k));
                }
                let mut full_j = [
                    ParamJet2::constant(T::from_f64(if use_short_vol_coord {
                        config.a_guess + config.d_guess
                    } else {
                        config.a_guess
                    })),
                    ParamJet2::constant(T::from_f64(config.b_guess)),
                    ParamJet2::constant(T::from_f64(config.c_guess)),
                    ParamJet2::constant(T::from_f64(config.d_guess)),
                ];
                for (k, &slot) in active_slots.iter().enumerate() {
                    full_j[slot] = xj[k];
                }
                let a_j = if use_short_vol_coord {
                    full_j[0].sub(full_j[3])
                } else {
                    full_j[0]
                };
                let mut obj_j = ParamJet2::<T, 4>::constant(T::zero());
                for i in 0..n {
                    let diff = abcd_vol_param_jet(times[i], a_j, full_j[1], full_j[2], full_j[3])
                        .sub(ParamJet2::constant(black_vols[i]));
                    let w_j = ParamJet2::constant(weights[i] * 0.5);
                    obj_j = obj_j.add(diff.mul(diff).mul(w_j));
                }
                let Some(delta) = solve_small_linear_t(&obj_j.h, &obj_j.g, m_free) else {
                    break;
                };
                for k in 0..m_free {
                    x_t[k] -= delta[k];
                }
            }
        }

        let mut full_t = [
            T::from_f64(if use_short_vol_coord {
                config.a_guess + config.d_guess
            } else {
                config.a_guess
            }),
            T::from_f64(config.b_guess),
            T::from_f64(config.c_guess),
            T::from_f64(config.d_guess),
        ];
        for (k, &slot) in active_slots.iter().enumerate() {
            full_t[slot] = x_t[k];
        }
        let a_t = if use_short_vol_coord {
            full_t[0] - full_t[3]
        } else {
            full_t[0]
        };
        let b_t = full_t[1];
        let c_t = full_t[2];
        let d_t = full_t[3];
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
        self.abcd_function().volatility(T::zero(), t, t)
    }

    /// Multiplicative pillar adjustment factors $k_i = \sigma_i^{\text{mkt}} / \sigma_{\text{ABCD}}(t_i)$.
    pub fn k_factors(&self, times: &[f64], black_vols: &[T]) -> Result<Vec<T>, AbcdError> {
        if times.len() != black_vols.len() {
            return Err(AbcdError::InvalidCalibrationInput(
                "times and black_vols length mismatch in k_factors",
            ));
        }
        let mut out = Vec::with_capacity(times.len());
        for (&t, &v) in times.iter().zip(black_vols) {
            let model_v = self.value(T::from_f64(t))?;
            out.push(v / model_v);
        }
        Ok(out)
    }

    /// QuantLib `AbcdCalibration::error()` ($\sqrt{\frac{n}{n-1}\sum w_i e_i^2}$ for $n > 1$).
    pub fn error(&self) -> T {
        let n = self.times.len();
        let mut sq = T::zero();
        for i in 0..n {
            let e = abcd_model_vol_unchecked(self.times[i], self.a, self.b, self.c, self.d)
                - self.black_vols[i];
            sq += e * e * self.weights[i];
        }
        if n > 1 {
            (sq * (n as f64 / (n - 1) as f64)).max_val(T::zero()).sqrt()
        } else {
            sq.max_val(T::zero()).sqrt()
        }
    }

    /// Weighted root-mean-square error $\sqrt{\sum w_i (\sigma_{\text{ABCD}}(t_i) - \sigma_i)^2}$.
    pub fn rms_error(&self) -> T {
        let mut sq = T::zero();
        for i in 0..self.times.len() {
            let e = abcd_model_vol_unchecked(self.times[i], self.a, self.b, self.c, self.d)
                - self.black_vols[i];
            sq += e * e * self.weights[i];
        }
        sq.max_val(T::zero()).sqrt()
    }

    /// Maximum absolute volatility fitting residual across input quotes.
    pub fn max_error(&self) -> T {
        let mut mx = T::zero();
        for i in 0..self.times.len() {
            let e = (abcd_model_vol_unchecked(self.times[i], self.a, self.b, self.c, self.d)
                - self.black_vols[i])
                .abs();
            mx = mx.max_val(e);
        }
        mx
    }

    /// Weighted residual vector $r_i = (\sigma_{\text{ABCD}}(t_i) - \sigma_i)\sqrt{w_i}$.
    pub fn errors(&self) -> Vec<T> {
        (0..self.times.len())
            .map(|i| {
                (abcd_model_vol_unchecked(self.times[i], self.a, self.b, self.c, self.d)
                    - self.black_vols[i])
                    * self.weights[i].sqrt()
            })
            .collect()
    }
}

impl AbcdCalibration<f64> {
    /// Builds an explicit `IftSystemSensitivity` mapping market quote perturbations $\delta \sigma$
    /// to calibrated parameter tangents $\delta (a, b, c, d)$ (for the unconstrained free subset).
    pub fn ift_sensitivity(&self) -> Option<IftSystemSensitivity> {
        let free = [
            !self.config.a_is_fixed,
            !self.config.b_is_fixed,
            !self.config.c_is_fixed,
            !self.config.d_is_fixed,
        ];
        let slots: Vec<usize> = (0..4).filter(|&i| free[i]).collect();
        let p = slots.len();
        if p == 0 {
            return None;
        }
        let n = self.times.len();

        // Compute J_theta = d^2 L / d theta^2 (p x p) via Dual2<4>.
        let mut full_d2 = [
            Dual2::<4>::from_f64(self.a),
            Dual2::<4>::from_f64(self.b),
            Dual2::<4>::from_f64(self.c),
            Dual2::<4>::from_f64(self.d),
        ];
        for (k, &slot) in slots.iter().enumerate() {
            let v = [self.a, self.b, self.c, self.d][slot];
            full_d2[slot] = Dual2::<4>::variable(v, k);
        }
        let mut loss_d2 = Dual2::<4>::zero();
        for i in 0..n {
            let diff = abcd_model_vol_unchecked(
                self.times[i],
                full_d2[0],
                full_d2[1],
                full_d2[2],
                full_d2[3],
            ) - self.black_vols[i];
            loss_d2 += diff * diff * (0.5 * self.weights[i]);
        }
        let mut j_theta = DMatrix::zeros(p, p);
        for r in 0..p {
            for c in 0..p {
                j_theta[(r, c)] = loss_d2.d2[r][c];
            }
        }

        // Compute J_q = d(nabla_theta L) / d q (p x n).
        // For unweighted weights w_i = 1/n: d(g_r)/d(q_i) = -w_i * d(model_i)/d(theta_r).
        // With vega weights w_i(q_i), differentiate g_r(q_i) directly wrt each q_i via Dual<1>!
        let mut j_q = DMatrix::zeros(p, n);
        for i in 0..n {
            let q_i = Dual::<1>::variable(self.black_vols[i], 0);
            let mut vols_d: Vec<Dual<1>> = self
                .black_vols
                .iter()
                .map(|&v| Dual::<1>::from_f64(v))
                .collect();
            vols_d[i] = q_i;
            let weights_d: Vec<Dual<1>> = if self.config.vega_weighted {
                let mut raw = Vec::with_capacity(n);
                let mut s = Dual::<1>::zero();
                for j in 0..n {
                    let w = (vols_d[j] * (0.5 * self.times[j].sqrt())).norm_pdf();
                    s += w;
                    raw.push(w);
                }
                raw.into_iter().map(|w| w / s).collect()
            } else {
                vec![Dual::<1>::from_f64(1.0 / n as f64); n]
            };

            let mut full_j = [
                ParamJet2::<Dual<1>, 4>::constant(Dual::from_f64(self.a)),
                ParamJet2::<Dual<1>, 4>::constant(Dual::from_f64(self.b)),
                ParamJet2::<Dual<1>, 4>::constant(Dual::from_f64(self.c)),
                ParamJet2::<Dual<1>, 4>::constant(Dual::from_f64(self.d)),
            ];
            for (k, &slot) in slots.iter().enumerate() {
                let v = [self.a, self.b, self.c, self.d][slot];
                full_j[slot] = ParamJet2::variable(Dual::from_f64(v), k);
            }
            let mut obj_j = ParamJet2::<Dual<1>, 4>::constant(Dual::zero());
            for j in 0..n {
                let diff =
                    abcd_vol_param_jet(self.times[j], full_j[0], full_j[1], full_j[2], full_j[3])
                        .sub(ParamJet2::constant(vols_d[j]));
                obj_j = obj_j.add(diff.mul(diff).mul(ParamJet2::constant(weights_d[j] * 0.5)));
            }
            for r in 0..p {
                j_q[(r, i)] = obj_j.g[r].d[0];
            }
        }
        let _ = DVector::<f64>::zeros(p);
        Some(IftSystemSensitivity::new(j_theta, j_q))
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
        let calibration = AbcdCalibration::fit_with_config(&actual_times, &actual_vols, config)?;
        let k_pillars = calibration.k_factors(&actual_times, &actual_vols)?;
        Ok(Self {
            option_times: option_times.to_vec(),
            actual_times,
            k_pillars,
            calibration,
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
        let dt = self.actual_times[idx + 1] - self.actual_times[idx];
        let w = (t - self.actual_times[idx]) / dt;
        self.k_pillars[idx] + w * (self.k_pillars[idx + 1] - self.k_pillars[idx])
    }

    /// Spot ATM Black volatility $k(t) \cdot \sigma_{\text{ABCD}}(t)$ at expiry `t >= 0`.
    pub fn atm_vol(&self, t: T) -> Result<T, AbcdError> {
        Ok(self.k_at(t) * self.calibration.value(t)?)
    }

    /// Spot ATM total Black variance $\text{atm\_vol}(t)^2 \cdot t$ at expiry `t >= 0`.
    pub fn atm_variance(&self, t: T) -> Result<T, AbcdError> {
        if t.val() == 0.0 && !t.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        let v = self.atm_vol(t)?;
        Ok(v * v * t)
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
