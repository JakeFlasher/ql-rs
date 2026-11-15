use crate::{bivariate_normal_cdf, inv_norm_cdf};
use ql_ad::Real;

fn clamp_unit<T: Real>(x: T) -> T {
    // `min_val`/`max_val` are value-selecting operations; on a NaN they would
    // otherwise select the finite bound and erase the invalid input (and any
    // poisoned forward lanes).  Propagate the failure before tail clamping.
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    x.max_val(T::from_f64(1e-14))
        .min_val(T::from_f64(1.0 - 1e-14))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GaussianCopula<T: Real> {
    pub rho: T,
}
impl<T: Real> GaussianCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        bivariate_normal_cdf(
            inv_norm_cdf(clamp_unit(u)),
            inv_norm_cdf(clamp_unit(v)),
            self.rho,
        )
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        let x = inv_norm_cdf(clamp_unit(u));
        let y = inv_norm_cdf(clamp_unit(v));
        ((y - self.rho * x) / (T::one() - self.rho * self.rho).sqrt()).norm_cdf()
    }
    pub fn kendall_tau(&self) -> T {
        T::from_f64(2.0 / std::f64::consts::PI)
            * (self.rho / (T::one() - self.rho * self.rho).sqrt()).atan()
    }
    pub fn spearman_rho(&self) -> T {
        let x = self.rho * 0.5;
        T::from_f64(6.0 / std::f64::consts::PI) * (x / (T::one() - x * x).sqrt()).atan()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClaytonCopula<T: Real> {
    pub theta: T,
}
impl<T: Real> ClaytonCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        (u.pow(-self.theta) + v.pow(-self.theta) - 1.0).pow(-T::one() / self.theta)
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        u.pow(-(self.theta + 1.0))
            * (u.pow(-self.theta) + v.pow(-self.theta) - 1.0)
                .pow(-(T::one() + T::one() / self.theta))
    }
    pub fn kendall_tau(&self) -> T {
        self.theta / (self.theta + 2.0)
    }
    pub fn lower_tail_dependence(&self) -> T {
        T::from_f64(2.0).pow(-T::one() / self.theta)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FrankCopula<T: Real> {
    pub theta: T,
}
// expm1(x)/x through degree 16: no division by theta at independence.
fn exp_m1_over_x<T: Real>(x: T) -> T {
    let mut p = T::one();
    for k in (2..=17).rev() {
        p = T::one() + x * p / k as f64;
    }
    p
}

const LN_2: f64 = std::f64::consts::LN_2;

/// `log(1 - exp(-x))` for a positive `x`, evaluated without losing the
/// small difference when `x` is close to zero and without overflowing for
/// large dependence parameters.
fn log_one_minus_exp_neg<T: Real>(x: T) -> T {
    if x.val() <= LN_2 {
        (-(-x).exp_m1()).ln()
    } else {
        (-(-x).exp()).ln_1p()
    }
}

/// `log(exp(x) - 1)` for a positive `x`.
fn log_exp_m1_pos<T: Real>(x: T) -> T {
    if x.val() <= LN_2 {
        x.exp_m1().ln()
    } else {
        x + (-(-x).exp()).ln_1p()
    }
}

#[inline]
fn log_add_exp<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// For positive `theta`, the logarithm of
/// `exp(-theta*u) + exp(-theta*v) - exp(-theta) - exp(-theta*(u+v))`.
/// The two terms below are non-negative individually, so this remains stable
/// even when all of the original `expm1` values round to `-1`.
fn positive_theta_log_numerator<T: Real>(theta: T, u: T, v: T) -> T {
    let xu = theta * u;
    let xv = theta * v;
    let left_log = log_one_minus_exp_neg(xv);
    let right_log = log_one_minus_exp_neg(theta * (T::one() - v));
    let left = -xu + left_log;
    let right = -xv + right_log;
    log_add_exp(left, right)
}

fn frank_positive_cdf<T: Real>(theta: T, u: T, v: T) -> T {
    let numerator = positive_theta_log_numerator(theta, u, v);
    let denominator = log_one_minus_exp_neg(theta);
    -(numerator - denominator) / theta
}

fn frank_positive_conditional<T: Real>(theta: T, u: T, v: T) -> T {
    let numerator = -theta * u + log_one_minus_exp_neg(theta * v);
    let denominator = positive_theta_log_numerator(theta, u, v);
    (numerator - denominator).exp()
}

/// For `theta = -t < 0`, the positive numerator of the defining logarithm is
/// `exp(t) + exp(t*(u+v)) - exp(t*u) - exp(t*v)`.  This decomposition avoids
/// the enormous exponentials and their cancellation.
fn negative_theta_log_numerator<T: Real>(t: T, u: T, v: T) -> T {
    let left = t + log_one_minus_exp_neg(t * (T::one() - u));
    let right = t * v + log_exp_m1_pos(t * u);
    log_add_exp(left, right)
}

fn frank_negative_cdf<T: Real>(t: T, u: T, v: T) -> T {
    let numerator = negative_theta_log_numerator(t, u, v);
    let denominator = log_exp_m1_pos(t);
    (numerator - denominator) / t
}

fn frank_negative_conditional<T: Real>(t: T, u: T, v: T) -> T {
    let numerator = t * u + log_exp_m1_pos(t * v);
    let denominator = negative_theta_log_numerator(t, u, v);
    (numerator - denominator).exp()
}

impl<T: Real> FrankCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        if self.theta.val().abs() <= 0.1 {
            let a = -u * exp_m1_over_x(-self.theta * u);
            let b = -v * exp_m1_over_x(-self.theta * v);
            let d = -exp_m1_over_x(-self.theta);
            let r = a * b / d;
            let x = self.theta * r;
            // Factored theta series: -r * log1p(theta*r)/(theta*r).
            // Retains all even/odd powers through degree 16 and their jets.
            let mut p = T::from_f64(1.0 / 17.0);
            for k in (1..17).rev() {
                p = x * p + if k % 2 == 0 { -1.0 } else { 1.0 } / k as f64;
            }
            -r * p
        } else if self.theta.val() > 0.0 && self.theta.val().is_finite() {
            frank_positive_cdf(self.theta, u, v)
        } else if self.theta.val() < 0.0 && self.theta.val().is_finite() {
            frank_negative_cdf(-self.theta, u, v)
        } else {
            T::from_f64(f64::NAN)
        }
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        if self.theta.val().abs() <= 0.1 {
            let a = -u * exp_m1_over_x(-self.theta * u);
            let b = -v * exp_m1_over_x(-self.theta * v);
            let d = -exp_m1_over_x(-self.theta);
            (T::one() + self.theta * a) * b / (d + self.theta * a * b)
        } else if self.theta.val() > 0.0 && self.theta.val().is_finite() {
            frank_positive_conditional(self.theta, u, v)
        } else if self.theta.val() < 0.0 && self.theta.val().is_finite() {
            frank_negative_conditional(-self.theta, u, v)
        } else {
            T::from_f64(f64::NAN)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GumbelCopula<T: Real> {
    pub theta: T,
}
impl<T: Real> GumbelCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        (-((-u.ln()).pow(self.theta) + (-v.ln()).pow(self.theta)).pow(T::one() / self.theta)).exp()
    }
    pub fn kendall_tau(&self) -> T {
        T::one() - T::one() / self.theta
    }
    pub fn upper_tail_dependence(&self) -> T {
        T::from_f64(2.0) - T::from_f64(2.0).pow(T::one() / self.theta)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FarlieGumbelMorgensternCopula<T: Real> {
    pub theta: T,
}
impl<T: Real> FarlieGumbelMorgensternCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let uv = u * v;
        uv + self.theta * uv * (T::one() - u) * (T::one() - v)
    }
}
