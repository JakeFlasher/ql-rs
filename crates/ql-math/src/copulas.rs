use crate::{bivariate_normal_cdf, inv_norm_cdf};
use ql_ad::Real;

fn clamp_unit<T: Real>(x: T) -> T {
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

impl<T: Real> FrankCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        if self.theta.val().abs() <= 1e-2 {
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
        } else {
            let eu = (-self.theta * u).exp_m1();
            let ev = (-self.theta * v).exp_m1();
            (eu * ev / (-self.theta).exp_m1()).ln_1p() / (-self.theta)
        }
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        if self.theta.val().abs() <= 1e-2 {
            let a = -u * exp_m1_over_x(-self.theta * u);
            let b = -v * exp_m1_over_x(-self.theta * v);
            let d = -exp_m1_over_x(-self.theta);
            (T::one() + self.theta * a) * b / (d + self.theta * a * b)
        } else {
            let eu_m1 = (-self.theta * u).exp_m1();
            let ev_m1 = (-self.theta * v).exp_m1();
            (-self.theta * u).exp() * ev_m1 / ((-self.theta).exp_m1() + eu_m1 * ev_m1)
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
