//! Hagan & West (2006) convex-monotone 1D interpolator matching
//! `QuantLib::ConvexMonotoneInterpolation` (`ql/math/interpolations/convexmonotoneinterpolation.hpp`).

use crate::interpolation::{InterpolationError, Interpolator1D, validate_nodes_min};
use ql_ad::{Real, TapeScope};

#[derive(Debug, Clone, PartialEq)]
enum LeafSectionHelper<T: Real> {
    EverywhereConstant {
        value: T,
        prev_primitive: T,
        x_prev: f64,
    },
    ConstantGrad {
        f_prev: T,
        prev_primitive: T,
        x_prev: f64,
        f_grad: T,
    },
    ConvexMonotone2 {
        x_prev: f64,
        x_scaling: f64,
        g_prev: T,
        g_next: T,
        f_average: T,
        eta2: T,
        prev_primitive: T,
    },
    ConvexMonotone3 {
        x_prev: f64,
        x_scaling: f64,
        g_prev: T,
        g_next: T,
        f_average: T,
        eta3: T,
        prev_primitive: T,
    },
    ConvexMonotone4 {
        x_prev: f64,
        x_scaling: f64,
        g_prev: T,
        g_next: T,
        f_average: T,
        eta4: T,
        prev_primitive: T,
        a: T,
        split: Option<Cm4Split<T>>,
    },
    Quadratic {
        x_prev: f64,
        x_scaling: f64,
        a: T,
        b: T,
        c: T,
        prev_primitive: T,
    },
    QuadraticMin {
        x1: f64,
        x4: f64,
        a: T,
        b: T,
        c: T,
        primitive1: T,
        x_scaling: T,
        split: Option<QuadMinSplit<T>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct Cm4Split<T: Real> {
    x_ratio: T,
    x_adjust: T,
    x2: T,
    x3: T,
    f_average: T,
    g_prev: T,
    g_next: T,
    a: T,
}

#[derive(Debug, Clone, PartialEq)]
struct QuadMinSplit<T: Real> {
    x_ratio: T,
    x2: T,
    x3: T,
    primitive2: T,
}

impl<T: Real> LeafSectionHelper<T> {
    #[allow(clippy::too_many_arguments)]
    fn new_cm4(
        x_prev: f64,
        x_next: f64,
        g_prev: T,
        g_next: T,
        f_average: T,
        eta4: T,
        prev_primitive: T,
        force_positive: bool,
    ) -> Self {
        let x_scaling = x_next - x_prev;
        let a = -(eta4 * g_prev + (T::one() - eta4) * g_next) * 0.5;
        let split = if force_positive && (a + f_average).val() <= 0.0 {
            let f_prev = g_prev + f_average;
            let f_next = g_next + f_average;
            let reqd_shift = (eta4 * f_prev + (T::one() - eta4) * f_next) / 3.0 - f_average;
            let shifted_avg = f_average + reqd_shift;
            if shifted_avg.val().abs() > 1e-15 * f_average.val().abs().max(f64::MIN_POSITIVE) {
                let reqd_period = reqd_shift * x_scaling / shifted_avg;
                let x_adjust = T::from_f64(x_scaling) - reqd_period;
                let x_ratio = x_adjust / x_scaling;
                if x_ratio.val() > 0.0 {
                    let g_next_adj = f_next - shifted_avg;
                    let g_prev_adj = f_prev - shifted_avg;
                    let a_adj = -(eta4 * g_prev_adj + (T::one() - eta4) * g_next_adj) * 0.5;
                    let x2 = T::from_f64(x_prev) + x_adjust * eta4;
                    let x3 = T::from_f64(x_prev + x_scaling) - x_adjust * (T::one() - eta4);
                    Some(Cm4Split {
                        x_ratio,
                        x_adjust,
                        x2,
                        x3,
                        f_average: shifted_avg,
                        g_prev: g_prev_adj,
                        g_next: g_next_adj,
                        a: a_adj,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        Self::ConvexMonotone4 {
            x_prev,
            x_scaling,
            g_prev,
            g_next,
            f_average,
            eta4,
            prev_primitive,
            a,
            split,
        }
    }

    fn new_quadratic(
        x_prev: f64,
        x_next: f64,
        f_prev: T,
        f_next: T,
        f_average: T,
        prev_primitive: T,
    ) -> Self {
        let a = f_prev * 3.0 + f_next * 3.0 - f_average * 6.0;
        let b = -(f_prev * 4.0 + f_next * 2.0 - f_average * 6.0);
        let c = f_prev;
        Self::Quadratic {
            x_prev,
            x_scaling: x_next - x_prev,
            a,
            b,
            c,
            prev_primitive,
        }
    }

    fn new_quadratic_min(
        x1: f64,
        x4: f64,
        f_prev: T,
        f_next: T,
        f_average: T,
        primitive1: T,
    ) -> Self {
        let mut a = f_prev * 3.0 + f_next * 3.0 - f_average * 6.0;
        let mut b = -(f_prev * 4.0 + f_next * 2.0 - f_average * 6.0);
        let c = f_prev;
        let d = b * b - a * c * 4.0;
        let span = x4 - x1;
        let mut x_scaling = T::from_f64(span);
        let mut split = None;
        if d.val() > 0.0 {
            // Exact cancellation-free identity:
            // b_av^2 - 4*a_av*c_av == 576 * f_prev * f_next,
            // av_root == (f_prev + f_next - sqrt(f_prev * f_next)) / 3.
            let prod = f_prev * f_next;
            if prod.val() >= 0.0 {
                let sqrt_prod = if prod.val() <= 0.0 {
                    T::zero()
                } else {
                    prod.sqrt()
                };
                let av_root = (f_prev + f_next - sqrt_prod) / 3.0;
                if av_root.val().abs() > 1e-15 * f_average.val().abs().max(f64::MIN_POSITIVE) {
                    let x_ratio = f_average / av_root;
                    if x_ratio.val() > 0.0 {
                        x_scaling *= x_ratio;
                        a = f_prev * 3.0 + f_next * 3.0 - av_root * 6.0;
                        b = -(f_prev * 4.0 + f_next * 2.0 - av_root * 6.0);
                        let x_root = -b / (a * 2.0);
                        let x2 = T::from_f64(x1) + x_ratio * span * x_root;
                        let x3 = T::from_f64(x4) - x_ratio * span * (T::one() - x_root);
                        let primitive2 = primitive1
                            + x_scaling
                                * ((a / 3.0 * x_root * x_root + b * 0.5 * x_root + c) * x_root);
                        split = Some(QuadMinSplit {
                            x_ratio,
                            x2,
                            x3,
                            primitive2,
                        });
                    }
                }
            }
        }
        Self::QuadraticMin {
            x1,
            x4,
            a,
            b,
            c,
            primitive1,
            x_scaling,
            split,
        }
    }

    #[inline]
    fn eval(&self, x: T) -> T {
        match self {
            Self::EverywhereConstant { value, .. } => *value,
            Self::ConstantGrad {
                f_prev,
                x_prev,
                f_grad,
                ..
            } => *f_prev + (x - T::from_f64(*x_prev)) * *f_grad,
            Self::ConvexMonotone2 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta2,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if x_val.val() <= eta2.val() {
                    *f_average + *g_prev
                } else {
                    let one_m_eta = T::one() - *eta2;
                    let du = x_val - *eta2;
                    *f_average + *g_prev + (*g_next - *g_prev) / (one_m_eta * one_m_eta) * du * du
                }
            }
            Self::ConvexMonotone3 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta3,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if x_val.val() <= eta3.val() {
                    let du = *eta3 - x_val;
                    *f_average + *g_next + (*g_prev - *g_next) / (*eta3 * *eta3) * du * du
                } else {
                    *f_average + *g_next
                }
            }
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta4,
                a,
                split,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if let Some(sp) = split {
                    if eta4.val() > 0.0 && (eta4.val() >= 1.0 || x.val() <= sp.x2.val()) {
                        let u = x_val / sp.x_ratio;
                        let du = *eta4 - u;
                        sp.f_average + sp.a + (sp.g_prev - sp.a) * du * du / (*eta4 * *eta4)
                    } else if x.val() < sp.x3.val() {
                        T::zero()
                    } else {
                        let u = T::one() - (T::one() - x_val) / sp.x_ratio;
                        let du = u - *eta4;
                        let one_m_eta = T::one() - *eta4;
                        sp.f_average + sp.a + (sp.g_next - sp.a) * du * du / (one_m_eta * one_m_eta)
                    }
                } else if eta4.val() > 0.0 && (eta4.val() >= 1.0 || x_val.val() <= eta4.val()) {
                    let du = *eta4 - x_val;
                    *f_average + *a + (*g_prev - *a) * du * du / (*eta4 * *eta4)
                } else {
                    let du = x_val - *eta4;
                    let one_m_eta = T::one() - *eta4;
                    *f_average + *a + (*g_next - *a) * du * du / (one_m_eta * one_m_eta)
                }
            }
            Self::Quadratic {
                x_prev,
                x_scaling,
                a,
                b,
                c,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                *a * x_val * x_val + *b * x_val + *c
            }
            Self::QuadraticMin {
                x1,
                x4,
                a,
                b,
                c,
                split,
                ..
            } => {
                let x_val_raw = (x - T::from_f64(*x1)) / (*x4 - *x1);
                let x_val = if let Some(sp) = split {
                    if x.val() <= sp.x2.val() {
                        x_val_raw / sp.x_ratio
                    } else if x.val() < sp.x3.val() {
                        return T::zero();
                    } else {
                        T::one() - (T::one() - x_val_raw) / sp.x_ratio
                    }
                } else {
                    x_val_raw
                };
                *c + *b * x_val + *a * x_val * x_val
            }
        }
    }

    #[inline]
    fn primitive(&self, x: T) -> T {
        match self {
            Self::EverywhereConstant {
                value,
                prev_primitive,
                x_prev,
            } => *prev_primitive + (x - T::from_f64(*x_prev)) * *value,
            Self::ConstantGrad {
                f_prev,
                prev_primitive,
                x_prev,
                f_grad,
            } => {
                let dx = x - T::from_f64(*x_prev);
                *prev_primitive + dx * (*f_prev + dx * *f_grad * 0.5)
            }
            Self::ConvexMonotone2 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta2,
                prev_primitive,
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if x_val.val() <= eta2.val() {
                    *prev_primitive + (*f_average * x_val + *g_prev * x_val) * *x_scaling
                } else {
                    let one_m_eta = T::one() - *eta2;
                    let e2 = *eta2 * *eta2;
                    let e3 = e2 * *eta2;
                    let x2 = x_val * x_val;
                    let x3 = x2 * x_val;
                    let cubic = (x3 - e3) / 3.0 - *eta2 * x2 + e2 * x_val;
                    *prev_primitive
                        + (*f_average * x_val
                            + *g_prev * x_val
                            + (*g_next - *g_prev) / (one_m_eta * one_m_eta) * cubic)
                            * *x_scaling
                }
            }
            Self::ConvexMonotone3 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta3,
                prev_primitive,
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                let e2 = *eta3 * *eta3;
                if x_val.val() <= eta3.val() {
                    let x2 = x_val * x_val;
                    let x3 = x2 * x_val;
                    let cubic = x3 / 3.0 - *eta3 * x2 + e2 * x_val;
                    *prev_primitive
                        + (*f_average * x_val + *g_next * x_val + (*g_prev - *g_next) / e2 * cubic)
                            * *x_scaling
                } else {
                    let e3 = e2 * *eta3;
                    *prev_primitive
                        + (*f_average * x_val
                            + *g_next * x_val
                            + (*g_prev - *g_next) / e2 * (e3 / 3.0))
                            * *x_scaling
                }
            }
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta4,
                prev_primitive,
                a,
                split,
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                let e2 = *eta4 * *eta4;
                if let Some(sp) = split {
                    if eta4.val() > 0.0 && (eta4.val() >= 1.0 || x.val() <= sp.x2.val()) {
                        let u = x_val / sp.x_ratio;
                        *prev_primitive
                            + sp.x_adjust
                                * ((sp.f_average
                                    + sp.a
                                    + (sp.g_prev - sp.a) / e2 * (e2 - *eta4 * u + u * u / 3.0))
                                    * u)
                    } else if x.val() <= sp.x3.val() {
                        *prev_primitive
                            + sp.x_adjust
                                * (sp.f_average * *eta4
                                    + sp.a * *eta4
                                    + (sp.g_prev - sp.a) * (*eta4 / 3.0))
                    } else {
                        let u = T::one() - (T::one() - x_val) / sp.x_ratio;
                        let u2 = u * u;
                        let u3 = u2 * u;
                        let e3 = e2 * *eta4;
                        let one_m_eta = T::one() - *eta4;
                        *prev_primitive
                            + sp.x_adjust
                                * (sp.f_average * u
                                    + sp.a * u
                                    + (sp.g_prev - sp.a) * (*eta4 / 3.0)
                                    + (sp.g_next - sp.a) / (one_m_eta * one_m_eta)
                                        * (u3 / 3.0 - *eta4 * u2 + e2 * u - e3 / 3.0))
                    }
                } else if eta4.val() > 0.0 && (eta4.val() >= 1.0 || x_val.val() <= eta4.val()) {
                    *prev_primitive
                        + ((*f_average
                            + *a
                            + (*g_prev - *a) / e2 * (e2 - *eta4 * x_val + x_val * x_val / 3.0))
                            * x_val)
                            * *x_scaling
                } else {
                    let x2 = x_val * x_val;
                    let x3 = x2 * x_val;
                    let e3 = e2 * *eta4;
                    let one_m_eta = T::one() - *eta4;
                    *prev_primitive
                        + (*f_average * x_val
                            + *a * x_val
                            + (*g_prev - *a) * (*eta4 / 3.0)
                            + (*g_next - *a) / (one_m_eta * one_m_eta)
                                * (x3 / 3.0 - *eta4 * x2 + e2 * x_val - e3 / 3.0))
                            * *x_scaling
                }
            }
            Self::Quadratic {
                x_prev,
                x_scaling,
                a,
                b,
                c,
                prev_primitive,
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                *prev_primitive
                    + ((*a / 3.0 * x_val * x_val + *b * 0.5 * x_val + *c) * x_val) * *x_scaling
            }
            Self::QuadraticMin {
                x1,
                x4,
                a,
                b,
                c,
                primitive1,
                x_scaling,
                split,
            } => {
                let x_val_raw = (x - T::from_f64(*x1)) / (*x4 - *x1);
                let x_val = if let Some(sp) = split {
                    if x.val() < sp.x2.val() {
                        x_val_raw / sp.x_ratio
                    } else if x.val() < sp.x3.val() {
                        return sp.primitive2;
                    } else {
                        T::one() - (T::one() - x_val_raw) / sp.x_ratio
                    }
                } else {
                    x_val_raw
                };
                *primitive1
                    + *x_scaling * ((*a / 3.0 * x_val * x_val + *b * 0.5 * x_val + *c) * x_val)
            }
        }
    }

    #[inline]
    fn derivative(&self, x: T) -> T {
        match self {
            Self::EverywhereConstant { .. } => T::zero(),
            Self::ConstantGrad { f_grad, .. } => *f_grad,
            Self::ConvexMonotone2 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                eta2,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if x_val.val() <= eta2.val() {
                    T::zero()
                } else {
                    let one_m_eta = T::one() - *eta2;
                    let du = x_val - *eta2;
                    ((*g_next - *g_prev) / (one_m_eta * one_m_eta) * (du * 2.0)) / *x_scaling
                }
            }
            Self::ConvexMonotone3 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                eta3,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if x_val.val() <= eta3.val() {
                    let du = *eta3 - x_val;
                    -(((*g_prev - *g_next) / (*eta3 * *eta3) * (du * 2.0)) / *x_scaling)
                } else {
                    T::zero()
                }
            }
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                eta4,
                a,
                split,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                if let Some(sp) = split {
                    if eta4.val() > 0.0 && (eta4.val() >= 1.0 || x.val() <= sp.x2.val()) {
                        let u = x_val / sp.x_ratio;
                        let du = *eta4 - u;
                        -(((sp.g_prev - sp.a) * (du * 2.0) / (*eta4 * *eta4)) / sp.x_adjust)
                    } else if x.val() < sp.x3.val() {
                        T::zero()
                    } else {
                        let u = T::one() - (T::one() - x_val) / sp.x_ratio;
                        let du = u - *eta4;
                        let one_m_eta = T::one() - *eta4;
                        ((sp.g_next - sp.a) * (du * 2.0) / (one_m_eta * one_m_eta)) / sp.x_adjust
                    }
                } else if eta4.val() > 0.0 && (eta4.val() >= 1.0 || x_val.val() <= eta4.val()) {
                    let du = *eta4 - x_val;
                    -(((*g_prev - *a) * (du * 2.0) / (*eta4 * *eta4)) / *x_scaling)
                } else {
                    let du = x_val - *eta4;
                    let one_m_eta = T::one() - *eta4;
                    ((*g_next - *a) * (du * 2.0) / (one_m_eta * one_m_eta)) / *x_scaling
                }
            }
            Self::Quadratic {
                x_prev,
                x_scaling,
                a,
                b,
                ..
            } => {
                let x_val = (x - T::from_f64(*x_prev)) / *x_scaling;
                (*a * (x_val * 2.0) + *b) / *x_scaling
            }
            Self::QuadraticMin {
                x1,
                x4,
                a,
                b,
                x_scaling,
                split,
                ..
            } => {
                let x_val_raw = (x - T::from_f64(*x1)) / (*x4 - *x1);
                let x_val = if let Some(sp) = split {
                    if x.val() <= sp.x2.val() {
                        x_val_raw / sp.x_ratio
                    } else if x.val() < sp.x3.val() {
                        return T::zero();
                    } else {
                        T::one() - (T::one() - x_val_raw) / sp.x_ratio
                    }
                } else {
                    x_val_raw
                };
                (*a * (x_val * 2.0) + *b) / *x_scaling
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum SectionHelper<T: Real> {
    Single(LeafSectionHelper<T>),
    Combo {
        quad: LeafSectionHelper<T>,
        conv_mono: LeafSectionHelper<T>,
        quadraticity: f64,
    },
}

impl<T: Real> SectionHelper<T> {
    #[inline]
    fn eval(&self, x: T) -> T {
        match self {
            Self::Single(h) => h.eval(x),
            Self::Combo {
                quad,
                conv_mono,
                quadraticity,
            } => quad.eval(x) * *quadraticity + conv_mono.eval(x) * (1.0 - *quadraticity),
        }
    }

    #[inline]
    fn primitive(&self, x: T) -> T {
        match self {
            Self::Single(h) => h.primitive(x),
            Self::Combo {
                quad,
                conv_mono,
                quadraticity,
            } => quad.primitive(x) * *quadraticity + conv_mono.primitive(x) * (1.0 - *quadraticity),
        }
    }

    #[inline]
    fn derivative(&self, x: T) -> T {
        match self {
            Self::Single(h) => h.derivative(x),
            Self::Combo {
                quad,
                conv_mono,
                quadraticity,
            } => {
                quad.derivative(x) * *quadraticity + conv_mono.derivative(x) * (1.0 - *quadraticity)
            }
        }
    }
}

/// Hagan & West (2006) convex-monotone 1D interpolator matching
/// `QuantLib::ConvexMonotoneInterpolation`.
///
/// For input grid `x_0 < x_1 < ... < x_{n-1}` and discrete section averages `y_1, ..., y_{n-1}`
/// (`y_0` is validated for finiteness and ignored per QuantLib's `dataSizeAdjustment = 1`
/// convention), constructs section-wise monotone/quadratic forward curves whose integral over
/// `[x_{i-1}, x_i]` recovers `(x_i - x_{i-1}) * y_i` identically.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexMonotoneInterpolator<T: Real = f64> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub quadraticity: f64,
    pub monotonicity: f64,
    pub force_positive: bool,
    pub constant_last_period: bool,
    sections: Vec<SectionHelper<T>>,
    extrapolation: LeafSectionHelper<T>,
}

impl<T: Real> ConvexMonotoneInterpolator<T> {
    pub const DEFAULT_QUADRATICITY: f64 = 0.3;
    pub const DEFAULT_MONOTONICITY: f64 = 0.7;
    pub const DEFAULT_FORCE_POSITIVE: bool = false;

    pub fn new(
        xs: Vec<f64>,
        ys: Vec<T>,
        quadraticity: f64,
        monotonicity: f64,
        force_positive: bool,
    ) -> Self {
        Self::try_new(xs, ys, quadraticity, monotonicity, force_positive)
            .expect("valid convex-monotone interpolation inputs")
    }

    pub fn new_default(xs: Vec<f64>, ys: Vec<T>) -> Self {
        Self::try_default(xs, ys).expect("valid convex-monotone interpolation inputs")
    }

    pub fn try_default(xs: Vec<f64>, ys: Vec<T>) -> Result<Self, InterpolationError> {
        Self::try_new(
            xs,
            ys,
            Self::DEFAULT_QUADRATICITY,
            Self::DEFAULT_MONOTONICITY,
            Self::DEFAULT_FORCE_POSITIVE,
        )
    }

    pub fn try_new(
        xs: Vec<f64>,
        ys: Vec<T>,
        quadraticity: f64,
        monotonicity: f64,
        force_positive: bool,
    ) -> Result<Self, InterpolationError> {
        Self::try_with_options(xs, ys, quadraticity, monotonicity, force_positive, false)
    }

    pub fn try_with_options(
        xs: Vec<f64>,
        ys: Vec<T>,
        quadraticity: f64,
        monotonicity: f64,
        force_positive: bool,
        constant_last_period: bool,
    ) -> Result<Self, InterpolationError> {
        TapeScope::rollback_on_err(|| {
            validate_nodes_min(&xs, &ys, 2)?;
            if !quadraticity.is_finite() || !monotonicity.is_finite() {
                return Err(InterpolationError::NonFiniteNode);
            }
            if !(0.0..=1.0).contains(&quadraticity) || !(0.0..=1.0).contains(&monotonicity) {
                return Err(InterpolationError::InvalidParameter);
            }
            if force_positive && ys[1..].iter().any(|v| v.val() < 0.0) {
                return Err(InterpolationError::NonPositiveNode);
            }

            let n = xs.len();
            if n == 2 {
                let single = LeafSectionHelper::EverywhereConstant {
                    value: ys[1],
                    prev_primitive: T::zero(),
                    x_prev: xs[0],
                };
                return Ok(Self {
                    x: xs,
                    y: ys,
                    quadraticity,
                    monotonicity,
                    force_positive,
                    constant_last_period,
                    sections: vec![SectionHelper::Single(single.clone())],
                    extrapolation: single,
                });
            }

            let mut f = vec![T::zero(); n];
            for i in 1..(n - 1) {
                let dx_prev = xs[i] - xs[i - 1];
                let dx = xs[i + 1] - xs[i];
                let sum_dx = dx + dx_prev;
                f[i] = ys[i] * (dx / sum_dx) + ys[i + 1] * (dx_prev / sum_dx);
            }
            f[0] = ys[1] * 1.5 - f[1] * 0.5;
            f[n - 1] = ys[n - 1] * 1.5 - f[n - 2] * 0.5;

            if force_positive {
                if f[0].val() < 0.0 {
                    f[0] = T::zero();
                }
                if f[n - 1].val() < 0.0 {
                    f[n - 1] = T::zero();
                }
            }

            let mut primitive = T::zero();
            let end_point = if constant_last_period { n - 1 } else { n };
            let mut sections = Vec::with_capacity(n - 1);

            for i in 1..end_point {
                let g_prev = f[i - 1] - ys[i];
                let g_next = f[i] - ys[i];
                let gp = g_prev.val();
                let gn = g_next.val();
                let flat_tol = 1.0e-14 * ys[i].val().abs().max(f64::MIN_POSITIVE);

                let section = if force_positive && ys[i].val() == 0.0 {
                    SectionHelper::Single(LeafSectionHelper::EverywhereConstant {
                        value: ys[i],
                        prev_primitive: primitive,
                        x_prev: xs[i - 1],
                    })
                } else if gp.abs() <= flat_tol && gn.abs() <= flat_tol {
                    if g_prev.has_nonzero_derivative_lanes()
                        || g_next.has_nonzero_derivative_lanes()
                    {
                        SectionHelper::Single(LeafSectionHelper::new_quadratic(
                            xs[i - 1],
                            xs[i],
                            f[i - 1],
                            f[i],
                            ys[i],
                            primitive,
                        ))
                    } else {
                        let dx = xs[i] - xs[i - 1];
                        SectionHelper::Single(LeafSectionHelper::ConstantGrad {
                            f_prev: f[i - 1],
                            prev_primitive: primitive,
                            x_prev: xs[i - 1],
                            f_grad: (f[i] - f[i - 1]) / dx,
                        })
                    }
                } else {
                    let mut q_eff = quadraticity;
                    let mut quad_helper = None;
                    let mut cm_helper = None;

                    if quadraticity > 0.0 {
                        if gp >= -2.0 * gn && gp > -0.5 * gn && force_positive {
                            quad_helper = Some(LeafSectionHelper::new_quadratic_min(
                                xs[i - 1],
                                xs[i],
                                f[i - 1],
                                f[i],
                                ys[i],
                                primitive,
                            ));
                        } else {
                            quad_helper = Some(LeafSectionHelper::new_quadratic(
                                xs[i - 1],
                                xs[i],
                                f[i - 1],
                                f[i],
                                ys[i],
                                primitive,
                            ));
                        }
                    }

                    if quadraticity < 1.0 {
                        if (gp > 0.0 && -0.5 * gp >= gn && gn >= -2.0 * gp)
                            || (gp < 0.0 && -0.5 * gp <= gn && gn <= -2.0 * gp)
                        {
                            q_eff = 1.0;
                            if quadraticity == 0.0 {
                                quad_helper = Some(if force_positive {
                                    LeafSectionHelper::new_quadratic_min(
                                        xs[i - 1],
                                        xs[i],
                                        f[i - 1],
                                        f[i],
                                        ys[i],
                                        primitive,
                                    )
                                } else {
                                    LeafSectionHelper::new_quadratic(
                                        xs[i - 1],
                                        xs[i],
                                        f[i - 1],
                                        f[i],
                                        ys[i],
                                        primitive,
                                    )
                                });
                            }
                        } else if (gp < 0.0 && gn > -2.0 * gp) || (gp > 0.0 && gn < -2.0 * gp) {
                            let eta = (g_next + g_prev * 2.0) / (g_next - g_prev);
                            let b2 = (1.0 + monotonicity) * 0.5;
                            cm_helper = Some(if eta.val() < b2 {
                                LeafSectionHelper::ConvexMonotone2 {
                                    x_prev: xs[i - 1],
                                    x_scaling: xs[i] - xs[i - 1],
                                    g_prev,
                                    g_next,
                                    f_average: ys[i],
                                    eta2: eta,
                                    prev_primitive: primitive,
                                }
                            } else {
                                LeafSectionHelper::new_cm4(
                                    xs[i - 1],
                                    xs[i],
                                    g_prev,
                                    g_next,
                                    ys[i],
                                    T::from_f64(b2),
                                    primitive,
                                    force_positive,
                                )
                            });
                        } else if (gp > 0.0 && gn < 0.0 && gn > -0.5 * gp)
                            || (gp < 0.0 && gn > 0.0 && gn < -0.5 * gp)
                        {
                            let eta = g_next / (g_next - g_prev) * 3.0;
                            let b3 = (1.0 - monotonicity) * 0.5;
                            cm_helper = Some(if eta.val() > b3 {
                                LeafSectionHelper::ConvexMonotone3 {
                                    x_prev: xs[i - 1],
                                    x_scaling: xs[i] - xs[i - 1],
                                    g_prev,
                                    g_next,
                                    f_average: ys[i],
                                    eta3: eta,
                                    prev_primitive: primitive,
                                }
                            } else {
                                LeafSectionHelper::new_cm4(
                                    xs[i - 1],
                                    xs[i],
                                    g_prev,
                                    g_next,
                                    ys[i],
                                    T::from_f64(b3),
                                    primitive,
                                    force_positive,
                                )
                            });
                        } else {
                            let mut eta = g_next / (g_prev + g_next);
                            let b2 = (1.0 + monotonicity) * 0.5;
                            let b3 = (1.0 - monotonicity) * 0.5;
                            if eta.val() > b2 {
                                eta = T::from_f64(b2);
                            }
                            if eta.val() < b3 {
                                eta = T::from_f64(b3);
                            }
                            cm_helper = Some(LeafSectionHelper::new_cm4(
                                xs[i - 1],
                                xs[i],
                                g_prev,
                                g_next,
                                ys[i],
                                eta,
                                primitive,
                                force_positive,
                            ));
                        }
                    }

                    if q_eff == 1.0 {
                        SectionHelper::Single(quad_helper.expect("quadratic helper"))
                    } else if q_eff == 0.0 {
                        SectionHelper::Single(cm_helper.expect("convex-monotone helper"))
                    } else {
                        SectionHelper::Combo {
                            quad: quad_helper.expect("quadratic helper"),
                            conv_mono: cm_helper.expect("convex-monotone helper"),
                            quadraticity: q_eff,
                        }
                    }
                };

                sections.push(section);
                primitive += ys[i] * (xs[i] - xs[i - 1]);
            }

            let extrapolation = if constant_last_period {
                let last_const = LeafSectionHelper::EverywhereConstant {
                    value: ys[n - 1],
                    prev_primitive: primitive,
                    x_prev: xs[n - 2],
                };
                sections.push(SectionHelper::Single(last_const.clone()));
                last_const
            } else {
                let x_last = xs[n - 1];
                let val_last = sections
                    .last()
                    .expect("non-empty sections")
                    .eval(T::from_f64(x_last));
                LeafSectionHelper::EverywhereConstant {
                    value: val_last,
                    prev_primitive: primitive,
                    x_prev: x_last,
                }
            };

            Ok(Self {
                x: xs,
                y: ys,
                quadraticity,
                monotonicity,
                force_positive,
                constant_last_period,
                sections,
                extrapolation,
            })
        })
    }

    /// Locate the section index matching `std::map::upper_bound(zv)` on keys `x[1..n]`.
    #[inline]
    fn locate_section(&self, zv: f64) -> Option<usize> {
        let n = self.x.len();
        if zv >= self.x[n - 1] {
            None
        } else {
            let idx = self.x[1..].partition_point(|&xk| xk <= zv);
            Some(idx.min(self.sections.len() - 1))
        }
    }

    pub fn eval(&self, z: T) -> T {
        if !z.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        match self.locate_section(z.val()) {
            Some(idx) => self.sections[idx].eval(z),
            None => self.extrapolation.eval(z),
        }
    }

    pub fn primitive(&self, z: T) -> T {
        if !z.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        match self.locate_section(z.val()) {
            Some(idx) => self.sections[idx].primitive(z),
            None => self.extrapolation.primitive(z),
        }
    }

    pub fn derivative(&self, z: T) -> T {
        if !z.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        match self.locate_section(z.val()) {
            Some(idx) => self.sections[idx].derivative(z),
            None => self.extrapolation.derivative(z),
        }
    }
}

impl<T: Real> Interpolator1D<T> for ConvexMonotoneInterpolator<T> {
    fn eval(&self, x: T) -> T {
        ConvexMonotoneInterpolator::eval(self, x)
    }

    fn derivative(&self, x: T) -> T {
        ConvexMonotoneInterpolator::derivative(self, x)
    }
}
