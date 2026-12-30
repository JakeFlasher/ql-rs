use crate::mbs_and_cpi::{logistic_sigmoid, monthly_mortality, monthly_principal};
use ql_ad::{Real, smooth_positive_part};
use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};

const WIDTH: f64 = 1e-4;

// Both ordinary and centered passes run the same payment waterfall.
pub(crate) trait Scenario<T: Real>:
    Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
{
    const CENTERED: bool;
    fn flat(x: T) -> Self;
    fn shifted(x: T, shift: f64) -> Self;
    fn center(self) -> T;
    fn scale(self, x: T) -> Self;
    fn minimum(self, other: Self) -> Self;
    fn positive(self) -> Self;
    fn quotient(self, den: Self) -> Self;
    fn logistic(self) -> Self;
    fn exponential(self) -> Self;
    fn smooth_positive(self) -> Self;
    fn principal(self, scheduled: T, cpr: Self) -> Self;
}

impl<T: Real> Scenario<T> for T {
    const CENTERED: bool = false;
    fn flat(x: T) -> Self {
        x
    }
    fn shifted(x: T, _: f64) -> Self {
        x
    }
    fn center(self) -> T {
        self
    }
    #[inline]
    fn scale(self, x: T) -> Self {
        self * x
    }
    fn minimum(self, other: Self) -> Self {
        self.min_val(other)
    }
    fn positive(self) -> Self {
        self.max_val(T::zero())
    }
    fn quotient(self, den: Self) -> Self {
        self / den
    }
    fn logistic(self) -> Self {
        logistic_sigmoid(self)
    }
    fn exponential(self) -> Self {
        self.exp()
    }
    fn smooth_positive(self) -> Self {
        smooth_positive_part(self, WIDTH).0
    }
    fn principal(self, scheduled: T, cpr: Self) -> Self {
        monthly_principal(self, scheduled, monthly_mortality(cpr)).0
    }
}
// Values on a symmetric finite-bump stencil are v + s*b + s²*c for
// s = -1, 0, 1. Keep the two changes separate from the level. These
// are price differences at the requested bump, including any branch
// changes, with s³=s in products.
#[derive(Clone, Copy)]
pub(crate) struct Bump<T: Real> {
    v: T,
    pub(crate) odd: T,
    pub(crate) even: T,
}
impl<T: Real> Scenario<T> for Bump<T> {
    const CENTERED: bool = true;
    fn center(self) -> T {
        self.v
    }
    fn flat(v: T) -> Self {
        Self::new(v, T::zero(), T::zero())
    }

    fn shifted(v: T, shift: f64) -> Self {
        Self::new(v, v * shift.sinh(), v * (2. * (0.5 * shift).sinh().powi(2)))
    }
    fn scale(self, x: T) -> Self {
        Self::new(self.v * x, self.odd * x, self.even * x)
    }

    fn minimum(self, o: Self) -> Self {
        let (v, other, first) = if self.v.val() <= o.v.val() {
            (self, o, true)
        } else {
            (o, self, false)
        };
        // Difference the two claims before choosing the shifted branch.
        let diff = other - v;
        let decrease = |x: T| {
            if x.val() < 0. || !first && x.val() == 0. {
                x
            } else {
                T::zero()
            }
        };
        let u = decrease(diff.v + diff.even + diff.odd);
        let d = decrease(diff.v + diff.even - diff.odd);
        Self {
            v: v.v,
            odd: v.odd + (u - d) * 0.5,
            even: v.even + (u + d) * 0.5,
        }
    }
    fn positive(self) -> Self {
        let zero = Self::flat(T::zero());
        zero - (zero - self).minimum(zero)
    }
    fn quotient(self, den: Self) -> Self {
        // Solve for the odd and even parts of q from q * den = self.
        let v = self.v / den.v;
        let center = den.v + den.even;
        let slope = den.odd / center;
        let b = (self.odd - v * den.odd) / center;
        let c = (self.even - v * den.even) / center;
        let div = T::one() - slope * slope;
        Self::new(v, (b - slope * c) / div, (c - slope * b) / div)
    }

    fn logistic(self) -> Self {
        if self.large_change(1.) {
            return self.sample(logistic_sigmoid);
        }
        let one = Self::flat(T::one());
        if self.v.val() < 0. {
            let e = self.exp_change(self.v.exp());
            e.quotient(one + e)
        } else {
            let d = self.scale(T::from_f64(-1.));
            one.quotient(one + d.exp_change(d.v.exp()))
        }
    }
    fn exponential(self) -> Self {
        if self.large_change(1.) {
            return self.sample(Real::exp);
        }
        self.exp_change(self.v.exp())
    }
    fn smooth_positive(self) -> Self {
        if self.large_change(self.v.val().abs().max(WIDTH)) {
            return self.sample(|x| smooth_positive_part(x, WIDTH).0);
        }
        let v = smooth_positive_part(self.v, WIDTH).0;
        let unit = self.v.val().hypot(WIDTH);
        let scaled = self.scale(T::from_f64(1. / unit));
        let y = scaled * scaled + Self::flat(T::from_f64((WIDTH / unit).powi(2)));
        let root = y
            .log_change()
            .scale(T::from_f64(0.5))
            .exp_change(y.v.sqrt() * unit);
        let delta = if self.v.val() < 0. {
            Self::flat(T::from_f64(0.5 * WIDTH * WIDTH)).quotient(root - self)
        } else {
            (self + root).scale(T::from_f64(0.5))
        };
        Self { v, ..delta }
    }

    fn principal(self, scheduled: T, cpr: Self) -> Self {
        let due = self.scale(scheduled);
        due + (self - due) * cpr.mortality()
    }
}
impl<T: Real> Bump<T> {
    pub(crate) fn new(v: T, odd: T, even: T) -> Self {
        Self { v, odd, even }
    }

    pub(crate) fn burnout(self, exponent: T) -> Self {
        let weight = |x: T| {
            if x.val() > 0. {
                (x.ln() * exponent).exp()
            } else {
                // A fully prepaid cohort contributes no more cash.
                T::zero()
            }
        };
        if self.v.val() <= 0. || self.large_change(self.v.val()) {
            return self.sample(weight);
        }
        let delta = self.log_change().scale(exponent);
        if delta.large_change(1.) {
            self.sample(weight)
        } else {
            delta.exp_change(weight(self.v))
        }
    }
    // Use direct shifted values when the change is large relative to
    // the local scale, outside the well-conditioned logarithm region.
    fn large_change(self, scale: f64) -> bool {
        self.odd.val().abs() + self.even.val().abs() > 0.5 * scale
    }

    fn sample(self, f: impl Fn(T) -> T) -> Self {
        let v = f(self.v);
        let u = f(self.v + self.even + self.odd) - v;
        let d = f(self.v + self.even - self.odd) - v;
        Self::new(v, (u - d) * 0.5, (u + d) * 0.5)
    }
    fn log_change(self) -> Self {
        // Half log-ratio and log geometric mean relative to the center.
        let b = self.odd / self.v;
        let c = self.even / self.v;
        let odd = ((b * 2.) / (T::one() + c - b)).ln_1p() * 0.5;
        let even = (c * (T::from_f64(2.) + c) - b * b).ln_1p() * 0.5;
        Self {
            v: T::zero(),
            odd,
            even,
        }
    }
    // exp(c ± b) split using cosh(b) - 1 = 2 sinh²(b/2).
    fn exp_change(self, v: T) -> Self {
        let ec = self.even.exp();
        let sh = (self.odd * 0.5).sinh();
        Self::new(
            v,
            v * ec * self.odd.sinh(),
            v * (self.even.exp_m1() + ec * (sh * sh) * 2.),
        )
    }

    fn product(self, o: Self) -> Self {
        Self::new(
            self.v * o.v,
            self.odd * (o.v + o.even) + (self.v + self.even) * o.odd,
            self.even * (o.v + o.even) + self.v * o.even + self.odd * o.odd,
        )
    }
    pub(crate) fn mortality(self) -> Self {
        let one = Self::flat(T::one());
        let survival = one - self;
        if survival.v.val() == 0. || self.large_change(survival.v.val()) {
            return self.sample(|cpr| monthly_mortality(cpr.min_val(T::one())));
        }
        let v = monthly_mortality(self.v);
        let shifted = survival
            .log_change()
            .scale(T::from_f64(1. / 12.))
            .exp_change(v - 1.);
        Self { v, ..shifted }
    }
}
impl<T: Real> Add for Bump<T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.v + o.v, self.odd + o.odd, self.even + o.even)
    }
}
impl<T: Real> Sub for Bump<T> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.v - o.v, self.odd - o.odd, self.even - o.even)
    }
}
impl<T: Real> Mul for Bump<T> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.product(o)
    }
}
impl<T: Real> Mul<f64> for Bump<T> {
    type Output = Self;
    fn mul(self, x: f64) -> Self {
        Self::new(self.v * x, self.odd * x, self.even * x)
    }
}
impl<T: Real> AddAssign for Bump<T> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl<T: Real> SubAssign for Bump<T> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}
