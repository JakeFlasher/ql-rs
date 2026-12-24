use crate::QlError;
use ql_ad::Real;
use std::f64::consts::{FRAC_PI_2, LN_2, PI};

/// Godfrey $g = 7, n = 9$ Lanczos coefficients for $\ln\Gamma(z)$.
const LANCZOS_C: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

const HALF_LN_TAU: f64 = 0.918_938_533_204_672_7;
const LN_PI: f64 = 1.144_729_885_849_400_2;

/// Generic complex number over `T: Real` preserving exact AD lanes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cx<T: Real> {
    pub(super) re: T,
    pub(super) im: T,
}

impl<T: Real> Cx<T> {
    #[inline]
    pub(super) fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(super) fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    pub(super) fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    pub(super) fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    pub(super) fn div(self, o: Self) -> Result<Self, QlError> {
        let scale = o.re.val().abs().max(o.im.val().abs());
        if !scale.is_finite() || scale == 0.0 {
            return Err(QlError::InvalidArgument("complex division by zero"));
        }
        let (x, y) = (o.re / scale, o.im / scale);
        let den = x * x + y * y;
        let (a, b) = (self.re / scale, self.im / scale);
        Ok(Self::new((a * x + b * y) / den, (b * x - a * y) / den))
    }

    #[inline]
    pub(super) fn exp(self) -> Self {
        let e = self.re.exp();
        Self::new(e * self.im.cos(), e * self.im.sin())
    }

    #[inline]
    fn ln_with_branch(self, force_uhp: bool) -> Result<Self, QlError> {
        let scale = self.re.val().abs().max(self.im.val().abs());
        if !scale.is_finite() || scale == 0.0 {
            return Err(QlError::InvalidArgument("complex logarithm at zero"));
        }
        let x = self.re / scale;
        let y = self.im / scale;
        let mag = (x * x + y * y).ln() * 0.5 + scale.ln();
        let sign = if force_uhp {
            1.0
        } else {
            1.0_f64.copysign(self.im.val())
        };
        let arg = if self.re.val().abs() >= self.im.val().abs() {
            let a = (self.im / self.re).atan();
            if self.re.val().is_sign_negative() {
                a + PI * sign
            } else {
                a
            }
        } else {
            T::from_f64(FRAC_PI_2 * sign) - (self.re / self.im).atan()
        };
        Ok(Self::new(mag, arg))
    }

    #[inline]
    pub(super) fn ln(self) -> Result<Self, QlError> {
        self.ln_with_branch(false)
    }

    /// Complex logarithm on the closed upper half-plane $\operatorname{Im}(z) \ge 0$ with
    /// continuous branch $\operatorname{Arg}(z) \in [0, \pi]$ (never flipping to $-\pi$ on
    /// negative real axis with `-0.0` imaginary part).
    #[inline]
    fn ln_uhp(self) -> Result<Self, QlError> {
        self.ln_with_branch(true)
    }
}

fn lanczos_ln_gamma_right_half<T: Real>(z: Cx<T>) -> Result<Cx<T>, QlError> {
    let w = Cx::new(z.re - 1.0, z.im);
    let mut sum = Cx::new(T::from_f64(LANCZOS_C[0]), T::zero());
    for (k, &ck) in LANCZOS_C.iter().enumerate().skip(1) {
        let term = Cx::new(T::from_f64(ck), T::zero()).div(Cx::new(w.re + k as f64, w.im))?;
        sum = sum.add(term);
    }
    let t = Cx::new(w.re + 7.5, w.im);
    let log_t = t.ln()?;
    let log_sum = sum.ln()?;
    let w_plus_half = Cx::new(w.re + 0.5, w.im);
    let res = Cx::new(T::from_f64(HALF_LN_TAU), T::zero())
        .add(w_plus_half.mul(log_t))
        .sub(t)
        .add(log_sum);
    if !res.re.all_lanes_finite() || !res.im.all_lanes_finite() {
        return Err(QlError::InvalidArgument("non-finite complex ln_gamma"));
    }
    Ok(res)
}

/// Holomorphic reflection branch of $\ln\Gamma(z)$ for $\operatorname{Re}(z) < 1/2$ and
/// $\operatorname{Im}(z) \ge 0$, continuous on $\mathbb{C}\setminus(-\infty, 0]$ with upper
/// boundary values on $(-\infty, 0)\setminus\mathbb{Z}$.
fn reflected_ln_gamma_upper<T: Real>(re: T, im: T) -> Result<Cx<T>, QlError> {
    let one_minus_z = Cx::new(T::one() - re, -im);
    let lg_reflected = lanczos_ln_gamma_right_half(one_minus_z)?;
    // Exact integer range reduction re = n + r, r in [-0.5, 0.5], avoiding IEEE-754 sin(n*pi)
    // swamping near negative integer poles while preserving all AD lanes on re.
    let n = re.val().round();
    let r = re - T::from_f64(n);
    let pi_r = r * PI;
    let pi_y = im * PI;
    let ln_sin_pi_z = if im.val() > 2.0 {
        let exp_term = Cx::new(-pi_y * 2.0, pi_r * 2.0).exp();
        let corr = Cx::new(T::one() - exp_term.re, -exp_term.im).ln()?;
        Cx::new(pi_y - LN_2, T::from_f64(FRAC_PI_2 - n * PI) - pi_r).add(corr)
    } else {
        // For r in [-0.5, 0.5] and y >= 0, Im(sin(pi*(r+iy))) = cos(pi*r)*sinh(pi*y) >= 0,
        // so Arg_UHP(sin(pi*(r+iy))) in [0, pi] matches the unwrapped asymptotic branch
        // with exact winding shift -n*pi across every vertical line Re(z) = -m - 0.5.
        let sin_pi_r_iy = Cx::new(pi_r.sin() * pi_y.cosh(), pi_r.cos() * pi_y.sinh());
        let ln_s = sin_pi_r_iy.ln_uhp()?;
        Cx::new(ln_s.re, ln_s.im - n * PI)
    };
    let out = Cx::new(T::from_f64(LN_PI), T::zero())
        .sub(ln_sin_pi_z)
        .sub(lg_reflected);
    if !out.re.all_lanes_finite() || !out.im.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite reflected complex ln_gamma",
        ));
    }
    Ok(out)
}

/// Generic complex $\ln\Gamma(z)$ via Godfrey's Lanczos expansion ($g = 7, n = 9$) for
/// $\operatorname{Re}(z) \ge 1/2$ and Euler's exact single-valued holomorphic reflection formula
/// on $\mathbb{C}\setminus(-\infty, 0]$ for $\operatorname{Re}(z) < 1/2$.
/// Supports `f64`, `Dual`, `Dual2`, and `TapeVar`.
pub fn complex_ln_gamma<T: Real>(re: T, im: T) -> Result<(T, T), QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !re.all_lanes_finite() || !im.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "complex_ln_gamma requires finite inputs",
            ));
        }
        let z = Cx::new(re, im);
        if re.val() >= 0.5 {
            let out = lanczos_ln_gamma_right_half(z)?;
            return Ok((out.re, out.im));
        }
        // Reject only exact poles at non-positive integers z = 0, -1, -2, ...
        if im.val() == 0.0 && re.val() <= 0.0 && (re.val() - re.val().round()).abs() == 0.0 {
            return Err(QlError::InvalidArgument(
                "complex_ln_gamma pole at non-positive integer",
            ));
        }
        if im.val() < 0.0 {
            let conj = reflected_ln_gamma_upper(re, -im)?;
            return Ok((conj.re, -conj.im));
        }
        let out = reflected_ln_gamma_upper(re, im)?;
        Ok((out.re, out.im))
    })
}

#[inline]
pub(super) fn validate_hurd_zhou_contour(eps1: f64, eps2: f64) -> Result<(), QlError> {
    if !eps1.is_finite() || !eps2.is_finite() || eps2 <= 0.0 || eps1 + eps2 >= -1.0 {
        return Err(QlError::InvalidArgument(
            "Hurd-Zhou damping contour requires finite eps2 > 0 and eps1 + eps2 < -1",
        ));
    }
    Ok(())
}

/// Logarithm of the Hurd–Zhou (2010) 2D spread-call payoff transform
/// $\ln \hat{P}(u_1 + i\epsilon_1, u_2 + i\epsilon_2) = \ln\Gamma(i(u_1 + u_2 + i(\epsilon_1 + \epsilon_2)) - 1) + \ln\Gamma(-i(u_2 + i\epsilon_2)) - \ln\Gamma(i(u_1 + i\epsilon_1) + 1)$,
/// requiring $\epsilon_2 > 0$ and $\epsilon_1 + \epsilon_2 < -1$.
pub fn hurd_zhou_log_payoff_transform<T: Real>(
    u1: T,
    u2: T,
    eps1: T,
    eps2: T,
) -> Result<(T, T), QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [u1, u2, eps1, eps2].iter().any(|x| !x.all_lanes_finite()) {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou payoff transform requires finite arguments",
            ));
        }
        validate_hurd_zhou_contour(eps1.val(), eps2.val())?;
        let (r1, i1) = complex_ln_gamma(-(eps1 + eps2 + 1.0), u1 + u2)?;
        let (r2, i2) = complex_ln_gamma(eps2, -u2)?;
        let (r3, i3) = complex_ln_gamma(T::one() - eps1, u1)?;
        Ok((r1 + r2 - r3, i1 + i2 - i3))
    })
}

/// Complex Hurd–Zhou (2010) spread-call payoff transform $\hat{P}(u_1 + i\epsilon_1, u_2 + i\epsilon_2)$.
pub fn hurd_zhou_payoff_transform<T: Real>(
    u1: T,
    u2: T,
    eps1: T,
    eps2: T,
) -> Result<(T, T), QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (lr, li) = hurd_zhou_log_payoff_transform(u1, u2, eps1, eps2)?;
        let val = Cx::new(lr, li).exp();
        if !val.re.all_lanes_finite() || !val.im.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite Hurd-Zhou payoff transform",
            ));
        }
        Ok((val.re, val.im))
    })
}
