//! Multivariate factor-subordinated Lévy processes and Hurd–Zhou (2010) 2D Fourier / 2D-FFT
//! spread & exchange option pricing.
//!
//! Implements:
//! - Ballotta & Bonfiglioli (2016) linear factor Lévy models composing any [`LevyModel`] into
//!   correlated multi-asset log-return processes with exact risk-neutral drift compensators,
//!   analytical pairwise covariances/correlations, and strip-certified joint characteristic
//!   functions.
//! - Hurd & Zhou (2010), *A Fourier Transform Method for Spread Option Pricing*, SIAM J. Financial
//!   Math. 1(1), 142–157: generic `<T: Real>` complex Lanczos $\ln\Gamma(z)$ with overflow-safe
//!   reflection, high-order graded 2D Gauss–Legendre pricing, $O(N^2 \log N)$ 2D radix-2 FFT grid
//!   valuation (bilinear & bicubic Lagrange lookup), and exact 1D Esscher–Lewis Margrabe
//!   reduction at $K = 0$.
//! - 1D Implicit Function Theorem (IFT) implied correlation and implied spread-volatility
//!   inversion supporting `f64`, `Dual`, `Dual2`, and `TapeVar` with zero-leak tape rollback.

mod gaussian_spread;
use crate::fft::radix2_fft_in_place;
use crate::{
    BlackScholesLevy, CgmyProcess, KouJumpDiffusion, LevyModel, MertonJumpDiffusion, QlError,
    VarianceGamma,
};
use gaussian_spread::GaussianSingularGap;
use ql_ad::Real;
use ql_instruments::OptionType;
use std::f64::consts::{FRAC_PI_2, LN_2, PI, TAU};

/// Positive half of 16-point Gauss–Legendre nodes on $[-1, 1]$.
const GL16_HALF_NODES: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_4,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

/// Positive half of 16-point Gauss–Legendre weights on $[-1, 1]$.
const GL16_HALF_WEIGHTS: [f64; 8] = [
    0.189_450_610_455_068_47,
    0.182_603_415_044_923_6,
    0.169_156_519_395_002_56,
    0.149_595_988_816_576_82,
    0.124_628_971_255_533_95,
    0.095_158_511_682_492_9,
    0.062_253_523_938_647_78,
    0.027_152_459_411_754_058,
];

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
struct Cx<T: Real> {
    re: T,
    im: T,
}

impl<T: Real> Cx<T> {
    #[inline]
    fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    fn div(self, o: Self) -> Result<Self, QlError> {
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
    fn exp(self) -> Self {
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
    fn ln(self) -> Result<Self, QlError> {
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
fn validate_hurd_zhou_contour(eps1: f64, eps2: f64) -> Result<(), QlError> {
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

/// Heterogeneous sum type wrapping every built-in [`LevyModel`] for multi-factor composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LevyComponent<T: Real = f64> {
    BlackScholes(BlackScholesLevy<T>),
    VarianceGamma(VarianceGamma<T>),
    Merton(MertonJumpDiffusion<T>),
    Kou(KouJumpDiffusion<T>),
    Cgmy(CgmyProcess<T>),
}

macro_rules! impl_levy_component_from {
    ($($variant:ident($inner:ident)),+ $(,)?) => {
        $(
            impl<T: Real> From<$inner<T>> for LevyComponent<T> {
                fn from(v: $inner<T>) -> Self {
                    Self::$variant(v)
                }
            }
        )+
    };
}

impl_levy_component_from!(
    BlackScholes(BlackScholesLevy),
    VarianceGamma(VarianceGamma),
    Merton(MertonJumpDiffusion),
    Kou(KouJumpDiffusion),
    Cgmy(CgmyProcess),
);

macro_rules! dispatch_levy_component {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            Self::BlackScholes($m) => $body,
            Self::VarianceGamma($m) => $body,
            Self::Merton($m) => $body,
            Self::Kou($m) => $body,
            Self::Cgmy($m) => $body,
        }
    };
}

impl<T: Real> LevyModel<T> for LevyComponent<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        dispatch_levy_component!(self, m => m.exponential_moment_is_finite(beta))
    }

    fn gaussian_diffusion_vol(&self) -> Option<T> {
        dispatch_levy_component!(self, m => m.gaussian_diffusion_vol())
    }

    fn martingale_compensator(&self) -> T {
        dispatch_levy_component!(self, m => m.martingale_compensator())
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        dispatch_levy_component!(self, m => m.char_exponent(u))
    }

    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        dispatch_levy_component!(self, m => m.char_exponent_shifted(u, beta))
    }

    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T) {
        dispatch_levy_component!(self, m => m.cumulants(rate, div_yield, expiry))
    }
}

/// Marginal log-return cumulants $(c_1, c_2, c_4)$ at expiry $T$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarginalCumulants<T: Real = f64> {
    pub c1: T,
    pub c2: T,
    pub c4: T,
}

#[inline]
fn require_moment_finite<T: Real, M: LevyModel<T>>(
    model: &M,
    beta: f64,
    context: &'static str,
) -> Result<(), QlError> {
    if !beta.is_finite() {
        return Err(QlError::InvalidArgument(context));
    }
    match model.exponential_moment_is_finite(beta)? {
        Some(true) => Ok(()),
        Some(false) | None => Err(QlError::InvalidArgument(context)),
    }
}

#[inline]
fn raw_unit_cumulants<T: Real, M: LevyModel<T>>(model: &M) -> (T, T, T) {
    let (c1_rn, c2, c4) = model.cumulants(T::zero(), T::zero(), T::one());
    let k1 = c1_rn - model.martingale_compensator();
    (k1, c2, c4)
}

/// General $d$-asset Ballotta–Bonfiglioli (2016) linear factor Lévy process:
/// $X_j(T) = \mu_j T + \sum_{k=1}^F A_{jk} Z_k(T) + Y_j(T)$, $j = 0, \dots, d - 1$.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiAssetFactorLevy<
    T: Real = f64,
    Z: LevyModel<T> = LevyComponent<T>,
    Y: LevyModel<T> = LevyComponent<T>,
> {
    pub factors: Vec<Z>,
    /// $d \times F$ factor loading matrix (`loadings[j][k]` $= A_{jk}$).
    pub loadings: Vec<Vec<T>>,
    pub idiosyncratic: Vec<Y>,
    pub risk_free_rate: T,
    pub dividend_yields: Vec<T>,
}

impl<T: Real, Z: LevyModel<T>, Y: LevyModel<T>> MultiAssetFactorLevy<T, Z, Y> {
    /// Construct and validate a $d$-asset linear factor Lévy model.
    pub fn new(
        factors: Vec<Z>,
        loadings: Vec<Vec<T>>,
        idiosyncratic: Vec<Y>,
        risk_free_rate: T,
        dividend_yields: Vec<T>,
    ) -> Result<Self, QlError> {
        let model = Self {
            factors,
            loadings,
            idiosyncratic,
            risk_free_rate,
            dividend_yields,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn dimension(&self) -> usize {
        self.idiosyncratic.len()
    }

    pub fn num_factors(&self) -> usize {
        self.factors.len()
    }

    /// Certify dimensions, finiteness, and finite stock martingale moments for every component.
    pub fn validate(&self) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.idiosyncratic.len();
            let f = self.factors.len();
            if d == 0 || self.dividend_yields.len() != d || self.loadings.len() != d {
                return Err(QlError::InvalidArgument(
                    "inconsistent multi-asset factor Levy dimensions",
                ));
            }
            if !self.risk_free_rate.all_lanes_finite()
                || self.dividend_yields.iter().any(|q| !q.all_lanes_finite())
            {
                return Err(QlError::InvalidArgument(
                    "multi-asset factor Levy rates and yields must be finite",
                ));
            }
            for row in &self.loadings {
                if row.len() != f || row.iter().any(|a| !a.all_lanes_finite()) {
                    return Err(QlError::InvalidArgument(
                        "invalid multi-asset factor loading matrix",
                    ));
                }
            }
            for y in &self.idiosyncratic {
                require_moment_finite(y, 1.0, "idiosyncratic Levy process lacks stock moment")?;
                require_moment_finite(y, 0.0, "invalid idiosyncratic Levy process")?;
            }
            for (k, z) in self.factors.iter().enumerate() {
                require_moment_finite(z, 0.0, "invalid systematic factor Levy process")?;
                for row in &self.loadings {
                    require_moment_finite(
                        z,
                        row[k].val(),
                        "factor loading lies outside factor exponential-moment strip",
                    )?;
                }
            }
            for j in 0..d {
                let mu = self.risk_neutral_drift_unchecked(j);
                if !mu.all_lanes_finite() {
                    return Err(QlError::InvalidArgument(
                        "non-finite multi-asset risk-neutral drift compensator",
                    ));
                }
            }
            Ok(())
        })
    }

    fn risk_neutral_drift_unchecked(&self, asset: usize) -> T {
        let mut mu = self.risk_free_rate - self.dividend_yields[asset]
            + self.idiosyncratic[asset].martingale_compensator();
        for (z, &a) in self.factors.iter().zip(&self.loadings[asset]) {
            mu -= z.char_exponent_shifted(T::zero(), a).0;
        }
        mu
    }

    /// Exact risk-neutral drift $\mu_j = r - q_j - \sum_k \psi_{Z_k}(-i A_{jk}) - \psi_{Y_j}(-i)$.
    pub fn risk_neutral_drift(&self, asset: usize) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if asset >= self.dimension() {
                return Err(QlError::InvalidArgument("asset index out of bounds"));
            }
            Ok(self.risk_neutral_drift_unchecked(asset))
        })
    }

    /// Vector of all $d$ exact risk-neutral drift compensators.
    pub fn risk_neutral_drifts(&self) -> Result<Vec<T>, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            Ok((0..self.dimension())
                .map(|j| self.risk_neutral_drift_unchecked(j))
                .collect())
        })
    }

    /// Validate that imaginary contour shifts $\epsilon \in \mathbb{R}^d$ lie inside the certified
    /// exponential-moment strip of every idiosyncratic and systematic factor process.
    pub fn validate_strip(&self, eps: &[f64]) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if eps.len() != self.dimension() || eps.iter().any(|e| !e.is_finite()) {
                return Err(QlError::InvalidArgument("invalid complex contour shifts"));
            }
            for (y, &e) in self.idiosyncratic.iter().zip(eps) {
                require_moment_finite(
                    y,
                    -e,
                    "damping contour violates idiosyncratic exponential-moment strip",
                )?;
            }
            for (k, z) in self.factors.iter().enumerate() {
                let beta_k: f64 = self
                    .loadings
                    .iter()
                    .zip(eps)
                    .map(|(row, &e)| -row[k].val() * e)
                    .sum();
                require_moment_finite(
                    z,
                    beta_k,
                    "damping contour violates factor exponential-moment strip",
                )?;
            }
            Ok(())
        })
    }

    /// Exact marginal cumulants $(c_1, c_2, c_4)$ of $X_j(T)$ at expiry $T$.
    pub fn marginal_cumulants(
        &self,
        asset: usize,
        expiry: T,
    ) -> Result<MarginalCumulants<T>, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if asset >= self.dimension() || !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument(
                    "invalid asset index or expiry for cumulants",
                ));
            }
            let (mut k1, mut k2, mut k4) = raw_unit_cumulants(&self.idiosyncratic[asset]);
            k1 += self.risk_neutral_drift_unchecked(asset);
            for (z, &a) in self.factors.iter().zip(&self.loadings[asset]) {
                let (z1, z2, z4) = raw_unit_cumulants(z);
                let a2 = a * a;
                k1 += a * z1;
                k2 += a2 * z2;
                k4 += a2 * a2 * z4;
            }
            Ok(MarginalCumulants {
                c1: k1 * expiry,
                c2: k2 * expiry,
                c4: k4 * expiry,
            })
        })
    }

    /// Exact pairwise log-return covariance $\operatorname{Cov}(X_i(T), X_j(T))$.
    pub fn covariance(&self, i: usize, j: usize, expiry: T) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            let d = self.dimension();
            if i >= d || j >= d || !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument(
                    "invalid indices or expiry for covariance",
                ));
            }
            let mut unit_cov = if i == j {
                raw_unit_cumulants(&self.idiosyncratic[i]).1
            } else {
                T::zero()
            };
            for (k, z) in self.factors.iter().enumerate() {
                let z2 = raw_unit_cumulants(z).1;
                unit_cov += self.loadings[i][k] * self.loadings[j][k] * z2;
            }
            Ok(unit_cov * expiry)
        })
    }

    /// Full $d \times d$ log-return covariance matrix at expiry $T$.
    pub fn covariance_matrix(&self, expiry: T) -> Result<Vec<Vec<T>>, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry for covariance"));
            }
            let d = self.dimension();
            let factor_vars: Vec<T> = self
                .factors
                .iter()
                .map(|z| raw_unit_cumulants(z).1)
                .collect();
            let idio_vars: Vec<T> = self
                .idiosyncratic
                .iter()
                .map(|y| raw_unit_cumulants(y).1)
                .collect();
            let mut mat = vec![vec![T::zero(); d]; d];
            for i in 0..d {
                for j in i..d {
                    let mut cov = if i == j { idio_vars[i] } else { T::zero() };
                    for (k, &zv) in factor_vars.iter().enumerate() {
                        cov += self.loadings[i][k] * self.loadings[j][k] * zv;
                    }
                    let scaled = cov * expiry;
                    mat[i][j] = scaled;
                    mat[j][i] = scaled;
                }
            }
            Ok(mat)
        })
    }

    /// Exact time-invariant pairwise log-return linear correlation $\operatorname{Corr}(X_i, X_j)$.
    pub fn correlation(&self, i: usize, j: usize) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let cov = self.covariance(i, j, T::one())?;
            let vi = self.covariance(i, i, T::one())?;
            let vj = self.covariance(j, j, T::one())?;
            let denom = (vi * vj).sqrt();
            if denom.val() <= 0.0 {
                return Err(QlError::InvalidArgument(
                    "correlation undefined for zero-variance marginal",
                ));
            }
            Ok(cov / denom)
        })
    }

    /// Joint characteristic exponent $\ln \Phi_T(u_1 + i\epsilon_1, \dots, u_d + i\epsilon_d)$.
    pub fn joint_char_exponent(&self, u: &[T], eps: &[T], expiry: T) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.dimension();
            if u.len() != d
                || eps.len() != d
                || u.iter().chain(eps).any(|x| !x.all_lanes_finite())
                || !expiry.all_lanes_finite()
                || expiry.val() < 0.0
            {
                return Err(QlError::InvalidArgument(
                    "invalid arguments for multi-asset joint characteristic exponent",
                ));
            }
            let eps_f64: Vec<f64> = eps.iter().map(|e| e.val()).collect();
            self.validate_strip(&eps_f64)?;
            let mut re = T::zero();
            let mut im = T::zero();
            for j in 0..d {
                let mu_j = self.risk_neutral_drift_unchecked(j);
                re -= eps[j] * mu_j;
                im += u[j] * mu_j;
                let (yr, yi) = self.idiosyncratic[j].char_exponent_shifted(u[j], -eps[j]);
                re += yr;
                im += yi;
            }
            for (k, z) in self.factors.iter().enumerate() {
                let mut uk = T::zero();
                let mut bk = T::zero();
                for j in 0..d {
                    let a = self.loadings[j][k];
                    uk += a * u[j];
                    bk -= a * eps[j];
                }
                let (zr, zi) = z.char_exponent_shifted(uk, bk);
                re += zr;
                im += zi;
            }
            let out = (re * expiry, im * expiry);
            if !out.0.all_lanes_finite() || !out.1.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite multi-asset characteristic exponent",
                ));
            }
            Ok(out)
        })
    }

    /// Joint characteristic function $\Phi_T(u + i\epsilon) = \mathbb{E}[e^{i(u+i\epsilon)^\top X(T)}]$.
    pub fn joint_char_function(&self, u: &[T], eps: &[T], expiry: T) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (er, ei) = self.joint_char_exponent(u, eps, expiry)?;
            let phi = Cx::new(er, ei).exp();
            if !phi.re.all_lanes_finite() || !phi.im.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite multi-asset characteristic function",
                ));
            }
            Ok((phi.re, phi.im))
        })
    }

    /// Extract a two-asset pair $(i, j)$ as a [`FactorLevyProcess2D`].
    pub fn pair_view(&self, i: usize, j: usize) -> Result<FactorLevyProcess2D<T, Z, Y>, QlError>
    where
        Z: Clone,
        Y: Clone,
    {
        probe_without_tape(|| self.validate())?;
        let d = self.dimension();
        if i >= d || j >= d || i == j {
            return Err(QlError::InvalidArgument(
                "pair_view requires two distinct in-bounds asset indices",
            ));
        }
        let loadings = (0..self.factors.len())
            .map(|k| [self.loadings[i][k], self.loadings[j][k]])
            .collect();
        FactorLevyProcess2D::new(
            self.factors.clone(),
            loadings,
            [self.idiosyncratic[i].clone(), self.idiosyncratic[j].clone()],
            self.risk_free_rate,
            [self.dividend_yields[i], self.dividend_yields[j]],
        )
    }
}

#[inline]
fn exact_scalar_witness_match<T: Real>(a: T, b: T) -> bool {
    if a.val().to_bits() != b.val().to_bits() {
        return false;
    }
    let a_ad = a.has_nonzero_derivative_lanes();
    let b_ad = b.has_nonzero_derivative_lanes();
    if a_ad != b_ad {
        return false;
    }
    if !a_ad {
        return true;
    }
    format!("{a:?}") == format!("{b:?}")
}

#[derive(Clone, Copy)]
struct ExactBsCache<T: Real, Z, Y> {
    params: [T; 3],
    witness: [T; 5],
    factor_sigma: fn(&Z) -> T,
    idio_sigma: fn(&Y) -> T,
}

impl<T: Real, Z, Y> std::fmt::Debug for ExactBsCache<T, Z, Y> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactBsCache")
            .field("params", &self.params)
            .field("witness", &self.witness)
            .finish()
    }
}

/// Allocation-minimal bivariate Ballotta–Bonfiglioli (2016) linear factor Lévy process:
/// $X_j(T) = \mu_j T + \sum_{k=1}^F A_{jk} Z_k(T) + Y_j(T)$, $j \in \{1, 2\}$.
#[derive(Clone, Debug)]
pub struct FactorLevyProcess2D<
    T: Real = f64,
    Z: LevyModel<T> = LevyComponent<T>,
    Y: LevyModel<T> = LevyComponent<T>,
> {
    pub factors: Vec<Z>,
    /// Factor loadings `[A_{1k}, A_{2k}]` for each systematic factor $Z_k$.
    pub loadings: Vec<[T; 2]>,
    pub idiosyncratic: [Y; 2],
    pub risk_free_rate: T,
    pub dividend_yields: [T; 2],
    /// Exact `(sigma1, sigma2, rho)` and constructed field witness cached by
    /// [`Self::bivariate_black_scholes`] to compute Gaussian moments and characteristic exponents
    /// without `sqrt(1 - rho^2)`-then-square `Dual2` cancellation near $|\rho| \to 1$.
    exact_bs_params: Option<ExactBsCache<T, Z, Y>>,
}

impl<T: Real, Z: LevyModel<T> + PartialEq, Y: LevyModel<T> + PartialEq> PartialEq
    for FactorLevyProcess2D<T, Z, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.factors == other.factors
            && self.loadings == other.loadings
            && self.idiosyncratic == other.idiosyncratic
            && self.risk_free_rate == other.risk_free_rate
            && self.dividend_yields == other.dividend_yields
    }
}

impl<T: Real> FactorLevyProcess2D<T, BlackScholesLevy<T>, BlackScholesLevy<T>> {
    /// Exact bivariate Black–Scholes factor representation via Cholesky decomposition,
    /// smooth across all $\rho \in (-1, 1)$ including $\rho = 0$.
    pub fn bivariate_black_scholes(
        sigma1: T,
        sigma2: T,
        rho: T,
        risk_free_rate: T,
        dividend_yields: [T; 2],
    ) -> Result<Self, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [
                sigma1,
                sigma2,
                rho,
                risk_free_rate,
                dividend_yields[0],
                dividend_yields[1],
            ]
            .iter()
            .any(|x| !x.all_lanes_finite())
                || sigma1.val() < 0.0
                || sigma2.val() < 0.0
                || rho.val().abs() > 1.0
            {
                return Err(QlError::InvalidArgument(
                    "invalid bivariate Black-Scholes parameters",
                ));
            }
            if rho.val().abs() == 1.0 && rho.has_nonzero_derivative_lanes() {
                return Err(QlError::InvalidArgument(
                    "correlation derivatives are undefined at |rho| == 1",
                ));
            }
            let f_sigma = T::one();
            let a0 = sigma1;
            let a1 = rho * sigma2;
            let y0_sigma = T::zero();
            let y1_sigma = if rho.val().abs() == 1.0 {
                T::zero()
            } else {
                sigma2 * ((T::one() - rho) * (T::one() + rho)).sqrt()
            };
            let model = Self {
                factors: vec![BlackScholesLevy { sigma: f_sigma }],
                loadings: vec![[a0, a1]],
                idiosyncratic: [
                    BlackScholesLevy { sigma: y0_sigma },
                    BlackScholesLevy { sigma: y1_sigma },
                ],
                risk_free_rate,
                dividend_yields,
                exact_bs_params: Some(ExactBsCache {
                    params: [sigma1, sigma2, rho],
                    witness: [f_sigma, a0, a1, y0_sigma, y1_sigma],
                    factor_sigma: |z| z.sigma,
                    idio_sigma: |y| y.sigma,
                }),
            };
            model.validate()?;
            Ok(model)
        })
    }
}

impl<T: Real, Z: LevyModel<T>, Y: LevyModel<T>> FactorLevyProcess2D<T, Z, Y> {
    /// Construct and validate a 2D factor Lévy process.
    pub fn new(
        factors: Vec<Z>,
        loadings: Vec<[T; 2]>,
        idiosyncratic: [Y; 2],
        risk_free_rate: T,
        dividend_yields: [T; 2],
    ) -> Result<Self, QlError> {
        let model = Self {
            factors,
            loadings,
            idiosyncratic,
            risk_free_rate,
            dividend_yields,
            exact_bs_params: None,
        };
        model.validate()?;
        Ok(model)
    }

    /// Return cached `(sigma1, sigma2, rho)` only when all public factor/loading/idiosyncratic
    /// fields exactly match the constructed primal bits and AD lanes/nodes.
    #[inline]
    fn exact_bs_params(&self) -> Option<(T, T, T)> {
        let cache = self.exact_bs_params.as_ref()?;
        if self.factors.len() != 1 || self.loadings.len() != 1 {
            return None;
        }
        let current = [
            (cache.factor_sigma)(&self.factors[0]),
            self.loadings[0][0],
            self.loadings[0][1],
            (cache.idio_sigma)(&self.idiosyncratic[0]),
            (cache.idio_sigma)(&self.idiosyncratic[1]),
        ];
        let consistent = current
            .into_iter()
            .zip(cache.witness)
            .all(|(cur, wit)| exact_scalar_witness_match(cur, wit));
        consistent.then_some((cache.params[0], cache.params[1], cache.params[2]))
    }

    /// Convenience constructor for a single common systematic factor $Z_1$.
    pub fn single_factor(
        factor: Z,
        loadings: [T; 2],
        idiosyncratic: [Y; 2],
        risk_free_rate: T,
        dividend_yields: [T; 2],
    ) -> Result<Self, QlError> {
        Self::new(
            vec![factor],
            vec![loadings],
            idiosyncratic,
            risk_free_rate,
            dividend_yields,
        )
    }

    /// Validate process parameters, finiteness, and exact martingale strip membership.
    pub fn validate(&self) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.factors.len() != self.loadings.len() {
                return Err(QlError::InvalidArgument(
                    "factors and loadings length mismatch",
                ));
            }
            if !self.risk_free_rate.all_lanes_finite()
                || self.dividend_yields.iter().any(|q| !q.all_lanes_finite())
                || self
                    .loadings
                    .iter()
                    .any(|a| !a[0].all_lanes_finite() || !a[1].all_lanes_finite())
            {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D factor Levy parameters",
                ));
            }
            for y in &self.idiosyncratic {
                require_moment_finite(y, 1.0, "idiosyncratic Levy process lacks stock moment")?;
                require_moment_finite(y, 0.0, "invalid idiosyncratic Levy process")?;
            }
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                require_moment_finite(z, 0.0, "invalid factor Levy process")?;
                require_moment_finite(
                    z,
                    a[0].val(),
                    "asset-1 factor loading outside factor moment strip",
                )?;
                require_moment_finite(
                    z,
                    a[1].val(),
                    "asset-2 factor loading outside factor moment strip",
                )?;
            }
            let [mu1, mu2] = self.risk_neutral_drifts_unchecked();
            if !mu1.all_lanes_finite() || !mu2.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D risk-neutral drift compensators",
                ));
            }
            Ok(())
        })
    }

    #[inline]
    fn risk_neutral_drifts_unchecked(&self) -> [T; 2] {
        if let Some((sig1, sig2, _)) = self.exact_bs_params() {
            return [
                self.risk_free_rate - self.dividend_yields[0] - sig1 * sig1 * 0.5,
                self.risk_free_rate - self.dividend_yields[1] - sig2 * sig2 * 0.5,
            ];
        }
        let mut mu1 = self.risk_free_rate - self.dividend_yields[0]
            + self.idiosyncratic[0].martingale_compensator();
        let mut mu2 = self.risk_free_rate - self.dividend_yields[1]
            + self.idiosyncratic[1].martingale_compensator();
        for (z, a) in self.factors.iter().zip(&self.loadings) {
            mu1 -= z.char_exponent_shifted(T::zero(), a[0]).0;
            mu2 -= z.char_exponent_shifted(T::zero(), a[1]).0;
        }
        [mu1, mu2]
    }

    /// Exact risk-neutral drifts $[\mu_1, \mu_2]$ ensuring $\mathbb{E}[e^{X_j(T)}] = e^{(r-q_j)T}$.
    pub fn risk_neutral_drifts(&self) -> Result<[T; 2], QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            Ok(self.risk_neutral_drifts_unchecked())
        })
    }

    /// Certify that contour shift $(\epsilon_1, \epsilon_2)$ lies strictly inside the open
    /// exponential-moment strip of both idiosyncratic processes and every systematic factor.
    pub fn validate_strip(&self, eps1: f64, eps2: f64) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !eps1.is_finite() || !eps2.is_finite() {
                return Err(QlError::InvalidArgument("non-finite damping contour"));
            }
            require_moment_finite(
                &self.idiosyncratic[0],
                -eps1,
                "eps1 violates asset-1 idiosyncratic exponential-moment strip",
            )?;
            require_moment_finite(
                &self.idiosyncratic[1],
                -eps2,
                "eps2 violates asset-2 idiosyncratic exponential-moment strip",
            )?;
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                let beta_k = -(a[0].val() * eps1 + a[1].val() * eps2);
                require_moment_finite(
                    z,
                    beta_k,
                    "damping contour violates factor exponential-moment strip",
                )?;
            }
            Ok(())
        })
    }

    /// Exact marginal cumulants $(c_1, c_2, c_4)$ of both assets at expiry $T$.
    pub fn marginal_cumulants(&self, expiry: T) -> Result<[MarginalCumulants<T>; 2], QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry for 2D cumulants"));
            }
            if let Some((sig1, sig2, _)) = self.exact_bs_params() {
                let v1 = sig1 * sig1;
                let v2 = sig2 * sig2;
                let mu1 = self.risk_free_rate - self.dividend_yields[0] - v1 * 0.5;
                let mu2 = self.risk_free_rate - self.dividend_yields[1] - v2 * 0.5;
                return Ok([
                    MarginalCumulants {
                        c1: mu1 * expiry,
                        c2: v1 * expiry,
                        c4: T::zero(),
                    },
                    MarginalCumulants {
                        c1: mu2 * expiry,
                        c2: v2 * expiry,
                        c4: T::zero(),
                    },
                ]);
            }
            let [mu1, mu2] = self.risk_neutral_drifts_unchecked();
            let (mut k1_1, mut k2_1, mut k4_1) = raw_unit_cumulants(&self.idiosyncratic[0]);
            let (mut k1_2, mut k2_2, mut k4_2) = raw_unit_cumulants(&self.idiosyncratic[1]);
            k1_1 += mu1;
            k1_2 += mu2;
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                let (z1, z2, z4) = raw_unit_cumulants(z);
                let a1_2 = a[0] * a[0];
                let a2_2 = a[1] * a[1];
                k1_1 += a[0] * z1;
                k2_1 += a1_2 * z2;
                k4_1 += a1_2 * a1_2 * z4;
                k1_2 += a[1] * z1;
                k2_2 += a2_2 * z2;
                k4_2 += a2_2 * a2_2 * z4;
            }
            Ok([
                MarginalCumulants {
                    c1: k1_1 * expiry,
                    c2: k2_1 * expiry,
                    c4: k4_1 * expiry,
                },
                MarginalCumulants {
                    c1: k1_2 * expiry,
                    c2: k2_2 * expiry,
                    c4: k4_2 * expiry,
                },
            ])
        })
    }

    /// Exact log-return covariance triplet $(\Sigma_{11}, \Sigma_{12}, \Sigma_{22})$ at expiry $T$.
    pub fn covariance(&self, expiry: T) -> Result<(T, T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry for 2D covariance"));
            }
            if let Some((sig1, sig2, rho)) = self.exact_bs_params() {
                return Ok((
                    sig1 * sig1 * expiry,
                    rho * sig1 * sig2 * expiry,
                    sig2 * sig2 * expiry,
                ));
            }
            let mut s11 = raw_unit_cumulants(&self.idiosyncratic[0]).1;
            let mut s22 = raw_unit_cumulants(&self.idiosyncratic[1]).1;
            let mut s12 = T::zero();
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                let zv = raw_unit_cumulants(z).1;
                s11 += a[0] * a[0] * zv;
                s22 += a[1] * a[1] * zv;
                s12 += a[0] * a[1] * zv;
            }
            Ok((s11 * expiry, s12 * expiry, s22 * expiry))
        })
    }

    /// Cancellation-free Gaussian covariance triplet `(s11, s12, s22)` together with exact
    /// conditional moments and singular covariance gap for pure-Gaussian models.
    fn gaussian_cov_and_singular_gap(&self, expiry: T) -> (T, T, T, GaussianSingularGap<T>) {
        if let Some((sig1, sig2, rho)) = self.exact_bs_params() {
            return gaussian_spread::gaussian_cov_and_singular_gap_bs(sig1, sig2, rho, expiry);
        }
        gaussian_spread::gaussian_cov_and_singular_gap_from_innovations(
            &self.factors,
            &self.loadings,
            &self.idiosyncratic,
            expiry,
        )
    }

    /// Exact time-invariant linear correlation $\operatorname{Corr}(X_1(T), X_2(T))$.
    pub fn correlation(&self) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (s11, s12, s22) = self.covariance(T::one())?;
            let denom = (s11 * s22).sqrt();
            if denom.val() <= 0.0 {
                return Err(QlError::InvalidArgument(
                    "correlation undefined for zero-variance marginal",
                ));
            }
            Ok(s12 / denom)
        })
    }

    /// Exact variance $\operatorname{Var}(X_1(T) - X_2(T))$ of the terminal log-ratio.
    pub fn spread_diff_variance(&self, expiry: T) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry"));
            }
            self.validated_spread_diff_variance(expiry)
        })
    }

    fn validated_spread_diff_variance(&self, expiry: T) -> Result<T, QlError> {
        let variance = if let Some((sig1, sig2, rho)) = self.exact_bs_params() {
            gaussian_log_ratio_variance(sig1 - sig2, sig1 * sig2, rho, expiry)
        } else {
            let mut var = raw_unit_cumulants(&self.idiosyncratic[0]).1
                + raw_unit_cumulants(&self.idiosyncratic[1]).1;
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                let da = a[0] - a[1];
                var += da * da * raw_unit_cumulants(z).1;
            }
            var * expiry
        };
        if !variance.all_lanes_finite() || variance.val() < 0.0 {
            return Err(QlError::InvalidArgument("invalid log-ratio variance"));
        }
        Ok(variance)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn char_exponent_bs(
        mu: [T; 2],
        s1_sq: T,
        s12_u: T,
        s2_sq: T,
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> (T, T) {
        let re = -eps1 * mu[0] - eps2 * mu[1]
            + (s1_sq * (eps1 * eps1 - u1 * u1)
                + s12_u * (eps1 * eps2 - u1 * u2) * 2.0
                + s2_sq * (eps2 * eps2 - u2 * u2))
                * 0.5;
        let im = u1 * mu[0] + u2 * mu[1]
            - (s1_sq * u1 * eps1 + s12_u * (u1 * eps2 + u2 * eps1) + s2_sq * u2 * eps2);
        (re * expiry, im * expiry)
    }

    #[inline]
    fn bs_unit_cov(&self) -> Option<(T, T, T)> {
        self.exact_bs_params()
            .map(|(sig1, sig2, rho)| (sig1 * sig1, rho * sig1 * sig2, sig2 * sig2))
    }

    #[inline]
    fn char_exponent_fast(&self, mu: [T; 2], u1: T, u2: T, eps1: T, eps2: T, expiry: T) -> (T, T) {
        let mut re = -eps1 * mu[0] - eps2 * mu[1];
        let mut im = u1 * mu[0] + u2 * mu[1];
        let (y1r, y1i) = self.idiosyncratic[0].char_exponent_shifted(u1, -eps1);
        let (y2r, y2i) = self.idiosyncratic[1].char_exponent_shifted(u2, -eps2);
        re += y1r + y2r;
        im += y1i + y2i;
        for (z, a) in self.factors.iter().zip(&self.loadings) {
            let uk = a[0] * u1 + a[1] * u2;
            let bk = -(a[0] * eps1 + a[1] * eps2);
            let (zr, zi) = z.char_exponent_shifted(uk, bk);
            re += zr;
            im += zi;
        }
        (re * expiry, im * expiry)
    }

    /// Certified joint characteristic exponent $\ln \Phi_T(u_1 + i\epsilon_1, u_2 + i\epsilon_2)$.
    pub fn joint_char_exponent(
        &self,
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [u1, u2, eps1, eps2, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || expiry.val() < 0.0
            {
                return Err(QlError::InvalidArgument(
                    "invalid arguments for 2D joint characteristic exponent",
                ));
            }
            self.validate_strip(eps1.val(), eps2.val())?;
            let mu = self.risk_neutral_drifts_unchecked();
            let out = if let Some((s1_sq, s12_u, s2_sq)) = self.bs_unit_cov() {
                Self::char_exponent_bs(mu, s1_sq, s12_u, s2_sq, u1, u2, eps1, eps2, expiry)
            } else {
                self.char_exponent_fast(mu, u1, u2, eps1, eps2, expiry)
            };
            if !out.0.all_lanes_finite() || !out.1.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D characteristic exponent",
                ));
            }
            Ok(out)
        })
    }

    /// Certified joint characteristic function $\Phi_T(u_1 + i\epsilon_1, u_2 + i\epsilon_2)$.
    pub fn joint_char_function(
        &self,
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (er, ei) = self.joint_char_exponent(u1, u2, eps1, eps2, expiry)?;
            let phi = Cx::new(er, ei).exp();
            if !phi.re.all_lanes_finite() || !phi.im.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D characteristic function",
                ));
            }
            Ok((phi.re, phi.im))
        })
    }
}

/// Contract specification for a spread option with payoff
/// $(w_1 S_1(T) - w_2 S_2(T) - K)_+$ (call) or $(K - w_1 S_1(T) + w_2 S_2(T))_+$ (put).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadOptionSpec<T: Real = f64> {
    pub spot1: T,
    pub spot2: T,
    pub weight1: T,
    pub weight2: T,
    pub strike: T,
    pub expiry: T,
    pub option_type: OptionType,
}

impl<T: Real> SpreadOptionSpec<T> {
    fn map_real<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SpreadOptionSpec<U> {
        SpreadOptionSpec {
            spot1: f(self.spot1),
            spot2: f(self.spot2),
            weight1: f(self.weight1),
            weight2: f(self.weight2),
            strike: f(self.strike),
            expiry: f(self.expiry),
            option_type: self.option_type,
        }
    }

    fn validate(&self, require_positive_strike: bool) -> Result<(), QlError> {
        if [
            self.spot1,
            self.spot2,
            self.weight1,
            self.weight2,
            self.strike,
            self.expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || self.spot1.val() <= 0.0
            || self.spot2.val() <= 0.0
            || self.weight1.val() <= 0.0
            || self.weight2.val() <= 0.0
            || self.expiry.val() < 0.0
            || (require_positive_strike && self.strike.val() <= 0.0)
            || (!require_positive_strike && self.strike.val() < 0.0)
        {
            return Err(QlError::InvalidArgument("invalid spread option inputs"));
        }
        Ok(())
    }
}

/// Configuration for the 2D graded Gauss–Legendre Hurd–Zhou evaluator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HurdZhouQuadConfig {
    /// Imaginary damping shift $\epsilon_1$ (requires $\epsilon_1 + \epsilon_2 < -1$).
    pub eps1: f64,
    /// Imaginary damping shift $\epsilon_2$ (requires $\epsilon_2 > 0$).
    pub eps2: f64,
    /// Minimum number of 16-point Gauss–Legendre panels per half-axis.
    pub min_panels: usize,
    /// Maximum number of 16-point Gauss–Legendre panels per half-axis.
    pub max_panels: usize,
    /// Relative envelope truncation tolerance along each frequency ray.
    pub tail_tol: f64,
}

impl Default for HurdZhouQuadConfig {
    fn default() -> Self {
        Self {
            eps1: -3.0,
            eps2: 1.0,
            min_panels: 4,
            max_panels: 32,
            tail_tol: 1e-14,
        }
    }
}

impl HurdZhouQuadConfig {
    fn validate(&self) -> Result<(), QlError> {
        validate_hurd_zhou_contour(self.eps1, self.eps2)?;
        if self.min_panels == 0
            || self.max_panels < self.min_panels
            || self.max_panels > 128
            || !self.tail_tol.is_finite()
            || self.tail_tol <= 0.0
            || self.tail_tol >= 1e-2
        {
            return Err(QlError::InvalidArgument(
                "invalid Hurd-Zhou quadrature configuration",
            ));
        }
        Ok(())
    }
}

/// Configuration for the $O(N^2 \log N)$ 2D radix-2 FFT Hurd–Zhou grid engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HurdZhouFftConfig {
    pub eps1: f64,
    pub eps2: f64,
    /// Power of two $p \in [5, 10]$ setting grid size $N = 2^p$.
    pub fft_power_of_two: usize,
    /// Half-width $\bar{u} > 0$ of the centered frequency domain $[-\bar{u}, \bar{u})^2$.
    pub u_max: f64,
    /// Log-spot-ratio grid center $[x_{1,c}, x_{2,c}]$.
    pub center_x: [f64; 2],
    /// Optional spatial log-spot-ratio step $\Delta x > 0$. When `None`, uses standard radix-2
    /// FFT spacing $\Delta x = \pi / \bar{u}$; when `Some(dx)`, decouples frequency and spatial
    /// resolution via $O(N^2 \log N)$ 2D radix-2 fractional (Chirp-Z) FFT.
    pub dx: Option<f64>,
}

impl Default for HurdZhouFftConfig {
    fn default() -> Self {
        Self {
            eps1: -3.0,
            eps2: 1.0,
            fft_power_of_two: 8,
            u_max: 40.0,
            center_x: [0.0, 0.0],
            dx: None,
        }
    }
}

impl HurdZhouFftConfig {
    fn validate(&self) -> Result<(), QlError> {
        validate_hurd_zhou_contour(self.eps1, self.eps2)?;
        if !(5..=10).contains(&self.fft_power_of_two)
            || !self.u_max.is_finite()
            || self.u_max <= 0.0
            || self.center_x.iter().any(|c| !c.is_finite())
            || self.dx.is_some_and(|dx| !dx.is_finite() || dx <= 0.0)
        {
            return Err(QlError::InvalidArgument(
                "invalid Hurd-Zhou 2D FFT grid configuration",
            ));
        }
        Ok(())
    }
}

/// 2D interpolation scheme for [`HurdZhouFftGrid`] lookups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridInterpolation {
    Bilinear,
    Bicubic,
}

/// Precomputed 2D Hurd–Zhou FFT spread-option surface over log-spot-ratios
/// $(x_1, x_2) = (\ln(w_1 S_1 / K), \ln(w_2 S_2 / K))$.
#[derive(Clone, Debug, PartialEq)]
pub struct HurdZhouFftGrid<T: Real = f64> {
    pub x1_min: f64,
    pub x2_min: f64,
    pub dx: f64,
    pub n: usize,
    pub eps1: f64,
    pub eps2: f64,
    pub expiry: T,
    pub risk_free_rate: T,
    pub dividend_yields: [T; 2],
    damped_surface: Vec<T>,
}

#[inline]
fn lagrange_cubic_1d<T: Real>(y0: T, y1: T, y2: T, y3: T, t: T) -> T {
    let tm1 = t - 1.0;
    let tm2 = t - 2.0;
    let tp1 = t + 1.0;
    let l0 = -t * tm1 * tm2 / 6.0;
    let l1 = tp1 * tm1 * tm2 * 0.5;
    let l2 = -tp1 * t * tm2 * 0.5;
    let l3 = tp1 * t * tm1 / 6.0;
    l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3
}

impl<T: Real> HurdZhouFftGrid<T> {
    fn validate_shape(&self) -> Result<(), QlError> {
        if self.n.checked_mul(self.n) != Some(self.damped_surface.len()) {
            return Err(QlError::InvalidArgument("inconsistent FFT grid dimensions"));
        }
        Ok(())
    }

    /// Undamped unit-strike call value $\mathbb{E}[(e^{x_1 + X_1} - e^{x_2 + X_2} - 1)_+]$
    /// at grid index $(m_1, m_2)$.
    pub fn unit_call_at_node(&self, m1: usize, m2: usize) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_shape()?;
            if m1 >= self.n || m2 >= self.n {
                return Err(QlError::InvalidArgument("FFT grid index out of bounds"));
            }
            let x1 = self.x1_min + m1 as f64 * self.dx;
            let x2 = self.x2_min + m2 as f64 * self.dx;
            let undamp = (-self.eps1 * x1 - self.eps2 * x2).exp();
            let val = self.damped_surface[m1 * self.n + m2] * undamp;
            if !val.all_lanes_finite() {
                return Err(QlError::InvalidArgument("non-finite undamped FFT node"));
            }
            Ok(val)
        })
    }

    /// Interpolate the undamped unit-strike spread call at $(x_1, x_2)$.
    pub fn interpolate_unit_call(
        &self,
        x1: T,
        x2: T,
        method: GridInterpolation,
    ) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_shape()?;
            if !x1.all_lanes_finite() || !x2.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite log-spot-ratio lookup coordinates",
                ));
            }
            let u1 = (x1 - self.x1_min) / self.dx;
            let u2 = (x2 - self.x2_min) / self.dx;
            let (lo, hi) = match method {
                GridInterpolation::Bilinear => (0.0, (self.n - 1) as f64),
                GridInterpolation::Bicubic => (1.0, (self.n - 2) as f64),
            };
            if u1.val() < lo || u1.val() > hi || u2.val() < lo || u2.val() > hi {
                return Err(QlError::InvalidArgument(
                    "log-spot ratio outside Hurd-Zhou FFT interpolation stencil",
                ));
            }
            let out = match method {
                GridInterpolation::Bilinear => {
                    let i1 = (u1.val().floor() as usize).min(self.n - 2);
                    let i2 = (u2.val().floor() as usize).min(self.n - 2);
                    let t1 = u1 - i1 as f64;
                    let t2 = u2 - i2 as f64;
                    let c00 = self.unit_call_at_node(i1, i2)?;
                    let c01 = self.unit_call_at_node(i1, i2 + 1)?;
                    let c10 = self.unit_call_at_node(i1 + 1, i2)?;
                    let c11 = self.unit_call_at_node(i1 + 1, i2 + 1)?;
                    let r0 = c00 + (c01 - c00) * t2;
                    let r1 = c10 + (c11 - c10) * t2;
                    r0 + (r1 - r0) * t1
                }
                GridInterpolation::Bicubic => {
                    let i1 = (u1.val().floor() as usize).clamp(1, self.n - 3);
                    let i2 = (u2.val().floor() as usize).clamp(1, self.n - 3);
                    let t1 = u1 - i1 as f64;
                    let t2 = u2 - i2 as f64;
                    let mut rows = [T::zero(); 4];
                    for (r_idx, row_slot) in rows.iter_mut().enumerate() {
                        let m1 = i1 + r_idx - 1;
                        let y0 = self.unit_call_at_node(m1, i2 - 1)?;
                        let y1 = self.unit_call_at_node(m1, i2)?;
                        let y2 = self.unit_call_at_node(m1, i2 + 1)?;
                        let y3 = self.unit_call_at_node(m1, i2 + 2)?;
                        *row_slot = lagrange_cubic_1d(y0, y1, y2, y3, t2);
                    }
                    lagrange_cubic_1d(rows[0], rows[1], rows[2], rows[3], t1)
                }
            };
            if !out.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite Hurd-Zhou FFT interpolated call",
                ));
            }
            Ok(out)
        })
    }

    /// Price any spread call or put from this precomputed 2D FFT surface.
    pub fn price_spread(
        &self,
        spec: &SpreadOptionSpec<T>,
        method: GridInterpolation,
    ) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            spec.validate(true)?;
            if (spec.expiry.val() - self.expiry.val()).abs() > 1e-12 {
                return Err(QlError::InvalidArgument(
                    "spread expiry does not match precomputed FFT grid expiry",
                ));
            }
            let x1 = (spec.weight1 * spec.spot1 / spec.strike).ln();
            let x2 = (spec.weight2 * spec.spot2 / spec.strike).ln();
            let unit_call = self.interpolate_unit_call(x1, x2, method)?;
            let df_r = (-self.risk_free_rate * self.expiry).exp();
            let call = df_r * spec.strike * unit_call;
            let price = apply_spread_parity(
                call,
                spec,
                self.risk_free_rate,
                self.dividend_yields,
                self.expiry,
            );
            if !price.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite Hurd-Zhou FFT spread price",
                ));
            }
            Ok(price)
        })
    }
}

#[inline]
fn apply_spread_parity<T: Real>(
    call: T,
    spec: &SpreadOptionSpec<T>,
    rate: T,
    div_yields: [T; 2],
    expiry: T,
) -> T {
    if spec.option_type.is_call() {
        call
    } else {
        let f1_disc = spec.weight1 * spec.spot1 * (-div_yields[0] * expiry).exp();
        let f2_disc = spec.weight2 * spec.spot2 * (-div_yields[1] * expiry).exp();
        let k_disc = spec.strike * (-rate * expiry).exp();
        call + (f2_disc + k_disc - f1_disc)
    }
}

#[inline]
fn spread_intrinsic<T: Real>(spec: &SpreadOptionSpec<T>) -> T {
    let spread = spec.weight1 * spec.spot1 - spec.weight2 * spec.spot2 - spec.strike;
    if spec.option_type.is_call() {
        spread.max_val(T::zero())
    } else {
        (-spread).max_val(T::zero())
    }
}

/// Run a primal-only probe closure without leaving any recorded ops on an active `TapeScope`.
fn probe_without_tape<R>(f: impl FnOnce() -> R) -> R {
    let mut out = None;
    let _ = ql_ad::TapeScope::rollback_on_err::<(), (), _>(|| {
        out = Some(f());
        Err(())
    });
    out.expect("probe closure executed")
}

/// Expand a single panel `[a, b]` into 16-point Gauss–Legendre `(node, weight)` pairs,
/// transforming each base weight via `map_weight(node, base_weight)`.
#[inline]
fn push_gl16_panel(
    nodes: &mut Vec<(f64, f64)>,
    a: f64,
    b: f64,
    mut map_weight: impl FnMut(f64, f64) -> f64,
) {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    for (&xn, &wn) in GL16_HALF_NODES.iter().zip(&GL16_HALF_WEIGHTS) {
        let u_lo = mid - half * xn;
        let u_hi = mid + half * xn;
        let w_base = half * wn;
        nodes.push((u_lo, map_weight(u_lo, w_base)));
        nodes.push((u_hi, map_weight(u_hi, w_base)));
    }
}

fn expand_gl16_edges(edges: &[f64]) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity((edges.len() - 1) * 16);
    for panel in edges.windows(2) {
        push_gl16_panel(&mut nodes, panel[0], panel[1], |_, w| w);
    }
    nodes
}

/// Split `[0, u_end]` into geometrically graded panel edges with initial width `h0`,
/// growth factor `growth`, and maximum panel width `h_max`, returning `None` if more than
/// `max_panels` panels are required.
fn build_graded_edges(
    u_end: f64,
    h0: f64,
    h_max: f64,
    growth: f64,
    max_panels: usize,
) -> Option<Vec<f64>> {
    let mut edges = Vec::with_capacity(max_panels.min(32) + 1);
    edges.push(0.0);
    let mut t = 0.0_f64;
    let mut h = h0.max(1e-6);
    while t < u_end {
        if edges.len() > max_panels {
            return None;
        }
        let rem = u_end - t;
        if rem <= h_max && rem <= 1.5 * h {
            edges.push(u_end);
            break;
        }
        if rem > h_max && rem <= 2.0 * h_max && h >= 0.5 * h_max {
            if edges.len() + 1 > max_panels {
                return None;
            }
            edges.push(t + 0.5 * rem);
            edges.push(u_end);
            break;
        }
        t += h;
        edges.push(t);
        h = (h * growth).min(h_max);
    }
    Some(edges)
}

/// Build graded 16-point Gauss–Legendre nodes and weights on $[0, u_{\max}]$ resolving both
/// near-origin Gamma poles (`pole_dist`) and Fourier phase oscillations (`osc_freq`).
/// Guarantees every panel width satisfies $\Delta u \le h_{\text{osc}} = 12 / \max(\omega, 0.25)$;
/// returns `None` if doing so exceeds `hard_max_panels`.
fn build_halfline_gl16(
    u_max: f64,
    pole_dist: f64,
    osc_freq: f64,
    min_panels: usize,
    hard_max_panels: usize,
) -> Option<Vec<(f64, f64)>> {
    let h_max = 12.0 / osc_freq.max(0.25);
    let h0 = (2.0 * pole_dist).min(h_max).min(u_max / min_panels as f64);
    let mut edges = build_graded_edges(u_max, h0, h_max, 1.8, hard_max_panels)?;
    while edges.len() - 1 < min_panels {
        let mut widest_idx = 0usize;
        let mut widest = 0.0;
        for idx in 0..(edges.len() - 1) {
            let width = edges[idx + 1] - edges[idx];
            if width > widest {
                widest = width;
                widest_idx = idx;
            }
        }
        let mid = 0.5 * (edges[widest_idx] + edges[widest_idx + 1]);
        edges.insert(widest_idx + 1, mid);
    }
    Some(expand_gl16_edges(&edges))
}

#[inline]
fn log_add_exp<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

#[inline]
fn sigmoid_log_ratio<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        T::one() / (T::one() + (b - a).exp())
    } else {
        let e = (a - b).exp();
        e / (T::one() + e)
    }
}

#[inline]
fn ln_ratio_near_one<T: Real>(a: T, b: T) -> T {
    let rel = (a - b) / b;
    if rel.val().abs() < 0.5 {
        rel.ln_1p()
    } else {
        (a / b).ln()
    }
}

#[inline]
fn combine_spread_otm_parity<T: Real>(
    val: T,
    val_is_call: bool,
    fwd_spread: T,
    df_r: T,
    option_type: OptionType,
) -> T {
    if val_is_call == option_type.is_call() {
        val
    } else if val_is_call {
        val - df_r * fwd_spread
    } else {
        val + df_r * fwd_spread
    }
}

#[derive(Clone, Copy)]
struct ConditionalDomainF64 {
    f1: f64,
    f2: f64,
    k: f64,
    ln_f1: f64,
    ln_f2: f64,
    ln_k: f64,
}

#[derive(Clone, Copy)]
struct SeedWindow {
    lo: f64,
    hi: f64,
    sd_cond: f64,
}

impl SeedWindow {
    #[inline]
    fn push(self, dst: &mut Vec<f64>, z: f64) {
        if z.is_finite() && z > self.lo && z < self.hi {
            dst.push(z);
        }
    }

    #[inline]
    fn transition(self, dst: &mut Vec<f64>, z_star: f64, step: f64) {
        self.push(dst, z_star);
        if step.is_finite() && step > 0.0 {
            for c in [0.5, 2.0, 6.0, 15.0] {
                self.push(dst, z_star - c * step);
                self.push(dst, z_star + c * step);
            }
        }
    }

    #[inline]
    fn monotone(
        self,
        dst: &mut Vec<f64>,
        increasing: bool,
        h_cap: f64,
        eval_u: &impl Fn(f64) -> (f64, f64),
    ) {
        let bracket = if increasing {
            (eval_u(self.hi).0 > 0.0)
                .then(|| find_left_neg_bracket(self.lo, self.hi, eval_u))
                .flatten()
                .map(|zl| (zl, self.hi))
        } else {
            (eval_u(self.lo).0 > 0.0 && eval_u(self.hi).0 < 0.0).then_some((self.lo, self.hi))
        };
        if let Some((a, b)) = bracket {
            let z_star = solve_monotone_root_f64(a, b, increasing, eval_u);
            let h = (self.sd_cond / eval_u(z_star).1.abs().max(1e-300)).min(h_cap);
            self.transition(dst, z_star, h);
        }
    }

    fn concave(self, dst: &mut Vec<f64>, z_c: f64, curv: f64, eval_u: &impl Fn(f64) -> (f64, f64)) {
        let h_curv = (self.sd_cond / curv.max(1e-300)).sqrt();
        self.push(dst, z_c);
        if z_c >= self.hi {
            self.monotone(dst, true, h_curv, eval_u);
        } else if z_c <= self.lo {
            self.monotone(dst, false, h_curv, eval_u);
        } else {
            let u_peak = eval_u(z_c).0;
            if u_peak > 0.0 {
                if let Some(zl) = find_left_neg_bracket(self.lo, z_c, eval_u) {
                    let z1 = solve_monotone_root_f64(zl, z_c, true, eval_u);
                    let h1 = (self.sd_cond / eval_u(z1).1.abs().max(1e-300)).min(h_curv);
                    self.transition(dst, z1, h1);
                }
                if eval_u(self.hi).0 < 0.0 {
                    let z2 = solve_monotone_root_f64(z_c, self.hi, false, eval_u);
                    let h2 = (self.sd_cond / eval_u(z2).1.abs().max(1e-300)).min(h_curv);
                    self.transition(dst, z2, h2);
                }
                if u_peak < 15.0 * self.sd_cond {
                    self.transition(dst, z_c, h_curv);
                }
            } else if u_peak / self.sd_cond + 0.5 * self.sd_cond > -15.0 {
                self.transition(dst, z_c, h_curv);
            }
        }
    }

    fn refine(self, seeded: &[f64], d1_at: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
        const MAX_PANELS: usize = 160;
        let n_init = (((self.hi - self.lo) / 1.25).ceil() as usize).clamp(16, 48);
        let mut edges = Vec::with_capacity(MAX_PANELS + 1);
        for i in 0..=n_init {
            edges.push(self.lo + (self.hi - self.lo) * (i as f64 / n_init as f64));
        }
        edges.extend_from_slice(seeded);
        edges.sort_by(f64::total_cmp);
        let mut dedup = Vec::with_capacity(edges.len());
        for e in edges {
            if dedup
                .last()
                .is_none_or(|&prev| e - prev > 1e-13 * (1.0 + e.abs()))
            {
                dedup.push(e);
            }
        }
        if dedup.len() < 2 {
            return expand_gl16_edges(&[self.lo, self.hi]);
        }
        dedup[0] = self.lo;
        *dedup.last_mut().unwrap() = self.hi;
        let mut edges = dedup;

        let d1_hi = 10.0 + self.sd_cond;
        while edges.len() - 1 < MAX_PANELS {
            let mut splits = Vec::new();
            for idx in 0..(edges.len() - 1) {
                let (a, b) = (edges[idx], edges[idx + 1]);
                if b - a <= 1e-12 {
                    continue;
                }
                let m = 0.5 * (a + b);
                let (da, dm, db) = (d1_at(a), d1_at(m), d1_at(b));
                let span = (dm - da).abs().max((db - dm).abs()) * 2.0;
                if da.min(dm).min(db) <= d1_hi && da.max(dm).max(db) >= -10.0 && span > 3.5 {
                    splits.push((idx, m));
                }
            }
            if splits.is_empty() {
                break;
            }
            for &(idx, m) in splits.iter().rev() {
                if edges.len() > MAX_PANELS {
                    break;
                }
                edges.insert(idx + 1, m);
            }
        }
        expand_gl16_edges(&edges)
    }
}

#[inline]
fn find_left_neg_bracket(
    mut a: f64,
    mut b: f64,
    eval_u: &impl Fn(f64) -> (f64, f64),
) -> Option<f64> {
    let ua = eval_u(a).0;
    if ua.is_finite() {
        return (ua < 0.0).then_some(a);
    }
    for _ in 0..80 {
        let mid = 0.5 * (a + b);
        if mid <= a || mid >= b {
            return None;
        }
        let u = eval_u(mid).0;
        if u.is_finite() && u < 0.0 {
            return Some(mid);
        } else if u.is_finite() {
            b = mid;
        } else {
            a = mid;
        }
    }
    None
}

/// Cancellation-free 4-point Gauss–Legendre evaluation of $\Phi(m + \sigma/2) - \Phi(m - \sigma/2)$
/// for small $\sigma > 0$, preserving full precision in primal, `Dual`, `Dual2`, and `TapeVar`.
#[inline]
fn norm_cdf_diff_small<T: Real>(m: T, sigma: T) -> T {
    const T1: f64 = 0.169_990_521_792_428_13;
    const T2: f64 = 0.430_568_155_797_026_3;
    const W1: f64 = 0.326_072_577_431_273_07;
    const W2: f64 = 0.173_927_422_568_726_92;
    let (s1, s2) = (sigma * T1, sigma * T2);
    let p1 = (m - s1).norm_pdf() + (m + s1).norm_pdf();
    let p2 = (m - s2).norm_pdf() + (m + s2).norm_pdf();
    sigma * (p1 * W1 + p2 * W2)
}

#[inline]
fn bs_small_cond_term<T: Real>(
    r: T,
    sd_cond: T,
    asset_phi: T,
    delta_phi: T,
    integrate_call_like: bool,
) -> (T, T) {
    let m = r / sd_cond;
    let d2 = m - sd_cond * 0.5;
    let cdf_diff = norm_cdf_diff_small(m, sd_cond);
    let term = if integrate_call_like {
        delta_phi * d2.norm_cdf() + asset_phi * cdf_diff
    } else {
        -delta_phi * (-d2).norm_cdf() + asset_phi * cdf_diff
    };
    (m + sd_cond * 0.5, term)
}

/// Adaptive 16-point Gauss–Legendre nodes over $Z_2 \sim \mathcal{N}(0, 1)$ covering all Gaussian
/// peaks by at least $10\sigma$, seeding exact stationary peaks / roots of the conditional
/// log-moneyness $r(z)$ with graded transition sub-panels, and refining $d_1(z) \in [-10, 10 + \sigma_{\text{cond}}]$.
fn build_conditional_bs_nodes(
    dom: ConditionalDomainF64,
    sd2: f64,
    beta: f64,
    sd_cond: f64,
) -> Vec<(f64, f64)> {
    let win = SeedWindow {
        lo: 0.0_f64.min(beta).min(sd2) - 10.0,
        hi: 0.0_f64.max(beta).max(sd2) + 10.0,
        sd_cond,
    };
    let (c1, c2) = (dom.ln_f1 - 0.5 * beta * beta, dom.ln_f2 - 0.5 * sd2 * sd2);
    let small_vol = sd2 <= 1e-3
        && beta.abs() <= 1e-3
        && dom.f1.is_finite()
        && dom.f2.is_finite()
        && dom.k >= 0.0
        && dom.k.is_finite();
    let eval_r = |z: f64| -> (f64, f64) {
        let a = c2 + sd2 * z;
        let w2 = sigmoid_log_ratio(a, dom.ln_k);
        let r = if small_vol {
            let e1_m1 = (beta * z - 0.5 * beta * beta).exp_m1();
            let e2_m1 = (sd2 * z - 0.5 * sd2 * sd2).exp_m1();
            let rel = ((dom.f1 - dom.f2 - dom.k) + dom.f1 * e1_m1 - dom.f2 * e2_m1)
                / (dom.f2 + dom.k + dom.f2 * e2_m1);
            if rel.abs() < 0.5 {
                rel.ln_1p()
            } else {
                c1 + beta * z - log_add_exp(a, dom.ln_k)
            }
        } else {
            c1 + beta * z - log_add_exp(a, dom.ln_k)
        };
        (r, beta - sd2 * w2)
    };
    let mut seeded = Vec::with_capacity(32);
    if sd2 > 0.0 && sd_cond > 0.0 {
        if 0.0 < beta && beta < sd2 {
            let z_c = ((beta / (sd2 - beta)).ln() + dom.ln_k - c2) / sd2;
            win.concave(&mut seeded, z_c, beta * (sd2 - beta), &eval_r);
        } else {
            win.monotone(&mut seeded, beta >= sd2, f64::INFINITY, &eval_r);
        }
    }
    win.refine(&seeded, |z| {
        (eval_r(z).0 / sd_cond + 0.5 * sd_cond).clamp(-1e6, 1e6)
    })
}

#[derive(Clone, Copy)]
struct BsSpreadRates<T: Real> {
    rate: T,
    div_yields: [T; 2],
}

impl<T: Real> BsSpreadRates<T> {
    fn map_real<U: Real>(self, mut f: impl FnMut(T) -> U) -> BsSpreadRates<U> {
        BsSpreadRates {
            rate: f(self.rate),
            div_yields: [f(self.div_yields[0]), f(self.div_yields[1])],
        }
    }
}

#[derive(Clone, Copy)]
struct ConditionalBsMoments<T: Real> {
    sd2: T,
    sd2_sq: T,
    beta: T,
    sd_cond: T,
}

fn build_conditional_bs_nodes_for_spec<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    sd2: f64,
    beta: f64,
    sd_cond: f64,
) -> Vec<(f64, f64)> {
    let t_f = spec.expiry.val();
    let f1 = spec.weight1.val()
        * spec.spot1.val()
        * ((rates.rate.val() - rates.div_yields[0].val()) * t_f).exp();
    let f2 = spec.weight2.val()
        * spec.spot2.val()
        * ((rates.rate.val() - rates.div_yields[1].val()) * t_f).exp();
    let k = spec.strike.val();
    let ln_f1 = (spec.weight1.val() * spec.spot1.val()).ln()
        + (rates.rate.val() - rates.div_yields[0].val()) * t_f;
    let ln_f2 = (spec.weight2.val() * spec.spot2.val()).ln()
        + (rates.rate.val() - rates.div_yields[1].val()) * t_f;
    build_conditional_bs_nodes(
        ConditionalDomainF64 {
            f1,
            f2,
            k,
            ln_f1,
            ln_f2,
            ln_k: k.ln(),
        },
        sd2,
        beta,
        sd_cond,
    )
}

fn build_bs_spread_nodes<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
) -> Vec<(f64, f64)> {
    let sqrt_t = spec.expiry.val().sqrt();
    let s1 = sigma1 * sqrt_t;
    let s2 = sigma2 * sqrt_t;
    let beta = rho * s1;
    let sd_cond = s1 * ((1.0 - rho) * (1.0 + rho)).sqrt();
    build_conditional_bs_nodes_for_spec(spec, rates, s2, beta, sd_cond)
}

/// Core overflow-free 1D conditional Black–Scholes quadrature returning `(price, df_r, extra_sum)`
/// where `extra_weight(w)` weights the `f1 * phi_f1 * phi(d1)` integrand for analytic Greeks.
fn conditional_bs_spread_quad<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    moments: ConditionalBsMoments<T>,
    nodes: &[(f64, f64)],
    mut extra_weight: Option<&mut dyn FnMut(T) -> T>,
) -> (T, T, T) {
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let ln_f1 = f1.ln();
    let ln_f2 = f2.ln();
    let ln_k = spec.strike.ln();
    let integrate_call = f1.val() <= f2.val() + spec.strike.val();
    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    let small_cond = moments.sd_cond.val() <= 1e-3;
    let small_all = small_cond
        && moments.sd2.val() <= 1e-3
        && moments.beta.val().abs() <= 1e-3
        && spec.strike.val() >= 0.0;
    let fwd_spread = f1 - f2 - spec.strike;
    let f2_plus_k = f2 + spec.strike;

    let mut sum_v = T::zero();
    let mut sum_extra = T::zero();
    for &(z, wt) in nodes {
        let z_t = T::from_f64(z);
        let a = ln_f2 - moments.sd2_sq * 0.5 + moments.sd2 * z;
        let phi_f1 = (z_t - moments.beta).norm_pdf();
        let phi_f2 = (z_t - moments.sd2).norm_pdf();
        let phi_k = (-0.5 * z * z).exp() * inv_sqrt_tau;
        let f1_phi = f1 * phi_f1;
        let keff_phi = f2 * phi_f2 + spec.strike * phi_k;

        let (d1, term_v) = if small_cond {
            let (r, delta_phi) = if small_all {
                let e1_m1 = (moments.beta * z - moments.beta * moments.beta * 0.5).exp_m1();
                let e2_m1 = (moments.sd2 * z - moments.sd2_sq * 0.5).exp_m1();
                let delta = fwd_spread + f1 * e1_m1 - f2 * e2_m1;
                let keff = f2_plus_k + f2 * e2_m1;
                let rel = delta / keff;
                let r = if rel.val().abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    ln_f1 + moments.beta * z
                        - moments.beta * moments.beta * 0.5
                        - log_add_exp(a, ln_k)
                };
                (r, delta * phi_k)
            } else {
                let ln_keff = log_add_exp(a, ln_k);
                let r = ln_f1 + moments.beta * z - moments.beta * moments.beta * 0.5 - ln_keff;
                let dp = if r.val().abs() < 0.5 {
                    keff_phi * r.exp_m1()
                } else {
                    f1_phi - keff_phi
                };
                (r, dp)
            };
            bs_small_cond_term(r, moments.sd_cond, f1_phi, delta_phi, integrate_call)
        } else {
            let ln_keff = log_add_exp(a, ln_k);
            let d1 = (ln_f1 + moments.beta * z - moments.beta * moments.beta * 0.5 - ln_keff)
                / moments.sd_cond
                + moments.sd_cond * 0.5;
            let d2 = d1 - moments.sd_cond;
            let tv = if integrate_call {
                f1_phi * d1.norm_cdf() - keff_phi * d2.norm_cdf()
            } else {
                keff_phi * (-d2).norm_cdf() - f1_phi * (-d1).norm_cdf()
            };
            (d1, tv)
        };
        sum_v += term_v * wt;
        if let Some(weight_fn) = extra_weight.as_deref_mut() {
            let w = sigmoid_log_ratio(a, ln_k);
            sum_extra += f1_phi * d1.norm_pdf() * weight_fn(w) * wt;
        }
    }

    let price = combine_spread_otm_parity(
        df_r * sum_v,
        integrate_call,
        fwd_spread,
        df_r,
        spec.option_type,
    );
    (price, df_r, sum_extra)
}

/// Fourth-cumulant check for the Hurd-Zhou fallback, including custom Gaussian models
/// without an explicit diffusion volatility.
fn is_pure_gaussian<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
) -> bool {
    probe_without_tape(|| {
        let is_zero_c4 = |c4: T| c4.val() == 0.0 && !c4.has_nonzero_derivative_lanes();
        if !is_zero_c4(raw_unit_cumulants(&model.idiosyncratic[0]).2)
            || !is_zero_c4(raw_unit_cumulants(&model.idiosyncratic[1]).2)
        {
            return false;
        }
        model
            .factors
            .iter()
            .all(|z| is_zero_c4(raw_unit_cumulants(z).2))
    })
}

#[inline]
fn norm_cdf_diff<T: Real>(a: T, b: T) -> T {
    if a.val() > 0.0 && b.val() > 0.0 {
        (-a).norm_cdf() - (-b).norm_cdf()
    } else {
        b.norm_cdf() - a.norm_cdf()
    }
}

/// Safeguarded Newton–bisection on a finite monotone bracket `[lo, hi]` converging to `f64` machine precision.
fn solve_monotone_root_f64(
    mut lo: f64,
    mut hi: f64,
    increasing: bool,
    eval: impl Fn(f64) -> (f64, f64),
) -> f64 {
    let mut x = 0.5 * (lo + hi);
    for _ in 0..80 {
        let (res, slope) = eval(x);
        if res == 0.0
            || (slope.is_finite() && res.abs() <= 1e-15 * slope.abs())
            || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + x.abs())
        {
            return x;
        }
        let go_right = if increasing { res < 0.0 } else { res > 0.0 };
        if go_right {
            lo = x;
        } else {
            hi = x;
        }
        let slope_ok = slope.is_finite()
            && if increasing {
                slope > f64::MIN_POSITIVE
            } else {
                slope < -f64::MIN_POSITIVE
            };
        let cand = if slope_ok {
            x - res / slope
        } else {
            0.5 * (lo + hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }
    0.5 * (lo + hi)
}

#[derive(Clone, Copy)]
enum RootPos<T: Real> {
    BelowCut,
    Finite(T),
    AboveCut,
}

#[derive(Clone, Copy)]
struct SingleFactorGaussianSpread<T: Real> {
    f1: T,
    f2: T,
    k: T,
    s1: T,
    s2: T,
    c1: T,
    c2: T,
}

impl<T: Real> SingleFactorGaussianSpread<T> {
    #[inline]
    fn fwd_spread(&self) -> T {
        self.f1 - self.f2 - self.k
    }

    #[inline]
    fn call_right(&self, z: T) -> T {
        self.f1 * (self.s1 - z).norm_cdf()
            - self.f2 * (self.s2 - z).norm_cdf()
            - self.k * (-z).norm_cdf()
    }

    #[inline]
    fn call_left(&self, z: T) -> T {
        self.f1 * (z - self.s1).norm_cdf()
            - self.f2 * (z - self.s2).norm_cdf()
            - self.k * z.norm_cdf()
    }

    #[inline]
    fn put_left(&self, z: T) -> T {
        self.f2 * (z - self.s2).norm_cdf() - self.f1 * (z - self.s1).norm_cdf()
            + self.k * z.norm_cdf()
    }

    #[inline]
    fn put_right(&self, z: T) -> T {
        self.f2 * (self.s2 - z).norm_cdf() - self.f1 * (self.s1 - z).norm_cdf()
            + self.k * (-z).norm_cdf()
    }

    #[inline]
    fn call_interval(&self, z1: T, z2: T) -> T {
        self.f1 * norm_cdf_diff(z1 - self.s1, z2 - self.s1)
            - self.f2 * norm_cdf_diff(z1 - self.s2, z2 - self.s2)
            - self.k * norm_cdf_diff(z1, z2)
    }

    #[inline]
    fn put_interval(&self, z1: T, z2: T) -> T {
        self.f2 * norm_cdf_diff(z1 - self.s2, z2 - self.s2)
            - self.f1 * norm_cdf_diff(z1 - self.s1, z2 - self.s1)
            + self.k * norm_cdf_diff(z1, z2)
    }

    #[inline]
    fn combine_with_parity(
        &self,
        otm_val: T,
        otm_is_call: bool,
        df_r: T,
        option_type: OptionType,
    ) -> T {
        if otm_is_call == option_type.is_call() {
            otm_val
        } else if otm_is_call {
            otm_val - df_r * self.fwd_spread()
        } else {
            otm_val + df_r * self.fwd_spread()
        }
    }

    fn price_single_root(
        &self,
        root: RootPos<T>,
        call_above_root: bool,
        df_r: T,
        option_type: OptionType,
    ) -> T {
        match root {
            RootPos::AboveCut => {
                if call_above_root {
                    self.combine_with_parity(T::zero(), true, df_r, option_type)
                } else {
                    self.combine_with_parity(T::zero(), false, df_r, option_type)
                }
            }
            RootPos::BelowCut => {
                if call_above_root {
                    self.combine_with_parity(T::zero(), false, df_r, option_type)
                } else {
                    self.combine_with_parity(T::zero(), true, df_r, option_type)
                }
            }
            RootPos::Finite(z) => {
                let otm_is_call = self.fwd_spread().val() <= 0.0;
                let otm_undisc = match (otm_is_call, call_above_root) {
                    (true, true) => self.call_right(z),
                    (true, false) => self.call_left(z),
                    (false, true) => self.put_left(z),
                    (false, false) => self.put_right(z),
                };
                self.combine_with_parity(df_r * otm_undisc, otm_is_call, df_r, option_type)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn price_two_root_band(
        &self,
        r1: RootPos<T>,
        r2: RootPos<T>,
        band_is_call: bool,
        near_tangent: bool,
        df_r: T,
        option_type: OptionType,
        gl16_band: impl FnOnce(T, T) -> T,
    ) -> T {
        match (r1, r2) {
            (RootPos::BelowCut, RootPos::BelowCut) | (RootPos::AboveCut, RootPos::AboveCut) => {
                self.combine_with_parity(T::zero(), band_is_call, df_r, option_type)
            }
            (RootPos::BelowCut, RootPos::AboveCut) => {
                self.combine_with_parity(T::zero(), !band_is_call, df_r, option_type)
            }
            (RootPos::BelowCut, RootPos::Finite(z2)) => {
                self.price_single_root(RootPos::Finite(z2), !band_is_call, df_r, option_type)
            }
            (RootPos::Finite(z1), RootPos::AboveCut) => {
                self.price_single_root(RootPos::Finite(z1), band_is_call, df_r, option_type)
            }
            (RootPos::Finite(z1), RootPos::Finite(z2)) => {
                let fwd = self.fwd_spread().val();
                let use_band = if band_is_call { fwd <= 0.0 } else { fwd >= 0.0 };
                if use_band {
                    let band_undisc = if near_tangent {
                        gl16_band(z1, z2)
                    } else if band_is_call {
                        self.call_interval(z1, z2)
                    } else {
                        self.put_interval(z1, z2)
                    };
                    self.combine_with_parity(df_r * band_undisc, band_is_call, df_r, option_type)
                } else {
                    let comp_undisc = if band_is_call {
                        self.put_left(z1) + self.put_right(z2)
                    } else {
                        self.call_left(z1) + self.call_right(z2)
                    };
                    self.combine_with_parity(df_r * comp_undisc, !band_is_call, df_r, option_type)
                }
            }
            (RootPos::AboveCut, RootPos::BelowCut)
            | (RootPos::AboveCut, RootPos::Finite(_))
            | (RootPos::Finite(_), RootPos::BelowCut) => {
                self.combine_with_parity(T::zero(), band_is_call, df_r, option_type)
            }
        }
    }

    fn lift_root_k_pos(&self, z_star: f64, ln_k: T) -> Result<T, QlError> {
        let z_t = T::from_f64(z_star);
        let a1 = self.c1 + self.s1 * z_t;
        let a2 = self.c2 + self.s2 * z_t;
        let r_eval = a1 - log_add_exp(a2, ln_k);
        let w2 = sigmoid_log_ratio(a2, ln_k);
        let f_x = self.s1 - self.s2 * w2;
        let w2_f = w2.val();
        let s2_f = self.s2.val();
        let f_xx = -s2_f * s2_f * w2_f * (1.0 - w2_f);
        ql_ad::try_ift_lift_1d(z_star, |_| r_eval, f_x, f_xx).map_err(|_| {
            QlError::InvalidArgument("singular IFT root in single-factor Gaussian spread pricer")
        })
    }

    fn lift_root_k_neg(&self, z_star: f64, ln_m: T) -> Result<T, QlError> {
        let z_t = T::from_f64(z_star);
        let a1 = self.c1 + self.s1 * z_t;
        let a2 = self.c2 + self.s2 * z_t;
        let r_eval = log_add_exp(a1, ln_m) - a2;
        let w1 = sigmoid_log_ratio(a1, ln_m);
        let f_x = self.s1 * w1 - self.s2;
        let w1_f = w1.val();
        let s1_f = self.s1.val();
        let f_xx = s1_f * s1_f * w1_f * (1.0 - w1_f);
        ql_ad::try_ift_lift_1d(z_star, |_| r_eval, f_x, f_xx).map_err(|_| {
            QlError::InvalidArgument("singular IFT root in single-factor Gaussian spread pricer")
        })
    }

    fn gl16_integrate_band(&self, z1: T, z2: T, integrand: impl Fn(T) -> T) -> T {
        let z1_f = z1.val();
        let z2_f = z2.val();
        let s1_f = self.s1.val();
        let s2_f = self.s2.val();
        let z_scale = 1.0_f64
            .max(z1_f.abs())
            .max(z2_f.abs())
            .max((z1_f - s1_f).abs())
            .max((z2_f - s1_f).abs())
            .max((z1_f - s2_f).abs())
            .max((z2_f - s2_f).abs());
        let n_panels = (((z2_f - z1_f) * z_scale / 0.5).ceil() as usize).clamp(2, 64);
        let step = (z2 - z1) / (n_panels as f64);
        let half = step * 0.5;
        let mut total = T::zero();
        for p in 0..n_panels {
            let mid = z1 + step * (p as f64 + 0.5);
            for (&xn, &wn) in GL16_HALF_NODES.iter().zip(&GL16_HALF_WEIGHTS) {
                let off = half * xn;
                total += (integrand(mid - off) + integrand(mid + off)) * wn;
            }
        }
        total * half
    }

    fn gl16_call_band_k_pos(&self, z1: T, z2: T, ln_k: T) -> T {
        self.gl16_integrate_band(z1, z2, |z| {
            let a1 = self.c1 + self.s1 * z;
            let a2 = self.c2 + self.s2 * z;
            let r_pos = a1 - log_add_exp(a2, ln_k);
            (self.f2 * (z - self.s2).norm_pdf() + self.k * z.norm_pdf()) * r_pos.exp_m1()
        })
    }

    fn gl16_put_band_k_neg(&self, z1: T, z2: T, m: T, ln_m: T) -> T {
        self.gl16_integrate_band(z1, z2, |z| {
            let a1 = self.c1 + self.s1 * z;
            let a2 = self.c2 + self.s2 * z;
            let neg_r = a2 - log_add_exp(a1, ln_m);
            (self.f1 * (z - self.s1).norm_pdf() + m * z.norm_pdf()) * neg_r.exp_m1()
        })
    }

    /// Exact 1st and 2nd Price-theorem covariance derivatives `(dV/ds12, d2V/ds12^2)` at the
    /// singular limit $|\rho| = 1$ contributed by a simple finite root `z` of
    /// $S_1(z) - S_2(z) - K = 0$ with $w_2 = S_2(z) / S_1(z)$.
    fn price_cov_terms_at_root(&self, z: T, w2: T, df_r: T) -> (T, T) {
        let alpha = z - self.s2;
        let h = self.f2 * alpha.norm_pdf();
        let a = self.s1 - self.s2 * w2;
        let abs_a = if a.val() >= 0.0 { a } else { -a };
        let inv_a = T::one() / a;
        let h_over_abs_a = h / abs_a;
        let v1 = -(df_r * h_over_abs_a);
        let p = w2 * (T::one() - w2);
        let s2_p_a = self.s2 * p * inv_a;
        let a2m1 = alpha * alpha - T::one();
        let bracket_over_s2 = a2m1 * w2 * inv_a - alpha + self.s2 * s2_p_a
            - alpha * s2_p_a * (self.s1 * inv_a * 3.0 - T::one())
            + self.s1 * self.s2 * s2_p_a * inv_a * (s2_p_a * 3.0 + (T::one() - w2 * 2.0));
        let v2 = df_r * h_over_abs_a * bracket_over_s2 * inv_a;
        (v1, v2)
    }
}

/// Find the positive band `(r1, r2)` and peak height `u_max` of a strictly concave function
/// `u(z)` with unique global maximum at `z_c` clipped to `[z_lo_cut, z_hi_cut]`.
/// Returns `Ok(None)` when `u(z) <= 0` throughout `[z_lo_cut, z_hi_cut]` (or tangent to machine precision).
#[allow(clippy::type_complexity)]
fn solve_concave_positive_band<T: Real>(
    z_c: f64,
    z_lo_cut: f64,
    z_hi_cut: f64,
    slope_floor: f64,
    eval_u: impl Fn(f64) -> (f64, f64),
    lift_root: impl Fn(f64) -> Result<T, QlError>,
) -> Result<Option<(RootPos<T>, RootPos<T>, bool)>, QlError> {
    if z_c >= z_hi_cut {
        if eval_u(z_hi_cut).0 <= 0.0 {
            return Ok(None);
        }
        let r1 = if eval_u(z_lo_cut).0 >= 0.0 {
            RootPos::BelowCut
        } else {
            let z1 = solve_monotone_root_f64(z_lo_cut, z_hi_cut, true, &eval_u);
            RootPos::Finite(lift_root(z1)?)
        };
        return Ok(Some((r1, RootPos::AboveCut, false)));
    }
    if z_c <= z_lo_cut {
        if eval_u(z_lo_cut).0 <= 0.0 {
            return Ok(None);
        }
        let r2 = if eval_u(z_hi_cut).0 >= 0.0 {
            RootPos::AboveCut
        } else {
            let z2 = solve_monotone_root_f64(z_lo_cut, z_hi_cut, false, &eval_u);
            RootPos::Finite(lift_root(z2)?)
        };
        return Ok(Some((RootPos::BelowCut, r2, false)));
    }
    let u_max = eval_u(z_c).0;
    if u_max <= 0.0 {
        return Ok(None);
    }
    let r1 = if eval_u(z_lo_cut).0 >= 0.0 {
        RootPos::BelowCut
    } else {
        let z1 = solve_monotone_root_f64(z_lo_cut, z_c, true, &eval_u);
        if eval_u(z1).1.abs() <= slope_floor {
            return Ok(None);
        }
        RootPos::Finite(lift_root(z1)?)
    };
    let r2 = if eval_u(z_hi_cut).0 >= 0.0 {
        RootPos::AboveCut
    } else {
        let z2 = solve_monotone_root_f64(z_c, z_hi_cut, false, &eval_u);
        if eval_u(z2).1.abs() <= slope_floor {
            return Ok(None);
        }
        RootPos::Finite(lift_root(z2)?)
    };
    Ok(Some((r1, r2, u_max < 0.25)))
}

/// Exact 1D single-factor Gaussian spread option pricer for the comonotonic ($\rho = +1$)
/// and anti-comonotonic ($\rho = -1$) singular limits with $s_{11} > 0, s_{22} > 0$, plus
/// optional 2-term Price-theorem covariance expansion in `delta_s12` for near-singular $|\rho| \to 1$.
/// Returns `Ok(None)` only when `delta_s12` requests a near-singular expansion too close to
/// tangency/inflection so the caller can fall back to root-seeded conditional BS quadrature.
fn gaussian_single_factor_spread_price<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    s12: T,
    s22: T,
    delta_s12: Option<(T, f64)>,
    rates: BsSpreadRates<T>,
) -> Result<Option<T>, QlError> {
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let s1 = s11.sqrt();
    let s2 = if s12.val() >= 0.0 {
        s22.sqrt()
    } else {
        -s22.sqrt()
    };
    let c1 = f1.ln() - s11 * 0.5;
    let c2 = f2.ln() - s22 * 0.5;
    let ctx = SingleFactorGaussianSpread {
        f1,
        f2,
        k: spec.strike,
        s1,
        s2,
        c1,
        c2,
    };

    let s1_f = s1.val();
    let s2_f = s2.val();
    let c1_f = c1.val();
    let c2_f = c2.val();
    let k_f = spec.strike.val();
    if ![s1_f, s2_f, c1_f, c2_f, k_f].iter().all(|v| v.is_finite()) {
        return Err(QlError::InvalidArgument(
            "non-finite single-factor Gaussian spread inputs",
        ));
    }
    let z_lo_cut = s1_f.min(s2_f).min(0.0) - 40.0;
    let z_hi_cut = s1_f.max(s2_f).max(0.0) + 40.0;
    let need_price_taylor =
        delta_s12.is_some_and(|(d, _)| d.val() != 0.0 || d.has_nonzero_derivative_lanes());
    let sd_cond_f = delta_s12.map_or(0.0, |(_, sc)| sc);
    let can_fallback = sd_cond_f > 0.0 && k_f > 0.0;
    let mut roots = [(T::zero(), T::zero()); 2];
    let mut n_roots = 0usize;

    let mut price = if k_f > 0.0 {
        let ln_k = spec.strike.ln();
        let ln_k_f = ln_k.val();
        let eval_r_pos = |z: f64| -> (f64, f64) {
            let a1 = c1_f + s1_f * z;
            let a2 = c2_f + s2_f * z;
            let r = a1 - log_add_exp(a2, ln_k_f);
            let w2 = sigmoid_log_ratio(a2, ln_k_f);
            (r, s1_f - s2_f * w2)
        };
        if s1_f == s2_f {
            let df_f = f1.val() - f2.val();
            if df_f <= 0.0
                && can_fallback
                && eval_r_pos(s1_f.max(0.0) + 10.0).0 >= -12.0 * sd_cond_f
            {
                return Ok(None);
            }
            let root = if df_f <= 0.0 {
                RootPos::AboveCut
            } else {
                let z_bs = ((k_f / df_f).ln() + 0.5 * s1_f * s1_f) / s1_f;
                if z_bs >= z_hi_cut {
                    RootPos::AboveCut
                } else if z_bs <= z_lo_cut {
                    RootPos::BelowCut
                } else {
                    RootPos::Finite(ctx.lift_root_k_pos(z_bs, ln_k)?)
                }
            };
            if need_price_taylor && let RootPos::Finite(z) = root {
                roots[n_roots] = (z, sigmoid_log_ratio(c2 + s2 * z, ln_k));
                n_roots += 1;
            }
            ctx.price_single_root(root, true, df_r, spec.option_type)
        } else if s1_f > s2_f {
            // Strictly increasing residual: covers rho = -1 (s2 < 0) and comonotonic s1 > s2 > 0.
            let root = if eval_r_pos(z_hi_cut).0 <= 0.0 {
                RootPos::AboveCut
            } else if eval_r_pos(z_lo_cut).0 >= 0.0 {
                RootPos::BelowCut
            } else {
                let z_star = solve_monotone_root_f64(z_lo_cut, z_hi_cut, true, eval_r_pos);
                RootPos::Finite(ctx.lift_root_k_pos(z_star, ln_k)?)
            };
            if need_price_taylor && let RootPos::Finite(z) = root {
                roots[n_roots] = (z, sigmoid_log_ratio(c2 + s2 * z, ln_k));
                n_roots += 1;
            }
            ctx.price_single_root(root, true, df_r, spec.option_type)
        } else {
            // Strictly concave residual (0 < s1 < s2): 0 or 2 roots around peak z_c.
            let z_c = ((s1_f / (s2_f - s1_f)).ln() + ln_k_f - c2_f) / s2_f;
            if can_fallback
                && z_c > z_lo_cut
                && z_c < z_hi_cut
                && eval_r_pos(z_c).0.abs() <= 12.0 * sd_cond_f
            {
                return Ok(None);
            }
            match solve_concave_positive_band(
                z_c,
                z_lo_cut,
                z_hi_cut,
                1e-14 * (s1_f + s2_f),
                eval_r_pos,
                |z| ctx.lift_root_k_pos(z, ln_k),
            )? {
                None => ctx.combine_with_parity(T::zero(), true, df_r, spec.option_type),
                Some((r1, r2, near_tangent)) => {
                    if need_price_taylor {
                        for r in [r1, r2] {
                            if let RootPos::Finite(z) = r {
                                roots[n_roots] = (z, sigmoid_log_ratio(c2 + s2 * z, ln_k));
                                n_roots += 1;
                            }
                        }
                    }
                    ctx.price_two_root_band(
                        r1,
                        r2,
                        true,
                        near_tangent,
                        df_r,
                        spec.option_type,
                        |a, b| ctx.gl16_call_band_k_pos(a, b, ln_k),
                    )
                }
            }
        }
    } else if k_f == 0.0 {
        let diff_s = s1_f - s2_f;
        if diff_s.abs() <= 1e-14 * s1_f.max(s2_f.abs()) {
            let diff = df_r * ctx.fwd_spread();
            if spec.option_type.is_call() {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            }
        } else {
            let z0 = (c2 - c1) / (s1 - s2);
            let z0_f = z0.val();
            let root = if z0_f >= z_hi_cut {
                RootPos::AboveCut
            } else if z0_f <= z_lo_cut {
                RootPos::BelowCut
            } else {
                let z_lifted = if spec.strike.has_nonzero_derivative_lanes() {
                    let y1_at_z0 = (c1 + s1 * z0).exp();
                    z0 + spec.strike / (y1_at_z0 * (s1 - s2))
                } else {
                    z0
                };
                RootPos::Finite(z_lifted)
            };
            if need_price_taylor && let RootPos::Finite(z) = root {
                let w2 = if spec.strike.has_nonzero_derivative_lanes() {
                    let y2 = (c2 + s2 * z).exp();
                    y2 / (y2 + spec.strike)
                } else {
                    T::one()
                };
                roots[n_roots] = (z, w2);
                n_roots += 1;
            }
            ctx.price_single_root(root, diff_s > 0.0, df_r, spec.option_type)
        }
    } else {
        let m = -spec.strike;
        let ln_m = m.ln();
        let ln_m_f = ln_m.val();
        let eval_r_neg = |z: f64| -> (f64, f64) {
            let a1 = c1_f + s1_f * z;
            let a2 = c2_f + s2_f * z;
            let r = log_add_exp(a1, ln_m_f) - a2;
            let w1 = sigmoid_log_ratio(a1, ln_m_f);
            (r, s1_f * w1 - s2_f)
        };
        let mut push_k_neg_root = |r: RootPos<T>| {
            if need_price_taylor && let RootPos::Finite(z) = r {
                let w1 = sigmoid_log_ratio(c1 + s1 * z, ln_m);
                if w1.val() > 1e-100 {
                    roots[n_roots] = (z, T::one() / w1);
                    n_roots += 1;
                }
            }
        };
        if s1_f == s2_f {
            let df_f = f2.val() - f1.val();
            let root = if df_f <= 0.0 {
                RootPos::AboveCut
            } else {
                let z_bs = ((m.val() / df_f).ln() + 0.5 * s1_f * s1_f) / s1_f;
                if z_bs >= z_hi_cut {
                    RootPos::AboveCut
                } else if z_bs <= z_lo_cut {
                    RootPos::BelowCut
                } else {
                    RootPos::Finite(ctx.lift_root_k_neg(z_bs, ln_m)?)
                }
            };
            push_k_neg_root(root);
            ctx.price_single_root(root, false, df_r, spec.option_type)
        } else if s2_f < 0.0 {
            // Anti-comonotonic (s2 < 0 < s1): strictly increasing.
            let root = if eval_r_neg(z_hi_cut).0 <= 0.0 {
                RootPos::AboveCut
            } else if eval_r_neg(z_lo_cut).0 >= 0.0 {
                RootPos::BelowCut
            } else {
                let z_star = solve_monotone_root_f64(z_lo_cut, z_hi_cut, true, eval_r_neg);
                RootPos::Finite(ctx.lift_root_k_neg(z_star, ln_m)?)
            };
            push_k_neg_root(root);
            ctx.price_single_root(root, true, df_r, spec.option_type)
        } else if s1_f < s2_f {
            // Strictly decreasing (0 < s1 < s2).
            let root = if eval_r_neg(z_lo_cut).0 <= 0.0 {
                RootPos::BelowCut
            } else if eval_r_neg(z_hi_cut).0 >= 0.0 {
                RootPos::AboveCut
            } else {
                let z_star = solve_monotone_root_f64(z_lo_cut, z_hi_cut, false, eval_r_neg);
                RootPos::Finite(ctx.lift_root_k_neg(z_star, ln_m)?)
            };
            push_k_neg_root(root);
            ctx.price_single_root(root, false, df_r, spec.option_type)
        } else {
            // Strictly concave Put residual u(z) = -r_neg(z) (s1 > s2 > 0): 0 or 2 roots around z_c.
            let z_c = ((s2_f / (s1_f - s2_f)).ln() + ln_m_f - c1_f) / s1_f;
            let eval_u_put = |z: f64| -> (f64, f64) {
                let (r, dr) = eval_r_neg(z);
                (-r, -dr)
            };
            match solve_concave_positive_band(
                z_c,
                z_lo_cut,
                z_hi_cut,
                1e-14 * (s1_f + s2_f),
                eval_u_put,
                |z| ctx.lift_root_k_neg(z, ln_m),
            )? {
                None => ctx.combine_with_parity(T::zero(), false, df_r, spec.option_type),
                Some((r1, r2, near_tangent)) => {
                    push_k_neg_root(r1);
                    push_k_neg_root(r2);
                    ctx.price_two_root_band(
                        r1,
                        r2,
                        false,
                        near_tangent,
                        df_r,
                        spec.option_type,
                        |a, b| ctx.gl16_put_band_k_neg(a, b, m, ln_m),
                    )
                }
            }
        }
    };

    if need_price_taylor && let Some((ds12, _)) = delta_s12 {
        let mut v1_tot = T::zero();
        let mut v2_tot = T::zero();
        let slope_tol = 1e-10 * (s1_f + s2_f.abs());
        for &(z, w2) in &roots[..n_roots] {
            let a_val = (s1 - s2 * w2).val().abs();
            if a_val <= slope_tol {
                if can_fallback {
                    return Ok(None);
                }
                continue;
            }
            let (v1_i, v2_i) = ctx.price_cov_terms_at_root(z, w2, df_r);
            if !v1_i.all_lanes_finite() || !v2_i.all_lanes_finite() {
                if can_fallback {
                    return Ok(None);
                }
                continue;
            }
            if can_fallback
                && v1_i.val().abs() > 1e-300
                && (v2_i.val() * ds12.val() / v1_i.val()).abs() > 1e-3
            {
                return Ok(None);
            }
            v1_tot += v1_i;
            v2_tot += v2_i;
        }
        if can_fallback
            && v1_tot.val().abs() > 1e-300
            && (v2_tot.val() * ds12.val() / v1_tot.val()).abs() > 1e-3
        {
            return Ok(None);
        }
        price += v1_tot * ds12 + v2_tot * (ds12 * ds12 * 0.5);
    }

    if !price.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite single-factor Gaussian spread price",
        ));
    }
    Ok(Some(price))
}

/// Adaptive 16-point Gauss–Legendre nodes over $Z_1 \sim \mathcal{N}(0, 1)$ on $[z_{\text{lo}}, z_{\text{hi}}]$,
/// seeding the exact stationary point and root(s) of
/// $r_1(z) = \ln F_2 - \frac{1}{2}\beta_2^2 + \beta_2 z - \ln(F_1 e^{-\frac{1}{2}s_{11} + \text{sd}_1 z} - K)$
/// with graded $\text{sd}_{\text{cond},2} / |r_1'(z^*)|$-scaled transition panels and adaptive $d_1$-span splitting.
fn build_conditional_z1_nodes(
    dom: ConditionalDomainF64,
    sd1: f64,
    beta2: f64,
    win: SeedWindow,
    z_k: Option<f64>,
) -> Vec<(f64, f64)> {
    let (c1, c2) = (dom.ln_f1 - 0.5 * sd1 * sd1, dom.ln_f2 - 0.5 * beta2 * beta2);
    let ln_f1_over_k = if dom.k > 0.0 {
        ln_ratio_near_one(dom.f1, dom.k)
    } else {
        0.0
    };
    let ln_m = if dom.k < 0.0 { (-dom.k).ln() } else { 0.0 };
    let small_vol = sd1 <= 1e-3 && beta2.abs() <= 1e-3;
    let eval_r1 = |z: f64| -> (f64, f64) {
        if dom.k > 0.0 {
            let u = ln_f1_over_k - 0.5 * sd1 * sd1 + sd1 * z;
            if u <= 0.0 {
                return (f64::INFINITY, f64::NEG_INFINITY);
            }
            let ln_keff = if u > 36.0 {
                dom.ln_k + u + (-(-u).exp()).ln_1p()
            } else {
                dom.ln_k + u.exp_m1().ln()
            };
            let r1 = if small_vol && u <= 36.0 {
                let e1_m1 = (-0.5 * sd1 * sd1 + sd1 * z).exp_m1();
                let e2_m1 = (-0.5 * beta2 * beta2 + beta2 * z).exp_m1();
                let rel = ((dom.f2 - dom.f1 + dom.k) + dom.f2 * e2_m1 - dom.f1 * e1_m1)
                    / (dom.k * u.exp_m1());
                if rel.abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    c2 + beta2 * z - ln_keff
                }
            } else {
                c2 + beta2 * z - ln_keff
            };
            (r1, beta2 + sd1 / (-u).exp_m1())
        } else if dom.k == 0.0 {
            ((c2 - c1) + (beta2 - sd1) * z, beta2 - sd1)
        } else {
            let a1 = c1 + sd1 * z;
            (
                c2 + beta2 * z - log_add_exp(a1, ln_m),
                beta2 - sd1 * sigmoid_log_ratio(a1, ln_m),
            )
        }
    };
    let mut seeded = Vec::with_capacity(32);
    if sd1 > 0.0 && win.sd_cond > 0.0 {
        if dom.k > 0.0 {
            let eval_neg = |z: f64| -> (f64, f64) {
                let (r, dr) = eval_r1(z);
                (-r, -dr)
            };
            if beta2 > sd1 {
                let zk = z_k.unwrap_or_else(|| (-ln_f1_over_k + 0.5 * sd1 * sd1) / sd1);
                let z_c = zk + (sd1 / (beta2 - sd1)).ln_1p() / sd1;
                win.concave(&mut seeded, z_c, beta2 * (beta2 - sd1), &eval_neg);
            } else {
                win.monotone(&mut seeded, true, f64::INFINITY, &eval_neg);
            }
        } else if dom.k == 0.0 {
            let slope = beta2 - sd1;
            if slope.abs() > 1e-300 {
                win.transition(&mut seeded, (c1 - c2) / slope, win.sd_cond / slope.abs());
            }
        } else if 0.0 < beta2 && beta2 < sd1 {
            let z_c = ((beta2 / (sd1 - beta2)).ln() + ln_m - c1) / sd1;
            win.concave(&mut seeded, z_c, beta2 * (sd1 - beta2), &eval_r1);
        } else {
            win.monotone(&mut seeded, beta2 >= sd1, f64::INFINITY, &eval_r1);
        }
    }
    win.refine(&seeded, |z| {
        let r = eval_r1(z).0;
        if !r.is_finite() {
            if r.is_sign_positive() { 1e6 } else { -1e6 }
        } else {
            (r / win.sd_cond + 0.5 * win.sd_cond).clamp(-1e6, 1e6)
        }
    })
}

/// Conditional Black–Scholes spread pricer conditioning on $Z_1$ for non-singular asymmetric
/// regimes where $s_{11} \ll s_{22}$ ($s_{11} \le 10^{-18} < s_{22}$).
fn gaussian_conditional_on_z1_spread_price<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    sd1: T,
    beta2: T,
    sd_cond2: T,
    rates: BsSpreadRates<T>,
) -> Result<T, QlError> {
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let (ln_f1, ln_f2, k_val) = (f1.ln(), f2.ln(), spec.strike.val());
    let z_lo_base = 0.0_f64.min(beta2.val()).min(sd1.val()) - 10.0;
    let z_hi = 0.0_f64.max(beta2.val()).max(sd1.val()) + 10.0;

    let (z_lo, z_k_opt, full_domain) = if k_val > 0.0 {
        let z_k_f = (-ln_ratio_near_one(f1.val(), k_val) + 0.5 * s11.val()) / sd1.val();
        if z_k_f >= z_hi {
            return Ok(apply_spread_parity(
                T::zero(),
                spec,
                rates.rate,
                rates.div_yields,
                spec.expiry,
            ));
        } else if z_k_f > z_lo_base {
            (z_k_f, Some(z_k_f), false)
        } else {
            (z_lo_base, Some(z_k_f), true)
        }
    } else {
        (z_lo_base, None, true)
    };

    let nodes = build_conditional_z1_nodes(
        ConditionalDomainF64 {
            f1: f1.val(),
            f2: f2.val(),
            k: k_val,
            ln_f1: ln_f1.val(),
            ln_f2: ln_f2.val(),
            ln_k: if k_val > 0.0 { k_val.ln() } else { 0.0 },
        },
        sd1.val(),
        beta2.val(),
        SeedWindow {
            lo: z_lo,
            hi: z_hi,
            sd_cond: sd_cond2.val(),
        },
        z_k_opt,
    );

    let integrate_put = full_domain && f1.val() > f2.val() + k_val;
    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    let ln_k = if k_val > 0.0 {
        spec.strike.ln()
    } else if k_val < 0.0 {
        (-spec.strike).ln()
    } else {
        T::zero()
    };
    let ln_f1_over_k = if k_val > 0.0 {
        ln_ratio_near_one(f1, spec.strike)
    } else {
        T::zero()
    };
    let small_cond = sd_cond2.val() <= 1e-3;
    let small_all = small_cond && sd1.val() <= 1e-3 && beta2.val().abs() <= 1e-3;
    let fwd_spread = f1 - f2 - spec.strike;

    let mut sum = T::zero();
    for &(z, wt) in &nodes {
        let z_t = T::from_f64(z);
        let phi_z = (-0.5 * z * z).exp() * inv_sqrt_tau;
        let ln_f2c = ln_f2 - beta2 * beta2 * 0.5 + beta2 * z;
        let f2_phi = f2 * (z_t - beta2).norm_pdf();

        let (ln_keff, keff_phi, u_pos) = if k_val > 0.0 {
            let u = ln_f1_over_k - s11 * 0.5 + sd1 * z;
            if u.val() <= 0.0 {
                continue;
            }
            if u.val() > 36.0 {
                (
                    ln_k + u + (-(-u).exp()).ln_1p(),
                    f1 * (z_t - sd1).norm_pdf() - spec.strike * phi_z,
                    Some(u),
                )
            } else {
                let em1 = u.exp_m1();
                (ln_k + em1.ln(), spec.strike * em1 * phi_z, Some(u))
            }
        } else if k_val == 0.0 {
            (
                ln_f1 - s11 * 0.5 + sd1 * z,
                f1 * (z_t - sd1).norm_pdf(),
                None,
            )
        } else {
            let a1 = ln_f1 - s11 * 0.5 + sd1 * z;
            (
                log_add_exp(a1, ln_k),
                f1 * (z_t - sd1).norm_pdf() - spec.strike * phi_z,
                None,
            )
        };

        let r1 = if small_all
            && let Some(u) = u_pos
            && u.val() <= 36.0
        {
            let e1_m1 = (-s11 * 0.5 + sd1 * z).exp_m1();
            let e2_m1 = (-beta2 * beta2 * 0.5 + beta2 * z).exp_m1();
            let rel = (-fwd_spread + f2 * e2_m1 - f1 * e1_m1) / (spec.strike * u.exp_m1());
            if rel.val().abs() < 0.5 {
                rel.ln_1p()
            } else {
                ln_f2c - ln_keff
            }
        } else {
            ln_f2c - ln_keff
        };

        let term = if small_cond {
            let delta_phi = if r1.val().abs() < 0.5 {
                keff_phi * r1.exp_m1()
            } else {
                f2_phi - keff_phi
            };
            bs_small_cond_term(r1, sd_cond2, f2_phi, delta_phi, integrate_put).1
        } else {
            let d1 = r1 / sd_cond2 + sd_cond2 * 0.5;
            let d2 = d1 - sd_cond2;
            if integrate_put {
                f2_phi * d1.norm_cdf() - keff_phi * d2.norm_cdf()
            } else {
                keff_phi * (-d2).norm_cdf() - f2_phi * (-d1).norm_cdf()
            }
        };
        sum += term * wt;
    }

    let price = combine_spread_otm_parity(
        df_r * sum,
        !integrate_put,
        fwd_spread,
        df_r,
        spec.option_type,
    );
    if !price.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite conditional-Z1 Gaussian spread price",
        ));
    }
    Ok(price)
}

/// Exact overflow-free 1D conditional Black–Scholes spread pricer for pure bivariate Gaussian laws
/// with covariance triplet $(s_{11}, s_{12}, s_{22})$ at expiry $T$, including degenerate
/// single-leg zero-variance and comonotonic / anti-comonotonic ($\rho = \pm 1$) limits.
#[cfg_attr(not(test), allow(dead_code))]
fn gaussian_conditional_spread_price<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    s12: T,
    s22: T,
    rates: BsSpreadRates<T>,
) -> Result<T, QlError> {
    gaussian_conditional_spread_price_exact(spec, s11, s12, s22, None, rates)
}

#[allow(clippy::too_many_arguments)]
fn single_leg_dirac_bs_price<T: Real>(
    df_r: T,
    f_act: T,
    f_tiny: T,
    k_eff: T,
    s_act: T,
    s12: T,
    s_tiny: T,
    want_active_call: bool,
) -> T {
    if k_eff.val() <= 0.0 {
        return if want_active_call {
            df_r * (f_act - k_eff)
        } else {
            T::zero()
        };
    }
    let sd = s_act.sqrt();
    let beta = s12 / sd;
    let d1 = (f_act / k_eff).ln() / sd + sd * 0.5;
    let d2 = d1 - sd;
    let z_star = -d2;
    let conv = if z_star.val().abs() < 38.0 {
        df_r * (f_tiny * (f_tiny / k_eff) * z_star.norm_pdf() / sd * 0.5)
            * (s_tiny + (z_star * z_star - T::one()) * beta * beta)
    } else {
        T::zero()
    };
    if f_act.val() <= k_eff.val() {
        let act_call = df_r
            * (f_act * d1.norm_cdf() - k_eff * d2.norm_cdf()
                + f_tiny * (d2.norm_cdf() - (beta - z_star).norm_cdf()))
            + conv;
        if want_active_call {
            act_call
        } else {
            act_call + df_r * (k_eff - f_act)
        }
    } else {
        let act_put = df_r
            * (k_eff * (-d2).norm_cdf() - f_act * (-d1).norm_cdf()
                + f_tiny * ((z_star - beta).norm_cdf() - (-d2).norm_cdf()))
            + conv;
        if want_active_call {
            act_put + df_r * (f_act - k_eff)
        } else {
            act_put
        }
    }
}

fn gaussian_conditional_spread_price_exact<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    s12: T,
    s22: T,
    exact_gap: Option<GaussianSingularGap<T>>,
    rates: BsSpreadRates<T>,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let s11_f = s11.val();
        let s22_f = s22.val();
        let both_zero = s11_f == 0.0 && s22_f == 0.0;
        let (dirac_s22, dirac_s11) = if !both_zero && (s11_f <= 1e-24 || s22_f <= 1e-24) {
            let t_f = spec.expiry.val();
            let f1_val = spec.weight1.val()
                * spec.spot1.val()
                * ((rates.rate.val() - rates.div_yields[0].val()) * t_f).exp();
            let f2_val = spec.weight2.val()
                * spec.spot2.val()
                * ((rates.rate.val() - rates.div_yields[1].val()) * t_f).exp();
            let d1 = f1_val * s11_f.sqrt();
            let d2 = f2_val * s22_f.sqrt();
            let use_s22 = s22_f == 0.0 || (s22_f <= 1e-24 && d2 <= 1e-6 * d1);
            let use_s11 = s11_f == 0.0 || (s11_f <= 1e-24 && d1 <= 1e-6 * d2);
            (use_s22, use_s11)
        } else {
            (false, false)
        };
        if both_zero || dirac_s22 || dirac_s11 {
            let df_r = (-rates.rate * spec.expiry).exp();
            let f1 = spec.weight1
                * spec.spot1
                * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
            let f2 = spec.weight2
                * spec.spot2
                * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
            let price = if both_zero {
                let diff = df_r * (f1 - f2 - spec.strike);
                if spec.option_type.is_call() {
                    diff.max_val(T::zero())
                } else {
                    (-diff).max_val(T::zero())
                }
            } else if dirac_s22 {
                single_leg_dirac_bs_price(
                    df_r,
                    f1,
                    f2,
                    f2 + spec.strike,
                    s11,
                    s12,
                    s22,
                    spec.option_type.is_call(),
                )
            } else {
                single_leg_dirac_bs_price(
                    df_r,
                    f2,
                    f1,
                    f1 - spec.strike,
                    s22,
                    s12,
                    s11,
                    !spec.option_type.is_call(),
                )
            };
            if !price.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite single-leg Gaussian spread price",
                ));
            }
            return Ok(price);
        }

        let gap = if let Some(g) = exact_gap {
            g
        } else {
            let sd1 = s11.sqrt();
            let sd2 = s22.sqrt();
            let beta1 = s12 / sd2;
            let beta2 = s12 / sd1;
            let v_cond1 = s11 - beta1 * beta1;
            let v_cond2 = s22 - beta2 * beta2;
            let prod = (s11 * s22).sqrt();
            let delta_s12 = if s12.val() >= 0.0 {
                s12 - prod
            } else {
                s12 + prod
            };
            GaussianSingularGap {
                sd1,
                sd2,
                beta1,
                beta2,
                v_cond1,
                sd_cond1: v_cond1.sqrt(),
                sd_cond2: v_cond2.sqrt(),
                delta_s12,
            }
        };
        let strictly_singular = gap.v_cond1.val() <= 1e-28 * s11.val()
            || (spec.strike.val() <= 0.0 && gap.v_cond1.val() <= 1e-14 * s11.val());
        if strictly_singular {
            let taylor =
                if gap.delta_s12.val() != 0.0 || gap.delta_s12.has_nonzero_derivative_lanes() {
                    Some((gap.delta_s12, 0.0))
                } else {
                    None
                };
            return gaussian_single_factor_spread_price(spec, s11, s12, s22, taylor, rates)?.ok_or(
                QlError::InvalidArgument("singular Gaussian spread evaluation failed"),
            );
        }
        if gap.v_cond1.val() <= 1e-8 * s11.val() && spec.strike.val() > 0.0 {
            let sd_cond_f = gap.v_cond1.val().sqrt();
            if let Some(price) = gaussian_single_factor_spread_price(
                spec,
                s11,
                s12,
                s22,
                Some((gap.delta_s12, sd_cond_f)),
                rates,
            )? {
                return Ok(price);
            }
        }
        if let Some(price) =
            gaussian_spread::try_tiny_leg_cv_spread_price(spec, rates, s11, s12, s22, gap)
        {
            if !price.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite control-variate Gaussian spread price",
                ));
            }
            return Ok(price);
        }
        if s11.val() <= 1e-18 && s22.val() > 1e-12 {
            return gaussian_conditional_on_z1_spread_price(
                spec,
                s11,
                gap.sd1,
                gap.beta2,
                gap.sd_cond2,
                rates,
            );
        }
        let nodes = build_conditional_bs_nodes_for_spec(
            spec,
            rates,
            gap.sd2.val(),
            gap.beta1.val(),
            gap.sd_cond1.val(),
        );
        let moments = ConditionalBsMoments {
            sd2: gap.sd2,
            sd2_sq: s22,
            beta: gap.beta1,
            sd_cond: gap.sd_cond1,
        };
        let (price, _, _) = conditional_bs_spread_quad(spec, rates, moments, &nodes, None);
        if !price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite conditional Gaussian spread price",
            ));
        }
        Ok(price)
    })
}

struct QuadPlan2D {
    nodes: Vec<(f64, f64, f64, f64, f64)>, // (u1, u2, weight, ln_p_re, ln_p_im)
}

fn build_hurd_zhou_plan<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    mu: [T; 2],
    expiry: T,
    x1_val: f64,
    x2_val: f64,
    (eps1, eps2): (f64, f64),
    config: &HurdZhouQuadConfig,
) -> Result<Option<QuadPlan2D>, QlError> {
    const RAY_U_CAP: f64 = 2048.0;
    const MAX_2D_GRID_NODES: usize = 1_500_000;

    let (all_converged, s11, s_diff, v_max, w_neg_max, w_pos_max) = probe_without_tape(|| {
        let (s11_t, s12_t, s22_t) =
            model
                .covariance(expiry)
                .unwrap_or((T::zero(), T::zero(), T::zero()));
        let s11 = s11_t.val().max(0.0);
        let s12 = s12_t.val();
        let s22 = s22_t.val().max(0.0);
        let s_diff = (s11 - 2.0 * s12 + s22).max(0.0);
        let eps1_t = T::from_f64(eps1);
        let eps2_t = T::from_f64(eps2);
        let log_env = |v: f64, w: f64| -> f64 {
            let u1 = v - w;
            let u2 = w;
            let (pr, _) = model.char_exponent_fast(
                mu,
                T::from_f64(u1),
                T::from_f64(u2),
                eps1_t,
                eps2_t,
                expiry,
            );
            let lr = hurd_zhou_log_payoff_transform(u1, u2, eps1, eps2)
                .map(|(r, _)| r)
                .unwrap_or(f64::NEG_INFINITY);
            pr.val() + lr
        };
        let peak = log_env(0.0, 0.0);
        let target = peak + config.tail_tol.ln();
        let probe_ray = |ray: &dyn Fn(f64) -> (f64, f64), base_scale: f64| -> (f64, bool) {
            let mut u = base_scale.clamp(4.0, 64.0);
            while u < RAY_U_CAP {
                let (rv, rw) = ray(u);
                if log_env(rv, rw) < target {
                    return (u, true);
                }
                u *= 1.6;
            }
            let (rv, rw) = ray(RAY_U_CAP);
            (RAY_U_CAP, log_env(rv, rw) < target)
        };
        let v_scale = (8.0 / s11.max(1e-8).sqrt()).clamp(6.0, 64.0);
        let w_scale = (8.0 / s_diff.max(1e-8).sqrt()).clamp(6.0, 64.0);
        let ratio_w = if s_diff > 1e-12 {
            (s11 - s12) / s_diff
        } else {
            0.0
        };
        let ratio_v = if s11 > 1e-12 { (s11 - s12) / s11 } else { 0.0 };
        // Probe all coordinate axes AND both Quadrant-I (s11 > s12) and Quadrant-IV (s11 < s12) ridges.
        let (v_ax, c1) = probe_ray(&|v| (v, 0.0), v_scale);
        let (v_opt, c2) = probe_ray(&|v| (v, v * ratio_w), v_scale);
        let (wn_ax, c3) = probe_ray(&|w| (0.0, -w), w_scale);
        let (wn_opt, c4) = probe_ray(&|w| ((-w * ratio_v).max(0.0), -w), w_scale);
        let (wp_ax, c5) = probe_ray(&|w| (0.0, w), w_scale);
        let (wp_opt, c6) = probe_ray(&|w| ((w * ratio_v).max(0.0), w), w_scale);
        (
            c1 && c2 && c3 && c4 && c5 && c6,
            s11,
            s_diff,
            v_ax.max(v_opt),
            wn_ax.max(wn_opt),
            wp_ax.max(wp_opt),
        )
    });
    if !all_converged {
        return Ok(None);
    }

    let a1 = -(eps1 + eps2 + 1.0);
    let a2 = eps2;
    let hard_max_panels = config.max_panels.max(256);
    let mu1_t = mu[0].val() * expiry.val();
    let mu2_t = mu[1].val() * expiry.val();
    // Resolve BOTH Fourier phase oscillations AND sharp diagonal Gaussian ridges
    // (transverse widths ~ 1/sqrt(s11) in v and 1/sqrt(s_diff) in w).
    let osc_v = x1_val
        .abs()
        .max((x1_val + mu1_t).abs())
        .max(2.8 * s11.sqrt());
    let osc_w = (x1_val - x2_val)
        .abs()
        .max((x1_val - x2_val + mu1_t - mu2_t).abs())
        .max(2.8 * s_diff.sqrt());

    let Some(v_nodes) = build_halfline_gl16(v_max, a1, osc_v, config.min_panels, hard_max_panels)
    else {
        return Ok(None);
    };
    let Some(w_neg_nodes) =
        build_halfline_gl16(w_neg_max, a2, osc_w, config.min_panels, hard_max_panels)
    else {
        return Ok(None);
    };
    let Some(w_pos_nodes) = build_halfline_gl16(
        w_pos_max,
        a2,
        osc_w,
        (config.min_panels / 2).max(2),
        hard_max_panels,
    ) else {
        return Ok(None);
    };

    let total_w = w_neg_nodes.len() + w_pos_nodes.len();
    if v_nodes.len().saturating_mul(total_w) > MAX_2D_GRID_NODES {
        return Ok(None);
    }

    let lg_v: Vec<(f64, f64)> = v_nodes
        .iter()
        .map(|&(v, _)| complex_ln_gamma(a1, v))
        .collect::<Result<_, _>>()?;
    let mut w_all = Vec::with_capacity(total_w);
    for &(w_mag, wt) in &w_neg_nodes {
        w_all.push((-w_mag, wt));
    }
    for &(w_mag, wt) in &w_pos_nodes {
        w_all.push((w_mag, wt));
    }
    let lg_w: Vec<(f64, f64)> = w_all
        .iter()
        .map(|&(w, _)| complex_ln_gamma(a2, -w))
        .collect::<Result<_, _>>()?;

    let a3 = 1.0 - eps1;
    let (ln_p0_re, _) = hurd_zhou_log_payoff_transform(0.0, 0.0, eps1, eps2)?;
    let prune_cutoff = ln_p0_re - 45.0;
    let mut nodes = Vec::with_capacity(v_nodes.len() * w_all.len());
    for (&(v, wv), &(l1r, l1i)) in v_nodes.iter().zip(&lg_v) {
        for (&(w, ww), &(l2r, l2i)) in w_all.iter().zip(&lg_w) {
            let u1 = v - w;
            let u2 = w;
            let (l3r, l3i) = complex_ln_gamma(a3, u1)?;
            let ln_p_re = l1r + l2r - l3r;
            // Parameter-independent pruning of exponentially negligible tail (|Phi(u+ie)| <= Phi(ie)).
            if ln_p_re < prune_cutoff {
                continue;
            }
            let ln_p_im = l1i + l2i - l3i;
            nodes.push((u1, u2, wv * ww, ln_p_re, ln_p_im));
        }
    }
    Ok(Some(QuadPlan2D { nodes }))
}

/// Select an admissible damping contour along the convex strip segment
/// $(-1, 0) + \lambda(\epsilon_1 + 1, \epsilon_2)$ ($\lambda \in (0, 1]$) whenever the
/// configured contour would suffer severe high-vol or small-strike `f64` damping amplification.
fn select_effective_contour<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    mu: [T; 2],
    expiry: T,
    (x1_val, x2_val): (f64, f64),
    scale_log: f64,
    upper_log: f64,
    config: &HurdZhouQuadConfig,
) -> (f64, f64, f64) {
    probe_without_tape(|| {
        let origin_excess = |e1: f64, e2: f64| -> f64 {
            let (pr, _) = model.char_exponent_fast(
                mu,
                T::zero(),
                T::zero(),
                T::from_f64(e1),
                T::from_f64(e2),
                expiry,
            );
            let lr = hurd_zhou_log_payoff_transform(0.0, 0.0, e1, e2)
                .map(|(r, _)| r)
                .unwrap_or(f64::INFINITY);
            let log_peak = scale_log - e1 * x1_val - e2 * x2_val + pr.val() + lr;
            log_peak - upper_log
        };
        let mut best_e1 = config.eps1;
        let mut best_e2 = config.eps2;
        let mut best_excess = origin_excess(best_e1, best_e2);
        if best_excess <= 12.0 {
            return (best_e1, best_e2, best_excess);
        }
        let mut lambda = 0.5_f64;
        for _ in 0..12 {
            let cand_e1 = -1.0 + lambda * (config.eps1 + 1.0);
            let cand_e2 = lambda * config.eps2;
            if cand_e2 > 1e-6
                && cand_e1 + cand_e2 < -1.0 - 1e-6
                && model.validate_strip(cand_e1, cand_e2).is_ok()
            {
                let ex = origin_excess(cand_e1, cand_e2);
                if ex < best_excess {
                    best_e1 = cand_e1;
                    best_e2 = cand_e2;
                    best_excess = ex;
                    if best_excess <= 12.0 {
                        break;
                    }
                }
            }
            lambda *= 0.5;
        }
        (best_e1, best_e2, best_excess)
    })
}

/// High-order 2D graded Gauss–Legendre evaluator for Hurd & Zhou (2010) spread options
/// $(w_1 S_1(T) - w_2 S_2(T) - K)_+$ ($K > 0$, puts via exact spread put-call parity).
/// Generic across `f64`, `Dual`, `Dual2`, and `TapeVar`.
pub fn price_spread_hurd_zhou<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    spec: &SpreadOptionSpec<T>,
    config: &HurdZhouQuadConfig,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        spec.validate(true)?;
        model.validate_strip(config.eps1, config.eps2)?;
        if spec.expiry.val() == 0.0 {
            let intrinsic = spread_intrinsic(spec);
            if !intrinsic.all_lanes_finite() {
                return Err(QlError::InvalidArgument("non-finite spread intrinsic"));
            }
            return Ok(intrinsic);
        }
        let (s11, _s12, s22) = model.covariance(spec.expiry)?;
        let f1_disc = spec.weight1 * spec.spot1 * (-model.dividend_yields[0] * spec.expiry).exp();
        let f2_disc = spec.weight2 * spec.spot2 * (-model.dividend_yields[1] * spec.expiry).exp();
        let df_r = (-model.risk_free_rate * spec.expiry).exp();
        let k_disc = spec.strike * df_r;
        if s11.val() == 0.0 && s22.val() == 0.0 {
            let diff = f1_disc - f2_disc - k_disc;
            let det = if spec.option_type.is_call() {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            };
            return Ok(det);
        }

        let mu = model.risk_neutral_drifts_unchecked();
        let x1 = (spec.weight1 * spec.spot1 / spec.strike).ln();
        let x2 = (spec.weight2 * spec.spot2 / spec.strike).ln();
        let inv_2pi_sq = 1.0 / (2.0 * PI * PI);
        let upper_scale = f1_disc.val().max(f2_disc.val() + k_disc.val()).max(1e-12);
        let scale_val = (df_r * spec.strike * inv_2pi_sq).val();
        let (eps1_eff, eps2_eff, peak_excess) = select_effective_contour(
            model,
            mu,
            spec.expiry,
            (x1.val(), x2.val()),
            scale_val.ln(),
            upper_scale.ln(),
            config,
        );
        if !peak_excess.is_finite() || peak_excess > 25.0 {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou damping amplification exceeds f64 precision",
            ));
        }

        let pure_gaussian = is_pure_gaussian(model);
        let rates = BsSpreadRates {
            rate: model.risk_free_rate,
            div_yields: model.dividend_yields,
        };
        if pure_gaussian {
            let (g_s11, g_s12, g_s22, gap) = model.gaussian_cov_and_singular_gap(spec.expiry);
            let is_near_degenerate = g_s11.val() <= 1e-18
                || g_s22.val() <= 1e-18
                || gap.v_cond1.val() <= 1e-6 * g_s11.val();
            if is_near_degenerate {
                return gaussian_conditional_spread_price_exact(
                    spec,
                    g_s11,
                    g_s12,
                    g_s22,
                    Some(gap),
                    rates,
                );
            }
        }

        let Some(plan) = build_hurd_zhou_plan(
            model,
            mu,
            spec.expiry,
            x1.val(),
            x2.val(),
            (eps1_eff, eps2_eff),
            config,
        )?
        else {
            if pure_gaussian {
                let (g_s11, g_s12, g_s22, gap) = model.gaussian_cov_and_singular_gap(spec.expiry);
                return gaussian_conditional_spread_price_exact(
                    spec,
                    g_s11,
                    g_s12,
                    g_s22,
                    Some(gap),
                    rates,
                );
            }
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou 2D quadrature exceeds Nyquist panel budget",
            ));
        };

        let eps1 = T::from_f64(eps1_eff);
        let eps2 = T::from_f64(eps2_eff);
        let log_damp = -eps1 * x1 - eps2 * x2;
        let bs_cov = model.bs_unit_cov();
        let mut sum = T::zero();
        let mut sum_abs = 0.0_f64;
        for &(u1_f, u2_f, wt, ln_p_re, ln_p_im) in &plan.nodes {
            let u1 = T::from_f64(u1_f);
            let u2 = T::from_f64(u2_f);
            let (psi_r, psi_i) = if let Some((s1_sq, s12_u, s2_sq)) = bs_cov {
                FactorLevyProcess2D::<T, Z, Y>::char_exponent_bs(
                    mu,
                    s1_sq,
                    s12_u,
                    s2_sq,
                    u1,
                    u2,
                    eps1,
                    eps2,
                    spec.expiry,
                )
            } else {
                model.char_exponent_fast(mu, u1, u2, eps1, eps2, spec.expiry)
            };
            let log_amp = log_damp + psi_r + ln_p_re;
            let amp = log_amp.exp();
            let phase = x1 * u1_f + x2 * u2_f + psi_i + ln_p_im;
            let term = amp * phase.cos() * wt;
            sum_abs += amp.val().abs() * wt;
            sum += term;
        }
        if !sum_abs.is_finite() || scale_val * sum_abs > 1e11 * upper_scale {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou quadrature damping cancellation exceeds f64 precision",
            ));
        }
        let call = df_r * spec.strike * sum * inv_2pi_sq;
        let call_lb_t = (f1_disc - f2_disc - k_disc).max_val(T::zero());
        let call_lb = call_lb_t.val();
        let call_ub = f1_disc.val();
        let bound_tol = 1e-7 * upper_scale.max(1.0);
        if !call.all_lanes_finite()
            || call.val() < call_lb - bound_tol
            || call.val() > call_ub + bound_tol
        {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou quadrature violated spread no-arbitrage bounds",
            ));
        }
        let call = call.max_val(call_lb_t);
        let price = apply_spread_parity(
            call,
            spec,
            model.risk_free_rate,
            model.dividend_yields,
            spec.expiry,
        );
        if !price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite Hurd-Zhou quadrature spread price",
            ));
        }
        Ok(price)
    })
}

/// Precomputed radix-2 Bluestein / Chirp-Z plan for $\sum_{k=0}^{N-1} x_k e^{+i \alpha k m}$.
struct ChirpZInversePlan {
    n: usize,
    size: usize,
    chirp: Vec<(f64, f64)>,
    kernel_fft: Vec<(f64, f64)>,
}

impl ChirpZInversePlan {
    fn new(n: usize, alpha: f64) -> Self {
        let size = (2 * n - 1).next_power_of_two();
        let mut chirp = Vec::with_capacity(n);
        let mut kernel_fft = vec![(0.0, 0.0); size];
        for k in 0..n {
            let ang = 0.5 * alpha * (k as f64) * (k as f64);
            let (s, c) = ang.sin_cos();
            chirp.push((c, s));
            kernel_fft[k] = (c, -s);
            if k != 0 {
                kernel_fft[size - k] = (c, -s);
            }
        }
        radix2_fft_in_place(&mut kernel_fft, false);
        Self {
            n,
            size,
            chirp,
            kernel_fft,
        }
    }

    fn apply_in_place<T: Real>(&self, values: &mut [(T, T)], scratch: &mut [(T, T)]) {
        for slot in scratch.iter_mut() {
            *slot = (T::zero(), T::zero());
        }
        for k in 0..self.n {
            let (c, s) = self.chirp[k];
            let (xr, xi) = values[k];
            scratch[k] = (xr * c - xi * s, xr * s + xi * c);
        }
        radix2_fft_in_place(scratch, false);
        for (a, &(br, bi)) in scratch.iter_mut().zip(&self.kernel_fft) {
            let (ar, ai) = *a;
            *a = (ar * br - ai * bi, ar * bi + ai * br);
        }
        radix2_fft_in_place(scratch, true);
        for m in 0..self.n {
            let (c, s) = self.chirp[m];
            let (yr, yi) = scratch[m];
            values[m] = (yr * c - yi * s, yr * s + yi * c);
        }
    }
}

fn apply_2d_transform_in_place<T: Real>(
    grid: &mut [(T, T)],
    n: usize,
    mut transform_1d: impl FnMut(&mut [(T, T)]),
) {
    for k1 in 0..n {
        transform_1d(&mut grid[k1 * n..(k1 + 1) * n]);
    }
    let mut col = vec![(T::zero(), T::zero()); n];
    for m2 in 0..n {
        for k1 in 0..n {
            col[k1] = grid[k1 * n + m2];
        }
        transform_1d(&mut col);
        for m1 in 0..n {
            grid[m1 * n + m2] = col[m1];
        }
    }
}

/// $O(N^2 \log N)$ 2D radix-2 FFT (and optional fractional Chirp-Z FFT) grid evaluator for
/// Hurd & Zhou (2010) spread options. Returns a [`HurdZhouFftGrid`] supporting bilinear and
/// bicubic Lagrange lookup for any spot/weight/strike tuple inside the grid stencil.
pub fn price_spread_hurd_zhou_fft_grid<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    expiry: T,
    config: &HurdZhouFftConfig,
) -> Result<HurdZhouFftGrid<T>, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        if !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou 2D FFT requires finite positive expiry",
            ));
        }
        model.validate_strip(config.eps1, config.eps2)?;

        let n = 1usize << config.fft_power_of_two;
        let u_bar = config.u_max;
        let eta = 2.0 * u_bar / n as f64;
        let std_dx = TAU / (n as f64 * eta);
        let dx = config.dx.unwrap_or(std_dx);
        let fractional = config.dx.is_some() && (dx - std_dx).abs() > 1e-14 * std_dx;
        let half_span = 0.5 * n as f64 * dx;
        let x1_min = config.center_x[0] - half_span;
        let x2_min = config.center_x[1] - half_span;

        let mu = model.risk_neutral_drifts_unchecked();
        let eps1 = T::from_f64(config.eps1);
        let eps2 = T::from_f64(config.eps2);

        // Precompute O(N) 1D Gamma logs and idiosyncratic characteristic exponents.
        let a1 = -(config.eps1 + config.eps2 + 1.0);
        let a2 = config.eps2;
        let a3 = 1.0 - config.eps1;
        let lg_sum: Vec<(f64, f64)> = (0..(2 * n - 1))
            .map(|s| complex_ln_gamma(a1, -2.0 * u_bar + s as f64 * eta))
            .collect::<Result<_, _>>()?;
        let mut lg_u1 = Vec::with_capacity(n);
        let mut lg_u2 = Vec::with_capacity(n);
        let mut idio1 = Vec::with_capacity(n);
        let mut idio2 = Vec::with_capacity(n);
        for k in 0..n {
            let u_f = -u_bar + k as f64 * eta;
            let u_t = T::from_f64(u_f);
            lg_u1.push(complex_ln_gamma(a3, u_f)?);
            lg_u2.push(complex_ln_gamma(a2, -u_f)?);
            let (y1r, y1i) = model.idiosyncratic[0].char_exponent_shifted(u_t, -eps1);
            let (y2r, y2i) = model.idiosyncratic[1].char_exponent_shifted(u_t, -eps2);
            idio1.push((y1r - eps1 * mu[0], y1i + u_t * mu[0]));
            idio2.push((y2r - eps2 * mu[1], y2i + u_t * mu[1]));
        }

        let mut grid = vec![(T::zero(), T::zero()); n * n];
        for k1 in 0..n {
            let u1_f = -u_bar + k1 as f64 * eta;
            let u1 = T::from_f64(u1_f);
            let phase1 = k1 as f64 * eta * x1_min;
            let (l3r, l3i) = lg_u1[k1];
            let (i1r, i1i) = idio1[k1];
            let row_offset = k1 * n;
            for k2 in 0..n {
                let u2_f = -u_bar + k2 as f64 * eta;
                let u2 = T::from_f64(u2_f);
                let mut re = i1r + idio2[k2].0;
                let mut im = i1i + idio2[k2].1;
                for (z, a) in model.factors.iter().zip(&model.loadings) {
                    let uk = a[0] * u1 + a[1] * u2;
                    let bk = -(a[0] * eps1 + a[1] * eps2);
                    let (zr, zi) = z.char_exponent_shifted(uk, bk);
                    re += zr;
                    im += zi;
                }
                let (l1r, l1i) = lg_sum[k1 + k2];
                let (l2r, l2i) = lg_u2[k2];
                let lp_r = l1r + l2r - l3r;
                let lp_i = l1i + l2i - l3i;
                let phase = im * expiry + (lp_i + phase1 + k2 as f64 * eta * x2_min);
                let amp = (re * expiry + lp_r).exp();
                grid[row_offset + k2] = (amp * phase.cos(), amp * phase.sin());
            }
        }

        if fractional {
            let plan = ChirpZInversePlan::new(n, eta * dx);
            let mut scratch = vec![(T::zero(), T::zero()); plan.size];
            apply_2d_transform_in_place(&mut grid, n, |line| {
                plan.apply_in_place(line, &mut scratch);
            });
        } else {
            apply_2d_transform_in_place(&mut grid, n, |line| {
                radix2_fft_in_place(line, true);
            });
        }

        let scale = if fractional {
            (eta / TAU) * (eta / TAU)
        } else {
            1.0 / (dx * dx)
        };
        let mut damped_surface = Vec::with_capacity(n * n);
        for m1 in 0..n {
            let x1 = x1_min + m1 as f64 * dx;
            for m2 in 0..n {
                let x2 = x2_min + m2 as f64 * dx;
                let (gr, gi) = grid[m1 * n + m2];
                let ang = -u_bar * (x1 + x2);
                let (s, c) = ang.sin_cos();
                let val = (gr * c - gi * s) * scale;
                if !val.all_lanes_finite() {
                    return Err(QlError::InvalidArgument(
                        "non-finite entry in Hurd-Zhou 2D FFT surface",
                    ));
                }
                damped_surface.push(val);
            }
        }

        Ok(HurdZhouFftGrid {
            x1_min,
            x2_min,
            dx,
            n,
            eps1: config.eps1,
            eps2: config.eps2,
            expiry,
            risk_free_rate: model.risk_free_rate,
            dividend_yields: model.dividend_yields,
            damped_surface,
        })
    })
}

/// Build oscillation-aware 16-point Gauss–Legendre nodes `(u, weight)` (including the
/// Lewis kernel $1 / (u^2 + 1/4)$) for the 1D Lévy Margrabe exchange integral on $[0, \infty)$.
/// Uses geometric grading near $u = 0$, Nyquist-resolved panels $\Delta u \le 10 / \omega$
/// throughout the oscillatory body, and exact 16-order binomial Euler tail acceleration when
/// slow algebraic tails (e.g. pure-jump VG/Merton/Kou) oscillate past the direct panel budget.
fn build_exchange_margrabe_nodes<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    mu: [T; 2],
    expiry: T,
    x_val: f64,
) -> Vec<(f64, f64)> {
    probe_without_tape(|| {
        let half = T::from_f64(-0.5);
        let char_at = |u: f64| -> (f64, f64) {
            let (er, ei) =
                model.char_exponent_fast(mu, T::from_f64(u), T::from_f64(-u), half, half, expiry);
            (er.val(), ei.val())
        };
        let log_env = |u: f64| -> f64 { char_at(u).0 - (u * u + 0.25).ln() };
        let peak = log_env(0.0);
        let mut u_decay = 1.0_f64;
        while u_decay < 1e7 && log_env(u_decay) > peak - 38.0 {
            u_decay *= 1.5;
        }

        let drift_diff = (mu[0].val() - mu[1].val()) * expiry.val();
        let ei_1 = char_at(1.0).1;
        let osc_freq = (x_val + drift_diff)
            .abs()
            .max(x_val.abs())
            .max((x_val + ei_1).abs());
        let h_osc = if osc_freq > 1e-6 {
            10.0 / osc_freq
        } else {
            f64::INFINITY
        };

        let push_lewis_panel = |nodes: &mut Vec<(f64, f64)>, a: f64, b: f64, scale: f64| {
            push_gl16_panel(nodes, a, b, |u, w| scale * w / (u * u + 0.25));
        };

        let direct_edges = |u_end: f64| -> Option<Vec<f64>> {
            let h0 = 0.4_f64.min(h_osc).min(u_end / 4.0);
            build_graded_edges(u_end, h0, h_osc, 1.6, 128)
        };

        if let Some(edges) = direct_edges(u_decay) {
            let mut nodes = Vec::with_capacity((edges.len() - 1) * 16);
            for panel in edges.windows(2) {
                push_lewis_panel(&mut nodes, panel[0], panel[1], 1.0);
            }
            return nodes;
        }

        // Slow oscillatory tail (e.g. pure-jump VG/Merton/Kou or tiny diff_var):
        // integrate [0, u0] directly and close [u0, inf) with 16-order binomial Euler half-periods.
        let omega_tail = (x_val + drift_diff).abs();
        if omega_tail > 1e-4 {
            let half_period = PI / omega_tail;
            let u0 = (32.0 * half_period).max(20.0 * h_osc.min(4.0)).min(u_decay);
            let phi_at = |u: f64| x_val * u + char_at(u).1;
            let dphi1 = (phi_at(u0 + half_period) - phi_at(u0)).abs();
            let dphi2 = (phi_at(u0 + 2.0 * half_period) - phi_at(u0 + half_period)).abs();
            let steady_osc = (dphi1 - PI).abs() < 0.05 * PI && (dphi2 - PI).abs() < 0.05 * PI;
            if steady_osc && let Some(body_edges) = direct_edges(u0) {
                const EULER_M: usize = 16;
                let mut binom = [0u64; EULER_M + 1];
                binom[0] = 1;
                for i in 1..=EULER_M {
                    for j in (1..=i).rev() {
                        binom[j] += binom[j - 1];
                    }
                }
                let inv_pow2 = 1.0 / ((1u64 << EULER_M) as f64);
                let mut suffix = 0u64;
                let mut euler_w = [0.0_f64; EULER_M];
                for k in (0..EULER_M).rev() {
                    suffix += binom[k + 1];
                    euler_w[k] = suffix as f64 * inv_pow2;
                }
                let mut nodes = Vec::with_capacity((body_edges.len() - 1 + EULER_M) * 16);
                for panel in body_edges.windows(2) {
                    push_lewis_panel(&mut nodes, panel[0], panel[1], 1.0);
                }
                for (k, &wk) in euler_w.iter().enumerate() {
                    let a = u0 + k as f64 * half_period;
                    let b = a + half_period;
                    push_lewis_panel(&mut nodes, a, b, wk);
                }
                return nodes;
            }
        }

        // Non-steady or non-oscillatory fallback: cap direct panels while respecting h_osc.
        let mut nodes = Vec::new();
        let mut t = 0.0_f64;
        let mut h = 0.4_f64.min(h_osc).min(u_decay / 4.0).max(1e-6);
        for _ in 0..256 {
            if t >= u_decay {
                break;
            }
            let next = (t + h).min(u_decay);
            push_lewis_panel(&mut nodes, t, next, 1.0);
            t = next;
            h = (h * 1.6).min(h_osc);
        }
        nodes
    })
}

/// Keep both residual risks when the volatilities nearly match and rho approaches one.
fn gaussian_log_ratio_variance<T: Real>(gap: T, product: T, rho: T, expiry: T) -> T {
    (gap * gap + product * (T::one() - rho) * 2.0) * expiry
}

fn gaussian_log_ratio_sd<T: Real>(gap: T, product: T, rho: T, expiry: T) -> T {
    // At fixed perfect correlation, sqrt(gap² T) loses the volatility Hessian.
    if expiry.val() > 0.0 && rho.val() == 1.0 && !rho.has_nonzero_derivative_lanes() {
        return gap.abs() * expiry.sqrt();
    }
    let var = gaussian_log_ratio_variance(gap, product, rho, expiry);
    if var.val() == 0.0 && var.all_lanes_finite() {
        T::zero()
    } else {
        var.sqrt()
    }
}

fn gaussian_exchange_price<T: Real>(
    f1: T,
    f2: T,
    difference: T,
    sd: T,
    kind: OptionType,
) -> Result<T, QlError> {
    if ![f1, f2, difference, sd].iter().all(Real::all_lanes_finite) {
        return Err(QlError::InvalidArgument(
            "non-finite Gaussian exchange inputs",
        ));
    }
    let price = if sd.val() == 0.0 {
        crate::intrinsic_value(difference, T::zero(), kind)
    } else {
        ql_vol::black76_with_difference(f1, f2, difference, sd, T::one(), kind.is_call())
    };
    if !price.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite Gaussian exchange price",
        ));
    }
    Ok(price)
}

/// Exact pricer at $K = 0$ for the bivariate Lévy Margrabe
/// exchange option $(w_1 S_1(T) - w_2 S_2(T))_+$ (call) or $(w_2 S_2(T) - w_1 S_1(T))_+$ (put).
/// Pure Gaussian models use the Black formula. The 1D Lewis integral for jump models uses
/// $S_2$ as numeraire so the half-moment contour $\Phi_T(u - i/2, -u - i/2)$ is guaranteed
/// to lie strictly inside the open exponential-moment strip of every martingale-valid factor model.
pub fn price_exchange_levy_margrabe<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    spot1: T,
    spot2: T,
    weight1: T,
    weight2: T,
    expiry: T,
    option_type: OptionType,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        model.validate()?;
        if [spot1, spot2, weight1, weight2, expiry]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || spot1.val() <= 0.0
            || spot2.val() <= 0.0
            || weight1.val() <= 0.0
            || weight2.val() <= 0.0
            || expiry.val() < 0.0
        {
            return Err(QlError::InvalidArgument("invalid exchange option inputs"));
        }
        let w1s1 = weight1 * spot1;
        let w2s2 = weight2 * spot2;
        if expiry.val() == 0.0 {
            return gaussian_exchange_price(w1s1, w2s2, w1s1 - w2s2, T::zero(), option_type);
        }
        let f1_disc = w1s1 * (-model.dividend_yields[0] * expiry).exp();
        let f2_disc = w2s2 * (-model.dividend_yields[1] * expiry).exp();
        let diff_var = model.validated_spread_diff_variance(expiry)?;
        let exchange =
            |sd| gaussian_exchange_price(f1_disc, f2_disc, f1_disc - f2_disc, sd, option_type);
        // A single common Gaussian shock has an unsquared log-ratio loading.
        if let [a] = model.loadings.as_slice()
            && let Some(sigma) = model.factors[0].gaussian_diffusion_vol()
            && model.idiosyncratic.iter().all(|y| {
                y.gaussian_diffusion_vol()
                    .is_some_and(|v| v.val() == 0.0 && !v.has_nonzero_derivative_lanes())
            })
        {
            return exchange((a[0] - a[1]).abs() * sigma * expiry.sqrt());
        }
        // A vanishing fourth cumulant alone can miss an active skew Hessian at nu=0 in VG.
        if diff_var.val() > 0.0
            && model
                .factors
                .iter()
                .all(|z| z.gaussian_diffusion_vol().is_some())
            && model
                .idiosyncratic
                .iter()
                .all(|y| y.gaussian_diffusion_vol().is_some())
        {
            return exchange(diff_var.sqrt());
        }
        if diff_var.val() <= 1e-24 {
            return exchange(T::zero());
        }

        // Convexity of the exponential-moment strip guarantees eps = (-0.5, -0.5) is interior.
        let mu = model.risk_neutral_drifts_unchecked();
        let half = T::from_f64(-0.5);
        let log_ratio = (w1s1 / w2s2).ln();
        let nodes = build_exchange_margrabe_nodes(model, mu, expiry, log_ratio.val());
        let mut integral = T::zero();
        for &(u_f, wt) in &nodes {
            let u = T::from_f64(u_f);
            let (er, ei) = model.char_exponent_fast(mu, u, -u, half, half, expiry);
            let phase = log_ratio * u_f + ei;
            integral += er.exp() * phase.cos() * wt;
        }
        let df_r = (-model.risk_free_rate * expiry).exp();
        let call = f1_disc - df_r * (w1s1 * w2s2).sqrt() * integral / PI;
        let raw_price = if option_type.is_call() {
            call
        } else {
            call - f1_disc + f2_disc
        };
        if !raw_price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite Levy Margrabe exchange price",
            ));
        }
        let lb = crate::intrinsic_value(f1_disc, f2_disc, option_type);
        let ub = if option_type.is_call() {
            f1_disc.val()
        } else {
            f2_disc.val()
        };
        let scale = f1_disc.val().max(f2_disc.val()).max(1.0);
        if raw_price.val() < lb.val() - 1e-8 * scale || raw_price.val() > ub + 1e-8 * scale {
            return Err(QlError::InvalidArgument(
                "Levy Margrabe quadrature violated exchange no-arbitrage bounds",
            ));
        }
        Ok(raw_price.max_val(lb))
    })
}

/// Closed-form Margrabe (1978) Black–Scholes exchange option price for $(w_1 S_1(T) - w_2 S_2(T))_+$.
#[allow(clippy::too_many_arguments)]
pub fn margrabe_black_scholes_price<T: Real>(
    spot1: T,
    spot2: T,
    weight1: T,
    weight2: T,
    sigma1: T,
    sigma2: T,
    rho: T,
    dividend_yield1: T,
    dividend_yield2: T,
    expiry: T,
    option_type: OptionType,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            spot1,
            spot2,
            weight1,
            weight2,
            sigma1,
            sigma2,
            rho,
            dividend_yield1,
            dividend_yield2,
            expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || spot1.val() <= 0.0
            || spot2.val() <= 0.0
            || weight1.val() <= 0.0
            || weight2.val() <= 0.0
            || sigma1.val() < 0.0
            || sigma2.val() < 0.0
            || rho.val().abs() > 1.0
            || expiry.val() < 0.0
        {
            return Err(QlError::InvalidArgument("invalid Margrabe inputs"));
        }
        let f1 = weight1 * spot1 * (-dividend_yield1 * expiry).exp();
        let f2 = weight2 * spot2 * (-dividend_yield2 * expiry).exp();
        let sd = gaussian_log_ratio_sd(sigma1 - sigma2, sigma1 * sigma2, rho, expiry);
        gaussian_exchange_price(f1, f2, f1 - f2, sd, option_type)
    })
}

/// Kirk (1995) lognormal spread-option approximation benchmark for $(w_1 S_1(T) - w_2 S_2(T) - K)_+$.
pub fn kirk_spread_approximation<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    rho: T,
    risk_free_rate: T,
    dividend_yield1: T,
    dividend_yield2: T,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        spec.validate(false)?;
        if [
            sigma1,
            sigma2,
            rho,
            risk_free_rate,
            dividend_yield1,
            dividend_yield2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || sigma1.val() < 0.0
            || sigma2.val() < 0.0
            || rho.val().abs() > 1.0
        {
            return Err(QlError::InvalidArgument(
                "invalid Kirk spread approximation parameters",
            ));
        }
        let f1 = spec.weight1 * spec.spot1 * (-dividend_yield1 * spec.expiry).exp();
        let f2 = spec.weight2 * spec.spot2 * (-dividend_yield2 * spec.expiry).exp();
        let k_disc = spec.strike * (-risk_free_rate * spec.expiry).exp();
        let f2_plus_k = f2 + k_disc;
        // Subtract the larger component first to retain both gaps even below one ulp of F2.
        let (difference, gap, effective_sigma2) = if k_disc.val() < f2.val() {
            let w = k_disc / f2_plus_k;
            (
                f1 - f2 - k_disc,
                sigma1 - sigma2 + sigma2 * w,
                sigma2 * (T::one() - w),
            )
        } else {
            let vol = sigma2 * (f2 / f2_plus_k);
            (f1 - k_disc - f2, sigma1 - vol, vol)
        };
        let sd = gaussian_log_ratio_sd(gap, sigma1 * effective_sigma2, rho, spec.expiry);
        gaussian_exchange_price(f1, f2_plus_k, difference, sd, spec.option_type)
    })
}

/// Overflow-free 1D conditional Black–Scholes spread price and exact analytical `dV/drho`
/// over precomputed quadrature nodes (preserves all AD lanes for `Dual`, `Dual2`, `TapeVar`).
fn bs_conditional_rho_eval<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    rho: T,
    rates: BsSpreadRates<T>,
    nodes: &[(f64, f64)],
) -> (T, T) {
    let sqrt_t = spec.expiry.sqrt();
    let s1 = sigma1 * sqrt_t;
    let s2 = sigma2 * sqrt_t;
    let beta = rho * s1;
    let s_cond = s1 * ((T::one() - rho) * (T::one() + rho)).sqrt();
    let moments = ConditionalBsMoments {
        sd2: s2,
        sd2_sq: s2 * s2,
        beta,
        sd_cond: s_cond,
    };
    let (price, df_r, sum_drho) =
        conditional_bs_spread_quad(spec, rates, moments, nodes, Some(&mut |w| w));
    let dv_drho = -df_r * (s1 * s2 / s_cond) * sum_drho;
    (price, dv_drho)
}

/// Overflow-free 1D conditional Black–Scholes spread price and exact analytical `dV/dsigma`
/// at symmetric volatility $\sigma_1 = \sigma_2 = \sigma$.
fn bs_conditional_vol_eval<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma: T,
    rho: T,
    rates: BsSpreadRates<T>,
    nodes: &[(f64, f64)],
) -> (T, T) {
    let sqrt_t = spec.expiry.sqrt();
    let s = sigma * sqrt_t;
    let beta = rho * s;
    let sqrt_1mr2 = ((T::one() - rho) * (T::one() + rho)).sqrt();
    let s_cond = s * sqrt_1mr2;
    let moments = ConditionalBsMoments {
        sd2: s,
        sd2_sq: s * s,
        beta,
        sd_cond: s_cond,
    };
    let (price, df_r, sum_dsig) = conditional_bs_spread_quad(
        spec,
        rates,
        moments,
        nodes,
        Some(&mut |w| T::one() - rho * w * 2.0 + w * w),
    );
    let dv_dsig = df_r * (sqrt_t / sqrt_1mr2) * sum_dsig;
    (price, dv_dsig)
}

/// Evaluate bivariate Black–Scholes spread price together with analytic first derivative
/// `dV/drho` in `T` (preserving exact mixed partials for `Dual2` IFT) and primal second
/// derivative `d2V/drho2` in `f64`. At $K = 0$, preserves exact 1st and 2nd right-derivatives
/// on active `spec.strike` AD lanes via exact closed-form Margrabe strike sensitivities.
fn bs_hurd_zhou_price_and_rho_jets<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    rho: T,
    rates: BsSpreadRates<T>,
    need_second: bool,
) -> Result<(T, T, f64), QlError> {
    if spec.strike.val() == 0.0 {
        let f1 = spec.weight1 * spec.spot1 * (-rates.div_yields[0] * spec.expiry).exp();
        let f2 = spec.weight2 * spec.spot2 * (-rates.div_yields[1] * spec.expiry).exp();
        let s1_sq = sigma1 * sigma1 * spec.expiry;
        let s2_sq = sigma2 * sigma2 * spec.expiry;
        let c = sigma1 * sigma2 * spec.expiry;
        let var = gaussian_log_ratio_variance(sigma1 - sigma2, sigma1 * sigma2, rho, spec.expiry);
        let s = var.sqrt();
        let ln_ratio = ln_ratio_near_one(f1, f2);
        let d1 = ln_ratio / s + s * 0.5;
        let d2 = d1 - s;
        let mut price =
            ql_vol::black76_undiscounted(f1, f2, s, T::one(), spec.option_type.is_call());
        let vega = f1 * d1.norm_pdf();
        let mut dv_drho = -vega * (c / s);
        let s_f = s.val();
        let c_f = c.val();
        let d2v_drho2 = vega.val() * (c_f * c_f) / (s_f * s_f * s_f) * (d1.val() * d2.val() - 1.0);
        if spec.strike.has_nonzero_derivative_lanes() {
            let df_r = (-rates.rate * spec.expiry).exp();
            let mu_w = ln_ratio - (s1_sq - s2_sq) * 0.5;
            let d0 = mu_w / s;
            let dv_dk = if spec.option_type.is_call() {
                -df_r * d0.norm_cdf()
            } else {
                df_r * (-d0).norm_cdf()
            };
            price += spec.strike * dv_dk;
            if need_second {
                let d0_f = d0.val();
                let df_r_f = df_r.val();
                let var_f = var.val();
                let s1_sq_f = s1_sq.val();
                let s2_sq_f = s2_sq.val();
                let rho_f = rho.val();
                let alpha = (s2_sq_f - rho_f * c_f) / var_f;
                let expo = -0.5 * d0_f * d0_f + 0.5 * s2_sq_f - alpha * mu_w.val()
                    + 0.5 * s1_sq_f * s2_sq_f * (1.0 - rho_f * rho_f) / var_f;
                let d2v_dk2_f = (df_r_f * df_r_f / (f2.val() * s_f * TAU.sqrt())) * expo.exp();
                price += spec.strike * spec.strike * (0.5 * d2v_dk2_f);
                let d2v_drho_dk_f = -df_r_f * d0_f.norm_pdf() * d0_f * c_f / var_f;
                dv_drho += spec.strike * d2v_drho_dk_f;
            }
        }
        return Ok((price, dv_drho, d2v_drho2));
    }

    let nodes = build_bs_spread_nodes(spec, rates, sigma1.val(), sigma2.val(), rho.val());
    let (price, dv_drho) = bs_conditional_rho_eval(spec, sigma1, sigma2, rho, rates, &nodes);
    let d2v_drho2 = if need_second {
        let lift = |x: T| ql_ad::Dual::<1>::from_value(x.val());
        let sp_d = spec.map_real(lift);
        let rates_d = rates.map_real(lift);
        let (_, dv_d) = bs_conditional_rho_eval(
            &sp_d,
            lift(sigma1),
            lift(sigma2),
            ql_ad::Dual::<1>::variable(rho.val(), 0),
            rates_d,
            &nodes,
        );
        dv_d.d[0]
    } else {
        0.0
    };
    Ok((price, dv_drho, d2v_drho2))
}

/// Evaluate bivariate Black–Scholes spread price at symmetric volatility $\sigma_1 = \sigma_2 = \sigma$
/// together with exact `dV/dsigma` in `T` and `d2V/dsigma2` in `f64`. At $K = 0$, preserves exact
/// 1st and 2nd right-derivatives on active `spec.strike` AD lanes.
fn bs_hurd_zhou_price_and_vol_jets<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma: T,
    rho: T,
    rates: BsSpreadRates<T>,
    need_second: bool,
) -> Result<(T, T, f64), QlError> {
    if spec.strike.val() == 0.0 {
        let f1 = spec.weight1 * spec.spot1 * (-rates.div_yields[0] * spec.expiry).exp();
        let f2 = spec.weight2 * spec.spot2 * (-rates.div_yields[1] * spec.expiry).exp();
        let c = ((T::one() - rho) * 2.0 * spec.expiry).sqrt();
        let s = sigma * c;
        let ln_ratio = ln_ratio_near_one(f1, f2);
        let d1 = ln_ratio / s + s * 0.5;
        let d2 = d1 - s;
        let mut price =
            ql_vol::black76_undiscounted(f1, f2, s, T::one(), spec.option_type.is_call());
        let vega = f1 * d1.norm_pdf();
        let mut dv_dsig = vega * c;
        let d2v_dsig2 = vega.val() * c.val() * c.val() * d1.val() * d2.val() / s.val();
        if spec.strike.has_nonzero_derivative_lanes() {
            let df_r = (-rates.rate * spec.expiry).exp();
            let d0 = ln_ratio / s;
            let dv_dk = if spec.option_type.is_call() {
                -df_r * d0.norm_cdf()
            } else {
                df_r * (-d0).norm_cdf()
            };
            price += spec.strike * dv_dk;
            if need_second {
                let sig2_t = sigma.val() * sigma.val() * spec.expiry.val();
                let rho_f = rho.val();
                let s_f = s.val();
                let d0_f = d0.val();
                let df_r_f = df_r.val();
                let expo =
                    -0.5 * d0_f * d0_f - 0.5 * ln_ratio.val() + 0.25 * (3.0 + rho_f) * sig2_t;
                let d2v_dk2_f = (df_r_f * df_r_f / (f2.val() * s_f * TAU.sqrt())) * expo.exp();
                price += spec.strike * spec.strike * (0.5 * d2v_dk2_f);
                let d2v_dsig_dk_f = df_r_f * d0_f.norm_pdf() * d0_f / sigma.val();
                dv_dsig += spec.strike * d2v_dsig_dk_f;
            }
        }
        return Ok((price, dv_dsig, d2v_dsig2));
    }

    let nodes = build_bs_spread_nodes(spec, rates, sigma.val(), sigma.val(), rho.val());
    let (price, dv_dsig) = bs_conditional_vol_eval(spec, sigma, rho, rates, &nodes);
    let d2v_dsig2 = if need_second {
        let lift = |x: T| ql_ad::Dual::<1>::from_value(x.val());
        let sp_d = spec.map_real(lift);
        let rates_d = rates.map_real(lift);
        let (_, dv_d) = bs_conditional_vol_eval(
            &sp_d,
            ql_ad::Dual::<1>::variable(sigma.val(), 0),
            lift(rho),
            rates_d,
            &nodes,
        );
        dv_d.d[0]
    } else {
        0.0
    };
    Ok((price, dv_dsig, d2v_dsig2))
}

/// Safeguarded Newton–bisection solver on a monotone bracket `(lo, hi)` where `eval(x)` returns
/// `(residual, slope)`. `increasing` indicates whether `residual` is strictly increasing in `x`.
fn safeguarded_newton_1d(
    mut lo: f64,
    mut hi: f64,
    mut x: f64,
    tol: f64,
    increasing: bool,
    eval: impl Fn(f64) -> Result<(f64, f64), QlError>,
    err_msg: &'static str,
) -> Result<f64, QlError> {
    for _ in 0..64 {
        let (res, slope) = eval(x)?;
        if res.abs() <= tol || (hi - lo) <= 1e-13 * (1.0 + x.abs()) {
            return Ok(x);
        }
        let go_right = if increasing { res < 0.0 } else { res > 0.0 };
        if go_right {
            lo = x;
        } else {
            hi = x;
        }
        let slope_ok = slope.is_finite()
            && if increasing {
                slope > 1e-16
            } else {
                slope < -1e-16
            };
        let cand = if slope_ok {
            x - res / slope
        } else {
            0.5 * (lo + hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }
    Err(QlError::InvalidArgument(err_msg))
}

/// 1D IFT implied correlation inversion for a bivariate Black–Scholes spread ($K > 0$)
/// or exchange ($K = 0$, Margrabe) option. Solves for the unique $\rho^* \in (-1, 1)$ in primal
/// `f64` via safeguarded Newton–bisection and lifts exact `Dual`/`Dual2`/`TapeVar` sensitivities
/// via [`ql_ad::try_ift_lift_1d`] inside [`ql_ad::TapeScope::rollback_on_err`].
#[allow(clippy::too_many_arguments)]
pub fn try_implied_correlation_spread<T: Real>(
    target_price: T,
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    risk_free_rate: T,
    dividend_yield1: T,
    dividend_yield2: T,
    config: &HurdZhouQuadConfig,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        spec.validate(false)?;
        if [
            target_price,
            sigma1,
            sigma2,
            risk_free_rate,
            dividend_yield1,
            dividend_yield2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || sigma1.val() <= 0.0
            || sigma2.val() <= 0.0
            || spec.expiry.val() <= 0.0
            || target_price.val() <= 0.0
        {
            return Err(QlError::InvalidArgument(
                "invalid inputs for implied spread correlation",
            ));
        }

        let spec_f = spec.map_real(|x| x.val());
        let rates = BsSpreadRates {
            rate: risk_free_rate,
            div_yields: [dividend_yield1, dividend_yield2],
        };
        let rates_f = rates.map_real(|x| x.val());
        let (s1_f, s2_f) = (sigma1.val(), sigma2.val());
        let target_f = target_price.val();

        let eval_f = |rho: f64| -> Result<(f64, f64), QlError> {
            let (p, dp, _) =
                bs_hurd_zhou_price_and_rho_jets(&spec_f, s1_f, s2_f, rho, rates_f, false)?;
            Ok((p - target_f, dp))
        };

        // Price is strictly decreasing in rho: f(lo) > 0 > f(hi).
        let (lo, hi) = (-0.999, 0.999);
        if eval_f(lo)?.0 <= 0.0 || eval_f(hi)?.0 >= 0.0 {
            return Err(QlError::InvalidArgument(
                "target spread price outside implied correlation bracket (-0.999, 0.999)",
            ));
        }
        let tol = 1e-12 * target_f.abs().max(1e-12);
        let rho = safeguarded_newton_1d(
            lo,
            hi,
            0.0,
            tol,
            false,
            eval_f,
            "implied spread correlation solver did not converge",
        )?;

        let (price_t, dv_drho_t, d2v_drho2_f) =
            bs_hurd_zhou_price_and_rho_jets(spec, sigma1, sigma2, T::from_f64(rho), rates, true)?;
        let residual_t = price_t - target_price;
        ql_ad::try_ift_lift_1d(rho, |_| residual_t, dv_drho_t, d2v_drho2_f)
            .map_err(|_| QlError::InvalidArgument("singular or non-finite IFT correlation lift"))
    })
}

/// 1D IFT implied spread-volatility inversion solving for symmetric bivariate Black–Scholes
/// volatility $\sigma^* > 0$ ($\sigma_1 = \sigma_2 = \sigma^*$) at fixed $\rho \in (-1, 1)$.
pub fn try_implied_spread_vol<T: Real>(
    target_price: T,
    spec: &SpreadOptionSpec<T>,
    rho: T,
    risk_free_rate: T,
    dividend_yield1: T,
    dividend_yield2: T,
    config: &HurdZhouQuadConfig,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        spec.validate(false)?;
        if [
            target_price,
            rho,
            risk_free_rate,
            dividend_yield1,
            dividend_yield2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || rho.val() <= -1.0
            || rho.val() >= 1.0
            || spec.expiry.val() <= 0.0
            || target_price.val() <= 0.0
        {
            return Err(QlError::InvalidArgument(
                "invalid inputs for implied spread volatility",
            ));
        }

        let spec_f = spec.map_real(|x| x.val());
        let rates = BsSpreadRates {
            rate: risk_free_rate,
            div_yields: [dividend_yield1, dividend_yield2],
        };
        let rates_f = rates.map_real(|x| x.val());
        let rho_f = rho.val();
        let target_f = target_price.val();

        let eval_f = |sig: f64| -> Result<(f64, f64), QlError> {
            let (p, dp, _) = bs_hurd_zhou_price_and_vol_jets(&spec_f, sig, rho_f, rates_f, false)?;
            Ok((p - target_f, dp))
        };

        // Price is strictly increasing in sigma: f(lo) < 0 < f(hi).
        let lo = 1e-3;
        let mut hi = 0.5;
        if eval_f(lo)?.0 >= 0.0 {
            return Err(QlError::InvalidArgument(
                "target spread price below minimum implied volatility bracket",
            ));
        }
        while eval_f(hi)?.0 <= 0.0 {
            hi *= 2.0;
            if hi > 5.0 {
                return Err(QlError::InvalidArgument(
                    "target spread price exceeds maximum implied volatility bracket",
                ));
            }
        }
        let tol = 1e-12 * target_f.abs().max(1e-12);
        let sigma = safeguarded_newton_1d(
            lo,
            hi,
            0.25_f64.clamp(lo + 1e-4, hi - 1e-4),
            tol,
            true,
            eval_f,
            "implied spread volatility solver did not converge",
        )?;

        let (price_t, dv_dsig_t, d2v_dsig2_f) =
            bs_hurd_zhou_price_and_vol_jets(spec, T::from_f64(sigma), rho, rates, true)?;
        let residual_t = price_t - target_price;
        ql_ad::try_ift_lift_1d(sigma, |_| residual_t, dv_dsig_t, d2v_dsig2_f)
            .map_err(|_| QlError::InvalidArgument("singular or non-finite IFT volatility lift"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::{Dual2, TapeScope, TapeVar};

    #[test]
    fn single_factor_gaussian_all_strike_signs_and_tangency_exact() {
        let r = 0.03;
        let q = [0.01, 0.02];
        let rates = BsSpreadRates {
            rate: r,
            div_yields: q,
        };
        let t = 1.0;

        // K = 0 matches Margrabe across comonotonic (s1 < s2, s1 > s2, s1 == s2) and anti-comonotonic.
        for &(sig1, sig2, rho) in &[
            (0.20, 0.30, 1.0),
            (0.30, 0.20, 1.0),
            (0.25, 0.25, 1.0),
            (0.20, 0.30, -1.0),
        ] {
            let s11 = sig1 * sig1 * t;
            let s22 = sig2 * sig2 * t;
            let s12 = rho * sig1 * sig2 * t;
            for kind in [OptionType::Call, OptionType::Put] {
                let spec = SpreadOptionSpec {
                    spot1: 100.0,
                    spot2: 95.0,
                    weight1: 1.0,
                    weight2: 1.0,
                    strike: 0.0,
                    expiry: t,
                    option_type: kind,
                };
                let got = gaussian_conditional_spread_price(&spec, s11, s12, s22, rates).unwrap();
                let exact = margrabe_black_scholes_price(
                    100.0, 95.0, 1.0, 1.0, sig1, sig2, rho, q[0], q[1], t, kind,
                )
                .unwrap();
                assert!(
                    (got - exact).abs() < 1e-13,
                    "K=0 mismatch (sig1={sig1}, sig2={sig2}, rho={rho}, {kind:?}): got={got}, exact={exact}"
                );
            }
        }

        // Negative strike K < 0 matches leg-swapped positive-strike spread option via exact identity:
        // Call(S1, S2, -|K|) = Put(S2, S1, |K|), Put(S1, S2, -|K|) = Call(S2, S1, |K|).
        for &(sig1, sig2, rho, k_neg) in &[
            (0.20, 0.30, 1.0, -5.0),
            (0.30, 0.20, 1.0, -5.0),
            (0.30, 0.20, 1.0, -17.0),
            (0.30, 0.20, 1.0, -30.0),
            (0.25, 0.25, 1.0, -5.0),
            (0.20, 0.30, -1.0, -5.0),
        ] {
            let s11 = sig1 * sig1 * t;
            let s22 = sig2 * sig2 * t;
            let s12 = rho * sig1 * sig2 * t;
            let swapped_rates = BsSpreadRates {
                rate: r,
                div_yields: [q[1], q[0]],
            };
            for (kind, swapped_kind) in [
                (OptionType::Call, OptionType::Put),
                (OptionType::Put, OptionType::Call),
            ] {
                let spec = SpreadOptionSpec {
                    spot1: 100.0,
                    spot2: 95.0,
                    weight1: 1.0,
                    weight2: 1.0,
                    strike: k_neg,
                    expiry: t,
                    option_type: kind,
                };
                let swapped_spec = SpreadOptionSpec {
                    spot1: 95.0,
                    spot2: 100.0,
                    weight1: 1.0,
                    weight2: 1.0,
                    strike: -k_neg,
                    expiry: t,
                    option_type: swapped_kind,
                };
                let got = gaussian_conditional_spread_price(&spec, s11, s12, s22, rates).unwrap();
                let swapped =
                    gaussian_conditional_spread_price(&swapped_spec, s22, s12, s11, swapped_rates)
                        .unwrap();
                assert!(
                    (got - swapped).abs() < 1e-12,
                    "K<0 symmetry failed (sig1={sig1}, sig2={sig2}, rho={rho}, K={k_neg}, {kind:?}): got={got}, swapped={swapped}"
                );
            }
        }

        // Near-tangency GL16 band Dual2 check (0 < s1 < s2, K just below g_max):
        // F1 = 102.020134, F2 = 95.954766, g_max + K ~ 17.6119; K = 17.4 gives tiny r_max < 0.01.
        let k_near = 17.4;
        let eval_f = |k_val: f64| -> f64 {
            let sp = SpreadOptionSpec {
                spot1: 100.0,
                spot2: 95.0,
                weight1: 1.0,
                weight2: 1.0,
                strike: k_val,
                expiry: t,
                option_type: OptionType::Call,
            };
            gaussian_conditional_spread_price(&sp, 0.04, 0.06, 0.09, rates).unwrap()
        };
        let sp_d2 = SpreadOptionSpec {
            spot1: Dual2::<1>::from_value(100.0),
            spot2: Dual2::<1>::from_value(95.0),
            weight1: Dual2::<1>::from_value(1.0),
            weight2: Dual2::<1>::from_value(1.0),
            strike: Dual2::<1>::variable(k_near, 0),
            expiry: Dual2::<1>::from_value(t),
            option_type: OptionType::Call,
        };
        let rates_d2 = rates.map_real(Dual2::<1>::from_value);
        let p_d2 = gaussian_conditional_spread_price(
            &sp_d2,
            Dual2::from_value(0.04),
            Dual2::from_value(0.06),
            Dual2::from_value(0.09),
            rates_d2,
        )
        .unwrap();
        let h = 1e-4;
        let fd1 = (eval_f(k_near + h) - eval_f(k_near - h)) / (2.0 * h);
        let fd2 = (eval_f(k_near + h) - 2.0 * p_d2.val + eval_f(k_near - h)) / (h * h);
        assert!(p_d2.val > 0.0);
        assert!((p_d2.d1[0] - fd1).abs() < 1e-7 * (1.0 + fd1.abs()));
        assert!((p_d2.d2[0][0] - fd2).abs() < 1e-4 * (1.0 + fd2.abs()));

        // TapeScope rollback hygiene on non-finite lane inside gaussian_conditional_spread_price.
        let guard = TapeScope::guard_with_capacity(65_536);
        let s1_t = TapeScope::with_active(|tp| tp.input(100.0));
        let snap = TapeScope::with_active(|tp| tp.len());
        let bad_spec = SpreadOptionSpec {
            spot1: s1_t,
            spot2: TapeVar::from_f64(95.0),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: TapeVar::from_f64(f64::NAN),
            expiry: TapeVar::from_f64(t),
            option_type: OptionType::Call,
        };
        let rates_t = rates.map_real(TapeVar::from_f64);
        assert!(
            gaussian_conditional_spread_price(
                &bad_spec,
                TapeVar::from_f64(0.04),
                TapeVar::from_f64(0.06),
                TapeVar::from_f64(0.09),
                rates_t,
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|tp| tp.len()), snap);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}
