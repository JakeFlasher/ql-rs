//! Shared Cheyette curve adapters, numerical functions and displaced-Heston pricing.

use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::{ou_moments::log_ratio as real_log1p_over_x, quadrature::gauss_legendre};

pub(crate) mod grid;
pub(crate) mod projection;

pub(crate) type Jet1<T> = ql_ad::Jet1<T>;

// Endpoint weight making E[(1-gamma) V_t + gamma V_next]
// equal to the exact conditional mean variance over one CIR step.
#[inline]
pub(crate) fn cir_exp_mean_gamma2<T: Real>(u: T) -> T {
    if u.val().abs() < 1e-3 {
        let u2 = u * u;
        T::from_f64(0.5)
            + u * (T::from_f64(1.0 / 12.0) - u2 * (T::from_f64(1.0 / 720.0) - u2 / 30_240.0))
    } else {
        (T::one() - real_decay_ratio(u)) / (-(-u).exp_m1())
    }
}

// The curve ratio and the affine state factor can require opposite
// exponents even when the reconstructed bond is a regular discount.
pub(crate) fn affine_bond_value<T: Real>(p_t: T, p_u: T, exponent: T) -> T {
    if exponent.val().abs() < 700. && (p_u.val() / p_t.val()).is_normal() {
        (p_u / p_t) * exponent.exp()
    } else {
        (ql_math::scaled_math::log_ratio(p_u, p_t) + exponent).exp()
    }
}

pub(crate) fn affine_bond<T: Real>(p_t: T, p_u: T, exponent: T) -> Option<T> {
    let value = affine_bond_value(p_t, p_u, exponent);
    (value.all_lanes_finite() && value.val() > 0.).then_some(value)
}

// ---------------------------------------------------------------------------
// Internal complex & smooth special-function helpers over generic `T: Real`
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Cplx<T: Real> {
    pub(crate) re: T,
    pub(crate) im: T,
}

impl<T: Real> Cplx<T> {
    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline]
    pub(crate) fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline]
    pub(crate) fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }

    #[inline]
    pub(crate) fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub(crate) fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub(crate) fn scale_f64(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub(crate) fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(crate) fn primal_norm_sq(self) -> f64 {
        let r = self.re.val();
        let i = self.im.val();
        r * r + i * i
    }

    #[inline]
    pub(crate) fn div(self, rhs: Self) -> Self {
        let den = rhs.norm_sq();
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / den,
            im: (self.im * rhs.re - self.re * rhs.im) / den,
        }
    }

    #[inline]
    pub(crate) fn exp(self) -> Self {
        let r = self.re.exp();
        Self {
            re: r * self.im.cos(),
            im: r * self.im.sin(),
        }
    }

    /// Evaluates `exp(self) - 1` without cancellation near `0`.
    #[inline]
    pub(crate) fn expm1(self) -> Self {
        if self.primal_norm_sq() <= 0.04 {
            let mut p = Self::one();
            for k in (2..=18).rev() {
                p = Self::one().add(self.mul(p).scale_f64(1.0 / k as f64));
            }
            self.mul(p)
        } else {
            self.exp().sub(Self::one())
        }
    }

    /// Principal square root on `C \ (-inf, 0]` (`re > 0` or `im != 0`), smooth across `im = 0`.
    #[inline]
    pub(crate) fn sqrt_cut_plane(self) -> Self {
        self.sqrt_right_half()
    }

    /// Principal square root with `Re >= 0` across `C \ {0}`, avoiding cancellation for `Re < 0`.
    #[inline]
    pub(crate) fn sqrt_right_half(self) -> Self {
        let r = self.norm_sq().sqrt();
        if self.re.val() >= 0.0 {
            let w_re = ((r + self.re) * 0.5).sqrt();
            let w_im = if w_re.val() == 0.0 && self.im.val() == 0.0 {
                T::zero()
            } else {
                self.im / (w_re * 2.0)
            };
            Self { re: w_re, im: w_im }
        } else {
            let sgn = if self.im.val() >= 0.0 { 1.0 } else { -1.0 };
            let w_im = ((r - self.re) * 0.5).sqrt() * sgn;
            let w_re = if w_im.val() == 0.0 && self.im.val() == 0.0 {
                T::zero()
            } else {
                self.im / (w_im * 2.0)
            };
            Self { re: w_re, im: w_im }
        }
    }

    /// Principal logarithm on `C \ (-inf, 0]` via half-angle `atan`.
    #[inline]
    pub(crate) fn ln_cut_plane(self) -> Self {
        let r2 = self.norm_sq();
        let r = r2.sqrt();
        let arg = (self.im / (r + self.re)).atan() * 2.0;
        Self {
            re: r2.ln() * 0.5,
            im: arg,
        }
    }
}

/// Evaluates `(1 - exp(-z)) / z` on `C` with an 18-term Maclaurin series near `z = 0`.
#[inline]
pub(crate) fn cplx_decay_ratio<T: Real>(z: Cplx<T>) -> Cplx<T> {
    if z.primal_norm_sq() <= 0.04 {
        let mut p = Cplx::one();
        for k in (2..=18).rev() {
            p = Cplx::one().sub(z.mul(p).scale_f64(1.0 / k as f64));
        }
        p
    } else {
        Cplx::one().sub(Cplx::new(-z.re, -z.im).exp()).div(z)
    }
}

/// Evaluates `ln(1 + w) / w` on `C \ (-inf, -1]` with a 16-term Maclaurin series near `w = 0`.
#[inline]
pub(crate) fn cplx_log1p_over_x<T: Real>(w: Cplx<T>) -> Cplx<T> {
    if w.primal_norm_sq() <= 1e-4 {
        let mut p = Cplx::from_real(T::from_f64(-1.0 / 16.0));
        for k in (1..16).rev() {
            let c = if k % 2 == 0 {
                -1.0 / k as f64
            } else {
                1.0 / k as f64
            };
            p = w.mul(p).add(Cplx::from_real(T::from_f64(c)));
        }
        p
    } else {
        Cplx::one().add(w).ln_cut_plane().div(w)
    }
}

// Near the support boundary the product can round to -1 while the
// displaced strike is still strictly positive.
fn displaced_log_strike<T: Real>(dk: T, alpha: T, kf: T) -> T {
    if kf.val() < 0.5 {
        kf.ln() / alpha
    } else {
        let x = alpha * dk;
        if x.val().abs() > 0.01 {
            x.ln_1p() / alpha
        } else {
            dk * real_log1p_over_x(x)
        }
    }
}

// Keep model units and both cash multipliers until the last product.
// The width normalization is fixed at the primal point.
#[derive(Clone, Copy)]
pub(crate) struct CashScale<T> {
    factors: [T; 2],
    units: ScaledJetCoeff,
}

impl<T> From<[T; 2]> for CashScale<T> {
    fn from(factors: [T; 2]) -> Self {
        Self {
            factors,
            units: ScaledJetCoeff::from_f64(1.),
        }
    }
}

impl<T: Real> CashScale<T> {
    pub(crate) fn in_units(mut self, units: f64) -> Self {
        self.units = self.units * units;
        self
    }

    pub(crate) fn apply(self, unit: T) -> T {
        let [a, b] = self.factors;
        let scale = a.val() * b.val();
        if self.units == ScaledJetCoeff::from_f64(1.)
            && scale.is_normal()
            && !a.has_nonzero_derivative_lanes()
            && !b.has_nonzero_derivative_lanes()
        {
            unit * scale
        } else {
            T::sum_products(&[(self.units, [unit, a, b])])
        }
    }

    fn exponential(self, unit: T, exponent: T) -> T {
        let [a, b] = self.factors;
        let scale = self.units * ScaledJetCoeff::from_log_product(1., exponent.val());
        if scale.is_zero() {
            return T::zero();
        }
        let change = (exponent - exponent.val()).exp();
        T::sum_products(&[(scale, [unit, change, a, b])])
    }
}

/// Cash premium for dS = sigma (1 + alpha (S-S0)) dW, including negative
/// skew and the smooth Bachelier limit. `sig_tot` is the total normal width.
pub(crate) fn displaced_black_option<T: Real>(
    s0: T,
    strike: T,
    sig_tot: T,
    alpha: T,
    is_payer: bool,
    cash: impl Into<CashScale<T>>,
) -> T {
    let dk = strike - s0;
    let kf = alpha.mul_add(dk, T::one());
    let sign = if is_payer { 1. } else { -1. };
    let cash = cash.into();
    if sig_tot.val() <= 0. || kf.val() <= 0. {
        return cash.apply((-dk * sign).max_val(T::zero()));
    }
    let d_mid = -displaced_log_strike(dk, alpha, kf) / sig_tot;
    let half = alpha * sig_tot * 0.5;
    let x = -(d_mid + half) * sign;
    let y = -(d_mid - half) * sign;
    let itm_tail = x.val() <= -8. && y.val() <= -8.;
    if itm_tail || (x.val() >= 8. && y.val() >= 8.) {
        // phi(x) = kf phi(y). Scale the smaller side before its density
        // can underflow. Its vega survives even when PV rounds to intrinsic.
        let (x, y) = if itm_tail { (-x, -y) } else { (x, y) };
        let slope = ql_math::normal_mills_tail_slope(x, y);
        let time_value =
            cash.exponential(sig_tot * slope / std::f64::consts::TAU.sqrt(), -x * x * 0.5);
        return if itm_tail {
            cash.apply(-dk * sign) + time_value
        } else {
            time_value
        };
    }
    if half.val().abs() > 0.025 {
        // Keep the small strike leg intact near the displaced boundary.
        return cash.apply((-kf).mul_add((-y).norm_cdf(), (-x).norm_cdf()) * sign / alpha);
    }

    // Integrate the CDF difference divided by alpha through alpha = 0.
    let gl = gauss_legendre(8);
    let mut integral = T::zero();
    for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
        integral += (d_mid + half * node).norm_pdf() * (weight * 0.5);
    }
    cash.apply(sig_tot * integral - dk * sign * (-y).norm_cdf())
}

pub(crate) use ql_math::ou_moments::{
    decay_moment2 as real_decay_moment2, decay_ratio as real_decay_ratio,
};

/// Evaluates `G(t, T) = (1 - exp(-kappa * (T - t))) / kappa` with smooth Taylor expansion at `kappa -> 0`.
#[inline]
pub(crate) fn cheyette_g<T: Real>(kappa: T, tau: f64) -> T {
    if tau <= 0.0 {
        return T::zero();
    }
    real_decay_ratio(kappa * tau) * tau
}

/// Detach the caller’s curve for the primal calibration trials.
pub(crate) struct PrimalCurveRef<'a, C: YieldTermStructure<T> + ?Sized, T: Real> {
    pub(crate) curve: &'a C,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<S: Real, T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<S>
    for PrimalCurveRef<'_, C, T>
{
    fn reference_date(&self) -> ql_time::Date {
        self.curve.reference_date()
    }
    fn discount_factor(&self, t: f64) -> S {
        S::from_f64(TapeScope::probe(|| self.curve.discount_factor(t).val()))
    }
    fn zero_rate(&self, t: f64) -> S {
        S::from_f64(TapeScope::probe(|| self.curve.zero_rate(t).val()))
    }
    fn instantaneous_forward(&self, t: f64) -> S {
        S::from_f64(TapeScope::probe(|| {
            self.curve.instantaneous_forward(t).val()
        }))
    }
}

/// Curve adapter lifting a `<T: Real>` yield curve into constant `Jet1<T>` discount factors
/// while keeping all outer `<T: Real>` derivative lanes live.
pub(crate) struct JetCurve<'a, T: Real, C: YieldTermStructure<T> + ?Sized> {
    pub(crate) inner: &'a C,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<Jet1<T>>
    for JetCurve<'_, T, C>
{
    fn reference_date(&self) -> ql_time::Date {
        self.inner.reference_date()
    }
    fn discount_factor(&self, t: f64) -> Jet1<T> {
        Jet1::constant(self.inner.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> Jet1<T> {
        Jet1::constant(self.inner.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> Jet1<T> {
        Jet1::constant(self.inner.instantaneous_forward(t))
    }
}

/// Piecewise-constant projected displaced-Heston segment over `(t_start, t_end]`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ProjectedSegment<T: Real> {
    pub(crate) dt: f64,
    pub(crate) sigma_s: T,
    pub(crate) rho_sv: T,
    pub(crate) tilde_theta_v: T,
}

/// Displaced-Heston dynamics shared by projected swaps, CMS spreads and FMM rates.
pub(crate) struct ProjectedHeston<'a, T: Real> {
    pub(crate) theta_v: T,
    pub(crate) epsilon_v: T,
    pub(crate) v0: T,
    pub(crate) segments: &'a [ProjectedSegment<T>],
}

/// Evaluates the exact piecewise-analytic complex Heston Riccati exponent
/// `E(u; eta) = C(0) + D(0) * V_0` along either the mid-strip Lewis contour (`eta = None`,
/// i.e. `w = 0.5 * alpha + i * u`) or a shifted deep-wing contour (`eta = Some(eta_shift)`).
fn eval_piecewise_riccati_exponent<T: Real>(
    model: &ProjectedHeston<'_, T>,
    alpha: T,
    eta_opt: Option<f64>,
    u: f64,
) -> Result<Cplx<T>, &'static str> {
    let eps = model.epsilon_v;
    let eps2 = eps * eps;
    let (eta_re, w_prod, mid_strip) = if let Some(eta) = eta_opt {
        let e_t = T::from_f64(eta);
        let u_t = T::from_f64(u);
        (
            e_t,
            Cplx::new(e_t, u_t).mul(Cplx::new(e_t - alpha, u_t)),
            false,
        )
    } else {
        (
            alpha * 0.5,
            Cplx::from_real(-(alpha * alpha * 0.25 + u * u)),
            true,
        )
    };

    let mut c_acc = Cplx::<T>::zero();
    let mut d_cur = Cplx::<T>::zero();

    for seg in model.segments.iter().rev() {
        let dt = seg.dt;
        let sig = seg.sigma_s;
        let rho_eps_sig = seg.rho_sv * eps * sig;
        let beta = Cplx::new(seg.tilde_theta_v - rho_eps_sig * eta_re, -rho_eps_sig * u);
        let gamma = w_prod.scale(sig * sig * 0.5);
        let (d_next, int_d) = step_riccati_segment(d_cur, beta, gamma, eps2, dt, mid_strip)?;
        c_acc = c_acc.add(int_d.scale(model.theta_v));
        d_cur = d_next;
    }

    Ok(c_acc.add(d_cur.scale(model.v0)))
}

/// Exact branch-cut-free Riccati step over length `dt` for
/// $D'(\tau) = \gamma - \beta D + \frac{1}{2}\varepsilon_v^2 D^2$, returning
/// $(D(\Delta t), \int_0^{\Delta t} D(\tau)\,d\tau)$ smoothly across both
/// $\varepsilon_v \to 0^+$ and $\mathrm{disc} = \beta^2 - 2\varepsilon_v^2\gamma \to 0$.
pub(crate) fn step_riccati_segment<T: Real>(
    d_cur: Cplx<T>,
    beta: Cplx<T>,
    gamma: Cplx<T>,
    eps2: T,
    dt: f64,
    mid_strip: bool,
) -> Result<(Cplx<T>, Cplx<T>), &'static str> {
    if dt <= 0.0 {
        return Ok((d_cur, Cplx::zero()));
    }
    let c = eps2 * 0.5;
    let c_val = c.val();
    let disc = beta.mul(beta).sub(gamma.scale(eps2 * 2.0));
    let d_norm = disc.primal_norm_sq().sqrt().sqrt();
    let b_norm = beta.primal_norm_sq().sqrt();
    let c_d_norm = c_val * d_cur.primal_norm_sq().sqrt();
    let rate = d_norm.max(b_norm).max(c_d_norm);

    // Tier 1: Analytic 18-term ODE Taylor series when `rate * dt <= 0.16`
    // (sqrt-free and 1/eps^2-free; exact across disc = 0, beta = 0, and eps_v = 0).
    if rate * dt <= 0.16 {
        let mut coeffs = [Cplx::zero(); 18];
        coeffs[0] = d_cur;
        let mut sum_d = d_cur;
        let mut sum_int = d_cur.scale_f64(dt);
        let mut h_pow = dt;
        for n in 0..17 {
            let mut sq = Cplx::zero();
            for j in 0..=n {
                sq = sq.add(coeffs[j].mul(coeffs[n - j]));
            }
            let rhs = if n == 0 {
                gamma.sub(beta.mul(coeffs[0])).add(sq.scale(c))
            } else {
                sq.scale(c).sub(beta.mul(coeffs[n]))
            };
            let cn1 = rhs.scale_f64(1.0 / ((n + 1) as f64));
            coeffs[n + 1] = cn1;
            sum_d = sum_d.add(cn1.scale_f64(h_pow));
            h_pow *= dt;
            sum_int = sum_int.add(cn1.scale_f64(h_pow / ((n + 2) as f64)));
        }
        return Ok((sum_d, sum_int));
    }

    // Tier 2: Analytic 8-term even cosh/sinhc series in z = disc * dt^2 / 4 when
    // `d_norm * dt <= 0.08` (avoids conical sqrt(0) singularity in Dual/Dual2/TapeVar).
    if d_norm * dt <= 0.08 {
        const COSH_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 2.0,
            1.0 / 24.0,
            1.0 / 720.0,
            1.0 / 40_320.0,
            1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
            1.0 / 87_178_291_200.0,
        ];
        const SINHC_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 6.0,
            1.0 / 120.0,
            1.0 / 5_040.0,
            1.0 / 362_880.0,
            1.0 / 39_916_800.0,
            1.0 / 6_227_020_800.0,
            1.0 / 1_307_674_368_000.0,
        ];
        if c_val <= 1e-24 {
            return Err("degenerate Riccati step with vanishing epsilon_v");
        }
        let z = disc.scale_f64(0.25 * dt * dt);
        let mut c0 = Cplx::zero();
        for &ck in COSH_COEFFS.iter().rev() {
            c0 = c0.mul(z);
            c0.re += T::from_f64(ck);
        }
        let mut sh0 = Cplx::zero();
        for &sk in SINHC_COEFFS.iter().rev() {
            sh0 = sh0.mul(z);
            sh0.re += T::from_f64(sk);
        }
        let s = sh0.scale_f64(dt);
        let half_b_s = beta.scale_f64(0.5).mul(s);
        let p_even = c0.sub(half_b_s).mul(d_cur).add(gamma.mul(s));
        let q_even = c0.add(half_b_s).sub(s.mul(d_cur).scale(c));
        let q_abs = q_even.primal_norm_sq().sqrt();
        if !q_abs.is_finite() || (q_abs + q_even.re.val()) <= 1e-14 {
            return Err("singular Riccati denominator in SV-Cheyette characteristic function");
        }
        let d_next = p_even.div(q_even);
        let int_d = beta
            .scale_f64(0.5 * dt)
            .sub(q_even.ln_cut_plane())
            .scale(T::one() / c);
        return Ok((d_next, int_d));
    }

    // Tier 3: Standard AMS branch (d_norm * dt > 0.08 => disc bounded away from 0).
    let d_root = disc.sqrt_right_half();
    let d_dt = d_root.scale_f64(dt);
    let exp_neg_d = Cplx::new(-d_dt.re, -d_dt.im).exp();
    let s_d = cplx_decay_ratio(d_dt).scale_f64(dt);

    // Compute fixed point r_- = (beta - d) / eps^2 = 2 * gamma / (beta + d)
    // without cancellation in either half-plane and smoothly as eps -> 0.
    let beta_plus_d = beta.add(d_root);
    let beta_minus_d = beta.sub(d_root);
    let use_plus =
        beta_plus_d.primal_norm_sq() >= beta_minus_d.primal_norm_sq() || eps2.val() <= 1e-16;
    let r_minus = if use_plus {
        gamma.scale_f64(2.0).div(beta_plus_d)
    } else {
        beta_minus_d.scale(T::one() / eps2)
    };

    let eta_r = r_minus.sub(d_cur).scale_f64(0.5);
    let w = eta_r.mul(s_d).scale(eps2);
    let denom = Cplx::one().add(w);
    if denom.primal_norm_sq() <= if mid_strip { 1e-28 } else { 1e-24 } {
        return Err("singular Riccati denominator in SV-Cheyette characteristic function");
    }

    let c_tilde = gamma.sub(r_minus.mul(d_cur).scale(c));
    let num_d = d_cur.mul(exp_neg_d).add(c_tilde.mul(s_d));
    let d_next = num_d.div(denom);

    let log_term = eta_r.mul(s_d).scale_f64(2.0).mul(cplx_log1p_over_x(w));
    let int_d = r_minus.scale_f64(dt).sub(log_term);
    Ok((d_next, int_d))
}

/// Builds prefix-nested geometric panels `[0, u0], [u0, 2*u0], ...` up to `u_max` with a
/// detached power-of-2 quantized phase step limit `max_du` capped at 512 total sub-panels.
fn integrate_frequency_panels<const ORDER: usize>(
    u0: f64,
    u_max: f64,
    max_ell_abs: f64,
    mut add: impl FnMut(f64, f64) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let max_ell_q = if max_ell_abs > 1e-12 {
        2.0_f64.powi(max_ell_abs.log2().ceil() as i32)
    } else {
        0.0
    };
    let mut max_du = if max_ell_q > 0.0 {
        (6.0 * std::f64::consts::PI) / max_ell_q
    } else {
        f64::INFINITY
    };
    let mut panels: Vec<(f64, f64)> = Vec::with_capacity(20);
    panels.push((0.0, u0));
    let mut u_lo = u0;
    while u_lo < u_max - 1e-12 * u0 {
        let u_hi = (u_lo * 2.0).min(u_max);
        panels.push((u_lo, u_hi));
        u_lo = u_hi;
    }
    const MAX_SUB_PANELS: usize = 512;
    let total_sub: usize = panels
        .iter()
        .map(|&(a, b)| {
            if max_du.is_finite() {
                ((b - a) / max_du).ceil().max(1.0) as usize
            } else {
                1
            }
        })
        .fold(0, usize::saturating_add);
    if total_sub > MAX_SUB_PANELS {
        let budget = MAX_SUB_PANELS.saturating_sub(panels.len()).max(1) as f64;
        max_du = (u_max / budget).max(max_du);
    }
    let gl = gauss_legendre(ORDER);
    for (lo, hi) in panels {
        let span = hi - lo;
        let n_sub = (span / max_du).ceil().max(1.0) as usize;
        let sub_du = span / n_sub as f64;
        let half_span = 0.5 * sub_du;
        for sub in 0..n_sub {
            let mid = lo + (sub as f64 + 0.5) * sub_du;
            for (&xi, &wi) in gl.nodes().iter().zip(gl.weights()) {
                add(
                    mid + half_span * xi,
                    wi * half_span * std::f64::consts::FRAC_1_PI,
                )?;
            }
        }
    }
    Ok(())
}

/// Exact real-axis Riccati moment-existence test at `u = 0` for a shifted contour `eta`.
/// Returns `Some(E_SV(0; eta))` iff the Riccati trajectory stays strictly bounded away from
/// explosion poles across every piecewise segment (handling both `disc >= 0` and `disc < 0`).
fn eval_real_shifted_exponent(
    model: &ProjectedHeston<'_, f64>,
    alpha: f64,
    eta: f64,
) -> Option<f64> {
    let eps2 = model.epsilon_v * model.epsilon_v;
    let mut c_acc = 0.0;
    let mut d_cur = 0.0;

    for seg in model.segments.iter().rev() {
        let dt = seg.dt;
        let sig = seg.sigma_s;
        let beta = seg.tilde_theta_v - seg.rho_sv * model.epsilon_v * sig * eta;
        let gamma = 0.5 * sig * sig * eta * (eta - alpha);
        let disc = beta * beta - 2.0 * eps2 * gamma;
        if disc >= 0.0 {
            let d = disc.sqrt();
            let s_d = real_decay_ratio(d * dt) * dt;
            let r_m = if beta >= 0.0 || eps2 <= 1e-16 {
                let bp = beta + d;
                if bp.abs() <= 1e-24 {
                    if eps2 <= 1e-16 {
                        c_acc += model.theta_v * (d_cur * dt + 0.5 * gamma * dt * dt);
                        d_cur += gamma * dt;
                        continue;
                    }
                    0.0
                } else {
                    2.0 * gamma / bp
                }
            } else {
                (beta - d) / eps2
            };
            let eta_r = 0.5 * (r_m - d_cur);
            let w = eta_r * s_d * eps2;
            let denom = 1.0 + w;
            if !denom.is_finite() || denom <= 0.15 {
                return None;
            }
            let c_tilde = gamma - 0.5 * eps2 * r_m * d_cur;
            let d_next = (d_cur * (-d * dt).exp() + c_tilde * s_d) / denom;
            let log_term = 2.0 * eta_r * s_d * if w == 0. { 1. } else { w.ln_1p() / w };
            c_acc += model.theta_v * (r_m * dt - log_term);
            d_cur = d_next;
        } else {
            let delta = (-disc).sqrt();
            let th0 = ((eps2 * d_cur - beta) / delta).atan();
            let th1 = th0 + 0.5 * delta * dt;
            if !th1.is_finite() || th1 >= std::f64::consts::FRAC_PI_2 - 0.20 {
                return None;
            }
            let d_next = (beta + delta * th1.tan()) / eps2;
            let ratio_cos = th1.cos() / th0.cos();
            if !ratio_cos.is_finite() || ratio_cos <= 0.0 {
                return None;
            }
            c_acc += model.theta_v * ((beta / eps2) * dt - (2.0 / eps2) * ratio_cos.ln());
            d_cur = d_next;
        }
        if !c_acc.is_finite() || !d_cur.is_finite() {
            return None;
        }
    }
    let e0 = c_acc + d_cur * model.v0;
    e0.is_finite().then_some(e0)
}

/// Selects a detached quantized shifted contour `eta` (and its primal `u = 0` exponent `e0`)
/// minimizing the deep-OTM saddlepoint bound along a coarse `2^{1/2}` ladder so nodes and
/// contour shifts stay locally constant under AD and FD bumps.
fn choose_shifted_contour_eta(
    primal_model: &ProjectedHeston<'_, f64>,
    alpha_p: f64,
    sig_tot_p: f64,
    ell_max_abs: f64,
    is_right_wing: bool,
) -> Option<(f64, f64)> {
    let sign = if is_right_wing { 1.0 } else { -1.0 };
    let base = if is_right_wing {
        alpha_p.max(0.0)
    } else {
        alpha_p.min(0.0)
    };
    let step0 = 2.0_f64.powi((0.5 / sig_tot_p.max(1e-10)).log2().floor() as i32);

    // Find a valid starting offset on the ladder (halving if step0 already exceeds the pole).
    let mut offset = step0;
    let mut best: Option<(f64, f64, f64)> = None;
    for _ in 0..20 {
        let eta = base + sign * offset;
        if let Some(e0) = eval_real_shifted_exponent(primal_model, alpha_p, eta) {
            let obj = e0 - offset * ell_max_abs - (eta * (eta - alpha_p)).abs().max(1e-30).ln();
            best = Some((eta, e0, obj));
            break;
        }
        offset *= 0.5;
    }
    best?;

    // Advance along a coarse 2^{1/2} geometric ladder until past the saddlepoint minimum or pole.
    let step_factor = std::f64::consts::SQRT_2;
    let mut cur_off = offset * step_factor;
    for _ in 0..48 {
        let eta = base + sign * cur_off;
        if !eta.is_finite() {
            break;
        }
        let Some(e0) = eval_real_shifted_exponent(primal_model, alpha_p, eta) else {
            break;
        };
        let obj = e0 - cur_off * ell_max_abs - (eta * (eta - alpha_p)).abs().max(1e-30).ln();
        if obj < best.unwrap().2 {
            best = Some((eta, e0, obj));
        } else {
            break;
        }
        cur_off *= step_factor;
    }
    best.map(|(eta, e0, _)| (eta, e0))
}

impl<T: Real> ProjectedHeston<'_, T> {
    // FMM uses 24 Gauss-Legendre points on the central contour.
    // The projected swap models and all shifted contours use 32.
    pub(crate) fn price_strip<const MID_ORDER: usize>(
        &self,
        s0: T,
        alpha: T,
        w_tot: T,
        strikes: &[T],
        is_payer: bool,
        cash: impl Into<CashScale<T>>,
    ) -> Result<Vec<T>, &'static str> {
        let cash = cash.into();
        if self.epsilon_v.val() == 0. && !self.epsilon_v.has_nonzero_derivative_lanes() {
            let width = if w_tot.val() > 0. {
                w_tot.sqrt()
            } else {
                T::zero()
            };
            return strikes
                .iter()
                .map(|&k| {
                    let pv = displaced_black_option(s0, k, width, alpha, is_payer, cash);
                    pv.all_lanes_finite()
                        .then_some(pv)
                        .ok_or("non-finite projected option price")
                })
                .collect();
        }
        // Change rate units before Fourier inversion. A small cash width
        // still has a nonzero stochastic-variance correction. The scale is
        // fixed at the primal point, so all moving inputs keep their risk.
        if w_tot.val() > 0. && !(1e-14..=1e14).contains(&w_tot.val()) {
            // A binary scale leaves alpha * (K - S0) unchanged. Rounding
            // either factor here can otherwise move K across the support.
            let scale = 2.0_f64.powi((0.5 * w_tot.val().log2()).round() as i32);
            let levels: Vec<_> = strikes.iter().map(|&k| (k - s0) / scale).collect();
            let segments: Vec<_> = self
                .segments
                .iter()
                .map(|s| ProjectedSegment {
                    sigma_s: s.sigma_s / scale,
                    ..*s
                })
                .collect();
            let model = ProjectedHeston {
                segments: &segments,
                ..*self
            };
            return model.price_in_units::<MID_ORDER>(
                T::zero(),
                alpha * scale,
                w_tot / scale / scale,
                &levels,
                is_payer,
                cash.in_units(scale),
            );
        }
        self.price_in_units::<MID_ORDER>(s0, alpha, w_tot, strikes, is_payer, cash)
    }

    fn price_in_units<const MID_ORDER: usize>(
        &self,
        s0: T,
        alpha: T,
        w_tot: T,
        strikes: &[T],
        is_payer: bool,
        cash: CashScale<T>,
    ) -> Result<Vec<T>, &'static str> {
        let model = self;
        let sig_tot = if w_tot.val() > 0. {
            w_tot.sqrt()
        } else {
            T::zero()
        };

        // Only the central contour needs the displaced-Black control.
        let mut ell_k = Vec::with_capacity(strikes.len());
        let mut sqrt_kf = Vec::with_capacity(strikes.len());
        let mut active_mask = Vec::with_capacity(strikes.len());

        for &strike in strikes {
            let dk = strike - s0;
            let kf = alpha.mul_add(dk, T::one());
            if kf.val() > 0. && sig_tot.val() > 0. {
                ell_k.push(displaced_log_strike(dk, alpha, kf));
                sqrt_kf.push(kf.sqrt());
                active_mask.push(true);
            } else {
                ell_k.push(T::zero());
                sqrt_kf.push(T::zero());
                active_mask.push(false);
            }
        }

        let mut sv_adjustments = vec![T::zero(); strikes.len()];
        let mut shifted = vec![None; strikes.len()];
        let mut in_blend = vec![false; strikes.len()];
        if active_mask.iter().any(|&a| a) {
            // Detached power-of-2 frequency scale u0 keeps quadrature nodes locally constant
            // under both AD and finite-difference perturbations.
            let u0_raw = (1.5 / sig_tot.val().max(1e-10)).clamp(0.5, 1e8);
            let u0 = 2.0_f64.powi(u0_raw.log2().round() as i32);

            let primal_segments: Vec<_> = model
                .segments
                .iter()
                .map(|s| ProjectedSegment {
                    dt: s.dt,
                    sigma_s: s.sigma_s.val(),
                    rho_sv: s.rho_sv.val(),
                    tilde_theta_v: s.tilde_theta_v.val(),
                })
                .collect();
            let primal_model = ProjectedHeston {
                theta_v: model.theta_v.val(),
                epsilon_v: model.epsilon_v.val(),
                v0: model.v0.val(),
                segments: &primal_segments,
            };
            let alpha_p = alpha.val();
            let w_tot_p = w_tot.val();
            let sig_tot_p = sig_tot.val();
            let u_cap = u0 * 65_536.0;

            // Partition active strikes across three moneyness regions:
            // - |ell| / sig_tot <= 1.75: pure mid-strip Lewis contour,
            // - 1.75 < |ell| / sig_tot < 2.25: C^2 quintic smootherstep blend of both contours,
            // - |ell| / sig_tot >= 2.25: pure per-strike bucketed shifted saddlepoint contour.
            let mut mid_indices: Vec<usize> = Vec::with_capacity(strikes.len());
            let mut wing_right: Vec<usize> = Vec::new();
            let mut wing_left: Vec<usize> = Vec::new();
            for idx in 0..strikes.len() {
                if !active_mask[idx] {
                    continue;
                }
                let lv = ell_k[idx].val();
                let ratio_p = lv.abs() / sig_tot_p;
                if ratio_p <= 1.75 {
                    mid_indices.push(idx);
                } else {
                    if ratio_p < 2.25 {
                        mid_indices.push(idx);
                        in_blend[idx] = true;
                    }
                    if lv > 0.0 {
                        wing_right.push(idx);
                    } else {
                        wing_left.push(idx);
                    }
                }
            }

            // Bucket wing strikes by their individual quantized saddlepoint shift `eta_shift`
            // so strikes sharing a ladder level share one Riccati quadrature pass while separated
            // strikes use their own contour without cross-strike exponential cancellation.
            for (wing_candidates, is_right_wing) in [(&wing_right, true), (&wing_left, false)] {
                if wing_candidates.is_empty() {
                    continue;
                }
                let base_eta = if is_right_wing {
                    alpha_p.max(0.0)
                } else {
                    alpha_p.min(0.0)
                };
                let mut buckets: std::collections::BTreeMap<(u64, i32), (f64, f64, Vec<usize>)> =
                    std::collections::BTreeMap::new();
                for &idx in wing_candidates {
                    let ell_abs = ell_k[idx].val().abs();
                    if let Some((eta_shift, e0_p)) = choose_shifted_contour_eta(
                        &primal_model,
                        alpha_p,
                        sig_tot_p,
                        ell_abs,
                        is_right_wing,
                    ) {
                        let ell_q_exp = if ell_abs > 1e-12 {
                            ell_abs.log2().ceil() as i32
                        } else {
                            i32::MIN
                        };
                        buckets
                            .entry((eta_shift.to_bits(), ell_q_exp))
                            .or_insert_with(|| (eta_shift, e0_p, Vec::new()))
                            .2
                            .push(idx);
                    } else if !in_blend[idx] {
                        mid_indices.push(idx);
                    }
                }

                for (eta_shift, e0_p, wing_indices) in buckets.into_values() {
                    let max_ell_w = wing_indices
                        .iter()
                        .map(|&idx| ell_k[idx].val().abs())
                        .fold(0.0_f64, f64::max);
                    let offset = (eta_shift - base_eta).abs();
                    let u0_floor = u0 / 65_536.0;
                    let mut u0_w =
                        u0.min(2.0_f64.powi((2.0 * offset).max(u0_floor).log2().round() as i32));
                    while u0_w > u0_floor {
                        let e_sv_p = eval_piecewise_riccati_exponent(
                            &primal_model,
                            alpha_p,
                            Some(eta_shift),
                            u0_w,
                        )?;
                        if e_sv_p.re - e0_p >= -4.0 {
                            break;
                        }
                        u0_w *= 0.5;
                    }

                    let mut u_max_w = u0_w * 4.0;
                    while u_max_w < u_cap {
                        let e_sv_p = eval_piecewise_riccati_exponent(
                            &primal_model,
                            alpha_p,
                            Some(eta_shift),
                            u_max_w,
                        )?;
                        if e_sv_p.re - e0_p < -48.0 {
                            break;
                        }
                        u_max_w *= 2.0;
                    }
                    u_max_w = u_max_w.min(u_cap);
                    let mut wing_acc = vec![T::zero(); wing_indices.len()];
                    let eta_t = T::from_f64(eta_shift);
                    let eta_ma_t = eta_t - alpha;
                    integrate_frequency_panels::<32>(u0_w, u_max_w, max_ell_w, |u, quad_w| {
                        let e_sv =
                            eval_piecewise_riccati_exponent(model, alpha, Some(eta_shift), u)?;
                        if e_sv.re.val() - e0_p < -700.0 {
                            return Ok(());
                        }
                        let e_norm = Cplx::new(e_sv.re - e0_p, e_sv.im).exp();
                        let u_t = T::from_f64(u);
                        let denom_w = Cplx::new(eta_t, u_t).mul(Cplx::new(eta_ma_t, u_t));
                        let coeff = e_norm.div(denom_w).scale_f64(quad_w);
                        for (loc, &idx) in wing_indices.iter().enumerate() {
                            let phase = -ell_k[idx] * u;
                            wing_acc[loc] += phase.cos() * coeff.re - phase.sin() * coeff.im;
                        }
                        Ok(())
                    })?;
                    for (loc, &idx) in wing_indices.iter().enumerate() {
                        let exponent = (alpha - eta_shift) * ell_k[idx] + e0_p;
                        shifted[idx] = Some((wing_acc[loc].max_val(T::zero()), exponent));
                    }
                }
            }

            if !mid_indices.is_empty() {
                // Probe u_max on a detached power-of-2 ladder in f64 until both the Gaussian control
                // variate and linear-decay Heston SV exponent reach the model's tolerance.
                let cutoff = if MID_ORDER == 24 { -40. } else { -48. };
                let mut u_max = u0 * 4.0;
                while u_max < u_cap {
                    let e_bs_p = -0.5 * w_tot_p * (0.25 * alpha_p * alpha_p + u_max * u_max);
                    let e_sv_p =
                        eval_piecewise_riccati_exponent(&primal_model, alpha_p, None, u_max)?;
                    if e_bs_p < cutoff && e_sv_p.re < cutoff {
                        break;
                    }
                    u_max *= 2.0;
                }
                u_max = u_max.min(u_cap);

                let max_ell_raw = mid_indices
                    .iter()
                    .map(|&idx| ell_k[idx].val().abs())
                    .fold(0.0_f64, f64::max);
                let quarter_alpha_sq = alpha * alpha * 0.25;

                integrate_frequency_panels::<MID_ORDER>(u0, u_max, max_ell_raw, |u, quad_w| {
                    let u2_plus_qa2 = quarter_alpha_sq + u * u;
                    let e_bs = -(w_tot * u2_plus_qa2) * 0.5;
                    let e_sv = eval_piecewise_riccati_exponent(model, alpha, None, u)?;
                    let diff_exp = Cplx::new(e_sv.re - e_bs, e_sv.im);
                    // Guard deep-tail underflow while keeping smooth finite AD lanes.
                    let phi_diff = if e_bs.val() < -700.0 && e_sv.re.val() < -700.0 {
                        return Ok(());
                    } else if e_bs.val() < -750.0 {
                        e_sv.exp()
                    } else if e_bs.val() < -500.0 {
                        e_sv.exp().sub(Cplx::from_real(e_bs.exp()))
                    } else {
                        diff_exp.expm1().scale(e_bs.exp())
                    };
                    let coeff = phi_diff.scale(T::from_f64(quad_w) / u2_plus_qa2);

                    for &idx in &mid_indices {
                        let phase = -ell_k[idx] * u;
                        // Re[ (cos(phase) + i*sin(phase)) * (coeff.re + i*coeff.im) ]
                        let re_part = phase.cos() * coeff.re - phase.sin() * coeff.im;
                        sv_adjustments[idx] += re_part;
                    }
                    Ok(())
                })?;
                for &idx in &mid_indices {
                    sv_adjustments[idx] *= sqrt_kf[idx];
                }
            }
        }

        let mut prices = Vec::with_capacity(strikes.len());
        for (idx, &strike) in strikes.iter().enumerate() {
            let intrinsic = if is_payer {
                (s0 - strike).max_val(T::zero())
            } else {
                (strike - s0).max_val(T::zero())
            };
            let mid_unit = || {
                displaced_black_option(s0, strike, sig_tot, alpha, is_payer, [T::one(); 2])
                    - sv_adjustments[idx]
            };
            let pv = match shifted[idx] {
                Some((amplitude, exponent)) if in_blend[idx] => {
                    let u_sh = intrinsic + amplitude * exponent.exp();
                    let ell_abs = if ell_k[idx].val() >= 0.0 {
                        ell_k[idx]
                    } else {
                        -ell_k[idx]
                    };
                    let s = (ell_abs / sig_tot - T::from_f64(1.75)) * T::from_f64(2.0);
                    let s2 = s * s;
                    let w = s2
                        * s
                        * (T::from_f64(10.0) - T::from_f64(15.0) * s + T::from_f64(6.0) * s2);
                    cash.apply(((T::one() - w) * mid_unit() + w * u_sh).max_val(intrinsic))
                }
                Some((amplitude, exponent)) => {
                    cash.apply(intrinsic) + cash.exponential(amplitude, exponent)
                }
                None => cash.apply(mid_unit().max_val(intrinsic)),
            };
            if !pv.all_lanes_finite() {
                return Err("non-finite projected option price");
            }
            prices.push(pv);
        }

        Ok(prices)
    }
}
