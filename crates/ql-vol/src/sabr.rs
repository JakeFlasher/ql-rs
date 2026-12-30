use ql_ad::{Dual2, Real, ScaledJetCoeff as Wide};

// Divide the CEV integral by the chord length. Scaling by the larger
// endpoint keeps exp(-(1-beta) log(hi/lo)) bounded on the full domain.
fn cev_chord<T: Real>(f: T, k: T, beta: T) -> (T, T) {
    use ql_math::ou_moments::{decay_ratio, log_ratio};
    let (hi, lo) = if f.val() >= k.val() { (f, k) } else { (k, f) };
    let h = (lo - hi) / hi;
    let (log, rel) = if h.val() >= -0.5 {
        (-h.ln_1p(), log_ratio(h))
    } else {
        let log = if (hi.val() / lo.val()).is_normal() {
            (hi / lo).ln()
        } else {
            hi.ln() - lo.ln()
        };
        (log, -log / h)
    };
    (hi.pow(beta), rel * decay_ratio((T::one() - beta) * log))
}

pub(crate) fn inverse_cev_chord<T: Real>(f: T, k: T, beta: T) -> T {
    let (power, shape) = cev_chord(f, k, beta);
    shape / power
}

pub(crate) fn sabr_mid<T: Real>(f: T, k: T, b: T) -> T {
    if (1e-120..=1e120).contains(&(f.val() * k.val())) {
        (f * k).pow(b * 0.5)
    } else {
        (f.sqrt() * k.sqrt()).pow(b)
    }
}

// Asymptotic chi when |q/a| exceeds 1e17. Avoid forming an overflowing ratio.
pub(crate) fn wing_chi<T: Real>(a: T, q: T, rho: T) -> (T, T) {
    let sign = q.val().signum();
    let den = T::one() - rho * sign;
    (
        (q.abs().ln() - a.ln() + (T::from_f64(2.) / den).ln()) * sign,
        den,
    )
}

// At near-unit correlation a rounded z can be indistinguishable from rho.
// Resolve their difference before rounding, retaining the active derivatives.
pub(crate) fn chi_offset<T: Real>(z: T, rho: T, exact_z: impl FnOnce() -> Wide) -> Option<T> {
    if rho.val().abs() > 0.99999 && (z.val() - rho.val()).abs() < 1e-4 {
        let d = z - rho;
        Some((d - d.val()) + (exact_z() - Wide::from_f64(rho.val())).to_f64())
    } else {
        None
    }
}

pub(crate) fn normal_sabr_z_over_chi<T: Real>(z: T, rho: T) -> T {
    z_over_chi::<_, false>(z, rho, None).0
}

pub(crate) fn normal_sabr_z_over_chi_slope<T: Real>(z: T, rho: T) -> (T, T) {
    z_over_chi::<_, true>(z, rho, None)
}

// χ'(z) = 1 / D. Keep the two positive terms when both z and ρ
// approach the same endpoint, where 1+z(z−2ρ) loses precision.
pub(crate) fn chi_denominator<T: Real>(z: T, rho: T, u: Option<T>) -> T {
    if z.val().abs() > 1e150 {
        return z.abs();
    }
    let h = u.unwrap_or_else(|| z - rho);
    (h * h + (T::one() - rho) * (T::one() + rho)).sqrt()
}

fn chi_series<T: Real>(rho: T) -> [T; 17] {
    let one = T::one();
    // Integrate the Legendre generating function for 1/D.
    let mut coefficients = [one; 17];
    let (mut prev, mut current) = (one, rho);
    coefficients[1] = rho * 0.5;
    for (n, coefficient) in coefficients.iter_mut().enumerate().skip(2) {
        let next = (rho * current * (2 * n - 1) as f64 - prev * (n - 1) as f64) / n as f64;
        *coefficient = next / (n + 1) as f64;
        (prev, current) = (current, next);
    }
    coefficients
}

pub(crate) fn z_over_chi<T: Real, const SLOPE: bool>(z: T, rho: T, offset: Option<T>) -> (T, T) {
    let one = T::one();
    if z.val().abs() <= 0.05 {
        let coefficients = chi_series(rho);
        let (mut p, mut dp) = (coefficients[16], T::zero());
        for &coefficient in coefficients[..16].iter().rev() {
            if SLOPE {
                dp = dp * z + p;
            }
            p = p * z + coefficient;
        }
        return (one / p, if SLOPE { -dp / (p * p) } else { T::zero() });
    }
    let u = offset.unwrap_or_else(|| z - rho);
    let d = chi_denominator(z, rho, Some(u));
    let sign = if u.val() >= 0. { 1. } else { -1. };
    let denom = one - rho * sign;
    let chi = if z.val().abs() > 1e150 {
        (z.abs().ln() + (T::from_f64(2.) / denom).ln()) * sign
    } else if z.val().abs() <= 0.5 {
        let dm1 = z * (z - rho * 2.0) / (d + 1.0);
        ((dm1 + z * sign) / denom).ln_1p() * sign
    } else {
        ((d + u * sign) / denom).ln() * sign
    };
    (
        z / chi,
        if SLOPE {
            (chi - z / d) / (chi * chi)
        } else {
            T::zero()
        },
    )
}

pub(crate) fn sabr_log<T: Real>(f: T, k: T, gap: T) -> T {
    if gap.val().abs() <= 0.5 * k.val() {
        (gap / k).ln_1p()
    } else if (f.val() / k.val()).is_normal() {
        (f / k).ln()
    } else {
        f.ln() - k.ln()
    }
}

pub(crate) fn sabr_z_wide(f: f64, k: f64, gap: f64, alpha: f64, beta: f64, nu: f64) -> Wide {
    use ql_math::scaled_math::{scaled_exp, scaled_ln, scaled_ln_1p};
    let (x, y) = (Wide::from_f64(f), Wide::from_f64(k));
    let log = if gap.abs() <= 0.5 * k {
        scaled_ln_1p(Wide::from_f64(gap) / y)
    } else {
        scaled_ln(x / y)
    };
    let m = scaled_exp(scaled_ln(x * y) * (Wide::from_f64(1.) - Wide::from_f64(beta)) * 0.5);
    log * m * nu / alpha
}

#[derive(Clone, Copy)]
enum NormalChord {
    Constant,
    Cev,
    Log,
}

fn normal_sabr_vol_kernel<T: Real>(inputs: [T; 7], pure_normal: bool) -> T {
    let [f, k, ..] = inputs;
    let chord = if pure_normal {
        NormalChord::Constant
    } else {
        NormalChord::Cev
    };
    normal_vol(inputs, f - k, chord)
}

impl<T: Real> crate::AdSabrSmile<T> {
    /// QuantLib's Hagan normal volatility with the two log-chord polynomials.
    /// Both displaced levels must be positive. Supply forward minus strike
    /// before displacement. For the exact CEV chord use [`normal_sabr_vol`].
    pub fn quantlib_normal_vol_with_difference(&self, strike: T, gap: T) -> T {
        normal_vol(
            [
                self.forward,
                strike,
                self.expiry,
                self.alpha,
                self.beta,
                self.rho,
                self.nu,
            ],
            gap,
            NormalChord::Log,
        )
    }
}

fn normal_vol<T: Real>(inputs: [T; 7], gap: T, chord: NormalChord) -> T {
    // At extreme cash scales a derivative of a dimensionless ratio can
    // overflow even when the final volatility Hessian fits. Differentiate
    // in relative units and restore cash units only when contracting the jet.
    let [f, k, t, alpha, beta, rho, nu] = inputs;
    let all = [f, k, t, alpha, beta, rho, nu, gap];
    if !T::has_nested_derivatives()
        && [f, k, alpha]
            .into_iter()
            .any(|v| v.val() != 0. && !(1e-70..=1e70).contains(&v.val().abs()))
        && all.iter().any(Real::has_nonzero_derivative_lanes)
    {
        let mut scale = all.map(|v| if v.val() == 0. { 1. } else { v.val().abs() });
        if matches!(chord, NormalChord::Log) {
            scale[7] = k.val();
        }
        let mut local = all.map(|x| Dual2::<8>::from_value(x.val()));
        for (i, v) in local.iter_mut().enumerate() {
            v.d1[i] = scale[i];
        }
        let v = normal_quote(local, chord);
        return T::lift_jet2_fn(
            &all,
            v.val,
            |i| Wide::from_f64(v.d1[i]) / scale[i],
            |i, j| Wide::from_f64(v.d2[i][j]) / scale[i] / scale[j],
        );
    }
    normal_quote(all, chord)
}

fn normal_quote<T: Real>(
    [f, k, expiry, alpha, beta, rho, nu, gap]: [T; 8],
    chord: NormalChord,
) -> T {
    let one = T::one();
    let two = T::from_f64(2.);
    let time = (two - rho * rho * 3.) * nu * nu / 24.;
    let correction = if matches!(chord, NormalChord::Constant)
        || (beta.val() == 0. && !beta.has_nonzero_derivative_lanes())
    {
        time
    } else {
        let a = alpha / sabr_mid(f, k, one - beta);
        time + beta * a * (rho * nu * 0.25 - (two - beta) * a / 24.)
    };
    let (level, q, weight) = match chord {
        NormalChord::Constant => (alpha, nu * gap, one),
        NormalChord::Cev => {
            let (power, shape) = cev_chord(f, k, beta);
            (
                ql_math::scaled_math::mul_ratio(alpha, power, shape),
                nu * gap,
                one,
            )
        }
        NormalChord::Log => {
            let log = sabr_log(f, k, gap);
            let factor = |x: T| {
                let x2 = x * x;
                one + x2 / 24. + x2 * x2 / 1920.
            };
            let mid = f.sqrt() * k.sqrt();
            let weight = factor(log) / factor((one - beta) * log);
            (alpha * sabr_mid(f, k, beta), nu * log * mid, weight)
        }
    };
    let leading = if q.val() == 0. && !T::has_nested_derivatives() {
        // Taylor coefficients of a R(q/a), evaluated before dividing by
        // a. This retains the vanishing mixed a,q partial at the origin.
        level - rho * q * 0.5
            + ql_math::scaled_math::mul_ratio(q, q, level) * ((two - rho * rho * 3.) / 12.)
    } else if q.val().abs() > 1e17 * level.val() {
        q / wing_chi(level, q, rho).0
    } else {
        let z = q / level;
        let offset = chi_offset(z, rho, || {
            use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln};
            if matches!(chord, NormalChord::Log) {
                return sabr_z_wide(
                    f.val(),
                    k.val(),
                    gap.val(),
                    alpha.val(),
                    beta.val(),
                    nu.val(),
                );
            }
            let (x, y) = (Wide::from_f64(f.val()), Wide::from_f64(k.val()));
            let b = Wide::from_f64(1.) - Wide::from_f64(beta.val());
            let integral = if beta.val() == 0. {
                x - y
            } else if b.is_zero() {
                scaled_ln(x / y)
            } else {
                scaled_exp(scaled_ln(y) * b) * scaled_exp_m1(scaled_ln(x / y) * b) / b
            };
            integral * nu.val() / alpha.val()
        });
        level * z_over_chi::<_, false>(z, rho, offset).0
    };
    leading * weight * (one + expiry * correction)
}

/// Hagan normal SABR using the exact CEV chord and smooth ATM/nu=0 limits.
/// Nonpositive forwards/strikes are admitted for constant beta = 0 only.
pub fn normal_sabr_vol<T: Real>(f: T, k: T, expiry: T, alpha: T, beta: T, rho: T, nu: T) -> T {
    if !alpha.all_lanes_finite() || !rho.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if alpha.val() <= 0.0 {
        // The normal SABR limit is zero when the instantaneous CEV scale is
        // zero.  Returning the exact boundary (rather than dividing by alpha)
        // keeps zero-alpha AD lanes finite and deterministic.
        return T::zero();
    }
    let rho = if rho.val() >= 1.0 {
        T::from_f64(1.0 - 1e-14)
    } else if rho.val() <= -1.0 {
        T::from_f64(-1.0 + 1e-14)
    } else {
        rho
    };
    let pure_normal = beta.val() == 0.0 && !beta.has_nonzero_derivative_lanes();
    normal_sabr_vol_kernel([f, k, expiry, alpha, beta, rho, nu], pure_normal)
}

/// Checked Hagan normal SABR implied volatility, rolling back any active AD tape on error.
///
/// Rejects non-finite lanes, `alpha <= 0`, `nu < 0`, `|rho| >= 1`, `expiry < 0`,
/// `beta` outside `[0, 1]`, or non-positive forwards/strikes when `beta` is non-zero
/// (or carries non-zero derivative lanes).
pub fn try_normal_sabr_vol<T: Real>(
    f: T,
    k: T,
    expiry: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
) -> Result<T, crate::VolError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![f, k, expiry, alpha, beta, rho, nu]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(crate::VolError::InvalidInput);
        }
        if alpha.val() <= 0.0
            || nu.val() < 0.0
            || rho.val().abs() >= 1.0
            || expiry.val() < 0.0
            || !(0.0..=1.0).contains(&beta.val())
        {
            return Err(crate::VolError::InvalidInput);
        }
        let pure_normal = beta.val() == 0.0 && !beta.has_nonzero_derivative_lanes();
        if !pure_normal && (f.val() <= 0.0 || k.val() <= 0.0) {
            return Err(crate::VolError::InvalidInput);
        }
        let vol = normal_sabr_vol_kernel([f, k, expiry, alpha, beta, rho, nu], pure_normal);
        if !vol.all_lanes_finite() || vol.val() <= 0.0 {
            return Err(crate::VolError::InvalidInput);
        }
        Ok(vol)
    })
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FreeBoundarySabrParams<T: Real = f64> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FreeBoundarySabrQuote<T: Real> {
    pub normal_vol: T,
    pub call_price: T,
    pub put_price: T,
    pub zero_strike_absorption_prob: T,
    pub risk_neutral_density: T,
}

#[derive(Clone, Copy)]
struct StrikeJet2<T: Real> {
    v: T,
    d1: T,
    d2: T,
}

impl<T: Real> StrikeJet2<T> {
    fn const_t(x: T) -> Self {
        Self {
            v: x,
            d1: T::zero(),
            d2: T::zero(),
        }
    }

    fn var_t(x: T) -> Self {
        Self {
            v: x,
            d1: T::one(),
            d2: T::zero(),
        }
    }

    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d1: self.d1 + rhs.d1,
            d2: self.d2 + rhs.d2,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d1: self.d1 - rhs.d1,
            d2: self.d2 - rhs.d2,
        }
    }

    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d1: self.d1 * rhs.v + self.v * rhs.d1,
            d2: self.d2 * rhs.v + self.d1 * rhs.d1 * 2.0 + self.v * rhs.d2,
        }
    }

    fn div(self, rhs: Self) -> Self {
        let v = self.v / rhs.v;
        let d1 = (self.d1 - v * rhs.d1) / rhs.v;
        let d2 = (self.d2 - v * rhs.d2 - d1 * rhs.d1 * 2.) / rhs.v;
        Self { v, d1, d2 }
    }

    fn unary(self, value: T, first: T, second: T) -> Self {
        Self {
            v: value,
            d1: first * self.d1,
            d2: second * self.d1 * self.d1 + first * self.d2,
        }
    }

    fn sqrt(self) -> Self {
        let value = self.v.sqrt();
        if value.val() == 0.0 {
            self.unary(value, T::zero(), T::zero())
        } else {
            let inv = T::one() / value;
            let inv3 = inv * inv * inv;
            self.unary(value, T::from_f64(0.5) * inv, -T::from_f64(0.25) * inv3)
        }
    }

    fn ln(self) -> Self {
        let inv = T::one() / self.v;
        self.unary(self.v.ln(), inv, -(inv * inv))
    }

    fn exp(self) -> Self {
        let value = self.v.exp();
        self.unary(value, value, value)
    }

    fn ln_1p(self) -> Self {
        let inv = T::one() / (T::one() + self.v);
        self.unary(self.v.ln_1p(), inv, -(inv * inv))
    }
    fn exp_m1(self) -> Self {
        let derivative = self.v.exp();
        self.unary(self.v.exp_m1(), derivative, derivative)
    }

    fn max_const(self, rhs: T) -> Self {
        if self.v.val() >= rhs.val() {
            self
        } else {
            Self::const_t(rhs)
        }
    }
}

// Algebraic divided difference of H(x)=x*(x*x+eps*eps)^((omb-1)/2).
// Ordering by radius makes z nonnegative; no regularized-chord cutoff is needed.
#[inline]
fn regularized_cev_chord<T: Real>(f: StrikeJet2<T>, k: StrikeJet2<T>, omb: T) -> StrikeJet2<T> {
    let c = StrikeJet2::const_t;
    let (a, b) = if f.v.val().abs() >= k.v.val().abs() {
        (f, k)
    } else {
        (k, f)
    };
    let rb = b.mul(b).add(c(T::from_f64(1e-16)));
    let ra = a.mul(a).add(c(T::from_f64(1e-16)));
    let power = (omb - 1.0) * 0.5;
    let z = a.sub(b).mul(a.add(b)).div(rb);
    let log_rel = if z.v.val().abs() <= 1.0 / 32.0 {
        let mut p = c(T::from_f64(1.0 / 25.0));
        for n in (0..24).rev() {
            p = c(T::from_f64(1.0 / (n + 1) as f64)).sub(z.mul(p));
        }
        p
    } else {
        z.ln_1p().div(z)
    };
    let exponent = z.ln_1p().mul(c(power));
    let exp_rel = if exponent.v.val().abs() <= 0.5 {
        let mut p = c(T::one());
        for n in (2..=25).rev() {
            p = c(T::one()).add(exponent.mul(p).mul(c(T::from_f64(1.0 / n as f64))));
        }
        p
    } else {
        exponent.exp_m1().div(exponent)
    };
    let ga = ra.ln().mul(c(power)).exp();
    let gb = rb.ln().mul(c(power)).exp();
    ga.add(
        b.mul(gb)
            .mul(a.add(b))
            .div(rb)
            .mul(c(power))
            .mul(log_rel)
            .mul(exp_rel),
    )
}

fn z_over_chi_jet<T: Real>(z: StrikeJet2<T>, rho: T) -> StrikeJet2<T> {
    let c = StrikeJet2::const_t;
    if z.v.val().abs() <= 0.05 {
        let coefficients = chi_series(rho);
        let mut p = c(coefficients[16]);
        for &coefficient in coefficients[..16].iter().rev() {
            p = p.mul(z).add(c(coefficient));
        }
        c(T::one()).div(p)
    } else {
        let one = T::one();
        let u = z.sub(c(rho));
        let sign = T::from_f64(if u.v.val() >= 0. { 1. } else { -1. });
        let den = c(one - rho * sign);
        let d = u.mul(u).add(c((one - rho) * (one + rho))).sqrt();
        let chi = if z.v.val().abs() <= 0.5 {
            let dm1 = z.mul(z.sub(c(rho * 2.))).div(d.add(c(one)));
            dm1.add(z.mul(c(sign))).div(den).ln_1p()
        } else {
            d.add(u.mul(c(sign))).div(den).ln()
        }
        .mul(c(sign));
        z.div(chi)
    }
}

fn fb_sabr_std_jet<T: Real>(
    p: &FreeBoundarySabrParams<T>,
    strike: StrikeJet2<T>,
    f_abs: T,
) -> (T, StrikeJet2<T>) {
    let c = |x: T| StrikeJet2::const_t(x);
    let t = c(p.expiry.max_val(T::from_f64(1e-8)));
    let omb = c((T::one() - p.beta).max_val(T::from_f64(0.1)));
    let eps = c(T::from_f64(1e-8));
    let f_abs = c(f_abs);
    let k_abs = strike.mul(strike).add(eps.mul(eps)).sqrt();
    let mid_abs = f_abs
        .add(k_abs)
        .mul(c(T::from_f64(0.5)))
        .max_const(T::from_f64(1e-6));
    let c_mid = mid_abs.ln().mul(c(p.beta)).exp();

    let diff = c(p.forward).sub(strike);
    let chord = regularized_cev_chord(c(p.forward), strike, omb.v);
    let df_cev = diff.mul(chord).div(omb);
    let chord_w = diff.mul(diff).div(diff.mul(diff).add(c(T::from_f64(1e-8))));
    let c_chord = c_mid
        .mul(c(T::one()).sub(chord_w))
        .add(omb.div(chord).max_const(T::from_f64(1e-8)).mul(chord_w));

    let y_cev = df_cev.div(c(p.alpha.max_val(T::from_f64(1e-8))));
    let z = y_cev.mul(c(p.nu));
    let z_over_chi = z_over_chi_jet(z, p.rho);
    let time_corr = c(T::one()).add(
        t.mul(
            c(-(p.beta * (T::from_f64(2.0) - p.beta)) * p.alpha * p.alpha)
                .div(
                    mid_abs
                        .mul(mid_abs)
                        .div(c_mid.mul(c_mid))
                        .mul(c(T::from_f64(24.0))),
                )
                .add(
                    c(p.rho * p.beta * p.nu * p.alpha)
                        .div(mid_abs.div(c_mid).mul(c(T::from_f64(4.0)))),
                )
                .add(
                    c((T::from_f64(2.0) - p.rho * p.rho * 3.0) * p.nu * p.nu)
                        .div(c(T::from_f64(24.0))),
                ),
        ),
    );
    let sigma_n = c(p.alpha)
        .mul(c_chord)
        .mul(z_over_chi)
        .mul(time_corr)
        .max_const(T::from_f64(1e-8));
    (sigma_n.v, sigma_n.mul(t.sqrt()))
}

pub fn evaluate_free_boundary_sabr<T: Real>(
    p: &FreeBoundarySabrParams<T>,
    strike: T,
    discount_factor: T,
) -> FreeBoundarySabrQuote<T> {
    let eps = T::from_f64(1e-8);
    let f_abs = (p.forward * p.forward + eps * eps).sqrt();
    let (sigma_n, std_jet) = fb_sabr_std_jet(p, StrikeJet2::var_t(strike), f_abs);
    // Evaluate the smaller premium directly, then add intrinsic by parity.
    let call_otm = p.forward.val() < strike.val();
    let otm = crate::bachelier_price(
        p.forward,
        strike,
        std_jet.v,
        T::one(),
        discount_factor,
        call_otm,
    );
    let forward_pv = discount_factor * (p.forward - strike);
    let (call_price, put_price) = if call_otm {
        (otm, otm - forward_pv)
    } else {
        (otm + forward_pv, otm)
    };
    let z0 = -f_abs / std_jet.v;
    let abs_prob = (z0.norm_cdf() * 2.0).max_val(T::zero()).min_val(T::one());

    // Breeden-Litzenberger density from the same standard deviation as the prices.
    let s0 = std_jet.v;
    let s1 = std_jet.d1;
    let s2 = std_jet.d2;
    let inv_s0 = T::one() / s0;
    let d = (p.forward - strike) * inv_s0;
    let one_plus_d_s1 = T::one() + d * s1;
    let density = (d.norm_pdf() * (one_plus_d_s1 * one_plus_d_s1 * inv_s0 + s2)).max_val(T::zero());

    FreeBoundarySabrQuote {
        normal_vol: sigma_n,
        call_price,
        put_price,
        zero_strike_absorption_prob: abs_prob,
        risk_neutral_density: density,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ThirdOrderSpeedVolExpansionSpec<T: Real = f64> {
    pub xi0: T,
    pub omega_vol_of_vol: T,
    pub k_mean_reversion: T,
    pub expiry: T,
    pub window_delta: T,
    pub strike: T,
    pub discount_factor: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ThirdOrderSpeedVolExpansionQuote<T: Real = f64> {
    pub model_forward: T,
    pub call_price: T,
    pub put_price: T,
    pub implied_vol: T,
    pub bs_gamma: T,
    pub bs_speed: T,
    pub p0_call: T,
    pub p1_call: T,
    pub p2_call: T,
    pub p3_speed_call: T,
}

/// Bourgey, De Marco & Gobet (2022) Corollary 6 & Proposition 7 Third-Order Black-Scholes
/// Speed ($\mathrm{Speed}_{\mathrm{BS}}$) Expansion (`papers/bourgey_demarco_gobet_2022_bergomi_expansions.pdf`, pp. 9-10).
pub fn evaluate_third_order_speed_vol_expansion<T: Real>(
    spec: &ThirdOrderSpeedVolExpansionSpec<T>,
) -> ThirdOrderSpeedVolExpansionQuote<T> {
    let t = spec.expiry.max_val(T::from_f64(1e-4));
    let delta = spec.window_delta.max_val(T::from_f64(1e-4));
    let k_mr = spec.k_mean_reversion;
    let om = spec.omega_vol_of_vol.max_val(T::from_f64(1e-6));
    let xi0 = spec.xi0.max_val(T::from_f64(1e-8));
    let kappa = spec.strike.max_val(T::from_f64(1e-8));

    // Proposition 7 & Eq. (2.18): exact 1F Bergomi integrated kernel moments on [T, T + Delta]
    let kd = k_mr * delta;
    let a_t = om * om * t * crate::normal_sabr::decay_ratio(k_mr * t * 2.0);
    let m1 = crate::normal_sabr::decay_ratio(kd);
    let m2 = crate::normal_sabr::decay_ratio(kd * 2.0);
    let m3 = crate::normal_sabr::decay_ratio(kd * 3.0);
    let m4 = crate::normal_sabr::decay_ratio(kd * 4.0);

    let c_bar = (a_t * m1 * m1).max_val(T::from_f64(1e-12));
    let v_bar = a_t * m2;
    let mu_p = -v_bar * 0.5 + xi0.ln();
    let sig_p2 = c_bar;
    let sig_p = sig_p2.sqrt();

    let var_v = (a_t * a_t * (m4 - m2 * m2)).max_val(T::zero());
    let cov_cv = a_t * a_t * m1 * (m3 - m1 * m2);
    let var_c = (a_t * a_t * m1 * m1 * (m2 - m1 * m1)).max_val(T::zero());

    let gamma1 = var_v * 0.125 + (v_bar - c_bar) * 0.5;
    let gamma2 = -cov_cv * 0.5;
    let gamma3 = var_c * 0.5;

    // Corollary 6: x_P, s_P, BS Gamma, BS Speed, and basis functions P_0, P_1, P_2, P_3
    let x_p = (mu_p * 0.5 + sig_p2 * 0.125).exp();
    let s_p = (sig_p * 0.5).max_val(T::from_f64(1e-8));
    let log_xk = (x_p / kappa).ln();
    let d1 = log_xk / s_p + s_p * 0.5;
    let d2 = d1 - s_p;

    let p0_call = x_p * d1.norm_cdf() - kappa * d2.norm_cdf();
    let p1_call = x_p * d1.norm_cdf() * 0.5;
    let bs_gamma = d1.norm_pdf() / (x_p * s_p);
    let bs_speed = -(bs_gamma / x_p) * (log_xk / (s_p * s_p) + T::from_f64(1.5));
    let p2_call = p1_call * 0.5 + x_p * x_p * bs_gamma * 0.25;
    let p3_speed_call = -p1_call * 0.5 + p2_call * 1.5 + x_p * x_p * x_p * bs_speed * 0.125;

    let pf0 = x_p;
    let pf1 = x_p * 0.5;
    let pf2 = x_p * 0.25;
    let pf3 = x_p * 0.125;
    let model_forward =
        (pf0 + gamma1 * pf1 + gamma2 * pf2 + gamma3 * pf3).max_val(T::from_f64(1e-6));

    let raw_call = p0_call + gamma1 * p1_call + gamma2 * p2_call + gamma3 * p3_speed_call;
    let intrinsic = (model_forward - kappa).max_val(T::zero());
    let call_undisc = raw_call.max_val(intrinsic);
    let put_undisc = (call_undisc - (model_forward - kappa)).max_val(T::zero());
    let call_price = spec.discount_factor * call_undisc;
    let put_price = spec.discount_factor * put_undisc;

    // Invert call_undisc against Black-76 around model_forward via ift_lift_1d
    let f_val = model_forward.val();
    let k_val = kappa.val();
    let t_val = t.val();
    let target_val = call_undisc.val();
    let implied_vol = if target_val <= (f_val - k_val).max(0.0) + 1e-6 {
        s_p / t.sqrt()
    } else {
        let bs_f64 =
            |v: f64| -> f64 { crate::black_scholes_price(f_val, k_val, v, t_val, 0.0, 0.0, true) };
        let mut lo = 1e-4_f64;
        let mut hi = 5.0_f64;
        for _ in 0..36 {
            let mid = 0.5 * (lo + hi);
            if bs_f64(mid) < target_val {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut iv_root = 0.5 * (lo + hi);
        for _ in 0..4 {
            let r = bs_f64(iv_root) - target_val;
            let (_, _, _, dr, _, _, _, _) =
                crate::black76_greeks(f_val, k_val, iv_root, t_val, 1.0, true);
            if dr.abs() > 1e-12 {
                iv_root = (iv_root - r / dr).clamp(1e-4, 5.0);
            }
        }
        let iv_t = T::from_f64(iv_root);
        let (_, _, _, f_x, _, _, _, f_xx) =
            crate::black76_greeks(model_forward, kappa, iv_t, t, T::one(), true);
        ql_ad::ift_lift_1d(
            iv_root,
            |v| crate::black76_undiscounted(model_forward, kappa, v, t, true) - call_undisc,
            f_x,
            f_xx.val(),
        )
    };

    ThirdOrderSpeedVolExpansionQuote {
        model_forward,
        call_price,
        put_price,
        implied_vol,
        bs_gamma,
        bs_speed,
        p0_call,
        p1_call,
        p2_call,
        p3_speed_call,
    }
}
