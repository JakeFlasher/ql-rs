use ql_ad::Real;

// Integral of x^(-beta) over the CEV chord, divided by F-K.
fn inverse_cev_chord<T: Real>(f: T, k: T, beta: T) -> T {
    let h = (f - k) / k;
    if h.val().abs() <= 0.05 {
        let mut coefficients = [T::one(); 17];
        let mut binomial = T::one();
        for (n, coefficient) in coefficients.iter_mut().enumerate().skip(1) {
            binomial = binomial * (-beta - (n - 1) as f64) / n as f64;
            *coefficient = binomial / (n + 1) as f64;
        }
        let mut p = coefficients[16];
        for &coefficient in coefficients[..16].iter().rev() {
            p = p * h + coefficient;
        }
        k.pow(-beta) * p
    } else {
        let log_fk = h.ln_1p();
        let x = (T::one() - beta) * log_fk;
        let exprel = if x.val().abs() <= 0.05 {
            let mut p = T::one();
            for n in (2..=17).rev() {
                p = T::one() + x * p / n as f64;
            }
            p
        } else {
            x.exp_m1() / x
        };
        k.pow(T::one() - beta) * log_fk * exprel / (f - k)
    }
}

pub(crate) fn normal_sabr_z_over_chi<T: Real>(z: T, rho: T) -> T {
    if z.val().abs() <= 0.05 {
        // chi'(z) = sum P_n(rho) z^n (Legendre generating function).
        let mut coefficients = [T::one(); 17];
        let (mut prev, mut current) = (T::one(), rho);
        coefficients[1] = rho * 0.5;
        for (n, coefficient) in coefficients.iter_mut().enumerate().skip(2) {
            let next = (rho * current * (2 * n - 1) as f64 - prev * (n - 1) as f64) / n as f64;
            *coefficient = next / (n + 1) as f64;
            (prev, current) = (current, next);
        }
        let mut p = coefficients[16];
        for &coefficient in coefficients[..16].iter().rev() {
            p = p * z + coefficient;
        }
        T::one() / p
    } else {
        let d_minus_one_numerator = z * (z - rho * 2.0);
        let d = (T::one() + d_minus_one_numerator).sqrt();
        let dm1 = d_minus_one_numerator / (d + 1.0);
        let chi = if z.val() >= rho.val() {
            ((dm1 + z) / (T::one() - rho)).ln_1p()
        } else {
            -((dm1 - z) / (T::one() + rho)).ln_1p()
        };
        z / chi
    }
}

pub(crate) fn normal_sabr_z_over_chi_slope<T: Real>(z: T, rho: T) -> (T, T) {
    if z.val().abs() <= 0.05 {
        let mut coefficients = [T::one(); 17];
        let (mut prev, mut current) = (T::one(), rho);
        coefficients[1] = rho * 0.5;
        for (n, coefficient) in coefficients.iter_mut().enumerate().skip(2) {
            let next = (rho * current * (2 * n - 1) as f64 - prev * (n - 1) as f64) / n as f64;
            *coefficient = next / (n + 1) as f64;
            (prev, current) = (current, next);
        }
        let (mut p, mut dp) = (coefficients[16], T::zero());
        for &coefficient in coefficients[..16].iter().rev() {
            dp = dp * z + p;
            p = p * z + coefficient;
        }
        (T::one() / p, -dp / (p * p))
    } else {
        let numerator = z * (z - rho * 2.0);
        let d = (T::one() + numerator).sqrt();
        let dm1 = numerator / (d + 1.0);
        let chi = if z.val() >= rho.val() {
            ((dm1 + z) / (T::one() - rho)).ln_1p()
        } else {
            -((dm1 - z) / (T::one() + rho)).ln_1p()
        };
        (z / chi, (chi - z / d) / (chi * chi))
    }
}

#[allow(clippy::too_many_arguments)]
fn normal_sabr_vol_kernel<T: Real>(
    f: T,
    k: T,
    expiry: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    pure_normal: bool,
) -> T {
    let inverse_chord = if pure_normal {
        T::one()
    } else {
        inverse_cev_chord(f, k, beta)
    };
    let z = nu / alpha * (f - k) * inverse_chord;
    let vol_of_vol_corr = (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0;
    let corr = if pure_normal {
        vol_of_vol_corr
    } else {
        let mid = (f * k).pow((T::one() - beta) * 0.5);
        -(beta * (T::from_f64(2.0) - beta)) * alpha * alpha / (mid * mid * 24.0)
            + rho * beta * nu * alpha / (mid * 4.0)
            + vol_of_vol_corr
    };
    alpha / inverse_chord * normal_sabr_z_over_chi(z, rho) * (T::one() + expiry * corr)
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
    normal_sabr_vol_kernel(f, k, expiry, alpha, beta, rho, nu, pure_normal)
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
        let vol = normal_sabr_vol_kernel(f, k, expiry, alpha, beta, rho, nu, pure_normal);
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
        let inv = T::one() / rhs.v;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        self.mul(rhs.unary(inv, -inv2, T::from_f64(2.0) * inv3))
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
        let value = if self.v.val().abs() <= 1.0 / 32.0 {
            let mut p = T::from_f64(1.0 / 25.0);
            for n in (0..24).rev() {
                p = T::from_f64(1.0 / (n + 1) as f64) - self.v * p;
            }
            self.v * p
        } else {
            (T::one() + self.v).ln()
        };
        self.unary(value, inv, -(inv * inv))
    }
    fn exp_m1(self) -> Self {
        let derivative = self.v.exp();
        self.unary(derivative - T::one(), derivative, derivative)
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
        let mut coefficients = [T::one(); 17];
        let (mut prev, mut current) = (T::one(), rho);
        coefficients[1] = rho * 0.5;
        for (n, coefficient) in coefficients.iter_mut().enumerate().skip(2) {
            let next =
                (rho * current * (2 * n - 1) as f64 - prev * (n - 1) as f64) * (1.0 / n as f64);
            *coefficient = next * (1.0 / (n + 1) as f64);
            (prev, current) = (current, next);
        }
        let mut p = c(coefficients[16]);
        for &coefficient in coefficients[..16].iter().rev() {
            p = p.mul(z).add(c(coefficient));
        }
        c(T::one()).div(p)
    } else {
        let numerator = z.mul(z.sub(c(rho * 2.0)));
        let d = c(T::one()).add(numerator).sqrt();
        let dm1 = numerator.div(d.add(c(T::one())));
        let chi = if z.v.val() >= rho.val() {
            dm1.add(z).div(c(T::one() - rho)).ln_1p()
        } else {
            dm1.sub(z).div(c(T::one() + rho)).ln_1p().mul(c(-T::one()))
        };
        z.div(chi)
    }
}

fn fb_sabr_std_jet<T: Real>(
    p: &FreeBoundarySabrParams<T>,
    strike: StrikeJet2<T>,
    f_abs: T,
) -> StrikeJet2<T> {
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
    sigma_n.mul(t.sqrt())
}

fn fb_sabr_normal_vol_and_call_undisc<T: Real>(
    p: &FreeBoundarySabrParams<T>,
    strike: T,
    f_abs: T,
) -> (T, T, T) {
    let t = p.expiry.max_val(T::from_f64(1e-8));
    let omb = (T::one() - p.beta).max_val(T::from_f64(0.1));
    let eps = T::from_f64(1e-8);
    let k_abs = (strike * strike + eps * eps).sqrt();
    let mid_abs = ((f_abs + k_abs) * 0.5).max_val(T::from_f64(1e-6));
    let c_mid = (mid_abs.ln() * p.beta).exp();

    let diff = p.forward - strike;
    let chord = regularized_cev_chord(
        StrikeJet2::const_t(p.forward),
        StrikeJet2::const_t(strike),
        omb,
    )
    .v;
    let df_cev = diff * chord / omb;
    let chord_w = (diff * diff) / (diff * diff + T::from_f64(1e-8));
    let c_chord = c_mid * (T::one() - chord_w) + (omb / chord).max_val(T::from_f64(1e-8)) * chord_w;

    let y_cev = df_cev / p.alpha.max_val(T::from_f64(1e-8));
    let z = p.nu * y_cev;
    let z_over_chi = normal_sabr_z_over_chi(z, p.rho);
    let time_corr = T::one()
        + t * (-(p.beta * (T::from_f64(2.0) - p.beta)) * p.alpha * p.alpha
            / (mid_abs * mid_abs / (c_mid * c_mid) * 24.0)
            + p.rho * p.beta * p.nu * p.alpha / (mid_abs / c_mid * 4.0)
            + (T::from_f64(2.0) - p.rho * p.rho * 3.0) * p.nu * p.nu / 24.0);
    let sigma_n = (p.alpha * c_chord * z_over_chi * time_corr).max_val(T::from_f64(1e-8));
    let std = sigma_n * t.sqrt();
    let d = diff / std;
    let call_undisc = diff * d.norm_cdf() + std * d.norm_pdf();
    (sigma_n, call_undisc, std)
}

pub fn evaluate_free_boundary_sabr<T: Real>(
    p: &FreeBoundarySabrParams<T>,
    strike: T,
    discount_factor: T,
) -> FreeBoundarySabrQuote<T> {
    let eps = T::from_f64(1e-8);
    let f_abs = (p.forward * p.forward + eps * eps).sqrt();
    let (sigma_n, call_undisc, std) = fb_sabr_normal_vol_and_call_undisc(p, strike, f_abs);
    let put_undisc = call_undisc - (p.forward - strike);
    let z0 = -f_abs / std;
    let abs_prob = (z0.norm_cdf() * 2.0).max_val(T::zero()).min_val(T::one());

    // Breeden-Litzenberger / Hagan (2014) smile-consistent density d^2 C_undisc / dK^2
    let std_jet = fb_sabr_std_jet(p, StrikeJet2::var_t(strike), f_abs);
    let s0 = std_jet.v;
    let s1 = std_jet.d1;
    let s2 = std_jet.d2;
    let inv_s0 = T::one() / s0;
    let d = (p.forward - strike) * inv_s0;
    let one_plus_d_s1 = T::one() + d * s1;
    let density = (d.norm_pdf() * (one_plus_d_s1 * one_plus_d_s1 * inv_s0 + s2)).max_val(T::zero());

    FreeBoundarySabrQuote {
        normal_vol: sigma_n,
        call_price: discount_factor * call_undisc,
        put_price: discount_factor * put_undisc,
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
