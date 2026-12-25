use crate::{BatesParams, Complex, ComplexUnitLogCharFunc, DoubleHestonParams, HestonParams};
use ql_ad::{Real, ScaledJetCoeff};
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CosHestonEngine {
    pub n_terms: usize,
    pub l_trunc: f64,
}
impl Default for CosHestonEngine {
    fn default() -> Self {
        Self {
            n_terms: 160,
            l_trunc: 12.,
        }
    }
}

pub(crate) fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0.0 && !x.has_nonzero_derivative_lanes()
}

// If v0 and the constant drift kappa*theta vanish identically, the CIR process
// stays at zero regardless of the vol-of-vol and correlation.
pub(crate) fn zero_variance<T: Real>(p: &HestonParams<T>) -> bool {
    passive_zero(p.v0) && (passive_zero(p.kappa) || passive_zero(p.theta)) && p.is_valid()
}

fn deterministic_bates<T: Real>(p: &BatesParams<T>) -> bool {
    zero_variance(&p.heston)
        && (p.lambda.val() == 0.0 || (passive_zero(p.mu_j) && p.sigma_j.val() == 0.0))
        && p.has_valid_parameters()
}

fn intrinsic<T: Real>(spot: T, strike: T, is_call: bool) -> T {
    if !spot.all_lanes_finite()
        || !strike.all_lanes_finite()
        || spot.val() < 0.0
        || strike.val() < 0.0
    {
        return T::from_f64(f64::NAN);
    }
    let gap = if is_call {
        spot - strike
    } else {
        strike - spot
    };
    gap.max_val(T::zero())
}

fn discounted_inputs<T: Real>(spot: T, rate: T, div: T, expiry: T) -> (T, T) {
    if expiry.val() == 0.0 {
        (spot, T::one())
    } else if [rate, div, expiry].iter().all(Real::all_lanes_finite) {
        (spot * (-div * expiry).exp(), (-rate * expiry).exp())
    } else {
        (T::from_f64(f64::NAN), T::one())
    }
}

pub(crate) fn gaussian_payoff<T: Real>(
    model: &impl ComplexUnitLogCharFunc<T>,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
) -> Option<impl Fn(T) -> T> {
    let sd = if expiry.val() == 0. {
        T::zero()
    } else {
        model.gaussian_total_variance(expiry)?.sqrt()
    };
    let (s, df) = discounted_inputs(spot, rate, div, expiry);
    Some(move |k: T| {
        if sd.val() == 0. || k.val() <= 0. || s.val() <= 0. {
            intrinsic(s, k * df, is_call)
        } else {
            ql_vol::black76_undiscounted(s, k * df, sd, T::one(), is_call)
        }
    })
}

// For N ~ Poisson(x), E√N = x E[1/√(N+1)]. The Gaussian integral for the
// reciprocal square root has width 1/√(1+x) after averaging over N.
fn bates_zero_vol_atm<T: Real>(s: T, sigma: T, x: T) -> T {
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    let scale = 1.0 / (1.0 + x.val()).sqrt();
    let rule = ql_math::quadrature::gauss_legendre(32);
    let (mut value, mut slope) = (0.0, 0.0);
    for (mid, radius) in [(2.0, 2.0), (14.0, 10.0)] {
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let a = -((mid + radius * node) * scale).powi(2);
            let y = x.val() * a.exp_m1();
            let weight = (y + a).exp() * (w * radius);
            value += weight;
            slope += weight * (1.0 + y);
        }
    }
    // At sigma = 0 only the first intensity derivative enters the Hessian.
    let norm = 2.0 * scale / std::f64::consts::PI.sqrt();
    let mean_root = T::from_f64(norm * value * x.val()) + (x - x.val()) * (norm * slope);
    // The zero-jump atom gives the same right curvature for calls and puts.
    s * sigma
        * (mean_root / std::f64::consts::TAU.sqrt() + sigma * (0.25 * x.val() * (-x.val()).exp()))
}

fn bates_boundary<T: Real>(
    p: &BatesParams<T>,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    call: bool,
) -> impl Fn(T) -> T + '_ {
    let (s, df) = discounted_inputs(spot, rate, div, expiry);
    let forward = spot.val() * ((rate.val() - div.val()) * expiry.val()).exp();
    move |strike| {
        let k = strike * df;
        if s.val() <= 0.0 || k.val() <= 0.0 || !s.all_lanes_finite() || !k.all_lanes_finite() {
            return intrinsic(s, k, call);
        }
        if p.lambda.val() == 0.0 && p.lambda.has_nonzero_derivative_lanes() {
            // Separate discounts can move a forward strike one ulp across the kink.
            if forward.is_finite()
                && forward.partial_cmp(&strike.val()) != s.val().partial_cmp(&k.val())
            {
                let f = spot * ((rate - div) * expiry).exp();
                return df * bates_zero_intensity(p, f, strike, expiry, call);
            }
            return bates_zero_intensity(p, s, k, expiry, call);
        }
        if p.lambda.val() > 0.0
            && p.sigma_j.has_nonzero_derivative_lanes()
            && strike.val() == forward
        {
            return bates_zero_vol_atm(s, p.sigma_j, p.lambda * expiry);
        }
        intrinsic(s, k, call)
    }
}

// At zero intensity only the zero, one and two jump terms of the Poisson
// mixture contribute through second order. Each uses the compensated forward.
fn bates_zero_intensity<T: Real>(p: &BatesParams<T>, s: T, k: T, expiry: T, call: bool) -> T {
    let x = p.lambda * expiry;
    let log_mean = p.mu_j + p.sigma_j * p.sigma_j * 0.5;
    let mean = log_mean.exp();
    let compensator = log_mean.exp_m1();
    let drift_out_of_money = if call {
        compensator.val() > 0.0
    } else {
        compensator.val() < 0.0
    };
    let f0 = s * (-x * compensator).exp();
    let f1 = f0 * mean;
    let leg = |f: T, vol: T| {
        if vol.val() > 0.0 {
            ql_vol::black76_undiscounted(f, k, vol, T::one(), call)
        } else if f.val() == k.val() && drift_out_of_money {
            T::zero()
        } else {
            intrinsic(f, k, call)
        }
    };
    let mut jumps = leg(f1, p.sigma_j);
    if T::needs_second_order() {
        // Only the one-jump conditional's right vega enters the mixed derivative.
        if p.sigma_j.val() == 0.0 && f1.val() == k.val() {
            jumps += f1 * p.sigma_j / std::f64::consts::TAU.sqrt();
        }
        jumps += x * 0.5 * leg(f1 * mean, p.sigma_j * std::f64::consts::SQRT_2);
    }
    (-x).exp() * (leg(f0, T::zero()) + x * jumps)
}

/// Integrated variance mean and log-return variance for every Heston-family COS path.
/// Keeping this in one helper prevents the single-strike, strip, and double
/// Heston implementations from drifting apart at the small-kappa boundary.
/// COS truncation widths combine exact fourth cumulants $c_4$ (from
/// `heston_exact_c4` plus compound-Poisson jump $c_4$ for Bates) with a $C^\infty$
/// Black-Scholes-compatible floor $\sqrt{c_4^2 + (c_2^2 / 4)^2}$ to avoid a
/// $\sqrt{0}$ AD singularity at $\sigma_v = 0, \lambda = 0$.
fn cir_cumulants_params<T: Real>(v0: T, theta: T, sigma_v: T, kappa: T, rho: T, t: T) -> (T, T) {
    let x = kappa * t;
    let [g1, h1, _, _, g11, h11] = crate::heston::cir_riccati_integrals(x);
    let decay = crate::short_rate::decay_integral_ratio(x);
    let mean_var = t * if x.val().abs() < 1.0 {
        v0 + (theta - v0) * x * (decay - g1)
    } else {
        theta + (v0 - theta) * decay
    };
    // Only the sigma and sigma² Riccati coefficients contribute to u².
    // In particular c2(0)=v0*T-rho*sigma*v0*T²/2+sigma²*v0*T³/12.
    let c2 = mean_var - rho * sigma_v * t * t * (v0 * g1 + x * theta * h1)
        + sigma_v * sigma_v * t * t * t * (v0 * g11 + x * theta * h11) * 0.25;
    (mean_var, c2)
}

fn return_window<T: Real>(mean: T, variance: T, c4: T, l_trunc: f64) -> (T, T) {
    // Keep the true time scale down to the deterministic boundary.
    let var = if variance.val() > 0. {
        variance
    } else {
        T::from_f64(1e-12)
    };
    let c4_proxy = var * var * 0.25;
    let c4_mag = (c4 * c4 + c4_proxy * c4_proxy).sqrt();
    let width = T::from_f64(l_trunc) * (var + c4_mag.sqrt()).sqrt();
    (mean - width, mean + width)
}

fn double_heston_cos_window<T: Real>(
    params: &DoubleHestonParams<T>,
    rate: T,
    div: T,
    expiry: T,
    l_trunc: f64,
) -> (T, T) {
    let t = expiry;
    let (mv1, c2_1) = cir_cumulants_params(
        params.factor1.v0,
        params.factor1.theta,
        params.factor1.sigma_v,
        params.factor1.kappa,
        params.factor1.rho,
        t,
    );
    let (mv2, c2_2) = cir_cumulants_params(
        params.factor2.v0,
        params.factor2.theta,
        params.factor2.sigma_v,
        params.factor2.kappa,
        params.factor2.rho,
        t,
    );
    let mean_var = mv1 + mv2;
    let c2 = c2_1 + c2_2;
    let c4 = crate::contour_and_certified_cos::heston_exact_c4(
        params.factor1.v0,
        params.factor1.theta,
        params.factor1.sigma_v,
        params.factor1.kappa,
        params.factor1.rho,
        t,
    ) + crate::contour_and_certified_cos::heston_exact_c4(
        params.factor2.v0,
        params.factor2.theta,
        params.factor2.sigma_v,
        params.factor2.kappa,
        params.factor2.rho,
        t,
    );
    let c1 = (rate - div) * t - mean_var * 0.5;
    return_window(c1, c2, c4, l_trunc)
}

fn bates_jump_cumulants<T: Real>(p: &BatesParams<T>, expiry: T) -> (T, T, T) {
    let mu2 = p.mu_j * p.mu_j;
    let sig2 = p.sigma_j * p.sigma_j;
    let c2_jump = p.lambda * (mu2 + sig2) * expiry;
    let c1_jump = p.lambda * (p.mu_j + T::one() - (p.mu_j + sig2 * 0.5).exp()) * expiry;
    let c4_jump = p.lambda
        * (mu2 * mu2 + T::from_f64(6.0) * mu2 * sig2 + T::from_f64(3.0) * sig2 * sig2)
        * expiry;
    (c2_jump, c1_jump, c4_jump)
}

// Integral of (1 - exp(x)) cos(om * (x-a)) on [a,0] at n = 0 (without the 2/width factor).
#[inline]
fn cos_put_vk_zero_unscaled<T: Real>(a: T, exp_m1: T) -> T {
    if a.val() >= 0.0 {
        return T::zero();
    }
    if a.val() > -0.5 {
        a * a * ql_math::ou_moments::decay_moment2(-a)
    } else {
        exp_m1 - a
    }
}

// Integral of (1 - exp(x)) cos(om * (x-a)) on [a,0] for n >= 1 (without the 2/width factor),
// supplied with precomputed (cos(-om * a), sin(-om * a)) from a re-anchored phasor recurrence.
#[inline]
fn cos_put_vk_phasor_unscaled<T: Real>(exp_m1: T, om: T, cos_ang: T, sin_ang: T) -> T {
    let one_minus_cos = if cos_ang.val() > 0.0 {
        (sin_ang * sin_ang) / (T::one() + cos_ang)
    } else {
        T::one() - cos_ang
    };
    (exp_m1 + one_minus_cos + sin_ang / om) / (T::one() + om * om)
}

#[inline]
fn complex_expm1_f64(w: Complex<f64>) -> Complex<f64> {
    if w.re < -0.5 {
        return w.exp() - Complex::one();
    }
    let sin_half = (w.im * 0.5).sin();
    let (sin_im, cos_im) = w.im.sin_cos();
    let re = w.re.exp_m1() * cos_im - sin_half * sin_half * 2.0;
    let im = w.re.exp() * sin_im;
    Complex::new(re, im)
}

/// Fast pure-`f64` forward + holomorphic reverse-mode adjoint kernel for single-strike
/// Heston COS pricing on first-order AD scalars (`Dual<N>` and 1st-order `TapeVar`).
/// Returns `None` on edge branches (`Dual2`, tiny `sigma_v`, high `|rho|`, small `|z|`)
/// so callers seamlessly fall back to the generic `<T>` phasor kernel.
#[allow(clippy::too_many_arguments)]
fn try_heston_cos_single_adjoint<T: Real>(
    p: &HestonParams<T>,
    n_terms: usize,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    expiry: T,
    window: (T, T),
    df_r: T,
    df_q: T,
    is_call: bool,
) -> Option<T> {
    if T::needs_second_order() || n_terms == 0 {
        return None;
    }
    let any_active = [
        p.v0, p.kappa, p.theta, p.sigma_v, p.rho, spot, strike, rate, div, expiry,
    ]
    .iter()
    .any(Real::has_nonzero_derivative_lanes);
    if !any_active {
        return None;
    }
    if !p.is_valid()
        || ![spot, strike, rate, div, expiry, window.0, window.1]
            .iter()
            .all(Real::all_lanes_finite)
        || spot.val() <= 0.0
        || strike.val() <= 0.0
        || expiry.val() <= 0.0
        || p.sigma_v.val().abs() <= 1e-4
        || p.rho.val().abs() > 0.9
        || cos_parity(spot, window)(strike.val())
    {
        return None;
    }

    let x0 = log_moneyness(spot, strike);
    let a = window.0 + x0;
    let b = window.1 + x0;
    let width = b - a;
    let av = a.val();
    let wv = width.val();
    if !(av < 0.0 && wv > 0.0 && wv.is_finite() && x0.all_lanes_finite()) {
        return None;
    }

    let v0 = p.v0.val();
    let kap = p.kappa.val();
    let theta = p.theta.val();
    let sig = p.sigma_v.val();
    let rho = p.rho.val();
    let rv = rate.val();
    let dv = div.val();
    let tau = expiry.val();
    let x0v = x0.val();

    let sig2 = sig * sig;
    let inv_sig2 = 1.0 / sig2;
    let kt = kap * theta;
    let kt_over_sig2 = kt * inv_sig2;
    let exp_m1 = av.exp_m1();
    let exp_a = exp_m1 + 1.0;
    let inv_width = 1.0 / wv;
    let d_om = std::f64::consts::PI * inv_width;

    // Combined phase angle: u * ((rate - div) * tau + (x0 - a)).
    let phase_coeff = (rv - dv) * tau + (x0v - av);
    let d_phase = d_om * phase_coeff;
    let (step_ps, step_pc) = d_phase.sin_cos();
    let d_ang = -d_om * av;
    let (step_as, step_ac) = d_ang.sin_cos();

    // n = 0 term: phi(0) = 1, phase(0) = 1, vk_0 = exp(a) - 1 - a (with smooth series near 0).
    let vk0 = cos_put_vk_zero_unscaled(av, exp_m1);
    let mut put_sum = 0.5 * vk0;
    let mut g_v0 = 0.0_f64;
    let mut g_kap = 0.0_f64;
    let mut g_theta = 0.0_f64;
    let mut g_sig = 0.0_f64;
    let mut g_sig2 = 0.0_f64;
    let mut g_rho = 0.0_f64;
    let mut g_rate = 0.0_f64;
    let mut g_div = 0.0_f64;
    let mut g_tau = 0.0_f64;
    let mut g_a = 0.5 * exp_m1;
    let mut g_width = 0.0_f64;
    let mut g_x0 = 0.0_f64;

    let mut ph_c = 1.0_f64;
    let mut ph_s = 0.0_f64;
    let mut ang_c = 1.0_f64;
    let mut ang_s = 0.0_f64;

    for n in 1..n_terms {
        let nf = n as f64;
        let u = d_om * nf;
        if n & 31 == 0 {
            let (ps, pc) = (d_phase * nf).sin_cos();
            ph_c = pc;
            ph_s = ps;
            let (as_, ac) = (d_ang * nf).sin_cos();
            ang_c = ac;
            ang_s = as_;
        } else {
            let npc = ph_c * step_pc - ph_s * step_ps;
            let nps = ph_s * step_pc + ph_c * step_ps;
            ph_c = npc;
            ph_s = nps;
            let nac = ang_c * step_ac - ang_s * step_as;
            let nas = ang_s * step_ac + ang_c * step_as;
            ang_c = nac;
            ang_s = nas;
        }

        let xi = Complex::new(kap, -rho * sig * u);
        let u2iu = Complex::new(u * u, u);
        let d2 = xi * xi + u2iu * sig2;
        let z = d2 * (tau * tau);
        if (xi.re.hypot(xi.im) * tau < 0.1 && u2iu.re.hypot(u2iu.im) * (sig2 * tau * tau) < 0.01)
            || z.re.hypot(z.im) < 1e-10
        {
            return None;
        }

        let d = d2.sqrt();
        let dot = xi.re * d.re + xi.im * d.im;
        let (r_over_sig2, inv_xpd) = if dot > 0.0 {
            let inv = Complex::one() / (xi + d);
            (-u2iu * inv, inv)
        } else {
            ((xi - d) * inv_sig2, Complex::zero())
        };
        let r = r_over_sig2 * sig2;
        let neg_dt = -d * tau;
        let expm1_neg_dt = complex_expm1_f64(neg_dt);
        let e_neg = expm1_neg_dt + Complex::one();
        let inv_2d = Complex::one() / (d * 2.0);
        let y = expm1_neg_dt * inv_2d;
        let ry = r * y;
        let omry = Complex::one() - ry;
        let inv_omry = Complex::one() / omry;
        let small_ry = ry.re.hypot(ry.im) < 0.01;

        let (a_cf, bracket_a, log_ratio, dlog_ratio_dry) = if small_ry {
            let mut lr = Complex::one();
            let mut dlr = Complex::zero();
            let mut pow = Complex::one();
            for m in 1..=14 {
                let mf = m as f64;
                let inv_mp1 = 1.0 / (mf + 1.0);
                dlr = dlr + pow * (mf * inv_mp1);
                pow = pow * ry;
                lr = lr + pow * inv_mp1;
            }
            let t_plus = Complex::from_real(tau) + y * lr * 2.0;
            (r_over_sig2 * t_plus * kt, t_plus, lr, dlr)
        } else {
            let br = r * tau - omry.ln() * 2.0;
            (br * kt_over_sig2, br, Complex::zero(), Complex::zero())
        };
        let b_cf = (u2iu * y) * inv_omry;
        let l_cf = a_cf + b_cf * v0;
        let phi_cf = l_cf.exp();
        let p_n = phi_cf * Complex::new(ph_c, ph_s);

        let one_minus_cos = if ang_c > 0.0 {
            (ang_s * ang_s) / (1.0 + ang_c)
        } else {
            1.0 - ang_c
        };
        let den = 1.0 + u * u;
        let inv_den = 1.0 / den;
        let inv_u = 1.0 / u;
        let vk_n = (exp_m1 + one_minus_cos + ang_s * inv_u) * inv_den;
        put_sum += p_n.re * vk_n;

        // Exact derivatives of vk_n w.r.t. a and u.
        let dvk_da = (exp_a - u * ang_s - ang_c) * inv_den;
        let dnum_du = -av * ang_s - (av * ang_c + ang_s * inv_u) * inv_u;
        let dvk_du = (dnum_du - 2.0 * u * vk_n) * inv_den;
        g_a += p_n.re * dvk_da;
        let mut g_u_total = p_n.re * dvk_du;

        // Holomorphic reverse-mode adjoint of Re[exp(i * u * phase_coeff + a_cf + b_cf * v0)] * vk_n.
        let bar_l = p_n * vk_n;
        let im_l = -bar_l.im;
        g_u_total += im_l * phase_coeff;
        g_rate += im_l * (u * tau);
        g_div -= im_l * (u * tau);
        g_tau += im_l * (u * (rv - dv));
        g_x0 += im_l * u;
        g_a -= im_l * u;

        g_v0 += (bar_l * b_cf).re;
        let bar_b_cf = bar_l * v0;
        let mut bar_u2iu = bar_b_cf * (y * inv_omry);
        let mut bar_y = bar_b_cf * (u2iu * inv_omry);
        let mut bar_omry = bar_b_cf * (-b_cf * inv_omry);

        let bar_ros = if small_ry {
            let bar_kt = bar_l * (r_over_sig2 * bracket_a);
            g_kap += (bar_kt * theta).re;
            g_theta += (bar_kt * kap).re;
            let bar_ros_a = bar_l * (bracket_a * kt);
            let bar_tplus = bar_l * (r_over_sig2 * kt);
            g_tau += bar_tplus.re;
            bar_y = bar_y + bar_tplus * (log_ratio * 2.0);
            let bar_ry = -bar_omry + bar_tplus * (y * dlog_ratio_dry * 2.0);
            let bar_r = bar_ry * y;
            bar_y = bar_y + bar_ry * r;
            g_sig2 += (bar_r * r_over_sig2).re;
            bar_ros_a + bar_r * sig2
        } else {
            let bar_pref = bar_l * bracket_a;
            g_kap += (bar_pref * (theta * inv_sig2)).re;
            g_theta += (bar_pref * (kap * inv_sig2)).re;
            g_sig2 -= (bar_pref * (kt_over_sig2 * inv_sig2)).re;
            let bar_br = bar_l * kt_over_sig2;
            let mut bar_r = bar_br * tau;
            g_tau += (bar_br * r).re;
            bar_omry = bar_omry + bar_br * (inv_omry * -2.0);
            let bar_ry = -bar_omry;
            bar_r = bar_r + bar_ry * y;
            bar_y = bar_y + bar_ry * r;
            g_sig2 += (bar_r * r_over_sig2).re;
            bar_r * sig2
        };

        g_tau += (bar_y * (e_neg * -0.5)).re;
        let mut bar_d = bar_y * (-(e_neg * tau + y * 2.0) * inv_2d);
        let mut bar_xi = if dot > 0.0 {
            bar_u2iu = bar_u2iu + bar_ros * (-inv_xpd);
            let bar_xpd = bar_ros * (-r_over_sig2 * inv_xpd);
            bar_d = bar_d + bar_xpd;
            bar_xpd
        } else {
            let scaled = bar_ros * inv_sig2;
            bar_d = bar_d - scaled;
            g_sig2 -= (bar_ros * (r_over_sig2 * inv_sig2)).re;
            scaled
        };

        let bar_d2 = bar_d * inv_2d;
        bar_xi = bar_xi + bar_d2 * (xi * 2.0);
        bar_u2iu = bar_u2iu + bar_d2 * sig2;
        g_sig2 += (bar_d2 * u2iu).re;

        g_u_total += bar_u2iu.re * (2.0 * u) - bar_u2iu.im;
        g_kap += bar_xi.re;
        g_rho += bar_xi.im * (sig * u);
        g_sig += bar_xi.im * (rho * u);
        g_u_total += bar_xi.im * (rho * sig);
        g_width -= g_u_total * (u * inv_width);
    }

    g_sig += g_sig2 * (2.0 * sig);
    let two_inv_width = 2.0 * inv_width;
    let put_val = put_sum * two_inv_width;
    let grad = [
        g_v0 * two_inv_width,
        g_kap * two_inv_width,
        g_theta * two_inv_width,
        g_sig * two_inv_width,
        g_rho * two_inv_width,
        g_rate * two_inv_width,
        g_div * two_inv_width,
        g_tau * two_inv_width,
        g_a * two_inv_width,
        g_width * two_inv_width - put_val * inv_width,
        g_x0 * two_inv_width,
    ];
    if !put_val.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        return None;
    }

    let inputs = [
        p.v0, p.kappa, p.theta, p.sigma_v, p.rho, rate, div, expiry, a, width, x0,
    ];
    let put_coeff = T::lift_jet2_fn(
        &inputs,
        put_val,
        |i| ScaledJetCoeff::from_f64(grad[i]),
        |_, _| ScaledJetCoeff::ZERO,
    );
    let put = strike * df_r * put_coeff;
    let out = if is_call {
        put + spot * df_q - strike * df_r
    } else {
        put
    };
    out.all_lanes_finite().then_some(out)
}

#[derive(Clone, Copy)]
pub(crate) enum CosStripTermLimit {
    RejectOver { max_terms: usize, max_work: usize },
    Clamp(usize),
}

// Outside the return window one payoff is identically zero. Use parity
// without widening the expansion or reducing resolution for other strikes.
fn cos_parity<T: Real>(spot: T, window: (T, T)) -> impl Fn(f64) -> bool {
    let (lower, upper) = if spot.val() > 0.0
        && window.0.val() < window.1.val()
        && window.0.all_lanes_finite()
        && window.1.all_lanes_finite()
    {
        let log_spot = spot.val().ln();
        (
            (log_spot + window.0.val()).exp(),
            (log_spot + window.1.val()).exp(),
        )
    } else {
        (0., f64::INFINITY)
    };
    move |strike| strike >= 0. && (strike <= lower || strike >= upper)
}

pub(crate) fn log_moneyness<T: Real>(spot: T, strike: T) -> T {
    if (spot.val() / strike.val()).is_normal() {
        (spot / strike).ln()
    } else {
        spot.ln() - strike.ln()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cos_price_single_kernel<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
    mut cf: F,
    n_terms: usize,
    spot: T,
    strike: T,
    window: (T, T),
    df_r: T,
    df_q: T,
    is_call: bool,
) -> T {
    if cos_parity(spot, window)(strike.val()) {
        // Retain the right strike derivative, -df_r for a call and zero for a put.
        return intrinsic(spot * df_q, strike * df_r, is_call);
    }
    let x0 = log_moneyness(spot, strike);
    let (a, b) = (window.0 + x0, window.1 + x0);
    let width = b - a;
    let exp_m1 = a.exp_m1();
    let inv_width = T::one() / width;
    let d_om = T::from_f64(std::f64::consts::PI) * inv_width;
    let d_phase = d_om * (x0 - a);
    let step_pc = d_phase.cos();
    let step_ps = d_phase.sin();
    let a_neg = a.val() < 0.0;
    let (d_ang, step_ac, step_as) = if a_neg {
        let da = -d_om * a;
        (da, da.cos(), da.sin())
    } else {
        (T::zero(), T::one(), T::zero())
    };
    let mut put = T::zero();
    if n_terms > 0 {
        let ph_0 = cf(Complex::zero());
        let vk_0 = cos_put_vk_zero_unscaled(a, exp_m1);
        put += (ph_0 * (vk_0 * 0.5)).re;
    }
    let mut ph_c = T::one();
    let mut ph_s = T::zero();
    let mut ang_c = T::one();
    let mut ang_s = T::zero();
    for n in 1..n_terms {
        let nf = n as f64;
        let om = d_om * nf;
        if n == 1 {
            ph_c = step_pc;
            ph_s = step_ps;
            if a_neg {
                ang_c = step_ac;
                ang_s = step_as;
            }
        } else if n & 31 == 0 {
            let p_th = d_phase * nf;
            ph_c = p_th.cos();
            ph_s = p_th.sin();
            if a_neg {
                let a_th = d_ang * nf;
                ang_c = a_th.cos();
                ang_s = a_th.sin();
            }
        } else {
            let npc = ph_c * step_pc - ph_s * step_ps;
            let nps = ph_s * step_pc + ph_c * step_ps;
            ph_c = npc;
            ph_s = nps;
            if a_neg {
                let nac = ang_c * step_ac - ang_s * step_as;
                let nas = ang_s * step_ac + ang_c * step_as;
                ang_c = nac;
                ang_s = nas;
            }
        }
        let ph_n = cf(Complex::from_real(om));
        let vk = if a_neg {
            cos_put_vk_phasor_unscaled(exp_m1, om, ang_c, ang_s)
        } else {
            T::zero()
        };
        let weighted_ph = ph_n * vk;
        put += weighted_ph.re * ph_c - weighted_ph.im * ph_s;
    }
    let put = strike * df_r * put * (inv_width * 2.0);
    if is_call {
        put + spot * df_q - strike * df_r
    } else {
        put
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cos_price_strip_kernel<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
    mut cf: F,
    n_terms: usize,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    window: (T, T),
    is_call: bool,
    limit: CosStripTermLimit,
) -> Vec<T> {
    if strikes.is_empty() {
        return Vec::new();
    }
    let parity = cos_parity(spot, window);
    let mut regular = strikes.iter().copied().filter(|k| !parity(k.val()));
    let Some(first) = regular.next() else {
        let (s, df) = discounted_inputs(spot, rate, div, expiry);
        return strikes
            .iter()
            .map(|&k| intrinsic(s, k * df, is_call))
            .collect();
    };
    let mut count = 1;
    let mut min_x0 = log_moneyness(spot, first);
    let mut max_x0 = min_x0;
    for strike in regular {
        count += 1;
        let x0 = log_moneyness(spot, strike);
        min_x0 = min_x0.min_val(x0);
        max_x0 = max_x0.max_val(x0);
    }
    // Endpoints remain in T; only the discrete work count uses primal values.
    let (a, b) = (window.0 + min_x0, window.1 + max_x0);
    let width = b - a;
    // Shifting a single return window can round its width up by an ulp.
    let required = if min_x0.val() == max_x0.val() {
        n_terms as f64
    } else {
        (n_terms as f64 * (width / (window.1 - window.0)).val()).ceil()
    };
    let n_terms = match limit {
        CosStripTermLimit::RejectOver {
            max_terms,
            max_work,
        } => {
            // Do not silently undersample an excessively wide union.
            if !required.is_finite() || required > max_terms as f64 {
                return vec![T::from_f64(f64::NAN); strikes.len()];
            }
            let n_terms = (required as usize).max(n_terms);
            if n_terms
                .checked_mul(count)
                .is_none_or(|work| work > max_work)
            {
                return vec![T::from_f64(f64::NAN); strikes.len()];
            }
            n_terms
        }
        CosStripTermLimit::Clamp(max_terms) => (required as usize).max(n_terms).min(max_terms),
    };
    let exp_m1 = a.exp_m1();
    let inv_width = T::one() / width;
    let two_inv_width = inv_width * 2.0;
    let d_om = T::from_f64(std::f64::consts::PI) * inv_width;
    let a_neg = a.val() < 0.0;
    let (d_ang, step_ac, step_as) = if a_neg {
        let da = -d_om * a;
        (da, da.cos(), da.sin())
    } else {
        (T::zero(), T::one(), T::zero())
    };
    let mut terms = Vec::with_capacity(n_terms);
    if n_terms > 0 {
        let ph_0 = cf(Complex::zero());
        let vk_0 = cos_put_vk_zero_unscaled(a, exp_m1);
        terms.push(ph_0 * (vk_0 * 0.5));
    }
    let mut ang_c = T::one();
    let mut ang_s = T::zero();
    for n in 1..n_terms {
        let nf = n as f64;
        let om = d_om * nf;
        if a_neg {
            if n == 1 {
                ang_c = step_ac;
                ang_s = step_as;
            } else if n & 31 == 0 {
                let a_th = d_ang * nf;
                ang_c = a_th.cos();
                ang_s = a_th.sin();
            } else {
                let nac = ang_c * step_ac - ang_s * step_as;
                let nas = ang_s * step_ac + ang_c * step_as;
                ang_c = nac;
                ang_s = nas;
            }
        }
        let ph_n = cf(Complex::from_real(om));
        let vk = if a_neg {
            cos_put_vk_phasor_unscaled(exp_m1, om, ang_c, ang_s)
        } else {
            T::zero()
        };
        terms.push(ph_n * vk);
    }
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    let spot_df_q = spot * df_q;
    strikes
        .iter()
        .map(|&strike| {
            if parity(strike.val()) {
                return intrinsic(spot_df_q, strike * df_r, is_call);
            }
            let x0 = log_moneyness(spot, strike);
            let d_phase = d_om * (x0 - a);
            let step_pc = d_phase.cos();
            let step_ps = d_phase.sin();
            let mut put = if terms.is_empty() {
                T::zero()
            } else {
                terms[0].re
            };
            let mut ph_c = T::one();
            let mut ph_s = T::zero();
            for (n, weighted_ph) in terms.iter().enumerate().skip(1) {
                if n == 1 {
                    ph_c = step_pc;
                    ph_s = step_ps;
                } else if n & 31 == 0 {
                    let p_th = d_phase * (n as f64);
                    ph_c = p_th.cos();
                    ph_s = p_th.sin();
                } else {
                    let npc = ph_c * step_pc - ph_s * step_ps;
                    let nps = ph_s * step_pc + ph_c * step_ps;
                    ph_c = npc;
                    ph_s = nps;
                }
                put += weighted_ph.re * ph_c - weighted_ph.im * ph_s;
            }
            let put = strike * df_r * put * two_inv_width;
            if is_call {
                put + spot_df_q - strike * df_r
            } else {
                put
            }
        })
        .collect()
}

/// Convenience entry point for callers that want a configured COS Heston
/// price without constructing an engine object.
#[allow(clippy::too_many_arguments)]
pub fn heston_cos_price<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    params: &HestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    is_call: bool,
) -> T {
    CosHestonEngine { n_terms, l_trunc }.price(params, spot, strike, rate, div, expiry, is_call)
}

impl CosHestonEngine {
    #[allow(clippy::too_many_arguments)]
    fn heston_cos_window<T: Real>(
        &self,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        rate: T,
        div: T,
        expiry: T,
        jump_variance: T,
        jump_drift: T,
        jump_c4: T,
    ) -> (T, T) {
        let t = expiry;
        let (mean_var, c2) = cir_cumulants_params(v0, theta, sigma_v, kappa, rho, t);
        let c4 =
            crate::contour_and_certified_cos::heston_exact_c4(v0, theta, sigma_v, kappa, rho, t)
                + jump_c4;
        let c1 = (rate - div) * t - mean_var * 0.5 + jump_drift;
        return_window(c1, c2 + jump_variance, c4, self.l_trunc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        if let Some(price) = gaussian_payoff(p, spot, rate, div, expiry, is_call) {
            return price(strike);
        }
        if expiry.val() == 0.0 {
            return intrinsic(spot, strike, is_call);
        }
        let window = self.heston_cos_window(
            p.v0,
            p.theta,
            p.sigma_v,
            p.kappa,
            p.rho,
            rate,
            div,
            expiry,
            T::zero(),
            T::zero(),
            T::zero(),
        );
        let df_r = (-rate * expiry).exp();
        let df_q = (-div * expiry).exp();
        if let Some(fast) = try_heston_cos_single_adjoint(
            p,
            self.n_terms,
            spot,
            strike,
            rate,
            div,
            expiry,
            window,
            df_r,
            df_q,
            is_call,
        ) {
            return fast;
        }
        cos_price_single_kernel(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            self.n_terms,
            spot,
            strike,
            window,
            df_r,
            df_q,
            is_call,
        )
    }
    /// With absorbing zero variance and active zero jump intensity, derivatives
    /// use the limit as intensity increases. At an ATM kink the compensating
    /// drift selects that side for the spot, strike and rate derivatives too.
    /// The mixed derivative with zero jump volatility uses its right derivative
    /// after taking the intensity limit.
    /// With positive intensity, passive zero jump mean and active zero jump
    /// volatility, the right ATM volatility derivatives require fixed F = K
    /// in every lane, as in [`ql_vol::black76_undiscounted`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_bates<T: Real>(
        &self,
        p: &BatesParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        if expiry.val() > 0.0 && deterministic_bates(p) {
            return bates_boundary(p, spot, rate, div, expiry, is_call)(strike);
        }
        if let Some(price) = gaussian_payoff(p, spot, rate, div, expiry, is_call) {
            return price(strike);
        }
        let (jump_variance, jump_drift, jump_c4) = bates_jump_cumulants(p, expiry);
        self.price_single_impl_with_c4(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.heston.v0,
            p.heston.theta,
            p.heston.sigma_v,
            p.heston.kappa,
            p.heston.rho,
            spot,
            rate,
            div,
            expiry,
            strike,
            is_call,
            jump_variance,
            jump_drift,
            jump_c4,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price_strikes<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
    ) -> Vec<T> {
        if let Some(price) = gaussian_payoff(p, spot, rate, div, expiry, is_call) {
            return strikes.iter().copied().map(price).collect();
        }
        self.price_impl(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.v0,
            p.theta,
            p.sigma_v,
            p.kappa,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
        )
    }
    /// Uses the same boundary derivative conventions as [`Self::price_bates`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_bates_strikes<T: Real>(
        &self,
        p: &BatesParams<T>,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
    ) -> Vec<T> {
        if expiry.val() > 0.0 && deterministic_bates(p) {
            return strikes
                .iter()
                .copied()
                .map(bates_boundary(p, spot, rate, div, expiry, is_call))
                .collect();
        }
        if let Some(price) = gaussian_payoff(p, spot, rate, div, expiry, is_call) {
            return strikes.iter().copied().map(price).collect();
        }
        let (jump_variance, jump_drift, jump_c4) = bates_jump_cumulants(p, expiry);
        self.price_impl_with_c4(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.heston.v0,
            p.heston.theta,
            p.heston.sigma_v,
            p.heston.kappa,
            p.heston.rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            jump_variance,
            jump_drift,
            jump_c4,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_impl<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
    ) -> Vec<T> {
        self.price_impl_extra(
            cf,
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            T::zero(),
            T::zero(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_impl_extra<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
        jump_variance: T,
        jump_drift: T,
    ) -> Vec<T> {
        self.price_impl_with_c4(
            cf,
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            jump_variance,
            jump_drift,
            T::zero(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn price_impl_with_c4<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        mut cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
        jump_variance: T,
        jump_drift: T,
        jump_c4: T,
    ) -> Vec<T> {
        if expiry.val() == 0.0 {
            return strikes
                .iter()
                .map(|&k| intrinsic(spot, k, is_call))
                .collect();
        }
        if strikes.len() == 1 {
            return vec![self.price_single_impl_with_c4(
                cf,
                v0,
                theta,
                sigma_v,
                kappa,
                rho,
                spot,
                rate,
                div,
                expiry,
                strikes[0],
                is_call,
                jump_variance,
                jump_drift,
                jump_c4,
            )];
        }
        let window = self.heston_cos_window(
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            rate,
            div,
            expiry,
            jump_variance,
            jump_drift,
            jump_c4,
        );
        cos_price_strip_kernel(
            &mut cf,
            self.n_terms,
            spot,
            strikes,
            rate,
            div,
            expiry,
            window,
            is_call,
            CosStripTermLimit::RejectOver {
                max_terms: 65_536,
                max_work: 16_777_216,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_single_impl_extra<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strike: T,
        is_call: bool,
        jump_variance: T,
        jump_drift: T,
    ) -> T {
        self.price_single_impl_with_c4(
            cf,
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            spot,
            rate,
            div,
            expiry,
            strike,
            is_call,
            jump_variance,
            jump_drift,
            T::zero(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn price_single_impl_with_c4<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        mut cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strike: T,
        is_call: bool,
        jump_variance: T,
        jump_drift: T,
        jump_c4: T,
    ) -> T {
        if expiry.val() == 0.0 {
            return intrinsic(spot, strike, is_call);
        }
        let window = self.heston_cos_window(
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            rate,
            div,
            expiry,
            jump_variance,
            jump_drift,
            jump_c4,
        );
        let df_r = (-rate * expiry).exp();
        let df_q = (-div * expiry).exp();
        cos_price_single_kernel(
            &mut cf,
            self.n_terms,
            spot,
            strike,
            window,
            df_r,
            df_q,
            is_call,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn double_heston_cos_price<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    params: &DoubleHestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    is_call: bool,
) -> T {
    if let Some(price) = gaussian_payoff(params, spot, rate, div, expiry, is_call) {
        return price(strike);
    }
    let window = double_heston_cos_window(params, rate, div, expiry, l_trunc);
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    cos_price_single_kernel(
        |u| params.char_func_unit_spot(u, rate, div, expiry),
        n_terms,
        spot,
        strike,
        window,
        df_r,
        df_q,
        is_call,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn double_heston_cos_strip_prices<T: Real>(
    spot: T,
    strikes: &[T],
    expiry: T,
    rate: T,
    div: T,
    params: &DoubleHestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    is_call: bool,
) -> Vec<T> {
    if let Some(price) = gaussian_payoff(params, spot, rate, div, expiry, is_call) {
        return strikes.iter().copied().map(price).collect();
    }
    let window = double_heston_cos_window(params, rate, div, expiry, l_trunc);
    cos_price_strip_kernel(
        |u| params.char_func_unit_spot(u, rate, div, expiry),
        n_terms,
        spot,
        strikes,
        rate,
        div,
        expiry,
        window,
        is_call,
        CosStripTermLimit::RejectOver {
            max_terms: 65_536,
            max_work: 16_777_216,
        },
    )
}
