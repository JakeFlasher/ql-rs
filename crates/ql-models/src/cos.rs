use crate::{BatesParams, Complex, ComplexUnitLogCharFunc, DoubleHestonParams, HestonParams};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::cos_put_vk_zero_unscaled;
pub(crate) use ql_math::scaled_math::log_ratio as log_moneyness;
mod expansion;
mod market;
pub(crate) use expansion::{CosExpansion, CosStripTermLimit, weighted_projection};
pub(crate) use market::CosMarket;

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

pub(crate) fn gaussian_payoff<T: Real>(
    model: &impl ComplexUnitLogCharFunc<T>,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
) -> Option<impl Fn(T) -> T> {
    let variance = if expiry.val() == 0. {
        T::zero()
    } else {
        model.gaussian_total_variance(expiry)?
    };
    Some(gaussian_payoff_for_variance(
        variance, spot, rate, div, expiry, is_call,
    ))
}

pub(crate) fn gaussian_payoff_for_variance<T: Real>(
    variance: T,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
) -> impl Fn(T) -> T {
    let market = CosMarket::new(spot, rate, div, expiry, is_call);
    let sd = variance.sqrt();
    move |k| market.gaussian(k, sd)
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

// At ξ = 0 the conditional price is Black. Keep the two Riccati
// derivatives in ξ, including the mixed derivatives with the Black inputs.
pub(crate) fn heston_gaussian<T: Real>(
    p: &HestonParams<T>,
    market: CosMarket<T>,
) -> Option<impl Fn(T) -> T> {
    let mut base = *p;
    if p.sigma_v.val() == 0. && p.is_valid() && !T::has_nested_derivatives() {
        base.sigma_v = T::zero();
    }
    let variance = if market.expiry.val() == 0. {
        T::zero()
    } else {
        base.gaussian_total_variance(market.expiry)?
    };
    Some(gaussian_at_variance(*p, variance, market))
}

pub(crate) fn gaussian_at_variance<T: Real>(
    h: HestonParams<T>,
    variance: T,
    market: CosMarket<T>,
) -> impl Fn(T) -> T {
    let sd = variance.sqrt();
    let correction =
        (variance.val() > 0. && !zero_variance(&h) && h.sigma_v.has_nonzero_derivative_lanes())
            .then(|| zero_vov_correction(h, market.expiry));
    move |k: T| {
        let pv = market.gaussian(k, sd);
        let Some(f) = &correction else { return pv };
        let (asset, cash, _) = market.prepaid(k);
        if asset.val() <= 0. || cash.val() <= 0. {
            return pv;
        }
        pv + f(asset, market.log_fk(k), sd)
    }
}

// For D=d/d(log F), G=D(D-1)Black/2 the derivatives entering the
// perturbation are D^n G = G He_n(s-d1)/s^n, with s the total deviation.
// Scale each coefficient before applying the caller's derivative seeds.
fn zero_vov_correction<T: Real>(p: HestonParams<T>, t: T) -> impl Fn(T, T, T) -> T {
    let x = p.kappa * t;
    let [g1, h1, g2, h2, g11, h11] = crate::heston::cir_riccati_integrals(x);
    let exposure = |g: T, h: T| p.v0 * g + x * p.theta * h;
    let a = p.rho * t * t * exposure(g1, h1);
    let b = p.rho * p.rho * t * t * t * exposure(g2, h2);
    let c = t * t * t * exposure(g11, h11);
    move |asset: T, log_fk: T, sd: T| {
        if asset.val() <= 0. || !log_fk.val().is_finite() || sd.val() <= 0. {
            return T::zero();
        }
        if T::has_nested_derivatives() {
            let z = log_fk / sd + sd * 0.5;
            let y = sd - z;
            let h2 = y * y - 1.;
            let h3 = y * h2 - y * 2.;
            let h4 = y * h3 - h2 * 3.;
            let alpha = a / sd / sd;
            let term = b / sd / sd * h2
                + (c / sd / sd * (h2 - y * sd) + alpha * alpha * (h4 - h3 * sd)) * 0.25;
            return p.sigma_v * asset * z.norm_pdf() * 0.5 * (alpha * y + p.sigma_v / sd * term);
        }
        let w = ScaledJetCoeff::from_f64;
        let s = sd.val();
        let m = log_fk.val() / s;
        let (z, y) = (m + 0.5 * s, 0.5 * s - m);
        let density =
            ScaledJetCoeff::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * z * z);
        if density.is_zero() {
            return T::zero();
        }
        let alpha = w(a.val()) / s / s;
        let g = density * asset.val() * 0.5;
        let h2 = y * y - 1.;
        let h3 = y * h2 - y * 2.;
        let h4 = y * h3 - h2 * 3.;
        let second =
            w(b.val()) * h2 + (w(c.val()) * (h2 - y * s) + alpha * a.val() * (h4 - h3 * s)) * 0.25;
        // The correction vanishes at zero. Only the ξ row and column
        // of its Hessian can be nonzero.
        let slope = g * alpha * y;
        let row = [
            g * 2. * second / s / s / s,
            density * 0.5 * alpha * y,
            -g * alpha * (1. + z * y) / s,
            g * alpha * (z - 2. * y - z * y * y) / s,
            g * y / s / s,
        ];
        T::lift_jet2_fn(
            &[p.sigma_v, asset, log_fk, sd, a],
            0.,
            |i| if i == 0 { slope } else { ScaledJetCoeff::ZERO },
            |i, j| {
                if i == 0 || j == 0 {
                    row[i + j]
                } else {
                    ScaledJetCoeff::ZERO
                }
            },
        )
    }
}

// Conditioning on the jump count resolves the atom at zero jumps and the
// narrow conditional Gaussians that a single Fourier grid cannot resolve.
pub(crate) fn bates_analytic_payoff<T: Real>(
    p: &BatesParams<T>,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    call: bool,
) -> Option<impl Fn(T) -> T + '_> {
    let mut base = p.heston;
    if base.sigma_v.val() == 0. {
        base.sigma_v = T::zero();
    }
    let variance = if expiry.val() == 0. {
        T::zero()
    } else {
        if !p.has_valid_parameters() {
            return None;
        }
        base.gaussian_total_variance(expiry)?
    };
    let market = CosMarket::new(spot, rate, div, expiry, call);
    let boundary = expiry.val() > 0. && deterministic_bates(p);
    let no_jumps = passive_zero(p.lambda) || (passive_zero(p.mu_j) && passive_zero(p.sigma_j));
    let gaussian = (!boundary && (expiry.val() == 0. || no_jumps))
        .then(|| gaussian_at_variance(p.heston, variance, market));
    let mut terms = Vec::new();
    let mut correction = None;
    if !boundary && gaussian.is_none() {
        let count = p.lambda * expiry;
        if count.val() < 0. || !count.all_lanes_finite() {
            return None;
        }
        let jump_var = p.sigma_j * p.sigma_j;
        let log_mean = p.mu_j + jump_var * 0.5;
        let mean = log_mean.exp();
        let tilted = count * mean;
        let peak = count.val().max(tilted.val());
        // The recursion starts at zero jumps. Use the transform when either
        // seed would underflow, even for an otherwise finite intensity.
        if !tilted.all_lanes_finite() || peak > -f64::MIN_POSITIVE.ln() {
            return None;
        }
        if variance.val() > 0. && p.heston.sigma_v.has_nonzero_derivative_lanes() {
            correction = Some(zero_vov_correction(p.heston, expiry));
        }
        // Both Poisson weights vanish at zero intensity. Factor out their
        // common power before pricing so Black still sees a finite F/K.
        let (da, dk, factor) = if peak >= 1. {
            (tilted, count, T::one())
        } else if log_mean.val() <= 0. {
            (mean, T::one(), count)
        } else {
            (T::one(), (-log_mean).exp(), tilted)
        };
        let compensation = -count * log_mean.exp_m1();
        let (mut wa, mut wk) = ((-tilted).exp(), (-count).exp());
        let mut common = T::one();
        for n in 0.. {
            let sd = if variance.val() == 0. {
                p.sigma_j * (n as f64).sqrt()
            } else {
                (variance + jump_var * n as f64).sqrt()
            };
            terms.push((wa, wk, sd, common, compensation + log_mean * (n as f64)));
            let mass = common.val() * wa.val().max(wk.val());
            if n >= 2 && n as f64 > peak && mass < f64::EPSILON * f64::EPSILON {
                break;
            }
            wa *= da / (n + 1) as f64;
            wk *= dk / (n + 1) as f64;
            common *= factor;
        }
    }
    Some(move |k: T| {
        if let Some(price) = &gaussian {
            return price(k);
        }
        let (s, k, gap) = market.prepaid(k);
        if s.val() <= 0. || k.val() <= 0. || !s.all_lanes_finite() || !k.all_lanes_finite() {
            return intrinsic(s, k, call);
        }
        if boundary {
            if p.lambda.val() == 0. && p.lambda.has_nonzero_derivative_lanes() {
                return bates_zero_intensity(p, s, k, gap, expiry, call);
            }
            if p.lambda.val() > 0. && p.sigma_j.has_nonzero_derivative_lanes() && gap.val() == 0. {
                return bates_zero_vol_atm(s, p.sigma_j, p.lambda * expiry);
            }
            return (if call { gap } else { -gap }).max_val(T::zero());
        }
        terms
            .iter()
            .fold(T::zero(), |sum, &(wa, wk, sd, weight, shift)| {
                let (asset, cash) = (s * wa, k * wk);
                // Recover the conditional gap before the two Poisson weights
                // round together, including the zero-jump atom.
                let d = if shift.val().abs() < 0.5 {
                    s.mul_add(shift.exp_m1(), gap) * wk
                } else {
                    asset - cash
                };
                let price = ql_vol::black76_with_difference(asset, cash, d, sd, T::one(), call);
                let extra = correction.as_ref().map_or_else(T::zero, |f| {
                    let x = if d.val().abs() < 0.5 * cash.val() {
                        (d / cash).ln_1p()
                    } else {
                        log_moneyness(asset, cash)
                    };
                    f(asset, x, sd)
                });
                sum + weight * price + weight * extra
            })
    })
}

// At zero intensity only the zero, one and two jump terms of the Poisson
// mixture contribute through second order. Each uses the compensated forward.
fn bates_zero_intensity<T: Real>(
    p: &BatesParams<T>,
    s: T,
    k: T,
    gap: T,
    expiry: T,
    call: bool,
) -> T {
    let x = p.lambda * expiry;
    let log_mean = p.mu_j + p.sigma_j * p.sigma_j * 0.5;
    let compensator = log_mean.exp_m1();
    let drift_out_of_money = if call {
        compensator.val() > 0.0
    } else {
        compensator.val() < 0.0
    };
    let leg = |n: f64, vol: T| {
        let shift = log_mean * n - x * compensator;
        let f = s * shift.exp();
        let d = if shift.val().abs() < 0.5 {
            s.mul_add(shift.exp_m1(), gap)
        } else {
            f - k
        };
        if vol.val() > 0. {
            ql_vol::black76_with_difference(f, k, d, vol, T::one(), call)
        } else {
            let mut intrinsic = if d.val() == 0. && drift_out_of_money {
                T::zero()
            } else {
                (if call { d } else { -d }).max_val(T::zero())
            };
            // Only the one-jump conditional's right vega enters the mixed derivative.
            if T::needs_second_order() && n == 1. && d.val() == 0. {
                intrinsic += f * vol / std::f64::consts::TAU.sqrt();
            }
            intrinsic
        }
    };
    let mut jumps = leg(1., p.sigma_j);
    if T::needs_second_order() {
        jumps += x * 0.5 * leg(2., p.sigma_j * std::f64::consts::SQRT_2);
    }
    (-x).exp() * (leg(0., T::zero()) + x * jumps)
}

/// Integrated variance mean and log-return variance for every Heston-family COS path.
/// Keeping this in one helper prevents the single-strike, strip, and double
/// Heston implementations from drifting apart at the small-kappa boundary.
/// COS truncation widths combine exact fourth cumulants $c_4$ (from
/// `heston_exact_c4` plus compound-Poisson jump $c_4$ for Bates) with a $C^\infty$
/// Black-Scholes-compatible floor $\sqrt{c_4^2 + (c_2^2 / 4)^2}$ to avoid a
/// $\sqrt{0}$ AD singularity at $\sigma_v = 0, \lambda = 0$.
fn cir_cumulants<T: Real>(p: &HestonParams<T>, t: T) -> (T, T, T) {
    let HestonParams {
        v0,
        theta,
        sigma_v,
        kappa,
        rho,
    } = *p;
    let x = kappa * t;
    let [g1, h1, _, _, g11, h11] = crate::heston::cir_riccati_integrals(x);
    let mean_var = t * crate::heston::mean_reverting_average(v0, theta, x);
    // Only the sigma and sigma² Riccati coefficients contribute to u².
    // In particular c2(0)=v0*T-rho*sigma*v0*T²/2+sigma²*v0*T³/12.
    let c2 = mean_var - rho * sigma_v * t * t * (v0 * g1 + x * theta * h1)
        + sigma_v * sigma_v * t * t * t * (v0 * g11 + x * theta * h11) * 0.25;
    let c4 = crate::contour_and_certified_cos::heston_exact_c4(v0, theta, sigma_v, kappa, rho, t);
    (-mean_var * 0.5, c2, c4)
}

pub(crate) fn return_window<T: Real>(mean: T, variance: T, c4: T, l_trunc: f64) -> (T, T) {
    let width = return_half_width(variance, c4, l_trunc);
    (mean - width, mean + width)
}

fn return_half_width<T: Real>(variance: T, c4: T, l_trunc: f64) -> T {
    // Keep the true time scale down to the deterministic boundary.
    let var = if variance.val() > 0. {
        variance
    } else {
        T::from_f64(1e-12)
    };
    // Normalize before taking fourth powers so very short tenors keep
    // the same shape as the unit-variance window.
    let scale = var.val().max(c4.val().abs().sqrt());
    let u = var / scale;
    let v = c4 / scale / scale;
    let proxy = u * u * 0.25;
    ((u + (v * v + proxy * proxy).sqrt().sqrt()) * scale).sqrt() * l_trunc
}

fn double_heston_cos_window<T: Real>(
    params: &DoubleHestonParams<T>,
    expiry: T,
    l_trunc: f64,
) -> (T, T) {
    let (a, b, c) = cir_cumulants(&params.factor1, expiry);
    let (d, e, f) = cir_cumulants(&params.factor2, expiry);
    return_window(a + d, b + e, c + f, l_trunc)
}

fn bates_jump_cumulants<T: Real>(p: &BatesParams<T>, expiry: T) -> (T, T, T) {
    let [drift, variance, _, fourth] =
        crate::heston::merton_jump_cumulants(p.mu_j, p.sigma_j, p.lambda * expiry);
    (drift, variance, fourth)
}

/// Fast pure-`f64` forward + holomorphic reverse-mode adjoint kernel for single-strike
/// Heston COS pricing on first-order AD scalars (`Dual<N>` and 1st-order `TapeVar`).
/// Returns `None` on edge branches (`Dual2`, tiny `sigma_v`, high `|rho|`, small `|z|`)
/// so callers seamlessly fall back to the generic `<T>` phasor kernel.
fn try_heston_cos_single_adjoint<T: Real>(
    p: &HestonParams<T>,
    n_terms: usize,
    expiry: T,
    a: T,
    width: T,
    phase_coeff: T,
) -> Option<T> {
    if T::needs_second_order()
        || n_terms == 0
        || p.sigma_v.val().abs() <= 1e-4
        || p.rho.val().abs() > 0.9
    {
        return None;
    }
    let inv_width = T::one() / width;
    let step = T::from_f64(std::f64::consts::PI) * inv_width;
    let angle = -step * a;
    let phase = step * phase_coeff;
    let inputs = [
        p.v0, p.kappa, p.theta, p.sigma_v, p.rho, expiry, a, step, angle, phase,
    ];
    if !p.is_valid()
        || !inputs.iter().any(Real::has_nonzero_derivative_lanes)
        || !inputs.iter().all(Real::all_lanes_finite)
        || expiry.val() <= 0.
        || a.val() >= 0.
        || width.val() <= 0.
    {
        return None;
    }
    let av = a.val();
    let v0 = p.v0.val();
    let kap = p.kappa.val();
    let theta = p.theta.val();
    let sig = p.sigma_v.val();
    let rho = p.rho.val();
    let tau = expiry.val();

    let sig2 = sig * sig;
    let inv_sig2 = 1.0 / sig2;
    let kt = kap * theta;
    let kt_over_sig2 = kt * inv_sig2;
    let exp_m1 = av.exp_m1();
    let exp_a = av.exp();
    let (d_om, d_phase, d_ang) = (step.val(), phase.val(), angle.val());
    let (step_ps, step_pc) = d_phase.sin_cos();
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
    let mut g_tau = 0.0_f64;
    let mut g_a = 0.5 * exp_m1;
    let mut g_step = 0.0_f64;
    let mut g_angle = 0.0_f64;
    let mut g_phase = 0.0_f64;

    let mut ph_c = 1.0_f64;
    let mut ph_s = 0.0_f64;
    let mut ang_c = 1.0_f64;
    let mut ang_s = 0.0_f64;

    for n in 1..n_terms {
        let nf = n as f64;
        let u = d_om * nf;
        crate::contour_and_certified_cos::step_phasor_32(
            n, d_phase, step_pc, step_ps, &mut ph_c, &mut ph_s,
        );
        crate::contour_and_certified_cos::step_phasor_32(
            n, d_ang, step_ac, step_as, &mut ang_c, &mut ang_s,
        );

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
        let expm1_neg_dt = crate::heston::complex_expm1(neg_dt);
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

        let vk_n = ql_math::cos_put_vk_phasor_unscaled(exp_m1, u, ang_c, ang_s);
        put_sum += p_n.re * vk_n;

        // Differentiate the two angular steps separately. A common move
        // of a and width otherwise produces two large cancelling terms.
        let adj = p_n.re / (1. + u * u);
        g_a += adj * exp_a;
        g_angle += adj * (ang_s + ang_c / u) * nf;
        let mut g_u_total = -adj * (ang_s / (u * u) + 2. * u * vk_n);
        let bar_l = p_n * vk_n;
        g_phase -= bar_l.im * nf;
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
        g_step += g_u_total * nf;
    }

    g_sig += g_sig2 * (2.0 * sig);
    let grad = [
        g_v0, g_kap, g_theta, g_sig, g_rho, g_tau, g_a, g_step, g_angle, g_phase,
    ];
    if !put_sum.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        return None;
    }
    let put_coeff = T::lift_jet2_fn(
        &inputs,
        put_sum,
        |i| ScaledJetCoeff::from_f64(grad[i]),
        |_, _| ScaledJetCoeff::ZERO,
    ) * (inv_width * 2.);
    put_coeff.all_lanes_finite().then_some(put_coeff)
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
    pub(crate) fn expansion<T: Real>(
        &self,
        market: CosMarket<T>,
        p: &HestonParams<T>,
        extra: (T, T, T),
    ) -> CosExpansion<T> {
        self.jump_expansion(market, p, extra, false)
    }

    pub(crate) fn jump_expansion<T: Real>(
        &self,
        market: CosMarket<T>,
        p: &HestonParams<T>,
        extra: (T, T, T),
        kou: bool,
    ) -> CosExpansion<T> {
        let (c1, c2, c4) = cir_cumulants(p, market.expiry);
        let (mean, var) = (c1 + extra.0, c2 + extra.1);
        let width = return_half_width(var, c4 + extra.2, self.l_trunc);
        let mut engine = *self;
        if kou {
            // A rare exponential jump can substantially widen the window.
            // Keep the original frequency resolution up to the work limit.
            let base = return_half_width(var.val(), c4.val(), self.l_trunc);
            let terms = (self.n_terms as f64 * (width.val() / base)).ceil() as usize;
            engine.n_terms = terms.clamp(self.n_terms, 65_536);
        }
        CosExpansion::new(&engine, market, (mean - width, mean + width))
    }
    pub(crate) fn heston_expansion<T: Real>(
        &self,
        market: CosMarket<T>,
        p: &HestonParams<T>,
    ) -> CosExpansion<T> {
        self.expansion(market, p, (T::zero(), T::zero(), T::zero()))
    }

    /// The cumulant-based log-return interval used for a single Heston factor.
    /// This estimates the integration range. It does not bound the tail error.
    pub fn log_return_window<T: Real>(
        &self,
        p: &HestonParams<T>,
        rate: T,
        div: T,
        expiry: T,
    ) -> (T, T) {
        let (c1, c2, c4) = cir_cumulants(p, expiry);
        return_window((rate - div) * expiry + c1, c2, c4, self.l_trunc)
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
        let market = CosMarket::new(spot, rate, div, expiry, is_call);
        if let Some(price) = heston_gaussian(p, market) {
            return price(strike);
        }
        self.heston_expansion(market, p).single(
            strike,
            |u| p.char_func_unit_forward(u, expiry),
            Some(p),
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
        if let Some(price) = bates_analytic_payoff(p, spot, rate, div, expiry, is_call) {
            return price(strike);
        }
        let market = CosMarket::new(spot, rate, div, expiry, is_call);
        self.expansion(market, &p.heston, bates_jump_cumulants(p, expiry))
            .single(strike, |u| p.char_func_unit_forward(u, expiry), None)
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
        let market = CosMarket::new(spot, rate, div, expiry, is_call);
        if let Some(price) = heston_gaussian(p, market) {
            return strikes.iter().copied().map(price).collect();
        }
        self.heston_expansion(market, p).strip(
            strikes,
            |u| p.char_func_unit_forward(u, expiry),
            CosStripTermLimit::STANDARD,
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
        if let Some(price) = bates_analytic_payoff(p, spot, rate, div, expiry, is_call) {
            return strikes.iter().copied().map(price).collect();
        }
        let market = CosMarket::new(spot, rate, div, expiry, is_call);
        self.expansion(market, &p.heston, bates_jump_cumulants(p, expiry))
            .strip(
                strikes,
                |u| p.char_func_unit_forward(u, expiry),
                CosStripTermLimit::STANDARD,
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
    let window = double_heston_cos_window(params, expiry, l_trunc);
    let market = CosMarket::new(spot, rate, div, expiry, is_call);
    CosExpansion::new(&CosHestonEngine { n_terms, l_trunc }, market, window).single(
        strike,
        |u| params.char_func_unit_forward(u, expiry),
        None,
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
    let window = double_heston_cos_window(params, expiry, l_trunc);
    let market = CosMarket::new(spot, rate, div, expiry, is_call);
    CosExpansion::new(&CosHestonEngine { n_terms, l_trunc }, market, window).strip(
        strikes,
        |u| params.char_func_unit_forward(u, expiry),
        CosStripTermLimit::STANDARD,
    )
}
