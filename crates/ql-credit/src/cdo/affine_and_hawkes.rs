//! Dynamic stochastic-intensity, affine jump-diffusion, Hawkes self-exciting
//! contagion, latent-frailty, local-intensity, and Markov-chain CDO models.

use crate::dated_affine_survival::weighted_exp;
use crate::hawkes_dynamic_contagion::{ComplexOps, HResult, HawkesComplex, relax_intensity};
use crate::markov_loss_smile::{BirthWeights, birth_weights, tranche_layer_loss};
use crate::structural_and_migration::discounted_fraction;
use crate::{
    HawkesContagionParams, HawkesFourierConfig, HawkesJumpDistribution,
    hawkes_expected_tranche_losses_batch,
};
use crate::{MAX_MARKOV_POOL_SIZE, MAX_MARKOV_TIME_STEPS, MarkovLossSmileError};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::{
    decay_moment2, decay_ratio, lift_maclaurin, log_ratio, mean_reverting_average,
};
use ql_math::probabilist_gauss_hermite;
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

/// Specification for the Duffie & Garleanu (2001, FAJ) / Schönbucher (2003, Ch. 10)
/// Basic Affine Jump-Diffusion (BAJD) correlated default intensity CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieGarleanuAffineJumpCdoSpec<T: Real> {
    /// Initial common sector default intensity $\lambda_{c,0} \ge 0$.
    pub initial_common_intensity_lambda_c0: T,
    /// Common intensity mean-reversion speed $\kappa_c \ge 0$.
    pub common_reversion_speed_kappa_c: T,
    /// Common intensity long-run diffusive level $\theta_c \ge 0$.
    pub common_long_run_theta_c: T,
    /// Feller square-root volatility $\sigma_c \ge 0$ of common intensity.
    pub common_feller_volatility_sigma_c: T,
    /// Arrival rate $\mu_J \ge 0$ of sector-wide positive exponential intensity jumps.
    pub common_jump_arrival_rate_mu_j: T,
    /// Mean jump size $\eta_J \ge 0$ of sector-wide intensity jumps.
    pub common_mean_jump_size_eta_j: T,
    /// Idiosyncratic baseline hazard rate $\lambda_{\text{id}} \ge 0$.
    pub idiosyncratic_intensity_lambda_id: T,
    /// Loss given default $\text{LGD} \in [0, 1]$.
    pub loss_given_default_lgd: T,
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point_ka: T,
    /// Tranche detachment point $K_D \in (K_A, 1]$.
    pub detachment_point_kd: T,
    /// Continuous OIS risk-free discount rate $r$.
    pub risk_free_rate_r: T,
    /// Tranche maturity $T \ge 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Duffie-Garleanu Basic Affine Jump-Diffusion CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieGarleanuAffineJumpCdoAnalytics<T: Real> {
    /// Single-name survival probability $Q_1(T) = \mathbb{P}(\tau_i > T)$.
    pub single_name_survival_probability: T,
    /// Pairwise joint survival probability $Q_2(T) = \mathbb{P}(\tau_i > T, \tau_j > T)$.
    pub pairwise_joint_survival_probability: T,
    /// Implied Lucas (1995) pairwise default event correlation $\rho_{\text{def}}(T)$.
    pub implied_default_event_correlation: T,
    /// Discounted expected tranche loss PV per unit tranche notional.
    pub tranche_expected_loss_pv: T,
}

// (x - ln(1+x))/x², including the first two derivatives at x=0.
fn log_remainder<T: Real>(x: T) -> T {
    if x.val().abs() > 0.1 {
        return (T::one() - log_ratio(x)) / x;
    }
    const SERIES: [f64; 20] = {
        let mut c = [0.; 20];
        let mut n = 0;
        while n < c.len() {
            c[n] = if n % 2 == 0 { 1. } else { -1. } / (n + 2) as f64;
            n += 1;
        }
        c
    };
    lift_maclaurin(x, &SERIES)
}

// Integral of B/(1 + a B) for the unit CIR loading B. Set
// D=(1-exp(-g t))/g, h=(k+g)/2+a. Then B/(1+aB)=D/(1+(h-g)D).
// The closed form (t - D log_ratio((h-g)D))/h stays regular at h=g.
// Near (k, sigma) = (0, 0) with active lanes, integrate smooth CIR Riccati
// loadings directly so all AD orders remain regular across the origin.
fn jump_integral<T: Real>(k: T, sigma: T, t: T, a: T) -> T {
    if k.val() == 0.
        && sigma.val() == 0.
        && !k.has_nonzero_derivative_lanes()
        && !sigma.has_nonzero_derivative_lanes()
    {
        return t * t * log_remainder(a * t);
    }
    if k.val().hypot(sigma.val()) * t.val() < 1e-3 {
        let gl = gauss_legendre(16);
        let c = a.val() * t.val();
        if !c.is_finite() || c > 1e300 {
            return T::from_f64(f64::NAN);
        }
        let mut sum = T::zero();
        if c > 0.25 {
            let alpha = c.ln_1p();
            let panels = (alpha / 3.0).ceil().max(1.0) as usize;
            let inv_p = 1.0 / panels as f64;
            for panel in 0..panels {
                let mid = (panel as f64 + 0.5) * inv_p;
                let half = 0.5 * inv_p;
                for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
                    let s = mid + half * x;
                    let u = t * ((alpha * s).exp_m1() / c);
                    let Ok(cir) = ql_math::cir_riccati(k, sigma, u) else {
                        return T::from_f64(f64::NAN);
                    };
                    let jac = alpha * (alpha * s).exp() / c;
                    sum += (cir.b / (T::one() + a * cir.b)) * (half * w * jac);
                }
            }
        } else {
            for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
                let u = t * (0.5 * (1.0 + x));
                let Ok(cir) = ql_math::cir_riccati(k, sigma, u) else {
                    return T::from_f64(f64::NAN);
                };
                sum += (cir.b / (T::one() + a * cir.b)) * (0.5 * w);
            }
        }
        return sum * t;
    }
    let g = (k * k + sigma * sigma * 2.).sqrt();
    let h = (k + g) * 0.5 + a;
    let d = t * decay_ratio(g * t);
    let r = (a - sigma * sigma / (k + g)) * d;
    if (g * t).val() < 0.5 && r.val().abs() < 0.5 {
        (t * (g * t) * decay_moment2(g * t) + d * r * log_remainder(r)) / h
    } else {
        (t - d * log_ratio(r)) / h
    }
}

// Integrate on [0,t], resolving the initial transient at large k*t.
fn integrate_reverting<T: Real>(k: T, t: T, f: impl Fn(T) -> T) -> T {
    average_reverting(k, t, f) * t
}

fn average_reverting<T: Real>(k: T, t: T, f: impl Fn(T) -> T) -> T {
    let gl = gauss_legendre(16);
    let horizon = k.val() * t.val();
    let mut lo = 0.;
    let mut sum = T::zero();
    for end in [2., 6., 14., 26., 44., f64::INFINITY] {
        let hi = if end < horizon { end / horizon } else { 1. };
        let half = 0.5 * (hi - lo);
        for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
            sum += f(t * (lo + half * (1. + x))) * (half * w);
        }
        if hi == 1. {
            break;
        }
        lo = hi;
    }
    sum
}

// B_c solves B'=1-kB-c sigma² B²/2. Keep B_1-B_2 even if the
// individual loadings round to the same value. With x=k t, v=sigma t,
// B_c=2t/(x + H(x²+2c v²)), H(u²)=u coth(u/2).
fn paired_cir_loadings<T: Real>(k: T, sigma: T, t: T) -> (T, T, T) {
    let x = k * t;
    let v = sigma * t;
    let gap = v * v * 2.;
    let a = x * x + gap;
    let b = a + gap;
    let (h1, h2, dh) = if b.val() < 0.25 {
        // H and its divided difference, coefficients 2 B_{2n} / (2n)!.
        let mut h = T::zero();
        let mut d = T::zero();
        for c in [
            -3617. / 5335311421440000.,
            1. / 37362124800.,
            -691. / 653837184000.,
            1. / 23950080.,
            -1. / 604800.,
            1. / 15120.,
            -1. / 360.,
            1. / 6.,
            2.,
        ] {
            d = h + b * d;
            h = h * a + c;
        }
        (h, h + gap * d, gap * d)
    } else {
        let (p, q) = (a.sqrt(), b.sqrt());
        let delta = gap / (p + q);
        let h = p * (T::one() + (-p).exp()) / -(-p).exp_m1();
        let dh = delta
            * (T::one() + (-q).exp() - (-p).exp() * 2. * decay_ratio(delta) / decay_ratio(p))
            / -(-q).exp_m1();
        (h, h + dh, dh)
    };
    let b1 = t * 2. / (x + h1);
    let b2 = t * 2. / (x + h2);
    (b1, b2, b1 * dh / (x + h2))
}

const DG_AW_GAMMA: f64 = 9.0;
const DG_AW_N: usize = 32;
const DG_AW_M: usize = 32;
const DG_AW_LEN: usize = DG_AW_N + DG_AW_M + 1;

const DG_EULER_WEIGHTS: [f64; DG_AW_LEN] = {
    let mut w = [1.0; DG_AW_LEN];
    w[0] = 0.5;
    let scale = 1.0 / (1_u64 << DG_AW_M) as f64;
    let mut binom: u64 = 1;
    let mut tail = 0.0;
    let mut k = DG_AW_M;
    while k >= 1 {
        tail += binom as f64 * scale;
        w[DG_AW_N + k] = tail;
        binom = binom * k as u64 / (DG_AW_M - k + 1) as u64;
        k -= 1;
    }
    w
};

#[inline]
fn dg_complex_decay_ratio<T: Real>(x: HawkesComplex<T>) -> HawkesComplex<T> {
    if x.c_norm_val() < 0.1 {
        let mut acc = HawkesComplex::c_one();
        for k in (2..=18).rev() {
            acc = HawkesComplex::c_one().c_sub(x.c_mul(acc).c_scale_f64(1.0 / k as f64));
        }
        return acc;
    }
    if x.re.val() > 740.0 {
        return HawkesComplex::c_one().c_div(x);
    }
    let em1 = HawkesComplex::c_new(-x.re, -x.im).c_expm1();
    HawkesComplex::c_new(-em1.re, -em1.im).c_div(x)
}

#[inline]
fn dg_complex_decay_moment2<T: Real>(x: HawkesComplex<T>) -> HawkesComplex<T> {
    let mut acc = HawkesComplex::c_one();
    for k in (3..=19).rev() {
        acc = HawkesComplex::c_one().c_sub(x.c_mul(acc).c_scale_f64(1.0 / k as f64));
    }
    acc.c_scale_f64(0.5)
}

#[inline]
fn dg_complex_log_remainder<T: Real>(u: HawkesComplex<T>) -> HawkesComplex<T> {
    let mut acc = HawkesComplex::c_zero();
    for k in (0..22).rev() {
        let coeff = if k % 2 == 0 { 1.0 } else { -1.0 } / (k + 2) as f64;
        acc = acc.c_mul(u);
        acc.re = acc.re + coeff;
    }
    acc
}

/// Complex log Laplace transform $\log F(z) = \log \mathbb{E}[e^{-z \int_0^T \lambda_c(s)\,ds}]$
/// for the Basic Affine Jump-Diffusion common factor with $\operatorname{Re}(z) > 0$.
#[allow(clippy::too_many_arguments)]
fn dg_bajd_log_f<T: Real>(
    lam0: T,
    kappa: T,
    theta: T,
    sigma: T,
    mu_j: T,
    eta_j: T,
    t: T,
    z: HawkesComplex<T>,
) -> HResult<HawkesComplex<T>> {
    let has_jumps =
        !(mu_j.same_value_and_risk(&T::zero()) || eta_j.same_value_and_risk(&T::zero()));
    let kt = kappa * t;
    let st = sigma * t;
    let gamma = z
        .c_scale(st * st * 2.0)
        .c_add(HawkesComplex::c_real(kt * kt));

    if gamma.c_norm_val() <= 1e-4 {
        let v_cir = z.c_scale(st * st * 0.5);
        let mut c = [HawkesComplex::c_zero(); 13];
        c[0] = HawkesComplex::c_one();
        for n in 1..13 {
            let mut conv = HawkesComplex::c_zero();
            for j in 1..n {
                conv = conv.c_add(c[j - 1].c_mul(c[n - j - 1]));
            }
            let num = c[n - 1].c_scale(kt).c_add(v_cir.c_mul(conv));
            c[n] = num.c_scale_f64(-1.0 / (n + 1) as f64);
        }
        let mut sum_b = HawkesComplex::c_zero();
        let mut sum_i = HawkesComplex::c_zero();
        for (idx, &cn) in c.iter().enumerate() {
            sum_b = sum_b.c_add(cn);
            sum_i = sum_i.c_add(cn.c_scale_f64(1.0 / (idx + 2) as f64));
        }
        let b = z.c_mul(sum_b).c_scale(t);
        let i_term = z.c_mul(sum_i).c_scale(t * t);
        let mut neg_log_f = b.c_scale(lam0).c_add(i_term.c_scale(kappa * theta));

        if has_jumps {
            let w = z.c_scale(eta_j * t);
            let lead = if w.c_norm_val() <= 0.1 {
                dg_complex_log_remainder(w)
            } else {
                let ln_1pw = HawkesComplex::c_one().c_add(w).c_ln_rhp()?;
                w.c_sub(ln_1pw).c_div(w.c_mul(w))
            };
            let eval_integrand = |s: f64| -> HawkesComplex<T> {
                let mut acc = c[12];
                for k in (1..12).rev() {
                    acc = acc.c_scale_f64(s).c_add(c[k]);
                }
                let delta = acc.c_scale_f64(s * s);
                let den1 = HawkesComplex::c_one().c_add(w.c_scale_f64(s));
                let s_plus_d = HawkesComplex::c_new(delta.re + s, delta.im);
                let den2 = HawkesComplex::c_one().c_add(w.c_mul(s_plus_d));
                delta.c_div(den1.c_mul(den2))
            };
            let gl = gauss_legendre(16);
            let c_map = (eta_j.val() * z.c_norm_val() * t.val()).min(1e12);
            let mut rem = HawkesComplex::c_zero();
            if c_map > 0.25 {
                let alpha = c_map.ln_1p();
                let panels = (alpha / 2.0).ceil().max(1.0) as usize;
                let inv_p = 1.0 / panels as f64;
                for panel in 0..panels {
                    let mid = (panel as f64 + 0.5) * inv_p;
                    let half = 0.5 * inv_p;
                    for (&x, &wg) in gl.nodes().iter().zip(gl.weights()) {
                        let u = mid + half * x;
                        let s = (alpha * u).exp_m1() / c_map;
                        let wt = half * wg * (alpha * (alpha * u).exp() / c_map);
                        rem = rem.c_add(eval_integrand(s).c_scale_f64(wt));
                    }
                }
            } else {
                for (&x, &wg) in gl.nodes().iter().zip(gl.weights()) {
                    let s = 0.5 * (1.0 + x);
                    rem = rem.c_add(eval_integrand(s).c_scale_f64(0.5 * wg));
                }
            }
            let j_term = lead.c_add(rem).c_scale(t * t);
            neg_log_f = neg_log_f.c_add(j_term.c_mul(z).c_scale(mu_j * eta_j));
        }
        return Ok(HawkesComplex::c_new(-neg_log_f.re, -neg_log_f.im));
    }

    let r_t = gamma.c_sqrt_rhp();
    let r = r_t.c_scale(T::one() / t);
    let kappa_plus_r = HawkesComplex::c_new(r.re + kappa, r.im);
    let h_cir = kappa_plus_r.c_scale_f64(0.5);
    let d = dg_complex_decay_ratio(r_t).c_scale(t);
    let t_minus_d = if r_t.c_norm_val() < 0.1 {
        r_t.c_mul(dg_complex_decay_moment2(r_t)).c_scale(t)
    } else {
        HawkesComplex::c_new(t - d.re, -d.im)
    };
    let h_minus_r = z.c_scale(-(sigma * sigma)).c_div(kappa_plus_r);
    let u_cir = h_minus_r.c_mul(d);
    let one_plus_u = HawkesComplex::c_one().c_add(u_cir);
    let b = z.c_mul(d).c_div(one_plus_u);
    let i_num = if u_cir.c_norm_val() < 0.05 {
        t_minus_d.c_add(d.c_mul(u_cir).c_mul(dg_complex_log_remainder(u_cir)))
    } else {
        let ln_u = one_plus_u.c_ln_rhp()?;
        HawkesComplex::c_real(t).c_sub(d.c_mul(ln_u).c_div(u_cir))
    };
    let i_term = z.c_mul(i_num).c_div(h_cir);
    let mut neg_log_f = b.c_scale(lam0).c_add(i_term.c_scale(kappa * theta));

    if has_jumps {
        let eta_z = z.c_scale(eta_j);
        let q = h_minus_r.c_add(eta_z).c_mul(d);
        let j_num = if q.c_norm_val() < 0.05 {
            t_minus_d.c_add(d.c_mul(q).c_mul(dg_complex_log_remainder(q)))
        } else {
            let one_plus_q = HawkesComplex::c_one().c_add(q);
            let ln_q = if one_plus_q.re.val() > 0.0 {
                one_plus_q.c_ln_rhp()?
            } else {
                one_plus_u
                    .c_ln_rhp()?
                    .c_add(HawkesComplex::c_one().c_add(b.c_scale(eta_j)).c_ln_rhp()?)
            };
            HawkesComplex::c_real(t).c_sub(d.c_mul(ln_q).c_div(q))
        };
        let j_term = j_num.c_div(h_cir.c_add(eta_z));
        neg_log_f = neg_log_f.c_add(j_term.c_mul(z).c_scale(mu_j * eta_j));
    }

    Ok(HawkesComplex::c_new(-neg_log_f.re, -neg_log_f.im))
}

/// Constant idiosyncratic hazard and a common basic affine process from
/// [Duffie and Gârleanu (2001), eqs. 3–5](https://www.darrellduffie.com/uploads/1/4/8/0/148007615/duffiegarleanu2001.pdf#page=5).
/// The survival moments are analytic. Fourier–Euler Laplace inversion
/// approximates the discounted terminal tranche loss of a homogeneous
/// large pool with fixed LGD. Invalid inputs return all-`NaN` analytics.
pub fn evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche<T: Real>(
    spec: &DuffieGarleanuAffineJumpCdoSpec<T>,
) -> DuffieGarleanuAffineJumpCdoAnalytics<T> {
    let lam0 = spec.initial_common_intensity_lambda_c0;
    let kappa = spec.common_reversion_speed_kappa_c;
    let theta = spec.common_long_run_theta_c;
    let sigma = spec.common_feller_volatility_sigma_c;
    let mu_j = spec.common_jump_arrival_rate_mu_j;
    let eta_j = spec.common_mean_jump_size_eta_j;
    let lam_id = spec.idiosyncratic_intensity_lambda_id;
    let lgd = spec.loss_given_default_lgd;
    let ka = spec.attachment_point_ka;
    let kd = spec.detachment_point_kd;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t;

    let nan = T::from_f64(f64::NAN);
    let nan_out = DuffieGarleanuAffineJumpCdoAnalytics {
        single_name_survival_probability: nan,
        pairwise_joint_survival_probability: nan,
        implied_default_event_correlation: nan,
        tranche_expected_loss_pv: nan,
    };
    let all_fields = [
        lam0, kappa, theta, sigma, mu_j, eta_j, lam_id, lgd, ka, kd, r, t,
    ];
    let nonneg_fields = [lam0, kappa, theta, sigma, mu_j, eta_j, lam_id, t];
    if !all_fields.iter().all(T::all_lanes_finite)
        || nonneg_fields.iter().any(|x| x.val() < 0.0)
        || !(0.0..=1.0).contains(&lgd.val())
        || !(0.0 <= ka.val() && ka.val() < kd.val() && kd.val() <= 1.0)
    {
        return nan_out;
    }

    let id = lam_id * t;
    let deterministic = sigma.same_value_and_risk(&T::zero());
    let no_jumps = eta_j.same_value_and_risk(&T::zero()) || mu_j.same_value_and_risk(&T::zero());
    let mean_hazard = t * mean_reverting_average(lam0, theta, kappa * t);
    let common = |u: f64| {
        let vol = sigma * u.sqrt();
        let diffusion = if deterministic {
            mean_hazard
        } else if let Ok(cir) = ql_math::cir_riccati(kappa, vol, t) {
            lam0 * cir.b + kappa * theta * cir.integral
        } else {
            nan
        };
        let jump = if no_jumps {
            T::zero()
        } else {
            jump_integral(kappa, vol, t, eta_j * u)
        };
        (diffusion, jump)
    };
    let ((a1, j1), (a2, j2)) = (common(1.), common(2.));
    let jumps = mu_j * eta_j;
    let log1 = -a1 - jumps * j1 - id;
    let log2 = (-a2 - jumps * j2 - id) * 2.;
    let (q1, q2) = (log1.exp(), log2.exp());
    let pd1 = -log1.exp_m1();
    // log(Q2/Q1²) starts at second order. For nearly deterministic
    // intensities integrate the positive difference of the two ODEs.
    let small = |x: T| x.val() * t.val() <= 0.025 * (1. + kappa.val() * t.val());
    let log_gap = if deterministic && no_jumps {
        T::zero()
    } else if small(sigma) {
        let terminal = lam0 * paired_cir_loadings(kappa, sigma, t).2;
        let integral = integrate_reverting(kappa, t, |time| {
            let (b1, b2, diff) = paired_cir_loadings(kappa, sigma, time);
            let diffusion = kappa * theta * diff;
            if small(eta_j) {
                diffusion
                    + jumps * (diff + eta_j * b1 * b2)
                        / ((T::one() + eta_j * b1) * (T::one() + eta_j * b2 * 2.))
            } else {
                diffusion
            }
        });
        let extra = if small(eta_j) {
            T::zero()
        } else {
            jumps * (j1 - j2)
        };
        (terminal + integral + extra) * 2.
    } else {
        (a1 - a2 + jumps * (j1 - j2)) * 2.
    };
    if !log1.all_lanes_finite()
        || !log2.all_lanes_finite()
        || !q1.all_lanes_finite()
        || !q2.all_lanes_finite()
        || !log_gap.all_lanes_finite()
    {
        return nan_out;
    }
    let gap = (-(-log_gap).exp_m1()).max_val(T::zero());
    let rho_def = if pd1.val() > 0. {
        (log2 - log1).exp() * gap / pd1
    } else {
        T::zero()
    };

    let tranche_el = if t.val() == 0. || lgd.val() == 0. {
        if ka.val() == 0. {
            lgd * pd1 / kd
        } else {
            T::zero()
        }
    } else if ka.val() == 0. && kd.val() >= lgd.val() {
        // Keep the right attachment derivative, including the zero-loss atom
        // when an exogenous jump is the only way to activate the intensity.
        let positive =
            if lam0.val() > 0. || (kappa.val() > 0. && theta.val() > 0.) || lam_id.val() > 0. {
                T::one()
            } else if eta_j.val() > 0. {
                -(-(mu_j * t)).exp_m1()
            } else {
                T::zero()
            };
        (lgd * pd1 - ka * positive) / (kd - ka)
    } else if sigma.val() == 0. && no_jumps {
        ((lgd * pd1 - ka) / (kd - ka))
            .max_val(T::zero())
            .min_val(T::one())
    } else {
        let zero_sigma = sigma.val() == 0.0;
        let floor = if zero_sigma { mean_hazard } else { T::zero() };
        let l_min = lgd * (-(-(id + floor)).exp_m1());
        let denom_floor = lgd * (-(id + floor)).exp();
        let c_max = lgd * pd1;

        // A nonnegative Laplace tilt u reduces the CIR loading below B0.
        // The Riccati equation then bounds log E[exp(u (H0 − H))] by
        // u² Var(H_diffusion)/2. Positive jumps only improve this bound.
        // Eight standard deviations give a Chernoff bound of exp(−32).
        let sd = t.val()
            * ql_math::ou_moments::variance_of_cir_average(
                lam0.val(),
                kappa.val(),
                theta.val(),
                sigma.val(),
                t.val(),
            )
            .sqrt();
        let delta_h = (8. * sd).max(mean_hazard.val() * 1e-12);
        let s_base = (mean_hazard.val() - delta_h).max(0.);
        let h_min = if delta_h < 64. {
            DG_AW_GAMMA * delta_h / (64. - delta_h)
        } else {
            f64::INFINITY
        };

        let exp_g = DG_AW_GAMMA.exp();
        let exp_neg2g = (-2.0 * DG_AW_GAMMA).exp();
        // A fixed diffuse factor cancels the entire shift. Omit both
        // inside the transform, especially at strikes near the jump atom.
        let (initial, level) = if deterministic {
            (T::zero(), T::zero())
        } else {
            (lam0, theta)
        };

        // For tail G(h) = P(H > h), invert (1 − F(z))/z. Its integral
        // against exp(−h) uses (1 − F(z+1))/(z(z+1)) instead.
        let invert = |h: T, shift: T, tail: bool| -> T {
            let inv_h = T::one() / h;
            let mut sum = T::zero();
            for (m, &w) in DG_EULER_WEIGHTS.iter().enumerate() {
                let u = HawkesComplex::from_f64(DG_AW_GAMMA, PI * m as f64);
                let mut z = u.c_scale(inv_h);
                if !tail {
                    z.re += T::one();
                }
                let Ok(mut log) = dg_bajd_log_f(initial, kappa, level, sigma, mu_j, eta_j, t, z)
                else {
                    return T::from_f64(f64::NAN);
                };
                if !deterministic {
                    log = log.c_add(z.c_scale(shift));
                }
                let num = if log.re.val() < -740. {
                    HawkesComplex::c_one()
                } else {
                    let em1 = log.c_expm1();
                    HawkesComplex::c_new(-em1.re, -em1.im)
                };
                let term = if tail {
                    num.c_div(u).re
                } else {
                    let u_plus_h = HawkesComplex::c_new(u.re + h, u.im);
                    h * num.c_div(u.c_mul(u_plus_h)).re
                };
                sum += term * (if m % 2 == 0 { w } else { -w });
            }
            sum * exp_g
        };
        let layer = |h: T, shift: T, tail: bool| {
            invert(h, shift, tail) - invert(h * 3., shift, tail) * exp_neg2g
        };

        let h_raw_at = |k: T, lgd_minus_k: T| -> T {
            let ratio = (k - l_min) / denom_floor;
            if ratio.val() <= 0.5 {
                -(-ratio).ln_1p()
            } else {
                -(lgd_minus_k / denom_floor).ln()
            }
        };

        let shift_at = |h_raw: T| -> (T, T, T, T) {
            if zero_sigma {
                (h_raw, mean_hazard, l_min, denom_floor)
            } else {
                let s_k = s_base.min((h_raw.val() - h_min).max(0.0));
                let h_shift = T::from_f64(s_k);
                let h = h_raw - h_shift;
                let l_min_k = lgd * (-(-(id + h_shift)).exp_m1());
                let rem_scale = lgd * (-(id + h_shift)).exp();
                (h, h_shift, l_min_k, rem_scale)
            }
        };

        let capped_loss = |k: T| -> T {
            if k.val() <= l_min.val() {
                return l_min;
            }
            if k.val() >= lgd.val() {
                return c_max;
            }
            let h_raw = h_raw_at(k, lgd - k);
            let (h, h_shift, l_min_k, rem_scale) = shift_at(h_raw);
            if h.val() <= 1e-140 {
                return l_min_k;
            }
            if h.val() >= 40.0 {
                return c_max;
            }
            let raw = l_min_k + rem_scale * layer(h, h_shift, false);
            if !raw.all_lanes_finite() {
                return T::from_f64(f64::NAN);
            }
            let c_lo = l_min.max_val(c_max - (lgd - k));
            let c_hi = c_max.min_val(k);
            raw.max_val(c_lo).min_val(c_hi)
        };

        let surv_prob = |k: T, lgd_minus_k: T| -> T {
            if lgd_minus_k.val() <= 0.0 {
                return T::zero();
            }
            let h_raw = h_raw_at(k, lgd_minus_k);
            let (h, h_shift, _, _) = shift_at(h_raw);
            if h.val() <= 1e-140 {
                if zero_sigma || (lam0.val() == 0.0 && (kappa.val() == 0.0 || theta.val() == 0.0)) {
                    return if eta_j.val() > 0.0 {
                        -(-(mu_j * t)).exp_m1()
                    } else {
                        T::zero()
                    };
                }
                return T::one();
            }
            let raw = layer(h, h_shift, true);
            if !raw.all_lanes_finite() {
                return T::from_f64(f64::NAN);
            }
            raw.max_val(T::zero()).min_val(T::one())
        };

        let det_part = kd.min_val(l_min) - ka.min_val(l_min);
        let a = ka.max_val(l_min).min_val(lgd);
        let b = kd.max_val(l_min).min_val(lgd);
        let span = b - a;
        let interior = if span.val() <= 0.0 {
            T::zero()
        } else if span.val() < 1e-3 * lgd.val()
            && (sd == 0. || span.val() < (lgd.val() - a.val()) * sd)
        {
            let gl = gauss_legendre(8);
            let mut avg = T::zero();
            for (&x, &wg) in gl.nodes().iter().zip(gl.weights()) {
                let w_hi = 0.5 * (1.0 + x);
                let w_lo = 0.5 * (1.0 - x);
                let k_node = a * w_lo + b * w_hi;
                let lgd_minus_k = (lgd - b) + span * w_lo;
                avg += surv_prob(k_node, lgd_minus_k) * (0.5 * wg);
            }
            avg * span
        } else {
            capped_loss(b) - capped_loss(a)
        };
        let el = (det_part + interior) / (kd - ka);
        if !el.all_lanes_finite() {
            T::from_f64(f64::NAN)
        } else {
            el.max_val(T::zero()).min_val(T::one())
        }
    };

    DuffieGarleanuAffineJumpCdoAnalytics {
        single_name_survival_probability: q1,
        pairwise_joint_survival_probability: q2,
        implied_default_event_correlation: rho_def,
        tranche_expected_loss_pv: discounted_fraction(-r * t, tranche_el, T::one()),
    }
}

/// Input specification for the Duffie, Saita & Wang (2007, *Journal of Financial Economics*
/// 83(3), *"Multi-Period Corporate Default Prediction with Stochastic Covariates"*)
/// doubly-stochastic Distance-to-Default term-structure survival engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSaitaWangMultiPeriodDefaultSpec<T: Real> {
    /// Baseline log-hazard intercept $\beta_0$ (e.g., $-2.40$).
    pub baseline_log_hazard_beta0: T,
    /// Current Merton Distance-to-Default $\text{DD}_0$ in standard deviations (e.g., $2.60$).
    pub initial_distance_to_default_dd0: T,
    /// Long-run stationary Distance-to-Default $\bar{D}$ (e.g., $2.20$).
    pub long_run_distance_to_default_bar: T,
    /// Distance-to-Default mean-reversion speed $\kappa_D \ge 0$ (e.g., $0.38$).
    pub dd_mean_reversion_kappa: T,
    /// Distance-to-Default diffusion volatility $\sigma_D \ge 0$ (e.g., $0.45$).
    pub dd_volatility_sigma: T,
    /// Sensitivity $\beta_D$ of log-default intensity to Distance-to-Default (e.g., $0.85$).
    pub dd_hazard_loading_beta_d: T,
    /// Prediction horizon $T \ge 0$ in years (e.g., $3.0$).
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_duffie_saita_wang_stochastic_covariate_survival`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSaitaWangMultiPeriodDefaultAnalytics<T: Real> {
    /// Instantaneous default intensity $\lambda_0 = \exp(\beta_0 - \beta_D \text{DD}_0)$.
    pub instantaneous_default_hazard: T,
    /// Expected cumulative hazard $\bar{H}(0, T) = \int_0^T \mathbb{E}[\lambda_u]\,du$.
    pub expected_cumulative_hazard: T,
    /// Multi-period Cox survival probability $S(0, T) = \mathbb{E}[\exp(-\int_0^T \lambda_u\,du)]$ in [0, 1].
    pub multi_period_survival_probability: T,
    /// Multi-period cumulative default probability $\text{PD}(0, T) = 1 - S(0, T)$ in [0, 1].
    pub multi_period_default_probability: T,
}

struct HermiteBasis {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    /// Row-major `n * n`: `phi[q * n + j] = He_j(z_q) / sqrt(j!)`.
    phi: Vec<f64>,
}

fn build_hermite_basis(n: usize) -> HermiteBasis {
    let rule = probabilist_gauss_hermite(n).expect("valid Gauss-Hermite order");
    let nodes = rule.nodes().to_vec();
    let weights = rule.weights().to_vec();
    let mut phi = vec![0.0; n * n];
    for (q, &z) in nodes.iter().enumerate() {
        let row = &mut phi[q * n..(q + 1) * n];
        row[0] = 1.0;
        if n > 1 {
            row[1] = z;
        }
        for j in 2..n {
            row[j] = (z * row[j - 1] - ((j - 1) as f64).sqrt() * row[j - 2]) / (j as f64).sqrt();
        }
    }
    HermiteBasis {
        nodes,
        weights,
        phi,
    }
}

fn cached_hermite_basis(n: usize) -> &'static HermiteBasis {
    static GH16: OnceLock<HermiteBasis> = OnceLock::new();
    static GH24: OnceLock<HermiteBasis> = OnceLock::new();
    match n {
        16 => GH16.get_or_init(|| build_hermite_basis(16)),
        24 => GH24.get_or_init(|| build_hermite_basis(24)),
        _ => unreachable!("unsupported Hermite order {n}"),
    }
}

// Keep the smaller claim in its own units. Subtracting a default
// probability from one can erase a positive survival probability.
#[derive(Clone, Copy)]
enum CoxLeg {
    Default,
    Survival,
}

impl CoxLeg {
    // Chin and Chen (6)–(7), with the gradient correction only at
    // midpoints. The endpoint arguments already include their weight.
    fn local<T: Real>(self, log_h: T, mid_variance: Option<T>) -> T {
        if log_h.val() >= 40. {
            return T::from_f64(f64::from(matches!(self, Self::Default)));
        }
        let h = log_h.exp();
        let exposure = match mid_variance {
            Some(var) => h * (2. / 3.) * (T::one() + h * var / 48.),
            None => h,
        };
        match self {
            Self::Default => -(-exposure).exp_m1(),
            Self::Survival => (-exposure).exp(),
        }
    }

    fn contribution<T: Real>(self, previous: T, factor: T) -> T {
        match self {
            Self::Default => (T::one() - previous) * factor,
            Self::Survival => previous * factor,
        }
    }

    fn update<T: Real>(self, previous: T, contribution: T) -> T {
        match self {
            Self::Default => previous + contribution,
            Self::Survival => contribution,
        }
    }
}

fn dsw_hermite_pass<T: Real>(
    [x0, x_bar, kap, sig_x, t]: [T; 5],
    leg: CoxLeg,
    basis: &HermiteBasis,
    segments: &[(f64, f64, usize)],
) -> T {
    let n = basis.nodes.len();
    let dt0 = t * ((segments[0].1 - segments[0].0) / segments[0].2 as f64);
    let mut d = vec![T::zero(); n];
    d[0] = leg.local(x0 + (dt0 / 6.).ln(), None);

    let mut v_tilde = T::zero();
    let mut step_count = 0usize;
    let mut delta_p = vec![T::zero(); n];
    let sig_x2 = sig_x * sig_x;

    for (seg_idx, &(lo, hi, km)) in segments.iter().enumerate() {
        let span = hi - lo;
        let dt_m = t * (span / km as f64);
        let next_dt = if seg_idx + 1 < segments.len() {
            let (nlo, nhi, nkm) = segments[seg_idx + 1];
            t * ((nhi - nlo) / nkm as f64)
        } else {
            T::zero()
        };
        let rho = (-kap * dt_m * 0.5).exp();
        let rho2 = rho * rho;
        let dv_tilde = decay_ratio(kap * dt_m) * (span / (2 * km) as f64);
        let log_dt_m = dt_m.ln();
        let log_dt_third = (dt_m / 3.0).ln();
        let log_dt_junc = ((dt_m + next_dt) / 6.0).ln();

        for r in 1..=(2 * km) {
            step_count += 1;
            let v_next = rho2 * v_tilde + dv_tilde;
            if step_count > 1 {
                let c = rho * (v_tilde / v_next).sqrt();
                let mut cp = c;
                for dj in d.iter_mut().skip(1) {
                    *dj *= cp;
                    cp *= c;
                }
            }
            v_tilde = v_next;
            let std_x = sig_x * (t * v_tilde).sqrt();
            let frac = lo + r as f64 * span / (2 * km) as f64;
            let tau = t * frac;
            let m_i = relax_intensity(x0, x_bar, kap * tau);
            let is_odd = r % 2 == 1;
            let log_w_dt = if is_odd {
                log_dt_m
            } else if r == 2 * km {
                log_dt_junc
            } else {
                log_dt_third
            };

            for (q, dp_q) in delta_p.iter_mut().enumerate() {
                let row = &basis.phi[q * n..(q + 1) * n];
                let mut p_q = T::zero();
                for (&dj, &rj) in d.iter().zip(row) {
                    p_q += dj * rj;
                }
                let log_hq = m_i + std_x * basis.nodes[q] + log_w_dt;
                let local = leg.local(log_hq, is_odd.then(|| sig_x2 * dt_m));
                *dp_q = leg.contribution(p_q, local) * basis.weights[q];
            }

            for (j, dj) in d.iter_mut().enumerate() {
                let mut proj = T::zero();
                for (q, &dp_q) in delta_p.iter().enumerate() {
                    proj += dp_q * basis.phi[q * n + j];
                }
                *dj = leg.update(*dj, proj);
            }
        }
    }
    d[0]
}

fn dsw_backward_grid_pass<T: Real>(
    [x0, x_bar, kap, sig_x, t]: [T; 5],
    leg: CoxLeg,
    x_lo: f64,
    hx: f64,
    n_grid: usize,
    steps: usize,
) -> T {
    let dt = t / steps as f64;
    let one_minus_rho = -(-kap * dt * 0.5).exp_m1();
    let sig_x_pos = if sig_x.val() >= 0.0 { sig_x } else { -sig_x };
    let sig_x2 = sig_x * sig_x;
    let s_step = sig_x_pos * (dt * 0.5 * decay_ratio(kap * dt)).sqrt();
    let inv_2s2 = T::from_f64(0.5) / (s_step * s_step);
    let norm = T::from_f64(hx / TAU.sqrt()) / s_step;
    let band = ((10.5 * s_step.val() / hx).ceil() as isize).saturating_add(2);
    let n_isize = n_grid as isize;

    let build_row = |mu: T| -> (usize, Vec<T>, T) {
        let q = (mu.val() - x_lo) / hx;
        if !q.is_finite() {
            return (0, Vec::new(), T::from_f64(f64::NAN));
        }
        let jc = q.round() as isize;
        let j0_full = jc.saturating_sub(band);
        let j1_full = jc.saturating_add(band).saturating_add(1);
        let j0 = j0_full.max(0).min(n_isize) as usize;
        let j1 = j1_full.max(0).min(n_isize) as usize;
        let mut row = Vec::with_capacity(j1 - j0);
        let mut tail = T::zero();
        if j0_full >= n_isize || j1_full <= 0 {
            tail = T::from_f64(f64::from(match leg {
                CoxLeg::Default => j0_full >= n_isize,
                CoxLeg::Survival => j1_full <= 0,
            }));
        } else {
            for j in j0_full..j1_full {
                let diff = T::from_f64(x_lo + j as f64 * hx) - mu;
                let weight = norm * (-(diff * diff * inv_2s2)).exp();
                if (0..n_isize).contains(&j) {
                    row.push(weight);
                } else if (j < 0) == matches!(leg, CoxLeg::Survival) {
                    tail += weight;
                }
            }
        }
        (j0, row, tail)
    };

    let mut rows = Vec::with_capacity(n_grid);
    for i in 0..n_grid {
        let xi = x_lo + i as f64 * hx;
        let mu = T::from_f64(xi) + (x_bar - xi) * one_minus_rho;
        let row = build_row(mu);
        if !row.2.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        rows.push(row);
    }

    let log_dt = dt.ln();
    let log_dt_sixth = (dt / 6.0).ln();
    let log_dt_third = (dt / 3.0).ln();
    let advance = |(offset, row, tail): &(usize, Vec<T>, T), values: &[T], local: T| {
        let v = row
            .iter()
            .zip(&values[*offset..])
            .fold(*tail, |v, (&w, &x)| v + w * x);
        leg.update(v, leg.contribution(v, local))
    };
    let mut p = Vec::with_capacity(n_grid);
    let mut kp_third = Vec::with_capacity(n_grid);
    let mut kp_mid = Vec::with_capacity(n_grid);
    for i in 0..n_grid {
        let xi = x_lo + i as f64 * hx;
        p.push(leg.local(log_dt_sixth + xi, None));
        kp_third.push(leg.local(log_dt_third + xi, None));
        kp_mid.push(leg.local(log_dt + xi, Some(sig_x2 * dt)));
    }

    let mut q = vec![T::zero(); n_grid];
    for step in 0..steps {
        for ((qi, row), &km) in q.iter_mut().zip(&rows).zip(&kp_mid) {
            *qi = advance(row, &p, km);
        }
        if step + 1 == steps {
            let mu0 = x0 + (x_bar - x0) * one_minus_rho;
            return advance(&build_row(mu0), &q, leg.local(x0 + log_dt_sixth, None));
        }
        for ((pi, row), &kt) in p.iter_mut().zip(&rows).zip(&kp_third) {
            *pi = advance(row, &q, kt);
        }
    }
    T::from_f64(f64::NAN)
}

// Integrate on fractions of the horizon. Resolve fast mean reversion
// and any narrower variation of the lognormal marginal intensity.
fn dsw_panels(kt: f64, change: f64, variance: f64) -> Vec<f64> {
    let mut ends = vec![1.];
    for x in [2., 6., 14., 26., 44.] {
        if x < kt {
            ends.push(x / kt);
        }
    }
    let speed = kt * change.abs() + 0.5 * variance;
    if speed > 8. && speed.is_finite() {
        let mut step = 4. / speed;
        while step < 0.5 {
            ends.push(step);
            if change > 0. || variance > 16. {
                ends.push(1. - step);
            }
            step *= 2.;
        }
    }
    ends.sort_by(f64::total_cmp);
    ends.dedup();
    ends
}

fn dsw_hazard<T: Real>([x0, x_bar, kap, sig_x, t]: [T; 5]) -> T {
    if kap.same_value_and_risk(&T::zero()) {
        let growth = (sig_x * t) * sig_x * 0.5;
        return discounted_fraction(x0 + growth, t, decay_ratio(growth));
    }
    let kt = kap.val() * t.val();
    if !kt.is_finite() {
        return T::from_f64(f64::NAN);
    }
    let variance = (sig_x.val() * t.val()) * sig_x.val();
    let mut h = T::zero();
    let mut start = 0.;
    let gl = gauss_legendre(16);
    for end in dsw_panels(kt, x_bar.val() - x0.val(), variance) {
        let width = end - start;
        for (u, w) in gl.unit_interval() {
            let time = t * (start + width * u);
            let x = kap * time;
            let mean = relax_intensity(x0, x_bar, x);
            let var = (sig_x * time) * sig_x * decay_ratio(x * 2.);
            h += discounted_fraction(mean + var * 0.5, t, T::from_f64(w * width));
        }
        start = end;
    }
    h
}

fn dsw_probability<T: Real>(params: [T; 5], leg: CoxLeg) -> T {
    const MAX_REGIME2_STEPS: usize = 8_192;
    const MAX_REGIME3_STEPS: usize = 4_096;
    const MAX_REGIME3_GRID: usize = 16_384;
    const MAX_REGIME3_WORK: usize = 4_000_000;

    let [x0, x_bar, kap, sig_x, t] = params;
    let kt = kap.val() * t.val();
    let sig_x_abs = sig_x.val().abs();
    let vol_t = sig_x_abs * t.val().sqrt();
    let x0_v = x0.val();
    let xb_v = x_bar.val();
    if !kt.is_finite() || !vol_t.is_finite() || !x0_v.is_finite() || !xb_v.is_finite() {
        return T::from_f64(f64::NAN);
    }
    // Pathwise Jensen gives H ≥ t exp(average X). The average is
    // Gaussian. Beyond this bound even the survival tail rounds to zero.
    let lower = mean_reverting_average(x0_v, xb_v, kt) - 39. * vol_t;
    if lower + t.val().ln() > 750_f64.ln() {
        return T::from_f64(f64::from(matches!(leg, CoxLeg::Default)));
    }
    let std_t = sig_x_abs * (t.val() * decay_ratio(2.0 * kt)).sqrt();
    let x_end = relax_intensity(x0_v, xb_v, kt);
    let lam_max_t = x0_v.max(x_end).min(50.0).exp() * t.val();
    if !std_t.is_finite() || !lam_max_t.is_finite() {
        return T::from_f64(f64::NAN);
    }
    let drift = (x0_v - x_end).abs();
    // For small survival the conditioning tilt can be many standard deviations
    // from the OU mean. Resolve its mass on the log-hazard grid.
    let peak = match leg {
        CoxLeg::Default => 0.,
        CoxLeg::Survival => lam_max_t.min(740.),
    };

    if kt <= 2.5 && vol_t <= 0.85 && lam_max_t <= 0.5 && drift <= 1. {
        let basis = cached_hermite_basis(16);
        let p_coarse = dsw_hermite_pass(params, leg, basis, &[(0.0, 1.0, 8)]);
        let p_fine = dsw_hermite_pass(params, leg, basis, &[(0.0, 1.0, 16)]);
        (p_fine * 16.0 - p_coarse) / 15.0
    } else if std_t <= 0.85 && std_t * peak <= 4. {
        let n = if std_t <= 0.55 { 16 } else { 24 };
        let basis = cached_hermite_basis(n);
        let mut coarse_segs = Vec::with_capacity(4);
        let mut fine_segs = Vec::with_capacity(4);
        let mut total_km = 0usize;
        let mut lo = 0.0;
        for hi in dsw_panels(kt, xb_v - x0_v, vol_t * vol_t) {
            let span = hi - lo;
            let seg_t = t.val() * span;
            let span_kt = kt * span;
            let vol_seg = sig_x_abs * seg_t.sqrt();
            let m_lo = relax_intensity(x0_v, xb_v, kt * lo);
            let m_hi = relax_intensity(x0_v, xb_v, kt * hi);
            let lam_seg = m_lo.max(m_hi).min(50.0).exp() * seg_t;
            let km_raw = (3.2 * span_kt)
                .max(8. * (m_hi - m_lo).abs().min(8.))
                .max(10.0 * vol_seg)
                .max(12.0 * lam_seg.min(25.0).sqrt())
                .ceil();
            if !km_raw.is_finite() || km_raw > MAX_REGIME2_STEPS as f64 {
                return T::from_f64(f64::NAN);
            }
            let min_km = if lo == 0. { 8usize } else { 4usize };
            let km = min_km.max(km_raw as usize);
            total_km = total_km.saturating_add(km);
            if total_km > MAX_REGIME2_STEPS {
                return T::from_f64(f64::NAN);
            }
            coarse_segs.push((lo, hi, km));
            fine_segs.push((lo, hi, 2 * km));
            lo = hi;
        }
        let p_coarse = dsw_hermite_pass(params, leg, basis, &coarse_segs);
        let p_fine = dsw_hermite_pass(params, leg, basis, &fine_segs);
        (p_fine * 16.0 - p_coarse) / 15.0
    } else {
        // The middle gradient exponent is proportional to
        // vol_t² (lambda T)² / (48 N³). Keep this scale below 1e-4.
        let k_raw = (2.5 * kt)
            .max(4. * (kt * (x0_v - xb_v)).abs().min(500.))
            .max(((vol_t * peak).powi(2) / (48. * 1e-4)).cbrt())
            .max(4.0 * vol_t * vol_t)
            .max(8.0 * lam_max_t.min(25.0).sqrt())
            .ceil();
        if !k_raw.is_finite() || k_raw > MAX_REGIME3_STEPS as f64 {
            return T::from_f64(f64::NAN);
        }
        let k_steps = 12usize.max(k_raw as usize);
        let dt_fine = t.val() / (2 * k_steps) as f64;
        let s_fine = sig_x_abs * (0.5 * dt_fine * decay_ratio(kap.val() * dt_fine)).sqrt();
        if !s_fine.is_finite() || s_fine <= 0.0 {
            return T::from_f64(f64::NAN);
        }
        let tail = (9.5_f64.powi(2) + 2. * peak).sqrt().min(39.);
        let x_lo = (x0_v - 7.0 * s_fine)
            .min((x0_v.min(x_end) - tail * std_t.max(s_fine)).max(-38.0 - t.val().max(1e-12).ln()));
        let x_hi = (x0_v + 7.0 * s_fine)
            .max(x_lo + 14.0 * s_fine)
            .max((x0_v.max(x_end) + 9.5 * std_t.max(s_fine)).min(-dt_fine.ln() + 5.8));
        let n_raw = 1.0 + ((x_hi - x_lo) / (0.62 * s_fine)).ceil();
        if !n_raw.is_finite() || n_raw > MAX_REGIME3_GRID as f64 {
            return T::from_f64(f64::NAN);
        }
        let n_grid = 48usize.max(n_raw as usize);
        if k_steps.saturating_mul(n_grid) > MAX_REGIME3_WORK {
            return T::from_f64(f64::NAN);
        }
        let hx = (x_hi - x_lo) / (n_grid - 1) as f64;
        if !hx.is_finite() || hx < 0.1 * s_fine {
            return T::from_f64(f64::NAN);
        }

        let p_coarse = dsw_backward_grid_pass(params, leg, x_lo, hx, n_grid, k_steps);
        if !p_coarse.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let p_fine = dsw_backward_grid_pass(params, leg, x_lo, hx, n_grid, 2 * k_steps);
        (p_fine * 16.0 - p_coarse) / 15.0
    }
}

fn dsw_solve<T: Real>(params: [T; 5], deterministic: bool) -> [T; 3] {
    let [x0, x_bar, kap, sig_x, t] = params;
    let nan = T::from_f64(f64::NAN);
    let h_cum = dsw_hazard(params);
    // For H = integrated hazard, E[H²] ≤ E[H]² exp(max Var[X]).
    // The correction to the first moment is then below rounding.
    let max_var = (sig_x.val() * t.val()) * sig_x.val() * decay_ratio(2. * kap.val() * t.val());
    let negligible = h_cum.val() > 0. && h_cum.val().ln() + max_var < f64::EPSILON.ln();
    let (surv, pd) = if negligible || deterministic {
        ((-h_cum).exp(), -(-h_cum).exp_m1())
    } else if t.val() == 0.0
        || (kap.val() * t.val() <= 1e-6
            && sig_x.val().abs() * t.val().sqrt() <= 1e-4
            && x0.val().max(x_bar.val()) + t.val().ln() <= -13.815_510_557_964_274)
    {
        let leading = (t * x0.exp()) * sig_x;
        let h_cox = h_cum - leading * leading * t / 6.0;
        if !h_cox.all_lanes_finite() {
            (nan, nan)
        } else {
            ((-h_cox).exp(), -(-h_cox).exp_m1())
        }
    } else {
        let leg = if h_cum.val() > std::f64::consts::LN_2
            && integrate_reverting(kap.val(), t.val(), |u| {
                relax_intensity(x0.val(), x_bar.val(), kap.val() * u).exp()
            }) > std::f64::consts::LN_2
        {
            CoxLeg::Survival
        } else {
            CoxLeg::Default
        };
        let raw = dsw_probability(params, leg);
        let mass = if !raw.all_lanes_finite() {
            nan
        } else {
            raw.max_val(T::zero()).min_val(T::one())
        };
        match leg {
            CoxLeg::Default => (T::one() - mass, mass),
            CoxLeg::Survival => (mass, T::one() - mass),
        }
    };
    [h_cum, surv, pd]
}

fn dsw_values<T: Real>(params: [T; 5], deterministic: bool) -> [T; 3] {
    if T::derivative_order() > 2 || !params.iter().any(|a| a.shares_recorded_node(a)) {
        return dsw_solve(params, deterministic);
    }
    let lift = |value, g: [f64; 5], h: [[f64; 5]; 5]| {
        T::lift_jet2_fn(
            &params,
            value,
            |i| ql_ad::ScaledJetCoeff::from_f64(g[i]),
            |i, j| ql_ad::ScaledJetCoeff::from_f64(h[i][j]),
        )
    };
    if T::needs_second_order() {
        let seed = std::array::from_fn(|i| ql_ad::Dual2::<5>::variable(params[i].val(), i));
        let out = dsw_solve(seed, deterministic);
        out.map(|j| lift(j.val, j.d1, j.d2))
    } else {
        let seed = std::array::from_fn(|i| ql_ad::Dual::<5>::variable(params[i].val(), i));
        let out = dsw_solve(seed, deterministic);
        out.map(|j| lift(j.val, j.d, [[0.0; 5]; 5]))
    }
}

/// OU distance to default with no other exit, specializing
/// [Duffie, Saita and Wang, Proposition 1](https://www.darrellduffie.com/uploads/1/4/8/0/148007615/duffiesaitawang2007.pdf#page=8).
/// Integrate the lognormal marginal intensity for the mean hazard. Approximate
/// Cox survival by [fourth-order splitting](https://arxiv.org/pdf/physics/0012017#page=3)
/// with Richardson extrapolation. Use the log-hazard grid for large dispersion
/// or concentrated survival. Invalid inputs return all-§NaN§ analytics.
/// A grid or work limit leaves the two probabilities unavailable.
pub fn evaluate_duffie_saita_wang_stochastic_covariate_survival<T: Real>(
    spec: &DuffieSaitaWangMultiPeriodDefaultSpec<T>,
) -> DuffieSaitaWangMultiPeriodDefaultAnalytics<T> {
    let b0 = spec.baseline_log_hazard_beta0;
    let dd0 = spec.initial_distance_to_default_dd0;
    let d_bar = spec.long_run_distance_to_default_bar;
    let kap = spec.dd_mean_reversion_kappa;
    let sig = spec.dd_volatility_sigma;
    let b_d = spec.dd_hazard_loading_beta_d;
    let t = spec.horizon_years_t;

    let nan = T::from_f64(f64::NAN);
    if ![b0, dd0, d_bar, kap, sig, b_d, t]
        .iter()
        .all(T::all_lanes_finite)
        || kap.val() < 0.0
        || sig.val() < 0.0
        || t.val() < 0.0
    {
        return DuffieSaitaWangMultiPeriodDefaultAnalytics {
            instantaneous_default_hazard: nan,
            expected_cumulative_hazard: nan,
            multi_period_survival_probability: nan,
            multi_period_default_probability: nan,
        };
    }

    let x0 = b0 - b_d * dd0;
    let x_bar = if kap.same_value_and_risk(&T::zero()) {
        x0
    } else {
        b0 - b_d * d_bar
    };
    let lam0 = x0.exp();
    let sig_x = b_d * sig;
    let deterministic = sig.same_value_and_risk(&T::zero()) || b_d.same_value_and_risk(&T::zero());
    let [h_cum, surv, pd] = dsw_values([x0, x_bar, kap, sig_x, t], deterministic);

    DuffieSaitaWangMultiPeriodDefaultAnalytics {
        instantaneous_default_hazard: lam0,
        expected_cumulative_hazard: h_cum,
        multi_period_survival_probability: surv,
        multi_period_default_probability: pd,
    }
}
/// Input specification for the Errais, Giesecke & Goldberg (2010, *SIAM Journal
/// on Financial Mathematics* 1(1)) Self-Exciting Hawkes Frailty Contagion
/// Portfolio Credit Loss engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErraisGieseckeGoldbergHawkesCreditSpec<T: Real> {
    /// Initial portfolio default intensity $\lambda_0 \ge 0$.
    pub initial_default_intensity_lambda0: T,
    /// Long-run baseline reversion intensity $\mu_\lambda \ge 0$.
    pub long_run_baseline_intensity_mu: T,
    /// Intensity exponential mean-reversion speed $\kappa > 0$.
    pub mean_reversion_speed_kappa: T,
    /// Self-exciting Hawkes jump impact per unit loss $\delta_H \ge 0$.
    pub self_exciting_contagion_impact_delta: T,
    /// Average fractional loss per default event $\bar{\ell} \in [0, 1]$.
    pub expected_loss_per_default_ell: T,
    /// Evaluation horizon in years $T \ge 0$.
    pub horizon_years_t: T,
    /// Tranche detachment fraction $K_d \in [0, 1]$.
    pub tranche_detachment_fraction_d: T,
}

/// Analytics returned by [`evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErraisGieseckeGoldbergHawkesCreditAnalytics<T: Real> {
    /// Effective net decay rate $\hat{\kappa} = \kappa - \delta_H \bar{\ell}$.
    pub effective_net_decay_kappa_hat: T,
    /// Hawkes contagion branching ratio $\eta_H = \delta_H \bar{\ell} / \kappa$.
    pub contagion_branching_ratio_eta: T,
    /// Expected terminal default intensity $\mathbb{E}[\lambda_T]$.
    pub expected_terminal_intensity_lambda_t: T,
    /// Expected cumulative portfolio credit loss $\mathbb{E}\[L_T\]$.
    pub expected_cumulative_portfolio_loss: T,
    /// Expected loss of the first-loss layer $\[0,K_d\]$ as a fraction of portfolio notional.
    pub contagion_adjusted_tranche_risk_charge: T,
}

fn valid_hawkes_inputs<T: Real>(decay: T, loss: T, strike: T, other: &[T]) -> bool {
    let fraction = |x: T| x.all_lanes_finite() && (0. ..=1.).contains(&x.val());
    decay.all_lanes_finite()
        && decay.val() > 0.
        && fraction(loss)
        && fraction(strike)
        && other.iter().all(|x| x.all_lanes_finite() && x.val() >= 0.)
}

// Exponential Hawkes kernel H(t) and the average of H over [0,t].
// The removable singularity at zero speed is the critical branching case.
fn hawkes_kernel<T: Real>(speed: T, t: T) -> (T, T) {
    let x = speed * t;
    if x.val().abs() < 0.5 {
        (t * decay_ratio(x), t * decay_moment2(x))
    } else {
        let h = -(-x).exp_m1() / speed;
        (h, (T::one() - h / t) / speed)
    }
}

// Conditional on one baseline arrival, average its probability of
// generating a child by t against the unexcited intensity path.
fn triggered_arrival_rate<T: Real>(initial: T, baseline: T, kappa: T, jump: T, t: T) -> T {
    if jump.val() == 0. && !jump.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let x = kappa * t;
    if x.val() >= 0.5 && jump.val() <= kappa.val() {
        // With q=exp(-x), r=jump/kappa and v=exp(-kappa*(t-s)),
        // I=integral_q^1 (exp(r*v)-1)/v dv. The first omitted term
        // is bounded by 1/23! for r<=1, with extra orders for AD.
        let q = (-x).exp();
        let r = jump / kappa;
        let mut term = T::one();
        let mut power = T::one();
        let mut integral = T::zero();
        for n in 1..=22 + T::derivative_order() {
            term *= r / n as f64;
            power *= q;
            integral += term * (T::one() - power) / n as f64;
        }
        let no_child = (-r).exp();
        let average = integral / x;
        let flat = -(-r).exp_m1() - no_child * average;
        let decaying =
            -(-r * (T::one() - q)).exp_m1() / x - r * q * no_child * (T::one() + average);
        return baseline * flat + (initial - baseline) * decaying;
    }
    // Avoid cancellation over short horizons. The first arrival and
    // its child can have different endpoint decay scales.
    let trigger = |s: T, remaining: T| {
        let hazard = relax_intensity(initial, baseline, kappa * s);
        let offspring = jump * hawkes_kernel(kappa, remaining).0;
        hazard * (-(-offspring).exp_m1())
    };
    (average_reverting(kappa, t * 0.5, |s| trigger(s, t - s))
        + average_reverting(kappa.max_val(jump), t * 0.5, |u| trigger(t - u, u)))
        * 0.5
}

// Errais et al., equation (3), at count n and intensity lambda_n + y.
// An arrival increments n but leaves y unchanged. Each application
// increases the degree in y by one and reaches one additional count.
fn short_hawkes_layer_rate<T: Real>(
    [initial, baseline, kappa, jump]: [T; 4],
    t: T,
    (loss, a, d): (T, T, T),
    clock: f64,
    rank: usize,
) -> T {
    // Dividing the loss by t costs one Taylor order. At positive times
    // retain terms beyond the first paying count before lifting risk.
    let order = T::derivative_order() + if t.val() == 0. { 1 } else { rank + 22 };
    let n = order + 1;
    let [initial, baseline, kappa, jump] = [initial, baseline, kappa, jump].map(|x| x / clock);
    let mut p = vec![T::zero(); n * n];
    let mut coefficients = Vec::with_capacity(order);
    for m in 1..n {
        p[m * n] = tranche_layer_loss(loss * m as f64, a, d);
    }
    for i in 1..=order {
        for m in rank.saturating_sub(i)..n - i {
            let lambda = initial + jump * m as f64;
            let mut previous = T::zero();
            for j in 0..i {
                let idx = m * n + j;
                let diff = p[idx + n] - p[idx];
                let drift = (baseline - lambda) * p[idx + 1] * (j + 1) as f64 - p[idx] * j as f64;
                p[idx] = (kappa * drift + lambda * diff + previous) / i as f64;
                previous = diff;
            }
            p[m * n + i] = previous / i as f64;
        }
        coefficients.push(p[0]);
    }
    let tau = t * clock;
    coefficients
        .into_iter()
        .rev()
        .fold(T::zero(), |sum, c| c + sum * tau)
        * clock
}

// Both reports give one fixed loss fraction per event. Use the same
// portfolio-loss and tie conventions as the full Hawkes tranche engine.
fn fixed_hawkes_layer_rate<T: Real>(
    initial: T,
    baseline: T,
    kappa: T,
    jump: T,
    t: T,
    loss: T,
    (a, d): (T, T),
) -> T {
    if d.val() <= a.val() {
        return T::zero();
    }
    if loss.val() == 0. {
        if a.val() > 0. || !loss.has_nonzero_derivative_lanes() {
            return T::zero();
        }
        // At fixed positive detachment the cap has no finite-order
        // effect at a zero mark. The right slope is E[N(t)] / t.
        let x = (kappa - jump) * t;
        return loss * (initial * decay_ratio(x) + baseline * (kappa * t) * decay_moment2(x));
    }
    if t.val() == 0. && !t.has_nonzero_derivative_lanes() {
        return initial * tranche_layer_loss(loss, a, d);
    }
    if loss.val() * 2. >= d.val() {
        let average = mean_reverting_average(initial, baseline, kappa * t);
        let lambda = average * t;
        let width = d - a;
        // Work per year to keep derivatives of short-horizon reports.
        let p1 = if lambda.val() < 0.5 {
            average * decay_ratio(lambda)
        } else {
            -(-lambda).exp_m1() / t
        };
        if loss.val() >= d.val() {
            return width * p1;
        }
        // P(N>=2) = P(at least two immigrants) + P(one immigrant
        // triggering at least one child).
        let immigrants = if lambda.val() < 0.5 {
            lambda * (p1 - average * decay_moment2(lambda))
        } else {
            p1 - weighted_exp(-lambda, average)
        };
        let triggered = triggered_arrival_rate(initial, baseline, kappa, jump, t);
        let p2 = immigrants + weighted_exp(-lambda, triggered);
        let first = tranche_layer_loss(loss, a, d);
        return first * p1 + (width - first) * p2;
    }
    // A divided Fourier price loses high-order time derivatives near
    // zero. At most 64 counts precede the layer on the series path.
    // Longer strips retain the full loss inversion.
    let clock = initial
        .val()
        .max(baseline.val())
        .max(kappa.val())
        .max(jump.val())
        .max(1.);
    let rank = (a.val() / loss.val()) as usize;
    if t.val() == 0. || (clock * t.val() <= 1. / 32. && rank <= 64) {
        return short_hawkes_layer_rate(
            [initial, baseline, kappa, jump],
            t,
            (loss, a, d),
            clock,
            rank,
        );
    }
    // Move the active clock into the rates. A finite-horizon loss need
    // not have stationary moments.
    TapeScope::rollback_on_err(|| {
        let scale = t / t.val();
        let model = HawkesContagionParams::self_exciting_flat(
            initial * scale,
            kappa * scale,
            baseline * scale,
            (jump / loss) * scale,
            HawkesJumpDistribution::Fixed { loss },
        );
        let mut cfg = HawkesFourierConfig::default();
        cfg.riccati.enforce_subcritical = false;
        hawkes_expected_tranche_losses_batch(&model, t.val(), &[(a, d)], cfg).map(|v| v[0] / t)
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Errais, Giesecke & Goldberg (2010), equations (1), (2) and (32).
/// With no severity distribution supplied, each default costs the stated
/// mean loss in portfolio units. The first-loss layer is undiscounted.
/// Invalid inputs return NaNs. Failed inversion affects only the layer.
/// Finite horizons allow critical and supercritical excitation. At zero
/// horizon or loss per default, use right derivatives for a fixed layer.
pub fn evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss<T: Real>(
    spec: &ErraisGieseckeGoldbergHawkesCreditSpec<T>,
) -> ErraisGieseckeGoldbergHawkesCreditAnalytics<T> {
    let kappa = spec.mean_reversion_speed_kappa;
    let ell = spec.expected_loss_per_default_ell;
    let t = spec.horizon_years_t;
    let initial = spec.initial_default_intensity_lambda0;
    let baseline = spec.long_run_baseline_intensity_mu;
    let delta = spec.self_exciting_contagion_impact_delta;
    let cap = spec.tranche_detachment_fraction_d;
    if !valid_hawkes_inputs(kappa, ell, cap, &[initial, baseline, delta, t]) {
        let nan = T::from_f64(f64::NAN);
        return ErraisGieseckeGoldbergHawkesCreditAnalytics {
            effective_net_decay_kappa_hat: nan,
            contagion_branching_ratio_eta: nan,
            expected_terminal_intensity_lambda_t: nan,
            expected_cumulative_portfolio_loss: nan,
            contagion_adjusted_tranche_risk_charge: nan,
        };
    }
    let feedback = delta * ell;
    let kappa_hat = kappa - feedback;
    let (h, avg) = hawkes_kernel(kappa_hat, t);
    let e_lambda_t = weighted_exp(-kappa_hat * t, initial) + baseline * (kappa * h);
    let e_n_t = initial * h + baseline * (kappa * avg) * t;
    let charge_rate =
        fixed_hawkes_layer_rate(initial, baseline, kappa, feedback, t, ell, (T::zero(), cap));
    ErraisGieseckeGoldbergHawkesCreditAnalytics {
        effective_net_decay_kappa_hat: kappa_hat,
        contagion_branching_ratio_eta: feedback / kappa,
        expected_terminal_intensity_lambda_t: e_lambda_t,
        expected_cumulative_portfolio_loss: ell * e_n_t,
        contagion_adjusted_tranche_risk_charge: charge_rate * t,
    }
}

/// Input specification for the Azizpour, Giesecke & Schwenkler (2018, *Journal
/// of Financial Economics* 129(1), "Exploring the Sources of Default Clustering")
/// Self-Exciting Contagion, Unobserved Frailty & Macroeconomic Default
/// Clustering Tranche Loss engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AzizpourGieseckeSchwenklerDefaultClusteringSpec<T: Real> {
    /// Baseline macroeconomic covariate default intensity $\lambda_{\text{macro},0} \ge 0$.
    pub baseline_macro_intensity_lambda0: T,
    /// Unobserved latent frailty factor realization $Y_{\text{frailty}} \ge 0$.
    pub latent_frailty_intensity_y: T,
    /// Self-exciting contagion jump impact per default $\delta_{\text{cont}} \ge 0$.
    pub contagion_self_excitation_delta: T,
    /// Contagion decay speed $\kappa_{\text{cont}} > 0$.
    pub contagion_decay_speed_kappa: T,
    /// Decay-weighted count of prior defaults $N_{\text{recent}} \ge 0$.
    pub recent_default_cluster_shock_n: T,
    /// Fixed portfolio loss fraction per default $\ell_{\text{LGD}} \in [0, 1]$.
    pub loss_given_default_lgd: T,
    /// Senior tranche attachment point $K_{\text{att}} \in [0, 1]$.
    pub senior_tranche_attachment_k: T,
    /// Horizon in years $T \ge 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_azizpour_giesecke_schwenkler_default_clustering`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AzizpourGieseckeSchwenklerDefaultClusteringAnalytics<T: Real> {
    /// Instantaneous aggregate default intensity $\Lambda_t = \lambda_{\text{macro},0} + Y_{\text{frailty}} + \delta_{\text{cont}} N_{\text{recent}}$.
    pub aggregate_clustered_intensity: T,
    /// Expected cumulative default count $\mathbb{E}_t[N_{t+T} - N_t]$ amplified by self-exciting branching.
    pub expected_clustered_default_count: T,
    /// Fraction of expected future defaults due to frailty and contagion, zero at zero count.
    pub contagion_frailty_clustering_share: T,
    /// Annualized expected loss of the senior layer, in basis points of portfolio notional.
    pub senior_tranche_clustered_loss_bps: T,
}

/// Conditional constant-frailty specialization of Azizpour, Giesecke &
/// Schwenkler (2018), equations (1) and (3). The macro rate and observed
/// frailty are held fixed. Future events have unit excitation marks and
/// a fixed loss in portfolio units. The senior layer ends at 100%.
/// Invalid inputs return NaNs. Failed inversion affects only the layer.
/// Finite horizons allow critical and supercritical excitation. At zero
/// horizon or loss per default, use right derivatives for a fixed layer.
pub fn evaluate_azizpour_giesecke_schwenkler_default_clustering<T: Real>(
    spec: &AzizpourGieseckeSchwenklerDefaultClusteringSpec<T>,
) -> AzizpourGieseckeSchwenklerDefaultClusteringAnalytics<T> {
    let macro_rate = spec.baseline_macro_intensity_lambda0;
    let frailty = spec.latent_frailty_intensity_y;
    let jump = spec.contagion_self_excitation_delta;
    let kappa = spec.contagion_decay_speed_kappa;
    let recent = spec.recent_default_cluster_shock_n;
    let loss = spec.loss_given_default_lgd;
    let attachment = spec.senior_tranche_attachment_k;
    let t = spec.horizon_years_t;
    if !valid_hawkes_inputs(
        kappa,
        loss,
        attachment,
        &[macro_rate, frailty, jump, recent, t],
    ) {
        let nan = T::from_f64(f64::NAN);
        return AzizpourGieseckeSchwenklerDefaultClusteringAnalytics {
            aggregate_clustered_intensity: nan,
            expected_clustered_default_count: nan,
            contagion_frailty_clustering_share: nan,
            senior_tranche_clustered_loss_bps: nan,
        };
    }
    let baseline = macro_rate + frailty;
    let initial = baseline + jump * recent;
    let net = kappa - jump;
    let (_, avg) = hawkes_kernel(net, t);
    // Sum the excess directly so a small contagion share is not lost
    // subtracting the macro count from the all-source count.
    let excess_rate = frailty + jump * recent * decay_ratio(net * t) + baseline * (jump * avg);
    let count_rate = macro_rate + excess_rate;
    let share = if count_rate.val() > 0. {
        excess_rate / count_rate
    } else {
        T::zero()
    };
    let loss_rate = fixed_hawkes_layer_rate(
        initial,
        baseline,
        kappa,
        jump,
        t,
        loss,
        (attachment, T::one()),
    );
    AzizpourGieseckeSchwenklerDefaultClusteringAnalytics {
        aggregate_clustered_intensity: initial,
        expected_clustered_default_count: count_rate * t,
        contagion_frailty_clustering_share: share,
        senior_tranche_clustered_loss_bps: loss_rate * 10_000.,
    }
}

/// Configuration for Mortensen (2006) correlated affine jump-diffusion intensity
/// CDO valuation.
///
/// Reference: Mortensen, A. (2006), "Semi-Analytical Valuation of Basket Credit
/// Derivatives in Intensity-Based Models", *Journal of Derivatives* 13(4), 8–26.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenCorrelatedAffineIntensityCdoConfig<T: Real> {
    /// Systemic affine intensity factor initial level $\lambda_{0,0}$.
    pub systemic_intensity_level: T,
    /// Idiosyncratic affine intensity level $\lambda_{\text{idio},0}$.
    pub idiosyncratic_intensity_level: T,
    /// Systemic factor loading $a_i \ge 0$ linking obligor hazards to the common factor.
    pub systemic_factor_loading: T,
    /// Systemic upward jump arrival rate $\ell_{\text{jump}}$ in the common intensity.
    pub systemic_jump_arrival_rate: T,
    /// Mean exponential jump size $\mu_J$ in the systemic intensity.
    pub systemic_jump_mean_size: T,
    /// Loss given default $LGD \in [0, 1]$.
    pub loss_given_default: T,
}

impl Default for MortensenCorrelatedAffineIntensityCdoConfig<f64> {
    fn default() -> Self {
        Self {
            systemic_intensity_level: 0.012,
            idiosyncratic_intensity_level: 0.010,
            systemic_factor_loading: 0.85,
            systemic_jump_arrival_rate: 0.25,
            systemic_jump_mean_size: 0.020,
            loss_given_default: 0.60,
        }
    }
}

/// Output report for [`evaluate_mortensen_correlated_affine_intensity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenCorrelatedAffineIntensityCdoReport<T: Real> {
    /// Five-year unconditional obligor survival probability $Q_i(5)$ via affine Laplace transform.
    pub five_year_unconditional_survival: T,
    /// Five-year unconditional default probability $1 - Q_i(5)$.
    pub five_year_default_probability: T,
    /// Implied pairwise default correlation induced by the shared affine jump-diffusion factor.
    pub implied_default_correlation: T,
    /// Equity tranche `[0%, 3%]` upfront in basis points of notional with zero running coupon.
    pub equity_tranche_spread_bps: T,
    /// Mezzanine tranche `[3%, 7%]` running par spread in basis points.
    pub mezzanine_tranche_spread_bps: T,
    /// Senior tranche `[7%, 15%]` running par spread in basis points.
    pub senior_tranche_spread_bps: T,
    /// Four conditional portfolio losses in order of increasing systemic jump exposure.
    /// The nodes are a moment approximation. Their weights are binomial, as detailed
    /// in [`evaluate_mortensen_correlated_affine_intensity_cdo`].
    pub conditional_node_portfolio_losses: [T; 4],
}

struct MortensenDate<T> {
    log_surv: T,
    corr: T,
    node_losses: [T; 4],
    tranches: [T; 3],
}

fn mortensen_at<T: Real>(
    cfg: &MortensenCorrelatedAffineIntensityCdoConfig<T>,
    horizon: T,
) -> MortensenDate<T> {
    let lam_sys = cfg.systemic_intensity_level;
    let lam_id = cfg.idiosyncratic_intensity_level;
    let a = cfg.systemic_factor_loading;
    let l_jmp = cfg.systemic_jump_arrival_rate;
    let mu_j = cfg.systemic_jump_mean_size;
    let lgd = cfg.loss_given_default;

    let kappa = T::from_f64(0.35);
    let b = horizon * decay_ratio(kappa * horizon);
    let base = -b * (a * lam_sys + lam_id);
    let x = a * mu_j;
    let j1 = jump_integral(kappa, T::zero(), horizon, x);
    let j2 = jump_integral(kappa, T::zero(), horizon, x * 2.);
    let z = x * b;
    // Divided difference (j1-j2)/x, including the zero-size limit.
    let g = if z.val().abs() < 0.1 {
        (j1 - b * b * (log_remainder(z * 2.) * 2. - log_remainder(z))) / (kappa + x * 2.)
    } else {
        (j1 - j2) / x
    };
    let i1 = x * j1;
    let i2 = x * j2 * 2.;
    let gap = x * x * g * 2.;
    let log_surv = base - l_jmp * i1;
    let pd_at = -log_surv.exp_m1();
    let corr = if pd_at.val() > 0. {
        (base - l_jmp * (i2 - i1)).exp() * -(-l_jmp * gap).exp_m1() / pd_at
    } else {
        T::zero()
    };

    // Factor x out of both the first moment and the high node to keep
    // sensitivities regular at vanishing jump sizes and arrival rates.
    let rate = l_jmp / 3.;
    let e = decay_ratio(rate * i1);
    let mean = rate * j1 * e;
    let high = mean + (-rate * i2).exp() * (g * 2. / j1) * (decay_ratio(rate * gap) / e);
    let p = mean / high;
    let d = x * high;
    let mut pd = -base.exp_m1();
    let mut node_losses = [T::zero(); 4];
    for node in &mut node_losses {
        *node = lgd * pd;
        pd += (T::one() - pd) * d;
    }
    // Three Bernoulli averages give the binomial expectation and
    // preserve exactly saturated layers for any probability p.
    let tranches = [(0., 0.03), (0.03, 0.04), (0.07, 0.08)].map(|(ka, width)| {
        let mut v =
            node_losses.map(|loss| ((loss - ka) / width).max_val(T::zero()).min_val(T::one()));
        for n in (1..=3).rev() {
            for j in 0..n {
                let delta = v[j + 1] - v[j];
                v[j] += p * delta;
            }
        }
        v[0]
    });
    if l_jmp.val() == 0. {
        // Only the no-jump state is reachable at zero intensity.
        node_losses = [node_losses[0]; 4];
    }
    MortensenDate {
        log_surv,
        corr,
        node_losses,
        tranches,
    }
}

/// Mortensen (2006), specializing both factors to drift towards zero at 0.35
/// per year with exponential jumps in the systemic factor only. Five-year
/// survival and default correlation use the exact affine transforms.
///
/// The tranche approximation splits the systemic jump process into three
/// independent blocks of equal rate. Each block's fractional survival loss
/// $X$ is matched by a Bernoulli loss $d=\mathbb E\[X^2\]/\mathbb E\[X\]$ with
/// probability $p=\mathbb E\[X\]/d$. The four Binomial(3,p) nodes reproduce
/// both survival moments but approximate the shape of the tail.
/// The equity upfront is undiscounted. With zero interest, running
/// quotes use 20 quarterly premiums on average remaining balances
/// [as in Mortensen, equations 18–22](https://web-docs.stern.nyu.edu/salomon/docs/Credit2006/AM_BasketIntensities_wp05.pdf#page=11).
/// Invalid inputs or an inconsistent sequence of loss estimates leave
/// the affected quotes unavailable (NaN).
pub fn evaluate_mortensen_correlated_affine_intensity_cdo<T: Real>(
    cfg: &MortensenCorrelatedAffineIntensityCdoConfig<T>,
) -> MortensenCorrelatedAffineIntensityCdoReport<T> {
    let nan = T::from_f64(f64::NAN);
    if [
        cfg.systemic_intensity_level,
        cfg.idiosyncratic_intensity_level,
        cfg.systemic_factor_loading,
        cfg.systemic_jump_arrival_rate,
        cfg.systemic_jump_mean_size,
        cfg.loss_given_default,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite() || x.val() < 0.)
        || cfg.loss_given_default.val() > 1.
    {
        return MortensenCorrelatedAffineIntensityCdoReport {
            five_year_unconditional_survival: nan,
            five_year_default_probability: nan,
            implied_default_correlation: nan,
            equity_tranche_spread_bps: nan,
            mezzanine_tranche_spread_bps: nan,
            senior_tranche_spread_bps: nan,
            conditional_node_portfolio_losses: [nan; 4],
        };
    }
    let MortensenDate {
        log_surv,
        corr,
        node_losses,
        tranches: terminal,
    } = mortensen_at(cfg, T::from_f64(5.));
    let mut previous = [T::zero(); 2];
    let mut annuity = [T::zero(); 2];
    for j in 1..=20 {
        let losses = if j == 20 {
            terminal
        } else {
            mortensen_at(cfg, T::from_f64(f64::from(j) * 0.25)).tranches
        };
        for i in 0..2 {
            let current = losses[i + 1];
            if !(previous[i].val()..=1.).contains(&current.val()) {
                annuity[i] = nan;
            } else {
                annuity[i] += ((T::one() - previous[i]) + (T::one() - current)) * 0.125;
            }
            previous[i] = current;
        }
    }

    MortensenCorrelatedAffineIntensityCdoReport {
        five_year_unconditional_survival: log_surv.exp(),
        five_year_default_probability: -log_surv.exp_m1(),
        implied_default_correlation: corr,
        equity_tranche_spread_bps: terminal[0] * 10000.,
        mezzanine_tranche_spread_bps: terminal[1] * 10000. / annuity[0],
        senior_tranche_spread_bps: terminal[2] * 10000. / annuity[1],
        conditional_node_portfolio_losses: node_losses,
    }
}

/// Equal-weight finite pool and equally spaced, period-end premiums.
/// The illustrative grid has 125 names and 20 periods, quarterly over
/// five years. Reports assume zero discounting and no accrual on default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomogeneousCdoGrid {
    /// Number of names, from one through [`MAX_MARKOV_POOL_SIZE`].
    pub pool_size: usize,
    /// Number of equal intervals, from one through [`MAX_MARKOV_TIME_STEPS`].
    pub premium_periods: usize,
}

impl Default for HomogeneousCdoGrid {
    fn default() -> Self {
        Self {
            pool_size: 125,
            premium_periods: 20,
        }
    }
}

impl HomogeneousCdoGrid {
    fn validate<T: Real>(
        self,
        maturity: T,
        lgd: T,
        (a, d): (T, T),
        hazard: T,
        feedback: T,
    ) -> Result<(), MarkovLossSmileError> {
        if self.pool_size == 0
            || self.premium_periods == 0
            || ![maturity, lgd, a, d, hazard, feedback]
                .iter()
                .all(T::all_lanes_finite)
            || maturity.val() <= 0.
            || !(0. ..=1.).contains(&lgd.val())
            || a.val() < 0.
            || d.val() > 1.
            || a.val() >= d.val()
            || hazard.val() < 0.
            || feedback.val() < 0.
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid homogeneous CDO terms".into(),
            ));
        }
        if self.pool_size > MAX_MARKOV_POOL_SIZE || self.premium_periods > MAX_MARKOV_TIME_STEPS {
            return Err(MarkovLossSmileError::GridCapExceeded(
                "homogeneous CDO grid".into(),
            ));
        }
        Ok(())
    }
}

struct PoolLegs<T> {
    paid: T,
    protection: T,
    annuity: T,
    new_defaults: T,
    index_protection: T,
    index_annuity: T,
    survival: T,
    surviving_loss: T,
}

// Express cash flows per original pool notional. A seasoned contract only
// covers increments after its starting count. Sum each outstanding balance
// directly instead of differencing nearly exhausted cumulative losses.
fn pool_legs<T: Real>(
    p: &BirthWeights<T>,
    start: usize,
    lgd: T,
    (a, d): (T, T),
    t: T,
) -> PoolLegs<T> {
    let n = p.terminal.len() - 1;
    let width = d - a;
    let layer = |k| tranche_layer_loss(lgd * (k as f64 / n as f64), a, d);
    let paid = layer(start);
    let [
        mut protection,
        mut remaining,
        mut annuity,
        mut defaults,
        mut index_annuity,
        mut survival,
        mut surviving_loss,
    ] = [T::zero(); 7];
    for k in start..=n {
        let live = (n - k) as f64 / n as f64;
        let loss = layer(k);
        let outstanding = width - loss;
        let mass = p.terminal[k];
        protection += mass * (loss - paid);
        remaining += mass * outstanding;
        annuity += p.premium[k] * outstanding;
        defaults += mass * ((k - start) as f64 / n as f64);
        index_annuity += p.premium[k] * live;
        survival += mass * live;
        surviving_loss += mass * (live * (k as f64 / n as f64));
    }
    if protection.val() > remaining.val() {
        protection = width - paid - remaining;
    }
    if defaults.val() > survival.val() {
        defaults = T::from_f64((n - start) as f64 / n as f64) - survival;
    }
    PoolLegs {
        paid,
        protection,
        annuity: annuity * t,
        new_defaults: defaults,
        index_protection: lgd * defaults,
        index_annuity: index_annuity * t,
        survival,
        surviving_loss: lgd * surviving_loss,
    }
}

fn check_pool_outputs<T: Real>(values: [T; 4]) -> Result<(), MarkovLossSmileError> {
    if values.iter().all(T::all_lanes_finite) {
        Ok(())
    } else {
        Err(MarkovLossSmileError::NonFiniteResult(
            "non-finite homogeneous CDO report".into(),
        ))
    }
}

#[derive(Clone, Copy)]
enum BirthFeedback {
    Linear,
    Exponential,
}

impl BirthFeedback {
    // The pair specifies the cumulative baseline and per-default increment
    // (log multiplier for the exponential case) over the remaining horizon.
    fn run<T: Real>(
        self,
        [base, step]: [T; 2],
        grid: HomogeneousCdoGrid,
        starts: std::ops::RangeInclusive<usize>,
    ) -> Result<Vec<BirthWeights<T>>, MarkovLossSmileError> {
        let rates: Vec<_> = (0..grid.pool_size)
            .map(|k| match self {
                Self::Linear => base + step * k as f64,
                Self::Exponential => base * (step * k as f64).exp(),
            })
            .collect();
        birth_weights(&rates, grid.premium_periods, starts)
    }

    fn weights<T: Real>(
        self,
        params: [T; 2],
        grid: HomogeneousCdoGrid,
        starts: std::ops::RangeInclusive<usize>,
    ) -> Result<Vec<BirthWeights<T>>, MarkovLossSmileError> {
        if T::derivative_order() > 2 || !params.iter().any(|a| a.shares_recorded_node(a)) {
            return self.run(params, grid, starts);
        }
        // Keep the reverse tape independent of the number of Poisson terms
        // and premium dates. The chain depends on just two integrated inputs.
        fn lift_weights<S, T>(
            weights: Vec<BirthWeights<S>>,
            lift: impl Fn(S) -> T + Copy,
        ) -> Vec<BirthWeights<T>> {
            weights
                .into_iter()
                .map(|p| BirthWeights {
                    terminal: p.terminal.into_iter().map(lift).collect(),
                    premium: p.premium.into_iter().map(lift).collect(),
                })
                .collect()
        }
        let lift = |value, g: [f64; 2], h: [[f64; 2]; 2]| {
            T::lift_jet2_fn(
                &params,
                value,
                |i| ql_ad::ScaledJetCoeff::from_f64(g[i]),
                |i, j| ql_ad::ScaledJetCoeff::from_f64(h[i][j]),
            )
        };
        if T::needs_second_order() {
            let seed = std::array::from_fn(|i| ql_ad::Dual2::<2>::variable(params[i].val(), i));
            Ok(lift_weights(self.run(seed, grid, starts)?, |x| {
                lift(x.val, x.d1, x.d2)
            }))
        } else {
            let seed = std::array::from_fn(|i| ql_ad::Dual::<2>::variable(params[i].val(), i));
            Ok(lift_weights(self.run(seed, grid, starts)?, |x| {
                lift(x.val, x.d, [[0.; 2]; 2])
            }))
        }
    }
}

/// Local-intensity scenario inspired by Cousin & Laurent, *Hedging issues
/// for CDOs* (2008). The linear loss feedback is an illustrative specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinLaurentLocalIntensityCdoConfig<T> {
    /// Annual hazard per surviving name before the first default.
    pub base_portfolio_hazard_rate: T,
    /// Nonnegative sensitivity of the hazard multiplier to pool loss.
    pub contagion_convexity_slope: T,
    /// Tranche attachment as a fraction of pool notional.
    pub attachment_point: T,
    /// Tranche detachment above attachment, at most one.
    pub detachment_point: T,
    /// Recovery fraction in the closed unit interval.
    pub recovery_rate: T,
}

/// Output of [`evaluate_cousin_laurent_local_intensity_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinLaurentLocalIntensityCdoReport<T> {
    /// Expected cumulative portfolio loss as a fraction of initial notional.
    pub expected_portfolio_loss_fraction: T,
    /// Expected terminal hazard multiplier conditional on a name surviving.
    pub local_contagion_amplification: T,
    /// Expected loss divided by original tranche notional.
    pub expected_tranche_loss_fraction: T,
    /// Fair running spread in basis points.
    pub tranche_par_spread_bps: T,
}

/// Price a linear local-intensity specialization of the pure-birth chain
/// described by Cousin & Laurent (2008), section III, and Arnsdorf &
/// Halperin (2009), equations (8)–(10). At count k the surviving names
/// each have annual hazard λ₀(1 + α Lₖ), where Lₖ is the pool loss fraction.
pub fn try_evaluate_cousin_laurent_local_intensity_cdo_tranche<T: Real>(
    cfg: &CousinLaurentLocalIntensityCdoConfig<T>,
    maturity_years: T,
    grid: HomogeneousCdoGrid,
) -> Result<CousinLaurentLocalIntensityCdoReport<T>, MarkovLossSmileError> {
    TapeScope::rollback_on_err(|| {
        let (lambda, alpha) = (
            cfg.base_portfolio_hazard_rate,
            cfg.contagion_convexity_slope,
        );
        let (a, d) = (cfg.attachment_point, cfg.detachment_point);
        let lgd = T::one() - cfg.recovery_rate;
        grid.validate(maturity_years, lgd, (a, d), lambda, alpha)?;
        if cfg.recovery_rate.val() < 0. {
            return Err(MarkovLossSmileError::InvalidInput(
                "negative recovery".into(),
            ));
        }
        let base = lambda * maturity_years;
        let p = BirthFeedback::Linear.weights(
            [base, base * alpha * lgd / grid.pool_size as f64],
            grid,
            0..=0,
        )?;
        let v = pool_legs(&p[0], 0, lgd, (a, d), maturity_years);
        let amplification = T::one() + alpha * (v.surviving_loss / v.survival);
        let fraction = v.protection / (d - a);
        let spread = (v.protection / v.annuity) * 10_000.;
        check_pool_outputs([v.index_protection, amplification, fraction, spread])?;
        Ok(CousinLaurentLocalIntensityCdoReport {
            expected_portfolio_loss_fraction: v.index_protection,
            local_contagion_amplification: amplification,
            expected_tranche_loss_fraction: fraction,
            tranche_par_spread_bps: spread,
        })
    })
}

/// Illustrative five-year, 125-name scenario with quarterly premiums.
/// Returns NaNs on failure. Use [`try_evaluate_cousin_laurent_local_intensity_cdo_tranche`]
/// for an explicit grid and typed errors.
pub fn evaluate_cousin_laurent_local_intensity_cdo_tranche<T: Real>(
    cfg: &CousinLaurentLocalIntensityCdoConfig<T>,
) -> CousinLaurentLocalIntensityCdoReport<T> {
    try_evaluate_cousin_laurent_local_intensity_cdo_tranche(
        cfg,
        T::from_f64(5.),
        HomogeneousCdoGrid::default(),
    )
    .unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        CousinLaurentLocalIntensityCdoReport {
            expected_portfolio_loss_fraction: nan,
            local_contagion_amplification: nan,
            expected_tranche_loss_fraction: nan,
            tranche_par_spread_bps: nan,
        }
    })
}

/// Index hedge scenario based on Cousin, Jeanblanc & Laurent,
/// [*Hedging CDO Tranches in a Markovian Environment* (2010)](https://doi.org/10.1007/978-3-642-14660-2_1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinJeanblancLaurentMarkovianCdoSpec<S> {
    /// Annual hazard per surviving name before the first default.
    pub baseline_default_intensity: S,
    /// Nonnegative slope of log hazard against the defaulted fraction.
    pub contagion_amplification_beta: S,
    /// Fraction of names already defaulted, in the closed unit interval.
    pub realized_default_fraction: S,
    /// Tranche attachment as a fraction of original pool notional.
    pub tranche_attachment_point: S,
    /// Relative observed upward index spread jump on default.
    pub index_cds_spread_sensitivity: S,
}

/// Output of [`evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinJeanblancLaurentMarkovianCdoReport<S> {
    /// Current portfolio loss intensity in basis points per year.
    pub state_contagion_loss_intensity_bps: S,
    /// Value change on the next default per original tranche face.
    pub tranche_default_jump_exposure: S,
    /// Scenario hedge in index notional per original tranche face.
    pub markovian_index_cds_hedge_ratio: S,
    /// Fair running spread for the remaining tranche in basis points.
    pub fair_contagion_tranche_spread_bps: S,
}

/// Multiplicative default contagion following section 2.2 of the 2010 chapter.
/// Each survivor has annual hazard λ₀ exp(β k/N).
/// Between counts, mix the adjacent states linearly and weight jump
/// scenarios by their default intensities. At an interior count the
/// derivative with respect to the realized fraction uses the right limit.
///
/// Following equations (2.25)–(2.27), include immediate settlement and
/// hold the running coupon fixed. This scenario omits accrued premium
/// and uses a relative observed index spread jump times the pre-default
/// par spread and the post-default risky annuity for index repricing. It
/// minimizes expected squared jump P&L. Positive hedge means buy index
/// protection against a sold tranche. With no jump intensity the jump and
/// hedge are zero. An exhausted tranche has zero remaining spread and risk.
pub fn try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo<S: Real>(
    cfg: &CousinJeanblancLaurentMarkovianCdoSpec<S>,
    detachment: S,
    loss_given_default: S,
    maturity_years: S,
    grid: HomogeneousCdoGrid,
) -> Result<CousinJeanblancLaurentMarkovianCdoReport<S>, MarkovLossSmileError> {
    TapeScope::rollback_on_err(|| {
        let (lambda, beta) = (
            cfg.baseline_default_intensity,
            cfg.contagion_amplification_beta,
        );
        let (a, d, lgd) = (cfg.tranche_attachment_point, detachment, loss_given_default);
        let (realized, shock) = (
            cfg.realized_default_fraction,
            cfg.index_cds_spread_sensitivity,
        );
        grid.validate(maturity_years, lgd, (a, d), lambda, beta)?;
        if !realized.all_lanes_finite()
            || !(0. ..=1.).contains(&realized.val())
            || !shock.all_lanes_finite()
            || shock.val() < 0.
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid realized default fraction or index spread jump".into(),
            ));
        }
        let zero = S::zero();
        if realized.val() == 1. {
            return Ok(CousinJeanblancLaurentMarkovianCdoReport::flat(zero));
        }
        let n = grid.pool_size;
        // Compare fractions before multiplying. For example, 0.58 times
        // 100 can round below 58 and select the wrong one-sided risk.
        let nearest = (realized.val() * n as f64).round() as usize;
        let start = if nearest as f64 / n as f64 > realized.val() {
            nearest - 1
        } else {
            nearest
        };
        let left = start as f64 / n as f64;
        let right = (start + 1) as f64 / n as f64;
        let w = (realized - left) / (right - left);
        let step = beta / n as f64;
        let p = BirthFeedback::Exponential.weights(
            [lambda * maturity_years, step],
            grid,
            start..=(start + 2).min(n),
        )?;
        let v: Vec<_> = p
            .iter()
            .enumerate()
            .map(|(i, p)| pool_legs(p, start + i, lgd, (a, d), maturity_years))
            .collect();
        let mix = |f: fn(&PoolLegs<S>) -> S| f(&v[0]) * (S::one() - w) + f(&v[1]) * w;
        let width = d - a;
        let spread = if v[0].paid.val() == width.val() {
            zero
        } else {
            mix(|u| u.protection) / mix(|u| u.annuity)
        };
        // Factor LGD out of the index jump before squaring it.
        let index_per_lgd = mix(|u| u.new_defaults) / mix(|u| u.index_annuity);
        let mut intensity = zero;
        let mut jump = zero;
        let mut cross = zero;
        let mut square = zero;
        for (i, pair) in v.windows(2).enumerate() {
            let (before, after) = (&pair[0], &pair[1]);
            let k = start + i;
            let prior = if i == 0 { S::one() - w } else { w };
            let mass = prior * ((n - k) as f64 / n as f64) * (step * k as f64).exp();
            let tranche_jump = (after.paid - before.paid + (after.protection - before.protection)
                - spread * (after.annuity - before.annuity))
                / width;
            let index_jump = shock * index_per_lgd * after.index_annuity + 1. / n as f64;
            intensity += mass;
            jump += mass * tranche_jump;
            cross += mass * tranche_jump * index_jump;
            square += mass * index_jump * index_jump;
        }
        let state_bps = lambda * intensity * lgd * 10_000.;
        let spread_bps = spread * 10_000.;
        let (jump, hedge) = if lambda.val() == 0. || lgd.val() == 0. {
            (zero, zero)
        } else {
            (jump / intensity, (cross / square) / lgd)
        };
        check_pool_outputs([state_bps, jump, hedge, spread_bps])?;
        Ok(CousinJeanblancLaurentMarkovianCdoReport {
            state_contagion_loss_intensity_bps: state_bps,
            tranche_default_jump_exposure: jump,
            markovian_index_cds_hedge_ratio: hedge,
            fair_contagion_tranche_spread_bps: spread_bps,
        })
    })
}

impl<S: Real> CousinJeanblancLaurentMarkovianCdoReport<S> {
    fn flat(value: S) -> Self {
        Self {
            state_contagion_loss_intensity_bps: value,
            tranche_default_jump_exposure: value,
            markovian_index_cds_hedge_ratio: value,
            fair_contagion_tranche_spread_bps: value,
        }
    }
}

/// Illustrative five-year, 125-name scenario with quarterly premiums,
/// 60% LGD and detachment min(A + 3%, 100%). Returns NaNs on failure.
/// Use [`try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo`]
/// for explicit terms and typed errors.
pub fn evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo<S: Real>(
    cfg: &CousinJeanblancLaurentMarkovianCdoSpec<S>,
) -> CousinJeanblancLaurentMarkovianCdoReport<S> {
    TapeScope::rollback_on_err(|| {
        let d = (cfg.tranche_attachment_point + 0.03).min_val(S::one());
        try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            cfg,
            d,
            S::from_f64(0.6),
            S::from_f64(5.),
            HomogeneousCdoGrid::default(),
        )
    })
    .unwrap_or_else(|_| CousinJeanblancLaurentMarkovianCdoReport::flat(S::from_f64(f64::NAN)))
}

/// Configuration for the Duffie, Eckner, Horel & Saita (2009, *Journal of Finance*
/// 64(5), 2089-2123) unobservable frailty-factor correlated default & tail loss model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieEcknerHorelSaitaFrailtySpec<S> {
    /// Observable covariate baseline hazard intensity $\lambda_t^{\text{obs}}$ (e.g. 0.014).
    pub observable_covariate_hazard: S,
    /// Posterior mean of latent macroeconomic frailty factor $\hat{Y}_t$ (e.g. 0.35).
    pub posterior_frailty_factor_mean: S,
    /// Posterior variance / uncertainty of latent frailty factor $\Sigma_{Y,t} \ge 0$ (e.g. 0.22).
    pub posterior_frailty_variance: S,
    /// Frailty loading coefficient $\gamma_{\text{frail}} \ge 0$ (e.g. 0.68).
    pub frailty_loading_gamma: S,
    /// Portfolio senior tail loss attachment threshold $K_{\text{tail}} \in [0, 1)$ (e.g. 0.10).
    pub portfolio_tail_loss_threshold: S,
}

/// Output report for [`evaluate_duffie_eckner_horel_saita_frailty_correlated_default`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieEcknerHorelSaitaFrailtyReport<S> {
    /// Frailty-filtered marginal default intensity $\mathbb{E}[\lambda_i | \mathcal{F}_t]$ (in bps/yr).
    pub frailty_filtered_hazard_bps: S,
    /// Second moment of the frailty multiplier divided by its squared mean.
    pub frailty_tail_clustering_multiplier: S,
    /// Unavailable (NaN) without a horizon, dynamics and loss severity.
    pub frailty_senior_tail_loss_bps: S,
    /// Zero if the loading vanishes, otherwise unavailable (NaN).
    pub omitted_frailty_tail_bias_bps: S,
}

/// Current intensity moments under a Gaussian posterior for Y in
/// [Duffie et al. (2009), equations 1–4](https://www.darrellduffie.com/uploads/1/4/8/0/148007615/duffieecknerhorelsaita2009.pdf#page=10).
/// The current posterior alone leaves future portfolio losses unidentified.
#[inline]
pub fn evaluate_duffie_eckner_horel_saita_frailty_correlated_default<S: Real>(
    cfg: &DuffieEcknerHorelSaitaFrailtySpec<S>,
) -> DuffieEcknerHorelSaitaFrailtyReport<S> {
    let (lambda, mean, variance, gamma, k) = (
        cfg.observable_covariate_hazard,
        cfg.posterior_frailty_factor_mean,
        cfg.posterior_frailty_variance,
        cfg.frailty_loading_gamma,
        cfg.portfolio_tail_loss_threshold,
    );
    let nan = S::from_f64(f64::NAN);
    if ![lambda, mean, variance, gamma, k]
        .iter()
        .all(S::all_lanes_finite)
        || lambda.val() < 0.
        || variance.val() < 0.
        || gamma.val() < 0.
        || !(0. ..1.).contains(&k.val())
    {
        return DuffieEcknerHorelSaitaFrailtyReport {
            frailty_filtered_hazard_bps: nan,
            frailty_tail_clustering_multiplier: nan,
            frailty_senior_tail_loss_bps: nan,
            omitted_frailty_tail_bias_bps: nan,
        };
    }
    let log_variance = gamma * (variance * gamma);
    let exponent = gamma * mean + log_variance * 0.5;
    let hazard = if lambda.val() == 0. && !lambda.has_nonzero_derivative_lanes() {
        S::zero()
    } else if exponent.val() > 700. && lambda.val() > 0. {
        (lambda.ln() + exponent).exp()
    } else {
        weighted_exp(exponent, lambda)
    };
    DuffieEcknerHorelSaitaFrailtyReport {
        frailty_filtered_hazard_bps: hazard * 10_000.,
        frailty_tail_clustering_multiplier: log_variance.exp(),
        frailty_senior_tail_loss_bps: nan,
        omitted_frailty_tail_bias_bps: if gamma.val() == 0. { S::zero() } else { nan },
    }
}

/// Configuration for the Brigo, Pallavicini & Torresetti (2007, *Risk* June 2007,
/// 88-93) Generalized Poisson Loss (GPL) multi-cluster CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoPallaviciniTorresettiGplCdoSpec<S> {
    /// Idiosyncratic single-name Poisson hazard rate $\lambda_1 \ge 0$ (e.g. 0.012).
    pub idiosyncratic_poisson_intensity: S,
    /// Sector-cluster simultaneous default intensity $\lambda_{\text{sec}} \ge 0$ (e.g. 0.0045).
    pub sector_cluster_poisson_intensity: S,
    /// Systemic armageddon multi-default Poisson intensity $\lambda_{\text{sys}} \ge 0$ (e.g. 0.0012).
    pub systemic_armageddon_intensity: S,
    /// Portfolio loss-given-default $1 - R \in [0, 1]$ (e.g. 0.60).
    pub portfolio_loss_given_default: S,
    /// Super-senior tranche attachment point $K_A \in [0, 1)$ (e.g. 0.15).
    pub senior_tranche_attachment: S,
}

/// Output report for [`evaluate_brigo_pallavicini_torresetti_gpl_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoPallaviciniTorresettiGplCdoReport<S> {
    /// Expected portfolio loss intensity at inception, in bp per year.
    pub expected_portfolio_loss_bps: S,
    /// Systemic + sector cluster share of total portfolio loss variance $\in [0, 1]$.
    pub cluster_loss_variance_share: S,
    /// Zero for a lossless layer, otherwise unavailable (NaN) without payment terms.
    pub senior_tranche_par_spread_bps: S,
    /// Unavailable (NaN) without a calibration across attachment points.
    pub implied_base_correlation_steepness: S,
}

/// [Generalized Poisson loss model, §7](https://www.ma.imperial.ac.uk/~dbrigo/gpl.pdf#page=22),
/// illustrated for 100 names with 1-, 8- and 35-name events. Initial pool
/// event rates are 100 times the supplied rates. The count cap has no
/// effect at first order in time. At zero severity the variance share
/// takes its limiting value, and with no arrivals it is undefined.
#[inline]
pub fn evaluate_brigo_pallavicini_torresetti_gpl_cdo<S: Real>(
    cfg: &BrigoPallaviciniTorresettiGplCdoSpec<S>,
) -> BrigoPallaviciniTorresettiGplCdoReport<S> {
    let rates = [
        cfg.idiosyncratic_poisson_intensity,
        cfg.sector_cluster_poisson_intensity,
        cfg.systemic_armageddon_intensity,
    ];
    let (g, k) = (
        cfg.portfolio_loss_given_default,
        cfg.senior_tranche_attachment,
    );
    let nan = S::from_f64(f64::NAN);
    if rates.iter().any(|r| !r.all_lanes_finite() || r.val() < 0.)
        || !g.all_lanes_finite()
        || !(0. ..=1.).contains(&g.val())
        || !k.all_lanes_finite()
        || !(0. ..1.).contains(&k.val())
    {
        return BrigoPallaviciniTorresettiGplCdoReport {
            expected_portfolio_loss_bps: nan,
            cluster_loss_variance_share: nan,
            senior_tranche_par_spread_bps: nan,
            implied_base_correlation_steepness: nan,
        };
    }
    let [single, sector, systemic] = rates.map(|r| r * g);
    let scale = rates.into_iter().map(S::val).fold(0., f64::max);
    let share = if scale > 0. {
        let [x, y, z] = rates.map(|r| r / scale);
        let clusters = y * 64. + z * 1225.;
        clusters / (x + clusters)
    } else {
        nan
    };
    BrigoPallaviciniTorresettiGplCdoReport {
        expected_portfolio_loss_bps: (single + sector * 8. + systemic * 35.) * 10_000.,
        cluster_loss_variance_share: share,
        senior_tranche_par_spread_bps: if scale == 0. || k.val() >= g.val() {
            S::zero()
        } else {
            nan
        },
        implied_base_correlation_steepness: nan,
    }
}

// ---------------------------------------------------------------------------
// Schönbucher & Schubert (2001) — Copula-Dependent Default Intensity Jump
// ---------------------------------------------------------------------------

/// Specification for the Schönbucher & Schubert (2001) model of copula-implied
/// survival-conditional hazard rate jumps upon contagious reference entity default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherSchubertCopulaJumpSpec<S> {
    /// Marginal hazard rate of obligor `i` before conditioning on joint survival.
    pub obligor_baseline_hazard: S,
    /// Defaulted reference entity `j` cumulative survival probability `u_j = S_j(tau_j)` in (0, 1] (e.g. 0.88).
    pub defaulted_entity_survival_u: S,
    /// Surviving obligor `i` cumulative survival probability `u_i = S_i(tau_j)` in (0, 1] (e.g. 0.91).
    pub surviving_obligor_survival_u: S,
    /// Clayton copula lower-tail dependence parameter `theta_clayton >= 0` (e.g. 0.65).
    pub clayton_tail_dependence_theta: S,
    /// Loss given default `LGD` in [0, 1] (e.g. 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_schonbucher_schubert_copula_intensity_jump`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherSchubertCopulaJumpMetrics<S> {
    /// Post-contagion hazard rate `lambda_i^+` of surviving obligor `i` (annualized).
    pub post_default_hazard_rate: S,
    /// Ratio of conditional hazards immediately after and before the default.
    pub hazard_jump_multiplier: S,
    /// Instantaneous CDS spread jump `Delta s_i` upon contagious default (bps).
    pub cds_spread_jump_bps: S,
    /// Post/pre survival ratio. One at independence, otherwise unavailable (NaN).
    pub conditional_survival_drop_ratio: S,
}

/// Evaluates the Schönbucher & Schubert (2001) copula-dependent default intensity jump model.
///
/// Under a Clayton survival copula, conditioning on both names surviving
/// gives `h_i = lambda_i u_i^(-theta) / (u_i^(-theta) + u_j^(-theta) - 1)`.
/// The other name's default multiplies this hazard by `1 + theta`
/// [as in equations 26–27](https://citeseerx.ist.psu.edu/document?doi=9c201ee43ae8b517ad70bd78dc72839bf5b8c9e1&repid=rep1&type=pdf).
/// The instantaneous spread change is LGD times the hazard change. A
/// survival ratio over a future interval needs that interval's survival.
#[inline(always)]
pub fn evaluate_schonbucher_schubert_copula_intensity_jump<S: Real>(
    spec: &SchonbucherSchubertCopulaJumpSpec<S>,
) -> SchonbucherSchubertCopulaJumpMetrics<S> {
    let (lambda, u_j, u_i, theta, lgd) = (
        spec.obligor_baseline_hazard,
        spec.defaulted_entity_survival_u,
        spec.surviving_obligor_survival_u,
        spec.clayton_tail_dependence_theta,
        spec.loss_given_default,
    );
    let nan = S::from_f64(f64::NAN);
    if ![lambda, u_j, u_i, theta, lgd]
        .iter()
        .all(S::all_lanes_finite)
        || lambda.val() < 0.
        || theta.val() < 0.
        || u_i.val() <= 0.
        || u_i.val() > 1.
        || u_j.val() <= 0.
        || u_j.val() > 1.
        || !(0. ..=1.).contains(&lgd.val())
    {
        return SchonbucherSchubertCopulaJumpMetrics {
            post_default_hazard_rate: nan,
            hazard_jump_multiplier: nan,
            cds_spread_jump_bps: nan,
            conditional_survival_drop_ratio: nan,
        };
    }
    // Normalize by the larger inverse power, including when both
    // survival probabilities are tiny and close together.
    let log_i = theta * u_i.ln();
    let ratio = theta * ql_math::scaled_math::log_ratio(u_i, u_j);
    let (pre, jump) = if ratio.val() > 1. {
        let den = S::one() - (-ratio).exp() * log_i.exp_m1();
        (
            weighted_exp(-ratio, lambda) / den,
            weighted_exp(theta.ln() - ratio, lambda) / den,
        )
    } else {
        let pre = lambda / (ratio.exp() - log_i.exp_m1());
        (pre, pre * theta)
    };
    SchonbucherSchubertCopulaJumpMetrics {
        post_default_hazard_rate: pre + jump,
        hazard_jump_multiplier: S::one() + theta,
        cds_spread_jump_bps: lgd * jump * 10_000.,
        conditional_survival_drop_ratio: if theta.val() == 0. { S::one() } else { nan },
    }
}

// ---------------------------------------------------------------------------
// Frey & Backhaus (2008) — Interacting Default Intensities & Portfolio CDO Hedging
// ---------------------------------------------------------------------------

/// Homogeneous linear feedback in [Frey & Backhaus, equation 9](https://statmath.wu.ac.at/~frey/publications/frey-backhaus-credit-derivatives.pdf#page=5)
/// with per-default increment α/N in a large pool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyBackhausInteractingCdoSpec<S> {
    /// Nonnegative baseline annual hazard per survivor.
    pub baseline_default_intensity: S,
    /// Nonnegative annual hazard increment per unit defaulted fraction.
    pub contagion_interaction_alpha: S,
    /// Current realized default fraction in `[0, 1]`.
    pub current_default_fraction: S,
    /// Attachment as a fraction of original face in `[0, 1)`.
    pub tranche_attachment_point: S,
    /// Fraction lost on each default in `[0, 1]`.
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_frey_backhaus_interacting_intensity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyBackhausInteractingCdoMetrics<S> {
    /// Current annual rate λ₀ + αm.
    pub interacting_obligor_intensity: S,
    /// Cumulative pool loss at five years, including prior defaults.
    pub expected_5y_portfolio_loss_fraction: S,
    /// Running spread in basis points for remaining protection.
    pub interacting_tranche_spread_bps: S,
    /// Index protection bought per original face of tranche protection sold.
    pub dynamic_cds_index_hedge_ratio: S,
}

/// Mean-field limit m′ = (1−m)(λ₀+αm). The five-year layer detaches at
/// min(A + 5%, 100%). At zero interest, accrual on default makes the
/// premium base the integral of outstanding face (section 3.3).
///
/// The index hedge is the infinitesimal next-default gain ratio at
/// fixed par coupons, including settlement, as in [Frey & Backhaus,
/// equation 16](https://statmath.wu.ac.at/~frey/publications/frey-backhaus-hedging-CDOs.pdf#page=10).
/// Use the right default increment at a strike. With no jump risk the
/// hedge is zero. Paid losses do not enter future protection. Invalid
/// inputs return NaNs.
pub fn evaluate_frey_backhaus_interacting_intensity_cdo<S: Real>(
    spec: &FreyBackhausInteractingCdoSpec<S>,
) -> FreyBackhausInteractingCdoMetrics<S> {
    let (base, alpha, m, a, g) = (
        spec.baseline_default_intensity,
        spec.contagion_interaction_alpha,
        spec.current_default_fraction,
        spec.tranche_attachment_point,
        spec.loss_given_default,
    );
    let (zero, one, t) = (S::zero(), S::one(), S::from_f64(5.));
    if ![base, alpha, m, a, g].iter().all(S::all_lanes_finite)
        || base.val() < 0.
        || alpha.val() < 0.
        || !(0. ..=1.).contains(&m.val())
        || !(0. ..1.).contains(&a.val())
        || !(0. ..=1.).contains(&g.val())
    {
        let nan = S::from_f64(f64::NAN);
        return FreyBackhausInteractingCdoMetrics {
            interacting_obligor_intensity: nan,
            expected_5y_portfolio_loss_fraction: nan,
            interacting_tranche_spread_bps: nan,
            dynamic_cds_index_hedge_ratio: nan,
        };
    }
    let h = base + alpha * m;
    let r = base + alpha;
    if h.val() == 0. && (!h.has_nonzero_derivative_lanes() || r.val() * 5. > 745.) {
        return FreyBackhausInteractingCdoMetrics {
            interacting_obligor_intensity: h,
            expected_5y_portfolio_loss_fraction: g * m,
            interacting_tranche_spread_bps: zero,
            dynamic_cds_index_hedge_ratio: zero,
        };
    }
    // At horizon u the surviving fraction is (1−m)e^(−ru)/den.
    // The integral per survivor is −log(den)/(α(1−m)).
    let flow = |start: S, u: S| {
        let x = r * u;
        let b = if x.val().is_infinite() {
            one / r
        } else {
            u * decay_ratio(x)
        };
        let e = (-x).exp();
        let hazard = base + alpha * start;
        let change = hazard * b;
        let den = e + change;
        let y = alpha * (one - start);
        if den.val() == 0. {
            return (one, (r.ln() - hazard.ln()) / y, zero);
        }
        let duration = if (y * b).val() < 0.5 {
            b * log_ratio(-y * b)
        } else {
            -den.ln() / y
        };
        (change / den, duration, e / den)
    };
    let q = one - m;
    let (gain, duration, surviving) = flow(m, t);
    let initial = g * m;
    let added = g * (q * gain);
    let d = (a + 0.05).min_val(one);
    let width = d - a;
    let mut result = FreyBackhausInteractingCdoMetrics {
        interacting_obligor_intensity: h,
        expected_5y_portfolio_loss_fraction: initial + added,
        interacting_tranche_spread_bps: zero,
        dynamic_cds_index_hedge_ratio: zero,
    };
    let lower = (-m).mul_add(g, a);
    let upper = (-m).mul_add(g, d);
    if m.val() == 1. || upper.val() <= 0. || added.val() < lower.val() {
        return result;
    }
    // Time to each strike. The odds h/(1−m) grow at rate r.
    let hit = |gap: S, k: S| {
        let odds = gap / (g - k);
        let x = odds * r / h;
        if x.val().is_infinite() {
            (odds.ln() + r.ln() - h.ln()) / r
        } else {
            (odds / h) * log_ratio(x)
        }
    };
    let (entry, start, before, open) = if lower.val() <= 0. {
        (zero, m, zero, upper)
    } else {
        (hit(lower, a), a / g, lower, width)
    };
    let full = d.val() < g.val() && added.val() >= upper.val();
    let active = if full {
        hit(upper, d) - entry
    } else {
        t - entry
    };
    let (active_gain, live, _) = flow(start, active);
    let x = r * active;
    let face = g * (one - start);
    let during = if x.val() < 0.5 {
        // Near exhaustion, subtract the mean new loss from the open
        // face. Directly subtracting two survival areas can change sign.
        let b = decay_ratio(x);
        let y = alpha * (one - start) * active * b;
        let mean = x * decay_moment2(x) - b * y * log_remainder(-y);
        active * (open - face * mean)
    } else {
        (d - g) * active + face * live
    };
    let annuity = width * entry + during;
    let payout = if full { open } else { added - before };
    let coupon = payout / annuity;
    result.interacting_tranche_spread_bps = coupon * 10_000.;
    if h.val() > 0. && g.val() > 0. {
        // Settlement cancels the initial loss in each change of value.
        // Since h·∂ₘm(u) = h(u)(1−m(u))/q, integrating h·∂ₘm
        // on the live interval gives its new defaults divided by q.
        // Scale both gains by h·duration / LGD.
        let terminal = (h + alpha * q * gain) * duration * surviving;
        let index = terminal + gain * gain;
        let jump = if full { zero } else { terminal };
        let balance = (one - start) / q * active_gain;
        let premium = payout * (duration / annuity) * balance;
        result.dynamic_cds_index_hedge_ratio = (jump + premium) / index / width;
    }
    result
}

/// Specification for the Di Graziano & Rogers (2009) continuous-time Markov-chain
/// regime-modulated CDO tranche model (*International Journal of Theoretical and Applied Finance* 12(1)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrazianoRogersMarkovCdoSpec<S: Real> {
    /// Default intensity in calm Markov state $\lambda_0 \ge 0$.
    pub calm_regime_intensity: S,
    /// Default intensity in stressed Markov state $\lambda_1 \ge \lambda_0$.
    pub stressed_regime_intensity: S,
    /// Regime transition rate from calm to stressed $q_{01} \ge 0$.
    pub transition_rate_to_stressed: S,
    /// Regime transition rate from stressed to calm $q_{10} \ge 0$.
    pub transition_rate_to_calm: S,
    /// Probability weight currently in stressed regime $p_1 \in [0, 1]$.
    pub initial_stressed_regime_prob: S,
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point: S,
    /// Tranche detachment point $K_D > K_A$.
    pub detachment_point: S,
    /// Loss given default $1 - R \in [0, 1]$.
    pub loss_given_default: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Tranche maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Di Graziano & Rogers (2009) Markov-modulated CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrazianoRogersMarkovCdoMetrics<S: Real> {
    /// Expected regime-averaged cumulative portfolio loss $\mathbb{E}\[L_T\]$.
    pub expected_portfolio_loss: S,
    /// Expected tranche loss fraction $\mathbb{E}[\ell_{[K_A, K_D]}(T)]$.
    pub expected_tranche_loss_fraction: S,
    /// Par Markov-modulated CDO tranche spread (bps).
    pub markov_tranche_spread_bps: S,
    /// Expected loss less loss at the mean, in basis points of layer face.
    pub regime_switching_convexity_bps: S,
}

// Density of the stressed occupation fraction u, excluding the two atoms
// of paths with no switches. Kovchegov, Meredith & Nir (2010), section 2.1.1.
fn occupation_density<T: Real>(u: T, a: T, b: T, initial: T) -> T {
    let v = T::one() - u;
    let (left, right) = (a * v, b * u);
    let z = left * right;
    let (scale, i0, i1_over_root) = if z.val() <= 4. {
        // I0(2 sqrt(z)), I1(2 sqrt(z))/sqrt(z) are analytic even when a*b=0.
        const SERIES: [[f64; 18]; 2] = {
            let mut s = [[1.; 18]; 2];
            let mut n = 1;
            while n < 18 {
                s[0][n] = s[0][n - 1] / (n * n) as f64;
                s[1][n] = s[0][n] / (n + 1) as f64;
                n += 1;
            }
            s
        };
        (
            (-left - right).exp(),
            lift_maclaurin(z, &SERIES[0]),
            lift_maclaurin(z, &SERIES[1]),
        )
    } else {
        let root = z.sqrt();
        let delta = left.sqrt() - right.sqrt();
        let scaled = |order| ql_math::modified_bessel_i_exp_weighted(order, root * 2.);
        ((-delta * delta).exp(), scaled(0.), scaled(1.) / root)
    };
    let calm = T::one() - initial;
    scale * ((calm * a + initial * b) * i0 + (calm * v + initial * u) * a * b * i1_over_root)
}

// Large-pool loss, normalized layer loss, and unconsumed layer face.
// When a layer can be exhausted, integrate its smaller side directly.
fn regime_layer<S: Real>(spec: &GrazianoRogersMarkovCdoSpec<S>, t: S) -> [S; 3] {
    let rates = [
        spec.transition_rate_to_stressed,
        spec.transition_rate_to_calm,
    ];
    let hazards = [spec.calm_regime_intensity, spec.stressed_regime_intensity];
    let Ok([calm, stress]) = crate::structural_and_migration::two_state_default(rates, hazards, t)
    else {
        return [S::from_f64(f64::NAN); 3];
    };
    let (p, lgd) = (spec.initial_stressed_regime_prob, spec.loss_given_default);
    let (one, zero) = (S::one(), S::zero());
    let mean = lgd * ((one - p) * calm[2] + p * stress[2]);
    let (ka, kd) = (spec.attachment_point, spec.detachment_point);
    let width = kd - ka;
    let payoff = |loss: S| ((loss - ka) / width).max_val(zero).min_val(one);
    let balance = |loss: S, survival: S| {
        if kd.val() >= lgd.val() {
            ((kd - lgd + lgd * survival) / width).min_val(one)
        } else {
            ((kd - loss) / width).max_val(zero).min_val(one)
        }
    };
    let [h0, h1] = hazards.map(|x| x * t);
    let loss = |h: S| -lgd * (-h).exp_m1();
    let (lo, hi) = (loss(h0), loss(h1));
    if kd.val() <= lo.val() || ka.val() >= hi.val() || ka.val() <= lo.val() && kd.val() >= hi.val()
    {
        let survival = (one - p) * (calm[0] + calm[1]) + p * (stress[0] + stress[1]);
        return [mean, payoff(mean), balance(mean, survival)];
    }
    let [a, b] = rates.map(|r| r * t);
    let (mut used, mut live) = (zero, zero);
    let mut add = |h: S, weight: S| {
        let v = loss(h);
        used += weight * payoff(v);
        live += weight * balance(v, (-h).exp());
    };
    add(h0, (one - p) * (-a).exp());
    add(h1, p * (-b).exp());
    let mut cuts = vec![zero, one];
    // Move strike crossings with the inputs to retain payoff curvature.
    for k in [ka, kd] {
        if k.val() > lo.val() && k.val() < hi.val() {
            cuts.push((-(-k / lgd).ln_1p() - h0) / (h1 - h0));
        }
    }
    let total = a.val() + b.val();
    if total > 16. {
        // At high switching rates almost all mass lies near a/(a+b).
        let center = a.val() / total;
        let scale = ((2. * center * (1. - center) + 1. / total) / total).sqrt();
        for offset in [-40., -16., -8., -4., -2., 0., 2., 4., 8., 16., 40.] {
            let x = center + offset * scale;
            if x > 0. && x < 1. {
                cuts.push(S::from_f64(x));
            }
        }
    }
    cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
    let gl = gauss_legendre(16);
    for w in cuts.windows(2) {
        let step = w[1] - w[0];
        if step.val() == 0. {
            continue;
        }
        for (x, weight) in gl.unit_interval() {
            let u = w[0] + step * x;
            add(
                h0 + (h1 - h0) * u,
                occupation_density(u, a, b, p) * step * weight,
            );
        }
    }
    if used.val() < live.val() {
        [mean, used, one - used]
    } else {
        [mean, one - live, live]
    }
}

/// Two-state, homogeneous large-pool specialization of [Di Graziano &
/// Rogers, equations 19–22](https://citeseerx.ist.psu.edu/document?doi=1f995a8e7fd0aff559c8f9af05c9e618d3b88a1c&repid=rep1&type=pdf#page=11).
/// Switching changes the hazard without an immediate default. Premiums
/// are paid on remaining principal at 20 equally spaced dates without
/// accrual on default. Protection settles at loss. Invalid inputs return
/// NaNs. Exhaustion before the first payment leaves no finite par spread.
pub fn evaluate_graziano_rogers_markov_cdo_tranche<S: Real>(
    spec: &GrazianoRogersMarkovCdoSpec<S>,
) -> GrazianoRogersMarkovCdoMetrics<S> {
    let (t, r, g) = (
        spec.maturity_years,
        spec.risk_free_rate,
        spec.loss_given_default,
    );
    let (a, d) = (spec.attachment_point, spec.detachment_point);
    let (h0, h1) = (spec.calm_regime_intensity, spec.stressed_regime_intensity);
    let (q0, q1) = (
        spec.transition_rate_to_stressed,
        spec.transition_rate_to_calm,
    );
    let p = spec.initial_stressed_regime_prob;
    let nan = S::from_f64(f64::NAN);
    if ![t, r, g, a, d, h0, h1, q0, q1, p]
        .iter()
        .all(S::all_lanes_finite)
        || t.val() <= 0.
        || h0.val() < 0.
        || h1.val() < h0.val()
        || q0.val() < 0.
        || q1.val() < 0.
        || !(0. ..=1.).contains(&p.val())
        || !(0. ..=1.).contains(&g.val())
        || a.val() < 0.
        || a.val() >= d.val()
        || d.val() > 1.
    {
        return GrazianoRogersMarkovCdoMetrics {
            expected_portfolio_loss: nan,
            expected_tranche_loss_fraction: nan,
            markov_tranche_spread_bps: nan,
            regime_switching_convexity_bps: nan,
        };
    }
    let (zero, one) = (S::zero(), S::one());
    let [mean, loss, remaining] = regime_layer(spec, t);
    let at_mean = ((mean - a) / (d - a)).max_val(zero).min_val(one);
    let anchor = if r.val() < 0. { t } else { zero };
    let discount = |u: S| (-r * (u - anchor)).exp();
    let step = t / 20.;
    let mut annuity = discount(t) * remaining;
    for j in 1..20 {
        let u = step * f64::from(j);
        annuity += discount(u) * regime_layer(spec, u)[2];
    }
    annuity *= step;

    // Integrate the protection leg by parts. With negative rates
    // integrate loss still to come to keep both terms nonnegative.
    let mut protection = discount(if r.val() < 0. { zero } else { t }) * loss;
    if r.val() != 0. || r.has_nonzero_derivative_lanes() {
        let mut cuts = vec![zero, t];
        for strike in [a, d] {
            if strike.val() <= 0. || strike.val() >= g.val() {
                continue;
            }
            let h = -(-strike / g).ln_1p();
            for rate in [h0, h1] {
                if rate.val() * t.val() > h.val() {
                    cuts.push(h / rate);
                }
            }
            // With frequent switching a sharp transition occurs near
            // the crossing under the stationary average hazard.
            let switches = q0.val() + q1.val();
            if switches * t.val() > 16. {
                let p = q0.val() / switches;
                let gap = h1.val() - h0.val();
                let average = h0.val() + p * gap;
                if average > 0. {
                    let center = h.val() / average;
                    let scale = gap / average
                        * ((2. * p * (1. - p) * center + 1. / switches) / switches).sqrt();
                    for j in [-16., -4., 0., 4., 16.] {
                        let u = center + j * scale;
                        if u > 0. && u < t.val() {
                            cuts.push(S::from_f64(u));
                        }
                    }
                }
            }
        }
        cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
        let gl = gauss_legendre(16);
        let mut integral = zero;
        for w in cuts.windows(2) {
            let dt = w[1] - w[0];
            if dt.val() == 0. {
                continue;
            }
            for (x, weight) in gl.unit_interval() {
                let u = w[0] + dt * x;
                let [_, used, live] = regime_layer(spec, u);
                let change = if r.val() >= 0. {
                    used
                } else if used.val() > 0.5 {
                    remaining - live
                } else {
                    used - loss
                };
                integral += discount(u) * change * dt * weight;
            }
        }
        protection += r * integral;
    }
    GrazianoRogersMarkovCdoMetrics {
        expected_portfolio_loss: mean,
        expected_tranche_loss_fraction: loss,
        markov_tranche_spread_bps: if annuity.val() > 0. {
            protection / annuity * 1e4
        } else {
            nan
        },
        regime_switching_convexity_bps: (loss - at_mean) * 1e4,
    }
}

/// Input specification for the Herbertsson (2008) matrix-analytic default contagion
/// synthetic CDO tranche model (`evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche`).
///
/// Reference: Herbertsson, A. (2008), "Pricing synthetic CDO tranches in a model with default
/// contagion using the matrix-analytic approach," *Journal of Credit Risk* 4(4), 3–35.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HerbertssonMatrixContagionCdoSpec<S: Real> {
    /// Nonnegative annual hazard per surviving name before the first default.
    pub baseline_hazard_rate: S,
    /// Nonnegative increase in each surviving name's annual hazard per default.
    pub contagion_jump_intensity: S,
    /// Attachment as a fraction of original pool notional.
    pub tranche_attachment: S,
    /// Positive width as a fraction of pool notional. Detachment is at most one.
    pub tranche_width: S,
    /// Loss given default in the closed unit interval.
    pub loss_given_default: S,
    /// Tranche maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HerbertssonMatrixContagionCdoMetrics<S: Real> {
    /// Contagion-amplified effective portfolio hazard rate $\lambda_{\text{eff}}$ over $[0, T]$.
    pub contagion_amplified_hazard_rate: S,
    /// Expected portfolio loss fraction $\mathbb{E}\[L_T\]$ including Markov jump contagion.
    pub expected_portfolio_loss_fraction: S,
    /// Expected loss divided by original tranche notional.
    pub expected_tranche_loss_fraction: S,
    /// Fair matrix-analytic contagion CDO tranche par spread in basis points.
    pub matrix_analytic_tranche_spread_bps: S,
}

/// Constant per-default increments in Herbertsson (2008), section 5.1.
/// The transition k → k+1 occurs at rate (N-k)(λ₀+k Δλ). The effective
/// hazard is −log(E[(N−N_T)/N])/T. Premiums follow section 2.2 at zero rates.
pub fn try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche<S: Real>(
    spec: &HerbertssonMatrixContagionCdoSpec<S>,
    grid: HomogeneousCdoGrid,
) -> Result<HerbertssonMatrixContagionCdoMetrics<S>, MarkovLossSmileError> {
    TapeScope::rollback_on_err(|| {
        let (lambda, jump) = (spec.baseline_hazard_rate, spec.contagion_jump_intensity);
        let (a, width) = (spec.tranche_attachment, spec.tranche_width);
        let (t, lgd) = (spec.maturity_years, spec.loss_given_default);
        let d = a + width;
        grid.validate(t, lgd, (a, d), lambda, jump)?;
        let p = BirthFeedback::Linear.weights([lambda * t, jump * t], grid, 0..=0)?;
        let v = pool_legs(&p[0], 0, lgd, (a, d), t);
        let hazard = if v.survival.val() > 0.5 {
            -(-v.new_defaults).ln_1p() / t
        } else {
            -v.survival.ln() / t
        };
        let fraction = v.protection / (d - a);
        let spread = (v.protection / v.annuity) * 10_000.;
        check_pool_outputs([hazard, v.index_protection, fraction, spread])?;
        Ok(HerbertssonMatrixContagionCdoMetrics {
            contagion_amplified_hazard_rate: hazard,
            expected_portfolio_loss_fraction: v.index_protection,
            expected_tranche_loss_fraction: fraction,
            matrix_analytic_tranche_spread_bps: spread,
        })
    })
}

/// Illustrative 125-name scenario with 20 equal premium periods over the
/// supplied maturity. Returns NaNs on failure. The [`try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche`]
/// variant accepts an explicit grid and returns typed errors.
pub fn evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche<S: Real>(
    spec: &HerbertssonMatrixContagionCdoSpec<S>,
) -> HerbertssonMatrixContagionCdoMetrics<S> {
    try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
        spec,
        HomogeneousCdoGrid::default(),
    )
    .unwrap_or_else(|_| {
        let nan = S::from_f64(f64::NAN);
        HerbertssonMatrixContagionCdoMetrics {
            contagion_amplified_hazard_rate: nan,
            expected_portfolio_loss_fraction: nan,
            expected_tranche_loss_fraction: nan,
            matrix_analytic_tranche_spread_bps: nan,
        }
    })
}

/// Input specification for the Longstaff & Rajan (2008) three-factor portfolio credit
/// jump-loss CDO pricing model (`evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo`).
///
/// Reference: Longstaff, F. A., & Rajan, A. (2008), "An empirical analysis of the pricing of
/// collateralized debt obligations," *Journal of Finance* 63(2), 529–563.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongstaffRajanThreeFactorCdoSpec<S: Real> {
    /// Idiosyncratic single-name default arrival intensity $\lambda_1 \ge 0$ (mean jump size $0.48\%$, e.g., `0.85`).
    pub idiosyncratic_jump_intensity: S,
    /// Sector/industry cluster default arrival intensity $\lambda_2 \ge 0$ (mean jump size $6.0\%$, e.g., `0.16`).
    pub sector_cluster_jump_intensity: S,
    /// Macroeconomic catastrophic default arrival intensity $\lambda_3 \ge 0$ (mean jump size $35.0\%$, e.g., `0.018`).
    pub catastrophic_macro_jump_intensity: S,
    /// Tranche attachment point $K_A \in [0, 1)$ (e.g., `0.07`).
    pub tranche_attachment: S,
    /// Tranche detachment point $K_A < K_D \le 1$ (e.g., `0.10`).
    pub tranche_detachment: S,
    /// Maturity horizon $T \ge 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongstaffRajanThreeFactorCdoMetrics<S: Real> {
    /// Total expected annualized portfolio loss rate $\sum_{k=1}^3 \gamma_k \lambda_k$ (in basis points).
    pub total_portfolio_loss_rate_bps: S,
    /// Share of portfolio loss attributable to sector and catastrophic jump factors.
    pub systemic_cluster_loss_share: S,
    /// Expected cumulative tranche loss fraction over $[0, T]$.
    pub expected_tranche_loss_fraction: S,
    /// Fair Longstaff–Rajan three-factor CDO tranche spread in basis points.
    pub three_factor_tranche_spread_bps: S,
}

// Longstaff and Rajan (2008), equations 1, 2 and 15. The quoted jump
// sizes are fractions of the remaining pool, so log survival is additive.
// The largest binary64 attachment below one keeps the three count limits
// below 7,800, 610 and 90. No state space grows with intensity.
const LOSS_JUMPS: [f64; 3] = [0.0048, 0.06, 0.35];

fn poisson_layer<T: Real>(means: [T; 3], a: T, d: T) -> T {
    use ql_ad::ScaledJetCoeff as W;
    use ql_math::scaled_math::{scaled_exp_m1, scaled_ln_1p};
    let w = W::from_f64;
    let [h, s, b] = LOSS_JUMPS.map(|x| -scaled_ln_1p(w(-x)));
    let original = d;
    let d = if d.val() == 1. { T::one() } else { d };
    let width = d - a;
    let start = -scaled_ln_1p(w(-a.val()));
    let end = if d.val() == 1. {
        // A unit detachment has no finite exhaustion point. Split at
        // half remaining tranche face, and integrate its exact tail below.
        start + w(std::f64::consts::LN_2)
    } else {
        -scaled_ln_1p(w(-d.val()))
    };
    // First count strictly above the strike. A count exactly at the
    // strike keeps the right-hand derivative with respect to that strike.
    let count = |x: W, step: W| {
        if x.hi < 0. {
            return 0;
        }
        let n = (x / step).to_f64().floor() as usize;
        n + usize::from((x - step * (n as f64)).hi >= 0.)
    };
    // Integrate remaining face if one driver alone is likely to exhaust
    // the layer, or if expected pool survival is below half (1-A).
    let short = means
        .iter()
        .zip([h, s, b])
        .any(|(m, step)| m.val() >= count(end, step) as f64)
        || means
            .iter()
            .zip(LOSS_JUMPS)
            .map(|(m, j)| m.val() * j)
            .sum::<f64>()
            > start.to_f64() + std::f64::consts::LN_2;
    let tail = |i: usize, lambda: T, short: bool| {
        if i == 0 {
            T::from_f64(f64::from(!short))
        } else if short {
            ql_math::poisson_cdf(i as u64 - 1, lambda)
        } else {
            ql_math::incomplete_gamma_p(T::from_f64(i as f64), lambda)
        }
    };
    let n = count(end, h);
    let tails: Vec<_> = (0..=n).map(|i| tail(i, means[0], short)).collect();
    // Summation by parts over the private count. Between the two edge
    // jumps the payoff increments are geometric. A single suffix table
    // serves every combination of sector and macro counts.
    let mut suffix = vec![T::zero(); n + 1];
    for i in (0..n).rev() {
        let w = LOSS_JUMPS[0] * (-(i as f64) * h.to_f64()).exp();
        suffix[i] = suffix[i + 1] + tails[i + 1] * w;
    }
    let conditional = |x: W| {
        let first = count(start - x, h);
        let full = count(end - x, h);
        if first >= full {
            return tails[full];
        }
        let last = full - 1;
        let gap = |i: usize, k: T, level: W| {
            let at = x + h * (i as f64);
            // Preserve a layer whose two endpoints surround the same
            // rounded jump loss. Compute its edge gaps before rounding.
            let gap = if k.val() != 1. && (level - at).is_zero() {
                0.
            } else if k.val() < 0.5 {
                (-scaled_exp_m1(-at) - w(k.val())).to_f64()
            } else {
                (w(1. - k.val()) - ql_math::scaled_math::scaled_exp(-at)).to_f64()
            };
            T::from_f64(gap) - (k - k.val())
        };
        let open = gap(first, a, start);
        let close = -gap(last, d, end);
        let middle = (suffix[first] - suffix[last]) * (-x.to_f64()).exp();
        (tails[first] * open + middle + tails[full] * close) / width
    };
    let aggregate = |means: [T; 3], short: bool, conditional: &dyn Fn(W) -> T| {
        let mass = |step: W, lambda: T| {
            (0..count(end, step))
                .map(|j| ql_math::poisson_pmf(j as u64, lambda))
                .collect::<Vec<_>>()
        };
        let sector = mass(s, means[1]);
        let systemic = mass(b, means[2]);
        let live = |p: T| p.val() != 0. || p.has_nonzero_derivative_lanes();
        let mut value = if short {
            T::zero()
        } else {
            tail(systemic.len(), means[2], false)
        };
        for (k, &p) in systemic.iter().enumerate() {
            if !live(p) {
                continue;
            }
            let x = b * (k as f64);
            let cut = count(end - x, s);
            let mut inner = if short {
                T::zero()
            } else {
                tail(cut, means[1], false)
            };
            for (j, &q) in sector[..cut].iter().enumerate() {
                if live(q) {
                    inner += q * conditional(s * (j as f64) + x);
                }
            }
            value += p * inner;
        }
        if short { T::one() - value } else { value }
    };
    let value = aggregate(means, short, &conditional);
    if d.val() < 1. {
        return value;
    }
    // For N ~ Poisson(m), (1-g)^n P_m(n) = exp(-mg) P_{m(1-g)}(n).
    // Remove exactly the unconsumed principal on the saturated states.
    let shifted: [T; 3] = core::array::from_fn(|i| means[i] * (1. - LOSS_JUMPS[i]));
    let upper: Vec<_> = (0..=n).map(|i| tail(i, shifted[0], false)).collect();
    let probability = aggregate(shifted, false, &|x| upper[count(end - x, h)]);
    let decay = means
        .iter()
        .zip(LOSS_JUMPS)
        .fold(T::zero(), |z, (&m, g)| z + m * g);
    let loss = value - (-decay - width.ln()).exp() * probability;
    if original.has_nonzero_derivative_lanes() {
        loss * width / (original - a)
    } else {
        loss
    }
}

// Zero-rate continuous premium on the remaining layer. Integrate in
// expected event count x. For a bounded payoff the nth derivative in x
// is bounded by both 2^n and sqrt(n!/x^n) (Poisson finite differences
// and Cauchy–Schwarz). These panel widths keep the 16-point Gauss error
// below 1e−16 per unit length, even when the layer is only an atom wide.
fn poisson_fee<T: Real>(rates: [T; 3], a: T, d: T, t: T, loss: T) -> T {
    let peak = rates.into_iter().map(T::val).fold(0., f64::max);
    let sum = |x: [T; 3]| x[0] + x[1] + x[2];
    let rule = gauss_legendre(16);
    let short = peak * t.val() < 0.05 && (t.val() < 1e-100 || t.has_nonzero_derivative_lanes());
    let mut annuity = T::zero();
    let (means, annual) = if peak * t.val() > 10. {
        // Remaining layer <= pool survival / (1−A). Truncating after
        // another 44 mean-loss units bounds the discarded premium even
        // when the integrated arrival rates would overflow.
        let scaled = rates.map(|r| r / peak);
        let total = sum(scaled);
        let mix = scaled.map(|r| r / total);
        let jump = sum(core::array::from_fn(|i| mix[i] * LOSS_JUMPS[i]));
        let edge = if d.val() < 1. && d.has_nonzero_derivative_lanes() {
            d
        } else {
            a
        };
        let limit = (44. - (-edge.val()).ln_1p()) / jump.val();
        if peak * t.val() * total.val() > limit {
            if d.val() == 1. && d.has_nonzero_derivative_lanes() {
                // A moving unit detachment changes the whole premium
                // base, even after pool survival becomes negligible.
                let extra = (d - 1.) / (d - a);
                annuity = extra * (peak / limit) * total * t - extra;
            }
            (mix.map(|q| q * limit), (loss * total / limit) * peak)
        } else {
            (rates.map(|r| r * t), loss / t)
        }
    } else {
        (
            rates.map(|r| r * t),
            if short { T::zero() } else { loss / t },
        )
    };
    let end = sum(means).val().max(1.);
    let (mut start, mut charge) = (0_f64, annual);
    while start < end {
        let stop = (start + (4. * start.sqrt()).max(7.)).min(end);
        for (u, w) in rule.unit_interval() {
            let time = (start + (stop - start) * u) / end;
            let weight = w * ((stop - start) / end);
            let used = if short {
                // L(T)/T = integral_0^1 L'(u T) du remains differentiable
                // at zero maturity. Keep the time tangent over the input jet.
                let c = ql_ad::Jet1::<T>::constant;
                let x = ql_ad::Jet1::variable(t * time);
                let layer = poisson_layer(rates.map(|r| c(r) * x), c(a), c(d));
                charge += layer.dv * weight;
                layer.v
            } else {
                poisson_layer(means.map(|m| m * time), a, d)
            };
            annuity += (T::one() - used) * weight;
        }
        start = stop;
    }
    charge / annuity
}

/// Reduced Longstaff–Rajan model with constant, independent Poisson
/// intensities and proportional jumps of 0.48%, 6% and 35%. Premium
/// accrues continuously on outstanding tranche face at zero interest
/// [as in equations 21–24](https://www.nber.org/system/files/working_papers/w12210/w12210.pdf#page=19).
/// With no arrivals the systemic share is zero. At zero maturity the
/// spread is the instantaneous layer loss rate. Strike derivatives at
/// atoms use the right limit. Invalid inputs return NaNs.
pub fn evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo<S: Real>(
    spec: &LongstaffRajanThreeFactorCdoSpec<S>,
) -> LongstaffRajanThreeFactorCdoMetrics<S> {
    let rates = [
        spec.idiosyncratic_jump_intensity,
        spec.sector_cluster_jump_intensity,
        spec.catastrophic_macro_jump_intensity,
    ];
    let (a, d, t) = (
        spec.tranche_attachment,
        spec.tranche_detachment,
        spec.maturity_years,
    );
    if !(rates.iter().all(|x| x.all_lanes_finite() && x.val() >= 0.)
        && [a, d, t].iter().all(Real::all_lanes_finite)
        && 0. <= a.val()
        && a.val() < d.val()
        && d.val() <= 1.
        && t.val() >= 0.)
    {
        let nan = S::from_f64(f64::NAN);
        return LongstaffRajanThreeFactorCdoMetrics {
            total_portfolio_loss_rate_bps: nan,
            systemic_cluster_loss_share: nan,
            expected_tranche_loss_fraction: nan,
            three_factor_tranche_spread_bps: nan,
        };
    }
    let scale = if rates.iter().all(|x| x.val() < 1e-300) {
        10_000.
    } else {
        1.
    };
    let [l1, l2, l3] = core::array::from_fn(|i| rates[i] * (LOSS_JUMPS[i] * scale));
    let rate = l1 + l2 + l3;
    let share = if rate.val() > 0. {
        (l2 + l3) / rate
    } else {
        S::zero()
    };
    let total = rates
        .iter()
        .zip(LOSS_JUMPS)
        .map(|(r, g)| r.val() * t.val() * g)
        .sum::<f64>();
    let whole = a.val() == 0.
        && d.val() == 1.
        && !a.has_nonzero_derivative_lanes()
        && !d.has_nonzero_derivative_lanes();
    let loss = if total > 10_000. {
        // Expected remaining pool face exp(-total) is below the grid even
        // after scaling by the inverse of the smallest possible width.
        if d.val() == 1. && d.has_nonzero_derivative_lanes() {
            (S::one() - a) / (d - a)
        } else {
            S::one()
        }
    } else if whole {
        let integrated = rates
            .iter()
            .zip(LOSS_JUMPS)
            .fold(S::zero(), |z, (&r, g)| z + r * t * g);
        -(-integrated).exp_m1()
    } else {
        poisson_layer(rates.map(|r| r * t), a, d)
    };
    let pool_bps = rate * (10_000. / scale);
    let spread = if whole {
        pool_bps
    } else if rates.iter().zip(LOSS_JUMPS).all(|(r, g)| {
        r.val() == 0. && !r.has_nonzero_derivative_lanes()
            || d.val() < g
            || d.val() == g && !d.has_nonzero_derivative_lanes()
    }) {
        // Any single arrival exhausts the layer.
        (rates[0] + rates[1] + rates[2]) * 10_000.
    } else {
        poisson_fee(rates, a, d, t, loss) * 10_000.
    };
    LongstaffRajanThreeFactorCdoMetrics {
        total_portfolio_loss_rate_bps: pool_bps,
        systemic_cluster_loss_share: share,
        expected_tranche_loss_fraction: loss,
        three_factor_tranche_spread_bps: spread,
    }
}

/// Configuration for the Chapovsky, Rennie & Tavares (2007, *International Journal of Theoretical
/// and Applied Finance*, 10(4), 633–652) stochastic common-intensity portfolio CDO tranche model
/// ([`try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChapovskyRennieTavaresCdoSpec<S> {
    /// Initial annual systemic hazard $\lambda_0$ (e.g., 0.018).
    pub baseline_systemic_hazard_rate: S,
    /// Square-root diffusion loading $\sigma_\lambda$ (e.g., 0.032).
    pub systemic_intensity_volatility: S,
    /// Systemic jump intensity arrival rate $\mu_J$ (e.g., 0.08).
    pub systemic_jump_arrival_rate: S,
    /// Tranche attachment point $K_A \in [0, 1)$ (e.g., 0.03).
    pub tranche_attachment_point: S,
    /// Tranche detachment point $K_D \in (K_A, 1]$ (e.g., 0.07).
    pub tranche_detachment_point: S,
}

/// Output metrics for [`try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChapovskyRennieTavaresCdoMetrics<S> {
    /// Moment-matched log-integrated hazard standard deviation $\Sigma_\Lambda(T)$.
    /// Zero for a deterministic hazard. At that boundary this diagnostic
    /// uses the right loading sensitivity on each pure axis and a fixed
    /// zero at singular points. Loss derivatives use the variance directly.
    pub integrated_hazard_log_volatility: S,
    /// Expected cumulative portfolio loss fraction $\mathbb{E}\[L_T\]$.
    pub expected_portfolio_loss_fraction: S,
    /// Expected mezzanine tranche loss fraction $\mathbb{E}[L_{[K_A, K_D]}]$.
    pub expected_tranche_loss_fraction: S,
    /// Fair running tranche spread (bps).
    pub fair_tranche_spread_bps: S,
}

// Zero drift, deterministic mark and independent Brownian and Poisson
// innovations. For H=∫λ ds the variance of the integrated martingale is
// ∫₀ᵗ(t−s)²[σ²(λ₀+μjs)+μj²]ds by the isometry.
fn common_hazard_moments<S: Real>(s: &ChapovskyRennieTavaresCdoSpec<S>, j: S, t: S) -> [S; 3] {
    let (lambda, sigma, mu) = (
        s.baseline_systemic_hazard_rate,
        s.systemic_intensity_volatility,
        s.systemic_jump_arrival_rate,
    );
    let drift = mu * j * t;
    let mean = t * (lambda + drift * 0.5);
    let variance = (sigma * sigma * (lambda + drift * 0.25) + mu * j * j) * t * t * t / 3.;
    // Factor out the nonnegative loading on either pure axis. Taking
    // sqrt(x²) directly loses the right derivative and small curvatures.
    let fixed_zero = |x: S| x.val() == 0. && !x.has_nonzero_derivative_lanes();
    let from_cv = |x: S| {
        if x.val() > 1. {
            let y = S::one() / x;
            (x.ln() * 2. + (y * y).ln_1p()).sqrt()
        } else {
            x * log_ratio(x * x).sqrt()
        }
    };
    let log_sigma = if lambda.val() > 0. && (fixed_zero(mu) || fixed_zero(j)) {
        from_cv(sigma * (t / 3.).sqrt() / lambda.sqrt())
    } else if mean.val() > 0. && mu.val() > 0. && fixed_zero(sigma) {
        from_cv(j * mu.sqrt() * (t / 3.).sqrt() / (lambda + drift * 0.5))
    } else if variance.val() > 0. {
        from_cv(variance.sqrt() / mean)
    } else {
        S::zero()
    };
    [mean, variance, log_sigma]
}

fn lognormal_hazard_loss<S: Real>([mean, variance, sigma]: [S; 3], a: S, b: S) -> S {
    let lgd = S::from_f64(0.60);
    if a.val() >= lgd.val() {
        return S::zero();
    }
    let m = mean.val();
    let width = 16. * sigma.val();
    let inside = |x: f64| -lgd.val() * (-m * x.exp()).exp_m1();
    if variance.val() == 0.
        || (sigma.val() < 0.003 && m <= 10. && inside(-width) > a.val() && inside(width) < b.val())
    {
        // Away from kinks, expand E[exp(-H)]/exp(-m) to fourth order
        // in w=Var(H)/m² using E[H^k]=m^k(1+w)^(k(k−1)/2). This avoids
        // singular quadrature sensitivities as the jump rate vanishes.
        let correction = if m > 0. && m <= 10. {
            let f = variance / mean;
            let w = f / mean;
            let c3 = ((mean / 48. - 0.25) * mean + 2. / 3.) * mean - 1. / 6.;
            let c4 =
                (((mean / 384. - 1. / 16.) * mean + 11. / 24.) * mean - 9. / 8.) * mean + 5. / 8.;
            variance * (f * (w * (f * c4 + c3) + mean / 8. - 0.5) + 0.5)
        } else if m > 0. {
            variance * (variance * 0.125 + 0.5 - variance / mean * 0.5)
        } else {
            S::zero()
        };
        let loss = -lgd * ((-mean).exp_m1() + (-mean).exp() * correction);
        return ((loss - a) / (b - a)).max_val(S::zero()).min_val(S::one());
    }
    if !sigma.val().is_finite() {
        return S::from_f64(f64::NAN);
    }
    let location = mean.ln() - sigma * sigma * 0.5;
    let threshold = |k: S| {
        if k.val() <= 0. {
            S::from_f64(-39.)
        } else if k.val() >= lgd.val() {
            S::from_f64(39.)
        } else {
            ((-(-k / lgd).ln_1p()).ln() - location) / sigma
        }
    };
    // Above detachment the layer is exhausted. Between the strikes
    // integrate the excess, allowing for the first-moment normal tilt.
    let (za, zb) = (threshold(a), threshold(b));
    let cap = b.min_val(lgd);
    let extent = cap - a;
    if b.val() < lgd.val()
        && (zb.val() - za.val()).abs() < 0.125
        && b.val() - a.val() <= 0.125 * a.val().min(lgd.val() - b.val())
    {
        // Integrate in strike over a thin layer to avoid differencing
        // nearly equal log thresholds, including in the strike Greeks.
        let rule = gauss_legendre(16);
        let mut tail = S::zero();
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let z = threshold(a + (b - a) * ((x + 1.) * 0.5));
            tail += (if zb.val() < 0. { z } else { -z }).norm_cdf() * (w * 0.5);
        }
        return if zb.val() < 0. { S::one() - tail } else { tail };
    }
    // When the median lies above mid-layer, price the remaining
    // balance. A nearly exhausted layer then stays inside its bounds.
    let remaining = -lgd.val() * (-location.val().exp()).exp_m1() > a.val() + 0.5 * extent.val();
    let mut value = extent
        * if remaining {
            za.norm_cdf()
        } else {
            (-zb).norm_cdf()
        };
    let lo = za.max_val(S::from_f64(-12.));
    let hi = zb.min_val(S::from_f64((lo.val().max(sigma.val()) + 12.).min(39.)));
    if hi.val() > lo.val() {
        let panels = ((hi.val() - lo.val()) * sigma.val().max(1.) * 0.5).ceil() as usize;
        let half = (hi - lo) / (2. * panels as f64);
        let rule = gauss_legendre(16);
        for j in 0..panels {
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = lo + half * (2. * j as f64 + 1. + x);
                let hazard = (location + sigma * z).exp();
                let excess = if remaining {
                    lgd * (-hazard).exp() - (lgd - cap)
                } else {
                    -lgd * (-hazard).exp_m1() - a
                };
                value += half * w * z.norm_pdf() * excess;
            }
        }
    }
    (if remaining { extent - value } else { value }) / (b - a)
}

fn valid_common_hazard<S: Real>(s: &ChapovskyRennieTavaresCdoSpec<S>) -> bool {
    let (a, d) = (s.tranche_attachment_point, s.tranche_detachment_point);
    [
        s.baseline_systemic_hazard_rate,
        s.systemic_intensity_volatility,
        s.systemic_jump_arrival_rate,
        a,
        d,
    ]
    .iter()
    .all(|x| x.all_lanes_finite() && x.val() >= 0.)
        && a.val() < d.val()
        && d.val() <= 1.
}

/// Five-year, zero-drift specialization of [Chapovsky, Rennie & Tavares
/// (2007), equation 21](https://doi.org/10.1142/S0219024907004330).
/// The common hazard obeys dλ = σ√λ dW + j dN with Poisson rate μ.
/// `jump_size` is the fixed increase j in annual hazard at one arrival.
/// The model generates the survival curve from the initial intensity.
///
/// Match a lognormal distribution to the first two moments of integrated
/// hazard H at each of 20 quarterly dates. Homogeneous loss is
/// `0.6 (1 - exp(-H))`. The zero-interest running premium uses average
/// outstanding principal in each quarter. Reject inconsistent loss paths.
pub fn try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo<S: Real>(
    spec: &ChapovskyRennieTavaresCdoSpec<S>,
    jump_size: S,
) -> Result<ChapovskyRennieTavaresCdoMetrics<S>, crate::TrancheError> {
    use crate::TrancheError;
    let (a, d) = (spec.tranche_attachment_point, spec.tranche_detachment_point);
    if !valid_common_hazard(spec) || !jump_size.all_lanes_finite() || jump_size.val() < 0. {
        return Err(TrancheError::Domain);
    }
    TapeScope::rollback_on_err(|| {
        let horizon = S::from_f64(5.);
        let terminal = common_hazard_moments(spec, jump_size, horizon);
        let pool = lognormal_hazard_loss(terminal, S::zero(), S::one());
        let mut previous = 0.;
        let mut consistent = true;
        let (loss, spread) = super::basket_and_copula::tranche_legs(horizon, S::zero(), |t| {
            let moments = if t.val() == 5. {
                terminal
            } else {
                common_hazard_moments(spec, jump_size, t)
            };
            let current = lognormal_hazard_loss(moments, a, d);
            consistent &= (previous..=1.).contains(&current.val());
            previous = current.val();
            current
        });
        let bps = spread * 10_000.;
        if ![pool, loss, bps, terminal[2]]
            .iter()
            .all(S::all_lanes_finite)
        {
            return Err(TrancheError::Numerical);
        }
        if !consistent {
            return Err(TrancheError::InconsistentLoss);
        }
        Ok(ChapovskyRennieTavaresCdoMetrics {
            integrated_hazard_log_volatility: terminal[2],
            expected_portfolio_loss_fraction: pool,
            expected_tranche_loss_fraction: loss,
            fair_tranche_spread_bps: bps,
        })
    })
}

/// The original signature lacks a jump size. Use it for the diffusion
/// limit with zero fixed arrival rate. A positive or active arrival rate
/// requires [`try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo`].
/// A layer attached at or above 60% remains lossless for any mark.
/// Unavailable results and invalid inputs return NaNs.
pub fn evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo<S: Real>(
    spec: &ChapovskyRennieTavaresCdoSpec<S>,
) -> ChapovskyRennieTavaresCdoMetrics<S> {
    let rate = spec.systemic_jump_arrival_rate;
    if rate.val() == 0.
        && !rate.has_nonzero_derivative_lanes()
        && let Ok(v) =
            try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(spec, S::zero())
    {
        return v;
    }
    let nan = S::from_f64(f64::NAN);
    let layer = if valid_common_hazard(spec) && spec.tranche_attachment_point.val() >= 0.6 {
        S::zero()
    } else {
        nan
    };
    ChapovskyRennieTavaresCdoMetrics {
        integrated_hazard_log_volatility: nan,
        expected_portfolio_loss_fraction: nan,
        expected_tranche_loss_fraction: layer,
        fair_tranche_spread_bps: layer,
    }
}

/// Parameters of the homogeneous Gamma common-hazard illustration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenIntensityGammaCdoSpec<S> {
    /// Unconditional annual obligor mean intensity $\bar{\lambda}$ (e.g., 0.019).
    pub obligor_mean_hazard_rate: S,
    /// Common systemic factor loading $a_{\text{sys}} \in \[0, 1\]$ (e.g., 0.42).
    pub systemic_intensity_loading: S,
    /// Five-year gamma shape parameter $\nu_\Gamma > 0$ (e.g., 1.85).
    pub gamma_process_shape_nu: S,
    /// Mezzanine/senior tranche attachment point $K_A$ (e.g., 0.06).
    pub tranche_attachment_point: S,
    /// Tranche detachment point $K_D > K_A$ (e.g., 0.12).
    pub tranche_detachment_point: S,
}

/// Output metrics for [`evaluate_mortensen_intensity_gamma_structural_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenIntensityGammaCdoMetrics<S> {
    /// Integrated 5-year systemic cumulant variance $\text{Var}(\Lambda_T^{\text{sys}})$.
    pub integrated_systemic_intensity_variance: S,
    /// Implied pairwise default time correlation $\rho_\tau$.
    pub implied_default_time_correlation: S,
    /// Expected normalized tranche loss fraction $\mathbb{E}[L_{[K_A, K_D]}]$.
    pub expected_tranche_loss_fraction: S,
    /// Annualized running spread for quarterly premiums in basis points.
    pub mortensen_tranche_spread_bps: S,
}

/// Large-pool illustration using the conditional survival in
/// [Mortensen, equation 11](https://w4.stern.nyu.edu/salomon/docs/Credit2006/AM_BasketIntensities_wp05.pdf#page=8).
/// The common cumulative hazard follows the Gamma subordinator with drift
/// in [Mai, example 4.3.4](https://mediatum.ub.tum.de/doc/969547/868035.pdf#page=102).
/// For an affine jump-intensity approximation see
/// [`evaluate_mortensen_correlated_affine_intensity_cdo`].
///
/// The annual input is mean intensity. At five years the deterministic hazard is
/// (1−a)λT and the common integrated hazard has shape ν and mean aλT.
/// The homogeneous pool has 60% LGD. With zero discounting the protection
/// leg is terminal loss. Quarterly premiums use the average balance at
/// each interval's endpoints, including half-period accrual on losses
/// [as in Mortensen, equations 18–22](https://web-docs.stern.nyu.edu/salomon/docs/Credit2006/AM_BasketIntensities_wp05.pdf#page=11).
/// At zero intensity default-time correlation takes its continuous limit,
/// zero. Invalid inputs return NaNs.
pub fn evaluate_mortensen_intensity_gamma_structural_cdo_tranche<S: Real>(
    spec: &MortensenIntensityGammaCdoSpec<S>,
) -> MortensenIntensityGammaCdoMetrics<S> {
    let (lambda, a, nu, ka, kd) = (
        spec.obligor_mean_hazard_rate,
        spec.systemic_intensity_loading,
        spec.gamma_process_shape_nu,
        spec.tranche_attachment_point,
        spec.tranche_detachment_point,
    );
    if !([lambda, a, nu, ka, kd].iter().all(Real::all_lanes_finite)
        && lambda.val() >= 0.
        && (0. ..=1.).contains(&a.val())
        && nu.val() > 0.
        && 0. <= ka.val()
        && ka.val() < kd.val()
        && kd.val() <= 1.)
    {
        let nan = S::from_f64(f64::NAN);
        return MortensenIntensityGammaCdoMetrics {
            integrated_systemic_intensity_variance: nan,
            implied_default_time_correlation: nan,
            expected_tranche_loss_fraction: nan,
            mortensen_tranche_spread_bps: nan,
        };
    }
    let fixed = lambda * (S::one() - a) * 5.;
    let annual = lambda * a;
    let common = annual * 5.;
    let scale = common / nu;
    // For s ≤ t the joint survival is exp(-ξ₂ s - ξ₁ (t-s)).
    // Integrating both orderings gives Corr(τ₁,τ₂) = 2ξ₁/ξ₂ - 1.
    // Use log(1+θ²/(1+2θ)) and cancel the common mean near zero.
    let (h, correlation) = if scale.val() <= 1. {
        let pair = S::one() - a + a * log_ratio(scale * 2.);
        let ratio = scale / (S::one() + scale * 2.);
        (
            common * log_ratio(scale),
            (a / (pair * 2.)) * ratio * log_ratio(scale * ratio),
        )
    } else {
        let inv = nu / annual * 0.2;
        let z = if scale.val().is_finite() {
            scale.ln_1p()
        } else {
            annual.ln() - nu.ln() + 5.0_f64.ln() + inv.ln_1p()
        };
        let extra = (S::one() / (S::one() + inv)).ln_1p();
        (nu * z, (z - extra) / (fixed / nu * 2. + z + extra))
    };
    let g = S::from_f64(0.6);
    let w = ql_ad::ScaledJetCoeff::from_f64;
    let drift = w(lambda.val()) * (w(1.) - w(a.val()));
    // Independent Gamma increments scale the shape and deterministic
    // drift by t/5. The common scale 5λa/ν is unchanged.
    let (loss, spread) = super::basket_and_copula::tranche_legs(S::from_f64(5.), S::zero(), |u| {
        let f = u / 5.;
        let shape = nu * f;
        super::basket_and_copula::clayton_layer(
            h * f,
            S::one() / shape,
            g,
            ka,
            kd,
            Some((fixed * f, drift * u.val(), shape)),
        )
    });
    MortensenIntensityGammaCdoMetrics {
        integrated_systemic_intensity_variance: common * scale,
        implied_default_time_correlation: correlation,
        expected_tranche_loss_fraction: loss,
        mortensen_tranche_spread_bps: spread * 10_000.,
    }
}
