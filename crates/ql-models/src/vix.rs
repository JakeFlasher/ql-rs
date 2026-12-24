use crate::cev_gjr_clv::ln_gamma_real;
use crate::{BatesParams, ModelsError};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;
use ql_math::quadrature_ode::gauss_laguerre;
pub fn replicate_cboe_vix_index<T: Real>(expiry: T, rate: T, forward: T, quotes: &[(T, T)]) -> T {
    // CBOE's strip replication requires a positive expiry, forward and strike
    // grid.  Returning a zero quote for an unusable strip is preferable to
    // propagating NaNs through a larger calibration graph.
    if quotes.len() < 2
        || !expiry.all_lanes_finite()
        || expiry.val() <= 0.0
        || !forward.all_lanes_finite()
        || forward.val() <= 0.0
        || !rate.all_lanes_finite()
    {
        return T::zero();
    }
    let mut q = quotes.to_vec();
    q.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
    if q.iter()
        .any(|(k, p)| !k.all_lanes_finite() || k.val() <= 0.0 || !p.all_lanes_finite())
    {
        return T::zero();
    }
    // Duplicate strikes do not define a finite integration cell.  Keep the
    // first occurrence to avoid double-counting their option quote.
    q.dedup_by(|a, b| (a.0.val() - b.0.val()).abs() <= 1e-14);
    if q.len() < 2 {
        return T::zero();
    }
    let mut sum = T::zero();
    for i in 0..q.len() {
        let k = q[i].0;
        let dk = if i == 0 {
            q[1].0 - k
        } else if i + 1 == q.len() {
            k - q[i - 1].0
        } else {
            (q[i + 1].0 - q[i - 1].0) * 0.5
        };
        if dk.val() <= 0.0 {
            return T::zero();
        }
        sum += dk / (k * k) * q[i].1.max_val(T::zero());
    }
    let k0 = q
        .iter()
        .filter(|(k, _)| k.val() <= forward.val())
        .map(|(k, _)| *k)
        .last()
        .unwrap_or(q[0].0);
    let fk_m1 = forward / k0 - T::one();
    let var = (sum * T::from_f64(2.0) / expiry) * (rate * expiry).exp() - fk_m1 * fk_m1 / expiry;
    T::from_f64(100.0) * var.max_val(T::zero()).sqrt()
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VixOptionValuation<T: Real> {
    pub vix_future: T,
    pub call_price: T,
    pub put_price: T,
}

fn invert_vix_call_implied_vol<T: Real>(
    vix_fut: T,
    strike: T,
    t_exp: T,
    vix_call_undisc: T,
    fallback_vol: T,
) -> T {
    let f_val = vix_fut.val().max(1e-8);
    let k_val = strike.val().max(1e-8);
    let t_val = t_exp.val().max(1e-8);
    let intrinsic_val = (f_val - k_val).max(0.0);
    let target_val = vix_call_undisc.val();
    if target_val <= intrinsic_val + 1e-5 {
        return fallback_vol;
    }
    let bs_undisc_f64 =
        |vol: f64| -> f64 { ql_vol::black_scholes_price(f_val, k_val, vol, t_val, 0.0, 0.0, true) };
    let mut hi = 5.0;
    while bs_undisc_f64(hi) < target_val && hi < 1e4 {
        hi *= 2.0;
    }
    let Ok(iv_root) =
        ql_math::brent_solve(|vol| bs_undisc_f64(vol) - target_val, 1e-8, hi, 1e-12, 100)
    else {
        return fallback_vol;
    };
    let iv_t = T::from_f64(iv_root);
    let st = iv_t * t_exp.sqrt();
    let d1 = (vix_fut.ln() - strike.ln()) / st + st * 0.5;
    let f_x = vix_fut * t_exp.sqrt() * d1.norm_pdf();
    let f_xx = f_x.val() * d1.val() * (d1.val() - st.val()) / iv_root;
    ql_ad::ift_lift_1d(
        iv_root,
        |s| {
            ql_vol::black_scholes_price(vix_fut, strike, s, t_exp, T::zero(), T::zero(), true)
                - vix_call_undisc
        },
        f_x,
        f_xx,
    )
}

pub fn heston_bates_vix_future_and_option_price<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
    strike: T,
    discount_factor: T,
) -> VixOptionValuation<T> {
    if !expiry.all_lanes_finite()
        || expiry.val() < 0.0
        || !vix_window.is_finite()
        || vix_window <= 0.0
        || !strike.all_lanes_finite()
        || strike.val() <= 0.0
        || !discount_factor.all_lanes_finite()
        || discount_factor.val() < 0.0
        || [
            p.heston.v0,
            p.heston.kappa,
            p.heston.theta,
            p.heston.sigma_v,
            p.heston.rho,
            p.lambda,
            p.mu_j,
            p.sigma_j,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
    {
        return VixOptionValuation {
            vix_future: T::zero(),
            call_price: T::zero(),
            put_price: T::zero(),
        };
    }
    let k = p.heston.kappa;
    let e_k_exp = (-k * expiry).exp();
    let kw = k * T::from_f64(vix_window);
    let a = if kw.val().abs() < 1e-6 {
        T::one() - kw * 0.5 + kw * kw / 6.0
    } else {
        (T::one() - (-kw).exp()) / kw
    };
    let kappa_j = (p.mu_j + p.sigma_j * p.sigma_j * 0.5).exp() - T::one();
    let jump = p.lambda * (kappa_j - p.mu_j);
    let b = p.heston.theta * (T::one() - a) + T::from_f64(2.0) * jump;
    let mean = p.heston.v0 * e_k_exp + p.heston.theta * (T::one() - e_k_exp);
    let mu_var = (a * mean + b).max_val(T::from_f64(1e-12));
    let t_exp = expiry.max_val(T::from_f64(1e-8));
    let e_k = (-k * t_exp).exp();
    let kt = k * t_exp;
    let var_v = if kt.val().abs() < 1e-6 {
        p.heston.sigma_v
            * p.heston.sigma_v
            * t_exp
            * (p.heston.v0 + (p.heston.theta * 0.5 - p.heston.v0) * kt).max_val(T::zero())
    } else {
        let s2_k = p.heston.sigma_v * p.heston.sigma_v / k;
        (p.heston.v0 * s2_k * (e_k - e_k * e_k)
            + p.heston.theta * s2_k * 0.5 * (T::one() - e_k) * (T::one() - e_k))
            .max_val(T::zero())
    };
    let rel_var = (a * a * var_v) / (mu_var * mu_var);
    let total_vix_var = (T::one() + rel_var).ln() * 0.25;
    let vvol = (total_vix_var / t_exp).max_val(T::from_f64(1e-12)).sqrt();
    let f = mu_var.sqrt() * (-total_vix_var * 0.5).exp();
    if expiry.val() <= 0.0 {
        return VixOptionValuation {
            vix_future: f,
            call_price: (f - strike).max_val(T::zero()) * discount_factor,
            put_price: (strike - f).max_val(T::zero()) * discount_factor,
        };
    }
    let c = ql_vol::black_scholes_price(f, strike, vvol, t_exp, T::zero(), T::zero(), true)
        * discount_factor;
    let put = ql_vol::black_scholes_price(f, strike, vvol, t_exp, T::zero(), T::zero(), false)
        * discount_factor;
    VixOptionValuation {
        vix_future: f,
        call_price: c,
        put_price: put,
    }
}

/// Cancellation-free `ln(1 + d) - d` for `d > -1`.
#[inline]
fn vix_ln1p_minus_delta<T: Real>(d: T) -> T {
    if d.val().abs() < 0.15 {
        let mut sum = T::zero();
        let mut power = T::one();
        for m in 0..18 {
            sum += power / T::from_f64((m + 2) as f64);
            power *= -d;
        }
        -d * d * sum
    } else {
        (T::one() + d).ln() - d
    }
}

/// Cancellation-free log Gamma PDF `ln(x^(a-1) * exp(-x) / Gamma(a))` for `a > 0, x > 0`.
#[inline]
fn log_gamma_pdf_real<T: Real>(a: T, x: T) -> T {
    if a.val() >= 15.0 && (x.val() - a.val()).abs() <= 0.5 * a.val() {
        let d = (x - a) / a;
        let inv_a = T::one() / a;
        let inv_a2 = inv_a * inv_a;
        let stirling_rem = inv_a
            * (T::from_f64(1.0 / 12.0)
                + inv_a2
                    * (-T::from_f64(1.0 / 360.0)
                        + inv_a2
                            * (T::from_f64(1.0 / 1260.0)
                                + inv_a2
                                    * (-T::from_f64(1.0 / 1680.0)
                                        + inv_a2 * T::from_f64(1.0 / 1188.0)))));
        a * vix_ln1p_minus_delta(d) - x.ln() + (a / T::from_f64(std::f64::consts::TAU)).ln() * 0.5
            - stirling_rem
    } else {
        (a - T::one()) * x.ln() - x - ln_gamma_real(a)
    }
}

/// Exact density of $Y = \tfrac{1}{2}\chi'^2(2\alpha, 2\mu)$ on $y > 0$ (continuous part;
/// when $\alpha = 0$ the atom $e^{-\mu}$ at $y = 0$ is handled separately).
///
/// Evaluates the continuous CIR non-central chi-squared transition density `f_Y(y)`
/// (or its smooth `n >= 1` Poisson-Gamma tail when `include_n0 == false`).
///
/// Evaluates $f_Y(y) = e^{-\mu - y} (y/\mu)^{(\alpha-1)/2} I_{\alpha-1}(2\sqrt{\mu y})$
/// using Hankel's asymptotic expansion of $e^{-z} I_\nu(z)$ for large $z = 2\sqrt{\mu y}$
/// and a mode-centered Poisson–Gamma Bessel series otherwise.
fn cir_half_nc_chi2_density_inner<T: Real>(alpha: T, mu: T, y: T, include_n0: bool) -> T {
    if y.val() <= 0.0 {
        return T::zero();
    }
    if mu.val() <= 0.0 {
        if !include_n0 || alpha.val() <= 0.0 {
            return T::zero();
        }
        let lp = log_gamma_pdf_real(alpha, y);
        return if lp.val() < -730.0 {
            T::zero()
        } else {
            lp.exp()
        };
    }

    let sqrt_y = y.sqrt();
    let sqrt_mu = mu.sqrt();
    let z = sqrt_mu * sqrt_y * 2.0;
    let nu = alpha - T::one();
    let z_val = z.val();
    let nu_val = nu.val();

    // Hankel asymptotic expansion for exponentially scaled Bessel e^{-z} I_nu(z) when z >> nu^2.
    if z_val > 40.0 + 2.0 * nu_val * nu_val {
        let diff = sqrt_y - sqrt_mu;
        let log_pref = -(diff * diff) + nu * (sqrt_y / sqrt_mu).ln();
        if log_pref.val() < -730.0 {
            return T::zero();
        }
        let four_nu2 = nu * nu * 4.0;
        let inv_z = T::one() / z;
        let mut sum = T::one();
        let mut term = T::one();
        for m in 1..=20 {
            let odd = (2 * m - 1) as f64;
            let factor = -(four_nu2 - odd * odd) / (8.0 * m as f64) * inv_z;
            let next = term * factor;
            if next.val().abs() > term.val().abs() && m > 4 {
                break;
            }
            term = next;
            sum += term;
            if term.val().abs() <= 1e-17 * sum.val().abs() {
                break;
            }
        }
        let scaled_i = sum / (z * std::f64::consts::TAU).sqrt();
        let full = log_pref.exp() * scaled_i;
        if !include_n0 && alpha.val() > 0.0 {
            let log_n0 = log_gamma_pdf_real(alpha, y) - mu;
            if log_n0.val() > -730.0 {
                return (full - log_n0.exp()).max_val(T::zero());
            }
        }
        return full;
    }

    // Exact mode-centered Poisson–Gamma series (identical to Bessel I_{alpha-1} power series).
    let a_val = alpha.val();
    let m_val = mu.val();
    let y_val = y.val();
    let n_min = usize::from(!include_n0 || a_val <= 0.0);
    let disc = ((a_val - 1.0) * (a_val - 1.0) + 4.0 * m_val * y_val).sqrt();
    let n_star = (((1.0 - a_val + disc) * 0.5).floor().max(n_min as f64)) as usize;
    let n_star_t = T::from_f64(n_star as f64);

    // term_n = (mu^n e^{-mu} / n!) * (y^{alpha + n - 1} e^{-y} / Gamma(alpha + n))
    // Note gamma_pdf(n + 1, mu) = mu^n e^{-mu} / Gamma(n + 1).
    let log_peak =
        log_gamma_pdf_real(n_star_t + T::one(), mu) + log_gamma_pdf_real(alpha + n_star_t, y);
    if log_peak.val() < -730.0 {
        return T::zero();
    }
    let peak = log_peak.exp();
    let mu_y = mu * y;
    let mut sum = peak;

    // Forward recurrence from n_star + 1 upward.
    let mut term = peak;
    for step in 1..=20_000 {
        let n = n_star + step;
        term *= mu_y / (T::from_f64(n as f64) * (alpha + T::from_f64((n - 1) as f64)));
        sum += term;
        if term.val() <= 1e-17 * sum.val() {
            break;
        }
    }

    // Backward recurrence from n_star - 1 downward to n_min.
    let mut term_b = peak;
    for n in (n_min..n_star).rev() {
        term_b *= (T::from_f64((n + 1) as f64) * (alpha + T::from_f64(n as f64))) / mu_y;
        sum += term_b;
        if term_b.val() <= 1e-17 * sum.val() {
            break;
        }
    }

    sum
}

pub(crate) fn cir_half_nc_chi2_density<T: Real>(alpha: T, mu: T, y: T) -> T {
    cir_half_nc_chi2_density_inner(alpha, mu, y, true)
}

/// Integrates a smooth payoff `g(r)` against the continuous CIR density `2 r f_Y(r^2) dr`
/// on `[r_a, r_b]` (`0 <= r_a <= r_b`). Near `r = 0` with small `alpha < 1.5`, separates
/// the singular `n = 0` Gamma(`alpha`, 1) component via the exact uniformizing CDF change
/// of variables `u = (y / y_split)^alpha in [0, 1]` from the smooth `n >= 1` series so unit
/// mass and smooth `alpha -> 0^+` convergence hold across all Feller-violated regimes.
fn integrate_cir_r_interval<T: Real>(
    alpha: T,
    mu: T,
    r_a: T,
    r_b: T,
    panels: usize,
    gl_order: usize,
    mut integrand_g: impl FnMut(T) -> T,
) -> T {
    if r_b.val() <= r_a.val() {
        return T::zero();
    }
    let rule = gauss_legendre(gl_order);
    let nodes = rule.nodes();
    let weights = rule.weights();

    let mut total = T::zero();
    let mut start = r_a;
    if r_a.val() == 0.0 && alpha.val() > 0.0 && alpha.val() < 1.5 {
        let r_split_val = r_b.val().min(1.0);
        let r_split = if r_b.val() <= 1.0 {
            r_b
        } else {
            T::from_f64(r_split_val)
        };
        let y_split = r_split * r_split;

        // 1. Exact log-variable decomposition of the n = 0 Gamma(alpha, 1) term:
        //    Substitute y = y_split * exp(-s) for s in [0, S_CUT], plus the exact
        //    remaining tail s = S_CUT + v / alpha (v >= 0) via Gauss-Laguerre.
        //    Using 1/Gamma(alpha) = alpha / Gamma(alpha + 1) stays finite and smooth
        //    all the way down to alpha -> 0^+.
        const S_CUT: f64 = 40.0;
        let log_pref0 = -mu + alpha * y_split.ln() - ln_gamma_real(alpha + T::one());
        if log_pref0.val() > -730.0 {
            let pref0 = log_pref0.exp();
            // 1a. Smooth finite log-range s in [0, 40] (spans [e^-40 * y_split, y_split]).
            const S_EDGES: [f64; 5] = [0.0, 2.0, 8.0, 20.0, S_CUT];
            let mut sub_s = T::zero();
            for win in S_EDGES.windows(2) {
                let s_mid = 0.5 * (win[0] + win[1]);
                let s_half = 0.5 * (win[1] - win[0]);
                let mut panel = T::zero();
                for (&x, &w) in nodes.iter().zip(weights.iter()) {
                    let s = s_mid + s_half * x;
                    let r = r_split * (-0.5 * s).exp();
                    let y = r * r;
                    panel += integrand_g(r) * (-y - alpha * s).exp() * w;
                }
                sub_s += panel * s_half;
            }
            total += pref0 * alpha * sub_s;

            // 1b. Exact residual tail s >= S_CUT via v = alpha * (s - S_CUT) in [0, inf):
            //     pref0 * exp(-alpha * S_CUT) * int_0^inf g(r(v)) exp(-y(v)) exp(-v) dv.
            let tail_pref = pref0 * (-alpha * S_CUT).exp();
            if tail_pref.val() > 0.0 || tail_pref.has_nonzero_derivative_lanes() {
                if let Ok(lag) = gauss_laguerre(12, 0.0) {
                    let mut sub_tail = T::zero();
                    for (&v, &w) in lag.nodes().iter().zip(lag.weights().iter()) {
                        let expo = T::from_f64(-0.5 * S_CUT) - T::from_f64(0.5 * v) / alpha;
                        let r = if expo.val() < -745.0 {
                            T::zero()
                        } else {
                            r_split * expo.exp()
                        };
                        sub_tail += integrand_g(r) * (-(r * r)).exp() * w;
                    }
                    total += tail_pref * sub_tail;
                } else {
                    total += tail_pref * integrand_g(T::zero());
                }
            }
        }

        // 2. Smooth n >= 1 component on [0, r_split] using quadratic map r = r_split * t^2
        //    so r^{2*alpha + 1} dr = 2 r_split^{2*alpha + 2} t^{4*alpha + 3} dt is >= C^3 smooth.
        let mut sub_rest = T::zero();
        for (&x, &w) in nodes.iter().zip(weights.iter()) {
            let t = 0.5 * (x + 1.0);
            let wt = 0.5 * w;
            let r = r_split * (t * t);
            let dr_dt = r_split * (2.0 * t);
            let y = r * r;
            let dens = cir_half_nc_chi2_density_inner(alpha, mu, y, false);
            sub_rest += integrand_g(r) * (r * 2.0 * dens) * dr_dt * wt;
        }
        total += sub_rest;

        start = r_split;
        if r_b.val() <= start.val() {
            return total;
        }
    }

    let n_pan = panels.max(1);
    let inv_n = 1.0 / (n_pan as f64);
    let span = r_b - start;
    for p in 0..n_pan {
        let a = start + span * (p as f64 * inv_n);
        let b = start + span * ((p + 1) as f64 * inv_n);
        let mid = (a + b) * 0.5;
        let half = (b - a) * 0.5;
        let mut sub = T::zero();
        for (&x, &w) in nodes.iter().zip(weights.iter()) {
            let r = mid + half * x;
            let y = r * r;
            let dens = cir_half_nc_chi2_density(alpha, mu, y);
            sub += integrand_g(r) * (r * 2.0 * dens) * w;
        }
        total += sub * half;
    }
    total
}

/// Integrates `g(r) * 2 r f_Y(r^2) dr` on `[r_tail, +inf)` via Gauss–Laguerre quadrature
/// with shift `r = r_tail + u` (`u >= 0`).
fn integrate_cir_r_tail<T: Real>(
    alpha: T,
    mu: T,
    r_tail: T,
    mut integrand_g: impl FnMut(T) -> T,
) -> Result<T, ModelsError> {
    let lag = gauss_laguerre(24, 0.0)?;
    let mut sum = T::zero();
    for (&u, &w) in lag.nodes().iter().zip(lag.weights().iter()) {
        let r = r_tail + u;
        let y = r * r;
        let dens = cir_half_nc_chi2_density(alpha, mu, y);
        if dens.val() == 0.0 && !dens.has_nonzero_derivative_lanes() {
            continue;
        }
        sum += integrand_g(r) * (r * 2.0 * dens) * (w * u.exp());
    }
    Ok(sum)
}

/// Exact CIR non-central $\chi^2$ transition moments $(\mathbb{E}\[v_T\], \mathrm{Var}(v_T))$
/// integrated directly against the exact CIR transition density in `<T: Real>`.
pub fn try_heston_bates_cir_vix_exact_moments<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
) -> Result<(T, T, T), ModelsError> {
    TapeScope::rollback_on_err(|| {
        validate_bates_vix_inputs(p, expiry, vix_window, T::one(), T::one())?;
        let k = p.heston.kappa;
        let a = decay_ratio(k * vix_window);
        let kappa_j = (p.mu_j + p.sigma_j * p.sigma_j * 0.5).exp() - T::one();
        let b = p.heston.theta * (T::one() - a) + p.lambda * (kappa_j - p.mu_j) * 2.0;

        if expiry.val() == 0.0 || p.heston.sigma_v.val() == 0.0 {
            let e_kt = (-k * expiry).exp();
            let mean_v = p.heston.v0 * e_kt + p.heston.theta * (T::one() - e_kt);
            let mean_vix2 = a * mean_v + b;
            return Ok((mean_v, T::zero(), mean_vix2));
        }

        let dr_t = decay_ratio(k * expiry);
        let sig2 = p.heston.sigma_v * p.heston.sigma_v;
        let c_t = T::from_f64(2.0) / (sig2 * expiry * dr_t);
        let alpha = k * p.heston.theta * 2.0 / sig2;
        let mu = c_t * p.heston.v0 * (-k * expiry).exp();
        let inv_c = T::one() / c_t;

        let r_center = (alpha.val() + mu.val()).max(0.0).sqrt();
        let r_lo = (r_center - 9.5).max(0.0);
        let r_hi = r_center + 9.5 + 2.0 * (alpha.val() / (alpha.val() + mu.val() + 1.0)).sqrt();

        let m1_y = integrate_cir_r_interval(
            alpha,
            mu,
            T::from_f64(r_lo),
            T::from_f64(r_hi),
            6,
            32,
            |r| r * r,
        ) + integrate_cir_r_tail(alpha, mu, T::from_f64(r_hi), |r| r * r)?;
        let m2_y = integrate_cir_r_interval(
            alpha,
            mu,
            T::from_f64(r_lo),
            T::from_f64(r_hi),
            6,
            32,
            |r| {
                let y = r * r;
                y * y
            },
        ) + integrate_cir_r_tail(alpha, mu, T::from_f64(r_hi), |r| {
            let y = r * r;
            y * y
        })?;

        let mean_v = m1_y * inv_c;
        let var_v = (m2_y - m1_y * m1_y) * inv_c * inv_c;
        let mean_vix2 = a * mean_v + b;
        if ![mean_v, var_v, mean_vix2]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(ModelsError::InvalidInput("non-finite exact CIR moments"));
        }
        Ok((mean_v, var_v, mean_vix2))
    })
}

fn validate_bates_vix_inputs<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
    strike: T,
    discount_factor: T,
) -> Result<(), ModelsError> {
    if ![
        expiry,
        strike,
        discount_factor,
        p.heston.v0,
        p.heston.kappa,
        p.heston.theta,
        p.heston.sigma_v,
        p.heston.rho,
        p.lambda,
        p.mu_j,
        p.sigma_j,
    ]
    .iter()
    .all(Real::all_lanes_finite)
        || !vix_window.is_finite()
        || vix_window <= 0.0
        || expiry.val() < 0.0
        || strike.val() <= 0.0
        || discount_factor.val() < 0.0
        || p.heston.v0.val() < 0.0
        || p.heston.kappa.val() < 0.0
        || p.heston.theta.val() < 0.0
        || p.heston.sigma_v.val() < 0.0
        || p.heston.rho.val().abs() > 1.0
        || p.lambda.val() < 0.0
        || p.sigma_j.val() < 0.0
    {
        return Err(ModelsError::InvalidInput(
            "invalid Heston/Bates exact chi2 VIX inputs",
        ));
    }
    Ok(())
}

/// Exact CIR non-central $\chi^2$ VIX future and European call/put pricer under Heston/Bates.
///
/// Directly integrates $\mathrm{VIX}_T = \sqrt{a v_T + b}$ and $(\mathrm{VIX}_T - K)_+$ against
/// the exact CIR transition density $v_T \stackrel{d}{=} \frac{1}{2 c_T} \chi'^2(\delta, \lambda_T)$
/// using Bessel $I_\nu$ / mode-centered Poisson–Gamma weights, strike-split composite Gauss–Legendre,
/// and Gauss–Laguerre tail quadrature in generic `<T: Real>` with [`TapeScope::rollback_on_err`].
pub fn try_price_heston_bates_vix_exact_chi2<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
    strike: T,
    discount_factor: T,
) -> Result<VixOptionValuation<T>, ModelsError> {
    TapeScope::rollback_on_err(|| {
        validate_bates_vix_inputs(p, expiry, vix_window, strike, discount_factor)?;

        let k = p.heston.kappa;
        let a = decay_ratio(k * vix_window);
        let kappa_j = (p.mu_j + p.sigma_j * p.sigma_j * 0.5).exp() - T::one();
        let jump_var = p.lambda * (kappa_j - p.mu_j) * 2.0;
        let b = (p.heston.theta * (T::one() - a) + jump_var).max_val(T::zero());

        if expiry.val() == 0.0 || p.heston.sigma_v.val() == 0.0 {
            let e_kt = (-k * expiry).exp();
            let mean_v = p.heston.v0 * e_kt + p.heston.theta * (T::one() - e_kt);
            let f = (a * mean_v + b).max_val(T::zero()).sqrt();
            let call = (f - strike).max_val(T::zero()) * discount_factor;
            let put = (strike - f).max_val(T::zero()) * discount_factor;
            if ![f, call, put].iter().all(Real::all_lanes_finite) {
                return Err(ModelsError::InvalidInput(
                    "non-finite deterministic VIX valuation",
                ));
            }
            return Ok(VixOptionValuation {
                vix_future: f,
                call_price: call,
                put_price: put,
            });
        }

        let dr_t = decay_ratio(k * expiry);
        let sig2 = p.heston.sigma_v * p.heston.sigma_v;
        let c_t = T::from_f64(2.0) / (sig2 * expiry * dr_t);
        let alpha = k * p.heston.theta * 2.0 / sig2;
        let mu = c_t * p.heston.v0 * (-k * expiry).exp();
        let beta_t = a / c_t;

        // Absorbing-barrier atom mass at y = 0 when alpha == 0 (kappa * theta == 0).
        let atom0 = if alpha.val() == 0.0 {
            (-mu).exp()
        } else {
            T::zero()
        };
        let vix0 = b.sqrt();

        let r_center = (alpha.val() + mu.val()).max(0.0).sqrt();
        let r_lo = (r_center - 9.5).max(0.0);
        let r_hi = r_center + 9.5 + 2.0 * (alpha.val() / (alpha.val() + mu.val() + 1.0)).sqrt();

        let vix_of_r = |r: T| -> T { (beta_t * (r * r) + b).sqrt() };

        // 1. Exact VIX future E[sqrt(a v_T + b)].
        let vix_future = atom0 * vix0
            + integrate_cir_r_interval(
                alpha,
                mu,
                T::from_f64(r_lo),
                T::from_f64(r_hi),
                6,
                32,
                vix_of_r,
            )
            + integrate_cir_r_tail(alpha, mu, T::from_f64(r_hi), vix_of_r)?;

        // 2. Strike-split exact OTM option evaluation + exact put-call parity.
        let k2_minus_b = strike * strike - b;
        let (call_undisc, put_undisc) = if k2_minus_b.val() <= 0.0 {
            // VIX_T >= sqrt(b) >= K almost surely => Put == 0 identically.
            ((vix_future - strike).max_val(T::zero()), T::zero())
        } else {
            let r_k = (k2_minus_b / beta_t).sqrt();
            if r_k.val() <= r_center {
                // OTM/ATM put: integrate (K - sqrt(beta_t * r^2 + b)) on [r_lo, r_k].
                let put_cont = if r_k.val() <= r_lo {
                    T::zero()
                } else {
                    integrate_cir_r_interval(alpha, mu, T::from_f64(r_lo), r_k, 6, 32, |r| {
                        strike - vix_of_r(r)
                    })
                };
                let put_u = (atom0 * (strike - vix0) + put_cont).max_val(T::zero());
                let call_u = put_u + vix_future - strike;
                (call_u, put_u)
            } else {
                // OTM call: integrate (sqrt(beta_t * r^2 + b) - K) on [r_k, +inf).
                let call_u = if r_k.val() >= r_hi {
                    integrate_cir_r_tail(alpha, mu, r_k, |r| vix_of_r(r) - strike)?
                } else {
                    integrate_cir_r_interval(alpha, mu, r_k, T::from_f64(r_hi), 6, 32, |r| {
                        vix_of_r(r) - strike
                    }) + integrate_cir_r_tail(alpha, mu, T::from_f64(r_hi), |r| {
                        vix_of_r(r) - strike
                    })?
                };
                let call_u = call_u.max_val(T::zero());
                let put_u = call_u - (vix_future - strike);
                (call_u, put_u)
            }
        };

        let call_price = call_undisc * discount_factor;
        let put_price = put_undisc * discount_factor;
        if ![vix_future, call_price, put_price]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(ModelsError::InvalidInput(
                "non-finite exact chi2 VIX valuation",
            ));
        }
        Ok(VixOptionValuation {
            vix_future,
            call_price,
            put_price,
        })
    })
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuinticOuParams<T: Real = f64> {
    pub xi0: T,
    pub kappa: T,
    pub nu: T,
    pub rho: T,
    pub alpha0: T,
    pub alpha1: T,
    pub alpha3: T,
    pub alpha5: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuinticOuVixSpxReport<T: Real> {
    pub vix_future: T,
    pub vix_call_price: T,
    pub vix_put_price: T,
    pub vix_implied_vol: T,
    pub spx_atm_vol: T,
    pub spx_atm_skew: T,
}

pub fn evaluate_quintic_ou_spx_vix<T: Real>(
    p: &QuinticOuParams<T>,
    expiry: T,
    vix_window: f64,
    vix_strike: T,
    discount_factor: T,
) -> QuinticOuVixSpxReport<T> {
    // 8-point Gauss-Hermite nodes for standard normal Z ~ N(0, 1)
    const GH_Z: [f64; 8] = [
        -4.1445471861258945,
        -2.8024858612875416,
        -1.636519042435108,
        -0.5390798113513751,
        0.5390798113513751,
        1.636519042435108,
        2.8024858612875416,
        4.1445471861258945,
    ];
    const GH_W: [f64; 8] = [
        0.00011261453837536777,
        0.009635220120788266,
        0.11723990766175901,
        0.37301225767907736,
        0.37301225767907736,
        0.11723990766175901,
        0.009635220120788266,
        0.00011261453837536777,
    ];

    let t_exp = expiry.max_val(T::from_f64(1e-6));
    let delta = vix_window.max(1e-4);
    let poly_sq_exp = |m_z: T, s_z: T| -> T {
        let mut s = T::zero();
        for (&z_i, &w_i) in GH_Z.iter().zip(GH_W.iter()) {
            let x = m_z + s_z * z_i;
            let x2 = x * x;
            let p_x = p.alpha0 + p.alpha1 * x + p.alpha3 * x * x2 + p.alpha5 * x * x2 * x2;
            s += p_x * p_x * w_i;
        }
        s.max_val(T::from_f64(1e-12))
    };

    // Unconditional normalization E[P(Z)^2] so E[sigma_u^2] == xi0 identically
    let norm_denom = poly_sq_exp(T::zero(), T::one());

    // 4-point Gauss-Legendre over u in [T, T + delta] for conditional VIX_T^2(Z)
    const GL_X: [f64; 4] = [
        -0.8611363115940526,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ];
    const GL_W: [f64; 4] = [
        0.3478548451374538,
        0.6521451548625461,
        0.6521451548625461,
        0.3478548451374538,
    ];

    let var_x_t =
        p.nu * p.nu * t_exp * crate::short_rate::decay_integral_ratio(p.kappa * t_exp * 2.0);
    let mut vix_fut = T::zero();
    let mut vix_call_undisc = T::zero();
    let eps = T::from_f64(1e-4);
    let mut rho_u = [T::zero(); 4];
    let mut s_cond = [T::zero(); 4];
    for (i, &gx) in GL_X.iter().enumerate() {
        let tau = 0.5 * delta * (gx + 1.0);
        let decay = (-p.kappa * (2.0 * tau)).exp();
        let var_inc =
            p.nu * p.nu * tau * crate::short_rate::decay_integral_ratio(p.kappa * (2.0 * tau));
        let var_u = var_x_t * decay + var_inc;
        rho_u[i] = ((var_x_t * decay) / var_u.max_val(T::from_f64(1e-12)))
            .max_val(T::zero())
            .min_val(T::from_f64(0.999999))
            .sqrt();
        s_cond[i] = (T::one() - rho_u[i] * rho_u[i])
            .max_val(T::from_f64(1e-12))
            .sqrt();
    }

    for (&z_node, &w_node) in GH_Z.iter().zip(GH_W.iter()) {
        let mut vix2_z = T::zero();
        for (i, &gw) in GL_W.iter().enumerate() {
            let m_cond = rho_u[i] * z_node;
            let cond_exp = p.xi0 * poly_sq_exp(m_cond, s_cond[i]) / norm_denom;
            vix2_z += cond_exp * (0.5 * gw);
        }
        let vix_z = T::from_f64(100.0) * vix2_z.max_val(T::from_f64(1e-12)).sqrt();
        vix_fut += vix_z * w_node;
        let diff = vix_z - vix_strike;
        let call_payoff = (diff + (diff * diff + eps * eps).sqrt()) * 0.5;
        vix_call_undisc += call_payoff * w_node;
    }

    let vix_call_price = discount_factor * vix_call_undisc;
    let vix_put_price = vix_call_price - discount_factor * (vix_fut - vix_strike);
    let atm_poly_deriv = p.alpha1 + p.alpha3 * 3.0 + p.alpha5 * 15.0;
    let eff_vvol = (p.nu * atm_poly_deriv.abs() / norm_denom.sqrt()).max_val(T::from_f64(0.05));

    let vix_iv = invert_vix_call_implied_vol(vix_fut, vix_strike, t_exp, vix_call_undisc, eff_vvol);
    let spx_atm_vol = p.xi0.max_val(T::from_f64(1e-12)).sqrt();
    let spx_atm_skew = p.rho * eff_vvol * (T::one() - (-p.kappa * t_exp).exp())
        / (p.kappa * t_exp).max_val(T::from_f64(1e-6));

    QuinticOuVixSpxReport {
        vix_future: vix_fut,
        vix_call_price,
        vix_put_price,
        vix_implied_vol: vix_iv,
        spx_atm_vol,
        spx_atm_skew,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixedRoughBergomiVixSpec<T: Real = f64> {
    pub xi0: T,
    pub hurst: T,
    pub mixing_weight_lambda: T,
    pub nu1: T,
    pub nu2: T,
    pub expiry: T,
    pub vix_window: f64,
    pub strike: T,
    pub discount_factor: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixedRoughBergomiVixReport<T: Real = f64> {
    pub vix_future: T,
    pub vix_call_price: T,
    pub vix_put_price: T,
    pub vix_implied_vol: T,
    pub proxy_sigma1: T,
    pub proxy_sigma2: T,
    pub vix_atm_skew_proxy: T,
}

/// Bourgey, De Marco & Gobet (2022) Theorem 3.1 & Proposition 9 Mixed Rough Bergomi
/// VIX Futures & Option Weak-Mixing Expansion (`papers/bourgey_demarco_gobet_2022_bergomi_expansions.pdf`).
pub fn evaluate_mixed_rough_bergomi_vix<T: Real>(
    spec: &MixedRoughBergomiVixSpec<T>,
) -> MixedRoughBergomiVixReport<T> {
    const GL4_X: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const GL4_W: [f64; 4] = [
        0.347_854_845_137_453_8,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_8,
    ];
    const GH9_X: [f64; 9] = [
        -3.190_993_201_781_528,
        -2.266_580_584_531_843,
        -1.468_553_289_216_668,
        -0.723_551_018_752_837_6,
        0.0,
        0.723_551_018_752_837_6,
        1.468_553_289_216_668,
        2.266_580_584_531_843,
        3.190_993_201_781_528,
    ];
    const GH9_W: [f64; 9] = [
        3.960697726326438e-05,
        0.004943624275536947,
        0.08847452739437657,
        0.432_651_559_002_555_8,
        0.720_235_215_606_051,
        0.432_651_559_002_555_8,
        0.08847452739437657,
        0.004943624275536947,
        3.960697726326438e-05,
    ];

    let t_exp = spec.expiry.max_val(T::from_f64(1e-4));
    let delta = spec.vix_window.max(1e-4);
    let h = spec
        .hurst
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.49));
    let two_h = h * 2.0;
    let lam = spec
        .mixing_weight_lambda
        .max_val(T::zero())
        .min_val(T::one());

    // Proposition 9 & Theorem 3.1: fractional Riemann-Liouville kernel K_0(u, t) = sqrt(2H)(u - t)^{H - 1/2}
    // integrated over t in [0, T] via desingularized substitution t = T(1 - s^2), dt = 2 T s ds on s in [0, 1].
    let sqrt_2h = two_h.sqrt();
    let h_minus_half = h - T::from_f64(0.5);
    let mut u_weights = [0.0_f64; 4];
    let mut tau_nodes = [0.0_f64; 4];
    let mut v_nodes = [T::zero(); 4];
    let mut v_bar = T::zero();
    for i in 0..4 {
        let tau_i = 0.5 * delta * (1.0 + GL4_X[i]);
        let wi = 0.5 * GL4_W[i];
        tau_nodes[i] = tau_i;
        u_weights[i] = wi;
        let u_i = t_exp + tau_i;
        let v_i = u_i.pow(two_h) - T::from_f64(tau_i).pow(two_h);
        v_nodes[i] = v_i;
        v_bar += v_i * wi;
    }

    let mut c_nodes = [T::zero(); 4];
    for m in 0..4 {
        let s_m = 0.5 * (1.0 + GL4_X[m]);
        let ws_m = 0.5 * GL4_W[m];
        let dt_m = t_exp * (2.0 * s_m * ws_m);
        let t_rem_m = t_exp * (s_m * s_m); // T - t_m = T s_m^2
        let mut k_col = [T::zero(); 4];
        let mut k_bar_m = T::zero();
        for i in 0..4 {
            let k_im = sqrt_2h * (t_rem_m + tau_nodes[i]).pow(h_minus_half);
            k_col[i] = k_im;
            k_bar_m += k_im * u_weights[i];
        }
        for i in 0..4 {
            c_nodes[i] += k_col[i] * k_bar_m * dt_m;
        }
    }

    let mut c_bar = T::zero();
    for i in 0..4 {
        c_bar += c_nodes[i] * u_weights[i];
    }
    let mut var_v = T::zero();
    let mut cov_cv = T::zero();
    let mut var_c = T::zero();
    for i in 0..4 {
        let dv = v_nodes[i] - v_bar;
        let dc = c_nodes[i] - c_bar;
        let wi = u_weights[i];
        var_v += dv * dv * wi;
        cov_cv += dc * dv * wi;
        var_c += dc * dc * wi;
    }

    let c_bar_pos = c_bar.max_val(T::from_f64(1e-14));
    let sigma1 = (spec.nu1 * c_bar_pos.sqrt()).max_val(T::from_f64(1e-6));
    let sigma2 = (spec.nu2 * c_bar_pos.sqrt()).max_val(T::from_f64(1e-6));
    let inv_sig1 = T::one() / sigma1;
    let inv_sig2 = T::one() / sigma2;
    let inv_sig1_sq = inv_sig1 * inv_sig1;
    let inv_sig2_sq = inv_sig2 * inv_sig2;
    let mu1 = -spec.nu1 * spec.nu1 * v_bar * 0.5;
    let mu2 = -spec.nu2 * spec.nu2 * v_bar * 0.5;

    let res_vc = (v_bar - c_bar).max_val(T::zero());
    let nu1_2 = spec.nu1 * spec.nu1;
    let nu2_2 = spec.nu2 * spec.nu2;
    let nu1_4 = nu1_2 * nu1_2;
    let nu2_4 = nu2_2 * nu2_2;
    let gamma1_1 = nu1_4 * var_v * 0.125 + nu1_2 * res_vc * 0.5;
    let gamma1_2 = nu2_4 * var_v * 0.125 + nu2_2 * res_vc * 0.5;
    let gamma2_1 = -nu1_4 * cov_cv * 0.5;
    let gamma2_2 = -nu2_4 * cov_cv * 0.5;
    let gamma3_1 = nu1_4 * var_c * 0.5;
    let gamma3_2 = nu2_4 * var_c * 0.5;

    // Express VIX in percentage points (100 * sqrt(V)) matching evaluate_quintic_ou_spx_vix
    let scale_xi0 = spec.xi0.max_val(T::from_f64(1e-10)) * 10_000.0;
    let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
    let eps = T::from_f64(1e-3);

    let mut fut_p0 = T::zero();
    let mut fut_p1_1 = T::zero();
    let mut fut_p1_2 = T::zero();
    let mut fut_p2_1 = T::zero();
    let mut fut_p2_2 = T::zero();
    let mut fut_p3_1 = T::zero();
    let mut fut_p3_2 = T::zero();

    let mut call_p0 = T::zero();
    let mut call_p1_1 = T::zero();
    let mut call_p1_2 = T::zero();
    let mut call_p2_1 = T::zero();
    let mut call_p2_2 = T::zero();
    let mut call_p3_1 = T::zero();
    let mut call_p3_2 = T::zero();

    for m in 0..9 {
        let z = T::from_f64(GH9_X[m] * std::f64::consts::SQRT_2);
        let w = GH9_W[m] * inv_sqrt_pi;
        let comp1 = scale_xi0 * lam * (mu1 + sigma1 * z).exp();
        let comp2 = scale_xi0 * (T::one() - lam) * (mu2 + sigma2 * z).exp();
        let vp = (comp1 + comp2).max_val(T::from_f64(1e-10));
        let vix_z = vp.sqrt();
        let dphi_fut = T::from_f64(0.5) / vix_z;

        let psi1_f = dphi_fut * comp1;
        let psi2_f = dphi_fut * comp2;
        fut_p0 += vix_z * w;
        fut_p1_1 += psi1_f * w;
        fut_p1_2 += psi2_f * w;
        fut_p2_1 += (z * psi1_f * inv_sig1) * w;
        fut_p2_2 += (z * psi2_f * inv_sig2) * w;
        fut_p3_1 += ((z * z - T::one()) * psi1_f * inv_sig1_sq) * w;
        fut_p3_2 += ((z * z - T::one()) * psi2_f * inv_sig2_sq) * w;

        let diff = vix_z - spec.strike;
        let rad = (diff * diff + eps * eps).sqrt();
        let call_payoff = (diff + rad - eps) * 0.5;
        let dcall_dvix = (T::one() + diff / rad) * 0.5;
        let dphi_call = dcall_dvix * dphi_fut;

        let psi1_c = dphi_call * comp1;
        let psi2_c = dphi_call * comp2;
        call_p0 += call_payoff * w;
        call_p1_1 += psi1_c * w;
        call_p1_2 += psi2_c * w;
        call_p2_1 += (z * psi1_c * inv_sig1) * w;
        call_p2_2 += (z * psi2_c * inv_sig2) * w;
        call_p3_1 += ((z * z - T::one()) * psi1_c * inv_sig1_sq) * w;
        call_p3_2 += ((z * z - T::one()) * psi2_c * inv_sig2_sq) * w;
    }

    let vix_fut = (fut_p0
        + gamma1_1 * fut_p1_1
        + gamma1_2 * fut_p1_2
        + gamma2_1 * fut_p2_1
        + gamma2_2 * fut_p2_2
        + gamma3_1 * fut_p3_1
        + gamma3_2 * fut_p3_2)
        .max_val(T::from_f64(1e-4));

    let raw_call = call_p0
        + gamma1_1 * call_p1_1
        + gamma1_2 * call_p1_2
        + gamma2_1 * call_p2_1
        + gamma2_2 * call_p2_2
        + gamma3_1 * call_p3_1
        + gamma3_2 * call_p3_2;
    let intrinsic = (vix_fut - spec.strike).max_val(T::zero());
    let vix_call_undisc = raw_call.max_val(intrinsic);
    let vix_put_undisc = (vix_call_undisc - (vix_fut - spec.strike)).max_val(T::zero());
    let vix_call_price = spec.discount_factor * vix_call_undisc;
    let vix_put_price = spec.discount_factor * vix_put_undisc;

    let eff_sig = (lam * sigma1 + (T::one() - lam) * sigma2) * 0.5 / t_exp.sqrt();
    let vix_iv = invert_vix_call_implied_vol(vix_fut, spec.strike, t_exp, vix_call_undisc, eff_sig);

    // Bourgey-De Marco-Gobet Theorem 3.1 Eq. 3.1: positive VIX ATM skew generated by nu1 != nu2
    let vix_atm_skew_proxy =
        lam * (T::one() - lam) * (sigma2 - sigma1) * (sigma2 - sigma1) / (eff_sig * t_exp);

    MixedRoughBergomiVixReport {
        vix_future: vix_fut,
        vix_call_price,
        vix_put_price,
        vix_implied_vol: vix_iv,
        proxy_sigma1: sigma1,
        proxy_sigma2: sigma2,
        vix_atm_skew_proxy,
    }
}
