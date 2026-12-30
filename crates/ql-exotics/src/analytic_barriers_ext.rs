//! Exact analytical engines for soft barrier, partial-time barrier, and
//! two-asset outside barrier options:
//!
//! - Hart & Ross (1994) exact proportional soft barrier (`AnalyticSoftBarrierEngine`),
//!   generalized in closed form across all four barrier directions (`DownIn`,
//!   `DownOut`, `UpIn`, `UpOut`) for both calls and puts, with smooth analytic
//!   limits at $U \to L$, $r = q$, and $r - q = -\sigma^2$.
//! - Heynen & Kat (1994) partial-time barrier (`AnalyticPartialTimeBarrierOptionEngine`)
//!   covering `PartialBarrierRange::{Start, EndB1, EndB2}` across calls, puts,
//!   knock-out, and knock-in options.
//! - Heynen & Kat (1994) two-asset outside barrier (`AnalyticTwoAssetBarrierEngine`).

use crate::{
    BarrierOptionSpec, MonitoringFrequency,
    digital_american::{exp_power_times_norm_cdf, touch_probability},
    price_barrier_option,
};
use ql_ad::{Real, TapeScope};
use ql_instruments::{BarrierType, OptionType};
use ql_math::{
    bivariate_normal_cdf, normal_cdf_increment,
    scaled_math::{log_ratio, mul_ratio},
};
use ql_vol::black_scholes_price;
use thiserror::Error;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum AnalyticBarrierExtError {
    #[error("invalid barrier option input: {0}")]
    InvalidInput(&'static str),
}

// ============================================================================
// 1. Exact Hart--Ross (1994) Soft Barrier Option Engine
// ============================================================================

/// Specification for the exact Hart & Ross (1994) proportional soft barrier option
/// (`AnalyticSoftBarrierEngine`) with barrier band $[L, U]$ ($0 < L \le U$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBarrierSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub spot: T,
    pub strike: T,
    pub barrier_lo: T,
    pub barrier_hi: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

#[inline]
fn clamp_nonneg_finite<T: Real>(x: T) -> T {
    if x.all_lanes_finite() {
        x.max_val(T::zero())
    } else {
        x
    }
}

#[inline]
fn exp_power_times_norm_pdf<T: Real>(log_power: T, z: T) -> T {
    let total_log = log_power - z * z * 0.5 + INV_SQRT_2PI.ln();
    if total_log.val() < -745.0 {
        T::zero()
    } else {
        total_log.exp()
    }
}

/// Evaluates the exact closed-form band average
/// $$\mathcal{M}(a, b; p, \alpha, z_a) = \frac{1}{b - a} \int_a^b \left(\frac{H}{S}\right)^p \Phi(z_a + \alpha \ln(H / a)) \, dH$$
/// for $0 < a \le b$ and $\alpha \ne 0$, smoothly across $b \to a$ and $p \to -1$.
fn soft_band_power_normal_mean<T: Real>(s: T, a: T, b: T, p: T, alpha: T, z_a: T) -> T {
    let delta = log_ratio(b, a);
    let k = p + 1.0;
    let log_pref = p * log_ratio(a, s);

    // Narrow-band expansion around u = 0 (exact as b -> a, preserving Dual/Dual2 jets in a, b).
    let dk = delta * k;
    let da = delta * alpha;
    if dk.val().abs().max(da.val().abs()).max(delta.val().abs()) < 1e-4 {
        let c0 = exp_power_times_norm_cdf(log_pref, z_a);
        let p0 = exp_power_times_norm_pdf(log_pref, z_a);
        let g1 = dk * c0 + da * p0;
        let g2 = dk * dk * c0 + da * (dk * 2. - da * z_a) * p0;
        let g3 = dk * dk * dk * c0
            + da * (dk * dk * 3. - dk * da * z_a * 3. + da * da * (z_a * z_a - 1.)) * p0;
        let avg_u = c0 + g1 * 0.5 + g2 / 6. + g3 / 24.;
        // delta / (exp(delta) - 1) = 1 - delta/2 + delta^2/12 - delta^4/720
        let d2 = delta * delta;
        let bernoulli = T::one() - delta * 0.5 + d2 / 12.0 - d2 * d2 / 720.0;
        return avg_u * bernoulli;
    }

    let z_b = z_a + alpha * delta;
    let expm1_delta = delta.exp_m1();

    // Removable singularity expansion near k = p + 1 = 0 (e.g. r == q -> mu_QL = -0.5,
    // or r - q == -sigma^2 -> mu_QL = -1.5).
    if (k.val() * delta.val().abs().max(1.0)).abs() < 1e-3 {
        // Compute J_n = (a/S)^p * \int_0^\delta u^n \Phi(z_a + \alpha u) du for n = 0..=4.
        let c_a = exp_power_times_norm_cdf(log_pref, z_a);
        let c_b = exp_power_times_norm_cdf(log_pref, z_b);
        let p_a = exp_power_times_norm_pdf(log_pref, z_a);
        let p_b = exp_power_times_norm_pdf(log_pref, z_b);
        let ad = alpha * delta;
        // M_r = (a/S)^p \int_{z_a}^{z_b} (t - z_a)^r \phi(t) dt, r = 0..=5
        let mut m = [T::zero(); 6];
        m[0] = c_b - c_a;
        m[1] = p_a - p_b - z_a * m[0];
        let mut ad_pow = ad; // (alpha * delta)^(r - 1) for r = 2 starts at ad^1
        for r in 2..=5 {
            m[r] = -ad_pow * p_b + m[r - 2] * ((r - 1) as f64) - z_a * m[r - 1];
            ad_pow *= ad;
        }
        let mut sum = T::zero();
        let mut k_pow_fact = T::one();
        let mut delta_pow = delta;
        let mut inv_alpha_pow = T::one() / alpha;
        for n in 0..=4 {
            if n > 0 {
                k_pow_fact = k_pow_fact * k / (n as f64);
                delta_pow *= delta;
                inv_alpha_pow /= alpha;
            }
            let j_n = (delta_pow * c_b - inv_alpha_pow * m[n + 1]) / ((n + 1) as f64);
            sum += k_pow_fact * j_n;
        }
        return sum / expm1_delta;
    }

    let sign_alpha = if alpha.val() >= 0.0 { 1.0 } else { -1.0 };
    let k_over_alpha = k / alpha;
    let shift = k_over_alpha * (k_over_alpha * 0.5 - z_a);
    // For a small power shift the two CDF spans may agree to most
    // digits. Pair each endpoint with its own shift before dividing by
    // the band width.
    if dk.val().abs() < 0.5 && shift.val().abs() < 0.5 && log_pref.val().abs() < 300. {
        let span = normal_cdf_increment(z_a - k_over_alpha, da);
        let inc = |z| normal_cdf_increment(z, -k_over_alpha);
        let num = dk.exp_m1() * z_b.norm_cdf() - shift.exp_m1() * span + (inc(z_a) - inc(z_b));
        return log_pref.exp() * num / (k * expm1_delta);
    }
    let log_shift = log_pref + shift;

    let boundary_diff = exp_power_times_norm_cdf(log_pref + k * delta, z_b)
        - exp_power_times_norm_cdf(log_pref, z_a);
    let shifted_diff = exp_power_times_norm_cdf(log_shift, (z_b - k_over_alpha) * sign_alpha)
        - exp_power_times_norm_cdf(log_shift, (z_a - k_over_alpha) * sign_alpha);

    (boundary_diff - shifted_diff * sign_alpha) / (k * expm1_delta)
}

#[allow(clippy::too_many_arguments)]
fn soft_b_mean<T: Real>(
    s: T,
    x: T,
    df_r: T,
    df_q: T,
    std: T,
    mu_sigma: T,
    phi: f64,
    a: T,
    b: T,
) -> T {
    let alpha = T::from_f64(-phi) / std;
    let x2_a = log_ratio(s, a) / std + mu_sigma;
    let m1 = soft_band_power_normal_mean(s, a, b, T::zero(), alpha, x2_a * phi);
    let m2 = soft_band_power_normal_mean(s, a, b, T::zero(), alpha, (x2_a - std) * phi);
    (s * df_q * m1 - x * df_r * m2) * phi
}

#[allow(clippy::too_many_arguments)]
fn soft_c_mean<T: Real>(
    s: T,
    x: T,
    df_r: T,
    df_q: T,
    std: T,
    mu: T,
    mu_sigma: T,
    eta: f64,
    phi: f64,
    a: T,
    b: T,
) -> T {
    let alpha = T::from_f64(2.0 * eta) / std;
    let y1_a = (log_ratio(a, s) + log_ratio(a, x)) / std + mu_sigma;
    let two_mu = mu * 2.0;
    let m1 = soft_band_power_normal_mean(s, a, b, two_mu + 2.0, alpha, y1_a * eta);
    let m2 = soft_band_power_normal_mean(s, a, b, two_mu, alpha, (y1_a - std) * eta);
    (s * df_q * m1 - x * df_r * m2) * phi
}

#[allow(clippy::too_many_arguments)]
fn soft_d_mean<T: Real>(
    s: T,
    x: T,
    df_r: T,
    df_q: T,
    std: T,
    mu: T,
    mu_sigma: T,
    eta: f64,
    phi: f64,
    a: T,
    b: T,
) -> T {
    let alpha = T::from_f64(eta) / std;
    let y2_a = log_ratio(a, s) / std + mu_sigma;
    let two_mu = mu * 2.0;
    let m1 = soft_band_power_normal_mean(s, a, b, two_mu + 2.0, alpha, y2_a * eta);
    let m2 = soft_band_power_normal_mean(s, a, b, two_mu, alpha, (y2_a - std) * eta);
    (s * df_q * m1 - x * df_r * m2) * phi
}

#[allow(clippy::too_many_arguments)]
fn soft_untriggered_subband_knock_in<T: Real>(
    option_type: OptionType,
    is_down: bool,
    s: T,
    x: T,
    vanilla: T,
    df_r: T,
    df_q: T,
    std: T,
    mu: T,
    mu_sigma: T,
    a: T,
    b: T,
) -> T {
    // Here [a, b] does not contain x in its open interior, so either b <= x or a >= x.
    let strike_ge_band = x.val() >= b.val();
    match (option_type.is_call(), is_down) {
        (true, true) => {
            // Down-and-In Call
            if strike_ge_band {
                soft_c_mean(s, x, df_r, df_q, std, mu, mu_sigma, 1.0, 1.0, a, b)
            } else {
                vanilla - soft_b_mean(s, x, df_r, df_q, std, mu_sigma, 1.0, a, b)
                    + soft_d_mean(s, x, df_r, df_q, std, mu, mu_sigma, 1.0, 1.0, a, b)
            }
        }
        (true, false) => {
            // Up-and-In Call
            if strike_ge_band {
                vanilla
            } else {
                soft_b_mean(s, x, df_r, df_q, std, mu_sigma, 1.0, a, b)
                    - soft_c_mean(s, x, df_r, df_q, std, mu, mu_sigma, -1.0, 1.0, a, b)
                    + soft_d_mean(s, x, df_r, df_q, std, mu, mu_sigma, -1.0, 1.0, a, b)
            }
        }
        (false, true) => {
            // Down-and-In Put
            if strike_ge_band {
                soft_b_mean(s, x, df_r, df_q, std, mu_sigma, -1.0, a, b)
                    - soft_c_mean(s, x, df_r, df_q, std, mu, mu_sigma, 1.0, -1.0, a, b)
                    + soft_d_mean(s, x, df_r, df_q, std, mu, mu_sigma, 1.0, -1.0, a, b)
            } else {
                vanilla
            }
        }
        (false, false) => {
            // Up-and-In Put
            if strike_ge_band {
                vanilla - soft_b_mean(s, x, df_r, df_q, std, mu_sigma, -1.0, a, b)
                    + soft_d_mean(s, x, df_r, df_q, std, mu, mu_sigma, -1.0, -1.0, a, b)
            } else {
                soft_c_mean(s, x, df_r, df_q, std, mu, mu_sigma, -1.0, -1.0, a, b)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn soft_untriggered_band_knock_in<T: Real>(
    option_type: OptionType,
    is_down: bool,
    s: T,
    x: T,
    vanilla: T,
    df_r: T,
    df_q: T,
    std: T,
    mu: T,
    mu_sigma: T,
    a: T,
    b: T,
) -> T {
    if a.val() < x.val() && x.val() < b.val() {
        let low = soft_untriggered_subband_knock_in(
            option_type,
            is_down,
            s,
            x,
            vanilla,
            df_r,
            df_q,
            std,
            mu,
            mu_sigma,
            a,
            x,
        );
        let high = soft_untriggered_subband_knock_in(
            option_type,
            is_down,
            s,
            x,
            vanilla,
            df_r,
            df_q,
            std,
            mu,
            mu_sigma,
            x,
            b,
        );
        mul_ratio(low, x - a, b - a) + mul_ratio(high, b - x, b - a)
    } else {
        soft_untriggered_subband_knock_in(
            option_type,
            is_down,
            s,
            x,
            vanilla,
            df_r,
            df_q,
            std,
            mu,
            mu_sigma,
            a,
            b,
        )
    }
}

/// Prices a proportional soft barrier option over $[L, U]$ in exact closed form
/// (Hart & Ross 1994 / QuantLib `AnalyticSoftBarrierEngine`, extended to all four
/// barrier types `DownIn`, `DownOut`, `UpIn`, `UpOut` and both calls and puts).
pub fn price_analytic_soft_barrier<T: Real>(
    spec: &SoftBarrierSpec<T>,
) -> Result<T, AnalyticBarrierExtError> {
    TapeScope::rollback_on_err(|| {
        let out = price_analytic_soft_barrier_inner(spec)?;
        if !out.all_lanes_finite() {
            return Err(AnalyticBarrierExtError::InvalidInput(
                "non-finite soft-barrier output",
            ));
        }
        Ok(out)
    })
}

fn price_analytic_soft_barrier_inner<T: Real>(
    spec: &SoftBarrierSpec<T>,
) -> Result<T, AnalyticBarrierExtError> {
    let inputs = [
        spec.spot,
        spec.strike,
        spec.barrier_lo,
        spec.barrier_hi,
        spec.rate,
        spec.div_yield,
        spec.vol,
        spec.expiry,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "all soft-barrier parameters must be finite",
        ));
    }
    if spec.spot.val() <= 0.0 || spec.strike.val() <= 0.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "spot and strike must be strictly positive",
        ));
    }
    if spec.barrier_lo.val() <= 0.0 || spec.barrier_hi.val() <= 0.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "soft barrier bounds L and U must be strictly positive",
        ));
    }
    if spec.barrier_hi.val() < spec.barrier_lo.val() {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "upper barrier U must be greater than or equal to lower barrier L",
        ));
    }
    if spec.vol.val() <= 0.0 || spec.expiry.val() <= 0.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "volatility and expiry must be strictly positive",
        ));
    }

    let s = spec.spot;
    let x = spec.strike;
    let l = spec.barrier_lo;
    let u = spec.barrier_hi;
    let is_down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    let is_knock_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);

    let vanilla = clamp_nonneg_finite(black_scholes_price(
        s,
        x,
        spec.vol,
        spec.expiry,
        spec.rate,
        spec.div_yield,
        spec.option_type.is_call(),
    ));

    if (is_down && s.val() <= l.val()) || (!is_down && s.val() >= u.val()) {
        return Ok(if is_knock_in { vanilla } else { T::zero() });
    }

    let std = spec.vol * spec.expiry.sqrt();
    let var_rate = spec.vol * spec.vol;
    let mu = (spec.rate - spec.div_yield) / var_rate - 0.5;
    let mu_sigma = (mu + 1.0) * std;
    let df_r = (-spec.rate * spec.expiry).exp();
    let df_q = (-spec.div_yield * spec.expiry).exp();

    let knock_in_val = if is_down {
        if s.val() >= u.val() {
            soft_untriggered_band_knock_in(
                spec.option_type,
                true,
                s,
                x,
                vanilla,
                df_r,
                df_q,
                std,
                mu,
                mu_sigma,
                l,
                u,
            )
        } else {
            // Partially triggered soft Down band: L < S < U.
            let active = soft_untriggered_band_knock_in(
                spec.option_type,
                true,
                s,
                x,
                vanilla,
                df_r,
                df_q,
                std,
                mu,
                mu_sigma,
                l,
                s,
            );
            mul_ratio(vanilla, u - s, u - l) + mul_ratio(active, s - l, u - l)
        }
    } else if s.val() <= l.val() {
        soft_untriggered_band_knock_in(
            spec.option_type,
            false,
            s,
            x,
            vanilla,
            df_r,
            df_q,
            std,
            mu,
            mu_sigma,
            l,
            u,
        )
    } else {
        // Partially triggered soft Up band: L < S < U.
        let active = soft_untriggered_band_knock_in(
            spec.option_type,
            false,
            s,
            x,
            vanilla,
            df_r,
            df_q,
            std,
            mu,
            mu_sigma,
            s,
            u,
        );
        mul_ratio(vanilla, s - l, u - l) + mul_ratio(active, u - s, u - l)
    };

    if is_knock_in {
        Ok(clamp_nonneg_finite(knock_in_val))
    } else {
        Ok(clamp_nonneg_finite(vanilla - knock_in_val))
    }
}

// ============================================================================
// 2. Heynen--Kat (1994) Partial-Time Barrier Option Engine
// ============================================================================

/// Barrier monitoring window convention for `price_partial_time_barrier`
/// (`QuantLib::PartialBarrier::Range`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialBarrierRange {
    /// Monitor barrier from $t = 0$ until `cover_event_time` $T_1 \le T_2$.
    Start,
    /// Monitor barrier on $[T_1, T_2]$; trigger only if $H$ is hit or crossed on $[T_1, T_2]$ from either side.
    EndB1,
    /// Monitor barrier on $[T_1, T_2]$; immediately trigger at $T_1$ if $S_{T_1}$ is already past $H$.
    EndB2,
}

/// Specification for `price_partial_time_barrier` (`AnalyticPartialTimeBarrierOptionEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartialTimeBarrierSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub barrier_range: PartialBarrierRange,
    pub spot: T,
    pub strike: T,
    pub barrier: T,
    pub cover_event_time: T,
    pub expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

#[inline]
fn safe_power_times_bvn<T: Real>(log_power: T, a: T, b: T, rho: T) -> T {
    let m = bivariate_normal_cdf(a, b, rho);
    if m.val() <= 0.0 {
        if log_power.val() < 300.0 && m.has_nonzero_derivative_lanes() {
            let out = log_power.exp() * m;
            if out.all_lanes_finite() {
                return out;
            }
        }
        return T::zero();
    }
    if log_power.val() < -745.0 {
        return T::zero();
    }
    if log_power.val() < 300.0 {
        return log_power.exp() * m;
    }
    // Scale m into [1, 2) by an exact power of two so Dual2::ln() never underflows m^2 -> 0.
    let k = (-m.val().log2().floor() as i32).clamp(0, 1022);
    let scale = f64::from_bits(((1023 + k) as u64) << 52);
    let m_scaled = m * scale;
    let total_log = log_power - (k as f64) * std::f64::consts::LN_2 + m_scaled.ln();
    if total_log.val() < -745.0 {
        T::zero()
    } else {
        total_log.exp()
    }
}

#[allow(clippy::too_many_arguments)]
fn partial_time_call_core<T: Real>(
    barrier_type: BarrierType,
    barrier_range: PartialBarrierRange,
    s: T,
    x: T,
    h: T,
    t1: T,
    t2: T,
    r: T,
    q: T,
    vol: T,
) -> T {
    let vanilla = clamp_nonneg_finite(black_scholes_price(s, x, vol, t2, r, q, true));
    let is_down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
    let is_knock_in = matches!(barrier_type, BarrierType::DownIn | BarrierType::UpIn);

    if barrier_range == PartialBarrierRange::Start {
        if (is_down && s.val() <= h.val()) || (!is_down && s.val() >= h.val()) {
            return if is_knock_in { vanilla } else { T::zero() };
        }
        if t1.val() == 0. {
            return if is_knock_in { T::zero() } else { vanilla };
        }
    }

    let b = r - q;
    let var_rate = vol * vol;
    let drift = b + var_rate * 0.5;
    let std1 = vol * t1.sqrt();
    let std2 = vol * t2.sqrt();
    let rho = (t1 / t2).sqrt();
    let mu = (b - var_rate * 0.5) / var_rate;

    let log_s_x = log_ratio(s, x);
    let log_s_h = log_ratio(s, h);
    let log_h_s = -log_s_h;

    let window = if barrier_range == PartialBarrierRange::Start {
        t1
    } else {
        t2
    };
    let side = if log_s_h.val() > 0. { 1. } else { -1. };
    let toward = (-b.val() * side + 0.5 * var_rate.val()).max(0.);
    if log_s_h.val().abs() - toward * window.val() > 56. * vol.val() * window.val().sqrt() {
        let triggered = barrier_range == PartialBarrierRange::EndB2 && is_down != (side > 0.);
        return if triggered == is_knock_in {
            vanilla
        } else {
            T::zero()
        };
    }

    let d1 = (log_s_x + drift * t2) / std2;
    let d2 = d1 - std2;
    let f1 = (log_s_x + log_h_s * 2.0 + drift * t2) / std2;
    let f2 = f1 - std2;

    let e1 = (log_s_h + drift * t1) / std1;
    let e2 = e1 - std1;
    let e3 = e1 + log_h_s * 2.0 / std1;
    let e4 = e3 - std1;

    let g1 = (log_s_h + drift * t2) / std2;
    let g2 = g1 - std2;
    let g3 = g1 + log_h_s * 2.0 / std2;
    let g4 = g3 - std2;

    let log_hs_mu = mu * 2.0 * log_h_s;
    let log_hs_mu1 = (mu + 1.0) * 2.0 * log_h_s;
    let s1 = s * (-q * t2).exp();
    let x1 = x * (-r * t2).exp();

    let knock_out = match barrier_range {
        PartialBarrierRange::Start => {
            let eta = if is_down { 1.0 } else { -1.0 };
            let erho = rho * eta;
            s1 * (bivariate_normal_cdf(d1, e1 * eta, erho)
                - safe_power_times_bvn(log_hs_mu1, f1, e3 * eta, erho))
                - x1 * (bivariate_normal_cdf(d2, e2 * eta, erho)
                    - safe_power_times_bvn(log_hs_mu, f2, e4 * eta, erho))
        }
        PartialBarrierRange::EndB1 => {
            if x.val() > h.val() {
                s1 * (bivariate_normal_cdf(d1, e1, rho)
                    - safe_power_times_bvn(log_hs_mu1, f1, -e3, -rho))
                    - x1 * (bivariate_normal_cdf(d2, e2, rho)
                        - safe_power_times_bvn(log_hs_mu, f2, -e4, -rho))
            } else {
                let part1 = s1
                    * (bivariate_normal_cdf(-g1, -e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, -g3, e3, -rho))
                    - x1 * (bivariate_normal_cdf(-g2, -e2, rho)
                        - safe_power_times_bvn(log_hs_mu, -g4, e4, -rho));
                let part2 = s1
                    * (bivariate_normal_cdf(-d1, -e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, -f1, e3, -rho))
                    - x1 * (bivariate_normal_cdf(-d2, -e2, rho)
                        - safe_power_times_bvn(log_hs_mu, -f2, e4, -rho));
                let part3 = s1
                    * (bivariate_normal_cdf(g1, e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, g3, -e3, -rho))
                    - x1 * (bivariate_normal_cdf(g2, e2, rho)
                        - safe_power_times_bvn(log_hs_mu, g4, -e4, -rho));
                part1 - part2 + part3
            }
        }
        PartialBarrierRange::EndB2 => {
            if is_down {
                if x.val() < h.val() {
                    s1 * (bivariate_normal_cdf(g1, e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, g3, -e3, -rho))
                        - x1 * (bivariate_normal_cdf(g2, e2, rho)
                            - safe_power_times_bvn(log_hs_mu, g4, -e4, -rho))
                } else {
                    // Heynen & Kat (1994): for X >= H, Down-Out EndB2 coincides with CoB1 (X > H).
                    s1 * (bivariate_normal_cdf(d1, e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, f1, -e3, -rho))
                        - x1 * (bivariate_normal_cdf(d2, e2, rho)
                            - safe_power_times_bvn(log_hs_mu, f2, -e4, -rho))
                }
            } else if x.val() < h.val() {
                let part1 = s1
                    * (bivariate_normal_cdf(-g1, -e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, -g3, e3, -rho))
                    - x1 * (bivariate_normal_cdf(-g2, -e2, rho)
                        - safe_power_times_bvn(log_hs_mu, -g4, e4, -rho));
                let part2 = s1
                    * (bivariate_normal_cdf(-d1, -e1, rho)
                        - safe_power_times_bvn(log_hs_mu1, e3, -f1, -rho))
                    - x1 * (bivariate_normal_cdf(-d2, -e2, rho)
                        - safe_power_times_bvn(log_hs_mu, e4, -f2, -rho));
                part1 - part2
            } else {
                // Heynen & Kat (1994): for X >= H, S_{T2} > X >= H implies max_{[T1, T2]} S_t > H,
                // so Up-Out EndB2 knocks out with probability 1.
                T::zero()
            }
        }
    };

    let ko = clamp_nonneg_finite(knock_out);
    if is_knock_in {
        clamp_nonneg_finite(vanilla - ko)
    } else {
        ko
    }
}

/// Prices a Heynen & Kat (1994) partial-time barrier option (`AnalyticPartialTimeBarrierOptionEngine`).
pub fn price_partial_time_barrier<T: Real>(
    spec: &PartialTimeBarrierSpec<T>,
) -> Result<T, AnalyticBarrierExtError> {
    TapeScope::rollback_on_err(|| {
        let out = price_partial_time_barrier_inner(spec)?;
        if !out.all_lanes_finite() {
            return Err(AnalyticBarrierExtError::InvalidInput(
                "non-finite partial-time barrier output",
            ));
        }
        Ok(out)
    })
}

fn price_partial_time_barrier_inner<T: Real>(
    spec: &PartialTimeBarrierSpec<T>,
) -> Result<T, AnalyticBarrierExtError> {
    let inputs = [
        spec.spot,
        spec.strike,
        spec.barrier,
        spec.cover_event_time,
        spec.expiry,
        spec.rate,
        spec.div_yield,
        spec.vol,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "all partial-time barrier parameters must be finite",
        ));
    }
    if spec.spot.val() <= 0.0 || spec.strike.val() <= 0.0 || spec.barrier.val() <= 0.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "spot, strike, and barrier must be strictly positive",
        ));
    }
    if spec.vol.val() <= 0.0 || spec.expiry.val() <= 0.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "volatility and expiry must be strictly positive",
        ));
    }
    if spec.cover_event_time.val() < 0.0 || spec.cover_event_time.val() > spec.expiry.val() {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "cover_event_time must satisfy 0 <= cover_event_time <= expiry",
        ));
    }

    let full = match spec.barrier_range {
        PartialBarrierRange::Start => spec.cover_event_time.val() == spec.expiry.val(),
        _ => spec.cover_event_time.val() == 0.,
    };
    if full {
        // EndB1 crosses from either side. At inception the live side
        // selects the direction of the equivalent full-period barrier.
        let barrier_type = if spec.barrier_range == PartialBarrierRange::EndB1 {
            let knock_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
            match (spec.spot.val() > spec.barrier.val(), knock_in) {
                (true, true) => BarrierType::DownIn,
                (true, false) => BarrierType::DownOut,
                (false, true) => BarrierType::UpIn,
                (false, false) => BarrierType::UpOut,
            }
        } else {
            spec.barrier_type
        };
        return Ok(price_barrier_option(&BarrierOptionSpec {
            option_type: spec.option_type,
            barrier_type,
            spot: spec.spot,
            strike: spec.strike,
            barrier: spec.barrier,
            rebate: T::zero(),
            rate: spec.rate,
            div_yield: spec.div_yield,
            vol: spec.vol,
            expiry: spec.expiry,
            monitoring: MonitoringFrequency::Continuous,
        }));
    }
    if spec.option_type.is_call() {
        Ok(partial_time_call_core(
            spec.barrier_type,
            spec.barrier_range,
            spec.spot,
            spec.strike,
            spec.barrier,
            spec.cover_event_time,
            spec.expiry,
            spec.rate,
            spec.div_yield,
            spec.vol,
        ))
    } else {
        // Put-call barrier symmetry: P(S, X, H, r, q) = C(X, S, SX/H, q, r)
        // with flipped Up <-> Down barrier direction.
        let sym_barrier_type = match spec.barrier_type {
            BarrierType::UpIn => BarrierType::DownIn,
            BarrierType::DownIn => BarrierType::UpIn,
            BarrierType::UpOut => BarrierType::DownOut,
            BarrierType::DownOut => BarrierType::UpOut,
        };
        let call_val = partial_time_call_core(
            sym_barrier_type,
            spec.barrier_range,
            spec.strike,
            spec.spot,
            mul_ratio(spec.strike, spec.spot, spec.barrier),
            spec.cover_event_time,
            spec.expiry,
            spec.div_yield,
            spec.rate,
            spec.vol,
        );
        Ok(call_val)
    }
}

// ============================================================================
// 3. Heynen--Kat (1994) Two-Asset Outside Barrier Option Engine
// ============================================================================

/// Specification for `price_two_asset_barrier` (`AnalyticTwoAssetBarrierEngine`),
/// where asset 1 ($S_1$) determines the European payoff and asset 2 ($S_2$)
/// continuously triggers the barrier $H$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoAssetBarrierSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub spot1: T,
    pub spot2: T,
    pub strike: T,
    pub barrier: T,
    pub rate: T,
    pub div_yield1: T,
    pub div_yield2: T,
    pub vol1: T,
    pub vol2: T,
    pub correlation: T,
    pub expiry: T,
}

/// Prices a Heynen & Kat (1994) two-asset outside barrier option (`AnalyticTwoAssetBarrierEngine`).
pub fn price_two_asset_barrier<T: Real>(
    spec: &TwoAssetBarrierSpec<T>,
) -> Result<T, AnalyticBarrierExtError> {
    TapeScope::rollback_on_err(|| {
        let out = price_two_asset_barrier_inner(spec)?;
        if !out.all_lanes_finite() {
            return Err(AnalyticBarrierExtError::InvalidInput(
                "non-finite two-asset barrier output",
            ));
        }
        Ok(out)
    })
}

fn price_two_asset_barrier_inner<T: Real>(
    spec: &TwoAssetBarrierSpec<T>,
) -> Result<T, AnalyticBarrierExtError> {
    let inputs = [
        spec.spot1,
        spec.spot2,
        spec.strike,
        spec.barrier,
        spec.rate,
        spec.div_yield1,
        spec.div_yield2,
        spec.vol1,
        spec.vol2,
        spec.correlation,
        spec.expiry,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "all two-asset barrier parameters must be finite",
        ));
    }
    if spec.spot1.val() <= 0.0
        || spec.spot2.val() <= 0.0
        || spec.strike.val() <= 0.0
        || spec.barrier.val() <= 0.0
    {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "spots, strike, and barrier must be strictly positive",
        ));
    }
    if spec.vol1.val() <= 0.0 || spec.vol2.val() <= 0.0 || spec.expiry.val() <= 0.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "volatilities and expiry must be strictly positive",
        ));
    }
    if spec.correlation.val().abs() > 1.0 {
        return Err(AnalyticBarrierExtError::InvalidInput(
            "correlation must lie in [-1, 1]",
        ));
    }

    let is_down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    let is_knock_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
    let vanilla = clamp_nonneg_finite(black_scholes_price(
        spec.spot1,
        spec.strike,
        spec.vol1,
        spec.expiry,
        spec.rate,
        spec.div_yield1,
        spec.option_type.is_call(),
    ));

    if (is_down && spec.spot2.val() <= spec.barrier.val())
        || (!is_down && spec.spot2.val() >= spec.barrier.val())
    {
        return Ok(if is_knock_in { vanilla } else { T::zero() });
    }

    let eta = if spec.option_type.is_call() {
        1.0
    } else {
        -1.0
    };
    let phi = if is_down { -1.0 } else { 1.0 };

    let s1 = spec.spot1;
    let s2 = spec.spot2;
    let x = spec.strike;
    let h = spec.barrier;
    let r = spec.rate;
    let b1 = r - spec.div_yield1;
    let b2 = r - spec.div_yield2;
    let sig1 = spec.vol1;
    let sig2 = spec.vol2;
    let rho = spec.correlation;
    let t = spec.expiry;
    let sqrt_t = t.sqrt();
    let std1 = sig1 * sqrt_t;
    let std2 = sig2 * sqrt_t;

    let mu1 = b1 - sig1 * sig1 * 0.5;
    let mu2 = b2 - sig2 * sig2 * 0.5;

    let log_s1_x = log_ratio(s1, x);
    let log_h_s2 = log_ratio(h, s2);
    if rho.val() == 0. && !rho.has_nonzero_derivative_lanes() {
        let wall = if is_down {
            OptionType::Put
        } else {
            OptionType::Call
        };
        return Ok(vanilla * touch_probability(s2, h, sig2, t, b2, wall, is_knock_in));
    }
    // A wall that remains more than 56 deviations away under both
    // asset and cash measures cannot change a finite price.
    let toward = (mu2 * phi)
        .val()
        .max(((mu2 + rho * sig1 * sig2) * phi).val())
        .max(0.);
    if log_h_s2.val() * phi - toward * t.val() > 56. * std2.val() {
        return Ok(if is_knock_in { T::zero() } else { vanilla });
    }

    let d1 = (log_s1_x + (mu1 + sig1 * sig1) * t) / std1;
    let d2 = d1 - std1;
    let shift_d = rho * 2.0 * log_h_s2 / std2;
    let d3 = d1 + shift_d;
    let d4 = d2 + shift_d;

    let e1 = (log_h_s2 - (mu2 + rho * sig1 * sig2) * t) / std2;
    let e2 = e1 + rho * std1;
    let shift_e = log_h_s2 * 2.0 / std2;
    let e3 = e1 - shift_e;
    let e4 = e2 - shift_e;

    let corr_arg = rho * (-eta * phi);
    let log_pow1 = ((mu2 + rho * sig1 * sig2) * 2.0 * log_h_s2) / (sig2 * sig2);
    let log_pow2 = (mu2 * 2.0 * log_h_s2) / (sig2 * sig2);

    let term_s = s1
        * (-spec.div_yield1 * t).exp()
        * (bivariate_normal_cdf(d1 * eta, e1 * phi, corr_arg)
            - safe_power_times_bvn(log_pow1, d3 * eta, e3 * phi, corr_arg));
    let term_x = x
        * (-r * t).exp()
        * (bivariate_normal_cdf(d2 * eta, e2 * phi, corr_arg)
            - safe_power_times_bvn(log_pow2, d4 * eta, e4 * phi, corr_arg));

    let knock_out = clamp_nonneg_finite((term_s - term_x) * eta);
    if is_knock_in {
        Ok(clamp_nonneg_finite(vanilla - knock_out))
    } else {
        Ok(knock_out)
    }
}
