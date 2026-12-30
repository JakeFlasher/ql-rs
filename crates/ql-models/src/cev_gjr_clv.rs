use crate::short_rate::decay_integral_ratio;
use crate::slv::slv_particle_shock;
use crate::{ComplexUnitLogCharFunc, HestonParams};
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;
use ql_math::{
    Interpolator1D, LagrangeInterpolator, MonotoneCubicInterpolator, brent_solve, inv_norm_cdf_f64,
};
use std::sync::Arc;

// =============================================================================
// Generic `Real` Gamma & Non-Central Chi-Squared Primitives (shared internally)
// =============================================================================

/// Godfrey 15-term Lanczos `ln(Gamma(z))` for `z > 0` in generic `T: Real` (53-bit accuracy).
pub(crate) fn ln_gamma_real<T: Real>(z: T) -> T {
    const G: f64 = 607.0 / 128.0;
    const C: [f64; 15] = [
        0.999_999_999_999_997_1,
        57.156_235_665_862_92,
        -59.597_960_355_475_49,
        14.136_097_974_741_747,
        -0.491_913_816_097_620_2,
        3.399_464_998_481_189e-5,
        4.652_362_892_704_858e-5,
        -9.837_447_530_487_956e-5,
        1.580_887_032_249_125e-4,
        -2.102_644_417_241_048_8e-4,
        2.174_396_181_152_126_5e-4,
        -1.643_181_065_367_639e-4,
        8.441_822_398_385_275e-5,
        -2.619_083_840_158_140_8e-5,
        3.689_918_265_953_162_5e-6,
    ];
    let mut sum = T::from_f64(C[0]);
    for (k, &ck) in C.iter().enumerate().skip(1) {
        sum += T::from_f64(ck) / (z + T::from_f64((k - 1) as f64));
    }
    let t = z + T::from_f64(G - 0.5);
    let half_ln_2pi = T::from_f64(0.5 * std::f64::consts::TAU.ln());
    half_ln_2pi + (z - T::from_f64(0.5)) * t.ln() - t + sum.ln()
}

// (d - log1p(d)) / d² for small d, including d = 0.
pub(crate) fn log_quadratic<T: Real>(d: T) -> T {
    let mut sum = T::zero();
    let mut power = T::one();
    for m in 0..18 {
        sum += power / T::from_f64((m + 2) as f64);
        power *= -d;
    }
    sum
}

pub(crate) fn ln1p_minus_delta<T: Real>(d: T) -> T {
    if d.val().abs() < 0.15 {
        -d * d * log_quadratic(d)
    } else {
        d.ln_1p() - d
    }
}

/// Cancellation-free log Gamma PDF `ln(x^(a-1) * exp(-x) / Gamma(a))` for `a > 0, x > 0`.
#[inline]
pub(crate) fn log_gamma_pdf_real<T: Real>(a: T, x: T) -> T {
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
        a * ln1p_minus_delta(d) - x.ln() + (a / T::from_f64(std::f64::consts::TAU)).ln() * 0.5
            - stirling_rem
    } else {
        (a - T::one()) * x.ln() - x - ln_gamma_real(a)
    }
}

/// CIR also admits zero degrees of freedom, with mass exp(-ncp/2) at zero.
/// In that case the Poisson mixture gives F_0(x,ncp) = Q_2(ncp,x).
/// The contiguous-shape identity F_d = F_{d+2} + 2 f_{d+2} also preserves
/// right derivatives in d and noncentrality at the boundary.
pub(crate) fn nc_chi2_cdf_or_sf<T: Real>(df: T, ncp: T, x: T, survival: bool) -> T {
    if df.val() != 0. || x.val() < 0. {
        return if survival {
            nc_chi2_sf(df, ncp, x)
        } else {
            nc_chi2_cdf(df, ncp, x)
        };
    }
    if x.val() == 0. {
        let log_mass = -ncp * 0.5;
        return if survival {
            -log_mass.exp_m1()
        } else {
            log_mass.exp()
        };
    }
    if !df.has_nonzero_derivative_lanes()
        && (ncp.val() != 0. || !ncp.has_nonzero_derivative_lanes())
    {
        let two = T::from_f64(2.);
        return if survival {
            nc_chi2_cdf(two, x, ncp)
        } else {
            nc_chi2_sf(two, x, ncp)
        };
    }
    let shifted = df + T::from_f64(2.);
    let edge = crate::vix::cir_half_nc_chi2_density(shifted * 0.5, ncp * 0.5, x * 0.5);
    if survival {
        nc_chi2_sf(shifted, ncp, x) - edge
    } else {
        nc_chi2_cdf(shifted, ncp, x) + edge
    }
}

fn nc_chi2_cdf<T: Real>(df: T, ncp: T, x: T) -> T {
    ql_math::noncentral_chi_square_cdf(x, df, ncp)
}

fn nc_chi2_sf<T: Real>(df: T, ncp: T, x: T) -> T {
    ql_math::noncentral_chi_square_sf(x, df, ncp)
}

fn nc_chi2_inv_cdf_f64(df: f64, ncp: f64, q: f64) -> f64 {
    if q <= 0. {
        return 0.;
    }
    if q >= 1. {
        return f64::INFINITY;
    }
    ql_math::inv_noncentral_chi_square_cdf(q, df, ncp, 1e-13, 200).unwrap_or(f64::NAN)
}

// =============================================================================
// 1. Cox (1975) / Schroder (1989) Analytical CEV Engine (`AnalyticCEVEngine`)
// =============================================================================

/// Boundary convention at `S -> infinity` for `\beta > 1` CEV pricing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum CevBetaAboveOneMode {
    /// Standard Schroder (1989) martingale formula satisfying `C - P = S_0 e^{-qT} - K e^{-rT}`.
    #[default]
    MartingaleSchroder,
    /// Minimal Feller / Heston–Loewenstein–Willard supermartingale convention used by
    /// `QuantLib::CEVCalculator` (`E[F_T] = F_0 * P(0.5*delta - 1, x_0 / (2t)) <= F_0`).
    QuantLibSupermartingale,
}

/// Parameters for the Constant Elasticity of Variance model
/// `dS_t = (r - q) S_t dt + \alpha S_t^\beta dW_t` with absorption at `0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AnalyticCevParams<T: Real = f64> {
    pub alpha: T,
    pub beta: T,
}

impl<T: Real> AnalyticCevParams<T> {
    pub fn new(alpha: T, beta: T) -> Self {
        Self { alpha, beta }
    }
}

/// Price a European Call or Put under `dS_t = (r - q) S_t dt + \alpha S_t^\beta dW_t`
/// (Cox 1975; Schroder 1989), supporting `0 <= \beta < 1`, `\beta < 0`, `\beta = 1`
/// (exact Black–Scholes–Merton limit), and `\beta > 1`, with smooth `Dual` / `Dual2` Greeks.
#[allow(clippy::too_many_arguments)]
pub fn price_cev_european<T: Real>(
    params: &AnalyticCevParams<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
) -> T {
    price_cev_european_with_mode(
        params,
        spot,
        strike,
        expiry,
        rate,
        div,
        is_call,
        CevBetaAboveOneMode::MartingaleSchroder,
    )
}

/// Price a European Call or Put on a CEV forward `df_t = \alpha f_t^\beta dW_t` matching
/// `QuantLib::AnalyticCEVEngine(f0, alpha, beta, discountCurve)` across all `\beta`.
pub fn price_cev_forward_ql<T: Real>(
    params: &AnalyticCevParams<T>,
    forward: T,
    strike: T,
    expiry: T,
    discount_factor: T,
    is_call: bool,
) -> T {
    assert!(
        forward.val() > 0.0
            && strike.val() > 0.0
            && expiry.val() >= 0.0
            && params.alpha.val() >= 0.0,
        "CEV requires positive forward/strike and nonnegative expiry/alpha"
    );
    let undisc = price_cev_undiscounted_core(
        params,
        forward,
        strike,
        forward - strike,
        expiry,
        is_call,
        CevBetaAboveOneMode::QuantLibSupermartingale,
    );
    discount_factor * undisc
}

#[allow(clippy::too_many_arguments)]
pub fn price_cev_european_with_mode<T: Real>(
    params: &AnalyticCevParams<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
    mode: CevBetaAboveOneMode,
) -> T {
    assert!(
        spot.val() > 0.0 && strike.val() > 0.0 && expiry.val() >= 0.0 && params.alpha.val() >= 0.0,
        "CEV requires positive spot/strike and nonnegative expiry/alpha"
    );
    if (params.beta.val() == 1. && !params.beta.has_nonzero_derivative_lanes())
        || (params.alpha.val() == 0. && !params.alpha.has_nonzero_derivative_lanes())
    {
        return ql_vol::black_scholes_price(spot, strike, params.alpha, expiry, rate, div, is_call);
    }
    // Exact Itô time-changed variance clock for F_t = S_t e^{(r - q)(T - t)}:
    // dF_t = alpha * e^{(r - q)(1 - beta)(T - t)} F_t^beta dW_t
    // => v_eff = \int_0^T alpha^2 e^{2(r - q)(1 - beta) u} du
    let one_m_beta = T::one() - params.beta;
    let carry = rate - div;
    if carry.val().abs() * expiry.val() * one_m_beta.val().abs().max(1.) > 350. {
        return cev_extreme(params, spot, strike, expiry, rate, div, is_call, mode);
    }
    let wide = ql_vol::black::wide_carry(
        spot.val(),
        strike.val(),
        expiry.val(),
        rate.val(),
        div.val(),
    );
    let discount = -rate * expiry;
    let fwd = if wide {
        spot * (carry * expiry).exp()
    } else {
        spot * (-div * expiry).exp() / discount.exp()
    };
    let clock = expiry * decay_integral_ratio(-carry * one_m_beta * expiry * 2.0);
    let gap = ql_math::scaled_math::forward_gap(spot, strike, carry * expiry, fwd);
    let price = price_cev_undiscounted_core(params, fwd, strike, gap, clock, is_call, mode);
    if wide {
        cev_discount(discount, price)
    } else {
        discount.exp() * price
    }
}

fn cev_discount<T: Real>(log: T, value: T) -> T {
    let factor = ql_math::scaled_math::scaled_exp(ql_ad::ScaledJetCoeff::from_f64(log.val()));
    T::sum_products(&[(factor, [value, (log - log.val()).exp()])])
}

// Keep the two discounted cash legs and Bessel clocks separate when
// the quoted forward itself is outside floating-point range.
#[allow(clippy::too_many_arguments)]
fn cev_extreme<T: Real>(
    params: &AnalyticCevParams<T>,
    spot: T,
    strike: T,
    t: T,
    r: T,
    q: T,
    call: bool,
    mode: CevBetaAboveOneMode,
) -> T {
    let b = T::one() - params.beta;
    let g = (r - q) * t;
    let log_cash_ratio = ql_math::scaled_math::log_ratio(spot.val(), strike.val()) + g.val();
    if params.alpha.val() == 0. && log_cash_ratio != 0. {
        return ql_vol::black_scholes_price(spot, strike, T::zero(), t, r, q, call);
    }
    let z = b * g;
    let abs_z = if z.val() < 0. { -z } else { z };
    let ratio = decay_integral_ratio(abs_z * 2.);
    if b.val() != 0. && params.alpha.val() > 0. {
        // x = y0/2, y = yK/2. When one becomes negligible, its
        // small-argument CDF times the opposite leg is still material.
        let h = b.abs() * 2.;
        let base = (T::from_f64(2.) / (t * ratio)).ln() - params.alpha.ln() * 2.;
        let ux = base + (b * spot.ln() + z.min_val(T::zero())) * 2.;
        let uy = base + (b * strike.ln() - z.max_val(T::zero())) * 2.;
        let log_h2 = h.ln() * 2.;
        let (lx, ly) = (ux - log_h2, uy - log_h2);
        let lo = lx.val().min(ly.val());
        let strict = b.val() < 0. && call && mode == CevBetaAboveOneMode::QuantLibSupermartingale;
        // For Y the OTM half-chi-square variable the exponential Markov
        // bound is exp(-(sqrt(u)-sqrt(v+a+1))^2). Leave room for both
        // the discount and two active seeds before declaring underflow.
        let hi = lx.val().max(ly.val());
        let root_gap = (hi * 0.5).exp() * -(-log_cash_ratio.abs() * h.val() * 0.5).exp_m1();
        let log_leg =
            (spot.val().ln() - q.val() * t.val()).min(strike.val().ln() - r.val() * t.val());
        let bound = (1. + 1. / h.val()).sqrt() + (4. * f64::MAX.ln() + log_leg.max(0.)).sqrt();
        if root_gap > bound {
            // A strict ITM call may still have a sizeable lost-share term.
            if strict && log_cash_ratio > 0. && lx.val() * 0.5 <= bound.ln() {
                return cev_strict_itm(
                    T::one() / h,
                    lx,
                    ly,
                    spot.ln() - q * t,
                    strike.ln() - r * t,
                    T::one(),
                );
            }
            return ql_vol::black_scholes_price(spot, strike, T::zero(), t, r, q, call);
        }
        let tiny = lo <= 0.25_f64.ln() && lx.val() + ly.val() <= (1. / h.val()).ln_1p();
        // Use the centered density for the near-Black region a >= 10.
        if tiny || h.val() <= 0.1 {
            let ls = spot.ln() - q * t;
            let lk = strike.ln() - r * t;
            return cev_discounted_legs(h, (lx, ly), (ls, lk), call, strict, tiny, ux.max_val(uy));
        }
    }
    // A common cash rescaling splits the carry evenly between both legs.
    let f = cev_discount(g * 0.5, spot);
    let k = cev_discount(-g * 0.5, strike);
    let clock = t * ratio * abs_z.exp();
    let price = price_cev_undiscounted_core(params, f, k, f - k, clock, call, mode);
    cev_discount(-(r * 0.5 + q * 0.5) * t, price)
}

// x and y are the half-chi-square coordinates and s, k the discounted
// spot and strike. All four are provided as logarithms.
fn cev_discounted_legs<T: Real>(
    h: T,
    (lx, ly): (T, T),
    (ls, lk): (T, T),
    call: bool,
    strict: bool,
    tiny: bool,
    scaled: T,
) -> T {
    let a = T::one() / h;
    let (lo, hi) = if lx.val() < ly.val() {
        (lx, ly)
    } else {
        (ly, lx)
    };
    let (v, u) = (lo.exp(), hi.exp());
    let otm = ls.val() <= lk.val();
    let (small, large) = if otm { (ls, lk) } else { (lk, ls) };
    if tiny && strict && ly.val() <= 0.25_f64.ln() {
        let (x, y) = (lx.exp(), ly.exp());
        let log = if lx.val() > ly.val() {
            ls + a * lx
        } else {
            lk + a * ly
        };
        return cev_discount(
            log + ly - x - ln_gamma_real(a + 1.),
            cev_upper_tail_factor(a, x, y),
        );
    }
    if strict && !tiny && lx.val() <= a.val().ln() {
        // In the strict lower tail the lost share probability
        // can round to one. Integrate the positive payoff directly.
        let x = lx.exp();
        let ap = a + 1.;
        let cutoff = (T::from_f64(48.) / (T::one() - x / ap)).min_val(ap.sqrt() * 16. + 64.);
        let positive = cev_integral(T::zero(), ly.exp().min_val(cutoff), |s| {
            let payoff = -(a * (s.ln() - ly)).exp_m1();
            payoff * crate::vix::cir_half_nc_chi2_density(ap, s, x)
        });
        return cev_discount(ls, positive);
    }
    let debit = if tiny {
        // The contiguous-order Bessel terms cancel between legs.
        // In units of the smaller cash the OTM value is Q(a,u)
        // plus the strict-boundary tail at (u,v), for either beta.
        let extra = v * cev_upper_tail_factor(a, u, v);
        // The common gamma Q can itself underflow before a large
        // discount. In its far wing use the contracted fraction
        // (DLMF 8.9.2) with the density on the log scale.
        if call == otm
            && small.val() > 0.
            && u.val() > a.val()
            && log_gamma_pdf_real(a.val(), u.val()) < -650.
        {
            let mut d = T::zero();
            for i in (1..=8).rev() {
                let k = i as f64;
                d = (a - k) * k / (u - a + (2. * k + 1.) + d);
            }
            return cev_discount(
                small + log_gamma_pdf_real(a, u),
                u / (u - a + 1. + d) + extra * u / a,
            );
        }
        let tail = extra * (a * hi - u - ln_gamma_real(a + 1.)).exp();
        if call == otm {
            return cev_discount(small, ql_math::incomplete_gamma_q(a, u) + tail);
        }
        ql_math::incomplete_gamma_p(a, u) - tail
    } else {
        let value = cev_density_payoff(h, v, u, large - small, scaled.exp());
        if call == otm {
            let loss = if strict {
                ql_math::incomplete_gamma_q(a, u)
            } else {
                T::zero()
            };
            return cev_discount(small, value - loss);
        }
        T::one() - value
    };
    if strict {
        return cev_strict_itm(a, lx, ly, ls, lk, debit);
    }
    cev_discount(large, T::one() - (small - large).exp() * debit)
}

fn cev_strict_itm<T: Real>(a: T, lx: T, hi: T, ls: T, lk: T, debit: T) -> T {
    let v = lx.exp();
    // In strike units the surviving share is (u/v)^a P(a,v).
    if v.val() > 0.25 {
        return cev_discount(
            ls,
            ql_math::incomplete_gamma_p(a, v) - (lk - ls).exp() * debit,
        );
    }
    // For v <= 1/4 truncate the scaled P series at degree 13.
    let mut sum = T::one();
    for i in (1..=13).rev() {
        sum = T::one() + sum * v / (a + i as f64);
    }
    let log_share = a * hi - ln_gamma_real(a + 1.) + sum.ln() - v;
    let shift = log_share.max_val(T::zero());
    cev_discount(
        lk + shift,
        (log_share - shift).exp() - debit * (-shift).exp(),
    )
}

fn cev_integral<T: Real>(lo: T, hi: T, f: impl Fn(T) -> T) -> T {
    let half = (hi - lo) * 0.5;
    let rule = gauss_legendre(96);
    let mut sum = T::zero();
    for (&x, &weight) in rule.nodes().iter().zip(rule.weights()) {
        sum += f(lo + half * (1. + x)) * weight;
    }
    sum * half
}

// In units of the smaller cash the OTM payoff is (1-(u/Y)^a)+
// with 2Y ~ chi2(2a+2,2v). Center the Bessel exponent before
// differentiating. Y=v(1+t)^2+a(1+t), w=t*sqrt(a+2v).
fn cev_density_payoff<T: Real>(h: T, v: T, u: T, gap: T, scaled_u: T) -> T {
    // Scale both coordinates by h^2, h=1/a, before subtracting.
    let scaled_v = scaled_u * (-gap * h).exp();
    let d = h + scaled_v * 2.;
    let s = d.sqrt();
    let b = scaled_v / d;
    let offset = (scaled_u * gap * decay_integral_ratio(gap * h) - 1.) / s;
    let w0 = offset * 2. / (T::one() + (T::one() + b * offset * h * 4. / s).sqrt());
    // The centered exponent approaches -w^2/2. For the finite-shape
    // CIR density allow twice the positive width.
    let lo = w0.max_val(T::from_f64(-12.));
    let uniform = v.val() > 4096.;
    let hi = lo.max_val(T::zero()) + if uniform { 12. } else { 24. };
    cev_integral(lo, hi, |w| {
        let t = w * h / s;
        let delta = (w - w0) * (s + b * h * (w + w0));
        let density = if uniform {
            // DLMF 10.41.3 with inv = 1/hypot(a, 2 sqrt(vY)).
            let r = T::one() + b * t * 2.;
            let p = h / (r * d);
            let e = if t.val().abs() < 0.15 {
                -h * (w / s) * (w / s) * log_quadratic(t)
            } else {
                ln1p_minus_delta(t) / h
            };
            (e - b * w * w).exp()
                * (r / std::f64::consts::TAU).sqrt()
                * ql_math::bessel_i_uniform_series(p * h, p)
        } else {
            crate::vix::cir_half_nc_chi2_density(T::one() / h + 1., v, u + delta / h)
                * (s / h + b * w * 2.)
        };
        let q = delta / scaled_u;
        -density * (-q * ql_math::ou_moments::log_ratio(h * q)).exp_m1()
    })
}

// With a = 1/(2(beta-1)), y = y0/2 and z = yk/2, scale the
// squared-Bessel state by its exercise boundary. Integrating the
// payoff gives F z y^a exp(-y)/Gamma(a+1) times the integral of
// (1-t^a) exp(-zt) 0F1(;a+1; yzt) on [0,1]. For small z use the
// differential equation for the last two factors to integrate termwise.
fn cev_upper_call_tail<T: Real>(forward: T, a: T, y: T, z: T) -> T {
    if y.val() == 0. || z.val() == 0. {
        return T::zero();
    }
    forward * z * log_gamma_pdf_real(a + 1., y).exp() * cev_upper_tail_factor(a, y, z)
}

fn cev_upper_tail_factor<T: Real>(a: T, y: T, z: T) -> T {
    let mut previous = T::zero();
    let mut term = T::one();
    let mut sum = a / (a + T::one());
    for n in 1..=128 {
        let k = T::from_f64(n as f64);
        let next = z * ((y - a - k * 2. + T::one()) * term - z * previous) / k / (k + a);
        let j = k + T::one();
        sum += next * a / j / (j + a);
        previous = term;
        term = next;
        if n > 8 && term.val().abs() + previous.val().abs() < 1e-18 * sum.val().abs() {
            break;
        }
    }
    sum
}

fn price_cev_undiscounted_core<T: Real>(
    params: &AnalyticCevParams<T>,
    fwd: T,
    strike: T,
    gap: T,
    clock: T,
    is_call: bool,
    mode: CevBetaAboveOneMode,
) -> T {
    if clock.val() <= 0. {
        return ql_vol::black76_with_difference(fwd, strike, gap, T::zero(), T::zero(), is_call);
    }
    let one_m_beta = T::one() - params.beta;
    // Scale by the forward before squaring. A common change of cash units
    // must cancel the corresponding change in the CEV coefficient.
    let std = params.alpha / (fwd.ln() * one_m_beta).exp() * clock.sqrt();
    if std.val() == 0. {
        // Fixed-ATM right derivative is F^β sqrt(clock) / sqrt(2π).
        return ql_vol::black76_with_difference(fwd, strike, gap, std, T::one(), is_call);
    }
    let log_fk = if gap.val().abs() <= 0.5 * strike.val() {
        (gap / strike).ln_1p()
    } else {
        ql_math::scaled_math::log_ratio(fwd, strike)
    };
    // Reflected Gaussian law at beta=0. Near the money and at small
    // volatility the generic two-CDF form subtracts nearly equal values.
    if params.beta.val() == 0.
        && !params.beta.has_nonzero_derivative_lanes()
        && std.val() <= 0.25
        && strike.val() >= fwd.val() * 0.25
        && gap.val() == fwd.val() - strike.val()
    {
        let c = |f, call| ql_vol::bachelier_price(f, strike, params.alpha, clock, T::one(), call);
        return c(fwd, is_call) - c(-fwd, true);
    }
    let x = one_m_beta * log_fk;
    let scaled = std * one_m_beta;
    // Hagan–Woodward continuation near the Black limit and in the
    // narrow ATM region where the two noncentral CDFs lose time value.
    if one_m_beta.val() == 0.
        || ((one_m_beta.val().abs() < 1e-4 || (scaled.val().abs() < 1e-4 && x.val().abs() < 1e-3))
            && scaled.val().abs() * std.val() < 0.01)
    {
        let mid_std = std * (x * 0.5).exp();
        let x2 = x * x;
        let z = one_m_beta * mid_std;
        // The second-order elasticity expansion of the Bessel density
        // also contributes -b² sigma_mid^5/96 to Black total volatility.
        let q = z * mid_std;
        let total_std = mid_std * (T::one() + z * z / 24. - q * q / 96.)
            / (T::one() + x2 / 24. + x2 * x2 / 1920.);
        return ql_vol::black76_with_difference(fwd, strike, gap, total_std, T::one(), is_call);
    }

    let y0 = T::one() / (scaled * scaled);
    if y0.val() == f64::INFINITY {
        return (if is_call { gap } else { -gap }).max_val(T::zero());
    }
    let yk = if x.val().abs() > 350. {
        (y0.ln() - x * 2.).exp()
    } else {
        y0 * (-x * 2.).exp()
    };
    let df_lo = T::one() / one_m_beta.abs();
    let df_hi = df_lo + T::from_f64(2.);
    if yk.val() == f64::INFINITY {
        return match (one_m_beta.val() > 0., is_call, mode) {
            (true, false, _) => -gap,
            (false, true, CevBetaAboveOneMode::QuantLibSupermartingale) => {
                fwd * ql_math::incomplete_gamma_p(df_lo * 0.5, y0 * 0.5) - strike
            }
            (false, true, _) => gap,
            _ => T::zero(),
        };
    }

    if one_m_beta.val() > 0.0 {
        // beta < 1 (delta < 2): absorbing boundary at 0, true martingale (E[F_T] = F_0)
        if is_call {
            fwd * nc_chi2_sf(df_hi, y0, yk) - strike * nc_chi2_cdf(df_lo, yk, y0)
        } else {
            strike * nc_chi2_sf(df_lo, yk, y0) - fwd * nc_chi2_cdf(df_hi, y0, yk)
        }
    } else {
        // beta > 1 (delta > 2)
        if is_call {
            match mode {
                CevBetaAboveOneMode::MartingaleSchroder => {
                    fwd * nc_chi2_sf(df_lo, yk, y0) - strike * nc_chi2_cdf(df_hi, y0, yk)
                }
                CevBetaAboveOneMode::QuantLibSupermartingale => {
                    let (a, y, z) = (df_lo * 0.5, y0 * 0.5, yk * 0.5);
                    if z.val() <= 0.25 && y.val() <= 1_000. {
                        return cev_upper_call_tail(fwd, a, y, z);
                    }
                    let share = if y.val() > a.val() {
                        nc_chi2_sf(df_lo, yk, y0) - ql_math::incomplete_gamma_q(a, y)
                    } else {
                        ql_math::incomplete_gamma_p(a, y) - nc_chi2_cdf(df_lo, yk, y0)
                    };
                    fwd * share - strike * nc_chi2_cdf(df_hi, y0, yk)
                }
            }
        } else {
            strike * nc_chi2_sf(df_hi, y0, yk) - fwd * nc_chi2_cdf(df_lo, yk, y0)
        }
    }
}

// =============================================================================
// 2. Duan (1995) Risk-Neutral GJR-GARCH(1,1) Analytic & Monte Carlo Engines
// =============================================================================

/// Parameters for Duan (1995) / Glosten–Jagannathan–Runkle (1993) GJR-GARCH(1,1)
/// option pricing (`QuantLib::GJRGARCHModel` / `AnalyticGJRGARCHEngine`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GjrGarchParams<T: Real = f64> {
    /// Daily variance intercept `\omega >= 0`.
    pub omega: T,
    /// Symmetric ARCH innovation weight `\alpha >= 0`.
    pub alpha: T,
    /// Autoregressive GARCH persistence weight `\beta >= 0`.
    pub beta: T,
    /// Asymmetric negative-return leverage weight `\gamma` (`\alpha + \gamma >= 0`).
    pub gamma: T,
    /// Unit market price of risk `\lambda`.
    pub lambda: T,
    /// Continuously compounded risk-free rate `r`.
    pub r: T,
    /// Continuously compounded dividend yield `q`.
    pub q: T,
    /// Initial daily conditional variance `v_0 = h_1 >= 0`.
    pub v0: T,
    /// Trading/calendar days per year (QuantLib default: `365.0`).
    pub days_per_year: f64,
}

// I_j(l) = E[(l-Z)_+^j]. In the left tail forward recurrence subtracts
// almost equal numbers. Recurse backwards for I_j / I_{j-1} there.
fn gjr_partial_moments<T: Real, const N: usize>(l: T) -> [T; N] {
    let mut m = [T::zero(); N];
    m[0] = l.norm_cdf();
    if l.val() < -2.0 {
        let mut ratio = T::zero();
        for j in (1..=128).rev() {
            ratio = T::from_f64(j as f64) / (ratio - l);
            if j < N {
                m[j] = ratio;
            }
        }
        for j in 1..N {
            let previous = m[j - 1];
            m[j] *= previous;
        }
    } else {
        m[1] = l * m[0] + l.norm_pdf();
        for j in 2..N {
            m[j] = l * m[j - 1] + m[j - 2] * ((j - 1) as f64);
        }
    }
    m
}

impl<T: Real> GjrGarchParams<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(omega: T, alpha: T, beta: T, gamma: T, lambda: T, r: T, q: T, v0: T) -> Self {
        Self {
            omega,
            alpha,
            beta,
            gamma,
            lambda,
            r,
            q,
            v0,
            days_per_year: 365.0,
        }
    }

    pub fn with_days_per_year(mut self, days_per_year: f64) -> Self {
        self.days_per_year = days_per_year;
        self
    }

    fn pricing_steps(&self, spot: T, strike: T, expiry: f64) -> usize {
        let days = (self.days_per_year * expiry).round();
        assert!(
            spot.val().is_finite()
                && spot.val() > 0.
                && strike.val().is_finite()
                && strike.val() > 0.
                && expiry >= 0.
                && self.days_per_year > 0.
                && days < usize::MAX as f64,
            "GJR-GARCH requires finite positive spot, strike and clock, and nonnegative expiry"
        );
        assert!(
            self.v0.val() >= 0.
                && self.omega.val() >= 0.
                && self.alpha.val() >= 0.
                && self.beta.val() >= 0.
                && self.alpha.val() + self.gamma.val() >= 0.
                && [
                    self.v0,
                    self.omega,
                    self.alpha,
                    self.beta,
                    self.gamma,
                    self.lambda,
                    self.r,
                    self.q
                ]
                .iter()
                .all(|x| x.val().is_finite()),
            "invalid GJR-GARCH parameters"
        );
        if self.v0.val() == 0. && self.omega.val() == 0. {
            0
        } else {
            days as usize
        }
    }

    // Reflect the innovation if leverage is negative. Use the smaller
    // variance weight as the base so the other side adds a positive moment.
    fn oriented_innovations(&self) -> (T, T, T, f64) {
        if self.gamma.val() < 0. {
            (self.alpha + self.gamma, -self.gamma, -self.lambda, -1.)
        } else {
            (self.alpha, self.gamma, self.lambda, 1.)
        }
    }

    /// Risk-neutral expected multiplier of the previous daily variance.
    pub fn persistence_m1(&self) -> T {
        let (a, g, l, _) = self.oriented_innovations();
        self.beta + (a * (l * l + 1.) + g * gjr_partial_moments::<T, 3>(l)[2])
    }

    /// Unconditional risk-neutral daily variance `\omega / (1 - m_1)`.
    pub fn stationary_variance(&self) -> T {
        self.omega / (T::one() - self.persistence_m1())
    }
}

/// Analytical four-moment Edgeworth European option approximation under GJR-GARCH(1,1),
/// matching `QuantLib::AnalyticGJRGARCHEngine` (Yee Man Chan 2008 / Duan et al. 1999)
/// with quadratic cost via geometric prefix sums. Zero and one observation are exact.
/// The multi-day approximation omits higher variance terms in the fourth moment
/// and can be inaccurate at large accumulated variance.
pub fn price_gjr_garch_analytic<T: Real>(
    params: &GjrGarchParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    is_call: bool,
) -> T {
    let n_days = params.pricing_steps(spot, strike, expiry);
    let r = params.r * expiry;
    let q = params.q * expiry;
    if n_days <= 1 {
        let sd = if n_days == 0 || params.v0.val() == 0. {
            T::zero()
        } else {
            params.v0.sqrt()
        };
        return ql_vol::black_scholes_price(spot, strike, sd, T::one(), r, q, is_call);
    }

    // Express the return in units of sqrt(u). The variance recursion
    // remains linear after dividing daily variances by u, and its powers
    // stay representable down to subnormal daily variances.
    let scale = params.v0.val().max(params.omega.val());
    let u = if scale < 1e-60 { scale.max(1e-300) } else { 1. };
    let root = u.sqrt();
    let h1 = params.v0 / u;
    let b0 = params.omega / u;
    let (a, g, la, side) = params.oriented_innovations();
    let b = params.beta;
    let m = gjr_partial_moments::<T, 7>(la);
    let l2 = la * la;
    let u1 = a * (l2 + 1.) + g * m[2];
    let u2 = a * a * ((l2 + 6.) * l2 + 3.) + g * (a * 2. + g) * m[4];
    let u3 = a * a * a * (((l2 + 15.) * l2 + 45.) * l2 + 15.)
        + g * (a * a * 3. + a * g * 3. + g * g) * m[6];
    let m1 = b + u1;
    let m2 = b * (b + u1 * 2.) + u2;
    let m3 = b * (b * (b + u1 * 3.) + u2 * 3.) + u3;
    // Gaussian integration by parts for the mixed moments of the
    // innovation and next variance. Only odd powers change orientation.
    let v1 = (a * la + g * m[1]) * (-2. * side);
    let v2 = b * v1 * 2. - (a * a * la * (l2 + 3.) + g * (a * 2. + g) * m[3]) * (4. * side);
    let z1 = m1 + (a + g * m[0]) * 2.;
    let x1 = v1 * 3. - params.gamma * la.norm_pdf() * 2.;

    // D[k] = (m1^k - m2^k)/(m1-m2), including coincident roots.
    let mut d12 = vec![T::zero(); n_days + 1];
    // Exact division-free polynomial conditional moment coefficients over lag L = 0..=n_days:
    //   E[h_{t+L}   | h_t = H] = c10[L] + c11[L]*H
    //   E[h_{t+L}^2 | h_t = H] = c20[L] + c21[L]*H + c22[L]*H^2
    //   E[h_{t+L}^3 | h_t = H] = c30[L] + c31[L]*H + c32[L]*H^2 + c33[L]*H^3
    // Avoids 0/0 singularities when m1 == m2 (e.g. BSM limit alpha = gamma = 0) or m1 == 1 (IGARCH).
    let mut c10 = vec![T::zero(); n_days + 1];
    let mut c11 = vec![T::one(); n_days + 1];
    let mut c20 = vec![T::zero(); n_days + 1];
    let mut c21 = vec![T::zero(); n_days + 1];
    let mut c22 = vec![T::one(); n_days + 1];
    let mut c30 = vec![T::zero(); n_days + 1];
    let mut c31 = vec![T::zero(); n_days + 1];
    let mut c32 = vec![T::zero(); n_days + 1];
    let mut c33 = vec![T::one(); n_days + 1];
    // Prefix sums `pref_m1[len] = \sum_{k=0}^{len-1} m1^k` and `pref_g1[len] = \sum_{k=0}^{len-1} (1 - m1^{k+1})/(1 - m1)`
    let mut pref_m1 = vec![T::zero(); n_days + 1];
    let mut pref_m1_shift = vec![T::zero(); n_days + 1];
    let mut pref_g1 = vec![T::zero(); n_days + 1];
    let b0_2 = b0 * b0;
    let b0_3 = b0_2 * b0;
    for idx in 1..=n_days {
        let p = idx - 1;
        d12[idx] = c11[p] + m2 * d12[p];
        c10[idx] = b0 + m1 * c10[p];
        c11[idx] = c11[p] * m1;
        c20[idx] = b0_2 + b0 * m1 * c10[p] * 2.0 + m2 * c20[p];
        c21[idx] = b0 * m1 * c11[p] * 2.0 + m2 * c21[p];
        c22[idx] = c22[p] * m2;
        c30[idx] = b0_3 + b0_2 * m1 * c10[p] * 3.0 + b0 * m2 * c20[p] * 3.0 + m3 * c30[p];
        c31[idx] = b0_2 * m1 * c11[p] * 3.0 + b0 * m2 * c21[p] * 3.0 + m3 * c31[p];
        c32[idx] = b0 * m2 * c22[p] * 3.0 + m3 * c32[p];
        c33[idx] = c33[p] * m3;
        pref_m1[idx] = pref_m1[p] + c11[p];
        pref_m1_shift[idx] = pref_m1_shift[p] + c11[idx];
        pref_g1[idx] = pref_g1[p] + pref_m1[idx];
    }

    let mut s_eh = T::zero();
    let mut s_eh2 = T::zero();
    let mut s_eh3 = T::zero();
    let mut s_ehh = T::zero();
    let mut s_eh1_2eh = T::zero();
    let mut s_ehh2 = T::zero();
    let mut s_eh2h = T::zero();
    let mut s_eh1_2eh2 = T::zero();
    let mut s_eh3_2eh = T::zero();
    let mut s_ehe2h = T::zero();
    let mut s_eh3_2e3h = T::zero();
    let mut s_ehhh = T::zero();
    let mut s_eh1_2ehh = T::zero();
    let mut s_ehh1_2eh = T::zero();
    let mut s_eh1_2eh1_2eh = T::zero();

    let h1_2 = h1 * h1;
    let h1_3 = h1_2 * h1;
    for i in 0..n_days {
        let eh = c10[i] + c11[i] * h1;
        // A zero conditional variance contributes no stochastic return.
        if eh.val() == 0. {
            continue;
        }
        let eh2 = c20[i] + c21[i] * h1 + c22[i] * h1_2;
        let eh3 = c30[i] + c31[i] * h1 + c32[i] * h1_2 + c33[i] * h1_3;

        let sqrt_eh = eh.sqrt();
        let eh3_2 = eh2 / sqrt_eh * 0.375 + sqrt_eh * eh * 0.625;
        let eh5_2 = sqrt_eh * eh2 * 1.875 - sqrt_eh * eh * eh * 0.875;

        s_eh += eh;
        s_eh2 += eh2;
        s_eh3 += eh3;

        for j in 0..(n_days.saturating_sub(i + 1)) {
            let jp1 = j + 1;
            let d12_jp1 = d12[jp1];

            let ehh = c10[jp1] * eh + c11[jp1] * eh2;
            let ehh2 = c20[jp1] * eh + c21[jp1] * eh2 + c22[jp1] * eh3;
            let eh2h = c10[jp1] * eh2 + c11[jp1] * eh3;
            let eh1_2eh = v1 * c11[j] * eh3_2;
            let eh1_2eh2 = b0 * v1 * d12_jp1 * eh3_2 * 2.0 + v2 * c22[j] * eh5_2;

            let ijp1 = i + j + 1;
            let ehij = c10[ijp1] + c11[ijp1] * h1;
            if ehij.val() == 0. {
                continue;
            }
            let sqrt_ehij = ehij.sqrt();
            let ehh3_2 =
                ehh2 / sqrt_ehij * 0.375 + sqrt_ehij * ehh * 0.75 - sqrt_ehij * ehij * eh * 0.125;
            let eh3_2eh = v1 * c11[j] * eh5_2;
            let eh3_2e3h = x1 * c11[j] * eh5_2;
            let eh1_2eh3_2 = eh1_2eh2 / sqrt_ehij * 0.375 + sqrt_ehij * eh1_2eh * 0.75;

            s_ehh += ehh;
            s_eh1_2eh += eh1_2eh;
            s_ehh2 += ehh2;
            s_eh2h += eh2h;
            s_eh1_2eh2 += eh1_2eh2;
            s_eh3_2eh += eh3_2eh;
            s_ehe2h += c10[jp1] * eh + z1 * c11[j] * eh2;
            s_eh3_2e3h += eh3_2e3h;

            let k_len = n_days.saturating_sub(i + j + 2);
            if k_len > 0 {
                let sum_g1_kp1 = pref_g1[k_len];
                let sum_m1_kp1 = pref_m1_shift[k_len];
                let sum_m1_k = pref_m1[k_len];

                s_ehhh += b0 * ehh * sum_g1_kp1 + ehh2 * sum_m1_kp1;
                s_eh1_2ehh += b0 * eh1_2eh * sum_g1_kp1 + eh1_2eh2 * sum_m1_kp1;
                s_ehh1_2eh += v1 * ehh3_2 * sum_m1_k;
                s_eh1_2eh1_2eh += v1 * eh1_2eh3_2 * sum_m1_k;
            }
        }
    }

    // A deterministic drift leaves every centered moment unchanged.
    // Exclude carry before forming the raw powers to retain small risks.
    let ex = -s_eh * (root * 0.5);
    let sd1 = s_ehh * 2.0 + s_eh2;
    let sd2 = s_eh;
    let sd3 = s_eh1_2eh;
    let ex2 = sd1 * (u * 0.25) + sd2 - sd3 * root;

    let st1 = s_ehhh * 6.0 + s_ehh2 * 3.0 + s_eh2h * 3.0 + s_eh3;
    let st2 = s_eh1_2eh * 3.0;
    let st3 = s_ehh1_2eh * 2.0 + s_eh1_2ehh * 2.0 + s_eh3_2eh * 2.0 + s_eh1_2eh2;
    let st4 = s_ehe2h + s_ehh + s_eh2 + s_eh1_2eh1_2eh * 2.0;
    let ex3 = st2 - st1 * (u * root * 0.125) + st3 * (u * 0.75) - st4 * (root * 1.5);

    let sq2 = s_ehe2h * 6.0 + s_eh1_2eh1_2eh * 12.0 + s_eh2 * 3.0;
    let sq4 = s_ehhh * 2.0 + s_ehh2 * 2.0;
    let sq5 = s_ehh1_2eh * 3.0 + s_eh1_2ehh * 3.0 + s_eh3_2eh * 3.0 + s_eh1_2eh2 * 3.0 + s_eh3_2e3h;
    let ex4 = sq2 + sq4 * (u * 1.5) - sq5 * (root * 2.);

    let var = ex2 - ex * ex;
    if var.val() <= 0. {
        return ql_vol::black_scholes_price(spot, strike, T::zero(), T::one(), r, q, is_call);
    }
    let stdev = var.sqrt();
    let mu3 = ex3 - var * ex * 3.0 - ex * ex * ex;
    let mu4 = ex4 + ex * ex * ex2 * 6.0 - ex * ex * ex * ex * 3.0 - ex * ex3 * 4.0;
    let k3 = mu3 / (var * stdev);
    let k4 = mu4 / (var * var);

    let del = (ex + var * (root * 0.5)) / stdev;
    let stdev = stdev * root;
    let var = var * u;
    let d = (ql_math::scaled_math::log_ratio(spot, strike) + (r - q) + var * 0.5) / stdev;
    let d_star = d + del;
    let pdf_d_star = d_star.norm_pdf();
    let cdf_d_star = d_star.norm_cdf();

    let shift = del * stdev;
    let prepaid = spot * (-q).exp();
    let s_adj = prepaid * shift.exp();
    let base = ql_vol::black_scholes_price(spot, strike, stdev, T::one(), r, q - shift, is_call);
    let parity = if is_call {
        T::zero()
    } else {
        prepaid * shift.exp_m1()
    };
    let a3 = s_adj * stdev * ((stdev * 2.0 - d_star) * pdf_d_star + var * cdf_d_star) / 6.0;
    let a4 = s_adj
        * stdev
        * ((d_star * d_star - T::one() - stdev * (d_star - stdev) * 3.0) * pdf_d_star
            - var * stdev * cdf_d_star)
        / 24.0;
    base + parity + k3 * a3 + (k4 - T::from_f64(3.)) * a4
}

/// Seeded antithetic Monte Carlo European option pricer under Duan (1995) risk-neutral
/// GJR-GARCH(1,1) dynamics:
/// `\ln(S_{t+1}/S_t) = (r_d - q_d) - 0.5 h_{t+1} + \sqrt{h_{t+1}} \xi_{t+1}`,
/// `h_{t+2} = \omega + [\beta + (\alpha + \gamma \mathbf{1}_{\xi_{t+1} < \lambda})(\xi_{t+1} - \lambda)^2] h_{t+1}`.
pub fn simulate_gjr_garch_european<T: Real>(
    params: &GjrGarchParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    n_paths: usize,
    seed: u64,
    is_call: bool,
) -> T {
    assert!(n_paths >= 2, "GJR-GARCH MC requires n_paths >= 2");
    let n_days = params.pricing_steps(spot, strike, expiry);
    let df_r = (-params.r * T::from_f64(expiry)).exp();
    if n_days == 0 {
        return ql_vol::black_scholes_price(
            spot,
            strike,
            T::zero(),
            T::from_f64(expiry),
            params.r,
            params.q,
            is_call,
        );
    }
    let unit = crate::rough::payoff_unit(spot.val().max(strike.val()), n_paths);
    let (spot, strike) = (spot / unit, strike / unit);

    let r_daily = (params.r - params.q) * T::from_f64(expiry / (n_days as f64));
    let mut sum_payoff = T::zero();
    for path in 0..n_paths {
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let pair_idx = (path / 2) as u64;
        let mut log_ret = T::zero();
        let mut h = params.v0;
        for step in 0..n_days {
            let z = slv_particle_shock(seed, step as u64, pair_idx, 0) * sign;
            let z_t = T::from_f64(z);
            let h_pos = h.max_val(T::zero());
            log_ret += r_daily - h_pos * 0.5 + h_pos.sqrt() * z_t;
            let eps_phys = z_t - params.lambda;
            let ind = if eps_phys.val() < 0.0 {
                T::one()
            } else {
                T::zero()
            };
            h = params.omega
                + (params.beta + (params.alpha + params.gamma * ind) * eps_phys * eps_phys) * h_pos;
        }
        let gap = ql_math::scaled_math::forward_gap(spot, strike, log_ret, spot * log_ret.exp());
        sum_payoff += (if is_call { gap } else { -gap }).max_val(T::zero());
    }
    df_r * (sum_payoff / n_paths as f64) * unit
}

// =============================================================================
// 3. Grzelak (2016) Collocated Local Volatility (`NormalClvMapping`, `SquareRootClvMapping`)
// =============================================================================

/// Spatial interpolation scheme across collocation nodes `(x_j, s_j)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ClvSpatialInterp {
    /// Berrut–Trefethen (2004) barycentric Lagrange polynomial (`QuantLib::LagrangeInterpolation`).
    #[default]
    Lagrange,
    /// Fritsch–Carlson shape-preserving monotonic cubic Hermite spline with linear tail continuation.
    MonotoneCubic,
}

#[derive(Clone, Debug)]
enum SpatialCollocator {
    Lagrange(LagrangeInterpolator<f64>),
    MonotoneSpline(MonotoneCubicInterpolator<f64>),
}
impl SpatialCollocator {
    fn new(x: Vec<f64>, y: Vec<f64>, kind: ClvSpatialInterp) -> Self {
        match kind {
            ClvSpatialInterp::Lagrange => Self::Lagrange(LagrangeInterpolator::new(x, y)),
            ClvSpatialInterp::MonotoneCubic => {
                Self::MonotoneSpline(MonotoneCubicInterpolator::new(x, y))
            }
        }
    }

    fn eval(&self, z: f64) -> f64 {
        match self {
            Self::Lagrange(p) => p.eval(z),
            Self::MonotoneSpline(spline) => {
                let n = spline.x.len();
                if z < spline.x[0] {
                    spline.y[0] + spline.slopes[0] * (z - spline.x[0])
                } else if z > spline.x[n - 1] {
                    spline.y[n - 1] + spline.slopes[n - 1] * (z - spline.x[n - 1])
                } else {
                    spline.eval(z)
                }
            }
        }
    }
}

fn clv_strike(forward: f64, x: f64) -> f64 {
    if x.abs() < 700. {
        forward * x.exp()
    } else {
        (forward.ln() + x).exp()
    }
}

/// Target market marginal distribution at a single maturity `T_k` for CLV collocation.
#[derive(Clone)]
pub struct ClvMarginalSlice {
    pub maturity: f64,
    pub forward: f64,
    black_std: Option<f64>,
    cdf_fn: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    inv_cdf_fn: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

impl std::fmt::Debug for ClvMarginalSlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClvMarginalSlice")
            .field("maturity", &self.maturity)
            .field("forward", &self.forward)
            .finish()
    }
}

// Gil-Pelaez with the asymptotic phase removed and a centered Gaussian
// subtracted to regularize frequency zero. The multiplier cancels the
// Lewis denominator in the shared half-period quadrature.
fn heston_fourier_probability(
    params: &HestonParams<f64>,
    t: f64,
    atm_std: f64,
    y: f64,
    upper: bool,
) -> f64 {
    let center = -params.rho * (params.v0 + params.kappa * params.theta * t) / params.sigma_v;
    let m = center - y;
    if params.rho == -1. && m <= 0. {
        return f64::from(!upper);
    }
    if params.rho == 1. && params.sigma_v < 2. * params.kappa && m >= 0. {
        return f64::from(upper);
    }
    let sd = atm_std.clamp(0.01, 2.);
    let difference = |w: f64| {
        let mut lp = params.ln_char_func_unit_forward(crate::Complex::from_real(w), t);
        lp.im -= w * center;
        let u = crate::forward_heston::exp_difference(lp, -0.5 * (sd * w).powi(2));
        let scale = w + 0.25 / w;
        crate::Complex::new(-u.im * scale, u.re * scale)
    };
    let cfg = crate::ForwardStartIntegration {
        max_evaluations: 262_144,
        ..Default::default()
    };
    let integrate = |tol| {
        crate::forward_heston::fourier(difference, m, sd, std::f64::consts::FRAC_1_PI, tol, 4, cfg)
    };
    let (p, _, _) = integrate(1e-11)
        .or_else(|_| integrate(cfg.abs_tolerance))
        .expect("unresolved Heston CLV Fourier tail");
    if upper {
        ((m / sd).norm_cdf() - p).clamp(0., 1.)
    } else {
        ((-m / sd).norm_cdf() + p).clamp(0., 1.)
    }
}

impl ClvMarginalSlice {
    /// Exact lognormal Black–Scholes marginal at `maturity`.
    pub fn from_black_vol(maturity: f64, spot: f64, rate: f64, div: f64, vol: f64) -> Self {
        let forward = spot * ((rate - div) * maturity).exp();
        let std = vol * maturity.sqrt();
        assert!(forward.is_finite() && forward > 0. && std.is_finite() && std > 0.);
        let cdf_fn = move |k: f64| {
            if k <= 0. {
                return 0.;
            }
            (ql_math::scaled_math::log_ratio(k, forward) / std + 0.5 * std).norm_cdf()
        };
        let inv_cdf_fn = move |q: f64| {
            if q == 0. {
                0.
            } else if q == 1. {
                f64::INFINITY
            } else {
                clv_strike(forward, std * (inv_norm_cdf_f64(q) - 0.5 * std))
            }
        };
        Self {
            maturity,
            forward,
            black_std: Some(std),
            cdf_fn: Arc::new(cdf_fn),
            inv_cdf_fn: Arc::new(inv_cdf_fn),
        }
    }

    /// Market smile marginal from a strike-dependent implied Black volatility `vol_fn(K)`,
    /// using the Breeden–Litzenberger digital relation (`QuantLib::GBSMRNDCalculator`).
    /// Requires a positive, finite, arbitrage-free smile on the sampled strikes.
    pub fn from_smile_vol_fn<F>(maturity: f64, spot: f64, rate: f64, div: f64, vol_fn: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        let forward = spot * ((rate - div) * maturity).exp();
        assert!(maturity.is_finite() && maturity > 0. && forward.is_finite() && forward > 0.);
        let vol = move |k: f64| {
            let v = vol_fn(k);
            assert!(
                v.is_finite() && v > 0.,
                "CLV requires finite positive smile volatility {v} at {k}"
            );
            v
        };
        let root = maturity.sqrt();
        let atm_std = vol(forward) * root;
        Self::from_cdf(maturity, forward, atm_std, 0., move |k, upper| {
            if k <= 0. {
                return f64::from(upper);
            }
            if k == f64::INFINITY {
                return f64::from(!upper);
            }
            // F φ(d1) = K φ(d2), so differentiate in relative strike units.
            const H: f64 = 1e-3;
            let sd = vol(k) * root;
            let d2 = ql_math::scaled_math::log_ratio(forward, k) / sd - 0.5 * sd;
            let slope = (vol(k * (1. + H)) - vol(k * (1. - H))) / (2. * H);
            let skew = d2.norm_pdf() * root * slope;
            let p = if upper {
                d2.norm_cdf() - skew
            } else {
                (-d2).norm_cdf() + skew
            };
            p.clamp(0., 1.)
        })
    }

    /// Heston marginal by COS integration and Brent inversion. The
    /// empirical frequency test uses 256 to 262,144 modes, falling
    /// back to direct Fourier integration for slow transform decay.
    /// The frequency test gives no certified truncation bound.
    pub fn from_heston(
        maturity: f64,
        spot: f64,
        rate: f64,
        div: f64,
        params: HestonParams<f64>,
    ) -> Self {
        let forward = spot * ((rate - div) * maturity).exp();
        assert!(
            maturity.is_finite()
                && maturity > 0.
                && forward.is_finite()
                && forward > 0.
                && params.is_valid()
        );
        if let Some(variance) = params.gaussian_total_variance(maturity) {
            if variance == 0. {
                return Self::from_inv_cdf_fn(
                    maturity,
                    forward,
                    move |k| f64::from(k >= forward),
                    move |_| forward,
                );
            }
            return Self::from_black_vol(maturity, spot, rate, div, (variance / maturity).sqrt());
        }
        use std::f64::consts::PI;
        let atm_std = (params.v0.max(params.theta) * maturity).sqrt();
        let sigma = params.sigma_v;
        if params.rho == 1. && sigma == 2. * params.kappa {
            // The integrated variance cancels from log(S_T/F).
            // What remains is (v_T - v_0 - kappa*theta*T)/sigma.
            let cir = CirKernelParams::new(params.kappa, params.theta, sigma, params.v0);
            let (df, ncp) = cir.nc_chi2_params(maturity);
            let scale = cir.state_to_chi2_scale(maturity) * sigma;
            let floor = clv_strike(
                forward,
                -(params.v0 + params.kappa * params.theta * maturity) / sigma,
            );
            return Self::from_cdf(maturity, forward, atm_std, 1e-13, move |k, upper| {
                if k < floor {
                    return f64::from(upper);
                }
                nc_chi2_cdf_or_sf(
                    df,
                    ncp,
                    ql_math::scaled_math::log_ratio(k, floor) * scale,
                    upper,
                )
            });
        }
        let engine = crate::CosHestonEngine {
            l_trunc: 30.,
            ..Default::default()
        };
        let (a, b) = engine.log_return_window(&params, 0., 0., maturity);
        let width = b - a;
        let step = PI / width;
        let mut coeff = Vec::new();
        for n in (8..=18).map(|p| 1 << p) {
            let mode = crate::Complex::from_real(step * n as f64);
            let log_cf = params.ln_char_func_unit_forward(mode, maturity);
            assert!(
                log_cf.re.is_finite(),
                "unresolved Heston CLV characteristic function"
            );
            if log_cf.re < -33. {
                params.fill_certified_cos_a_coeffs(maturity, step, a, n, &mut coeff);
                for (j, v) in coeff.iter_mut().enumerate().skip(1) {
                    *v *= 2. / (PI * j as f64);
                }
                break;
            }
        }
        Self::from_cdf(maturity, forward, atm_std, 1e-13, move |k, upper| {
            if k <= 0. {
                return f64::from(upper);
            }
            let y = ql_math::scaled_math::log_ratio(k, forward);
            if y <= a {
                return f64::from(upper);
            }
            if y >= b {
                return f64::from(!upper);
            }
            if coeff.is_empty() {
                return heston_fourier_probability(&params, maturity, atm_std, y, upper);
            }
            // Clenshaw evaluation of the integrated density's sine series.
            let fraction = (y - a) / width;
            let (sn, cs) = (PI * fraction).sin_cos();
            let (mut curr, mut prev) = (0., 0.);
            for &v in coeff[1..].iter().rev() {
                (curr, prev) = (v + 2. * cs * curr - prev, curr);
            }
            if upper {
                ((b - y) / width - sn * curr).clamp(0., 1.)
            } else {
                (fraction + sn * curr).clamp(0., 1.)
            }
        })
    }

    fn from_cdf(
        maturity: f64,
        forward: f64,
        atm_std: f64,
        tail: f64,
        probability: impl Fn(f64, bool) -> f64 + Send + Sync + 'static,
    ) -> Self {
        let probability = Arc::new(probability);
        let cdf = Arc::clone(&probability);
        let inv_cdf_fn = Arc::new(move |q: f64| {
            assert!((0.0..=1.0).contains(&q), "invalid CLV probability");
            let p = q.clamp(tail, 1. - tail);
            if p == 0. {
                return 0.;
            }
            if p == 1. {
                return f64::INFINITY;
            }
            // Solve in log moneyness, using the smaller tail to avoid
            // an exactly unit CDF near an upper strike.
            let residual = |x: f64| {
                let k = clv_strike(forward, x);
                if p > 0.5 {
                    (1. - p) - probability(k, true)
                } else {
                    probability(k, false) - p
                }
            };
            let guess = atm_std * (inv_norm_cdf_f64(p) - 0.5 * atm_std);
            let mut span = (atm_std * 0.125).clamp(f64::EPSILON.sqrt(), std::f64::consts::LN_2);
            let (mut lo, mut hi) = (guess, guess);
            for _ in 0..40 {
                if residual(lo) > 0. {
                    lo -= span;
                } else if residual(hi) < 0. {
                    hi += span;
                } else {
                    break;
                }
                span *= 2.;
            }
            let x = brent_solve(residual, lo, hi, 0., 200)
                .expect("CLV marginal must bracket its quantile");
            clv_strike(forward, x)
        });
        Self {
            maturity,
            forward,
            black_std: None,
            cdf_fn: Arc::new(move |k| cdf(k, false)),
            inv_cdf_fn,
        }
    }

    // A driver CDF may round to one even though its normal score is
    // finite. Keep that score when a Black slice can use it directly.
    fn sample(&self, q: f64, score: impl FnOnce() -> f64) -> f64 {
        if let Some(std) = self.black_std {
            clv_strike(self.forward, std * (score() - 0.5 * std))
        } else {
            self.inv_cdf(q.clamp(f64::MIN_POSITIVE, 1_f64.next_down()))
        }
    }

    pub fn from_inv_cdf_fn<C, Q>(maturity: f64, forward: f64, cdf_fn: C, inv_cdf_fn: Q) -> Self
    where
        C: Fn(f64) -> f64 + Send + Sync + 'static,
        Q: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        Self {
            maturity,
            forward,
            black_std: None,
            cdf_fn: Arc::new(cdf_fn),
            inv_cdf_fn: Arc::new(inv_cdf_fn),
        }
    }

    pub fn cdf(&self, strike: f64) -> f64 {
        (self.cdf_fn)(strike)
    }

    /// Black and smile marginals map 0 to zero and 1 to positive infinity.
    /// Heston COS inversion uses a finite 1e-13 tail resolution.
    pub fn inv_cdf(&self, q: f64) -> f64 {
        (self.inv_cdf_fn)(q)
    }
}

/// Ornstein–Uhlenbeck kernel `dX_t = speed * (level - X_t) dt + sigma dW_t`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OuKernelParams {
    pub speed: f64,
    pub level: f64,
    pub sigma: f64,
    pub x0: f64,
}

impl OuKernelParams {
    pub fn new(speed: f64, sigma: f64, x0: f64, level: f64) -> Self {
        Self {
            speed,
            level,
            sigma,
            x0,
        }
    }

    pub fn expectation(&self, t: f64) -> f64 {
        let decay = -self.speed * t;
        self.x0 * decay.exp() - self.level * decay.exp_m1()
    }

    pub fn variance(&self, t: f64) -> f64 {
        self.sigma * self.sigma * t * decay_integral_ratio(2.0 * self.speed * t)
    }

    pub fn std_deviation(&self, t: f64) -> f64 {
        self.sigma.abs()
            * (t * decay_integral_ratio(2. * self.speed * t))
                .max(0.)
                .sqrt()
    }
}

/// Grzelak (2016) Normal Collocated Local Volatility mapping (`QuantLib::NormalCLVModel`).
#[derive(Clone, Debug)]
pub struct NormalClvMapping {
    pub ou: OuKernelParams,
    pub maturities: Vec<f64>,
    pub std_normal_nodes: Vec<f64>,
    pub gh_weights: Vec<f64>,
    pub sigma_scale: f64,
    /// `collocation_y[slice_idx][node_idx]`
    pub collocation_y: Vec<Vec<f64>>,
    lagrange: Option<LagrangeInterpolator<f64>>,
}

impl NormalClvMapping {
    pub fn new(
        ou: OuKernelParams,
        slices: &[ClvMarginalSlice],
        lagrange_order: usize,
        interp_kind: ClvSpatialInterp,
    ) -> Self {
        Self::with_tail_probs(ou, slices, lagrange_order, None, None, interp_kind)
    }

    pub fn with_tail_probs(
        ou: OuKernelParams,
        slices: &[ClvMarginalSlice],
        lagrange_order: usize,
        p_max: Option<f64>,
        p_min: Option<f64>,
        interp_kind: ClvSpatialInterp,
    ) -> Self {
        assert!(
            !slices.is_empty(),
            "NormalClvMapping requires at least one maturity slice"
        );
        assert!(lagrange_order >= 2, "CLV requires lagrange_order >= 2");
        for w in slices.windows(2) {
            assert!(
                w[0].maturity < w[1].maturity,
                "CLV maturity slices must be strictly increasing"
            );
        }

        let gh = ql_math::probabilist_gauss_hermite(lagrange_order)
            .expect("valid probabilist Gauss-Hermite order");
        let (std_normal_nodes, gh_weights) = (gh.nodes().to_vec(), gh.weights().to_vec());
        let sigma_scale = if let Some(pmax) = p_max {
            *std_normal_nodes.last().unwrap() / inv_norm_cdf_f64(pmax)
        } else if let Some(pmin) = p_min {
            std_normal_nodes[0] / inv_norm_cdf_f64(pmin)
        } else {
            1.0
        };

        assert!(
            sigma_scale.is_finite() && sigma_scale > 0.,
            "CLV requires finite positive tail scaling"
        );
        let mut maturities = Vec::with_capacity(slices.len());
        let mut collocation_y = Vec::with_capacity(slices.len());
        for slice in slices {
            maturities.push(slice.maturity);
            let y: Vec<f64> = std_normal_nodes
                .iter()
                .map(|&zi| {
                    let z = zi / sigma_scale;
                    slice.sample(z.norm_cdf(), || z)
                })
                .collect();
            collocation_y.push(y);
        }

        let lagrange = (interp_kind == ClvSpatialInterp::Lagrange)
            .then(|| LagrangeInterpolator::new(std_normal_nodes.clone(), collocation_y[0].clone()));
        Self {
            ou,
            maturities,
            std_normal_nodes,
            gh_weights,
            sigma_scale,
            collocation_y,
            lagrange,
        }
    }

    /// Raw OU states for the sampled market quantiles, including tail scaling.
    /// Gaussian integration still spans the full standardized driver.
    pub fn collocation_points_x(&self, t: f64) -> Vec<f64> {
        let mu = self.ou.expectation(t);
        let sd = self.ou.std_deviation(t);
        self.std_normal_nodes
            .iter()
            .map(|&z| mu + sd * (z / self.sigma_scale))
            .collect()
    }

    pub fn collocation_points_y(&self, slice_idx: usize) -> &[f64] {
        &self.collocation_y[slice_idx]
    }

    fn interpolated_y_at(&self, t: f64) -> Vec<f64> {
        if self.maturities.len() == 1 {
            return self.collocation_y[0].clone();
        }
        let (idx, w) = maturity_bracket(&self.maturities, t);
        (0..self.std_normal_nodes.len())
            .map(|j| self.collocation_y[idx][j] * (1.0 - w) + self.collocation_y[idx + 1][j] * w)
            .collect()
    }

    fn standardized_map(&self, t: f64) -> impl Fn(f64) -> f64 + '_ {
        let y = self.interpolated_y_at(t);
        let collocator = if let Some(mut p) = self.lagrange.clone() {
            p.y = y;
            SpatialCollocator::Lagrange(p)
        } else {
            SpatialCollocator::new(
                self.std_normal_nodes.clone(),
                y,
                ClvSpatialInterp::MonotoneCubic,
            )
        };
        move |z| collocator.eval(self.sigma_scale * z)
    }

    /// Evaluate `S(t) = g(t, X_t)` for OU kernel value `x = X_t`.
    pub fn map(&self, t: f64, x: f64) -> f64 {
        let sd = self.ou.std_deviation(t);
        let z = if sd == 0. {
            0.
        } else {
            (x - self.ou.expectation(t)) / sd
        };
        self.standardized_map(t)(z)
    }

    /// Price a European call or put by Gaussian quadrature, splitting at the exercise boundary.
    pub fn price_european(&self, t: f64, strike: f64, discount_factor: f64, is_call: bool) -> f64 {
        // Work in standard deviations directly. Adding σ z to a large OU level
        // and subtracting the level again can erase every quadrature node.
        let map = self.standardized_map(t);
        if self.ou.std_deviation(t) == 0. {
            let gap = map(0.) - strike;
            return discount_factor * (if is_call { gap } else { -gap }).max(0.);
        }
        let order = self.lagrange.as_ref().map_or(0, |p| p.x.len());
        clv_price_european_quad(
            -8.5,
            8.5,
            16,
            order,
            strike,
            discount_factor,
            is_call,
            map,
            |z| z.norm_pdf(),
        )
    }
}

/// Returns `(idx, w)` bracketing `t` in strictly increasing `maturities` (`len >= 2`),
/// with `idx in 0..len - 1` and `w = (t - t_idx) / (t_{idx+1} - t_idx)`.
fn maturity_bracket(maturities: &[f64], t: f64) -> (usize, f64) {
    let m = maturities.len();
    let idx = if t <= maturities[0] {
        0
    } else if t >= maturities[m - 1] {
        m - 2
    } else {
        maturities
            .partition_point(|&tk| tk <= t)
            .saturating_sub(1)
            .min(m - 2)
    };
    let t0 = maturities[idx];
    let t1 = maturities[idx + 1];
    (idx, (t - t0) / (t1 - t0))
}

// Each derivative's roots bracket those of the next lower derivative.
// Split the original polynomial at extrema so a narrow exercise interval
// is found even when the payoffs at both panel endpoints are zero.
fn clv_extrema(lo: f64, hi: f64, n: usize, map: &impl Fn(f64) -> f64) -> Vec<f64> {
    use ql_math::{ChebyshevInterpolator as Poly, ChebyshevPointsKind::FirstKind};
    if n <= 2 {
        return Vec::new();
    }
    let x = |u: f64| lo + (hi - lo) * (0.5 * (u + 1.));
    let mut polys = vec![Poly::from_function(n, |u| map(x(u)), FirstKind).expect("finite CLV map")];
    for k in (2..n).rev() {
        let p = polys.last().unwrap();
        let mut d =
            Poly::from_function(k, |u| p.derivative(u), FirstKind).expect("finite CLV slope");
        let scale = d.y.iter().copied().map(f64::abs).fold(0., f64::max);
        if scale == 0. {
            break;
        }
        for y in &mut d.y {
            *y /= scale;
        }
        polys.push(d);
    }
    let mut cuts = vec![-1., 1.];
    for d in polys[1..].iter().rev() {
        let mut next = vec![-1.];
        let slope = |u: f64| d.eval(u);
        for pair in cuts.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let (fa, fb) = (slope(a), slope(b));
            if fa == 0. && a > -1. {
                next.push(a);
            } else if fa != 0. && fb != 0. && fa.is_sign_positive() != fb.is_sign_positive() {
                let root = brent_solve(slope, a, b, 1e-14, 100).expect("bracketed CLV extremum");
                if root > -1. && root < 1. {
                    next.push(root);
                }
            }
        }
        next.push(1.);
        cuts = next;
    }
    cuts[1..cuts.len() - 1].iter().copied().map(x).collect()
}

#[allow(clippy::too_many_arguments)]
fn clv_price_european_quad(
    lo: f64,
    hi: f64,
    panels: usize,
    order: usize,
    strike: f64,
    discount_factor: f64,
    is_call: bool,
    map_spot: impl Fn(f64) -> f64,
    density: impl Fn(f64) -> f64,
) -> f64 {
    let rule = gauss_legendre(if panels == 1 { 96 } else { 16 });
    let gap = |x| map_spot(x) - strike;
    let mut expected = 0.;
    let mut a = lo;
    let mut ga = gap(a);
    let mut cuts = clv_extrema(lo, hi, order, &map_spot);
    cuts.extend((1..=panels).map(|i| lo + (hi - lo) * (i as f64 / panels as f64)));
    cuts.sort_unstable_by(f64::total_cmp);
    for b in cuts {
        let gb = gap(b);
        let split = if ga != 0. && gb != 0. && ga.is_sign_positive() != gb.is_sign_positive() {
            brent_solve(gap, a, b, 0., 200).expect("bracketed CLV exercise boundary")
        } else {
            b
        };
        for (left, right) in [(a, split), (split, b)] {
            if left >= right {
                continue;
            }
            let mid = 0.5 * (left + right);
            let half = 0.5 * (right - left);
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let x = mid + half * node;
                let diff = gap(x);
                let payoff = if is_call { diff } else { -diff };
                if payoff > 0. {
                    expected += payoff * density(x) * half * weight;
                }
            }
        }
        (a, ga) = (b, gb);
    }
    discount_factor * expected
}

/// Square-root (CIR) kernel `dY_t = kappa * (theta - Y_t) dt + sigma \sqrt{Y_t} dW_t`
/// for `SquareRootClvMapping`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirKernelParams {
    pub kappa: f64,
    pub theta: f64,
    pub sigma: f64,
    pub x0: f64,
}

impl CirKernelParams {
    pub fn new(kappa: f64, theta: f64, sigma: f64, x0: f64) -> Self {
        Self {
            kappa,
            theta,
            sigma,
            x0,
        }
    }

    /// Degrees of freedom and non-centrality `(df, ncp)` of the normalized variable
    /// `X(t) = \frac{4 \kappa}{\sigma^2 (1 - e^{-\kappa t})} Y(t)` (`QuantLib::SquareRootCLVModel`).
    pub fn nc_chi2_params(&self, t: f64) -> (f64, f64) {
        let sig2 = self.sigma * self.sigma;
        let df = 4.0 * self.theta * self.kappa / sig2;
        let exp_kt = (-self.kappa * t).exp();
        let ncp = self.state_to_chi2_scale(t) * exp_kt * self.x0;
        (df, ncp)
    }

    /// Factor `c(t) = \frac{4 \kappa}{\sigma^2 (1 - e^{-\kappa t})}` mapping raw CIR state `Y_t` to `X_t`.
    pub fn state_to_chi2_scale(&self, t: f64) -> f64 {
        let sig2 = self.sigma * self.sigma;
        4. / (sig2 * t * decay_integral_ratio(self.kappa * t))
    }
}

/// Gaussian quadrature nodes for a noncentral chi-square distribution.
/// Conditional on K ~ Poisson(ncp/2), X/2 is Gamma(df/2 + K, 1).
/// Each conditional moment of degree j is a polynomial in K of degree j.
/// Thus the n by n Charlier–Laguerre rule integrates through degree 2n−1.
/// Stieltjes compression to n nodes avoids an ill-conditioned moment matrix.
fn gauss_nc_chi2_nodes(n: usize, df: f64, ncp: f64) -> Result<Vec<f64>, ql_math::MathError> {
    use ql_math::{MathError, golub_welsch_tridiagonal as rule};
    if n == 0 || !df.is_finite() || df <= 0. || !ncp.is_finite() || ncp < 0. {
        return Err(MathError::NotBracketed);
    }
    let size = n
        .checked_mul(if ncp == 0. { 1 } else { n })
        .ok_or(MathError::MaxIterations)?;
    let buffer = || {
        let mut v = Vec::<f64>::new();
        v.try_reserve_exact(size)
            .map_err(|_| MathError::MaxIterations)?;
        Ok::<_, MathError>(v)
    };
    let mut x = buffer()?;
    let mut p = buffer()?;
    let mut prev = buffer()?;
    let (a, mu) = (0.5 * df, 0.5 * ncp);
    let scale = (a + ncp).sqrt();
    let (shifts, weights) = if mu == 0. {
        (vec![0.], vec![1.])
    } else {
        // Center the Poisson Jacobi matrix before diagonalization.
        rule(
            (0..n).map(|i| i as f64).collect(),
            (1..n).map(|i| mu.sqrt() * (i as f64).sqrt()).collect(),
        )?
    };
    for (shift, weight) in shifts.into_iter().zip(weights) {
        let shape = a + (mu + shift).max(0.);
        let (nodes, first) = rule(
            (0..n).map(|j| (shift + 2. * j as f64) / scale).collect(),
            (1..n)
                .map(|j| (j as f64).sqrt() * (shape + (j - 1) as f64).sqrt() / scale)
                .collect(),
        )?;
        x.extend(nodes);
        p.extend(first.into_iter().map(|z| z * weight));
    }
    prev.resize(x.len(), 0.);
    let mut diag = Vec::with_capacity(n);
    let mut off = Vec::with_capacity(n - 1);
    let mut beta = 0.;
    for i in 0..n {
        let mean = x.iter().zip(&p).map(|(x, w)| x * w * w).sum::<f64>();
        diag.push(mean);
        if i + 1 < n {
            for j in 0..x.len() {
                prev[j] = (x[j] - mean) * p[j] - beta * prev[j];
            }
            beta = prev.iter().map(|z| z * z).sum::<f64>().sqrt();
            if !beta.is_finite() || beta == 0. {
                return Err(MathError::Singular);
            }
            off.push(beta);
            for z in &mut prev {
                *z /= beta;
            }
            std::mem::swap(&mut p, &mut prev);
        }
    }
    let mut nodes = rule(diag, off)?.0;
    for z in &mut nodes {
        *z = scale.mul_add(*z, a + mu) * 2.;
    }
    if nodes[0] <= 0.
        || nodes.iter().any(|x| !x.is_finite())
        || nodes.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(MathError::Singular);
    }
    Ok(nodes)
}

/// Grzelak (2016) Square-Root (CIR) Collocated Local Volatility mapping
/// (`QuantLib::SquareRootCLVModel`).
#[derive(Clone, Debug)]
pub struct SquareRootClvMapping {
    pub cir: CirKernelParams,
    pub maturities: Vec<f64>,
    pub collocation_x: Vec<Vec<f64>>,
    pub collocation_y: Vec<Vec<f64>>,
    collocators: Vec<SpatialCollocator>,
}

impl SquareRootClvMapping {
    pub fn new(
        cir: CirKernelParams,
        slices: &[ClvMarginalSlice],
        lagrange_order: usize,
        p_max: Option<f64>,
        p_min: Option<f64>,
        interp_kind: ClvSpatialInterp,
    ) -> Self {
        assert!(
            !slices.is_empty(),
            "SquareRootClvMapping requires at least one maturity slice"
        );
        assert!(lagrange_order >= 2, "CLV requires lagrange_order >= 2");
        for w in slices.windows(2) {
            assert!(
                w[0].maturity < w[1].maturity,
                "CLV maturity slices must be strictly increasing"
            );
        }

        let mut maturities = Vec::with_capacity(slices.len());
        let mut collocation_x = Vec::with_capacity(slices.len());
        let mut collocation_y = Vec::with_capacity(slices.len());
        let mut collocators = Vec::with_capacity(slices.len());

        for slice in slices {
            let t = slice.maturity;
            let (df, ncp) = cir.nc_chi2_params(t);
            let mut x = gauss_nc_chi2_nodes(lagrange_order, df, ncp)
                .expect("positive finite CIR parameters and resolved collocation nodes");
            let x_front = x[0];
            let x_back = *x.last().unwrap();

            let x_min = x_front.max(p_min.map_or(0.0, |pm| nc_chi2_inv_cdf_f64(df, ncp, pm)));
            let x_max = x_back.min(p_max.map_or(f64::MAX, |pm| nc_chi2_inv_cdf_f64(df, ncp, pm)));
            if (x_back - x_front).abs() > 1e-14 && x_max > x_min {
                let a = (x_max - x_min) / (x_back - x_front);
                for xi in &mut x {
                    *xi = x_min + a * (*xi - x_front);
                }
            }

            let y: Vec<f64> = x
                .iter()
                .map(|&xi| {
                    let p = nc_chi2_cdf(df, ncp, xi);
                    slice.sample(p, || {
                        if p > 0.5 {
                            -inv_norm_cdf_f64(nc_chi2_sf(df, ncp, xi).max(f64::MIN_POSITIVE))
                        } else {
                            inv_norm_cdf_f64(p.max(f64::MIN_POSITIVE))
                        }
                    })
                })
                .collect();
            let colloc = SpatialCollocator::new(x.clone(), y.clone(), interp_kind);

            maturities.push(t);
            collocation_x.push(x);
            collocation_y.push(y);
            collocators.push(colloc);
        }

        Self {
            cir,
            maturities,
            collocation_x,
            collocation_y,
            collocators,
        }
    }

    pub fn collocation_points_x(&self, slice_idx: usize) -> &[f64] {
        &self.collocation_x[slice_idx]
    }

    pub fn collocation_points_y(&self, slice_idx: usize) -> &[f64] {
        &self.collocation_y[slice_idx]
    }

    /// Evaluate `S(t) = g(t, X_t)` for normalized `\chi'^2` kernel variable `x_chi2`
    /// (matching `QuantLib::SquareRootCLVModel::g()(t, x)`).
    pub fn map(&self, t: f64, x_chi2: f64) -> f64 {
        let m = self.maturities.len();
        if m == 1 || t <= self.maturities[0] {
            return self.collocators[0].eval(x_chi2);
        }
        if t >= self.maturities[m - 1] {
            return self.collocators[m - 1].eval(x_chi2);
        }
        let (idx, w) = maturity_bracket(&self.maturities, t);
        if (t - self.maturities[idx]).abs() <= 1e-14 {
            return self.collocators[idx].eval(x_chi2);
        }
        if (t - self.maturities[idx + 1]).abs() <= 1e-14 {
            return self.collocators[idx + 1].eval(x_chi2);
        }
        let y0 = self.collocators[idx].eval(x_chi2);
        let y1 = self.collocators[idx + 1].eval(x_chi2);
        y0 + (y1 - y0) * w
    }

    /// Evaluate `S(t)` directly from unnormalized CIR state `Y_t`.
    pub fn map_cir_state(&self, t: f64, y_cir: f64) -> f64 {
        self.map(t, self.cir.state_to_chi2_scale(t) * y_cir)
    }

    /// Price a European Call or Put at time `t` by integrating over the `\chi'^2(df, ncp)`
    /// density across the collocation support `[x_min, x_max]` (matching
    /// `testSquareRootCLVVanillaPricing` in QuantLib).
    pub fn price_european(&self, t: f64, strike: f64, discount_factor: f64, is_call: bool) -> f64 {
        let (df, ncp) = self.cir.nc_chi2_params(t);
        let m = self.maturities.len();
        let (lo, hi) = if m == 1 || t <= self.maturities[0] {
            (
                self.collocation_x[0][0],
                *self.collocation_x[0].last().unwrap(),
            )
        } else if t >= self.maturities[m - 1] {
            (
                self.collocation_x[m - 1][0],
                *self.collocation_x[m - 1].last().unwrap(),
            )
        } else {
            let (idx, w) = maturity_bracket(&self.maturities, t);
            let lo0 = self.collocation_x[idx][0];
            let lo1 = self.collocation_x[idx + 1][0];
            let hi0 = *self.collocation_x[idx].last().unwrap();
            let hi1 = *self.collocation_x[idx + 1].last().unwrap();
            (lo0 + w * (lo1 - lo0), hi0 + w * (hi1 - hi0))
        };
        let order = match &self.collocators[0] {
            SpatialCollocator::Lagrange(p) => p.x.len(),
            SpatialCollocator::MonotoneSpline(_) => 0,
        };
        clv_price_european_quad(
            lo,
            hi,
            1,
            order,
            strike,
            discount_factor,
            is_call,
            |xi| self.map(t, xi),
            |xi| crate::vix::cir_half_nc_chi2_density(df * 0.5, ncp * 0.5, xi * 0.5) * 0.5,
        )
    }
}
