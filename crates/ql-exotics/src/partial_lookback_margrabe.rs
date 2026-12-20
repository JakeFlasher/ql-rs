//! Analytical engines for Heynen--Kat continuous partial-time lookback options
//! and American Margrabe exchange options (Bjerksund--Stensland single-boundary
//! and Andersen--Lake coupled double-boundary `QD-FP` / `QD+` for $q_2 < q_1 < 0$):
//!
//! - `price_continuous_partial_fixed_lookback` (`AnalyticContinuousPartialFixedLookbackEngine`)
//! - `price_continuous_partial_floating_lookback` (`AnalyticContinuousPartialFloatingLookbackEngine`)
//! - `price_american_margrabe` (`AnalyticAmericanMargrabeEngine`)
//! - `price_american_margrabe_double_boundary_report`

use crate::digital_american::{
    exp_power_times_norm_cdf, exp_power_times_norm_cdf_diff, log_norm_cdf_real,
};
use crate::lookback::{price_fixed_lookback_continuous, price_floating_lookback_continuous};
use crate::qd_american::{
    QdAmericanError, QdAmericanResult, QdAmericanSpec, QdExerciseBoundary, QdFpEquation,
    QdFpScheme, QdPlusConfig, price_qd_fp_american, price_qd_plus_american,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope, ift_lift_1d};
use ql_instruments::{BjerksundStensland2002Engine, OptionType};
use ql_math::{bivariate_normal_cdf, bivariate_normal_cdf_from_factors, gauss_kronrod_integrate};
use ql_vol::black_scholes_price;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PartialLookbackMargrabeError {
    #[error("invalid exotic option input: {0}")]
    InvalidInput(&'static str),
    /// Legacy compatibility variant; coupled double-boundary American exchange regimes
    /// (`q2 < q1 < 0`) are solved via Andersen--Lake coupled `QD-FP` / `QD+`.
    #[error(
        "legacy compatibility variant: double-boundary American exchange regimes (q2 < q1 < 0) are solved via coupled QD-FP / QD+"
    )]
    UnsupportedDoubleBoundary,
    #[error("American exchange numerical failure: {0}")]
    NumericalFailure(&'static str),
}

// ============================================================================
// Removable-singularity Taylor jet helpers at zero carry (x = 2*(r-q)/sigma^2 -> 0)
// ============================================================================

const ZERO_CARRY_TAYLOR_CUTOFF: f64 = 2.5e-2;
const ZERO_CARRY_TAYLOR_TERMS: usize = 7; // q_0 + q_1 x + ... + q_6 x^6
const ZERO_CARRY_JET_LEN: usize = ZERO_CARRY_TAYLOR_TERMS + 1;

#[inline]
fn use_zero_carry_taylor(x_abs: f64, exp_rate_max: f64) -> bool {
    x_abs < ZERO_CARRY_TAYLOR_CUTOFF && x_abs * exp_rate_max.max(1.0) < 0.15
}

/// Cauchy product of two truncated Taylor series $\sum_{k=0}^{N-1} a_k \xi^k$.
#[inline]
fn mul_jet<T: Real, const N: usize>(a: &[T; N], b: &[T; N]) -> [T; N] {
    let mut out = [T::zero(); N];
    for k in 0..N {
        let mut sum = T::zero();
        for j in 0..=k {
            sum += a[j] * b[k - j];
        }
        out[k] = sum;
    }
    out
}

/// Taylor coefficients $p_k = \frac{1}{k!} \frac{d^k}{d\xi^k}\phi(x_0 + c\xi)\big|_{\xi=0}$
/// via the exact Hermite ODE recurrence $k p_k = -c x_0 p_{k-1} - c^2 p_{k-2}$.
#[inline]
fn norm_pdf_jet<T: Real, const N: usize>(x0: T, c: T) -> [T; N] {
    let mut p = [T::zero(); N];
    if N == 0 || x0.val().abs() >= 40.0 {
        return p;
    }
    let p0 = x0.norm_pdf();
    if p0.val() == 0.0 && !p0.has_nonzero_derivative_lanes() {
        return p;
    }
    p[0] = p0;
    if N == 1 {
        return p;
    }
    let neg_c_x0 = -(c * x0);
    let neg_c2 = -(c * c);
    p[1] = neg_c_x0 * p[0];
    for k in 2..N {
        p[k] = (neg_c_x0 * p[k - 1] + neg_c2 * p[k - 2]) / (k as f64);
    }
    p
}

/// Taylor coefficients $F_k = \frac{1}{k!} \frac{d^k}{d\xi^k}\Phi(x_0 + c\xi)\big|_{\xi=0}$
/// via termwise integration of $F'(\xi) = c\,\phi(x_0 + c\xi)$.
#[inline]
fn norm_cdf_jet<T: Real, const N: usize>(x0: T, c: T) -> [T; N] {
    let mut f = [T::zero(); N];
    if N == 0 {
        return f;
    }
    if x0.val() >= 40.0 {
        f[0] = T::one();
        return f;
    }
    if x0.val() <= -40.0 {
        return f;
    }
    f[0] = x0.norm_cdf();
    if N == 1 {
        return f;
    }
    let p = norm_pdf_jet::<T, N>(x0, c);
    for k in 1..N {
        f[k] = c * p[k - 1] / (k as f64);
    }
    f
}

#[inline]
fn norm_log_pdf(x: f64) -> f64 {
    -0.5 * x * x - 0.5 * std::f64::consts::TAU.ln()
}

#[inline]
fn norm_log_cdf_tail_series(x: f64) -> f64 {
    let v = 1.0 / (x * x);
    let (mut series, mut term) = (1.0, 1.0);
    for n in 1..=16 {
        term *= -f64::from(2 * n - 1) * v;
        series += term;
        if term.abs() < f64::EPSILON * 0.25 {
            break;
        }
    }
    series
}

/// Returns `(ln Phi(x), phi(x) / Phi(x))` without underflow in the far lower tail.
#[inline]
fn norm_log_cdf_and_hazard(x: f64) -> (f64, f64) {
    if x == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    if x == f64::INFINITY {
        return (0.0, 0.0);
    }
    if x < -16.0 {
        let series = norm_log_cdf_tail_series(x);
        (norm_log_pdf(x) - (-x).ln() + series.ln(), -x / series)
    } else {
        let c = x.norm_cdf();
        let log_c = if x > 0.0 {
            (-(-x).norm_cdf()).ln_1p()
        } else {
            c.ln()
        };
        (log_c, x.norm_pdf() / c)
    }
}

/// Evaluates `ln Phi(v + dv) - ln Phi(v)` without cancelling `-0.5 * v^2` in the far lower tail.
#[inline]
fn norm_log_cdf_diff(v: f64, dv: f64, lv: f64, sv: f64) -> f64 {
    let vu = v + dv;
    if v < -16.0 && vu < -16.0 {
        let svu = norm_log_cdf_tail_series(vu);
        -dv * (v + 0.5 * dv) - (dv / v).ln_1p() + (svu / sv).ln()
    } else {
        norm_log_cdf_and_hazard(vu).0 - lv
    }
}

/// Evaluates `(b - r * a) / s` using the exact complement `s = sqrt(1 - r^2)` so near-unit `|r|`
/// never suffers `1 - |r|` cancellation.
#[inline]
fn bvn_contrast(a: f64, b: f64, r: f64, s: f64) -> f64 {
    let proj = if r >= 0.0 { a } else { -a };
    let diff = b - proj;
    if r.abs() > 0.5 && diff.abs() < 0.25 * a.abs().max(b.abs()) {
        (diff / s) + proj * (s / (1.0 + r.abs()))
    } else {
        (-r).mul_add(a, b) / s
    }
}

/// Same identity in `T: Real` when `rho^2 + complement^2 == 1`.
#[inline]
fn bvn_contrast_real<T: Real>(a: T, b: T, rho: T, complement: T) -> T {
    if rho.val().abs() > 0.5 {
        let sgn = if rho.val() >= 0.0 {
            T::one()
        } else {
            -T::one()
        };
        let proj = sgn * a;
        let diff = b - proj;
        if diff.val().abs() < 0.25 * a.val().abs().max(b.val().abs()) {
            return diff / complement + proj * (complement / (T::one() + sgn * rho));
        }
    }
    (b - rho * a) / complement
}

/// Evaluates `exp(log_power) * (Phi(hi) - Phi(lo))` for `lo <= hi` without overflow or cancellation.
fn exp_power_times_norm_interval(log_power: f64, lo: f64, hi: f64) -> f64 {
    let width = hi - lo;
    if width <= 0.0 {
        return 0.0;
    }
    if width * (1.0 + lo.abs().max(hi.abs())) < 0.125 {
        let mid = lo + 0.5 * width;
        let mut v = 0.0;
        for (x, w) in [
            (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
            (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
        ] {
            let d = 0.5 * width * x;
            v += w * (-0.5 * d * d).exp() * (mid * d).cosh();
        }
        let log_val = log_power + width.ln() + norm_log_pdf(mid) + v.ln();
        return if log_val < -748.0 { 0.0 } else { log_val.exp() };
    }
    if hi <= 0.0 {
        let l_hi = norm_log_cdf_and_hazard(hi).0;
        if log_power + l_hi < -748.0 {
            return 0.0;
        }
        let l_lo = norm_log_cdf_and_hazard(lo).0;
        let factor = -((l_lo - l_hi).exp_m1());
        let log_val = log_power + l_hi + factor.ln();
        return if log_val < -748.0 { 0.0 } else { log_val.exp() };
    }
    if lo >= 0.0 {
        return exp_power_times_norm_interval(log_power, -hi, -lo);
    }
    let prob = hi.norm_cdf() - lo.norm_cdf();
    let log_val = log_power + prob.ln();
    if log_val < -748.0 { 0.0 } else { log_val.exp() }
}

/// Evaluates `exp(log_power) * int_{-inf}^a phi(x) Phi((b - r x)/s) dx` with `v = (b - r a)/s`
/// and `a <= 0`, folding `log_power` directly into the leading log-density so no intermediate
/// exponential overflows or underflows.
fn bvn_endpoint_scaled(log_power: f64, a: f64, r: f64, s: f64, v: f64) -> f64 {
    let (lv, m) = norm_log_cdf_and_hazard(v);
    let sv = if v < -16.0 {
        norm_log_cdf_tail_series(v)
    } else {
        1.0
    };
    let den = (-r).mul_add(m, -a * s).max(s);
    let width = s / den;
    let lead = log_power + norm_log_pdf(a) + lv + width.ln();
    if !lead.is_finite() {
        return if lead.is_sign_negative() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if lead < -748.0 {
        return 0.0;
    }
    let slope_v = r / den;
    let integrand = |u: f64| {
        let dx = u * width;
        let d_log_cdf = norm_log_cdf_diff(v, slope_v * u, lv, sv);
        ((a - 0.5 * dx) * dx + d_log_cdf).exp()
    };
    let mut total = 0.0;
    for (lo, hi) in [(0.0, 1.0), (1.0, 8.0), (8.0, 48.0)] {
        let Ok(val) = gauss_kronrod_integrate(integrand, lo, hi, 4e-14, 4000) else {
            return f64::NAN;
        };
        total += val;
    }
    if total <= 0.0 {
        return 0.0;
    }
    let log_res = lead + total.ln();
    if log_res < -748.0 { 0.0 } else { log_res.exp() }
}

/// Primal evaluation of `exp(log_power) * Phi_2(a, b; r)` using the exact complement
/// `s = sqrt(1 - r^2)` directly without recomputing `sqrt(1 - r^2)` from rounded `r`.
fn bvn_primal_scaled(log_power: f64, mut a: f64, mut b: f64, r: f64, s: f64) -> f64 {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    let (la, _) = norm_log_cdf_and_hazard(a);
    if log_power + la < -748.0 {
        return 0.0;
    }
    if r == 0.0 {
        let (lb, _) = norm_log_cdf_and_hazard(b);
        let total = log_power + la + lb;
        return if total < -748.0 { 0.0 } else { total.exp() };
    }
    if a == 0.0 && b == 0.0 {
        let log_res = log_power + (s.atan2(-r) / std::f64::consts::TAU).ln();
        return if log_res < -748.0 { 0.0 } else { log_res.exp() };
    }
    let z = bvn_contrast(a, b, r, s);
    let w = bvn_contrast(b, a, r, s);
    let reflected = a > -b;
    if r < 0.0 {
        if reflected {
            let base = exp_power_times_norm_interval(log_power, -b, a);
            let tail = bvn_endpoint_scaled(log_power, -b, r, s, -w);
            base + tail
        } else {
            bvn_endpoint_scaled(log_power, a, r, s, z)
        }
    } else if z >= 9.0 {
        (log_power + la).exp()
    } else if z >= -1.0 {
        let lead_a = (log_power + la).exp();
        let sub = if reflected {
            bvn_endpoint_scaled(log_power, -b, -r, s, w)
        } else {
            bvn_endpoint_scaled(log_power, a, -r, s, -z)
        };
        (lead_a - sub).max(0.0)
    } else {
        bvn_endpoint_scaled(log_power, a, r, s, z)
    }
}

#[inline]
fn bvn_scaled_coeff(log: f64, factor: f64) -> ScaledJetCoeff {
    if log < -4096.0 || factor == 0.0 {
        return ScaledJetCoeff::ZERO;
    }
    ScaledJetCoeff::from_log_product(factor, log)
}

/// Evaluates `Phi_2(a, b; rho)` using the exact complement `complement = sqrt(1 - rho^2)` for
/// both primal and analytical 1st/2nd AD jets so near-endpoint correlations (`complement << 1`)
/// never suffer `1 - rho^2` cancellation.
fn bivariate_normal_cdf_with_complement<T: Real>(a: T, b: T, rho: T, complement: T) -> T {
    let (x, y, r, s) = (a.val(), b.val(), rho.val(), complement.val());
    if !x.is_finite() || !y.is_finite() || !r.is_finite() || !s.is_finite() || s <= 0.0 {
        return bivariate_normal_cdf(a, b, rho);
    }
    let primal = if x == 0.0 && y == 0.0 {
        s.atan2(-r) / std::f64::consts::TAU
    } else if s < 0.4 || x.min(y) <= -4.0 || x.max(y) > 39.0 {
        bvn_primal_scaled(0.0, x, y, r, s)
    } else {
        bivariate_normal_cdf_from_factors(x, y, r, s)
    };
    if ![a, b, rho].iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(primal);
    }
    let u = bvn_contrast(x, y, r, s);
    let v = bvn_contrast(y, x, r, s);
    let (lu, mu) = norm_log_cdf_and_hazard(u);
    let (lv, mv) = norm_log_cdf_and_hazard(v);
    let var = s * s;
    let logs = [
        norm_log_pdf(x) + lu,
        norm_log_pdf(y) + lv,
        norm_log_pdf(x) + norm_log_pdf(u) - s.ln(),
    ];
    if r.abs() > 0.5 {
        let sgn = if r >= 0.0 { 1.0 } else { -1.0 };
        let delta = if r >= 0.0 { b - a } else { b + a };
        let s_over_1pr = sgn * s / (1.0 + r.abs());
        let cross_rho = -(x + sgn * y) / (2.0 * (1.0 + r.abs()));
        return T::lift_jet2_fn(
            &[a, b, delta, rho],
            primal,
            |i| match i {
                0 => bvn_scaled_coeff(logs[0], 1.0),
                1 => bvn_scaled_coeff(logs[1], 1.0),
                2 => ScaledJetCoeff::ZERO,
                _ => bvn_scaled_coeff(logs[2], 1.0),
            },
            |i, j| {
                let (lo, hi) = (i.min(j), i.max(j));
                match (lo, hi) {
                    (0, 0) => {
                        if logs[0] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[0], s_over_1pr.mul_add(mu, -x))
                        }
                    }
                    (1, 1) => {
                        if logs[1] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[1], s_over_1pr.mul_add(mv, -y))
                        }
                    }
                    (2, 2) => bvn_scaled_coeff(logs[2], -sgn),
                    (0, 3) => bvn_scaled_coeff(logs[2], cross_rho),
                    (1, 3) => bvn_scaled_coeff(logs[2], sgn * cross_rho),
                    (2, 3) => {
                        if logs[2] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[2], (sgn * v - u) / (2.0 * s))
                        }
                    }
                    (3, 3) => {
                        if logs[2] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[2], u.mul_add(v, r) / var)
                        }
                    }
                    _ => ScaledJetCoeff::ZERO,
                }
            },
        );
    }
    T::lift_jet2_fn(
        &[a, b, rho],
        primal,
        |i| bvn_scaled_coeff(logs[i], 1.0),
        |i, j| {
            let (lo, hi) = (i.min(j), i.max(j));
            let log = match (lo, hi) {
                (0, 0) => logs[0],
                (1, 1) => logs[1],
                _ => logs[2],
            };
            if log < -4096.0 {
                return ScaledJetCoeff::ZERO;
            }
            let factor = match (lo, hi) {
                (0, 0) => (-r / s).mul_add(mu, -x),
                (1, 1) => (-r / s).mul_add(mv, -y),
                (0, 1) => 1.0,
                (0, 2) => -v / s,
                (1, 2) => -u / s,
                _ => u.mul_add(v, r) / var,
            };
            bvn_scaled_coeff(log, factor)
        },
    )
}

/// Evaluates `exp(log_power) * Phi_2(a, b; rho)` in `T: Real` using exact `complement = sqrt(1 - rho^2)`
/// without intermediate `exp(log_power)` overflow or `inf * 0 = NaN` in primal or AD lanes.
fn exp_power_times_bvn_cdf<T: Real>(log_power: T, a: T, b: T, rho: T, complement: T) -> T {
    let (lp, x, y, r, s) = (
        log_power.val(),
        a.val(),
        b.val(),
        rho.val(),
        complement.val(),
    );
    if !lp.is_finite()
        || !x.is_finite()
        || !y.is_finite()
        || !r.is_finite()
        || !s.is_finite()
        || r.abs() > 1.0
        || s < 0.0
    {
        return T::from_f64(f64::NAN);
    }
    if s == 0.0 {
        if r >= 0.0 {
            return exp_power_times_norm_cdf(log_power, a.min_val(b));
        }
        return if (a + b).val() <= 0.0 {
            T::zero()
        } else {
            exp_power_times_norm_cdf_diff(log_power, a, -b)
        };
    }
    let primal = if lp.abs() >= 200.0 || x.min(y) <= -25.0 || s < 0.4 {
        bvn_primal_scaled(lp, x, y, r, s)
    } else {
        lp.exp() * bivariate_normal_cdf_from_factors(x, y, r, s)
    };
    if ![log_power, a, b, rho]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
    {
        return T::from_f64(primal);
    }
    let u = bvn_contrast(x, y, r, s);
    let v = bvn_contrast(y, x, r, s);
    let (lu, mu) = norm_log_cdf_and_hazard(u);
    let (lv, mv) = norm_log_cdf_and_hazard(v);
    let var = s * s;
    let logs = [
        lp + norm_log_pdf(x) + lu,
        lp + norm_log_pdf(y) + lv,
        lp + norm_log_pdf(x) + norm_log_pdf(u) - s.ln(),
    ];
    let primal_coeff = ScaledJetCoeff::from_f64(primal);
    if r.abs() > 0.5 {
        let sgn = if r >= 0.0 { 1.0 } else { -1.0 };
        let delta = if r >= 0.0 { b - a } else { b + a };
        let s_over_1pr = sgn * s / (1.0 + r.abs());
        let cross_rho = -(x + sgn * y) / (2.0 * (1.0 + r.abs()));
        return T::lift_jet2_fn(
            &[log_power, a, b, delta, rho],
            primal,
            |i| match i {
                0 => primal_coeff,
                1 => bvn_scaled_coeff(logs[0], 1.0),
                2 => bvn_scaled_coeff(logs[1], 1.0),
                3 => ScaledJetCoeff::ZERO,
                _ => bvn_scaled_coeff(logs[2], 1.0),
            },
            |i, j| {
                let (lo, hi) = (i.min(j), i.max(j));
                match (lo, hi) {
                    (0, 0) => primal_coeff,
                    (0, 1) => bvn_scaled_coeff(logs[0], 1.0),
                    (0, 2) => bvn_scaled_coeff(logs[1], 1.0),
                    (0, 4) => bvn_scaled_coeff(logs[2], 1.0),
                    (1, 1) => {
                        if logs[0] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[0], s_over_1pr.mul_add(mu, -x))
                        }
                    }
                    (2, 2) => {
                        if logs[1] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[1], s_over_1pr.mul_add(mv, -y))
                        }
                    }
                    (3, 3) => bvn_scaled_coeff(logs[2], -sgn),
                    (1, 4) => bvn_scaled_coeff(logs[2], cross_rho),
                    (2, 4) => bvn_scaled_coeff(logs[2], sgn * cross_rho),
                    (3, 4) => {
                        if logs[2] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[2], (sgn * v - u) / (2.0 * s))
                        }
                    }
                    (4, 4) => {
                        if logs[2] < -4096.0 {
                            ScaledJetCoeff::ZERO
                        } else {
                            bvn_scaled_coeff(logs[2], u.mul_add(v, r) / var)
                        }
                    }
                    _ => ScaledJetCoeff::ZERO,
                }
            },
        );
    }
    T::lift_jet2_fn(
        &[log_power, a, b, rho],
        primal,
        |i| match i {
            0 => primal_coeff,
            1 => bvn_scaled_coeff(logs[0], 1.0),
            2 => bvn_scaled_coeff(logs[1], 1.0),
            _ => bvn_scaled_coeff(logs[2], 1.0),
        },
        |i, j| {
            let (lo, hi) = (i.min(j), i.max(j));
            match (lo, hi) {
                (0, 0) => primal_coeff,
                (0, 1) => bvn_scaled_coeff(logs[0], 1.0),
                (0, 2) => bvn_scaled_coeff(logs[1], 1.0),
                (0, 3) => bvn_scaled_coeff(logs[2], 1.0),
                (1, 1) => {
                    if logs[0] < -4096.0 {
                        ScaledJetCoeff::ZERO
                    } else {
                        bvn_scaled_coeff(logs[0], (-r / s).mul_add(mu, -x))
                    }
                }
                (2, 2) => {
                    if logs[1] < -4096.0 {
                        ScaledJetCoeff::ZERO
                    } else {
                        bvn_scaled_coeff(logs[1], (-r / s).mul_add(mv, -y))
                    }
                }
                (1, 2) => bvn_scaled_coeff(logs[2], 1.0),
                (1, 3) => {
                    if logs[2] < -4096.0 {
                        ScaledJetCoeff::ZERO
                    } else {
                        bvn_scaled_coeff(logs[2], -v / s)
                    }
                }
                (2, 3) => {
                    if logs[2] < -4096.0 {
                        ScaledJetCoeff::ZERO
                    } else {
                        bvn_scaled_coeff(logs[2], -u / s)
                    }
                }
                _ => {
                    if logs[2] < -4096.0 {
                        ScaledJetCoeff::ZERO
                    } else {
                        bvn_scaled_coeff(logs[2], u.mul_add(v, r) / var)
                    }
                }
            }
        },
    )
}

/// Evaluates `exp(log_power) * Phi(z1) * Phi(z2)` without intermediate `exp` overflow or `inf * 0 = NaN`.
#[inline]
fn exp_power_times_norm_cdf_pair<T: Real>(log_power: T, z1: T, z2: T) -> T {
    if log_power.val().abs() < 200.0 && z1.val() > -25.0 && z2.val() > -25.0 {
        log_power.exp() * z1.norm_cdf() * z2.norm_cdf()
    } else {
        let total_log = log_power + log_norm_cdf_real(z1) + log_norm_cdf_real(z2);
        if total_log.val() < -745.0 {
            T::zero()
        } else {
            total_log.exp()
        }
    }
}

#[inline]
fn clamp_non_negative_finite<T: Real>(price: T) -> Result<T, PartialLookbackMargrabeError> {
    if !price.all_lanes_finite() {
        return Err(PartialLookbackMargrabeError::NumericalFailure(
            "non-finite partial lookback price or derivative",
        ));
    }
    Ok(price.max_val(T::zero()))
}

#[inline]
fn require_finite_price<T: Real>(price: T) -> Result<T, PartialLookbackMargrabeError> {
    if !price.all_lanes_finite() {
        return Err(PartialLookbackMargrabeError::NumericalFailure(
            "non-finite partial lookback price or derivative",
        ));
    }
    Ok(price)
}

#[inline]
fn safe_log_ratio<T: Real>(num: T, den: T) -> T {
    let (nv, dv) = (num.val(), den.val());
    let r_val = nv / dv;
    if r_val.is_finite()
        && r_val > 0.0
        && ((dv >= 1e-100 && nv >= 1e-100 && (1e-100..=1e100).contains(&r_val)) || nv == dv)
    {
        let ratio = num / den;
        if ratio.all_lanes_finite() && ratio.val() > 0.0 {
            let res = ratio.ln();
            if res.all_lanes_finite() {
                return res;
            }
        }
    }
    num.ln() - den.ln()
}

/// Evaluates $E[e^{-r\tau} \max_{0 \le u \le \tau}(S_u / S_0)]$ (`is_call = true`) or
/// $E[e^{-r\tau} \min_{0 \le u \le \tau}(S_u / S_0)]$ (`is_call = false`) for $\tau > 0$
/// without intermediate `exp((r - q) * tau)` overflow or catastrophic cancellation.
fn unit_extremum_lookback_pv<T: Real>(r: T, q: T, vol: T, rem: T, is_call: bool) -> T {
    let eta_f64 = if is_call { 1.0 } else { -1.0 };
    let eta = T::from_f64(eta_f64);
    let carry = r - q;
    let var_rate = vol * vol;
    let x = carry * 2.0 / var_rate;
    let v = vol * rem.sqrt();
    let e1_0 = v * 0.5;
    let e1 = e1_0 + v * x * 0.5;
    let e2 = e1 - v;
    let exp_rate_max = (0.5 * v.val() * v.val()).max(v.val());
    if use_zero_carry_taylor(x.val().abs(), exp_rate_max) {
        let dr = (-r * rem).exp();
        let dq = (-q * rem).exp();
        let n1 = (eta * e1).norm_cdf();
        let n2 = (-eta * e2).norm_cdf();
        let z0 = eta * e1_0;
        let t1 = exp_cdf_jets_at_zero(v * v * 0.5, z0, eta * v * 0.5);
        let t2 = exp_cdf_jets_at_zero(T::zero(), z0, -eta * v * 0.5);
        let mut q_coeffs = [T::zero(); ZERO_CARRY_TAYLOR_TERMS];
        for m in 0..ZERO_CARRY_TAYLOR_TERMS {
            q_coeffs[m] = t1[m] - t2[m];
        }
        let q_quotient = eval_taylor_quotient(x, &q_coeffs);
        dq * n1 + dr * n2 + dr * q_quotient
    } else {
        let t1_pv = exp_power_times_norm_cdf(-q * rem, eta * e1);
        let t2_pv = exp_power_times_norm_cdf(-r * rem, -eta * e2);
        t1_pv + t2_pv + (t1_pv - t2_pv) / x
    }
}

/// Taylor coefficients of the conditional normal derivative term
/// $\psi(\xi) = c_x \phi(x_0 + c_x \xi) \Phi\bigl(\frac{(y_0 - \rho x_0) + (c_y - \rho c_x)\xi}{z}\bigr)$.
#[inline]
fn bvn_cond_deriv_jet<T: Real, const N: usize>(x0: T, cx: T, y0: T, cy: T, rho: T, z: T) -> [T; N] {
    if N == 0 || x0.val().abs() >= 40.0 {
        return [T::zero(); N];
    }
    let pdf = norm_pdf_jet::<T, N>(x0, cx);
    if pdf[0].val() == 0.0 && !pdf[0].has_nonzero_derivative_lanes() {
        return [T::zero(); N];
    }
    let w0_val = bvn_contrast(x0.val(), y0.val(), rho.val(), z.val());
    if w0_val <= -40.0 {
        return [T::zero(); N];
    }
    let mut prod = if w0_val >= 40.0 {
        pdf
    } else {
        let w0 = bvn_contrast_real(x0, y0, rho, z);
        let cw = bvn_contrast_real(cx, cy, rho, z);
        let cdf = norm_cdf_jet::<T, N>(w0, cw);
        mul_jet(&pdf, &cdf)
    };
    for coeff in &mut prod {
        *coeff *= cx;
    }
    prod
}

/// Multiplies $g(\xi) = \sum_{k=0}^{M} g_k \xi^k$ by $e^{\gamma \xi}$ and returns
/// $[H_1, \dots, H_M]$ where $H(\xi) = e^{\gamma\xi} g(\xi) = \sum_{m=0}^{M} H_m \xi^m + O(\xi^{M+1})$.
#[inline]
fn exp_mul_tail_jet<T: Real>(
    gamma: T,
    g: &[T; ZERO_CARRY_JET_LEN],
) -> [T; ZERO_CARRY_TAYLOR_TERMS] {
    let mut e = [T::one(); ZERO_CARRY_JET_LEN];
    for j in 1..ZERO_CARRY_JET_LEN {
        e[j] = e[j - 1] * gamma / (j as f64);
    }
    let mut h = [T::zero(); ZERO_CARRY_TAYLOR_TERMS];
    for m in 1..ZERO_CARRY_JET_LEN {
        let mut sum = T::zero();
        for k in 0..=m {
            sum += e[m - k] * g[k];
        }
        h[m - 1] = sum;
    }
    h
}

/// Evaluates $\sum_{m=0}^{D} q_m x^m$ via Horner's method.
#[inline]
fn eval_taylor_quotient<T: Real>(x: T, coeffs: &[T; ZERO_CARRY_TAYLOR_TERMS]) -> T {
    let mut acc = coeffs[ZERO_CARRY_TAYLOR_TERMS - 1];
    for m in (0..(ZERO_CARRY_TAYLOR_TERMS - 1)).rev() {
        acc = acc * x + coeffs[m];
    }
    acc
}

/// Given $g(\xi) = \Phi_2(h_0 + c_1 \xi, k_0 + c_2 \xi; \rho)$ and $H(\xi) = e^{\gamma \xi} g(\xi)$,
/// returns $[H_1, \dots, H_7]$ in `T: Real` so that $\frac{N(x)}{x} = \sum_{m=0}^6 q_m x^m$
/// eliminates $0/0$ cancellation across $|x| < 2.5\times 10^{-2}$ while retaining smooth
/// primal, `Dual`, `Dual2`, and `TapeVar` derivatives across $r = q$.
#[inline]
#[allow(clippy::too_many_arguments)]
fn exp_bvn_jets_at_zero<T: Real>(
    gamma: T,
    h0: T,
    c1: T,
    k0: T,
    c2: T,
    rho: T,
    complement: T,
) -> [T; ZERO_CARRY_TAYLOR_TERMS] {
    if complement.val() <= 0.0 {
        if rho.val() >= 0.0 {
            return if h0.val() <= k0.val() {
                exp_cdf_jets_at_zero(gamma, h0, c1)
            } else {
                exp_cdf_jets_at_zero(gamma, k0, c2)
            };
        }
        let mut g = [T::zero(); ZERO_CARRY_JET_LEN];
        g[0] = bivariate_normal_cdf_with_complement(h0, k0, rho, complement);
        if (h0 + k0).val() > 0.0 {
            let fa = norm_cdf_jet::<T, ZERO_CARRY_JET_LEN>(h0, c1);
            let fb = norm_cdf_jet::<T, ZERO_CARRY_JET_LEN>(k0, c2);
            for k in 1..ZERO_CARRY_JET_LEN {
                g[k] = fa[k] + fb[k];
            }
        }
        return exp_mul_tail_jet(gamma, &g);
    }
    let mut g = [T::zero(); ZERO_CARRY_JET_LEN];
    g[0] = bivariate_normal_cdf_with_complement(h0, k0, rho, complement);
    let psi_a = bvn_cond_deriv_jet::<T, ZERO_CARRY_TAYLOR_TERMS>(h0, c1, k0, c2, rho, complement);
    let psi_b = bvn_cond_deriv_jet::<T, ZERO_CARRY_TAYLOR_TERMS>(k0, c2, h0, c1, rho, complement);
    for k in 1..ZERO_CARRY_JET_LEN {
        g[k] = (psi_a[k - 1] + psi_b[k - 1]) / (k as f64);
    }
    exp_mul_tail_jet(gamma, &g)
}

/// Returns $[H_1, \dots, H_7]$ for $H(\xi) = e^{\gamma \xi} \Phi(a_0 + c_1 \xi)$.
#[inline]
fn exp_cdf_jets_at_zero<T: Real>(gamma: T, a0: T, c1: T) -> [T; ZERO_CARRY_TAYLOR_TERMS] {
    let g = norm_cdf_jet::<T, ZERO_CARRY_JET_LEN>(a0, c1);
    exp_mul_tail_jet(gamma, &g)
}

/// Returns $[H_1, \dots, H_7]$ for $H(\xi) = e^{\gamma \xi} \Phi(a_0 + c_1 \xi) \Phi(b_0 + c_2 \xi)$.
#[inline]
fn exp_prod_cdf_jets_at_zero<T: Real>(
    gamma: T,
    a0: T,
    c1: T,
    b0: T,
    c2: T,
) -> [T; ZERO_CARRY_TAYLOR_TERMS] {
    let fa = norm_cdf_jet::<T, ZERO_CARRY_JET_LEN>(a0, c1);
    let fb = norm_cdf_jet::<T, ZERO_CARRY_JET_LEN>(b0, c2);
    let g = mul_jet(&fa, &fb);
    exp_mul_tail_jet(gamma, &g)
}

// ============================================================================
// 1. Heynen--Kat Continuous Partial-Time Fixed-Strike Lookback
// ============================================================================

/// Specification for `price_continuous_partial_fixed_lookback`
/// (`AnalyticContinuousPartialFixedLookbackEngine`), monitoring the underlying
/// over $[t_1, T]$ where $0 \le t_1 \le T$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousPartialFixedLookbackSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot: T,
    pub strike: T,
    pub lookback_start: T,
    pub expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

/// Prices a Heynen & Kat (1994) continuous partial-time fixed-strike lookback option
/// (`AnalyticContinuousPartialFixedLookbackEngine`).
pub fn price_continuous_partial_fixed_lookback<T: Real>(
    spec: &ContinuousPartialFixedLookbackSpec<T>,
) -> Result<T, PartialLookbackMargrabeError> {
    TapeScope::rollback_on_err(|| {
        let inputs = [
            spec.spot,
            spec.strike,
            spec.lookback_start,
            spec.expiry,
            spec.rate,
            spec.div_yield,
            spec.vol,
        ];
        if inputs.iter().any(|v| !v.all_lanes_finite()) {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "all partial fixed lookback parameters must be finite",
            ));
        }
        if spec.spot.val() <= 0.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "spot must be strictly positive",
            ));
        }
        if spec.option_type.is_call() {
            if spec.strike.val() < 0.0 {
                return Err(PartialLookbackMargrabeError::InvalidInput(
                    "call strike must be non-negative",
                ));
            }
        } else if spec.strike.val() <= 0.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "put strike must be strictly positive",
            ));
        }
        if spec.vol.val() <= 0.0 || spec.expiry.val() <= 0.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "volatility and expiry must be strictly positive",
            ));
        }
        if spec.lookback_start.val() < 0.0 || spec.lookback_start.val() > spec.expiry.val() {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "lookback_start must satisfy 0 <= lookback_start <= expiry",
            ));
        }

        let s0 = spec.spot;
        let k = spec.strike;
        let t1 = spec.lookback_start;
        let t = spec.expiry;
        let r = spec.rate;
        let q = spec.div_yield;
        let vol = spec.vol;

        let rem = t - t1;
        let at_expiry =
            rem.val() <= 0.0 || (rem.val() <= 1e-15 && !rem.has_nonzero_derivative_lanes());
        let at_start = t1.val() <= 0.0 || (t1.val() <= 1e-15 && !t1.has_nonzero_derivative_lanes());

        // Zero-strike call: E[e^{-r T} (max_{t1 <= u <= T} S_u - K)_+] = S0 e^{-q t1} * unit_full(T - t1) - K e^{-r T}
        // for K -> 0+, preserving exact scale homogeneity and exact Dual/Dual2/TapeVar K-derivatives.
        if spec.option_type.is_call() && k.val() == 0.0 {
            if at_expiry {
                return require_finite_price(s0 * (-q * t).exp() - k * (-r * t).exp());
            }
            let unit_full = price_fixed_lookback_continuous(
                T::one(),
                T::one(),
                T::zero(),
                r,
                q,
                vol,
                rem,
                OptionType::Call,
            );
            return require_finite_price(s0 * (-q * t1).exp() * unit_full - k * (-r * t).exp());
        }

        // Deep-ITM / deep-OTM asymptotic check in plain f64 before any AD `ln()` or `s0 / k`
        // so tiny active `strike` or `spot` never overflows `1/x^2` in Dual/Dual2.
        let a_val = vol.val() * t.val().sqrt();
        let carry_val = r.val() - q.val();
        let log_s0 = s0.val().ln();
        let log_k = k.val().ln();
        let ls_val = log_s0 - log_k;
        let scale_log = log_s0
            .abs()
            .max(log_k.abs())
            .max((r.val() * t.val()).abs())
            .max((q.val() * t.val()).abs());
        let tail_z = (2.0 * (760.0 + scale_log + carry_val.abs() * t.val()))
            .sqrt()
            .max(40.0);
        let asymp_bound = tail_z * a_val + carry_val.abs() * t.val() + 0.5 * a_val * a_val;
        if ls_val > asymp_bound {
            if !spec.option_type.is_call() {
                return Ok(T::zero());
            }
            if at_expiry {
                return require_finite_price(s0 * (-q * t).exp() - k * (-r * t).exp());
            }
            let unit_max = unit_extremum_lookback_pv(r, q, vol, rem, true);
            return require_finite_price(s0 * (-q * t1).exp() * unit_max - k * (-r * t).exp());
        }
        if ls_val < -asymp_bound {
            if spec.option_type.is_call() {
                return Ok(T::zero());
            }
            if at_expiry {
                return require_finite_price(k * (-r * t).exp() - s0 * (-q * t).exp());
            }
            let unit_min = unit_extremum_lookback_pv(r, q, vol, rem, false);
            return require_finite_price(k * (-r * t).exp() - s0 * (-q * t1).exp() * unit_min);
        }

        // Degenerate limit t1 == T: single terminal observation reduces to a European vanilla option.
        if at_expiry {
            return clamp_non_negative_finite(black_scholes_price(
                s0,
                k,
                vol,
                t,
                r,
                q,
                spec.option_type.is_call(),
            ));
        }

        // Degenerate limit t1 == 0: full-period fixed-strike lookback with running extremum = spot.
        if at_start {
            return require_finite_price(price_fixed_lookback_continuous(
                s0,
                s0,
                k,
                r,
                q,
                vol,
                t,
                spec.option_type,
            ));
        }

        let eta_f64 = if spec.option_type.is_call() {
            1.0
        } else {
            -1.0
        };
        let eta = T::from_f64(eta_f64);
        let carry = r - q;
        let var_rate = vol * vol;
        let x = carry * 2.0 / var_rate;

        let a = vol * t.sqrt();
        let u = vol * t1.sqrt();
        let v = vol * rem.sqrt();
        let c_u = (t1 / t).sqrt();
        let c_v = (rem / t).sqrt();

        let ls = safe_log_ratio(s0, k);

        let d1_0 = ls / a + a * 0.5;
        let d1 = d1_0 + a * x * 0.5;
        let d2 = d1 - a;

        let e1_0 = v * 0.5;
        let e1 = e1_0 + v * x * 0.5;
        let e2_0 = -v * 0.5;
        let e2 = e1 - v;

        let f1_0 = ls / u + u * 0.5;
        let f1 = f1_0 + u * x * 0.5;
        let f2 = f1 - u;

        let rho1 = -c_u;
        let rho2 = c_v;
        let rho3 = -c_v;

        let n1 = (eta * d1).norm_cdf();
        let n2 = (eta * d2).norm_cdf();
        let n5 = bivariate_normal_cdf_with_complement(-eta * e1, eta * d1, rho3, c_u);
        let n6 = bivariate_normal_cdf_with_complement(eta * f2, -eta * d2, rho1, c_v);
        let z7 = eta * f1;
        let z8 = -eta * e2;

        let dr = (-r * t).exp();
        let dq = (-q * t).exp();

        let exp_rate_max =
            (0.5 * a.val() * a.val())
                .max(a.val())
                .max(if ls.val().abs() < 10.0 * a.val() {
                    ls.val().abs()
                } else {
                    0.0
                });
        let q_quotient = if use_zero_carry_taylor(x.val().abs(), exp_rate_max) {
            let t3 = exp_bvn_jets_at_zero(
                -ls,
                eta * d1_0,
                -eta * a * 0.5,
                -eta * f1_0,
                eta * u * 0.5,
                rho1,
                c_v,
            );
            let t4 = exp_bvn_jets_at_zero(
                a * a * 0.5,
                eta * e1_0,
                eta * v * 0.5,
                eta * d1_0,
                eta * a * 0.5,
                rho2,
                c_u,
            );
            let t78 = exp_prod_cdf_jets_at_zero(
                u * u * 0.5,
                eta * f1_0,
                eta * u * 0.5,
                -eta * e2_0,
                -eta * v * 0.5,
            );
            let mut q_coeffs = [T::zero(); ZERO_CARRY_TAYLOR_TERMS];
            for m in 0..ZERO_CARRY_TAYLOR_TERMS {
                q_coeffs[m] = -t3[m] + t4[m] - t78[m];
            }
            eval_taylor_quotient(x, &q_coeffs)
        } else {
            let term3 = exp_power_times_bvn_cdf(
                -x * ls,
                eta * (d1 - x * a),
                eta * (-f1 + x * u),
                rho1,
                c_v,
            );
            let term4 = exp_power_times_bvn_cdf(carry * t, eta * e1, eta * d1, rho2, c_u);
            let term78 = exp_power_times_norm_cdf_pair(carry * t1, z7, z8);
            (-term3 + term4 - term78) / x
        };

        let term_mid = exp_power_times_norm_cdf_pair(-r * rem - q * t1, z7, z8);
        let price =
            eta * (s0 * dq * (n1 - n5) - k * dr * (n2 + n6) + s0 * term_mid + s0 * dr * q_quotient);
        clamp_non_negative_finite(price)
    })
}

// ============================================================================
// 2. Heynen--Kat Continuous Partial-Time Floating-Strike Lookback
// ============================================================================

/// Specification for `price_continuous_partial_floating_lookback`
/// (`AnalyticContinuousPartialFloatingLookbackEngine`), monitoring the extremum
/// over $[0, t_1]$ with prior extremum `minmax` and fractional multiplier
/// `lambda` ($\lambda \ge 1$ for calls, $0 < \lambda \le 1$ for puts).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousPartialFloatingLookbackSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot: T,
    pub minmax: T,
    pub lambda: T,
    pub lookback_end: T,
    pub expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

/// Prices a Heynen & Kat (1994) continuous partial-time fractional floating-strike
/// lookback option (`AnalyticContinuousPartialFloatingLookbackEngine`).
pub fn price_continuous_partial_floating_lookback<T: Real>(
    spec: &ContinuousPartialFloatingLookbackSpec<T>,
) -> Result<T, PartialLookbackMargrabeError> {
    TapeScope::rollback_on_err(|| {
        let inputs = [
            spec.spot,
            spec.minmax,
            spec.lambda,
            spec.lookback_end,
            spec.expiry,
            spec.rate,
            spec.div_yield,
            spec.vol,
        ];
        if inputs.iter().any(|v| !v.all_lanes_finite()) {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "all partial floating lookback parameters must be finite",
            ));
        }
        if spec.spot.val() <= 0.0 || spec.minmax.val() <= 0.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "spot and minmax must be strictly positive",
            ));
        }
        if spec.option_type.is_call() {
            if spec.lambda.val() < 1.0 {
                return Err(PartialLookbackMargrabeError::InvalidInput(
                    "lambda must be >= 1.0 for partial floating lookback calls",
                ));
            }
        } else if spec.lambda.val() <= 0.0 || spec.lambda.val() > 1.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "lambda must satisfy 0 < lambda <= 1.0 for partial floating lookback puts",
            ));
        }
        if spec.vol.val() <= 0.0 || spec.expiry.val() <= 0.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "volatility and expiry must be strictly positive",
            ));
        }
        if spec.lookback_end.val() < 0.0 || spec.lookback_end.val() > spec.expiry.val() {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "lookback_end must satisfy 0 <= lookback_end <= expiry",
            ));
        }

        let s0 = spec.spot;
        let m_ext = spec.minmax;
        let lam = spec.lambda;
        let t1 = spec.lookback_end;
        let t = spec.expiry;
        let r = spec.rate;
        let q = spec.div_yield;
        let vol = spec.vol;

        // Monitoring over [0, t1] includes S_0, so enforce running-extremum consistency at t = 0.
        let eff_ext = if spec.option_type.is_call() {
            m_ext.min_val(s0)
        } else {
            m_ext.max_val(s0)
        };

        let eta_f64 = if spec.option_type.is_call() {
            1.0
        } else {
            -1.0
        };
        let eta = T::from_f64(eta_f64);

        // Deep-ITM / deep-OTM asymptotic check in plain f64 before any AD `ln()` or `s0 / eff_ext`
        // so tiny active `minmax` or `spot` never overflows `1/x^2` in Dual/Dual2.
        let a_val = vol.val() * t.val().sqrt();
        let carry_val = r.val() - q.val();
        let log_s0 = s0.val().ln();
        let log_ext = eff_ext.val().ln();
        let ln_lam_val = lam.val().ln();
        let ls_val = log_s0 - log_ext;
        let signed_moneyness = eta_f64 * (ls_val - ln_lam_val);
        let scale_log = log_s0
            .abs()
            .max(log_ext.abs())
            .max((log_ext + ln_lam_val).abs())
            .max((r.val() * t.val()).abs())
            .max((q.val() * t.val()).abs());
        let tail_z = (2.0 * (760.0 + scale_log + carry_val.abs() * t.val()))
            .sqrt()
            .max(40.0);
        let asymp_bound = tail_z * a_val + carry_val.abs() * t.val() + 0.5 * a_val * a_val;
        if signed_moneyness > asymp_bound {
            return require_finite_price(
                eta * (s0 * (-q * t).exp() - lam * eff_ext * (-r * t).exp()),
            );
        }
        if signed_moneyness < -asymp_bound {
            return Ok(T::zero());
        }

        // Degenerate limit t1 == 0: monitoring ends immediately, so strike is fixed at lambda * extremum_0.
        if t1.val() <= 0.0 || (t1.val() <= 1e-15 && !t1.has_nonzero_derivative_lanes()) {
            return clamp_non_negative_finite(black_scholes_price(
                s0,
                lam * eff_ext,
                vol,
                t,
                r,
                q,
                spec.option_type.is_call(),
            ));
        }

        let rem = t - t1;
        let full_period =
            rem.val() <= 0.0 || (rem.val() <= 1e-15 && !rem.has_nonzero_derivative_lanes());
        if full_period && (lam.val() - 1.0).abs() <= 1e-15 && !lam.has_nonzero_derivative_lanes() {
            return require_finite_price(price_floating_lookback_continuous(
                s0,
                eff_ext,
                r,
                q,
                vol,
                t,
                spec.option_type,
            ));
        }

        let carry = r - q;
        let var_rate = vol * vol;
        let x = carry * 2.0 / var_rate;

        let a = vol * t.sqrt();
        let ls = safe_log_ratio(s0, eff_ext);
        let ln_lam = lam.ln();
        let g1 = ln_lam / a;

        let d1_0 = ls / a + a * 0.5;
        let d1 = d1_0 + a * x * 0.5;
        let d2 = d1 - a;

        let n1 = (eta * (d1 - g1)).norm_cdf();
        let n2 = (eta * (d2 - g1)).norm_cdf();
        let dr = (-r * t).exp();
        let dq = (-q * t).exp();

        if full_period {
            // Full-period fractional floating lookback (t1 == T, arbitrary valid lambda).
            let exp_rate_max = (0.5 * a.val() * a.val() + ln_lam.val().abs())
                .max(a.val())
                .max(if eta_f64 * ls.val() > 10.0 * a.val() {
                    0.0
                } else {
                    ls.val().abs()
                });
            let q_quotient = if use_zero_carry_taylor(x.val().abs(), exp_rate_max) {
                // Since eta * g1 >= 0, min(eta*(-d1 + x*a), eta*(-d1 + x*a - g1)) = eta*(-d1 + x*a - g1).
                let z0 = -eta * (d1_0 + g1);
                let t3 = exp_cdf_jets_at_zero(-ls, z0, eta * a * 0.5);
                let t4 = exp_cdf_jets_at_zero(a * a * 0.5 + ln_lam, z0, -eta * a * 0.5);
                let mut q_coeffs = [T::zero(); ZERO_CARRY_TAYLOR_TERMS];
                for m in 0..ZERO_CARRY_TAYLOR_TERMS {
                    q_coeffs[m] = t3[m] - t4[m];
                }
                eval_taylor_quotient(x, &q_coeffs)
            } else {
                let term3 = exp_power_times_norm_cdf(-x * ls, eta * (-d1 + x * a - g1));
                let term4 = exp_power_times_norm_cdf(carry * t + x * ln_lam, -eta * (d1 + g1));
                (term3 - term4) / x
            };
            let price = eta * (s0 * dq * n1 - lam * eff_ext * dr * n2 + s0 * dr * lam * q_quotient);
            return clamp_non_negative_finite(price);
        }

        let u = vol * t1.sqrt();
        let v = vol * rem.sqrt();
        let c_u = (t1 / t).sqrt();
        let c_v = (rem / t).sqrt();
        let g2 = ln_lam / v;

        let e1_0 = v * 0.5;
        let e1 = e1_0 + v * x * 0.5;
        let e2_0 = -v * 0.5;
        let e2 = e1 - v;

        let f1_0 = ls / u + u * 0.5;
        let f1 = f1_0 + u * x * 0.5;
        let f2 = f1 - u;

        let rho1 = c_u;
        let rho2 = -c_v;
        let rho3 = -c_u;

        let n5 = bivariate_normal_cdf_with_complement(-eta * (d1 - g1), eta * (e1 - g2), rho2, c_u);
        let n6 = bivariate_normal_cdf_with_complement(-eta * f2, eta * (d2 - g1), rho3, c_v);
        let z7 = eta * (e2 - g2);
        let z8 = -eta * f1;

        let exp_rate_max = (0.5 * a.val() * a.val() + ln_lam.val().abs())
            .max(a.val())
            .max(if eta_f64 * ls.val() > 10.0 * u.val() {
                0.0
            } else {
                ls.val().abs()
            });
        let q_quotient = if use_zero_carry_taylor(x.val().abs(), exp_rate_max) {
            let t3 = exp_bvn_jets_at_zero(
                -ls,
                -eta * f1_0,
                eta * u * 0.5,
                -eta * (d1_0 + g1),
                eta * a * 0.5,
                rho1,
                c_v,
            );
            let t4 = exp_bvn_jets_at_zero(
                a * a * 0.5 + ln_lam,
                -eta * (d1_0 + g1),
                -eta * a * 0.5,
                eta * (e1_0 + g2),
                eta * v * 0.5,
                rho2,
                c_u,
            );
            let t78 = exp_prod_cdf_jets_at_zero(
                u * u * 0.5,
                eta * (e2_0 - g2),
                eta * v * 0.5,
                -eta * f1_0,
                -eta * u * 0.5,
            );
            let mut q_coeffs = [T::zero(); ZERO_CARRY_TAYLOR_TERMS];
            for m in 0..ZERO_CARRY_TAYLOR_TERMS {
                q_coeffs[m] = t3[m] - t4[m] - t78[m];
            }
            eval_taylor_quotient(x, &q_coeffs)
        } else {
            let term3 = exp_power_times_bvn_cdf(
                -x * ls,
                eta * (-f1 + x * u),
                eta * (-d1 + x * a - g1),
                rho1,
                c_v,
            );
            let term4 = exp_power_times_bvn_cdf(
                carry * t + x * ln_lam,
                -eta * (d1 + g1),
                eta * (e1 + g2),
                rho2,
                c_u,
            );
            let term78 = exp_power_times_norm_cdf_pair(carry * t1, z7, z8);
            (term3 - term4 - term78) / x
        };

        let term_mid = exp_power_times_norm_cdf_pair(-r * rem - q * t1, z7, z8);
        let price = eta
            * (s0 * dq * (n1 + n5) - lam * eff_ext * dr * (n2 - n6) - lam * s0 * term_mid
                + lam * s0 * dr * q_quotient);
        clamp_non_negative_finite(price)
    })
}

// ============================================================================
// 3. Bjerksund--Stensland American Margrabe Exchange Option Engine
// ============================================================================

/// Pricing model variant for `price_american_margrabe_with_model`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AmericanMargrabeModel {
    /// QuantLib `AnalyticAmericanMargrabeEngine` (`BjerksundStenslandApproximationEngine`
    /// with optimal flat-trigger search for negative carry and smooth $\beta \to 1$ limit);
    /// automatically routes the double-boundary regime ($q_2 < q_1 < 0$) to `QdFp` (`Accurate`).
    #[default]
    QuantLibBjerksundStensland,
    /// Two-stage Bjerksund & Stensland (2002) numeraire reduction (`BjerksundStensland2002Engine`);
    /// automatically routes the double-boundary regime ($q_2 < q_1 < 0$) to `QdFp` (`Accurate`).
    BjerksundStensland2002,
    /// Andersen--Lake `QD-FP` Chebyshev collocation engine (`QdFpScheme::Accurate`, `QdFpEquation::Auto`)
    /// across all carry regimes including double-boundary $q_2 < q_1 < 0$.
    QdFp,
    /// Li (2009) `QD+` approximation (`QdPlusConfig::default()`)
    /// across all carry regimes including double-boundary $q_2 < q_1 < 0$.
    QdPlus,
}

/// Specification for `price_american_margrabe` (`AnalyticAmericanMargrabeEngine`):
/// American option to exchange `quantity2 * spot2` for `quantity1 * spot1` at any time in `[0, expiry]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmericanMargrabeSpec<T: Real = f64> {
    pub spot1: T,
    pub spot2: T,
    pub quantity1: T,
    pub quantity2: T,
    pub div_yield1: T,
    pub div_yield2: T,
    pub rate: T,
    pub vol1: T,
    pub vol2: T,
    pub correlation: T,
    pub expiry: T,
}

/// Double-boundary American Margrabe exchange report for $q_2 < q_1 < 0$,
/// returning the American price, European Margrabe bound, early-exercise premium,
/// critical intersection horizon $\tau^*$, and dimensionless exchange-ratio
/// exercise boundaries $[b_\ell(\tau), b_u(\tau)]$ for $Y = (Q_1 S_1)/(Q_2 S_2)$.
#[derive(Clone, Debug, PartialEq)]
pub struct AmericanMargrabeDoubleBoundaryReport<T: Real = f64> {
    /// American exchange option value $V(S_1, S_2, T)$.
    pub price: T,
    /// European Margrabe exchange lower bound $V_{\text{Euro}}(S_1, S_2, T)$.
    pub european_price: T,
    /// Early-exercise premium $(V - V_{\text{Euro}})_+$.
    pub early_exercise_premium: T,
    /// Composite exchange volatility $\sigma_M = \sqrt{\sigma_1^2 - 2\rho\sigma_1\sigma_2 + \sigma_2^2}$.
    pub composite_vol: T,
    /// Option expiry $T$.
    pub expiry: T,
    /// Critical intersection horizon $\tau^*$ where $b_\ell(\tau^*) = b_u(\tau^*)$,
    /// if $\tau^* \le T$ (otherwise `None`).
    pub critical_horizon: Option<T>,
    /// Time-to-expiry collocation nodes $\tau_k \in [0, \min(T, \tau^*)]$.
    pub tau_nodes: Vec<T>,
    /// Lower dimensionless exchange-ratio boundary nodes $b_\ell(\tau_k) = 1 / B_{u,\text{dual}}(\tau_k)$
    /// with terminal limit $b_\ell(0^+) = 1$.
    pub lower_ratio_boundary_nodes: Vec<T>,
    /// Upper dimensionless exchange-ratio boundary nodes $b_u(\tau_k) = 1 / B_{\ell,\text{dual}}(\tau_k)$
    /// with terminal limit $b_u(0^+) = q_2 / q_1$.
    pub upper_ratio_boundary_nodes: Vec<T>,
    dual_boundary: Option<QdExerciseBoundary<T>>,
    terminal_upper_ratio: T,
}

impl<T: Real> AmericanMargrabeDoubleBoundaryReport<T> {
    /// Returns the terminal dimensionless exchange-ratio exercise interval
    /// $(b_\ell(0^+), b_u(0^+)) = (1, q_2 / q_1)$.
    pub fn terminal_ratio_limits(&self) -> (T, T) {
        (T::one(), self.terminal_upper_ratio)
    }

    /// Evaluates the dimensionless exchange-ratio exercise interval
    /// $(b_\ell(\tau), b_u(\tau)) = (1 / B_{u,\text{dual}}(\tau), 1 / B_{\ell,\text{dual}}(\tau))$
    /// at time-to-expiry $\tau \ge 0$, where immediate exercise is optimal for
    /// $b_\ell(\tau) \le (Q_1 S_1)/(Q_2 S_2) \le b_u(\tau)$.
    ///
    /// Returns `None` if $\tau < 0$, $\tau$ is non-finite, or $\tau > \tau^*$.
    pub fn ratio_boundary_pair_at_tau(&self, tau: T) -> Option<(T, T)> {
        if !tau.all_lanes_finite() || tau.val() < 0.0 {
            return None;
        }
        match &self.dual_boundary {
            Some(bnd) => {
                let (bl_dual, bu_dual) = bnd.boundary_pair_at_tau(tau)?;
                if bl_dual.val() <= 0.0 || bu_dual.val() <= 0.0 {
                    None
                } else {
                    Some((T::one() / bu_dual, T::one() / bl_dual))
                }
            }
            None => Some((T::one(), self.terminal_upper_ratio)),
        }
    }

    /// Evaluates the lower dimensionless exchange-ratio exercise boundary $b_\ell(\tau)$.
    pub fn lower_ratio_boundary_at_tau(&self, tau: T) -> Option<T> {
        self.ratio_boundary_pair_at_tau(tau).map(|(bl, _)| bl)
    }

    /// Evaluates the upper dimensionless exchange-ratio exercise boundary $b_u(\tau)$.
    pub fn upper_ratio_boundary_at_tau(&self, tau: T) -> Option<T> {
        self.ratio_boundary_pair_at_tau(tau).map(|(_, bu)| bu)
    }
}

#[derive(Clone, Copy)]
struct Jet2<T: Real> {
    v: T,
    d: T,
    dd: T,
}

impl<T: Real> Jet2<T> {
    #[inline]
    fn cst(v: T) -> Self {
        Self {
            v,
            d: T::zero(),
            dd: T::zero(),
        }
    }
    #[inline]
    fn var(v: T) -> Self {
        Self {
            v,
            d: T::one(),
            dd: T::zero(),
        }
    }
    #[inline]
    fn ln(self) -> Self {
        let inv = T::one() / self.v;
        Self {
            v: self.v.ln(),
            d: self.d * inv,
            dd: (self.dd - self.d * self.d * inv) * inv,
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let ev = self.v.exp();
        Self {
            v: ev,
            d: ev * self.d,
            dd: ev * (self.dd + self.d * self.d),
        }
    }
    #[inline]
    fn pow(self, p: T) -> Self {
        (self.ln() * Self::cst(p)).exp()
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        let pdf = self.v.norm_pdf();
        Self {
            v: self.v.norm_cdf(),
            d: pdf * self.d,
            dd: pdf * (self.dd - self.v * self.d * self.d),
        }
    }
}

impl<T: Real> core::ops::Add for Jet2<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
            dd: self.dd + rhs.dd,
        }
    }
}

impl<T: Real> core::ops::Sub for Jet2<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
            dd: self.dd - rhs.dd,
        }
    }
}

impl<T: Real> core::ops::Mul for Jet2<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
            dd: self.dd * rhs.v + self.d * rhs.d * 2.0 + self.v * rhs.dd,
        }
    }
}

impl<T: Real> core::ops::Div for Jet2<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = T::one() / rhs.v;
        let v = self.v * inv;
        let d = (self.d - v * rhs.d) * inv;
        let dd = (self.dd - d * rhs.d * 2.0 - v * rhs.dd) * inv;
        Self { v, d, dd }
    }
}

#[inline]
fn bs_phi_flat<T: Real>(s: T, gamma: T, h: T, i: T, r_t: T, b_t: T, variance: T) -> T {
    let sv = variance.sqrt();
    let lambda = -r_t + gamma * b_t + gamma * (gamma - 1.0) * variance * 0.5;
    let d = -((s / h).ln() + b_t + (gamma - 0.5) * variance) / sv;
    let kappa = b_t * 2.0 / variance + (gamma * 2.0 - 1.0);
    let log_is = (i / s).ln();
    let d2 = d - log_is * 2.0 / sv;
    let refl = crate::digital_american::exp_power_times_norm_cdf(kappa * log_is, d2);
    lambda.exp() * (d.norm_cdf() - refl)
}

#[inline]
fn bs_phi_flat_jet2<T: Real>(
    s: T,
    gamma: T,
    h: Jet2<T>,
    i: Jet2<T>,
    r_t: T,
    b_t: T,
    variance: T,
) -> Jet2<T> {
    let sv = Jet2::cst(variance.sqrt());
    let s_j = Jet2::cst(s);
    let lambda = (-r_t + gamma * b_t + gamma * (gamma - 1.0) * variance * 0.5).exp();
    let drift = Jet2::cst(b_t + (gamma - 0.5) * variance);
    let d = (Jet2::cst(T::zero()) - ((s_j / h).ln() + drift)) / sv;
    let kappa = b_t * 2.0 / variance + (gamma * 2.0 - 1.0);
    let i_over_s = i / s_j;
    let log_is = i_over_s.ln();
    let d2 = d - (log_is * Jet2::cst(T::from_f64(2.0))) / sv;
    let refl = (log_is * Jet2::cst(kappa)).exp() * d2.norm_cdf();
    Jet2::cst(lambda) * (d.norm_cdf() - refl)
}

#[inline]
fn flat_trigger_value_scalar<T: Real>(s: T, x: T, i: T, beta: T, r_t: T, b_t: T, variance: T) -> T {
    if s.val() >= i.val() {
        return s - x;
    }
    let phi_b = bs_phi_flat(s, beta, i, i, r_t, b_t, variance);
    let phi_1_i = bs_phi_flat(s, T::one(), i, i, r_t, b_t, variance);
    let phi_1_x = bs_phi_flat(s, T::one(), x, i, r_t, b_t, variance);
    let phi_0_i = bs_phi_flat(s, T::zero(), i, i, r_t, b_t, variance);
    let phi_0_x = bs_phi_flat(s, T::zero(), x, i, r_t, b_t, variance);
    (i - x) * (s / i).pow(beta) * (T::one() - phi_b) + s * (phi_1_i - phi_1_x)
        - x * (phi_0_i - phi_0_x)
}

#[inline]
fn flat_trigger_jets<T: Real>(s: T, x: T, i: T, beta: T, r_t: T, b_t: T, variance: T) -> Jet2<T> {
    let ij = Jet2::var(i);
    let s_j = Jet2::cst(s);
    let x_j = Jet2::cst(x);
    let one_j = Jet2::cst(T::one());
    let phi_b = bs_phi_flat_jet2(s, beta, ij, ij, r_t, b_t, variance);
    let phi_1_i = bs_phi_flat_jet2(s, T::one(), ij, ij, r_t, b_t, variance);
    let phi_1_x = bs_phi_flat_jet2(s, T::one(), x_j, ij, r_t, b_t, variance);
    let phi_0_i = bs_phi_flat_jet2(s, T::zero(), ij, ij, r_t, b_t, variance);
    let phi_0_x = bs_phi_flat_jet2(s, T::zero(), x_j, ij, r_t, b_t, variance);
    (ij - x_j) * (s_j / ij).pow(beta) * (one_j - phi_b) + s_j * (phi_1_i - phi_1_x)
        - x_j * (phi_0_i - phi_0_x)
}

#[allow(clippy::too_many_arguments)]
fn optimal_flat_trigger_f64(
    s: f64,
    x: f64,
    lower: f64,
    upper: f64,
    beta: f64,
    r_t: f64,
    b_t: f64,
    v: f64,
) -> f64 {
    let g = (5.0_f64.sqrt() - 1.0) * 0.5;
    let mut a = lower.ln();
    let mut b = upper.ln();
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    let mut fc = flat_trigger_value_scalar(s, x, c.exp(), beta, r_t, b_t, v);
    let mut fd = flat_trigger_value_scalar(s, x, d.exp(), beta, r_t, b_t, v);
    while b - a > 1e-8 {
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = flat_trigger_value_scalar(s, x, c.exp(), beta, r_t, b_t, v);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = flat_trigger_value_scalar(s, x, d.exp(), beta, r_t, b_t, v);
        }
    }
    let mut best = (if fc >= fd { c } else { d }).exp();
    // Polish stationary trigger via analytical Newton on dV/dI = 0 so IFT/FD derivatives are exact.
    for _ in 0..8 {
        let j = flat_trigger_jets(s, x, best, beta, r_t, b_t, v);
        if !j.d.is_finite() || !j.dd.is_finite() || j.dd >= -1e-15 {
            break;
        }
        let next = (best - j.d / j.dd).clamp(lower, upper);
        if flat_trigger_value_scalar(s, x, next, beta, r_t, b_t, v) + 1e-16 >= j.v {
            let diff = (next - best).abs();
            best = next;
            if diff <= 1e-14 * best {
                break;
            }
        } else {
            break;
        }
    }
    best
}

fn quantlib_bjerksund_stensland_call<T: Real>(
    s: T,
    x: T,
    rate: T,
    div_yield: T,
    variance: T,
    expiry: T,
) -> T {
    let intrinsic = (s - x).max_val(T::zero());
    let vol = (variance / expiry).sqrt();
    let euro = black_scholes_price(s, x, vol, expiry, rate, div_yield, true).max_val(T::zero());

    let b_t = (rate - div_yield) * expiry;
    let r_t = rate * expiry;
    let b_over_v = b_t / variance;
    let term = b_over_v - 0.5;
    let rad = (term * term + r_t * 2.0 / variance).max_val(T::zero());
    let beta = (T::from_f64(0.5) - b_over_v) + rad.sqrt();

    let b0 = if (div_yield.val().abs() <= f64::EPSILON && !div_yield.has_nonzero_derivative_lanes())
        || rate.val() <= div_yield.val()
    {
        x
    } else {
        rate / div_yield * x
    };

    let a = (b_t + variance.sqrt() * 2.0) * b0;
    let eps_beta = beta - 1.0;
    let denom = beta * x - eps_beta * b0;
    let ht = -a * eps_beta / denom;
    // Smooth evaluation of B0 + (B_inf - B0)*(1 - exp(ht)) = B0 + a * (-expm1(ht) / -ht)
    // across beta -> 1 (ht -> 0).
    let ratio_ht = if ht.val().abs() <= 1e-4 {
        let mut p = T::one();
        for k in (2..=16).rev() {
            p = T::one() + ht * p / (k as f64);
        }
        p
    } else {
        -ht.exp_m1() / (-ht)
    };
    let mut trigger = b0 + a * ratio_ht;

    // Check negative-carry optimal flat trigger (QuantLib `optimalFlatTrigger`).
    if eps_beta.val() > 1e-8 {
        let b_inf_f64 = beta.val() / eps_beta.val() * x.val();
        let lower_f64 = trigger.val().max(s.val());
        if lower_f64 < b_inf_f64 {
            let v_hi = flat_trigger_value_scalar(
                s.val(),
                x.val(),
                lower_f64 * (1.0 + 1e-6),
                beta.val(),
                r_t.val(),
                b_t.val(),
                variance.val(),
            );
            let v_lo = flat_trigger_value_scalar(
                s.val(),
                x.val(),
                lower_f64,
                beta.val(),
                r_t.val(),
                b_t.val(),
                variance.val(),
            );
            if v_hi > v_lo {
                let i_star = optimal_flat_trigger_f64(
                    s.val(),
                    x.val(),
                    lower_f64,
                    b_inf_f64,
                    beta.val(),
                    r_t.val(),
                    b_t.val(),
                    variance.val(),
                );
                if [s, x, rate, div_yield, variance, expiry]
                    .iter()
                    .any(|v| v.has_nonzero_derivative_lanes())
                {
                    let v_ii_t =
                        flat_trigger_jets(s, x, T::from_f64(i_star), beta, r_t, b_t, variance).dd;
                    let v_iii_f64 = flat_trigger_jets(
                        ql_ad::Dual::<1>::from_f64(s.val()),
                        ql_ad::Dual::<1>::from_f64(x.val()),
                        ql_ad::Dual::<1>::variable(i_star, 0),
                        ql_ad::Dual::<1>::from_f64(beta.val()),
                        ql_ad::Dual::<1>::from_f64(r_t.val()),
                        ql_ad::Dual::<1>::from_f64(b_t.val()),
                        ql_ad::Dual::<1>::from_f64(variance.val()),
                    )
                    .dd
                    .d[0];
                    if v_ii_t.val().abs() > 1e-14 && v_iii_f64.is_finite() {
                        trigger = ift_lift_1d(
                            i_star,
                            |i_t| flat_trigger_jets(s, x, i_t, beta, r_t, b_t, variance).d,
                            v_ii_t,
                            v_iii_f64,
                        );
                    } else {
                        trigger = T::from_f64(i_star);
                    }
                } else {
                    trigger = T::from_f64(i_star);
                }
            }
        }
    }

    if s.val() >= trigger.val() {
        return intrinsic;
    }

    let fwd = s * b_t.exp();
    let q_runaway = (trigger / fwd).ln() / variance.sqrt();
    if q_runaway.val() > 12.5 {
        return euro.max_val(intrinsic);
    }

    let approx = flat_trigger_value_scalar(s, x, trigger, beta, r_t, b_t, variance);
    approx.max_val(euro).max_val(intrinsic)
}

#[inline]
fn map_qd_american_error(err: QdAmericanError) -> PartialLookbackMargrabeError {
    match err {
        QdAmericanError::InvalidInput(msg) => PartialLookbackMargrabeError::InvalidInput(msg),
        QdAmericanError::UnsupportedDoubleBoundary => {
            PartialLookbackMargrabeError::UnsupportedDoubleBoundary
        }
        QdAmericanError::NumericalFailure(msg) => {
            PartialLookbackMargrabeError::NumericalFailure(msg)
        }
    }
}

fn checked_margrabe_notionals<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
) -> Result<(T, T), PartialLookbackMargrabeError> {
    let inputs = [
        spec.spot1,
        spec.spot2,
        spec.quantity1,
        spec.quantity2,
        spec.div_yield1,
        spec.div_yield2,
        spec.rate,
        spec.vol1,
        spec.vol2,
        spec.correlation,
        spec.expiry,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "all American Margrabe parameters must be finite",
        ));
    }
    if spec.spot1.val() <= 0.0
        || spec.spot2.val() <= 0.0
        || spec.quantity1.val() <= 0.0
        || spec.quantity2.val() <= 0.0
    {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "spots and quantities must be strictly positive",
        ));
    }
    if spec.vol1.val() < 0.0 || spec.vol2.val() < 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "volatilities must be non-negative",
        ));
    }
    if spec.correlation.val().abs() > 1.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "correlation must lie in [-1, 1]",
        ));
    }
    if spec.expiry.val() < 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "expiry must be non-negative",
        ));
    }
    let s = spec.quantity1 * spec.spot1;
    let x = spec.quantity2 * spec.spot2;
    if !s.all_lanes_finite() || !x.all_lanes_finite() || s.val() <= 0. || x.val() <= 0. {
        return Err(PartialLookbackMargrabeError::NumericalFailure(
            "unrepresentable American Margrabe notional",
        ));
    }
    Ok((s, x))
}

/// Cancellation-safe composite variance rate and total variance:
/// $\sigma_M^2 = (\sigma_1 - \sigma_2)^2 + 2(1 - \rho)\sigma_1\sigma_2$ for $\rho \ge 0$,
/// and $(\sigma_1 + \sigma_2)^2 - 2(1 + \rho)\sigma_1\sigma_2$ for $\rho < 0$.
#[inline]
fn composite_variance<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
) -> Result<(T, T), PartialLookbackMargrabeError> {
    let (v1, v2, rho) = (spec.vol1, spec.vol2, spec.correlation);
    let rate = if rho.val() >= 0.0 {
        let diff = v1 - v2;
        diff * diff + (T::one() - rho) * v1 * v2 * 2.0
    } else {
        let sum = v1 + v2;
        sum * sum - (T::one() + rho) * v1 * v2 * 2.0
    };
    let total = rate * spec.expiry;
    if !rate.all_lanes_finite() || !total.all_lanes_finite() || rate.val() < 0. {
        return Err(PartialLookbackMargrabeError::NumericalFailure(
            "unrepresentable American Margrabe variance",
        ));
    }
    Ok((rate, total))
}

/// The better of European holding and optimal deterministic exercise.
/// At zero composite volatility this is the exact American value.
fn margrabe_exercise_bounds<T: Real>(spec: &AmericanMargrabeSpec<T>, s: T, x: T, vol: T) -> (T, T) {
    let (div_yield1, div_yield2, expiry) = (spec.div_yield1, spec.div_yield2, spec.expiry);
    let pv_at =
        |t: T| (s * (-div_yield1 * t).exp() - x * (-div_yield2 * t).exp()).max_val(T::zero());
    let intrinsic = (s - x).max_val(T::zero());
    let euro = if vol.val() == 0. {
        pv_at(expiry)
    } else {
        black_scholes_price(s, x, vol, expiry, div_yield2, div_yield1, true).max_val(pv_at(expiry))
    };
    let mut best = intrinsic.max_val(euro);
    let q1 = div_yield1.val();
    let q2 = div_yield2.val();
    // Interior strict maximum of g(t) occurs when g''(t*) = (q1 - q2) * q1 * S * exp(-q1*t*) < 0,
    // i.e. q2 < q1 < 0 (double-boundary deterministic limit) or 0 < q1 < q2.
    if (q1 - q2).abs() > 42.0 * f64::EPSILON * q1.abs().max(q2.abs()).max(1.0)
        && q1 * (q1 - q2) < 0.0
    {
        let ratio = (div_yield1 * s) / (div_yield2 * x);
        if ratio.val() > 0.0 {
            let t_star = ratio.ln() / (div_yield1 - div_yield2);
            if t_star.val() > 0.0 && t_star.val() < expiry.val() {
                best = best.max_val(pv_at(t_star));
            }
        }
    }
    (best, euro)
}

#[derive(Clone, Copy)]
enum DoubleBoundarySolver {
    QdFp(QdFpScheme),
    QdPlus(QdPlusConfig),
}

impl DoubleBoundarySolver {
    fn solve<T: Real>(
        self,
        spec: &QdAmericanSpec<T>,
    ) -> Result<QdAmericanResult<T>, QdAmericanError> {
        match self {
            Self::QdFp(scheme) => price_qd_fp_american(spec, scheme, QdFpEquation::Auto),
            Self::QdPlus(config) => price_qd_plus_american(spec, config),
        }
    }
}

#[inline]
fn is_double_boundary_regime<T: Real>(spec: &AmericanMargrabeSpec<T>) -> bool {
    spec.div_yield1.val() < 0.0 && spec.div_yield2.val() < spec.div_yield1.val()
}

enum DualPutOutcome<T: Real> {
    Solved {
        dual_spec: QdAmericanSpec<T>,
        result: QdAmericanResult<T>,
    },
    DeterministicFallback {
        price: T,
        european_price: T,
    },
}

/// Solves the McDonald--Schroeder unit-strike dual American put
/// $C(S, X, q_2, q_1, \sigma_M, T) = S \, P(X/S, 1, q_1, q_2, \sigma_M, T)$,
/// using exercise bounds if the low-volatility double-boundary iteration fails.
fn solve_unit_dual_put_with_fallback<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
    s: T,
    x: T,
    composite_vol: T,
    solver: DoubleBoundarySolver,
) -> Result<DualPutOutcome<T>, PartialLookbackMargrabeError> {
    let dual_spec = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: x / s,
        strike: T::one(),
        rate: spec.div_yield1,
        div_yield: spec.div_yield2,
        vol: composite_vol,
        expiry: spec.expiry,
    };
    match solver.solve(&dual_spec) {
        Ok(result) => Ok(DualPutOutcome::Solved { dual_spec, result }),
        Err(QdAmericanError::NumericalFailure(_))
            if is_double_boundary_regime(spec)
                && composite_vol.val() * spec.expiry.val().sqrt() < 1e-2 =>
        {
            let (price, european_price) = margrabe_exercise_bounds(spec, s, x, composite_vol);
            Ok(DualPutOutcome::DeterministicFallback {
                price,
                european_price,
            })
        }
        Err(err) => Err(map_qd_american_error(err)),
    }
}

fn solve_american_margrabe_double_boundary_report<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
    solver: DoubleBoundarySolver,
) -> Result<AmericanMargrabeDoubleBoundaryReport<T>, PartialLookbackMargrabeError> {
    TapeScope::rollback_on_err(|| {
        let (s, x) = checked_margrabe_notionals(spec)?;
        if !is_double_boundary_regime(spec) {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "double-boundary American Margrabe regime requires div_yield2 < div_yield1 < 0",
            ));
        }

        let intrinsic = (s - x).max_val(T::zero());
        let terminal_upper_ratio = spec.div_yield2 / spec.div_yield1;
        let (var_rate, variance) = composite_variance(spec)?;

        if spec.expiry.val() == 0.0 {
            let composite_vol = if var_rate.val() == 0. {
                T::zero()
            } else {
                var_rate.sqrt()
            };
            return Ok(AmericanMargrabeDoubleBoundaryReport {
                price: intrinsic,
                european_price: intrinsic,
                early_exercise_premium: T::zero(),
                composite_vol,
                expiry: spec.expiry,
                critical_horizon: None,
                tau_nodes: vec![T::zero(), T::zero()],
                lower_ratio_boundary_nodes: vec![T::one(), T::one()],
                upper_ratio_boundary_nodes: vec![terminal_upper_ratio, terminal_upper_ratio],
                dual_boundary: None,
                terminal_upper_ratio,
            });
        }

        if variance.val() == 0. {
            let (price, european_price) = margrabe_exercise_bounds(spec, s, x, T::zero());
            let early_exercise_premium = (price - european_price).max_val(T::zero());
            return Ok(AmericanMargrabeDoubleBoundaryReport {
                price,
                european_price,
                early_exercise_premium,
                composite_vol: T::zero(),
                expiry: spec.expiry,
                critical_horizon: None,
                tau_nodes: vec![T::zero(), spec.expiry],
                lower_ratio_boundary_nodes: vec![T::one(), T::one()],
                upper_ratio_boundary_nodes: vec![terminal_upper_ratio, terminal_upper_ratio],
                dual_boundary: None,
                terminal_upper_ratio,
            });
        }

        let composite_vol = var_rate.sqrt();
        let (dual_spec, dual_res) =
            match solve_unit_dual_put_with_fallback(spec, s, x, composite_vol, solver)? {
                DualPutOutcome::Solved { dual_spec, result } => (dual_spec, result),
                DualPutOutcome::DeterministicFallback {
                    price,
                    european_price,
                } => {
                    let early_exercise_premium = (price - european_price).max_val(T::zero());
                    return Ok(AmericanMargrabeDoubleBoundaryReport {
                        price,
                        european_price,
                        early_exercise_premium,
                        composite_vol,
                        expiry: spec.expiry,
                        critical_horizon: None,
                        tau_nodes: Vec::new(),
                        lower_ratio_boundary_nodes: Vec::new(),
                        upper_ratio_boundary_nodes: Vec::new(),
                        dual_boundary: None,
                        terminal_upper_ratio,
                    });
                }
            };

        let price = (s * dual_res.price).max_val(intrinsic);
        let european_price = (s * dual_res.european_price).max_val(T::zero());
        let early_exercise_premium = (price - european_price).max_val(T::zero());
        // The double-boundary profile [b_l(tau), b_u(tau)] and critical horizon tau* are
        // independent of the spot ratio X/S; if X/S underflows to zero in `qd_american`,
        // recover the exact double-boundary representation at unit dual spot.
        let boundary_res = if dual_res.boundary.double_boundary_node_pairs().is_some() {
            dual_res
        } else {
            let unit_spot_spec = QdAmericanSpec {
                spot: T::one(),
                ..dual_spec
            };
            solver
                .solve(&unit_spot_spec)
                .map_err(map_qd_american_error)?
        };
        let (bl_dual_nodes, bu_dual_nodes) = boundary_res
            .boundary
            .double_boundary_node_pairs()
            .ok_or(PartialLookbackMargrabeError::NumericalFailure(
                "expected double-boundary representation in q2 < q1 < 0 regime",
            ))?;
        let mut lower_ratio_boundary_nodes = Vec::with_capacity(bu_dual_nodes.len());
        let mut upper_ratio_boundary_nodes = Vec::with_capacity(bl_dual_nodes.len());
        for (&bl_d, &bu_d) in bl_dual_nodes.iter().zip(&bu_dual_nodes) {
            if bl_d.val() <= 0.0 || bu_d.val() <= 0.0 {
                return Err(PartialLookbackMargrabeError::NumericalFailure(
                    "non-positive dual double-boundary node",
                ));
            }
            lower_ratio_boundary_nodes.push(T::one() / bu_d);
            upper_ratio_boundary_nodes.push(T::one() / bl_d);
        }

        let critical_horizon = boundary_res.boundary.critical_horizon();
        let tau_nodes = boundary_res.boundary.tau_nodes.clone();
        Ok(AmericanMargrabeDoubleBoundaryReport {
            price,
            european_price,
            early_exercise_premium,
            composite_vol,
            expiry: spec.expiry,
            critical_horizon,
            tau_nodes,
            lower_ratio_boundary_nodes,
            upper_ratio_boundary_nodes,
            dual_boundary: Some(boundary_res.boundary),
            terminal_upper_ratio,
        })
    })
}

/// Prices a double-boundary American Margrabe exchange option ($q_2 < q_1 < 0$)
/// using Andersen--Lake `QD-FP` (`QdFpScheme::Accurate`) and returns the full
/// boundary, European bound, early-exercise premium, and critical horizon report.
pub fn price_american_margrabe_double_boundary_report<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
) -> Result<AmericanMargrabeDoubleBoundaryReport<T>, PartialLookbackMargrabeError> {
    solve_american_margrabe_double_boundary_report(
        spec,
        DoubleBoundarySolver::QdFp(QdFpScheme::Accurate),
    )
}

/// Prices a double-boundary American Margrabe exchange option ($q_2 < q_1 < 0$)
/// using Andersen--Lake `QD-FP` with an explicit [`QdFpScheme`].
pub fn price_american_margrabe_double_boundary_report_with_scheme<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
    scheme: QdFpScheme,
) -> Result<AmericanMargrabeDoubleBoundaryReport<T>, PartialLookbackMargrabeError> {
    solve_american_margrabe_double_boundary_report(spec, DoubleBoundarySolver::QdFp(scheme))
}

/// Prices a double-boundary American Margrabe exchange option ($q_2 < q_1 < 0$)
/// using Li (2009) `QD+` with an explicit [`QdPlusConfig`].
pub fn price_american_margrabe_double_boundary_report_qd_plus<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
    config: QdPlusConfig,
) -> Result<AmericanMargrabeDoubleBoundaryReport<T>, PartialLookbackMargrabeError> {
    solve_american_margrabe_double_boundary_report(spec, DoubleBoundarySolver::QdPlus(config))
}

/// Prices an American Margrabe exchange option (`AnalyticAmericanMargrabeEngine`)
/// using the chosen pricing model, automatically routing the double-boundary
/// regime ($q_2 < q_1 < 0$) through Andersen--Lake coupled `QD-FP` / `QD+`.
pub fn price_american_margrabe_with_model<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
    model: AmericanMargrabeModel,
) -> Result<T, PartialLookbackMargrabeError> {
    TapeScope::rollback_on_err(|| {
        let (s, x) = checked_margrabe_notionals(spec)?;
        let intrinsic = (s - x).max_val(T::zero());

        if spec.expiry.val() == 0.0 {
            return Ok(intrinsic);
        }

        let (var_rate, variance) = composite_variance(spec)?;
        if variance.val() == 0. {
            return Ok(margrabe_exercise_bounds(spec, s, x, T::zero()).0);
        }
        // For 0 < q1 < q2 the QD-FP kernels can underflow. Optional sampling
        // bounds the error per unit of S by sqrt(variance / (2π)), below 6e-9.
        if model == AmericanMargrabeModel::QdFp
            && variance.val() < f64::EPSILON
            && spec.div_yield1.val() > 0.
            && spec.div_yield1.val() < spec.div_yield2.val()
        {
            return Ok(margrabe_exercise_bounds(spec, s, x, var_rate.sqrt()).0);
        }

        // When holding dominates exercise, price the European claim directly.
        // Forming X/S first can perturb ATM moneyness at tiny positive variance.
        if spec.div_yield1.val() <= 0. && spec.div_yield1.val() <= spec.div_yield2.val() {
            let euro = black_scholes_price(
                s,
                x,
                var_rate.sqrt(),
                spec.expiry,
                spec.div_yield2,
                spec.div_yield1,
                true,
            );
            return Ok(euro.max_val(intrinsic));
        }

        let is_double_boundary = is_double_boundary_regime(spec);
        let price_via_unit_dual_put =
            |solver: DoubleBoundarySolver| match solve_unit_dual_put_with_fallback(
                spec,
                s,
                x,
                var_rate.sqrt(),
                solver,
            )? {
                DualPutOutcome::Solved { result, .. } => Ok((s * result.price).max_val(intrinsic)),
                DualPutOutcome::DeterministicFallback { price, .. } => Ok(price),
            };

        match model {
            AmericanMargrabeModel::QuantLibBjerksundStensland if !is_double_boundary => {
                Ok(quantlib_bjerksund_stensland_call(
                    s,
                    x,
                    spec.div_yield2,
                    spec.div_yield1,
                    variance,
                    spec.expiry,
                ))
            }
            AmericanMargrabeModel::BjerksundStensland2002 if !is_double_boundary => {
                Ok(BjerksundStensland2002Engine::price(
                    s,
                    x,
                    spec.div_yield2,
                    spec.div_yield1,
                    var_rate.sqrt(),
                    spec.expiry,
                    true,
                )
                .max_val(intrinsic))
            }
            AmericanMargrabeModel::QuantLibBjerksundStensland
            | AmericanMargrabeModel::BjerksundStensland2002
            | AmericanMargrabeModel::QdFp => {
                price_via_unit_dual_put(DoubleBoundarySolver::QdFp(QdFpScheme::Accurate))
            }
            AmericanMargrabeModel::QdPlus => {
                price_via_unit_dual_put(DoubleBoundarySolver::QdPlus(QdPlusConfig::default()))
            }
        }
    })
}

/// Prices an American Margrabe exchange option (`AnalyticAmericanMargrabeEngine`)
/// to exchange `quantity2 * spot2` for `quantity1 * spot1` via numeraire reduction
/// (Bjerksund--Stensland in single-boundary regimes and Andersen--Lake coupled `QD-FP`
/// in the double-boundary regime $q_2 < q_1 < 0$).
pub fn price_american_margrabe<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
) -> Result<T, PartialLookbackMargrabeError> {
    price_american_margrabe_with_model(spec, AmericanMargrabeModel::QuantLibBjerksundStensland)
}
