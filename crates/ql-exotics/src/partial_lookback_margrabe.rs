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
use crate::lookback::{
    locked_floating_payoff, price_fixed_lookback_continuous, price_floating_lookback_continuous,
};
use crate::qd_american::{
    QdAmericanError, QdAmericanResult, QdAmericanSpec, QdExerciseBoundary, QdFpEquation,
    QdFpScheme, QdPlusConfig, price_qd_fp_american, price_qd_plus_american,
};
use ql_ad::{Real, TapeScope, ift_lift_1d};
use ql_instruments::{BjerksundStensland2002Engine, OptionType, deterministic_american_price};
use ql_math::{bivariate_normal_cdf, scaled_bivariate_normal_cdf, scaled_math::log_ratio};
use ql_vol::{black_scholes_price, black76_price_with_difference};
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
    #[error("Lookback or American exchange numerical failure: {0}")]
    NumericalFailure(&'static str),
}

fn small_carry(x_abs: f64, exp_rate_max: f64) -> bool {
    x_abs < 0.025 && x_abs * exp_rate_max.max(1.) < 0.15
}

// The numerator vanishes at x=0. Integrate its derivative on [0,x]
// in place of dividing differences of O(1) terms by a small x.
fn carry_quotient<T: Real>(x: T, slope: impl Fn(T) -> T) -> T {
    if x.val() == 0. && T::derivative_order() < 2 {
        return slope(x * 0.5);
    }
    let n = if x.val() == 0. && T::derivative_order() < 4 {
        2
    } else {
        8
    };
    let mut total = T::zero();
    for (u, w) in ql_math::quadrature::gauss_legendre(n).unit_interval() {
        total += slope(x * u) * w;
    }
    total
}

fn cdf_slope<T: Real>(x: T, gamma: T, h: T, c: T) -> T {
    let a = h + x * c;
    (gamma * x).exp() * (gamma * a.norm_cdf() + c * a.norm_pdf())
}

fn pair_slope<T: Real>(x: T, gamma: T, h: T, c: T, k: T, d: T) -> T {
    let (a, b) = (h + x * c, k + x * d);
    let (p, q) = (a.norm_cdf(), b.norm_cdf());
    (gamma * x).exp() * (p * (gamma * q + d * b.norm_pdf()) + c * a.norm_pdf() * q)
}

#[allow(clippy::too_many_arguments)]
fn bvn_slope<T: Real>(x: T, gamma: T, h: T, c: T, k: T, d: T, rho: T, complement: T) -> T {
    let (a, b) = (h + x * c, k + x * d);
    let p = bivariate_normal_cdf_with_complement(a, b, rho, complement);
    let da = c * a.norm_pdf();
    let db = d * b.norm_pdf();
    let slope = if complement.val() <= 0. {
        if rho.val() >= 0. {
            if a.val() <= b.val() { da } else { db }
        } else if (a + b).val() > 0. {
            da + db
        } else {
            T::zero()
        }
    } else {
        let f = |u, v| bvn_contrast_real(u, v, rho, complement);
        da * (f(h, k) + x * f(c, d)).norm_cdf() + db * (f(k, h) + x * f(d, c)).norm_cdf()
    };
    (gamma * x).exp() * (gamma * p + slope)
}

// Preserve the conditional argument when rho nearly equals ±1.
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

fn bivariate_normal_cdf_with_complement<T: Real>(a: T, b: T, rho: T, complement: T) -> T {
    if !a.val().is_finite() || !b.val().is_finite() || complement.val() <= 0. {
        return bivariate_normal_cdf(a, b, rho);
    }
    scaled_bivariate_normal_cdf(T::zero(), a, b, rho, complement.val())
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
    scaled_bivariate_normal_cdf(log_power, a, b, rho, s)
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

// For small deviations the bivariate formula subtracts terms on the scale
// of the full asset. Instead condition on the signed log extremum Y over
// the monitored window. In deviation units, with drift d and terminal
// adjustment b >= 0, reflection gives
// P(Y>y) = Phi(b+d−y) + exp(2dy) Phi(−y−b−d), y >= 0.
// Integrate the conditional Black delta against these tails. When b+d is
// positive, absorb the unrestricted terminal normal into a vanilla first.
#[allow(clippy::too_many_arguments)]
fn narrow_extremum<T: Real>(
    spot: T,
    strike: T,
    terminal_spot: T,
    multiplier: T,
    before: T,
    window: T,
    rate: T,
    dividend: T,
    vol: T,
    sign: f64,
) -> T {
    let inputs = [
        spot,
        strike,
        terminal_spot,
        multiplier,
        before,
        window,
        rate,
        dividend,
        vol,
    ];
    let deviation = vol.val() * window.val().sqrt();
    if T::needs_second_order()
        && !T::has_nested_derivatives()
        && deviation > 0.
        && deviation < f64::MIN_POSITIVE.sqrt()
    {
        // Normal argument curvatures can be O(1/v²), although the price
        // gamma is O(1/v). Differentiate in smaller price and carry units.
        let h = deviation.sqrt();
        let factors = [h, h, h, h, 1., 1., h, h, h];
        let scaled = std::array::from_fn(|i| {
            let mut x = ql_ad::Dual2::<9>::variable(inputs[i].val(), i);
            x.d1[i] = factors[i];
            x
        });
        let p = extremum_integral(scaled, sign);
        let w = ql_ad::ScaledJetCoeff::from_f64;
        return T::lift_jet2_fn(
            &inputs,
            p.val,
            |i| w(p.d1[i]) / factors[i],
            |i, j| w(p.d2[i][j]) / factors[i] / factors[j],
        );
    }
    extremum_integral(inputs, sign)
}

fn extremum_integral<T: Real>(inputs: [T; 9], sign: f64) -> T {
    let [
        spot,
        strike,
        terminal_spot,
        multiplier,
        before,
        window,
        rate,
        dividend,
        vol,
    ] = inputs;
    let c = T::from_f64;
    let carry = rate - dividend;
    let t = before + window;
    let root = window.sqrt();
    let width = if before.val() > 0. {
        before.sqrt() / root
    } else {
        T::zero()
    };
    let v = vol * root;
    let b = log_ratio(terminal_spot, spot) * sign / v;
    let d = (carry * window / v - v * 0.5) * sign;
    let m = b + d;
    let vanilla = |asset: T, time: T| {
        let start = multiplier * asset;
        let g = carry * time;
        let gap = asset.mul_add(multiplier, -strike);
        black76_price_with_difference(
            start * g.exp(),
            strike,
            start.mul_add(g.exp_m1(), gap),
            vol,
            time,
            (-rate * t).exp(),
            sign > 0.,
        )
    };
    let (base, side) = if m.val() >= 0. {
        (vanilla(terminal_spot, t), -1.)
    } else {
        (vanilla(spot, before), 1.)
    };
    let growth = carry * before;
    let cut = -((log_ratio(spot, strike) + multiplier.ln() + growth) / v
        + vol * before / root * 0.5)
        * sign;
    let rule = ql_math::quadrature::gauss_legendre(20);
    let integrate = |center: f64, step: f64, weight: &dyn Fn(T, T) -> T| {
        let lo = if step > 0. {
            (-center / step).max(-56.)
        } else {
            0.
        };
        let mut knots = vec![c(lo), c(56.)];
        for x in [
            -36., -24., -16., -10., -6., -3., 0., 3., 6., 10., 16., 24., 36.,
        ] {
            if x > lo {
                knots.push(c(x));
            }
        }
        // Split at the moving strike and on either side of a narrow CDF.
        for z in [-10., -5., 0., 5., 10.] {
            let x = (cut + width * z - center) / step;
            if lo < x.val() && x.val() < 56. {
                knots.push(x);
            }
        }
        knots.sort_by(|x, y| x.val().total_cmp(&y.val()));
        knots.dedup_by(|x, y| x.val() == y.val());
        let mut sum = T::zero();
        for p in knots.windows(2) {
            let half = (p[1] - p[0]) * 0.5;
            for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
                let x = p[0] + half * (1. + node);
                let y = x * step + center;
                let delta = if width.val() == 0. {
                    c(f64::from(y.val() > cut.val()))
                } else {
                    ((y - cut) / width).norm_cdf()
                };
                let forward = spot * (growth + v * y * sign - rate * t).exp();
                sum += forward * delta * weight(x, y) * half * (w * step.abs());
            }
        }
        sum
    };
    let direct = integrate(0., side, &|x, _| (m * side - x).norm_cdf());
    let image = if d.val() >= 0. {
        // Center the density before applying the Mills ratio, even when
        // d is very large compared with a standard deviation.
        let center = (d.val() - b.val()).max(0.);
        integrate(center, 1., &|x, y| {
            let density = if center > 0. {
                (x - ((d - b) - center)).norm_pdf() * (-b * d * 2.).exp()
            } else {
                (y - m).norm_pdf() * (-b * y * 2.).exp()
            };
            density * ql_math::normal_mills_ratio_ad(y + m)
        })
    } else {
        integrate(0., 1. / (-d.val()).max(1.), &|_, y| {
            (d * y * 2.).exp() * (-y - m).norm_cdf()
        })
    };
    base + v * (direct + image) * multiplier
}

/// Evaluates $E[e^{-r\tau} \max_{0 \le u \le \tau}(S_u / S_0)]$ (`is_call = true`) or
/// $E[e^{-r\tau} \min_{0 \le u \le \tau}(S_u / S_0)]$ (`is_call = false`) for $\tau > 0$
/// without intermediate `exp((r - q) * tau)` overflow or catastrophic cancellation.
fn unit_extremum_lookback_pv<T: Real>(r: T, q: T, vol: T, rem: T, is_call: bool) -> T {
    let eta_f64 = if is_call { 1.0 } else { -1.0 };
    let eta = T::from_f64(eta_f64);
    let carry = r - q;
    let v = vol * rem.sqrt();
    if v.val() < f64::EPSILON.sqrt() {
        let one = T::one();
        return if is_call {
            price_fixed_lookback_continuous(one, one, T::zero(), r, q, vol, rem, OptionType::Call)
        } else if carry.val() >= 0. {
            (-r * rem).exp()
                - price_fixed_lookback_continuous(one, one, one, r, q, vol, rem, OptionType::Put)
        } else {
            (-q * rem).exp()
                - price_floating_lookback_continuous(one, one, r, q, vol, rem, OptionType::Call)
        };
    }
    let x = carry * rem * 2.0 / (v * v);
    let e1_0 = v * 0.5;
    let e1 = e1_0 + v * x * 0.5;
    let e2 = e1 - v;
    let exp_rate_max = (0.5 * v.val() * v.val()).max(v.val());
    if small_carry(x.val().abs(), exp_rate_max) {
        let dr = (-r * rem).exp();
        let dq = (-q * rem).exp();
        let n1 = (eta * e1).norm_cdf();
        let n2 = (-eta * e2).norm_cdf();
        let z0 = eta * e1_0;
        let q_quotient = carry_quotient(x, |u0| {
            let t1 = cdf_slope(u0, v * v * 0.5, z0, eta * v * 0.5);
            let t2 = cdf_slope(u0, T::zero(), z0, -eta * v * 0.5);

            t1 - t2
        });
        dq * n1 + dr * n2 + dr * q_quotient
    } else {
        let t1_pv = exp_power_times_norm_cdf(-q * rem, eta * e1);
        let t2_pv = exp_power_times_norm_cdf(-r * rem, -eta * e2);
        t1_pv + t2_pv + (t1_pv - t2_pv) / x
    }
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
        // A unit clock keeps a finite total deviation when the annual
        // variance itself underflows or overflows.
        let t1 = spec.lookback_start / spec.expiry;
        let rem = (spec.expiry - spec.lookback_start) / spec.expiry;
        let t = T::one();
        let r = spec.rate * spec.expiry;
        let q = spec.div_yield * spec.expiry;
        let vol = spec.vol * spec.expiry.sqrt();

        let at_expiry = rem.val() == 0.;
        let at_start = t1.val() == 0.;

        // Zero-strike call: E[e^{-r T} (max_{t1 <= u <= T} S_u - K)_+] = S0 e^{-q t1} * unit_full(T - t1) - K e^{-r T}
        // for K -> 0+, preserving exact scale homogeneity and exact Dual/Dual2/TapeVar K-derivatives.
        if spec.option_type.is_call() && k.val() == 0.0 {
            if at_expiry {
                return require_finite_price(s0 * (-q).exp() - k * (-r).exp());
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
            return require_finite_price(s0 * (-q * t1).exp() * unit_full - k * (-r).exp());
        }

        // Deep-ITM / deep-OTM asymptotic check in plain f64 before any AD `ln()` or `s0 / k`
        // so tiny active `strike` or `spot` never overflows `1/x^2` in Dual/Dual2.
        let a_val = vol.val();
        let carry_val = (spec.rate.val() - spec.div_yield.val()) * spec.expiry.val();
        let log_s0 = s0.val().ln();
        let log_k = k.val().ln();
        let ls_val = log_ratio(s0.val(), k.val());
        let scale_log = log_s0
            .abs()
            .max(log_k.abs())
            .max(r.val().abs())
            .max(q.val().abs());
        let tail_z = (2.0 * (760.0 + scale_log + carry_val.abs()))
            .sqrt()
            .max(40.0);
        let asymp_bound = tail_z * a_val + carry_val.abs() + 0.5 * a_val * a_val;
        if ls_val > asymp_bound {
            if !spec.option_type.is_call() {
                return Ok(T::zero());
            }
            if at_expiry {
                return require_finite_price(s0 * (-q).exp() - k * (-r).exp());
            }
            let unit_max = unit_extremum_lookback_pv(r, q, vol, rem, true);
            return require_finite_price(s0 * (-q * t1).exp() * unit_max - k * (-r).exp());
        }
        if ls_val < -asymp_bound {
            if spec.option_type.is_call() {
                return Ok(T::zero());
            }
            if at_expiry {
                return require_finite_price(k * (-r).exp() - s0 * (-q).exp());
            }
            let unit_min = unit_extremum_lookback_pv(r, q, vol, rem, false);
            return require_finite_price(k * (-r).exp() - s0 * (-q * t1).exp() * unit_min);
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
        let tail = a_val * (80. + 0.5 * a_val);
        let direction = eta_f64 * carry_val;
        if direction * rem.val() > tail {
            // The ending level exceeds all pre-window prices outside
            // the supported Gaussian tail, so full monitoring is exact.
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
        if direction <= 0. && eta_f64 * ls_val + direction * t1.val() < -tail {
            return Ok(T::zero());
        }
        if a_val < f64::EPSILON.sqrt() {
            return require_finite_price(narrow_extremum(
                s0,
                k,
                s0,
                T::one(),
                t1,
                rem,
                r,
                q,
                vol,
                eta_f64,
            ));
        }
        let eta = T::from_f64(eta_f64);
        let carry = (spec.rate - spec.div_yield) * spec.expiry;
        let var_rate = vol * vol;
        let x = carry * 2.0 / var_rate;

        let a = vol;
        let u = vol * t1.sqrt();
        let v = vol * rem.sqrt();
        let c_u = t1.sqrt();
        let c_v = rem.sqrt();

        let ls = log_ratio(s0, k);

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

        let dr = (-r).exp();
        let dq = (-q).exp();

        let exp_rate_max =
            (0.5 * a.val() * a.val())
                .max(a.val())
                .max(if ls.val().abs() < 10.0 * a.val() {
                    ls.val().abs()
                } else {
                    0.0
                });
        let q_quotient = if small_carry(x.val().abs(), exp_rate_max) {
            carry_quotient(x, |u0| {
                let t3 = bvn_slope(
                    u0,
                    -ls,
                    eta * d1_0,
                    -eta * a * 0.5,
                    -eta * f1_0,
                    eta * u * 0.5,
                    rho1,
                    c_v,
                );
                let t4 = bvn_slope(
                    u0,
                    a * a * 0.5,
                    eta * e1_0,
                    eta * v * 0.5,
                    eta * d1_0,
                    eta * a * 0.5,
                    rho2,
                    c_u,
                );
                let t78 = pair_slope(
                    u0,
                    u * u * 0.5,
                    eta * f1_0,
                    eta * u * 0.5,
                    -eta * e2_0,
                    -eta * v * 0.5,
                );

                -t3 + t4 - t78
            })
        } else {
            let term3 = exp_power_times_bvn_cdf(
                -x * ls,
                eta * (d1 - x * a),
                eta * (-f1 + x * u),
                rho1,
                c_v,
            );
            let term4 = exp_power_times_bvn_cdf(carry, eta * e1, eta * d1, rho2, c_u);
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
        // A unit clock keeps a finite total deviation when the annual
        // variance itself underflows or overflows.
        let t1 = spec.lookback_end / spec.expiry;
        let rem = (spec.expiry - spec.lookback_end) / spec.expiry;
        let t = T::one();
        let r = spec.rate * spec.expiry;
        let q = spec.div_yield * spec.expiry;
        let vol = spec.vol * spec.expiry.sqrt();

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
        let a_val = vol.val();
        let carry_val = (spec.rate.val() - spec.div_yield.val()) * spec.expiry.val();
        let log_s0 = s0.val().ln();
        let log_ext = eff_ext.val().ln();
        let ln_lam_val = lam.val().ln();
        let ls_val = log_ratio(s0.val(), eff_ext.val());
        let gap = (-lam.val()).mul_add(eff_ext.val(), s0.val());
        let signed_moneyness = eta_f64
            * if gap.abs() < s0.val() * 0.5 {
                -(-gap / s0.val()).ln_1p()
            } else {
                ls_val - ln_lam_val
            };
        let scale_log = log_s0
            .abs()
            .max(log_ext.abs())
            .max((log_ext + ln_lam_val).abs())
            .max(r.val().abs())
            .max(q.val().abs());
        let tail_z = (2.0 * (760.0 + scale_log + carry_val.abs()))
            .sqrt()
            .max(40.0);
        let asymp_bound = tail_z * a_val + carry_val.abs() + 0.5 * a_val * a_val;
        let carry = (spec.rate - spec.div_yield) * spec.expiry;
        let vanilla =
            || locked_floating_payoff(s0, eff_ext, lam, carry, vol, (-r).exp(), spec.option_type);
        let tail = a_val * (80. + 0.5 * a_val);
        if t1.val() == 0.
            || signed_moneyness > asymp_bound
            || eta_f64 * carry.val() * rem.val() < -tail
        {
            return require_finite_price(vanilla());
        }
        if signed_moneyness < -asymp_bound {
            return Ok(T::zero());
        }
        if signed_moneyness + eta_f64 * carry.val() > tail {
            // The terminal payment is in the money even at the historical
            // strike. Each improvement earns lambda times the fixed payoff.
            let side = if spec.option_type.is_call() {
                OptionType::Put
            } else {
                OptionType::Call
            };
            let gain = price_fixed_lookback_continuous(s0, eff_ext, eff_ext, r, q, vol, t1, side);
            return require_finite_price(vanilla() + lam * gain * (-r * rem).exp());
        }
        let full_period = rem.val() == 0.;
        if full_period && lam.val() == 1. && !lam.has_nonzero_derivative_lanes() {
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

        if a_val < f64::EPSILON.sqrt() {
            // Under the share measure reverse time and exchange the rates.
            // The previous extremum is a separate terminal observation.
            return require_finite_price(narrow_extremum(
                s0, s0, eff_ext, lam, rem, t1, q, r, vol, -eta_f64,
            ));
        }
        let var_rate = vol * vol;
        let x = carry * 2.0 / var_rate;

        let a = vol;
        let ls = log_ratio(s0, eff_ext);
        let ln_lam = lam.ln();
        let g1 = ln_lam / a;

        let d1_0 = ls / a + a * 0.5;
        let d1 = d1_0 + a * x * 0.5;
        let d2 = d1 - a;

        let n1 = (eta * (d1 - g1)).norm_cdf();
        let n2 = (eta * (d2 - g1)).norm_cdf();
        let dr = (-r).exp();
        let dq = (-q).exp();

        if full_period {
            // Full-period fractional floating lookback (t1 == T, arbitrary valid lambda).
            let exp_rate_max = (0.5 * a.val() * a.val() + ln_lam.val().abs())
                .max(a.val())
                .max(if eta_f64 * ls.val() > 10.0 * a.val() {
                    0.0
                } else {
                    ls.val().abs()
                });
            let q_quotient = if small_carry(x.val().abs(), exp_rate_max) {
                carry_quotient(x, |u0| {
                    // Since eta * g1 >= 0, min(eta*(-d1 + x*a), eta*(-d1 + x*a - g1)) = eta*(-d1 + x*a - g1).
                    let z0 = -eta * (d1_0 + g1);
                    let t3 = cdf_slope(u0, -ls, z0, eta * a * 0.5);
                    let t4 = cdf_slope(u0, a * a * 0.5 + ln_lam, z0, -eta * a * 0.5);

                    t3 - t4
                })
            } else {
                let term3 = exp_power_times_norm_cdf(-x * ls, eta * (-d1 + x * a - g1));
                let term4 = exp_power_times_norm_cdf(carry + x * ln_lam, -eta * (d1 + g1));
                (term3 - term4) / x
            };
            let price = eta * (s0 * dq * n1 - lam * eff_ext * dr * n2 + s0 * dr * lam * q_quotient);
            return clamp_non_negative_finite(price);
        }

        let u = vol * t1.sqrt();
        let v = vol * rem.sqrt();
        let c_u = t1.sqrt();
        let c_v = rem.sqrt();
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
        let q_quotient = if small_carry(x.val().abs(), exp_rate_max) {
            carry_quotient(x, |u0| {
                let t3 = bvn_slope(
                    u0,
                    -ls,
                    -eta * f1_0,
                    eta * u * 0.5,
                    -eta * (d1_0 + g1),
                    eta * a * 0.5,
                    rho1,
                    c_v,
                );
                let t4 = bvn_slope(
                    u0,
                    a * a * 0.5 + ln_lam,
                    -eta * (d1_0 + g1),
                    -eta * a * 0.5,
                    eta * (e1_0 + g2),
                    eta * v * 0.5,
                    rho2,
                    c_u,
                );
                let t78 = pair_slope(
                    u0,
                    u * u * 0.5,
                    eta * (e2_0 - g2),
                    eta * v * 0.5,
                    -eta * f1_0,
                    -eta * u * 0.5,
                );

                t3 - t4 - t78
            })
        } else {
            let term3 = exp_power_times_bvn_cdf(
                -x * ls,
                eta * (-f1 + x * u),
                eta * (-d1 + x * a - g1),
                rho1,
                c_v,
            );
            let term4 = exp_power_times_bvn_cdf(
                carry + x * ln_lam,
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

fn finite_exchange<T: Real>(value: T) -> Result<T, PartialLookbackMargrabeError> {
    if value.all_lanes_finite() {
        Ok(value)
    } else {
        Err(PartialLookbackMargrabeError::NumericalFailure(
            "unrepresentable American Margrabe result",
        ))
    }
}

fn composite_risk<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
) -> Result<(T, T), PartialLookbackMargrabeError> {
    let vol = finite_exchange(ql_math::correlated_difference_std_dev(
        spec.vol1,
        spec.vol2,
        spec.correlation,
    ))?;
    Ok((vol, finite_exchange(vol * spec.expiry * vol)?))
}

/// The better of European holding and optimal deterministic exercise.
/// At zero composite volatility this is the exact American value.
fn margrabe_exercise_bounds<T: Real>(spec: &AmericanMargrabeSpec<T>, s: T, x: T, vol: T) -> (T, T) {
    let (div_yield1, div_yield2, expiry) = (spec.div_yield1, spec.div_yield2, spec.expiry);
    let terminal =
        (s * (-div_yield1 * expiry).exp() - x * (-div_yield2 * expiry).exp()).max_val(T::zero());
    let euro = if vol.val() == 0. {
        terminal
    } else {
        black_scholes_price(s, x, vol, expiry, div_yield2, div_yield1, true).max_val(terminal)
    };
    let best = deterministic_american_price(s, x, div_yield2, div_yield1, expiry, true);
    ((s - x).max_val(T::zero()).max_val(euro).max_val(best), euro)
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
        let terminal_upper_ratio = finite_exchange(spec.div_yield2 / spec.div_yield1)?;
        let (composite_vol, variance) = composite_risk(spec)?;

        if variance.val() == 0. {
            let (price, european_price) = if spec.expiry.val() == 0. {
                (intrinsic, intrinsic)
            } else {
                margrabe_exercise_bounds(spec, s, x, composite_vol)
            };
            return Ok(AmericanMargrabeDoubleBoundaryReport {
                price: finite_exchange(price)?,
                european_price: finite_exchange(european_price)?,
                early_exercise_premium: finite_exchange(
                    (price - european_price).max_val(T::zero()),
                )?,
                composite_vol,
                expiry: spec.expiry,
                critical_horizon: None,
                tau_nodes: vec![T::zero(), spec.expiry],
                lower_ratio_boundary_nodes: vec![T::one(), T::one()],
                upper_ratio_boundary_nodes: vec![terminal_upper_ratio, terminal_upper_ratio],
                dual_boundary: None,
                terminal_upper_ratio,
            });
        }

        let (dual_spec, dual_res) =
            match solve_unit_dual_put_with_fallback(spec, s, x, composite_vol, solver)? {
                DualPutOutcome::Solved { dual_spec, result } => (dual_spec, result),
                DualPutOutcome::DeterministicFallback {
                    price,
                    european_price,
                } => {
                    let early_exercise_premium = (price - european_price).max_val(T::zero());
                    return Ok(AmericanMargrabeDoubleBoundaryReport {
                        price: finite_exchange(price)?,
                        european_price: finite_exchange(european_price)?,
                        early_exercise_premium: finite_exchange(early_exercise_premium)?,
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

        let price = finite_exchange(s * dual_res.price)?.max_val(intrinsic);
        let european_price = finite_exchange(s * dual_res.european_price)?.max_val(T::zero());
        let early_exercise_premium = finite_exchange((price - european_price).max_val(T::zero()))?;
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
            lower_ratio_boundary_nodes.push(finite_exchange(T::one() / bu_d)?);
            upper_ratio_boundary_nodes.push(finite_exchange(T::one() / bl_d)?);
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

        let (vol, variance) = composite_risk(spec)?;
        if variance.val() == 0. {
            return finite_exchange(margrabe_exercise_bounds(spec, s, x, vol).0);
        }
        // For 0 < q1 < q2 the QD-FP kernels can underflow. Optional sampling
        // bounds the error per unit of S by sqrt(variance / (2π)), below 6e-9.
        if model == AmericanMargrabeModel::QdFp
            && variance.val() < f64::EPSILON
            && spec.div_yield1.val() > 0.
            && spec.div_yield1.val() < spec.div_yield2.val()
        {
            return finite_exchange(margrabe_exercise_bounds(spec, s, x, vol).0);
        }

        // When holding dominates exercise, price the European claim directly.
        // Forming X/S first can perturb ATM moneyness at tiny positive variance.
        if spec.div_yield1.val() <= 0. && spec.div_yield1.val() <= spec.div_yield2.val() {
            let euro = black_scholes_price(
                s,
                x,
                vol,
                spec.expiry,
                spec.div_yield2,
                spec.div_yield1,
                true,
            );
            return Ok(finite_exchange(euro)?.max_val(intrinsic));
        }

        let is_double_boundary = is_double_boundary_regime(spec);
        let price_via_unit_dual_put =
            |solver: DoubleBoundarySolver| match solve_unit_dual_put_with_fallback(
                spec, s, x, vol, solver,
            )? {
                DualPutOutcome::Solved { result, .. } => {
                    Ok(finite_exchange(s * result.price)?.max_val(intrinsic))
                }
                DualPutOutcome::DeterministicFallback { price, .. } => finite_exchange(price),
            };

        match model {
            AmericanMargrabeModel::QuantLibBjerksundStensland if !is_double_boundary => {
                finite_exchange(quantlib_bjerksund_stensland_call(
                    s,
                    x,
                    spec.div_yield2,
                    spec.div_yield1,
                    variance,
                    spec.expiry,
                ))
            }
            AmericanMargrabeModel::BjerksundStensland2002 if !is_double_boundary => {
                finite_exchange(
                    BjerksundStensland2002Engine::price(
                        s,
                        x,
                        spec.div_yield2,
                        spec.div_yield1,
                        vol,
                        spec.expiry,
                        true,
                    )
                    .max_val(intrinsic),
                )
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
