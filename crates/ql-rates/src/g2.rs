use crate::quadrature::gauss_legendre;
use crate::swaption::{BermudanSwaption, EuropeanSwaption};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;

#[inline]
fn g2_quotient_primal(a: f64, b: f64) -> f64 {
    if b.is_normal() && (1.0 / b).is_normal() {
        let p = a * (1.0 / b);
        if a == 0.0 || p.is_normal() {
            return p;
        }
    }
    a / b
}

// Match reciprocal/multiply primals without forming reciprocal derivative lanes.
#[inline]
fn quotient<T: Real>(numerator: T, denominator: T) -> T {
    let target = g2_quotient_primal(numerator.val(), denominator.val());
    let q = numerator / denominator;
    if q.val().to_bits() == target.to_bits() || !target.is_finite() || !q.val().is_finite() {
        q
    } else {
        q + (target - q.val())
    }
}

// Compile-time Maclaurin coefficients; no factorial work in the hot paths.
const INV_FACTORIAL: [f64; 27] = {
    let mut c = [1.0; 27];
    let mut n = 2;
    while n < c.len() {
        c[n] = c[n - 1] / n as f64;
        n += 1;
    }
    c
};
const DECAY_RATIO_COEFFS: [f64; 25] = {
    let mut c = [1.0; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 1) as f64;
        n += 1;
    }
    c
};

fn lift_series<T: Real>(x: T, value: f64, coefficients: &[f64]) -> T {
    let second_order = T::needs_second_order();
    if !second_order && !x.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let (mut first, mut second) = (0.0, 0.0);
    for n in (1..coefficients.len()).rev() {
        first = first * x.val() + n as f64 * coefficients[n];
        if second_order && n >= 2 {
            second = second * x.val() + (n * (n - 1)) as f64 * coefficients[n];
        }
    }
    if !second_order {
        T::from_f64(value) + (x - x.val()) * first
    } else {
        T::lift_jet2(
            &[x],
            value,
            &ql_ad::Jet2Term {
                grad: [ql_ad::ScaledJetCoeff::from_f64(first)],
                hess: [[ql_ad::ScaledJetCoeff::from_f64(second)]],
            },
        )
    }
}

fn lift_kernel2<T: Real>(
    x: T,
    y: T,
    scalar: fn(f64, f64) -> f64,
    first: fn(ql_ad::Dual<2>, ql_ad::Dual<2>) -> ql_ad::Dual<2>,
    second: fn(ql_ad::Dual2<2>, ql_ad::Dual2<2>) -> ql_ad::Dual2<2>,
) -> T {
    let (x0, y0) = (x.val(), y.val());
    let value = scalar(x0, y0);
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() && !y.has_nonzero_derivative_lanes() {
            return T::from_f64(value);
        }
        let jet = first(ql_ad::Dual::variable(x0, 0), ql_ad::Dual::variable(y0, 1));
        T::from_f64(value) + (x - x0) * jet.d[0] + (y - y0) * jet.d[1]
    } else {
        let jet = second(ql_ad::Dual2::variable(x0, 0), ql_ad::Dual2::variable(y0, 1));
        T::lift_jet2(
            &[x, y],
            value,
            &ql_ad::Jet2Term {
                grad: jet.d1.map(ql_ad::ScaledJetCoeff::from_f64),
                hess: jet.d2.map(|row| row.map(ql_ad::ScaledJetCoeff::from_f64)),
            },
        )
    }
}

// Carry the rounding residual through (a * (hi + lo) + b) / c. The
// downward recurrence otherwise accumulates more than a few ulps at x=32.
fn moment_step(a: f64, hi: f64, lo: f64, b: f64, c: f64) -> (f64, f64) {
    let product = a * hi;
    let sum = product + b;
    let z = sum - product;
    let error = (product - (sum - z)) + (b - z);
    let tail = a.mul_add(hi, -product) + a * lo + error;
    let q = sum / c;
    let r = ((-q).mul_add(c, sum) + tail) / c;
    let value = q + r;
    (value, (q - value) + r)
}

// M_m(x) = integral_0^1 w^m exp(-x*w) dw, |x| <= 32. Two extra
// moments give exact local derivatives M'_m = -M_(m+1), M''_m = M_(m+2).
fn exponential_moment_values(x: f64) -> [f64; 28] {
    let ex = (-x).exp();
    let mut moments = [0.0; 28];
    let split = if x < 0.0 { (-x) as usize } else { 0 }.min(27);
    if x < 0.0 {
        moments[0] = -(-x).exp_m1() / x;
        let mut lo = 0.0;
        for m in 1..=split {
            (moments[m], lo) = moment_step(m as f64, moments[m - 1], lo, -ex, x);
        }
        if split == 27 {
            return moments;
        }
    }
    // Expansion about w=1. Its 96-term relative tail at |x|=32 is <1e-33;
    // for negative x the upward/downward split keeps each recurrence stable.
    let (mut top, mut lo) = (1.0, 0.0);
    for k in (1..=96).rev() {
        let d = (28 + k) as f64;
        (top, lo) = moment_step(x, top, lo, d, d);
    }
    (moments[27], lo) = moment_step(ex, top, lo, 0.0, 28.0);
    let stop = if x < 0.0 { split + 1 } else { 0 };
    for m in (stop + 1..=27).rev() {
        (moments[m - 1], lo) = moment_step(x, moments[m], lo, ex, m as f64);
    }
    moments
}

fn local_moment_jets<T: Real>(x: T) -> [T; 26] {
    let moments = exponential_moment_values(x.val());
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() {
            return std::array::from_fn(|m| T::from_f64(moments[m]));
        }
        let dx = x - x.val();
        std::array::from_fn(|m| T::from_f64(moments[m]) - dx * moments[m + 1])
    } else {
        std::array::from_fn(|m| {
            T::lift_jet2(
                &[x],
                moments[m],
                &ql_ad::Jet2Term {
                    grad: [ql_ad::ScaledJetCoeff::from_f64(-moments[m + 1])],
                    hess: [[ql_ad::ScaledJetCoeff::from_f64(moments[m + 2])]],
                },
            )
        })
    }
}

// E(-x) = integral_0^1 exp(-x u) du, including both jets at zero.
pub(crate) fn decay_ratio<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        // Retain the original scalar division/Horner order for the primal.
        let mut p = 1.0;
        for n in (2..=25).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p, &DECAY_RATIO_COEFFS)
    } else {
        -(-x).exp_m1() / x
    }
}
const DECAY_SQUARE_COEFFS: [f64; 37] = {
    let mut c = [0.0; 37];
    c[0] = 1.0 / 3.0;
    let (mut pow2, mut factorial, mut sign) = (4.0, 6.0, -1.0);
    let mut n = 1;
    while n < c.len() {
        pow2 *= 2.0;
        factorial *= (n + 3) as f64;
        c[n] = sign * ((pow2 - 2.0) / factorial);
        sign = -sign;
        n += 1;
    }
    c
};
pub(crate) fn integrated_decay_square<T: Real>(x: T) -> T {
    if x.val().abs() <= 1.0 {
        // Preserve the original power-sum primal, including coefficient rounding.
        let (mut power, mut sum) = (1.0, DECAY_SQUARE_COEFFS[0]);
        for &coefficient in &DECAY_SQUARE_COEFFS[1..] {
            power *= x.val();
            sum += power * coefficient;
        }
        lift_series(x, sum, &DECAY_SQUARE_COEFFS)
    } else {
        ((T::one() + (-x).exp_m1() * 2.0 / x - (-x * 2.0).exp_m1() / (x * 2.0)) / x) / x
    }
}

const Z_GH9: [f64; 9] = [
    -4.512745863399783,
    -3.20542900285647,
    -2.07684797867783,
    -1.0232556637891326,
    0.0,
    1.0232556637891326,
    2.07684797867783,
    3.20542900285647,
    4.512745863399783,
];
const W_GH9: [f64; 9] = [
    2.2345844007746583e-05,
    0.002789141321231769,
    0.04991640676521787,
    0.24409750289493945,
    0.40634920634920635,
    0.24409750289493945,
    0.04991640676521787,
    0.002789141321231769,
    2.2345844007746583e-05,
];

#[derive(Clone, Debug, PartialEq)]
pub struct BrigoMercurioG2TwistSwaptionSpec<T: Real = f64> {
    pub a: T,
    pub sigma: T,
    pub b: T,
    pub eta: T,
    pub rho: T,
    pub flat_zero_rate: T,
    pub option_expiry: T,
    pub swap_payment_times: Vec<T>,
    pub fixed_strike: T,
    pub notional: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoMercurioG2TwistSwaptionReport<T: Real = f64> {
    pub payer_swaption_pv: T,
    pub receiver_swaption_pv: T,
    pub underlying_swap_pv: T,
    pub payer_receiver_parity_error: T,
    pub sigma_x_expiry: T,
    pub sigma_y_expiry: T,
    pub terminal_factor_correlation: T,
    pub corr_xy_expiry: T,
    pub zero_rate_2y_10y_correlation: T,
    pub yield_twist_correlation: T,
    pub critical_y_star_at_mean: T,
}

pub fn price_brigo_mercurio_g2_twist_and_swaption<T: Real>(
    s: &BrigoMercurioG2TwistSwaptionSpec<T>,
) -> BrigoMercurioG2TwistSwaptionReport<T> {
    try_price_brigo_mercurio_g2_twist_and_swaption(s)
        .expect("valid G2 swaption inputs and converged critical root")
}

/// Checked G2 swaption with an analytical bracket for each critical factor.
pub fn try_price_brigo_mercurio_g2_twist_and_swaption<T: Real>(
    s: &BrigoMercurioG2TwistSwaptionSpec<T>,
) -> Result<BrigoMercurioG2TwistSwaptionReport<T>, &'static str> {
    if [
        s.a,
        s.sigma,
        s.b,
        s.eta,
        s.rho,
        s.flat_zero_rate,
        s.option_expiry,
        s.fixed_strike,
        s.notional,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || s.a.val() < 0.0
        || s.b.val() < 0.0
        || s.option_expiry.val() < 0.0
        || s.swap_payment_times.is_empty()
        || s.swap_payment_times
            .iter()
            .any(|t| !t.all_lanes_finite() || t.val() < s.option_expiry.val())
        || s.swap_payment_times
            .windows(2)
            .any(|w| w[1].val() <= w[0].val())
    {
        return Err("invalid G2 swaption inputs");
    }
    let a = s.a;
    let b = s.b;
    let sig = s.sigma.abs().max_val(T::from_f64(1e-8));
    let eta = s.eta.abs().max_val(T::from_f64(1e-8));
    let rho = s
        .rho
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));
    let t0 = s.option_expiry.max_val(T::from_f64(1e-6));
    let b_fn = |k: T, dt: T| G2PlusPlus::<T>::phi1(k * dt) * dt;
    let v_fn = |u: T| {
        let product =
            |x: T, y: T| G2PlusPlus::<T>::integrated_b_product(x * u, y * u, 1.0) * u * u * u;
        sig * sig * product(a, a)
            + eta * eta * product(b, b)
            + rho * sig * eta * product(a, b) * 2.0
    };
    let sx = (sig * sig * b_fn(a * 2.0, t0))
        .max_val(T::from_f64(1e-16))
        .sqrt();
    let sy = (eta * eta * b_fn(b * 2.0, t0))
        .max_val(T::from_f64(1e-16))
        .sqrt();
    let cxy = rho * sig * eta * b_fn(a + b, t0);
    let rxy = quotient(cxy, (sx * sy).max_val(T::from_f64(1e-16)))
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));
    let s1mr2 = (T::one() - rxy * rxy).max_val(T::from_f64(1e-12)).sqrt();
    let ba = b_fn(a, t0);
    let bb = b_fn(b, t0);
    let difference = |x: T, y: T| G2PlusPlus::<T>::b_difference(x * t0, y * t0, 1.0) * t0 * t0;
    let mux = -(sig * sig * ba * ba * 0.5 + rho * sig * eta * difference(a, b));
    let muy = -(eta * eta * bb * bb * 0.5 + rho * sig * eta * difference(b, a));
    let p0_t0 = (-s.flat_zero_rate * t0).exp();
    let n = s.swap_payment_times.len();
    let mut c_vec = Vec::with_capacity(n);
    let mut a_vec = Vec::with_capacity(n);
    let mut ba_vec = Vec::with_capacity(n);
    let mut bb_vec = Vec::with_capacity(n);
    let mut swap_pv = p0_t0;
    let mut prev_t = t0;
    let v_t0 = v_fn(t0);
    for (i, &ti) in s.swap_payment_times.iter().enumerate() {
        let dt = (ti - prev_t).max_val(T::from_f64(1e-6));
        prev_t = ti;
        let tau = (ti - t0).max_val(T::from_f64(1e-6));
        let p0_ti = (-s.flat_zero_rate * ti).exp();
        let ci = if i + 1 == n {
            T::one() + s.fixed_strike * dt
        } else {
            s.fixed_strike * dt
        };
        swap_pv -= ci * p0_ti;
        let ai = quotient(p0_ti, p0_t0) * (T::from_f64(0.5) * (v_fn(tau) - v_fn(ti) + v_t0)).exp();
        c_vec.push(ci);
        a_vec.push(ai);
        ba_vec.push(b_fn(a, tau));
        bb_vec.push(b_fn(b, tau));
    }
    if bb_vec
        .iter()
        .any(|b| !b.all_lanes_finite() || b.val() <= 0.0)
    {
        return Err("invalid G2 bond loadings");
    }
    let b_min = bb_vec.iter().map(|b| b.val()).fold(f64::INFINITY, f64::min);
    let solve_y_star = |xq: T| -> Result<(T, Vec<T>), &'static str> {
        let ca_ba_x: Vec<T> = (0..n)
            .map(|i| c_vec[i] * a_vec[i] * (-ba_vec[i] * xq).exp())
            .collect();
        if ca_ba_x
            .iter()
            .any(|c| !c.all_lanes_finite() || c.val() < 0.0)
        {
            return Err("negative or non-finite G2 cashflows");
        }
        let s0: f64 = ca_ba_x.iter().map(|c| c.val()).sum();
        if !s0.is_finite() || s0 <= 0.0 {
            return Err("invalid G2 critical-root scale");
        }
        let (lower, upper) = if s0 >= 1.0 {
            (0.0, s0.ln() / b_min + 1.0)
        } else {
            // A single cashflow reaches one at ln(c_i)/b_i. The largest
            // such root is a lower bound for the full positive sum.
            let lower = ca_ba_x
                .iter()
                .zip(&bb_vec)
                .filter(|(c, _)| c.val() > 0.0)
                .map(|(c, b)| c.val().ln() / b.val())
                .fold(f64::NEG_INFINITY, f64::max);
            (lower - 1.0, 0.0)
        };
        let f_scalar = |yv: f64| {
            if yv == 0.0 {
                return s0 - 1.0;
            }
            ca_ba_x
                .iter()
                .zip(&bb_vec)
                .filter(|(c, _)| c.val() > 0.0)
                .map(|(c, b)| (c.val().ln() - b.val() * yv).exp())
                .sum::<f64>()
                - 1.0
        };
        let root = brent_solve(f_scalar, lower, upper, 1e-12, 128)
            .map_err(|_| "G2 critical root did not converge")?;
        let residual_and_slope = |y: T| {
            let mut residual = -T::one();
            let mut slope = T::zero();
            for i in 0..n {
                let term = ca_ba_x[i] * (-bb_vec[i] * y).exp();
                residual += term;
                slope -= bb_vec[i] * term;
            }
            (residual, slope)
        };
        let mut y = T::from_f64(root);
        for _ in 0..3 {
            let (residual, slope) = residual_and_slope(y);
            if !residual.all_lanes_finite() || !slope.all_lanes_finite() || slope.val() >= 0.0 {
                return Err("invalid G2 critical-root slope");
            }
            y -= quotient(residual, slope);
        }
        let (residual, _) = residual_and_slope(y);
        if !y.all_lanes_finite() || !residual.all_lanes_finite() || residual.val().abs() > 1e-11 {
            return Err("G2 critical-root residual exceeds tolerance");
        }
        Ok((y, ca_ba_x))
    };
    let (y_star_mean, _) = solve_y_star(mux)?;
    let sy_s1mr2 = sy * s1mr2;
    let h2_shift: Vec<T> = bb_vec.iter().map(|&bb| bb * sy_s1mr2).collect();
    let kappa_base: Vec<T> = bb_vec
        .iter()
        .map(|&bb| muy - T::from_f64(0.5) * (T::one() - rxy * rxy) * sy * sy * bb)
        .collect();
    let mut payer = T::zero();
    let mut receiver = T::zero();
    for q in 0..9 {
        let xq = mux + sx * T::from_f64(Z_GH9[q]);
        let (yq, ca_ba_x) = solve_y_star(xq)?;
        let h1 = quotient(yq - muy, sy_s1mr2) - quotient(rxy * T::from_f64(Z_GH9[q]), s1mr2);
        let mut sum_pay = (-h1).norm_cdf();
        let mut sum_rec = -h1.norm_cdf();
        for i in 0..n {
            let h2 = h1 + h2_shift[i];
            let kappa_i = -bb_vec[i] * (kappa_base[i] + rxy * sy * T::from_f64(Z_GH9[q]));
            let coef = ca_ba_x[i] * kappa_i.exp();
            sum_pay -= coef * (-h2).norm_cdf();
            sum_rec += coef * h2.norm_cdf();
        }
        payer += T::from_f64(W_GH9[q]) * sum_pay;
        receiver += T::from_f64(W_GH9[q]) * sum_rec;
    }
    payer *= s.notional * p0_t0;
    receiver *= s.notional * p0_t0;
    let underlying = s.notional * swap_pv;
    let t_first = s.swap_payment_times[0];
    let t_first_safe = t_first.max_val(T::from_f64(1e-6));
    let t_last = s.swap_payment_times[n - 1];
    let t_last_safe = t_last.max_val(T::from_f64(1e-6));
    let ts = quotient(b_fn(a, t_first), t_first_safe);
    let tl = quotient(b_fn(a, t_last), t_last_safe);
    let us = quotient(b_fn(b, t_first), t_first_safe);
    let ul = quotient(b_fn(b, t_last), t_last_safe);
    let (xs, xl, ys, yl) = (ts * sx, tl * sx, us * sy, ul * sy);
    let vs = xs * xs + ys * ys + T::from_f64(2.0) * ts * us * cxy;
    let vl = xl * xl + yl * yl + T::from_f64(2.0) * tl * ul * cxy;
    let cv = xs * xl + ys * yl + (ts * ul + tl * us) * cxy;
    let ycorr = quotient(cv, (vs.sqrt() * vl.sqrt()).max_val(T::from_f64(1e-12)));
    let parity_error = (payer - receiver - underlying).abs();
    if [
        payer,
        receiver,
        underlying,
        sx,
        sy,
        rxy,
        ycorr,
        parity_error,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err("non-finite G2 swaption valuation");
    }
    Ok(BrigoMercurioG2TwistSwaptionReport {
        sigma_x_expiry: sx,
        sigma_y_expiry: sy,
        terminal_factor_correlation: rxy,
        corr_xy_expiry: rxy,
        zero_rate_2y_10y_correlation: ycorr,
        yield_twist_correlation: ycorr,
        payer_swaption_pv: payer,
        receiver_swaption_pv: receiver,
        underlying_swap_pv: underlying,
        payer_receiver_parity_error: parity_error,
        critical_y_star_at_mean: y_star_mean,
    })
}

/// Gauss--Legendre nodes and weights on [-1, 1].  Computing these once per
/// swaption keeps the quadrature generic in `n_quad` while leaving all model
/// quantities in the AD domain.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct G2PlusPlus<T: Real> {
    pub a: T,
    pub sigma: T,
    pub b: T,
    pub eta: T,
    pub rho: T,
}
impl<T: Real> G2PlusPlus<T> {
    fn phi1(z: T) -> T {
        if z.val().abs() <= 1.0 {
            let mut sum = 1.0;
            for k in (1..=24).rev() {
                sum = 1.0 - z.val() * sum * (1.0 / (k + 1) as f64);
            }
            lift_series(z, sum, &DECAY_RATIO_COEFFS)
        } else {
            let neg_exp = |w: T| {
                if w.val() > 1500.0 {
                    T::zero()
                } else {
                    (-w).exp()
                }
            };
            quotient(T::one() - neg_exp(z), z)
        }
    }

    pub fn b_fn(z: T, tau: f64) -> T {
        Self::phi1(z * tau) * tau
    }

    fn exponential_moments(x: T) -> [T; 26] {
        if x.val().abs() <= 32.0 {
            return local_moment_jets(x);
        }
        let neg_exp = |w: T| {
            if w.val() > 1500.0 {
                T::zero()
            } else {
                (-w).exp()
            }
        };
        let ex = neg_exp(x);
        let mut moments = [T::zero(); 26];
        moments[0] = Self::phi1(x);
        for m in 1..moments.len() {
            moments[m] = quotient(moments[m - 1] * m as f64 - ex, x);
        }
        moments
    }

    pub(crate) fn integrated_b_product(x: T, y: T, t: f64) -> T {
        let (u, v) = (x * t, y * t);
        let integral = if u.val().abs().min(v.val().abs()) <= 1.0
            && u.val().abs().max(v.val().abs()) <= 32.0
        {
            lift_kernel2(
                u,
                v,
                G2PlusPlus::<f64>::b_product_kernel,
                G2PlusPlus::<ql_ad::Dual<2>>::b_product_kernel,
                G2PlusPlus::<ql_ad::Dual2<2>>::b_product_kernel,
            )
        } else {
            // Keep wide-seeded quotients in T outside the bounded local kernel.
            Self::b_product_kernel(u, v)
        };
        integral * (t * t * t)
    }

    fn b_product_kernel(u: T, v: T) -> T {
        if u.val().abs() <= 0.1 && v.val().abs() <= 0.1 {
            let mut sum = T::zero();
            for p in (0..=16).rev() {
                let mut row = T::zero();
                for q in (0..=16 - p).rev() {
                    row = -v * row + INV_FACTORIAL[q + 1] / (p + q + 3) as f64;
                }
                sum = -u * sum + row * INV_FACTORIAL[p + 1];
            }
            sum
        } else if u.val().abs().min(v.val().abs()) <= 1.0 {
            // The overlap avoids cancellation in the divided-difference Hessian.
            let (u, v) = if u.val().abs() <= v.val().abs() {
                (u, v)
            } else {
                (v, u)
            };
            let moments = if v.val().abs() > 1.5 {
                Self::exponential_moments(v)
            } else {
                [T::zero(); 26]
            };
            let mut sum = T::zero();
            for p in (0..=16).rev() {
                let coefficient = if v.val().abs() <= 1.5 {
                    let mut row = T::zero();
                    for q in (0..=24).rev() {
                        row = T::from_f64(1.0 / (p + q + 3) as f64)
                            - v * row * (1.0 / (q + 2) as f64);
                    }
                    row
                } else {
                    quotient(T::from_f64(1.0 / (p + 2) as f64) - moments[p + 1], v)
                };
                sum = -u * sum + coefficient * INV_FACTORIAL[p + 1];
            }
            sum
        } else {
            quotient(
                quotient(
                    T::one() - Self::phi1(u) - Self::phi1(v) + Self::phi1(u + v),
                    u,
                ),
                v,
            )
        }
    }

    pub(crate) fn b_difference(z: T, other: T, t: f64) -> T {
        let (x, y) = (z * t, other * t);
        if x.val().abs() <= 32.0 && y.val().abs() <= 0.5 {
            lift_kernel2(
                x,
                y,
                G2PlusPlus::<f64>::b_difference_kernel,
                G2PlusPlus::<ql_ad::Dual<2>>::b_difference_kernel,
                G2PlusPlus::<ql_ad::Dual2<2>>::b_difference_kernel,
            ) * (t * t)
        } else if (x.val() > 8.0 && x.val() + y.val() > 4.0)
            || (x.val().abs() > 32.0 && y.val().abs() <= 0.5)
        {
            // Avoid divided-difference cancellation and underflowed moment coefficients.
            let one_minus_ex = if x.val() > 1500.0 {
                T::one()
            } else {
                -(-x).exp_m1()
            };
            let tail = if y.val() >= -0.5 {
                let x_ex = if x.val() > 1500.0 {
                    T::zero()
                } else {
                    x * (-x).exp()
                };
                x_ex * Self::phi1(y)
            } else if x.val() > 1500.0 && (x + y).val() > 1500.0 {
                T::zero()
            } else {
                // Combine the exponentials before the negative-y decay ratio can overflow.
                let ex = if x.val() > 1500.0 {
                    T::zero()
                } else {
                    (-x).exp()
                };
                let exy = if (x + y).val() > 1500.0 {
                    T::zero()
                } else {
                    (-(x + y)).exp()
                };
                quotient(x * (ex - exy), y)
            };
            quotient(quotient(one_minus_ex - tail, x), x + y) * (t * t)
        } else {
            quotient(Self::b_fn(z, t) - Self::b_fn(z + other, t), other)
        }
    }

    fn b_difference_kernel(x: T, y: T) -> T {
        let moments = Self::exponential_moments(x);
        let mut sum = T::zero();
        for n in (0..=24).rev() {
            sum = -y * sum + moments[n + 1] * INV_FACTORIAL[n + 1];
        }
        sum
    }

    pub fn v_fn(&self, t: f64) -> T {
        self.sigma * self.sigma * Self::integrated_b_product(self.a, self.a, t)
            + self.eta * self.eta * Self::integrated_b_product(self.b, self.b, t)
            + self.rho * self.sigma * self.eta * 2.0 * Self::integrated_b_product(self.a, self.b, t)
    }
    pub fn a_factor<C: YieldTermStructure<T>>(&self, curve: &C, t: f64, big_t: f64) -> T {
        quotient(curve.discount_factor(big_t), curve.discount_factor(t))
            * (T::from_f64(0.5) * (self.v_fn(big_t - t) - self.v_fn(big_t) + self.v_fn(t))).exp()
    }
    pub fn discount_bond<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        big_t: f64,
        x: T,
        y: T,
    ) -> T {
        let tau = big_t - t;
        self.a_factor(curve, t, big_t)
            * (-Self::b_fn(self.a, tau) * x - Self::b_fn(self.b, tau) * y).exp()
    }
    pub fn sigma_p(&self, expiry: f64, maturity: f64) -> T {
        let tau = maturity - expiry;
        let ba = Self::b_fn(self.a, tau);
        let bb = Self::b_fn(self.b, tau);
        let va = Self::b_fn(self.a * 2.0, expiry);
        let vb = Self::b_fn(self.b * 2.0, expiry);
        let cov = Self::b_fn(self.a + self.b, expiry);
        (self.sigma * self.sigma * ba * ba * va
            + self.eta * self.eta * bb * bb * vb
            + T::from_f64(2.) * self.rho * self.sigma * self.eta * ba * bb * cov)
            .sqrt()
    }
    pub fn discount_bond_option<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        is_call: bool,
        strike: f64,
        expiry: f64,
        maturity: f64,
    ) -> T {
        let p0 = curve.discount_factor(maturity);
        let pe = curve.discount_factor(expiry);
        let sp = self.sigma_p(expiry, maturity);
        if sp.val().abs() <= 1e-14 {
            let intrinsic = if is_call {
                (p0 - T::from_f64(strike) * pe).max_val(T::zero())
            } else {
                (T::from_f64(strike) * pe - p0).max_val(T::zero())
            };
            return intrinsic;
        }
        let h = quotient(quotient(p0, pe * strike).ln() + sp * sp * 0.5, sp);
        if is_call {
            p0 * h.norm_cdf() - T::from_f64(strike) * pe * (h - sp).norm_cdf()
        } else {
            T::from_f64(strike) * pe * (-h + sp).norm_cdf() - p0 * (-h).norm_cdf()
        }
    }
    pub fn swaption_price<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        swap: &EuropeanSwaption,
        n_quad: usize,
    ) -> T {
        self.swaption_price_dual_curve(curve, curve, swap, n_quad)
    }

    /// European swaption with deterministic forward/OIS basis ratios.
    pub fn swaption_price_dual_curve<D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois_discount: &D,
        ibor_forward: &F,
        swap: &EuropeanSwaption,
        n_quad: usize,
    ) -> T {
        if swap.swap_times.len() < 2 {
            return T::zero();
        }
        let n_payments = swap.swap_times.len() - 1;
        let t_exp = swap.expiry;
        let var_x = self.sigma * self.sigma * Self::b_fn(self.a * 2.0, t_exp);
        let var_y = self.eta * self.eta * Self::b_fn(self.b * 2.0, t_exp);
        let sigmax = var_x.sqrt();
        let sigmay = var_y.sqrt();
        if sigmax.val().abs() <= 1e-14 && sigmay.val().abs() <= 1e-14 {
            let mut ann = T::zero();
            let mut num = T::zero();
            for w in swap.swap_times.windows(2) {
                let tau = w[1] - w[0];
                let ff = quotient(
                    quotient(
                        ibor_forward.discount_factor(w[0]),
                        ibor_forward.discount_factor(w[1]),
                    ) - T::one(),
                    T::from_f64(tau),
                );
                let df = ois_discount.discount_factor(w[1]);
                ann += T::from_f64(tau) * df;
                num += T::from_f64(tau) * ff * df;
            }
            let intrinsic = if swap.is_payer {
                (num - T::from_f64(swap.strike) * ann).max_val(T::zero())
            } else {
                (T::from_f64(swap.strike) * ann - num).max_val(T::zero())
            };
            // `ann` and `num` are already time-zero PVs.  Multiplying by
            // P(0, expiry) again would double-discount the deterministic
            // payoff.
            return T::from_f64(swap.notional) * intrinsic;
        }
        let cov_xy = self.rho * self.sigma * self.eta * Self::b_fn(self.a + self.b, t_exp);
        let rhoxy = if sigmax.val().abs() > 1e-14 && sigmay.val().abs() > 1e-14 {
            quotient(cov_xy, sigmax * sigmay)
                .max_val(T::from_f64(-0.999_999))
                .min_val(T::from_f64(0.999_999))
        } else {
            T::zero()
        };
        let txy = (T::one() - rhoxy * rhoxy).sqrt();
        let bdiff = |z: T, other: T| crate::G2PlusPlus::b_difference(z, other, t_exp);
        let ba_exp = Self::b_fn(self.a, t_exp);
        let bb_exp = Self::b_fn(self.b, t_exp);
        let mux = -(self.sigma * self.sigma * ba_exp * ba_exp * 0.5
            + self.rho * self.sigma * self.eta * bdiff(self.a, self.b));
        let muy = -(self.eta * self.eta * bb_exp * bb_exp * 0.5
            + self.rho * self.sigma * self.eta * bdiff(self.b, self.a));
        let ratios: Vec<T> = swap
            .swap_times
            .windows(2)
            .map(|w| {
                let d = quotient(
                    ois_discount.discount_factor(w[0]),
                    ois_discount.discount_factor(w[1]),
                );
                let f = quotient(
                    ibor_forward.discount_factor(w[0]),
                    ibor_forward.discount_factor(w[1]),
                );
                // Exact unit primal and zero forward jets for a shared curve.
                T::one() + quotient(f - d, d)
            })
            .collect();
        let w0 = ratios[0];
        let (a0, ba0, bb0) = if swap.swap_times[0] == t_exp {
            (T::one(), T::zero(), T::zero())
        } else {
            let tau = swap.swap_times[0] - t_exp;
            (
                self.a_factor(ois_discount, t_exp, swap.swap_times[0]),
                Self::b_fn(self.a, tau),
                Self::b_fn(self.b, tau),
            )
        };
        let mut a_vec = Vec::with_capacity(n_payments);
        let mut ba_vec = Vec::with_capacity(n_payments);
        let mut bb_vec = Vec::with_capacity(n_payments);
        let mut c_vec = Vec::with_capacity(n_payments);
        for i in 0..n_payments {
            let tau = swap.swap_times[i + 1] - swap.swap_times[i];
            c_vec.push(if i + 1 == n_payments {
                T::from_f64(1.0 + swap.strike * tau)
            } else {
                T::from_f64(swap.strike * tau) + (T::one() - ratios[i + 1])
            });
            a_vec.push(self.a_factor(ois_discount, t_exp, swap.swap_times[i + 1]));
            ba_vec.push(Self::b_fn(self.a, swap.swap_times[i + 1] - t_exp));
            bb_vec.push(Self::b_fn(self.b, swap.swap_times[i + 1] - t_exp));
        }
        let n = n_quad.max(8);
        let sigmay_txy = sigmay * txy;
        let bb_sigmay_txy: Vec<T> = bb_vec.iter().map(|&bb| bb * sigmay_txy).collect();
        let muy_minus_half_var: Vec<T> = bb_vec
            .iter()
            .map(|&bb| muy - txy * txy * sigmay * sigmay * bb * 0.5)
            .collect();
        let rule = gauss_legendre(n);
        let quad_nodes = rule.nodes();
        let quad_weights = rule.weights();
        let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
        let sign = if swap.is_payer { 1.0 } else { -1.0 };
        let discount = ois_discount.discount_factor(t_exp) * T::from_f64(swap.notional);
        let integrate_payoff = || {
            let rule = gauss_legendre(n_quad.max(64));
            let mut integral = T::zero();
            // Retain the outer rule across the cashflow-sign boundary;
            // only the nonsmooth inner payoff needs a finer rule.
            for (&node_x, &weight_x) in quad_nodes.iter().zip(quad_weights) {
                let z = 6.0 * node_x;
                let x = mux + sigmax * z;
                for (&node_y, &weight_y) in rule.nodes().iter().zip(rule.weights()) {
                    let u = 6.0 * node_y;
                    let y = muy + sigmay * (rhoxy * z + txy * u);
                    let mut payoff = w0 * a0 * (-ba0 * x - bb0 * y).exp();
                    for i in 0..n_payments {
                        payoff -= c_vec[i] * a_vec[i] * (-ba_vec[i] * x - bb_vec[i] * y).exp();
                    }
                    integral += (payoff * sign).max_val(T::zero())
                        * (36.0
                            * weight_x
                            * weight_y
                            * (-0.5 * (z * z + u * u)).exp()
                            * inv_sqrt_2pi
                            * inv_sqrt_2pi);
                }
            }
            discount * integral
        };
        let relative_bb: Vec<T> = bb_vec.iter().map(|&bb| bb - bb0).collect();
        if w0.val() <= 0.0
            || c_vec.iter().any(|c| c.val() < 0.0)
            || c_vec.iter().all(|c| c.val() == 0.0)
            || relative_bb.iter().any(|b| b.val() <= 0.0)
            || sigmay.val().abs() <= 1e-14
        {
            return integrate_payoff();
        }
        let mut integral = T::zero();
        let mut lambda = vec![T::zero(); n_payments];
        for q in 0..n {
            let z = 6.0 * quad_nodes[q];
            let x = mux + sigmax * z;
            for i in 0..n_payments {
                lambda[i] = a_vec[i] * c_vec[i] * (-ba_vec[i] * x).exp();
            }
            let start = w0 * a0 * (-ba0 * x).exp();
            // Divide the boundary equation by exp(-bb0*y), retaining the
            // start bond when the swap starts after exercise.
            let Some(yb) = Self::swaption_boundary(start, &lambda, &relative_bb, sigmay.val())
            else {
                return integrate_payoff();
            };
            let h1 = quotient(yb - muy, sigmay_txy) - quotient(rhoxy * z, txy);
            let kappa0 =
                -bb0 * (muy - txy * txy * sigmay * sigmay * bb0 * 0.5 + rhoxy * sigmay * z);
            let mut val = start * kappa0.exp() * (-(h1 + bb0 * sigmay_txy) * sign).norm_cdf();
            for i in 0..n_payments {
                let h2 = h1 + bb_sigmay_txy[i];
                let kappa = -bb_vec[i] * (muy_minus_half_var[i] + rhoxy * sigmay * z);
                val -= lambda[i] * kappa.exp() * (-h2 * sign).norm_cdf();
            }
            integral +=
                val * T::from_f64(6.0 * quad_weights[q] * (-0.5 * z * z).exp() * inv_sqrt_2pi);
        }
        ois_discount.discount_factor(t_exp) * T::from_f64(swap.notional * sign) * integral
    }

    fn swaption_boundary(start: T, lambda: &[T], bb: &[T], sigmay: f64) -> Option<T> {
        let f_scalar = |y: f64| {
            lambda.iter().zip(bb).fold(start.val(), |residual, (l, b)| {
                residual - l.val() * (-b.val() * y).exp()
            })
        };
        let mut bound = (10.0 * sigmay).max(2.0);
        while f_scalar(-bound) > 0.0 || f_scalar(bound) < 0.0 {
            bound *= 2.0;
            if !bound.is_finite() {
                return None;
            }
        }
        let root = brent_solve(f_scalar, -bound, bound, 1e-10, 200).ok()?;
        let residual_and_slope = |y: T| {
            lambda
                .iter()
                .zip(bb)
                .fold((start, T::zero()), |(r, d), (&l, &b)| {
                    let term = l * (-b * y).exp();
                    (r - term, d + term * b)
                })
        };
        // Three AD Newton corrections recover both the first and second
        // implicit derivatives from the primal Brent root.
        let mut y = T::from_f64(root);
        for _ in 0..3 {
            let (residual, slope) = residual_and_slope(y);
            if !residual.all_lanes_finite() || !slope.all_lanes_finite() || slope.val() <= 0.0 {
                return None;
            }
            y -= quotient(residual, slope);
        }
        let (residual, _) = residual_and_slope(y);
        (y.all_lanes_finite()
            && residual.all_lanes_finite()
            && residual.val().abs() <= 1e-11 * start.val().abs().max(1.0))
        .then_some(y)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G2ppBermudanSwaptionEngine {
    pub state_grid_points: usize,
    pub quad_order: usize,
}
impl Default for G2ppBermudanSwaptionEngine {
    fn default() -> Self {
        Self {
            state_grid_points: 21,
            quad_order: 7,
        }
    }
}
impl<T: Real> G2PlusPlus<T> {
    pub fn sigma_x(&self, t: f64) -> T {
        (self.sigma * self.sigma * Self::b_fn(self.a * 2.0, t)).sqrt()
    }
    pub fn sigma_y(&self, t: f64) -> T {
        (self.eta * self.eta * Self::b_fn(self.b * 2.0, t)).sqrt()
    }
}

impl G2ppBermudanSwaptionEngine {
    pub fn new(state_grid_points: usize, quad_order: usize) -> Self {
        Self {
            state_grid_points: state_grid_points.max(3),
            quad_order: quad_order.max(3),
        }
    }
    pub fn price<T: Real, C: YieldTermStructure<T>>(
        &self,
        model: &G2PlusPlus<T>,
        curve: &C,
        bermudan: &BermudanSwaption,
    ) -> T {
        self.price_dual_curve(model, curve, curve, bermudan)
    }

    pub fn price_dual_curve<T: Real, C1: YieldTermStructure<T>, C2: YieldTermStructure<T>>(
        &self,
        model: &G2PlusPlus<T>,
        ois_discount: &C1,
        ibor_forward: &C2,
        bermudan: &BermudanSwaption,
    ) -> T {
        let valid_ex: Vec<(f64, Vec<f64>)> = bermudan
            .exercise_times
            .iter()
            .copied()
            .filter_map(|expiry| {
                let rem: Vec<f64> = bermudan
                    .swap_times
                    .iter()
                    .copied()
                    .filter(|&t| t >= expiry - 1e-9)
                    .collect();
                (rem.len() >= 2).then_some((expiry, rem))
            })
            .collect();
        if valid_ex.is_empty() {
            return T::zero();
        }
        let mut euro_best = T::zero();
        for (expiry, rem) in &valid_ex {
            let e = EuropeanSwaption {
                notional: bermudan.notional,
                strike: bermudan.strike,
                expiry: *expiry,
                swap_times: rem.clone(),
                is_payer: bermudan.is_payer,
                settlement: bermudan.settlement,
            };
            let v =
                model.swaption_price_dual_curve(ois_discount, ibor_forward, &e, self.quad_order);
            euro_best = euro_best.max_val(v);
        }
        let g = self.state_grid_points.clamp(5, 15);
        let m_ex = valid_ex.len();
        if m_ex == 1 {
            return euro_best;
        }
        let sign = if bermudan.is_payer { 1.0 } else { -1.0 };
        let t_terminal = *bermudan.swap_times.last().unwrap_or(&1.0);
        let q_nodes = [
            -2.856_970_013_872_805_6,
            -1.355_626_179_974_266,
            0.0,
            1.355_626_179_974_266,
            2.856_970_013_872_805_6_f64,
        ];
        let q_weights = [
            0.011_257_411_327_720_69,
            0.222_075_922_005_612_64,
            0.533_333_333_333_333_3,
            0.222_075_922_005_612_64,
            0.011_257_411_327_720_69_f64,
        ];
        let mut forward_ois_ratios = vec![T::zero(); bermudan.swap_times.len().saturating_sub(1)];
        for k in 0..forward_ois_ratios.len() {
            let t0 = bermudan.swap_times[k];
            let t1 = bermudan.swap_times[k + 1];
            let f = quotient(
                ibor_forward.discount_factor(t0),
                ibor_forward.discount_factor(t1),
            );
            let d = quotient(
                ois_discount.discount_factor(t0),
                ois_discount.discount_factor(t1),
            );
            forward_ois_ratios[k] = quotient(f, d);
        }
        let mut exercise_a_ois: Vec<Vec<T>> = Vec::with_capacity(m_ex);
        let mut exercise_ba: Vec<Vec<T>> = Vec::with_capacity(m_ex);
        let mut exercise_bb: Vec<Vec<T>> = Vec::with_capacity(m_ex);
        let mut exercise_forward_factors: Vec<Vec<T>> = Vec::with_capacity(m_ex);
        let mut exercise_a_term: Vec<T> = Vec::with_capacity(m_ex);
        let mut exercise_ba_term: Vec<T> = Vec::with_capacity(m_ex);
        let mut exercise_bb_term: Vec<T> = Vec::with_capacity(m_ex);
        for &(t_ex, ref rem) in &valid_ex {
            let offset = bermudan
                .swap_times
                .iter()
                .position(|&t| (t - rem[0]).abs() < 1e-10)
                .unwrap_or(0);
            let mut a_ois = Vec::with_capacity(rem.len());
            let mut ba = Vec::with_capacity(rem.len());
            let mut bb = Vec::with_capacity(rem.len());
            for &t in rem {
                a_ois.push(model.a_factor(ois_discount, t_ex, t));
                ba.push(G2PlusPlus::b_fn(model.a, t - t_ex));
                bb.push(G2PlusPlus::b_fn(model.b, t - t_ex));
            }
            let forward_factors = (0..rem.len() - 1)
                .map(|k| forward_ois_ratios[offset + k])
                .collect();
            exercise_a_ois.push(a_ois);
            exercise_ba.push(ba);
            exercise_bb.push(bb);
            exercise_forward_factors.push(forward_factors);
            exercise_a_term.push(model.a_factor(ois_discount, t_ex, t_terminal));
            exercise_ba_term.push(G2PlusPlus::b_fn(model.a, t_terminal - t_ex));
            exercise_bb_term.push(G2PlusPlus::b_fn(model.b, t_terminal - t_ex));
        }
        let intrinsic_at = |m_idx: usize, x: T, y: T| -> T {
            let (_, ref rem) = valid_ex[m_idx];
            let a_ois = &exercise_a_ois[m_idx];
            let ba = &exercise_ba[m_idx];
            let bb = &exercise_bb[m_idx];
            let forward_factors = &exercise_forward_factors[m_idx];
            let mut flt = T::zero();
            let mut ann = T::zero();
            let mut p0_ois = a_ois[0] * (-ba[0] * x - bb[0] * y).exp();
            for k in 0..(rem.len() - 1) {
                let t1 = rem[k + 1];
                let tau = t1 - rem[k];
                let p1_ois = a_ois[k + 1] * (-ba[k + 1] * x - bb[k + 1] * y).exp();
                let ratio = forward_factors[k];
                let fwd = quotient(
                    quotient(p0_ois, p1_ois) * ratio - T::one(),
                    T::from_f64(tau),
                );
                flt += fwd * p1_ois * tau;
                ann += p1_ois * tau;
                p0_ois = p1_ois;
            }
            let payoff = (T::from_f64(sign) * (flt - ann * bermudan.strike)).max_val(T::zero());
            let p_term = (exercise_a_term[m_idx]
                * (-exercise_ba_term[m_idx] * x - exercise_bb_term[m_idx] * y).exp())
            .max_val(T::from_f64(1e-12));
            quotient(payoff * bermudan.notional, p_term)
        };
        let grid_bounds = |t: f64| -> (T, T) {
            let sx = model.sigma_x(t).max_val(T::from_f64(1e-6)) * 3.5;
            let sy = model.sigma_y(t).max_val(T::from_f64(1e-6)) * 3.5;
            (sx, sy)
        };
        let mut vals = vec![T::zero(); g * g];
        let (bx_last, by_last) = grid_bounds(valid_ex[m_ex - 1].0);
        for i in 0..g {
            let xi = -bx_last + bx_last * (2.0 * i as f64 / (g - 1) as f64);
            for j in 0..g {
                let yj = -by_last + by_last * (2.0 * j as f64 / (g - 1) as f64);
                vals[i * g + j] = intrinsic_at(m_ex - 1, xi, yj);
            }
        }
        let interp = |grid: &[T], bx: T, by: T, x: T, y: T| -> T {
            let ux = quotient(x + bx, bx * 2.0)
                .max_val(T::zero())
                .min_val(T::one())
                * (g - 1) as f64;
            let uy = quotient(y + by, by * 2.0)
                .max_val(T::zero())
                .min_val(T::one())
                * (g - 1) as f64;
            let i0 = (ux.val().floor() as usize).min(g - 2);
            let j0 = (uy.val().floor() as usize).min(g - 2);
            let tx = ux - T::from_f64(i0 as f64);
            let ty = uy - T::from_f64(j0 as f64);
            grid[i0 * g + j0] * (T::one() - tx) * (T::one() - ty)
                + grid[(i0 + 1) * g + j0] * tx * (T::one() - ty)
                + grid[i0 * g + j0 + 1] * (T::one() - tx) * ty
                + grid[(i0 + 1) * g + j0 + 1] * tx * ty
        };
        let mut next_vals = vec![T::zero(); g * g];
        for m_idx in (0..(m_ex - 1)).rev() {
            let t_curr = valid_ex[m_idx].0;
            let t_next = valid_ex[m_idx + 1].0;
            let dt = (t_next - t_curr).max(1e-8);
            let (bx_curr, by_curr) = grid_bounds(t_curr);
            let (bx_next, by_next) = grid_bounds(t_next);
            let sx = model.sigma_x(dt);
            let sy = model.sigma_y(dt);
            let ea = (-model.a * dt).exp();
            let eb = (-model.b * dt).exp();
            let cov = model.rho * model.sigma * model.eta * G2PlusPlus::b_fn(model.a + model.b, dt);
            let rxy = if sx.val() > 1e-14 && sy.val() > 1e-14 {
                quotient(cov, sx * sy)
                    .max_val(T::from_f64(-0.999))
                    .min_val(T::from_f64(0.999))
            } else {
                T::zero()
            };
            let s_orth = (T::one() - rxy * rxy).max_val(T::zero()).sqrt();
            for i in 0..g {
                let xi = -bx_curr + bx_curr * (2.0 * i as f64 / (g - 1) as f64);
                for j in 0..g {
                    let yj = -by_curr + by_curr * (2.0 * j as f64 / (g - 1) as f64);
                    let mut cont = T::zero();
                    for (qx, &zx) in q_nodes.iter().enumerate() {
                        for (qy, &zy) in q_nodes.iter().enumerate() {
                            let xn = xi * ea + sx * zx;
                            let yn = yj * eb + sy * (rxy * zx + s_orth * zy);
                            let w = q_weights[qx] * q_weights[qy];
                            cont += interp(&vals, bx_next, by_next, xn, yn) * w;
                        }
                    }
                    next_vals[i * g + j] = intrinsic_at(m_idx, xi, yj).max_val(cont);
                }
            }
            std::mem::swap(&mut vals, &mut next_vals);
        }
        let t0 = valid_ex[0].0;
        let (bx0, by0) = grid_bounds(t0);
        let sx0 = model.sigma_x(t0);
        let sy0 = model.sigma_y(t0);
        let cov0 = model.rho * model.sigma * model.eta * G2PlusPlus::b_fn(model.a + model.b, t0);
        let rxy = if sx0.val() > 1e-14 && sy0.val() > 1e-14 {
            quotient(cov0, sx0 * sy0)
                .max_val(T::from_f64(-0.999))
                .min_val(T::from_f64(0.999))
        } else {
            T::zero()
        };
        let s_orth = (T::one() - rxy * rxy).max_val(T::zero()).sqrt();
        let mut pv0 = T::zero();
        for (qx, &zx) in q_nodes.iter().enumerate() {
            for (qy, &zy) in q_nodes.iter().enumerate() {
                let x0 = sx0 * zx;
                let y0 = sy0 * (rxy * zx + s_orth * zy);
                let w = q_weights[qx] * q_weights[qy];
                pv0 += interp(&vals, bx0, by0, x0, y0) * w;
            }
        }
        pv0 * ois_discount.discount_factor(t_terminal)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FongVasicekStochVolShortRateSpec<T: Real = f64> {
    pub initial_short_rate_r0: T,
    pub initial_variance_v0: T,
    pub rate_mean_reversion_alpha: T,
    pub long_run_rate_r_bar: T,
    pub vol_mean_reversion_gamma: T,
    pub long_run_variance_v_bar: T,
    pub vol_of_vol_xi: T,
    pub correlation_rho: T,
    pub maturity_tau: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FongVasicekStochVolShortRateReport<T: Real = f64> {
    pub zero_coupon_bond_price: T,
    pub continuously_compounded_yield: T,
    pub riccati_rate_loading_b: T,
    pub riccati_variance_loading_c: T,
    pub riccati_intercept_a: T,
    pub rate_duration_dr: T,
    pub volatility_duration_dv: T,
    pub vasicek_constant_vol_bond_price: T,
    pub stochastic_vol_convexity_premium_bps: T,
}
pub fn price_fong_vasicek_stochastic_vol_bond<T: Real>(
    s: &FongVasicekStochVolShortRateSpec<T>,
) -> FongVasicekStochVolShortRateReport<T> {
    let t = s.maturity_tau;
    let a = s.rate_mean_reversion_alpha;
    let at = a * t;
    let b = G2PlusPlus::<T>::phi1(at) * t;
    let vbar = s.long_run_variance_v_bar.max_val(T::zero());
    // The two variance terms in the Vasicek intercept have a removable
    // singularity at a=0.  Evaluate their joint series there instead of
    // manufacturing a 1e-12 denominator (which also destroys AD lanes).
    let vbar_term = if at.val().abs() < 1e-3 {
        let at2 = at * at;
        let at3 = at2 * at;
        let at4 = at3 * at;
        vbar * t
            * t
            * t
            * (T::from_f64(1.0 / 6.0) - at * 0.125 + T::from_f64(7.0 / 120.0) * at2
                - at3 * (1.0 / 48.0)
                + T::from_f64(31.0 / 5040.0) * at4)
    } else {
        // This is algebraically equal to the two closed-form variance terms
        // in `avas`, but keeps the original sign and all AD lanes.
        quotient(-vbar * (b - t), T::from_f64(2.0) * a * a)
            - quotient(vbar * b * b, T::from_f64(4.0) * a)
    };
    let avas = (b - t) * s.long_run_rate_r_bar + vbar_term;
    let pconst = (avas - b * s.initial_short_rate_r0).exp();
    let dt = t * (1.0 / 64.0);
    let half_dt = dt * 0.5;
    let dt_over_6 = dt * (1.0 / 6.0);
    let mut c = T::zero();
    let mut av = T::zero();
    let deriv = |u: T, cc: T, _aa: T| -> (T, T) {
        let bu = G2PlusPlus::<T>::phi1(a * u) * u;
        let dc = -T::from_f64(0.5) * bu * bu
            - (s.vol_mean_reversion_gamma - s.correlation_rho * s.vol_of_vol_xi * bu) * cc
            + T::from_f64(0.5) * s.vol_of_vol_xi * s.vol_of_vol_xi * cc * cc;
        let da = -a * s.long_run_rate_r_bar * bu
            + vbar * bu * bu
            + s.vol_mean_reversion_gamma * vbar * cc;
        (dc, da)
    };
    let mut u = T::zero();
    for _ in 0..64 {
        let (k1c, k1a) = deriv(u, c, av);
        let (k2c, k2a) = deriv(u + half_dt, c + half_dt * k1c, av + half_dt * k1a);
        let (k3c, k3a) = deriv(u + half_dt, c + half_dt * k2c, av + half_dt * k2a);
        let (k4c, k4a) = deriv(u + dt, c + dt * k3c, av + dt * k3a);
        c += dt_over_6 * (k1c + T::from_f64(2.0) * k2c + T::from_f64(2.0) * k3c + k4c);
        av += dt_over_6 * (k1a + T::from_f64(2.0) * k2a + T::from_f64(2.0) * k3a + k4a);
        u += dt;
    }
    let p = (av - b * s.initial_short_rate_r0 + c * s.initial_variance_v0).exp();
    let y = quotient(-p.ln(), t.max_val(T::from_f64(1e-12)));
    let prem = quotient(
        quotient(p, pconst).ln() * T::from_f64(1e4),
        t.max_val(T::from_f64(1e-12)),
    );
    FongVasicekStochVolShortRateReport {
        zero_coupon_bond_price: p,
        continuously_compounded_yield: y,
        riccati_rate_loading_b: b,
        riccati_variance_loading_c: c,
        riccati_intercept_a: av,
        rate_duration_dr: b,
        volatility_duration_dv: -c,
        vasicek_constant_vol_bond_price: pconst,
        stochastic_vol_convexity_premium_bps: prem,
    }
}

/// Hunt--Kennedy--Pelsser terminal-measure Markov-functional range-accrual engine.
#[derive(Clone, Debug, PartialEq)]
pub struct HuntKennedyMarkovFunctionalSpec<T: Real = f64> {
    pub fixing_times: Vec<T>,
    pub initial_forwards: Vec<T>,
    pub market_caplet_vols: Vec<T>,
    pub smile_curvature_eta: T,
    pub mean_reversion: T,
    pub range_lower: T,
    pub range_upper: T,
    pub accrual_coupon_rate: T,
    pub call_strike_spread: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct HuntKennedyMarkovFunctionalReport<T: Real = f64> {
    pub numeraire_calibration_max_error: T,
    pub terminal_bond_discount_factor: T,
    pub markov_caplet_prices: Vec<T>,
    pub range_accrual_expected_fractions: Vec<T>,
    pub non_callable_range_accrual_npv: T,
    pub callable_range_accrual_npv: T,
    pub embedded_bermudan_call_value: T,
}
fn hk_smooth_pos<T: Real>(x: T) -> T {
    T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-12)).sqrt())
}
pub fn evaluate_hunt_kennedy_markov_functional_range_accrual<T: Real>(
    s: &HuntKennedyMarkovFunctionalSpec<T>,
) -> HuntKennedyMarkovFunctionalReport<T> {
    let n = s
        .fixing_times
        .len()
        .min(s.initial_forwards.len())
        .min(s.market_caplet_vols.len());
    let mut max_err = T::zero();
    let mut caplets = Vec::with_capacity(n);
    let mut fractions = Vec::with_capacity(n);
    let mut dfs = vec![T::one(); n + 1];
    let mut node_fracs: Vec<[T; 9]> = Vec::with_capacity(n);
    let mut dts = Vec::with_capacity(n);
    let mean_rev_abs = s.mean_reversion.abs();
    let eta = s.smile_curvature_eta;
    for i in 0..n {
        let f = s.initial_forwards[i];
        let vol = s.market_caplet_vols[i].abs();
        let ti = s.fixing_times[i].max_val(T::from_f64(1e-10));
        let tprev = if i == 0 {
            T::zero()
        } else {
            s.fixing_times[i - 1]
        };
        let dt = (ti - tprev).max_val(T::from_f64(1e-8));
        dts.push(dt);
        let scale = (-mean_rev_abs * ti).exp();
        let vol_sqrt_ti_scale = vol * ti.sqrt() * scale;
        let mut rates = [T::zero(); 9];
        for k in 0..9 {
            let zi = Z_GH9[k];
            rates[k] = f
                * (vol_sqrt_ti_scale * T::from_f64(zi)
                    + eta * T::from_f64(zi * zi - 1.0) * T::from_f64(0.5))
                .exp();
        }
        let mut norm = T::zero();
        for k in 0..9 {
            norm += T::from_f64(W_GH9[k]) * rates[k];
        }
        let f_over_norm = quotient(f, norm);
        let mut conserved = T::zero();
        let mut p = T::zero();
        let mut cap = T::zero();
        let mut fracs = [T::zero(); 9];
        for k in 0..9 {
            let l = rates[k] * f_over_norm;
            conserved += T::from_f64(W_GH9[k]) * l;
            let in_low = T::one() / (T::one() + (-(l - s.range_lower) * T::from_f64(80.0)).exp());
            let in_high = T::one() / (T::one() + ((l - s.range_upper) * T::from_f64(80.0)).exp());
            let frac_k = in_low * in_high;
            fracs[k] = frac_k;
            p += T::from_f64(W_GH9[k]) * frac_k;
            cap += T::from_f64(W_GH9[k]) * hk_smooth_pos(l - f);
        }
        max_err = max_err.max_val((conserved - f).abs());
        fractions.push(p);
        node_fracs.push(fracs);
        dfs[i + 1] = quotient(dfs[i], T::one() + f.max_val(T::from_f64(-0.99)) * dt);
        caplets.push(dfs[i + 1] * dt * cap);
    }
    let mut noncall = T::zero();
    for i in 0..n {
        noncall += dfs[i + 1] * s.accrual_coupon_rate * dts[i] * fractions[i];
    }
    let mut next = [T::zero(); 9];
    for i in (0..n).rev() {
        let dt = dts[i];
        let mut avg = T::zero();
        for k in 0..9 {
            avg += T::from_f64(W_GH9[k]) * next[k];
        }
        let rho = (-(s.mean_reversion.abs()) * dt).exp();
        let mut cur = [T::zero(); 9];
        let base_coupon = dfs[i + 1] * dt * s.accrual_coupon_rate;
        let base_strike = dfs[i + 1] * dt * s.call_strike_spread.max_val(T::zero());
        for k in 0..9 {
            let coupon = base_coupon * node_fracs[i][k];
            let cont = coupon + rho * next[k] + (T::one() - rho) * avg;
            let strike = coupon + base_strike;
            cur[k] = cont - hk_smooth_pos(cont - strike);
        }
        next = cur;
    }
    let mut callable = T::zero();
    for k in 0..9 {
        callable += T::from_f64(W_GH9[k]) * next[k];
    }
    callable = callable.min_val(noncall).max_val(T::zero());
    HuntKennedyMarkovFunctionalReport {
        numeraire_calibration_max_error: max_err,
        terminal_bond_discount_factor: dfs[n],
        markov_caplet_prices: caplets,
        range_accrual_expected_fractions: fractions,
        non_callable_range_accrual_npv: noncall,
        callable_range_accrual_npv: callable,
        embedded_bermudan_call_value: (noncall - callable).max_val(T::zero()),
    }
}

#[cfg(test)]
mod tests {
    use super::quotient;
    use ql_ad::{Dual, Dual2, Real, TapeVar};

    fn check_extreme_quotient<T: Real>(numerator: f64, denominator: f64) {
        let expected = numerator / denominator;
        let numerator = T::from_f64(numerator);
        let denominator = T::from_f64(denominator);
        let expected = if expected == 0.0 {
            // Preserve the backend's signed-zero division convention.
            (numerator / denominator).val()
        } else {
            expected
        };
        let actual = quotient(numerator, denominator).val();
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{}: {:e} / {:e}",
                std::any::type_name::<T>(),
                numerator.val(),
                denominator.val()
            );
        }
    }

    #[test]
    fn quotient_preserves_extreme_division_primals() {
        for (numerator, denominator) in [
            (f64::from_bits(1), f64::from_bits(2)),
            (0.0, f64::from_bits(1)),
            (-0.0, f64::from_bits(1)),
            (f64::MAX, f64::MAX),
            (f64::MIN_POSITIVE, f64::MAX),
            (1.0, 0.0),
            (1.0, -0.0),
            (0.0, 0.0),
            (1.0, f64::INFINITY),
            (1.0, f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY),
            (1.0, f64::NAN),
        ] {
            check_extreme_quotient::<f64>(numerator, denominator);
            check_extreme_quotient::<Dual<1>>(numerator, denominator);
            check_extreme_quotient::<Dual2<1>>(numerator, denominator);
            check_extreme_quotient::<TapeVar>(numerator, denominator);
        }
    }
}

#[cfg(test)]
mod scalar_jet_tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope, TapeVar};

    fn close(actual: f64, expected: f64) {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 5e-13 * expected.abs().max(1e-300),
            "{actual:e} != {expected:e}"
        );
    }

    fn close_jet(actual: Dual2<2>, expected: Dual2<2>, relative: f64, absolute: f64) {
        let lanes = |jet: Dual2<2>| {
            std::iter::once(jet.val)
                .chain(jet.d1)
                .chain(jet.d2.into_iter().flatten())
        };
        for (actual, expected) in lanes(actual).zip(lanes(expected)) {
            assert!(
                actual.is_finite()
                    && (actual == expected
                        || (actual - expected).abs() < absolute + relative * expected.abs()),
                "{actual:e} != {expected:e} (relative {relative:e}, absolute {absolute:e})"
            );
        }
    }

    fn recorded_difference_jet(x: f64, y: f64, scale: f64) -> Dual2<2> {
        let _guard = TapeScope::guard_with_hessian();
        let inputs = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
        let output = kernel(inputs[0] * scale + x, inputs[1] * scale + y, 1);
        let (val, d1, d2) = TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
        Dual2 {
            val,
            d1: [d1[0], d1[1]],
            d2: [[d2[0][0], d2[0][1]], [d2[1][0], d2[1][1]]],
        }
    }

    #[test]
    fn local_series_preserve_legacy_primals_and_curved_seeds() {
        for k in -1000..=1000 {
            let x = k as f64 / 2000.0;
            let mut ratio = 1.0;
            for n in (2..=25).rev() {
                ratio = 1.0 - x * ratio / n as f64;
            }
            assert_eq!(decay_ratio(x).to_bits(), ratio.to_bits());
            let mut phi = 1.0;
            for n in (2..=25).rev() {
                phi = 1.0 - (2.0 * x) * phi * (1.0 / n as f64);
            }
            assert_eq!(G2PlusPlus::b_fn(2.0 * x, 1.0).to_bits(), phi.to_bits());
            let (mut power, mut sum) = (1.0, 1.0 / 3.0);
            let (mut pow2, mut factorial) = (4.0, 6.0);
            for n in 1..=36 {
                power = -power * (2.0 * x);
                pow2 *= 2.0;
                factorial *= (n + 3) as f64;
                sum += power * ((pow2 - 2.0) / factorial);
            }
            assert_eq!(integrated_decay_square(2.0 * x).to_bits(), sum.to_bits());
        }
        for x in [-0.5, -0.125, 0.0, 0.125, 0.5] {
            let unit = decay_ratio(Dual2::<1>::variable(x, 0));
            let first = decay_ratio(Dual::<1>::variable(x, 0));
            assert_eq!(unit.val.to_bits(), decay_ratio(x).to_bits());
            assert_eq!(first.val.to_bits(), unit.val.to_bits());
            close(first.d[0], unit.d1[0]);
            let curved = decay_ratio(Dual2 {
                val: x,
                d1: [0.0],
                d2: [[1e300]],
            });
            close(curved.d2[0][0], unit.d1[0] * 1e300);
            let scaled = decay_ratio(Dual2 {
                val: x,
                d1: [1e150],
                d2: [[0.0]],
            });
            close(scaled.d2[0][0], unit.d2[0][0] * 1e300);
        }
    }

    fn kernel<T: Real>(x: T, y: T, kind: usize) -> T {
        if kind == 0 {
            G2PlusPlus::integrated_b_product(x, y, 1.0)
        } else {
            G2PlusPlus::b_difference(x, y, 1.0)
        }
    }

    #[test]
    fn local_bivariate_jets_match_integrals_and_backend_primals() {
        for (x, y) in [(8.0_f64, 1.0_f64), (9.0, -5.0), (32.0, 0.25), (40.0, -0.5)] {
            for neighbors in [
                [(x.next_down(), y), (x, y), (x.next_up(), y)],
                [(x, y.next_down()), (x, y), (x, y.next_up())],
            ] {
                let second = neighbors
                    .map(|(x, y)| kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), 1));
                let recorded = neighbors.map(|(x, y)| recorded_difference_jet(x, y, 1.0));
                for i in 0..3 {
                    close_jet(recorded[i], second[i], 0.0, 1e-14);
                }
                for jets in [second, recorded] {
                    close_jet(jets[0], jets[1], 0.0, 1e-14);
                    close_jet(jets[2], jets[1], 0.0, 1e-14);
                    close_jet(jets[0], jets[2], 0.0, 1e-14);
                }
            }
        }

        let check_reference = |actual: f64, expected: f64| {
            assert!(
                actual.is_finite() && (actual - expected).abs() < 1e-13 * expected.abs(),
                "{actual:e} != {expected:e}"
            );
        };

        // Independent 200-digit integrals: value, gradient, xx/xy/yy Hessian.
        for (kind, [x, y], expected) in [
            (
                0,
                [0.0, 0.0],
                [
                    0.3333333333333333,
                    -0.125,
                    -0.125,
                    0.06666666666666667,
                    0.05,
                    0.06666666666666667,
                ],
            ),
            (
                0,
                [0.25, -0.375],
                [
                    0.35114327639082904,
                    -0.12774868224786415,
                    -0.13877497964212732,
                    0.06700283268809935,
                    0.05381494169248341,
                    0.07624001101980897,
                ],
            ),
            (
                0,
                [0.125, 32.0],
                [
                    0.014963406336505993,
                    -0.004893741609078417,
                    -0.00046571021732913747,
                    0.002416696640991501,
                    0.00015284094286029904,
                    2.8929462590673365e-05,
                ],
            ),
            (
                0,
                [0.125, -32.0],
                [
                    70352496779.12737,
                    -33420874142.669083,
                    -66022444361.53072,
                    21405555071.779434,
                    31394845559.06741,
                    62092038695.07398,
                ],
            ),
            (
                0,
                [0.5, 0.5000000000000001],
                [
                    0.23297279071636548,
                    -0.07964588516439457,
                    -0.07964588516439457,
                    0.040183327342607926,
                    0.029103554363269907,
                    0.040183327342607926,
                ],
            ),
            (
                1,
                [0.0, 0.0],
                [
                    0.5,
                    -0.3333333333333333,
                    -0.16666666666666666,
                    0.25,
                    0.125,
                    0.08333333333333333,
                ],
            ),
            (
                1,
                [-32.0, 0.5],
                [
                    1894330641102.3872,
                    -1836641168870.672,
                    -844341971264.6993,
                    1782461519745.3303,
                    819368876057.3031,
                    523454423374.75616,
                ],
            ),
            (
                1,
                [32.0, -0.5],
                [
                    0.000992063492062958,
                    -6.249606323955932e-05,
                    -3.149407911282732e-05,
                    5.905628022611631e-06,
                    2.9838140426504553e-06,
                    1.999624070459825e-06,
                ],
            ),
            (
                1,
                [0.25, -0.375],
                [
                    0.48104201818728004,
                    -0.319206105828863,
                    -0.16705229352118997,
                    0.23874665632370348,
                    0.12532124421900645,
                    0.08559196098296128,
                ],
            ),
            // Mixed-sign tails must not form an overflowing decay ratio.
            (
                1,
                [720.0, -715.0],
                [
                    2.758930373584532e-4,
                    -5.367966952150183e-5,
                    -5.32965030529525e-5,
                    1.9588199062801503e-5,
                    1.9513130096152727e-5,
                    1.9439125429601114e-5,
                ],
            ),
            (
                1,
                [800.0, -795.0],
                [
                    2.4830491899394076e-4,
                    -4.8278402792728916e-5,
                    -4.796803497009503e-5,
                    1.7617061361032329e-5,
                    1.7556338723871664e-5,
                    1.7496391972742782e-5,
                ],
            ),
            (
                1,
                [1501.0, -1496.0],
                [
                    1.3234370861087018e-4,
                    -2.565671715760399e-5,
                    -2.5568548804551215e-5,
                    9.362010091485105e-6,
                    9.34486027480822e-6,
                    9.327827934934225e-6,
                ],
            ),
        ] {
            let expected = Dual2 {
                val: expected[0],
                d1: [expected[1], expected[2]],
                d2: [[expected[3], expected[4]], [expected[4], expected[5]]],
            };
            let value = kernel(x, y, kind);
            let first = kernel(Dual::<2>::variable(x, 0), Dual::variable(y, 1), kind);
            let second = kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), kind);
            let constant = kernel(TapeVar::from_f64(x), TapeVar::from_f64(y), kind);
            check_reference(value, expected.val);
            for primal in [first.val, second.val, constant.val] {
                assert_eq!(primal.to_bits(), value.to_bits());
                check_reference(primal, expected.val);
            }
            close_jet(second, expected, 1e-13, 0.0);
            for i in 0..2 {
                check_reference(first.d[i], expected.d1[i]);
            }
            for hessian in [false, true] {
                let _guard = if hessian {
                    TapeScope::guard_with_hessian()
                } else {
                    TapeScope::guard()
                };
                let inputs = TapeScope::with_active(|t| [t.input(x), t.input(y)]);
                let output: TapeVar = kernel(inputs[0], inputs[1], kind);
                assert_eq!(output.val.to_bits(), value.to_bits());
                check_reference(output.val, expected.val);
                let gradient = TapeScope::gradient_from(output);
                for i in 0..2 {
                    check_reference(gradient.gradient(inputs[i]), expected.d1[i]);
                }
                if hessian {
                    let (_, _, h) =
                        TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
                    for (a, b) in h.iter().flatten().zip(expected.d2.iter().flatten()) {
                        check_reference(*a, *b);
                    }
                }
            }
        }
    }

    #[test]
    fn local_lifts_and_large_argument_quotients_keep_extreme_seed_scale() {
        for kind in 0..2 {
            let unit = kernel(
                Dual2::<2>::variable(0.125, 0),
                Dual2::variable(0.375, 1),
                kind,
            );
            let curved = kernel(
                Dual2 {
                    val: 0.125,
                    d1: [0.0],
                    d2: [[1e300]],
                },
                Dual2 {
                    val: 0.375,
                    d1: [0.0],
                    d2: [[-2.5e299]],
                },
                kind,
            );
            close(curved.d2[0][0], (unit.d1[0] - 0.25 * unit.d1[1]) * 1e300);
            let scaled = kernel(
                Dual2 {
                    val: 0.125,
                    d1: [1e150],
                    d2: [[0.0]],
                },
                Dual2 {
                    val: 0.375,
                    d1: [-2.5e149],
                    d2: [[0.0]],
                },
                kind,
            );
            close(
                scaled.d2[0][0],
                (unit.d2[0][0] - 0.5 * unit.d2[0][1] + 0.0625 * unit.d2[1][1]) * 1e300,
            );
            for x in [0.0, 2.0] {
                let c = if kind == 0 {
                    if x == 0.0 {
                        0.5
                    } else {
                        (1.0 - decay_ratio(x)) / x
                    }
                } else {
                    decay_ratio(x)
                };
                let large = kernel(
                    Dual2::from_value(x),
                    Dual2 {
                        val: 1e150,
                        d1: [1e300],
                        d2: [[0.0]],
                    },
                    kind,
                );
                close(large.val, c * 1e-150);
                close(large.d1[0], -c);
                close(large.d2[0][0], 2.0 * c * 1e150);
            }
        }

        let c = Dual2::<1>::from_value;
        let model = G2PlusPlus {
            a: Dual2 {
                val: 1e150,
                d1: [0.0],
                d2: [[1e300]],
            },
            b: c(2.5),
            sigma: c(0.01),
            eta: c(0.015),
            rho: c(-0.5),
        };
        let variance = model.v_fn(1.0);
        assert!(variance.all_lanes_finite());
        let expected = 3.7970039966973574e-5;
        assert!((variance.d2[0][0] - expected).abs() <= 1e-13 * expected);
        assert!(
            G2PlusPlus {
                b: Dual2 {
                    d2: [[1e300]],
                    ..model.b
                },
                ..model
            }
            .v_fn(1.0)
            .all_lanes_finite()
        );
        let square = integrated_decay_square(Dual2 {
            val: 1e150,
            d1: [1e150],
            d2: [[1e300]],
        });
        close(square.val, 1e-300);
        close(square.d1[0], -2e-300);
        close(square.d2[0][0], -2e-150);

        fn twist_correlation<T: Real>(sigma: T, eta: T) -> T {
            let c = T::from_f64;
            try_price_brigo_mercurio_g2_twist_and_swaption(&BrigoMercurioG2TwistSwaptionSpec {
                a: c(0.25),
                b: c(0.125),
                sigma,
                eta,
                rho: c(-0.5),
                flat_zero_rate: c(0.03),
                option_expiry: c(1.0),
                swap_payment_times: vec![c(2.0), c(3.0)],
                fixed_strike: c(0.035),
                notional: c(1.0),
            })
            .expect("finite extreme-seed G2 swaption")
            .yield_twist_correlation
        }

        let second = twist_correlation(
            Dual2 {
                val: 0.01,
                d1: [1e150, 0.0],
                d2: [[0.0; 2]; 2],
            },
            Dual2 {
                val: 0.015,
                d1: [0.0, 1e150],
                d2: [[0.0; 2]; 2],
            },
        );
        assert!(second.all_lanes_finite());
        for (actual, expected) in second.d2.iter().flatten().zip([
            4.187406488252105e299,
            6.552613654011818e300,
            6.552613654011818e300,
            -8.922925160382518e300,
        ]) {
            assert!(
                (actual - expected).abs() <= 1e-12 * expected.abs(),
                "{actual:e} != {expected:e}"
            );
        }
        let value = twist_correlation(0.01, 0.015);
        let first = twist_correlation(
            Dual {
                val: 0.01,
                d: [1e150, 0.0],
            },
            Dual {
                val: 0.015,
                d: [0.0, 1e150],
            },
        );
        let constant = twist_correlation(TapeVar::from_f64(0.01), TapeVar::from_f64(0.015));
        for primal in [first.val, second.val, constant.val] {
            assert_eq!(primal.to_bits(), value.to_bits());
        }
        for hessian in [false, true] {
            let _guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let [sigma, eta] = TapeScope::with_active(|t| [t.input(0.01), t.input(0.015)]);
            let recorded = twist_correlation(sigma, eta);
            assert_eq!(recorded.val.to_bits(), value.to_bits());
        }

        // Divided-difference moments preserve wide derivative seeds without overflow or underflow.
        let expected = Dual2 {
            val: 1e-300,
            d1: [-2e-300, -1e-300],
            d2: [[6e-300, 3e-300], [3e-300, 2e-300]],
        };
        let recorded = [-1.0, 0.25, 0.5, 0.5_f64.next_up(), 2.5].map(|y| {
            let x = Dual2::<2> {
                val: 1e150,
                d1: [1e150, 0.0],
                d2: [[0.0; 2]; 2],
            };
            let y = Dual2::<2> {
                val: y,
                d1: [0.0, 1e150],
                d2: [[0.0; 2]; 2],
            };
            let second = kernel(x, y, 1);
            close_jet(second, expected, 1e-13, 0.0);
            let recorded = recorded_difference_jet(x.val, y.val, 1e150);

            let value = kernel(x.val, y.val, 1);
            let first = kernel(
                Dual {
                    val: x.val,
                    d: x.d1,
                },
                Dual {
                    val: y.val,
                    d: y.d1,
                },
                1,
            );
            let constant = kernel(TapeVar::from_f64(x.val), TapeVar::from_f64(y.val), 1);
            let _guard = TapeScope::guard();
            let inputs = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
            let taped = kernel(inputs[0] * 1e150 + x.val, inputs[1] * 1e150 + y.val, 1);
            for primal in [first.val, second.val, constant.val, taped.val, recorded.val] {
                assert_eq!(primal.to_bits(), value.to_bits());
            }
            recorded
        });
        for jet in recorded {
            close_jet(jet, expected, 1e-13, 0.0);
        }
    }
}
