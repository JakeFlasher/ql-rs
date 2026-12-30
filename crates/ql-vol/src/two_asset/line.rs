//! Exercise intervals of a signed sum of two exponential Gaussian martingales.
use super::{TwoAssetError as Error, atom, check};
use ql_ad::{Real, ScaledJetCoeff as Wide, try_ift_lift_1d_iterated};
use ql_math::{brent_solve, scaled_math::scaled_exp};

// The price and deltas share the same exercise set. Tilting moves
// the Gaussian density by the signed loading of the corresponding asset.
pub(super) struct OneFactor<'a, T> {
    pub amounts: [T; 2],
    pub loads: [T; 2],
    pub net: T,
    pub tilted: Option<&'a mut [T; 2]>,
}

impl<T: Real> OneFactor<'_, T> {
    pub(super) fn constant(&mut self, x: [T; 3]) -> [T; 3] {
        if let Some(out) = self.tilted.as_deref_mut() {
            *out = [x[1]; 2];
        }
        x
    }

    pub(super) fn record(&mut self, lo: Option<T>, hi: Option<T>) {
        if let Some(out) = self.tilted.as_deref_mut() {
            for (p, v) in self.loads.into_iter().zip(out) {
                *v += match (lo, hi) {
                    (Some(a), Some(b)) if b.val() - a.val() < 0.01 => {
                        ql_math::normal_cdf_increment(a - p, b - a)
                    }
                    _ => mass(lo, hi, p),
                };
            }
        }
    }

    pub(super) fn flip(&mut self) {
        if let Some(out) = self.tilted.as_deref_mut() {
            *out = out.map(|x| T::one() - x);
        }
    }
}

// Near a turning point the residual can be smaller than the rounding
// error of either exponential. Retain both products until after cancellation.
fn wide_legs(a: [f64; 2], p: [f64; 2], z: f64, tilt: f64) -> [Wide; 2] {
    let w = Wide::from_f64;
    let v = |i: usize, d: f64| scaled_exp(w(p[i]) * (w(z) - w(p[i]) * 0.5) + w(d)) * a[i];
    [v(0, tilt), v(1, 0.)]
}

fn close_opposites(a: [f64; 2], p: [f64; 2]) -> bool {
    (p[0] - p[1]).abs() < 1e-4 && (a[0] + a[1]).abs() < 1e-4 * a[0].abs().max(a[1].abs())
}

// Difference of the two lognormal factors relative to the second.
fn relative_sum<T: Real>(a: T, p: [T; 2], z: T, net: T) -> T {
    let difference = (p[0] - p[1]) * (z - (p[0] + p[1]) * 0.5);
    a.mul_add(difference.exp_m1(), net)
}

pub(super) struct Cuts {
    pub roots: Vec<f64>,
    pub first_positive: bool,
    pub atom: bool,
    pub tangent: bool,
}
/// Solve sign(a exp(pz−p²/2 + tilt) + b exp(qz−q²/2) + c).
/// Factoring out the smallest exponential leaves a constant plus two increasing
/// exponentials. Their derivative changes sign at most once.
pub(super) fn cuts(a: [f64; 2], p: [f64; 2], tilt: f64, c: f64) -> Result<Cuts, Error> {
    cuts_with_net(a, p, tilt, c, a[0] + a[1])
}
fn cuts_with_net(mut a: [f64; 2], p: [f64; 2], tilt: f64, c: f64, net: f64) -> Result<Cuts, Error> {
    if p[0] == p[1] && tilt == 0. {
        a = [net, 0.];
    }
    // Keep the drift in log units. An exponential can have a perfectly
    // ordinary exercise crossing after its value at z=0 has rounded to zero.
    let mut terms = [(0., 0., 0.); 3];
    let mut n = 0;
    for (s, amount, log_scale) in [(p[0], a[0], tilt), (p[1], a[1], 0.), (0., c, 0.)] {
        if amount == 0. {
            continue;
        }
        if !s.is_finite() || !amount.is_finite() || !log_scale.is_finite() {
            return Err(Error::Numerical);
        }
        if let Some((_, old, offset)) = terms[..n].iter_mut().find(|t| t.0 == s) {
            let top = log_scale.max(*offset);
            *old = *old * (*offset - top).exp() + amount * (log_scale - top).exp();
            *offset = top;
        } else {
            terms[n] = (s, amount, log_scale);
            n += 1;
        }
    }
    let t = &mut terms[..n];
    t.sort_unstable_by(|x, y| (x.1 == 0.).cmp(&(y.1 == 0.)).then(x.0.total_cmp(&y.0)));
    let t = &t[..t.iter().take_while(|t| t.1 != 0.).count()];
    let mut out = Cuts {
        roots: Vec::new(),
        first_positive: t.first().is_some_and(|w| w.1 > 0.),
        atom: t.is_empty(),
        tangent: false,
    };
    if t.len() < 2 {
        return Ok(out);
    }
    let mut logs = [0.; 3];
    for (i, w) in t.iter().enumerate() {
        logs[i] = check(w.1.abs().ln() + w.2 - 0.5 * w.0 * w.0)?;
    }
    if t.len() == 2 {
        if t[0].1.signum() != t[1].1.signum() {
            out.roots.push(check(if p[0] == p[1] && tilt == 0. {
                ql_math::scaled_math::log_ratio(t[0].1.abs(), t[1].1.abs()) / (t[1].0 - t[0].0)
                    + (t[0].0 + t[1].0) * 0.5
            } else {
                (logs[0] - logs[1]) / (t[1].0 - t[0].0)
            })?);
        }
        return Ok(out);
    }
    let loads = p;
    let (p, q) = (t[1].0 - t[0].0, t[2].0 - t[0].0);
    let dq = t[2].0 - t[1].0;
    let opposed = t[1].1.signum() != t[2].1.signum();
    let parallel = tilt == 0. && close_opposites(a, loads);
    let center = if opposed && parallel {
        use ql_math::scaled_math::log_ratio;
        let ln_pq = if dq <= 0.5 * q {
            (-dq / q).ln_1p()
        } else {
            log_ratio(p, q)
        };
        let ratio = (t[1].1.signum() * net / t[2].1.abs()).ln_1p();
        check(ratio + ln_pq)? / dq + 0.5 * (t[1].0 + t[2].0)
    } else if opposed {
        let ln_pq = if dq <= 0.5 * q {
            (-dq / q).ln_1p()
        } else {
            p.ln() - q.ln()
        };
        check((logs[1] - logs[2]) + ln_pq)? / dq
    } else {
        0.
    };
    if opposed && center.is_nan() {
        return Err(Error::Numerical);
    }
    let normalized = |z: f64| {
        let x = [logs[0], p.mul_add(z, logs[1]), q.mul_add(z, logs[2])];
        let top = x[0].max(x[1]).max(x[2]);
        (x[0] - top).exp() * t[0].1.signum()
            + (x[1] - top).exp() * t[1].1.signum()
            + (x[2] - top).exp() * t[2].1.signum()
    };
    // Bound the search relative to the ordinary and both tilted Gaussian
    // measures. A remote turn of almost parallel legs can be 10^15 standard
    // deviations away, erasing the nearby crossing in the root solver.
    let bound = 96. + loads[0].abs().max(loads[1].abs());
    let turn = opposed && center.abs() < bound;
    let near_fold = turn && normalized(center).abs() < 1e-5;
    let value = |z: f64| {
        if parallel {
            let x = relative_sum(a[0], loads, z, net);
            let e = loads[1] * (z - 0.5 * loads[1]);
            let ca = c.abs();
            if x.is_finite()
                && e.abs() <= 400.
                && (1e-100..=1e100).contains(&ca)
                && (x == 0. || (1e-100..=1e100).contains(&x.abs()))
            {
                if x == 0. {
                    return c.signum();
                }
                return if (x / ca * e.exp()).abs() <= 1. {
                    (x / ca).mul_add(e.exp(), c.signum())
                } else {
                    (c / x.abs()).mul_add((-e).exp(), x.signum())
                };
            }
            let diff = (loads[0] - loads[1]) * (z - (loads[0] + loads[1]) * 0.5);
            if diff.abs() <= 1e5 && e.abs() <= 1e5 {
                let w = Wide::from_f64;
                let d = (w(loads[0]) - w(loads[1])) * (w(z) - (w(loads[0]) + w(loads[1])) * 0.5);
                let wx = w(a[0]) * ql_math::scaled_math::scaled_exp_m1(d) + w(net);
                if wx.is_zero() {
                    return c.signum();
                }
                let wy = wx * scaled_exp(w(loads[1]) * (w(z) - w(loads[1]) * 0.5));
                if wy.is_zero() {
                    return c.signum();
                }
                let wy_abs = if wy.hi < 0. { -wy } else { wy };
                let wc_abs = w(ca);
                let scale = if (wy_abs - wc_abs).hi > 0. {
                    wy_abs
                } else {
                    wc_abs
                };
                return ((wy + w(c)) / scale).to_f64();
            }
            let (sign_x, ln_x) = if x.is_finite() {
                if x == 0. {
                    return c.signum();
                }
                (x.signum(), x.abs().ln())
            } else if diff > 50. {
                (a[0].signum(), a[0].abs().ln() + diff)
            } else {
                let xs = relative_sum(
                    ql_ad::scalbn_bits(a[0], -256),
                    loads,
                    z,
                    ql_ad::scalbn_bits(net, -256),
                );
                (xs.signum(), xs.abs().ln() + 256. * std::f64::consts::LN_2)
            };
            let (lx, lc) = (ln_x + e, ca.ln());
            if lx.is_infinite() {
                return if lx > 0. { sign_x } else { c.signum() };
            }
            let top = lx.max(lc);
            return (lx - top).exp() * sign_x + (lc - top).exp() * c.signum();
        }
        if near_fold && z.abs() < 64. {
            let [x, y] = wide_legs(a, loads, z, tilt);
            let d = (x + y + Wide::from_f64(c)).to_f64();
            if d.is_finite() {
                return d;
            }
        }
        normalized(z)
    };
    let mut left = -bound;
    let mut fl = check(value(left))?;
    out.first_positive = fl > 0.;
    for right in [center, bound].into_iter().skip(usize::from(!turn)) {
        let fr = check(value(right))?;
        if fr == 0. && right == center {
            out.tangent = true;
            return Ok(out);
        }
        if fl == 0. {
            out.first_positive = fr > 0.;
        } else if fr != 0. && fl.signum() != fr.signum() {
            let r = brent_solve(
                value,
                left,
                right,
                if near_fold { 0. } else { 4. * f64::EPSILON },
                192,
            )
            .map_err(|_| Error::NoConvergence)?;
            out.roots.push(r);
        }
        left = right;
        fl = fr;
    }
    Ok(out)
}

pub(super) fn mass<T: Real>(lo: Option<T>, hi: Option<T>, shift: T) -> T {
    cash_mass(lo, hi, shift, T::one())
}
fn cash_mass<T: Real>(lo: Option<T>, hi: Option<T>, shift: T, amount: T) -> T {
    let cdf = |z| super::gaussian_cash(amount, None, Some(z));
    match (lo, hi) {
        (None, None) => amount,
        (None, Some(b)) => cdf(b - shift),
        (Some(a), None) => cdf(shift - a),
        (Some(a), Some(b)) if a.val() > shift.val() => cdf(shift - a) - cdf(shift - b),
        (Some(a), Some(b)) => cdf(b - shift) - cdf(a - shift),
    }
}
// Price's theorem applies (x d/dx)(y d/dy) once per covariance derivative.
// Collect the resulting terms x^i y^j delta^(i+j-2)(x+y+c) at a simple
// exercise crossing. Divide out powers of the crossing slope as we go.
fn covariance_series<T: Real>([p, q]: [T; 2], z: T, b: T, [dr, dx, dy, dxy]: [T; 4]) -> [T; 2] {
    let order = T::derivative_order();
    let mut row = vec![vec![T::zero(); order + 1]; order + 1];
    row[1][1] = T::one();
    let mut weights = row.clone();
    for n in 2..=order {
        for i in (1..=n).rev() {
            for j in (1..=n).rev() {
                row[i][j] = (dr * row[i][j] * (i * j) as f64
                    + dx * row[i - 1][j] * j as f64
                    + dy * row[i][j - 1] * i as f64
                    + dxy * row[i - 1][j - 1])
                    / n as f64;
                weights[i][j] += row[i][j];
            }
        }
    }

    // H(t) = [x expm1(pt) + y expm1(qt)] / (g t). The kth delta derivative
    // uses (-1)^k k! times [t^k] exp(a t - t²/2) / H(t)^(k+1) by inversion
    // at this root. Differentiate its logarithm to get the coefficients.
    let mut h = vec![T::one(), b * 0.5];
    for j in 2..2 * order {
        h.push(((p + q) * h[j - 1] - p * q * h[j - 2] / j as f64) / (j + 1) as f64);
    }
    let mut f = vec![T::one(); 2 * order];
    let mut delta = |k: usize, a: T| {
        let mut scale = 1.;
        for n in 1..=k {
            let mut next = T::zero();
            for j in 1..=n {
                let prior = if j == 1 { T::zero() } else { h[j - 2] };
                next += f[n - j] * (a * h[j - 1] - prior - h[j] * (n + k * j) as f64);
            }
            f[n] = next / n as f64;
            scale *= -(n as f64);
        }
        f[k] * scale
    };
    let (mut value, mut mass) = (T::zero(), T::zero());
    for (i, row) in weights.iter().enumerate().skip(1) {
        for (j, &w) in row.iter().enumerate().skip(1) {
            let a = p * (i as f64) + q * (j as f64) - z;
            value += w * delta(i + j - 2, a);
            mass += w * delta(i + j - 1, a);
        }
    }
    [value, mass]
}

fn scale_exp2<T: Real>(mut x: T, exp2: i64) -> T {
    let mut rem = exp2.clamp(-2560, 2560);
    while rem != 0 {
        let step = rem.clamp(-512, 512) as i32;
        x = x * ql_ad::scalbn_bits(1., step);
        rem -= i64::from(step);
    }
    x
}

// Price's theorem differentiates the two Gaussian shocks before integration.
// For X+Y+c=0 at a simple root z, the first correlation derivative of a
// call or put is s1*s2 times H = φ(z)XY/|g|, g = (X+Y)'. Each cash
// derivative on this density is D = -(1/g) d/dz. The second correlation
// derivative, divided by (s1*s2)^2, is -c D H + D²(XY H).
pub(super) fn correlation_terms<T: Real>(
    legs: [T; 2],
    loads: [T; 2],
    z: T,
    strike_cash: [T; 2],
    dr: [T; 3],
    sign: f64,
    derivatives: Option<[T; 2]>,
) -> [T; 3] {
    correlation_terms_scaled(legs, loads, z, strike_cash, dr, sign, derivatives, 0)
}

#[allow(clippy::too_many_arguments)]
fn correlation_terms_scaled<T: Real>(
    [x, y]: [T; 2],
    [p, q]: [T; 2],
    z: T,
    [strike, c]: [T; 2],
    [dr, sx, sy]: [T; 3],
    sign: f64,
    derivatives: Option<[T; 2]>,
    exp2: i64,
) -> [T; 3] {
    let [g, dg] =
        derivatives.unwrap_or_else(|| [p.mul_add(x, q * y), (p * p).mul_add(x, q * q * y)]);
    let b = dg / g;
    // Normalize each volatility by the crossing slope before multiplying.
    // The covariance and the reciprocal squared slope can both be out of range.
    let a = ql_math::scaled_math::mul_ratio(sx, x, g);
    let d = ql_math::scaled_math::mul_ratio(sy, y, g);
    let xy = a * d;
    let remote = z.val().abs() >= 36.;
    let scaled_tail = exp2 != 0 || remote;
    let density = if scaled_tail { T::one() } else { z.norm_pdf() };
    let base = dr * xy * density * g.val().signum();
    let (option, digital) = if T::derivative_order() > 2 || dr.val() != 0. {
        let changes = [dr * sx * sy, dr * a * sy, dr * d * sx, dr * xy];
        let [v, mass] = covariance_series([p, q], z, b, changes);
        (base * g * v, base * mass)
    } else {
        let u = p + q - z - b;
        let mut option = base * g;
        let mut digital = -base * u;
        if T::needs_second_order() {
            // Only primals of the quadratic coefficients enter the second jet.
            let (g, b, u) = (g.val(), b.val(), u.val());
            let sum = p.val() + q.val();
            let db = b * (sum - b) - p.val() * q.val();
            let ddb = db * (sum - 2. * b);
            let du = -1. - db;
            let v = u + sum;
            let second = |a: f64| a * (a - b) + du;
            let third = (v - 2. * b) * second(v) + (2. * v - b) * du - db * v - ddb;
            let cash = ql_math::scaled_math::mul_ratio(sx.val(), c.val(), g) * sy.val();
            let opt_rr = xy.val() * second(v) + cash * u;
            let dig_rr = sx.val() * sy.val() * u - cash * second(u) - xy.val() * third;
            let quadratic = base * dr * 0.5;
            option += quadratic * g * opt_rr;
            digital += quadratic * dig_rr;
        }
        (option, digital)
    };
    if exp2 == 0 {
        let amounts = [option, digital * sign, (strike * digital + option) * sign];
        return if remote {
            amounts.map(|cash| super::gaussian_cash(cash, Some(z), None))
        } else {
            amounts
        };
    }
    let pdf0 = Wide::from_log_product(0.398_942_280_401_432_7, -0.5 * z.val() * z.val());
    let pdf_k = pdf0.scale_exp2(exp2);
    let dz = z - z.val();
    let weight = (-dz * (dz * 0.5 + z.val())).exp();
    [
        T::sum_products(&[(pdf_k, [option, weight])]),
        T::sum_products(&[(pdf0 * sign, [digital, weight])]),
        T::sum_products(&[
            (pdf0 * sign, [strike, digital, weight]),
            (pdf_k * sign, [option, T::one(), weight]),
        ]),
    ]
}

pub(super) fn moments<T: Real>(
    factor: &mut OneFactor<'_, T>,
    [level, c]: [T; 2],
    call: bool,
    at: bool,
    [mean, gap]: [T; 2],
    dr: Option<[T; 3]>,
) -> Result<[T; 3], Error> {
    let (a, p, net) = (factor.amounts, factor.loads, factor.net);
    let cuts = cuts_with_net(a.map(Real::val), p.map(Real::val), 0., c.val(), net.val())?;
    let active = p
        .iter()
        .chain(&a)
        .chain([&c])
        .any(|v| v.has_nonzero_derivative_lanes());
    if cuts.atom {
        let stochastic_risk = (p[0] - p[1]).has_nonzero_derivative_lanes()
            || (a[0] + a[1]).has_nonzero_derivative_lanes()
            || dr.is_some();
        return atom(mean, gap, call, at, stochastic_risk).map(|v| factor.constant(v));
    }
    if cuts.tangent && (active || dr.is_some()) {
        return Err(Error::UndefinedRisk);
    }
    if cuts.roots.is_empty() {
        return Ok(factor.constant(if cuts.first_positive == call {
            [if call { gap } else { -gap }, T::one(), mean]
        } else {
            [T::zero(); 3]
        }));
    }
    let narrow = matches!(cuts.roots.as_slice(),[l,h] if
        (h-l)*(1.+l.abs().max(h.abs()).max(p[0].val().abs()).max(p[1].val().abs()))<0.3);
    let complement = narrow && cuts.first_positive == call;
    let call = call != complement;
    let sign = if call { 1. } else { -1. };
    let mut pos = cuts.first_positive;
    let mut low: Option<T> = None;
    let mut result = [T::zero(); 3];
    let xs = |z: T| {
        [
            a[0] * (p[0] * (z - p[0] * 0.5)).exp(),
            a[1] * (p[1] * (z - p[1] * 0.5)).exp(),
        ]
    };
    let parallel = close_opposites(a.map(Real::val), p.map(Real::val));
    let freeze = parallel && active && !narrow && T::derivative_order() <= 2;
    let local = |z: T| {
        if parallel {
            let k_a = i64::from(ql_ad::frexp_bits(a[0].val().abs().max(a[1].val().abs())).1);
            let a_s = scale_exp2(a[0], -k_a);
            let u1 = p[1] * (z - p[1] * 0.5);
            let w = Wide::from_f64;
            let exp1_s = scaled_exp(w(p[1].val()) * (w(z.val()) - w(p[1].val()) * 0.5))
                .scale_exp2(k_a)
                .to_f64();
            return relative_sum(a_s, p, z, scale_exp2(net, -k_a))
                * ((u1 - u1.val()).exp() * exp1_s)
                + c;
        }
        if !narrow {
            let [x, y] = xs(z);
            return x + y + c;
        }
        // Near a fold the slope cancels as well as the value. Expand
        // locally so every coefficient keeps both products until summed.
        let [mut x, mut y] = xs(T::from_f64(z.val()));
        let [mut u, mut v] = wide_legs(a.map(Real::val), p.map(Real::val), z.val(), 0.);
        let center = |w: Wide, t: T| T::from_f64(w.to_f64()) + (t - t.val());
        let mut f = center(u + v + Wide::from_f64(c.val()), x + y + c);
        let mut power = T::one();
        for n in 1..=T::derivative_order() {
            x *= p[0];
            y *= p[1];
            u = u * p[0].val();
            v = v * p[1].val();
            power *= (z - z.val()) / (n as f64);
            f += power * center(u + v, x + y);
        }
        f
    };
    let mut left_shift = None;
    for r in cuts.roots.into_iter().map(Some).chain([None]) {
        let mut right_shift = None;
        let high = if let Some(r) = r {
            if parallel && (active || dr.is_some()) {
                let w = Wide::from_f64;
                let p_w = p.map(|v| w(v.val()));
                let a_w = a.map(|v| w(v.val()));
                let mid_w = (p_w[0] + p_w[1]) * 0.5;
                let mut zeta_w = w(r) - mid_w;
                let j = usize::from((p[0].val() - p[1].val()) * zeta_w.to_f64() <= 0.);
                let m = 1 - j;
                let eval_wide = |zw: Wide| {
                    let d_w = (p_w[m] - p_w[j]) * zw;
                    let wx_rel = a_w[m] * ql_math::scaled_math::scaled_exp_m1(d_w) + w(net.val());
                    let w_exp_j = scaled_exp(p_w[j] * (zw + p_w[m] * 0.5));
                    let w_slope =
                        ((p_w[m] - p_w[j]) * a_w[m] * scaled_exp(d_w) + p_w[j] * wx_rel) * w_exp_j;
                    (d_w, wx_rel, w_exp_j, w_slope)
                };
                let (_, wx0, we0, ws0) = eval_wide(zeta_w);
                if ws0.is_zero() || !ws0.hi.is_finite() {
                    return Err(Error::UndefinedRisk);
                }
                zeta_w = zeta_w - (wx0 * we0 + w(c.val())) / ws0;
                let (d_w, _, w_exp_j, w_slope) = eval_wide(zeta_w);
                if w_slope.is_zero() || !w_slope.hi.is_finite() {
                    return Err(Error::UndefinedRisk);
                }
                let k_slope = w_slope.exp2;
                let k_a = i64::from(ql_ad::frexp_bits(a[0].val().abs().max(a[1].val().abs())).1);
                let a_s = a.map(|v| scale_exp2(v, -k_a));
                let c_s = scale_exp2(c, -k_slope);
                let zeta_0 = zeta_w.to_f64();
                let (lifted_zeta, z) = if active {
                    let slope_s = w_slope.scale_exp2(-k_slope).to_f64();
                    let exp_j_s = w_exp_j.scale_exp2(k_a - k_slope).to_f64();
                    let lz = try_ift_lift_1d_iterated(zeta_0, slope_s, |zeta: T| {
                        let d = (p[m] - p[j]) * zeta;
                        let rel = a_s[m].mul_add(d.exp_m1(), scale_exp2(net, -k_a));
                        let u_j = p[j] * (zeta + p[m] * 0.5);
                        let res = rel * exp_j_s + c_s * (-(u_j - u_j.val())).exp();
                        res - res.val()
                    })
                    .map_err(|_| Error::UndefinedRisk)?;
                    let raw = (p[0] + p[1]) * 0.5 + lz;
                    (lz, T::from_f64(r) + (raw - raw.val()))
                } else {
                    (T::from_f64(zeta_0), T::from_f64(r))
                };
                // Between the two tilted peaks, subtract before rounding.
                if freeze && (r - p[1].val()).abs() <= (p[0].val() - p[1].val()).abs() {
                    right_shift = Some((zeta_w + (p_w[0] - p_w[1]) * 0.5).to_f64());
                }
                if freeze && T::needs_second_order() {
                    // The payoff vanishes at the moving root. Its only
                    // boundary jet through order two is φ(r)|g|(dr)²/2.
                    let density = Wide::from_log_product(0.398_942_280_401_432_7, -0.5 * r * r);
                    let slope = if w_slope.hi < 0. { -w_slope } else { w_slope };
                    let dz = z - r;
                    let boundary = T::sum_products(&[(density * slope * 0.5, [dz, dz])]);
                    result[0] += boundary;
                    result[2] += boundary * sign;
                }
                if let Some(dr) = dr {
                    let w_exp_m = w_exp_j * scaled_exp(d_w);
                    let w_exps = if m == 0 {
                        [w_exp_m, w_exp_j]
                    } else {
                        [w_exp_j, w_exp_m]
                    };
                    let exp_s = w_exps.map(|we| we.scale_exp2(k_a - k_slope).to_f64());
                    if exp_s.iter().any(|v| !v.is_finite()) {
                        return Err(Error::UndefinedRisk);
                    }
                    let u_j = p[j] * (lifted_zeta + p[m] * 0.5);
                    let u_m = u_j + (p[m] - p[j]) * lifted_zeta;
                    let u_live = if m == 0 { [u_m, u_j] } else { [u_j, u_m] };
                    let legs_s = std::array::from_fn(|i| {
                        a_s[i] * ((u_live[i] - u_live[i].val()).exp() * exp_s[i])
                    });
                    let v = legs_s[m] * (p[m] - p[j]);
                    let derivatives = Some([v - c_s * p[j], v * (p[0] + p[1]) - c_s * p[j] * p[j]]);
                    let delta = correlation_terms_scaled(
                        legs_s,
                        p,
                        z,
                        [level - c, c_s],
                        dr,
                        sign,
                        derivatives,
                        k_slope,
                    );
                    for k in 0..3 {
                        result[k] += delta[k];
                    }
                }
                Some(z)
            } else {
                let [x, y] = wide_legs(a.map(Real::val), p.map(Real::val), r, 0.);
                let w_slope = x * p[0].val() + y * p[1].val();
                let u_max = [0, 1]
                    .into_iter()
                    .filter(|&i| a[i].val() != 0. || a[i].has_nonzero_derivative_lanes())
                    .map(|i| (p[i].val() * (r - 0.5 * p[i].val())).abs())
                    .fold(0.0_f64, f64::max);
                let wide_root = !narrow
                    && (u_max > 600.
                        || (!x.is_zero() && x.exp2.abs() > 800)
                        || (!y.is_zero() && y.exp2.abs() > 800)
                        || (!w_slope.is_zero() && w_slope.exp2.abs() > 800));
                if wide_root && (active || dr.is_some()) {
                    let w = Wide::from_f64;
                    let p_w = p.map(|v| w(v.val()));
                    let a_w = a.map(|v| w(v.val()));
                    let eval_legs = |rw: Wide| {
                        let w_exps = [0, 1].map(|i| scaled_exp(p_w[i] * (rw - p_w[i] * 0.5)));
                        let wx = [0, 1].map(|i| w_exps[i] * a_w[i]);
                        let ws = wx[0] * p_w[0] + wx[1] * p_w[1];
                        (w_exps, wx, ws)
                    };
                    let mut r_w = w(r);
                    let (_, wx0, ws0) = eval_legs(r_w);
                    if ws0.is_zero() || !ws0.hi.is_finite() {
                        return Err(Error::UndefinedRisk);
                    }
                    r_w = r_w - (wx0[0] + wx0[1] + w(c.val())) / ws0;
                    let (w_exps, _, w_slope) = eval_legs(r_w);
                    if w_slope.is_zero() || !w_slope.hi.is_finite() {
                        return Err(Error::UndefinedRisk);
                    }
                    let k_slope = w_slope.exp2;
                    let k_a = [0, 1].map(|i| {
                        if a[i].val() == 0. {
                            0
                        } else {
                            i64::from(ql_ad::frexp_bits(a[i].val().abs()).1)
                        }
                    });
                    let a_s = [0, 1].map(|i| scale_exp2(a[i], -k_a[i]));
                    let c_s = scale_exp2(c, -k_slope);
                    let exp_s = [0, 1].map(|i| {
                        if a[i].val() == 0. && !a[i].has_nonzero_derivative_lanes() {
                            0.
                        } else {
                            w_exps[i].scale_exp2(k_a[i] - k_slope).to_f64()
                        }
                    });
                    if exp_s.iter().any(|v| !v.is_finite()) {
                        return Err(Error::UndefinedRisk);
                    }
                    let r_0 = r_w.to_f64();
                    let (lifted_r, z) = if active {
                        let slope_s = w_slope.scale_exp2(-k_slope).to_f64();
                        let lz = try_ift_lift_1d_iterated(r_0, slope_s, |z: T| {
                            let legs_s = [0, 1].map(|i| {
                                let u = p[i] * (z - p[i] * 0.5);
                                a_s[i] * ((u - u.val()).exp() * exp_s[i])
                            });
                            let res = legs_s[0] + legs_s[1] + c_s;
                            res - res.val()
                        })
                        .map_err(|_| Error::UndefinedRisk)?;
                        (lz, T::from_f64(r) + (lz - lz.val()))
                    } else {
                        (T::from_f64(r_0), T::from_f64(r))
                    };
                    if let Some(dr) = dr {
                        let legs_s = [0, 1].map(|i| {
                            let u = p[i] * (lifted_r - p[i] * 0.5);
                            a_s[i] * ((u - u.val()).exp() * exp_s[i])
                        });
                        let delta = correlation_terms_scaled(
                            legs_s,
                            p,
                            z,
                            [level - c, c_s],
                            dr,
                            sign,
                            None,
                            k_slope,
                        );
                        for k in 0..3 {
                            result[k] += delta[k];
                        }
                    }
                    Some(z)
                } else {
                    let z = if active {
                        // Digital risk includes the full moving exercise boundary.
                        let slope = w_slope.to_f64();
                        try_ift_lift_1d_iterated(r, slope, local)
                            .map_err(|_| Error::UndefinedRisk)?
                    } else {
                        T::from_f64(r)
                    };
                    if let Some(dr) = dr {
                        let legs = xs(z);
                        let delta = correlation_terms(legs, p, z, [level - c, c], dr, sign, None);
                        for k in 0..3 {
                            result[k] += delta[k];
                        }
                    }
                    Some(z)
                }
            }
        } else {
            None
        };
        if pos == call {
            factor.record(low, high);
        }
        if pos == call
            && narrow
            && let (Some(l), Some(h)) = (low, high)
        {
            // Integrate the short interval directly. Subtracting three CDF
            // differences loses the premium, which is cubic in its width.
            let rule = ql_math::quadrature::gauss_legendre(8);
            let half = (h - l) * 0.5;
            for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = l + half * (1. + u);
                let m = half * z.norm_pdf() * w;
                let residual = local(z);
                result[0] += residual * sign * m;
                result[1] += m;
                result[2] += (residual + (level - c)) * m;
            }
        } else if pos == call {
            let prob = mass(low, high, T::zero());
            result[1] += prob;
            if parallel {
                // Transport the first tilted mass from the second without
                // rounding their almost coincident endpoints together.
                let increment = |cut: Option<T>| {
                    let Some(left) = cut else { return T::zero() };
                    let h = p[1] - p[0];
                    if left.val().abs() < 36. {
                        return a[0] * ql_math::normal_cdf_increment(left, h);
                    }
                    // Integrate the tiny interval in cash so even a density
                    // that rounds to zero can contribute a finite premium.
                    let mid = left + h * 0.5;
                    let shift = h * 0.15_f64.sqrt();
                    let weighted = |t| super::gaussian_cash(a[0] * h, Some(t), None);
                    weighted(mid) * (4. / 9.)
                        + (weighted(mid - shift) + weighted(mid + shift)) * (5. / 18.)
                };
                let endpoint = |z: T| if freeze { T::from_f64(z.val()) } else { z };
                let (l, h) = (low.map(endpoint), high.map(endpoint));
                let relative = |z: Option<T>, shift: Option<f64>| match shift {
                    Some(v) => Some(T::from_f64(v) - (p[1] - p[1].val())),
                    None => z.map(|x| x - p[1]),
                };
                let (l1, h1) = (relative(l, left_shift), relative(h, right_shift));
                let legs = cash_mass(l, h, p[1], net) + (increment(h1) - increment(l1));
                let cash = cash_mass(l, h, T::zero(), c);
                let mut asset = legs + cash_mass(low, high, T::zero(), level);
                if freeze {
                    let moving = cash_mass(low, high, T::zero(), c);
                    asset += cash - moving;
                }
                result[0] += (legs + cash) * sign;
                result[2] += asset;
            } else if [low, high]
                .into_iter()
                .flatten()
                .any(|z| z.val().abs() >= 36. || p.iter().any(|v| (z.val() - v.val()).abs() >= 36.))
            {
                let legs = cash_mass(low, high, p[0], a[0]) + cash_mass(low, high, p[1], a[1]);
                result[0] += (legs + cash_mass(low, high, T::zero(), c)) * sign;
                result[2] += legs + cash_mass(low, high, T::zero(), level);
            } else {
                let m0 = mass(low, high, p[0]);
                let m1 = mass(low, high, p[1]);
                result[0] += a[0].mul_add(m0, a[1].mul_add(m1, c * prob)) * sign;
                result[2] += a[0].mul_add(m0, a[1].mul_add(m1, level * prob));
            }
        }
        low = high;
        left_shift = right_shift;
        pos = !pos;
    }
    if complement {
        factor.flip();
        Ok([
            result[0] - gap * sign,
            T::one() - result[1],
            mean - result[2],
        ])
    } else {
        Ok(result)
    }
}
