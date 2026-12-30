//! Student quantiles and the common upper/lower t-copula tail coefficient.
pub(crate) mod fixed;
use crate::copulas_stats_ext::density_ratio_change;
use crate::{MathError, brent_solve, quadrature::gauss_legendre};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as W, TapeScope};

// z² = n log(1 + x²/n) maps a positive Student variate x to a half-normal
// kernel times sqrt(h/(1-exp(-h))), h=z²/n. Differentiate this integral
// before normalizing, as in Askitis (2017), equations (7), (10) and (11).
// For n below one use an extra factor sqrt(n) in numerator and denominator.
struct Radial {
    n: f64,
    norm: [f64; 3],
}

fn bernoulli_minus_one(h: f64) -> f64 {
    if h < 0.01 {
        let q = h * h;
        q * (1. / 12. + q * (-1. / 720. + q * (1. / 30240. - q / 1_209_600.))) - 0.5 * h
    } else {
        h / h.exp_m1() - 1.
    }
}

impl Radial {
    fn new(n: f64) -> Self {
        let mut law = Self { n, norm: [0.; 3] };
        law.norm = law.integral(0., false);
        law
    }

    // Log derivative n f_n/f and scaled second derivative n² f_nn/f at fixed z.
    fn amplitude(&self, z: f64) -> [f64; 3] {
        let h = z * z / self.n;
        if h >= 80. {
            return if self.n < 1. {
                [z, 0., 0.]
            } else {
                [z / self.n.sqrt(), -0.5, 0.75]
            };
        }
        let b = bernoulli_minus_one(h);
        let mut f = if h == 0. {
            1.
        } else {
            (h / -(-h).exp_m1()).sqrt()
        };
        let mut score = 0.5 * b;
        if self.n < 1. {
            f *= self.n.sqrt();
            score = 0.5 * (if h == 0. { 1. } else { h / h.exp_m1() });
        }
        [f, score, score * (score - 1.) + 0.5 * (1. + b) * (h + b)]
    }

    // Below z integrate the central mass. Above z remove exp(-z²/2)
    // from all three integrals to keep the far tail representable.
    fn integral(&self, z: f64, central: bool) -> [f64; 3] {
        let mut totals = [0.; 3];
        self.integrate(z, central, |_, w, [_, g, h]| {
            totals[0] += w;
            totals[1] = w.mul_add(g, totals[1]);
            totals[2] = w.mul_add(h, totals[2]);
        });
        totals
    }

    fn integrate(&self, z: f64, central: bool, mut add: impl FnMut(f64, f64, [f64; 3])) {
        let base = if central { 0. } else { z };
        let rule = gauss_legendre(24);
        let mut start = 0.;
        let mut panel = |end: f64| {
            if end <= start {
                return;
            }
            let half = 0.5 * (end - start);
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let d = half.mul_add(1. + node, start);
                let amp = self.amplitude(base + d);
                let w = weight * half * amp[0] * (-d * (base + 0.5 * d)).exp();
                add(base + d, w, amp);
            }
            start = end;
        };
        // At tiny n the shape derivatives are confined to z = O(sqrt(n)).
        if self.n < 0.25 {
            for y in [1., 3., 6., 10.] {
                let t = self.n.sqrt() * y;
                if central && t >= z {
                    break;
                }
                panel(t - base);
            }
        }
        if central {
            panel(z);
        } else {
            for h in [4., 16., 40., 110.] {
                panel(h / ((z * z + h).sqrt() + z));
            }
        }
    }

    fn probability(&self, z: f64) -> [f64; 3] {
        let [m, u, v] = self.integral(z, z < 1.);
        let [d, a, b] = self.norm;
        let f = m / d;
        let g = (u - f * a) / d;
        [f, g, (v - f * b - 2. * g * a) / d]
    }

    fn quantile(&self, p: f64) -> Result<f64, MathError> {
        if p == 0.5 {
            return Ok(0.);
        }
        let tail = 2. * p.min(1. - p);
        let middle = (2. * p - 1.).abs();
        // Keep both a nearly central probability and a subnormal tail.
        let residual = |z: f64| {
            let mass = self.integral(z, z < 1.)[0] / self.norm[0];
            if tail > 0.5 {
                if z < 1. {
                    mass - middle
                } else {
                    tail - mass * (-0.5 * z * z).exp()
                }
            } else if z < 1. {
                tail.ln() - (-mass).ln_1p()
            } else {
                0.5 * z * z + (tail.ln() - mass.ln())
            }
        };
        brent_solve(residual, 0., 40., 0., 160)
    }
}

fn lift<T: Real>(
    inputs: [T; 2],
    value: f64,
    grad: [W; 2],
    [xx, xy, yy]: [W; 3],
) -> Result<T, MathError> {
    if !value.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    TapeScope::rollback_on_err(|| {
        let y = T::lift_jet2(
            &inputs,
            value,
            &Jet2Term {
                grad,
                hess: [[xx, xy], [xy, yy]],
            },
        );
        finite(y)
    })
}

fn validate<T: Real>(x: T, nu: T, valid: bool) -> Result<(), MathError> {
    if !x.all_lanes_finite() || !nu.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !valid || nu.val() <= 0. {
        return Err(MathError::NotBracketed);
    }
    Ok(())
}

/// Common lower and upper tail dependence of a bivariate t copula,
/// I_{(1+rho)/2}((nu+1)/2,1/2) (Demarta & McNeil, Proposition 1).
/// The endpoints are valid for fixed correlation. Moving correlation at a
/// boundary is outside the open differentiability domain.
pub fn student_t_copula_tail<T: Real>(rho: T, nu: T) -> Result<T, MathError> {
    let r = rho.val();
    validate(rho, nu, r.abs() <= 1.)?;
    if r.abs() == 1. {
        if rho.has_nonzero_derivative_lanes() {
            return Err(MathError::Singular);
        }
        return Ok(T::from_f64(if r > 0. { 1. } else { 0. }));
    }
    let n = nu.val() + 1.;
    let t = (1. + r) * 0.5;
    let u = (1. - r) * 0.5;
    let log_t = if r > 0. { (-u).ln_1p() } else { t.ln() };
    let z2 = -n * log_t;
    if z2 > 10000. {
        return Ok(T::zero());
    }
    let z = z2.sqrt();
    let law = Radial::new(n);
    let [m, a, b] = law.probability(z);
    let [f, score, _] = law.amplitude(z);
    let [norm, g, _] = law.norm;
    let scale = W::from_log_product(1., -0.5 * z2);
    let frac = if z < 1. { -W::from_f64(1.) } else { scale };
    let value = if z < 1. { 1. - m } else { (scale * m).to_f64() };
    let sz = -scale * (f / norm);
    let zr = -0.5 * n / (z * (1. + r));
    let dr = sz * zr;
    let dn = (frac * a + sz * (0.5 * z)) / n;
    let width = (1. - r) * (1. + r);
    // Keep both the small-shape term at rho=0 and the residual near rho=−1.
    let rho_score = (W::from_f64(1.) - W::from_f64(r)) * (0.5 * nu.val()) + W::from_f64(r);
    if T::derivative_order() > 2 {
        return TapeScope::rollback_on_err(|| {
            let dt = (nu - nu.val()) / n;
            let (shift, ratio) = law.shape_changes(z, dt, true);
            let slope = ratio * (dt * (-0.5 * z2)).exp();
            let gap = (rho - r) / width;
            // 2(1−r²)F″ = (ν(1−r)+2r) F′ for the beta tail.
            let delta = density_ratio_change(
                gap,
                true,
                [
                    (nu - nu.val()) * u + rho_score.to_f64(),
                    T::from_f64(2. * r),
                    -nu * (0.5 * width),
                    T::from_f64(width),
                ],
            );
            finite(
                T::from_f64(value)
                    + scale_coeff(frac, shift)
                    + scale_coeff(dr * width, slope * gap * (delta + 1.)),
            )
        });
    }
    let drr = dr * rho_score / width;
    let drn = dr * (0.5 - g / norm - 0.5 * z2) / n;
    let dnn = (frac * b + sz * z * (0.5 * score - g / norm - 0.25 * (1. + z2))) / n / n;
    lift([rho, nu], value, [dr, dn], [drr, drn, dnn])
}

/// Quantile of a standard Student distribution for 0 < p < 1 and nu > 0.
/// Both probability and degrees of freedom can be active. Only the final
/// implicit derivatives are recorded on a caller's tape.
pub fn student_t_quantile_active<T: Real>(p: T, nu: T) -> Result<T, MathError> {
    validate(p, nu, p.val() > 0. && p.val() < 1.)?;
    let n = nu.val();
    let law = Radial::new(n);
    let z = law.quantile(p.val())?;
    let sign = if p.val() < 0.5 { -1. } else { 1. };
    let h = z * z / n;
    if h > 3000. {
        return Err(MathError::NonFiniteEvaluation);
    }
    let (x, dx) = from_radial(z, h, sign);
    let value = x.to_f64();
    if !value.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !p.has_nonzero_derivative_lanes() && !nu.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(value));
    }
    if T::derivative_order() > 2 {
        return TapeScope::rollback_on_err(|| law.expansion(nu, value, z, h).inverse(p, value));
    }
    let ([fx, fn_], [fxx, fxn, fnn]) = law.cdf_risk(z, h, sign, x, dx);
    // Implicit derivatives of F(x, nu) = p on the solved radial branch.
    let dp = W::from_f64(1.) / fx;
    let dn = -fn_ * dp;
    let dpp = -fxx * dp * dp * dp;
    let dpn = -(fxn + fxx * dn) * dp * dp;
    let dnn = -(fnn + dn * (fxn * 2. + fxx * dn)) * dp;
    lift([p, nu], value, [dp, dn], [dpp, dpn, dnn])
}

/// Cumulative probability of the standard Student law with derivatives
/// in both the observation and the positive degrees of freedom.
pub fn student_t_cdf_active<T: Real>(x: T, nu: T) -> Result<T, MathError> {
    validate(x, nu, true)?;
    let n = nu.val();
    if !nu.has_nonzero_derivative_lanes() {
        return fixed::student_t_cdf(x, n).map_err(|_| MathError::NonFiniteEvaluation);
    }
    let a = x.val().abs();
    let t = a / n.sqrt();
    let h = if t > 1e150 {
        2. * a.ln() - n.ln()
    } else {
        (t * t).ln_1p()
    };
    let z = if h < 1e-14 {
        a * (1. - 0.25 * h)
    } else {
        (n * h).sqrt()
    };
    let value = fixed::student_t_cdf_f64(x.val(), n).map_err(|_| MathError::MaxIterations)?;
    if z > 100. {
        return Ok(T::from_f64(value));
    }
    let sign = if x.val() < 0. { -1. } else { 1. };
    let law = Radial::new(n);
    if T::derivative_order() > 2 {
        return TapeScope::rollback_on_err(|| {
            finite(law.expansion(nu, x.val(), z, h).evaluate(x, value, true))
        });
    }
    let (_, dx) = from_radial(z, h, sign);
    let (grad, hess) = law.cdf_risk(z, h, sign, W::from_f64(x.val()), dx);
    lift([x, nu], value, grad, hess)
}

fn from_radial(z: f64, h: f64, sign: f64) -> (W, W) {
    let hz = W::from_log_product(1., 0.5 * h);
    let jac = if h == 0. {
        1.
    } else {
        (h / -(-h).exp_m1()).sqrt()
    };
    let x = hz * (sign * z / jac);
    (x, hz * jac)
}

impl Radial {
    fn cdf_risk(&self, z: f64, h: f64, sign: f64, x: W, dx: W) -> ([W; 2], [W; 3]) {
        let n = self.n;
        let [f, score, _] = self.amplitude(z);
        let [norm, g, _] = self.norm;
        let [_, a, b] = self.probability(z);
        // Differentiate the radial integral at fixed x. The moving endpoint
        // contributes n*z_n = z*u and n²*z_nn = -z*(u² + q²/(2h)).
        let half = W::from_f64(0.5 * sign);
        let scale = W::from_log_product(0.5 * sign, -0.5 * z * z);
        let frac = if z < 1. { half } else { -scale };
        let fz = scale * (f / norm);
        let b1 = bernoulli_minus_one(h);
        let q = -(-h).exp_m1();
        let q_over_h = 1. / (1. + (h + b1));
        let u = (h + b1) * (0.5 * q_over_h);
        let cn = g / norm;
        let dn = (frac * a + fz * z * u) / n;
        let curvature = 2. * (score - cn) * u - (1. + b1 + z * z) * u * u - 0.5 * q * q_over_h;
        let dnn = (frac * b + fz * z * curvature) / n / n;
        let fx = fz * sign / dx;
        let fxx = -fx * x * (n + 1.) / (W::from_f64(n) + x * x);
        let norm_score = if n < 1. { 0.5 - cn } else { -cn };
        let fxn = fx * (norm_score + 0.5 * q - z * z * u) / n;
        ([fx, dn], [fxx, fxn, dnn])
    }
}

// The logarithmic density slope is rational (Shaw et al., §3.1).
// In u = λ(x−x₀), λ² = (n+1)/(n+x₀²), the ratio to the density at x₀ is
// (1+r(2au+u²))^(−1/(2r)), where a = λx₀ and r = 1/(n+1).
struct Expansion<T> {
    lambda: W,
    mass: W,
    a: T,
    r: T,
    stretch: T,
    relative: T,
    shift: T,
}

fn scale_coeff<T: Real>(c: W, x: T) -> T {
    let v = c.to_f64();
    if v.is_normal() {
        x * v
    } else {
        T::sum_products(&[(c, [x])])
    }
}

impl<T: Real> Expansion<T> {
    fn fixed(x: f64, n: f64) -> Self {
        let lambda = W::from_f64((n + 1.).sqrt()) / n.sqrt().hypot(x);
        Self {
            lambda,
            mass: W::from_log_product(1., fixed::log_pdf(x, n)) / lambda,
            a: T::from_f64((lambda * x).to_f64()),
            r: T::from_f64(1. / (n + 1.)),
            stretch: T::one(),
            relative: T::one(),
            shift: T::zero(),
        }
    }

    // Differentiate the density ratio by coefficient comparison. Integrating
    // each term also gives the CDF increment, in units of f(x₀)/λ.
    fn ratio_change(&self, u: T, cumulative: bool) -> T {
        density_ratio_change(
            u,
            cumulative,
            [-self.a, -self.r * self.a * 2., self.r - 1., -self.r],
        )
    }

    fn evaluate(&self, x: T, base: f64, cumulative: bool) -> T {
        if self.mass.is_zero() {
            return T::from_f64(base);
        }
        let u = scale_coeff(self.lambda, x - x.val()) * self.stretch;
        let delta = self.ratio_change(u, cumulative);
        let change = if cumulative {
            scale_coeff(self.mass, self.shift + self.relative * u * (delta + 1.))
        } else {
            scale_coeff(self.mass * self.lambda, delta)
        };
        T::from_f64(base) + change
    }

    fn inverse(&self, p: T, base: f64) -> Result<T, MathError> {
        let target =
            (scale_coeff(W::from_f64(1.) / self.mass, p - p.val()) - self.shift) / self.relative;
        let u = ql_ad::try_ift_lift_1d_iterated(0., 1., |u: T| {
            (u - target) + u * self.ratio_change(u, true)
        })
        .map_err(|_| MathError::NonFiniteEvaluation)?;
        finite(T::from_f64(base) + scale_coeff(W::from_f64(1.) / self.lambda, u / self.stretch))
    }
}

fn finite<T: Real>(y: T) -> Result<T, MathError> {
    y.all_lanes_finite()
        .then_some(y)
        .ok_or(MathError::NonFiniteEvaluation)
}

// Keep x and both integration limits fixed as the shape n moves to n(1+t).
// With h=log(1+x²/n), y²=nh, w=1−exp(−h), the unnormalized density ratio is
// exp(−y²t/2) (1−wt/(1+t))^(−(1+n+nt)/2). Expand its logarithm, then use
// P' = P (log P)' to accumulate the shape coefficients off the caller's tape.
fn shape_series(h: f64, y2: f64, n: f64, log: &mut [f64], ratio: &mut [f64]) {
    let w = -(-h).exp_m1();
    let delta = if h >= 80. {
        y2 - n
    } else {
        let b = h + bernoulli_minus_one(h);
        y2 * b / (1. + b)
    };
    log[1] = (w - delta) * 0.5;
    // The running mean of exp(−kh)−1 retains the Gaussian limit.
    let mut avg = 0.;
    let mut sign = -1.;
    for (j, a) in log.iter_mut().enumerate().skip(2) {
        let k = j as f64;
        let change = (-(k - 1.) * h).exp_m1() - avg;
        avg += change / k;
        *a = sign * 0.5 * (w * (avg + 1.) + n * w * (change / k));
        sign = -sign;
    }
    ratio[0] = 1.;
    for m in 1..ratio.len() {
        let sum = (1..=m)
            .map(|i| (i as f64) * log[i] * ratio[m - i])
            .sum::<f64>();
        ratio[m] = sum / (m as f64);
    }
}

fn poly_change<T: Real>(v: &[f64], dt: T) -> T {
    v[1..]
        .iter()
        .rev()
        .fold(T::zero(), |acc, &c| (acc + c) * dt)
}

impl Radial {
    // A fixed beta endpoint has the simpler density ratio exp(−y²t/2).
    fn shape_changes<T: Real>(&self, z: f64, dt: T, beta: bool) -> (T, T) {
        if !dt.has_nonzero_derivative_lanes() {
            return (T::zero(), T::one());
        }
        let size = T::derivative_order() + 1;
        let mut log = vec![0.; size];
        let mut a = vec![0.; size];

        let mut mass = |b: f64, central: bool| {
            let mut s = vec![0.; size];
            self.integrate(b, central, |y, w, _| {
                if beta {
                    a[0] = 1.;
                    for j in 1..size {
                        a[j] = -0.5 * y * y * a[j - 1] / (j as f64);
                    }
                } else {
                    shape_series(y * y / self.n, y * y, self.n, &mut log, &mut a);
                }
                for (u, &c) in s.iter_mut().zip(&a) {
                    *u = w.mul_add(c, *u);
                }
            });
            (s[0], poly_change(&s, dt))
        };
        let (d, dd) = mass(0., false);
        let (m, dm) = mass(z, z < 1.);
        let dn = dd + d;
        ((dm - dd * (m / d)) / dn, T::from_f64(d) / dn)
    }

    fn expansion<T: Real>(&self, nu: T, x: f64, z: f64, h: f64) -> Expansion<T> {
        let n = self.n;
        let mut jet = Expansion::fixed(x, n);
        if !nu.has_nonzero_derivative_lanes() {
            return jet;
        }
        let dt = scale_coeff(W::from_f64(1.) / n, nu - n);
        let (shift, ratio) = self.shape_changes(z, dt, false);
        let mut a = vec![0.; T::derivative_order() + 1];
        let mut log = a.clone();
        let sign = if x < 0. { -1. } else { 1. };
        let beta = if z < 1. {
            W::from_f64(0.5 * sign)
        } else {
            W::from_log_product(-0.5 * sign, -0.5 * z * z)
        };
        jet.shift = scale_coeff(beta / jet.mass, shift);
        shape_series(h, z * z, n, &mut log, &mut a);
        jet.stretch = (dt * (-(-h).exp_m1() - jet.r.val()) / (dt * (-h).exp() + 1.) + 1.).sqrt();
        jet.a *= jet.stretch;
        jet.r /= dt * (n / (n + 1.)) + 1.;
        jet.relative = (poly_change(&a, dt) + 1.) * ratio / jet.stretch;
        jet
    }
}
