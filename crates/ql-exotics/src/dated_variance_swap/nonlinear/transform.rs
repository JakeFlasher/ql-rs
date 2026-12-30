//! Laplace inversion of a put on remaining variation and of the square-root
//! payoff. The observation resolver supplies the *same* partially known return.
use super::{E, Result, Term, VarianceTransformOptions, checked, term, w};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, sum_products};
use ql_math::quadrature_ode::gauss_kronrod_integrate_report_with_relative_tol as integrate;
use ql_math::scaled_math::scaled_exp;
use ql_models::{
    Complex,
    variance_window_transform::{CirVarianceWindow, VarianceWindowTransformError},
};
use std::f64::consts::PI;
pub(super) enum FutureLaw<T: Real> {
    Gaussian(Vec<(T, T)>),
    Cir(CirVarianceWindow<T>),
}
impl<T: Real> FutureLaw<T> {
    fn spread(&self) -> (f64, T, bool) {
        match self {
            Self::Cir(c) => (
                c.standard_deviation(),
                c.variance(),
                c.active_absorbing_boundary(),
            ),
            Self::Gaussian(v) => {
                let mut sd = 0_f64;
                let mut terms = vec![];
                let mut birth = false;
                for &(m, v) in v {
                    sd = sd
                        .hypot(v.val() * 2_f64.sqrt())
                        .hypot(2. * m.val() * v.val().sqrt());
                    terms.push((w(2.), [v, v, T::one()]));
                    terms.push((w(4.), [m, m, v]));
                    birth |= v.val() == 0. && v.has_nonzero_derivative_lanes();
                }
                (sd, sum_products(&terms), birth)
            }
        }
    }
    fn transform(&self, u: Complex<T>, centered: bool) -> Result<Complex<T>> {
        match self {
            Self::Cir(c) => Ok(if centered {
                c.centered_log_laplace(u)?
            } else {
                c.log_laplace(u)?
            }),
            Self::Gaussian(xs) => {
                let mut z = Complex::zero();
                for &(m, v) in xs {
                    let a = u * (v * 2.);
                    if a.re.val() <= -1. {
                        return Err(VarianceWindowTransformError::MomentExplosion.into());
                    }
                    let b = Complex::one() + a;
                    let um = u * m * m;
                    if centered {
                        let rem = if a.re.val().hypot(a.im.val()) < 0.03 {
                            let mut p = Complex::from_f64(1. / 12., 0.);
                            for j in (2..12).rev() {
                                p = Complex::from_f64(1. / j as f64, 0.) - a * p
                            }
                            a * a * p
                        } else {
                            a - b.ln()
                        };
                        z = z + rem * T::from_f64(0.5) + um * (a / b);
                    } else {
                        let log = if a.im.val() == 0. && !a.im.has_nonzero_derivative_lanes() {
                            Complex::from_real(a.re.ln_1p())
                        } else {
                            b.ln()
                        };
                        z = z - log * T::from_f64(0.5) - um / b;
                    }
                }
                checked(z.re)?;
                checked(z.im)?;
                Ok(z)
            }
        }
    }
}
fn clamp_nonnegative<T: Real>(ans: T, tol: f64) -> Result<T> {
    let ans = checked(ans)?;
    if ans.val() >= 0. {
        Ok(ans)
    } else if ans.val() >= -tol {
        Ok(if ans.has_nonzero_derivative_lanes() {
            ans - T::from_f64(ans.val())
        } else {
            T::zero()
        })
    } else {
        Err(E::Numerical)
    }
}

// For X ~ N(m,v), integrate (h−gX²)+ on X = sqrt(h/g) u. The two
// endpoint terms of the usual formula are O(sqrt(h)), the floor O(h^1.5).
// Integrate (1−u²) times the even Hermite terms of the density instead.
fn small_gaussian_floor<T: Real>(m: T, v: T, h: T, g: f64) -> Result<Term<T>> {
    let s = v.sqrt();
    let a = m / s;
    let r2 = h / v / g;
    let mut previous = T::zero();
    let mut even = T::one();
    let mut sum = T::from_f64(1. / 3.);
    let order = if a.val().abs() * r2.val().sqrt() > 1. {
        24
    } else {
        12
    };
    for j in 1..=order {
        let n = 2. * j as f64;
        // even = He_n(a) r^n / n!, with r² = h/(gv).
        let next = ((a * a - (2. * n - 3.)) * even - r2 * previous) * r2 / (n * (n - 1.));
        (previous, even) = (even, next);
        sum += even / ((n + 1.) * (n + 3.));
    }
    // Factor h sqrt(h) through second order as (h₀ + p dh)(√h₀ + q dh/√h₀).
    // With p+q=3/2 and 2pq=3/4 both slopes fit even for subnormal h₀.
    let (x, y) = if T::has_nested_derivatives() {
        (h, h.sqrt())
    } else {
        let d = h - h.val();
        let root = h.val().sqrt();
        let p = (3. + 3_f64.sqrt()) * 0.25;
        let q = 1.5 - p;
        (d * p + h.val(), d * (q / root) + root)
    };
    let z = a.val();
    let density = ((a - z) * (a + z) * -0.5).exp();
    let unit = scaled_exp(w(-0.5 * z * z)) / g.sqrt();
    Ok((
        unit,
        [x, checked(y / s * density * sum * (4. / (2. * PI).sqrt()))?],
    ))
}

pub(super) struct Inversion<'a, T: Real> {
    law: &'a FutureLaw<T>,
    g: f64,
    sd: f64,
    var: T,
    birth: bool,
    opt: VarianceTransformOptions,
    pub used: usize,
}
impl<'a, T: Real> Inversion<'a, T> {
    pub fn new(law: &'a FutureLaw<T>, g: Wide, opt: VarianceTransformOptions) -> Result<Self> {
        let (sd, var, birth) = law.spread();
        let g = g.to_f64();
        if !sd.is_finite() || !g.is_finite() || g <= 0. || !var.all_lanes_finite() {
            return Err(E::Numerical);
        }
        Ok(Self {
            law,
            g,
            sd,
            var,
            birth,
            opt,
            used: 0,
        })
    }
    fn at(&mut self, u: Complex<T>, center: bool) -> Result<Complex<T>> {
        if self.used >= self.opt.max_evaluations {
            return Err(E::WorkLimit);
        }
        self.used += 1;
        self.law.transform(u, center)
    }
    fn integral(
        &mut self,
        mut f: impl FnMut(&mut Self, f64) -> Result<T>,
        lo: f64,
        hi: f64,
        abs: f64,
        rel: f64,
    ) -> Result<T> {
        let rem = self.opt.max_evaluations.saturating_sub(self.used);
        let mut err = None;
        let v = integrate(
            |x| match f(self, x) {
                Ok(y) => y,
                Err(e) => {
                    err = Some(e);
                    T::from_f64(f64::NAN)
                }
            },
            lo,
            hi,
            abs,
            rel,
            rem,
        );
        if let Some(e) = err {
            return Err(e);
        }
        v.map(|v| v.value).map_err(|e| {
            if matches!(e, ql_math::MathError::MaxIterations) {
                E::WorkLimit
            } else {
                E::Numerical
            }
        })
    }
    pub fn volatility(&mut self, m: T, known: T, full: &[super::Term<T>]) -> Result<(T, T)> {
        if m.val() < 0. {
            return Err(E::Numerical);
        }
        if m.val() < f64::MIN_POSITIVE
            && self.sd == 0.
            && !self.birth
            && !self.var.has_nonzero_derivative_lanes()
        {
            // A deterministic annual variance may underflow before its square root.
            let scaled = super::scaled_rate(full, 1022)?;
            if scaled.val() > 0. {
                return Ok((checked(scaled.sqrt() * 2f64.powi(-511))?, T::zero()));
            }
        }
        if m.val() == 0. {
            if m.has_nonzero_derivative_lanes() || self.birth {
                return Err(E::BoundaryRisk);
            }
            return Ok((T::zero(), T::zero()));
        }
        let root = m.sqrt();
        if self.sd == 0. {
            if self.birth {
                return Err(E::BoundaryRisk);
            }
            let corr = if self.var.has_nonzero_derivative_lanes() {
                -(self.var / root / m) * (self.g * self.g / 8.)
            } else {
                T::zero()
            };
            return Ok((root, checked(corr)?));
        }
        let sc = m.val();
        let rsc = sc.sqrt();
        let abs = self.opt.absolute_tolerance;
        let rel = self.opt.relative_tolerance;
        let delta = self.integral(
            |s, x| {
                let y = x / (1. - x);
                let q = y * y / sc;
                let u = Complex::from_real(T::from_f64(q * s.g));
                let log = s.at(u, false)?.re - known * q;
                // Put the small Jensen correction in its own term. Subtracting two
                // nearly identical fair volatility quotes loses this cash.
                let diff = if log.val() < -745. {
                    (-m * q).exp()
                } else {
                    let c = s.at(u, true)?.re;
                    log.exp() * (-c).exp_m1()
                };
                checked(diff * (rsc / PI.sqrt() / (x * x)))
            },
            0.,
            1.,
            abs,
            rel,
        )?;
        Ok((root, delta))
    }
    pub fn time_value(&mut self, gap: T, h: T) -> Result<Term<T>> {
        if let FutureLaw::Gaussian(v) = self.law
            && let [(m, v)] = v.as_slice()
            && h.val() > 0.
            && v.val() > 0.
        {
            let s = v.val().sqrt();
            let r = h.val().sqrt() / self.g.sqrt() / s;
            if r <= 0.5 && r * (m.val() / s).abs() <= 8. {
                return small_gaussian_floor(*m, *v, h, self.g);
            }
        }
        let sd = self.sd * self.g;
        if sd > 0.
            && gap.val() < -2.5 * sd
            && h.val() > 0.
            && !matches!(self.law,FutureLaw::Gaussian(v) if v.len()==1)
        {
            // Wide, skewed laws can retain substantial right-wing premiums.
            // There parity is well conditioned and avoids a slow tilted tail.
            if sd > 0.15 * (h.val() + gap.val()) {
                let ordinary = TapeScope::rollback_on_err(|| {
                    let v = self.ordinary_time_value(gap, h)?;
                    (v.val() > 1e-6 * h.val().max(sd))
                        .then_some(v)
                        .ok_or(E::Numerical)
                });
                match ordinary {
                    Ok(v) => return Ok(term(v, 1.)),
                    Err(E::Numerical) => (),
                    Err(e) => return Err(e),
                }
            }
            return self.tilted_call(gap, h);
        }
        Ok(term(self.ordinary_time_value(gap, h)?, 1.))
    }
    // A wing call is not a put minus two almost identical large amounts.
    // Invert its bilateral Laplace transform directly on the admissible
    // positive-moment contour: E[(X-H)+]=∫ e^(-sH) M_X(s)/s² dy /π.
    fn tilted_call(&mut self, gap: T, h: T) -> Result<Term<T>> {
        let shifted = |s: &mut Self, z: Complex<T>| -> Result<Complex<T>> {
            let u = z / h;
            Ok(s.at(u * T::from_f64(s.g), true)? - u * gap)
        };
        let log_mod = |s: &mut Self, a: f64, t: f64| {
            TapeScope::probe(|| shifted(s, Complex::from_f64(-a, t)).map(|x| x.re.val()))
        };
        let mut best = (0., 0.);
        let mut probe = |s: &mut Self, a: f64| -> Result<f64> {
            match log_mod(s, a, 0.) {
                Ok(x) => {
                    if x < best.1 {
                        best = (a, x)
                    }
                    Ok(x)
                }
                Err(E::Transform(VarianceWindowTransformError::MomentExplosion)) => {
                    Ok(f64::INFINITY)
                }
                Err(e) => Err(e),
            }
        };
        // Bracket and approach the Esscher mean E_s X = H. The contour is
        // detached: neither its optimum nor its numerical grid is a cash risk.
        let mut hi = 1.;
        let mut shrunk = false;
        let mut val = probe(self, hi)?;
        while !val.is_finite() {
            shrunk = true;
            hi *= 0.5;
            if hi == 0. {
                return Err(E::Numerical);
            }
            val = probe(self, hi)?;
        }
        if val < 0. {
            if shrunk {
                hi *= 2.;
            } else {
                let mut last = val;
                loop {
                    let next_hi = hi * 2.;
                    if !next_hi.is_finite() {
                        return Err(E::Numerical);
                    }
                    let v = probe(self, next_hi)?;
                    hi = next_hi;
                    if !v.is_finite() || v >= last {
                        break;
                    }
                    last = v;
                }
            }
        }
        let mut lo = 0.;
        for _ in 0..28 {
            let u = lo + (hi - lo) / 3.;
            let v = hi - (hi - lo) / 3.;
            let fu = probe(self, u)?;
            let fv = probe(self, v)?;
            if !fv.is_finite() || fu < fv {
                hi = v
            } else {
                lo = u
            }
        }
        let (a, base) = best;
        if a == 0. {
            return Err(E::Numerical);
        }
        let log_mod = |s: &mut Self, t: f64| -> Result<f64> { Ok(log_mod(s, a, t)? - base) };
        let mut b = a;
        let z = log_mod(self, b)?;
        if z < -2. {
            while log_mod(self, b)? < -2. {
                b *= 0.5;
                if b == 0. {
                    return Err(E::Numerical);
                }
            }
        } else {
            while log_mod(self, b)? > -0.25 {
                b *= 2.;
                if !b.is_finite() {
                    return Err(E::Numerical);
                }
            }
        }
        let fac = scaled_exp(w(base)) * w(b) / w(a) / w(a) / PI;
        let abs = (self.opt.absolute_tolerance + self.opt.relative_tolerance * self.sd * self.g)
            / (fac * h.val()).to_f64();
        let tol = abs.min(1e-10);
        if !tol.is_finite() || tol <= 0. {
            return Err(E::Numerical);
        }
        let mut end = 4.;
        while log_mod(self, b * end)?.exp() * (a / b).powi(2) / end > tol * 0.2 {
            end *= 2.;
            if !end.is_finite() {
                return Err(E::Numerical);
            }
        }
        let n = (end / 2.).ceil() as usize;
        if n > self.opt.max_evaluations.saturating_sub(self.used) / 15 {
            return Err(E::WorkLimit);
        }
        let mut sum = T::zero();
        for j in 0..n {
            sum += self.integral(
                |s, x| {
                    let z = Complex::from_f64(-a, b * x);
                    let k = Complex::from_f64(-1., b / a * x);
                    checked(((shifted(s, z)? - T::from_f64(base)).exp() / (k * k)).re)
                },
                end * j as f64 / n as f64,
                end * (j + 1) as f64 / n as f64,
                tol * 0.7 / n as f64,
                0.,
            )?
        }
        let sum = clamp_nonnegative(sum, tol)?;
        Ok((fac, [checked(sum * h)?, T::one()]))
    }
    fn ordinary_time_value(&mut self, gap: T, h: T) -> Result<T> {
        if h.val() < 0. || (h.val() == 0. && !h.has_nonzero_derivative_lanes()) {
            return Ok(T::zero());
        }
        if self.sd == 0. {
            if self.birth
                || (gap.val() == 0.
                    && (gap.has_nonzero_derivative_lanes()
                        || self.var.has_nonzero_derivative_lanes()
                        || matches!(self.law,FutureLaw::Cir(c) if c.active_zero_diffusion())))
            {
                return Err(E::BoundaryRisk);
            }
            return Ok(T::zero());
        }
        if h.val() == 0. {
            let smooth = match self.law {
                FutureLaw::Gaussian(xs) => {
                    !T::needs_second_order() || xs.iter().filter(|(_, v)| v.val() > 0.).count() > 2
                }
                FutureLaw::Cir(c) => c.flat_lower_tail(),
            };
            return if smooth {
                Ok(T::zero())
            } else {
                Err(E::BoundaryRisk)
            };
        }
        if let FutureLaw::Gaussian(v) = self.law
            && v.len() == 1
        {
            let (m, v) = v[0];
            let m = if m.val() < 0. { -m } else { m };
            let t = (h / self.g).sqrt();
            let s = v.sqrt();
            let a = (-t - m) / s;
            // Do not subtract two rounded square roots near an almost fixed return.
            let b = (v - gap / self.g) / (s * (t + m));
            let adj = s * ((m + t) * b.norm_pdf() + b * s * a.norm_pdf()) * self.g;
            return checked(if gap.val() < 0. {
                gap * (a.norm_cdf() + (-b).norm_cdf()) + adj
            } else {
                -gap * (b.norm_cdf() - a.norm_cdf()) + adj
            });
        }
        let sd = self.sd * self.g;
        if sd < 0.07 * h.val() && gap.val().abs() <= 12. * sd {
            return self.centered_option(gap, sd);
        }
        // Invert the Laplace transform L_X(u)/u² at the live variance
        // threshold h. The Euler average damps the alternating Fourier tail.
        // Shift controls the known positive aliases f((2j+1)h)<= (2j+1)h.
        let tol = self.opt.absolute_tolerance + self.opt.relative_tolerance * sd.min(h.val());
        if gap.val() > 2. * sd {
            // In a far OTM floor a moderate contour shift can give a mass at
            // 3h much larger than the true put. Move toward the real saddle so
            // no subtraction of those two remote tail values is needed.
            let mut a = 12.;
            let mut last = f64::INFINITY;
            loop {
                let u = Complex::from_f64(a * self.g / h.val(), 0.);
                let b = TapeScope::probe(|| self.at(u, false).map(|x| x.re.val()))? + a;
                if b >= last {
                    a *= 0.5;
                    break;
                }
                if b < -750. {
                    break;
                }
                last = b;
                a *= 2.;
            }
            if 4. * h.val() * (-2. * a).exp() < tol * 0.1 {
                let price = self.invert_put(h, a, tol * 0.2)?;
                return clamp_nonnegative(price, tol);
            }
        }
        // A second inversion at 3h removes exactly the first unwanted
        // image, including its non-linear time value (not a linear-tail assumption).
        let a = ((32. * h.val() / tol.max(f64::MIN_POSITIVE)).ln() * 0.25 + 1.5).clamp(6., 16.);
        let q = (-2. * a).exp();
        if 24. * h.val() * q * q > tol {
            return Err(E::Numerical);
        }
        let raw = self.invert_put(h, a, tol * 0.25)?;
        let image = self.invert_put(h * 3., a, tol * 0.1 / q)?;
        let mut t = vec![(w(1.), [raw]), (w(-q), [image])];
        if gap.val() < 0. {
            t.push((w(1.), [gap]))
        }
        clamp_nonnegative(sum_products(&t), tol)
    }
    fn invert_put(&mut self, h: T, a: f64, tol: f64) -> Result<T> {
        let mut partials = vec![];
        let mut sum = T::zero();
        let mut comp = T::zero();
        let mut previous: Option<f64> = None;
        let mut order = 16_usize;
        loop {
            let end = order + 24;
            for k in partials.len()..=end {
                let z = Complex::from_f64(a, PI * k as f64);
                let u = z / (h / self.g);
                let f = ((self.at(u, false)? + T::from_f64(a)).exp() / (z * z)).re;
                let v = f * if k == 0 {
                    0.5
                } else if k % 2 == 0 {
                    1.
                } else {
                    -1.
                };
                let y = v - comp;
                let next = sum + y;
                comp = (next - sum) - y;
                sum = next;
                partials.push(sum);
            }
            let mut weight = 2_f64.powi(-24);
            let mut av = T::zero();
            for j in 0..=24 {
                av += partials[order + j] * weight;
                weight *= ((24 - j) as f64) / ((j + 1) as f64)
            }
            let put = av * h;
            if let Some(last) = previous
                && (put.val() - last).abs() <= tol
            {
                return checked(put);
            }
            previous = Some(put.val());
            order = order.checked_mul(2).ok_or(E::WorkLimit)?;
        }
    }
    fn centered_option(&mut self, gap: T, sd: f64) -> Result<T> {
        let d = gap / sd;
        let base = ql_vol::bachelier_price(
            gap,
            T::zero(),
            T::from_f64(sd),
            T::one(),
            T::one(),
            gap.val() < 0.,
        );
        // |phi| decreases for squared Gaussian increments and integrated CIR
        // (limits of noncentral Gaussian quadratic forms / their affine powers).
        let mut u = 8.;
        let tol = self.opt.absolute_tolerance + self.opt.relative_tolerance * sd;
        loop {
            let z = Complex::from_f64(0., u / self.sd);
            let c = TapeScope::probe(|| self.at(z, true).map(|x| x.re.val()))?;
            if sd * (c.exp() + (-0.5 * u * u).exp()) / (PI * u) <= tol * 0.2 {
                break;
            }
            u *= 2.;
            if !u.is_finite() {
                return Err(E::Numerical);
            }
        }
        let n = (u * (1. + d.val().abs()) / 5.).ceil() as usize;
        if n > self.opt.max_evaluations.saturating_sub(self.used) / 15 {
            return Err(E::WorkLimit);
        }
        let mut ans = base;
        for i in 0..n {
            ans += self.integral(
                |s, x| {
                    let c = s.at(Complex::from_f64(0., x / s.sd), true)?;
                    let ref_log = -0.5 * x * x;
                    let diff = if (c.re.val() - ref_log).abs() + c.im.val().abs() < 0.1 {
                        let re = c.re - ref_log;
                        let half = (c.im * 0.5).sin();
                        Complex::new(
                            -(re.exp_m1() * c.im.cos() - half * half * 2.),
                            -re.exp() * c.im.sin(),
                        ) * T::from_f64(ref_log.exp())
                    } else {
                        Complex::from_f64(ref_log.exp(), 0.) - c.exp()
                    };
                    let phase = Complex::new(T::zero(), -d * x).exp();
                    checked((phase * diff).re * (sd / (PI * x * x)))
                },
                u * i as f64 / n as f64,
                u * (i + 1) as f64 / n as f64,
                tol * 0.75 / n as f64,
                0.,
            )?;
        }
        clamp_nonnegative(ans, tol)
    }
}
