//! Laplace transform of an integrated CIR variance window, with an unobserved
//! forward start. This is quadratic variation, not a law for sampled returns.
use crate::{
    Complex, HestonReturnProjector, PiecewiseTimeDependentHestonModel, PtdHestonPiece,
    cos::passive_zero,
    heston_return_moments::{cir_level, integrated_variance_terms},
    ptd_heston_and_asian::{ptd_riccati_forcing_step, ptd_riccati_step},
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, sum_products};
use ql_math::{ou_moments::decay_ratio, quadrature::gauss_legendre, scaled_math::scaled_sqrt};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VarianceWindowTransformError {
    #[error("invalid CIR model state or variance window")]
    InvalidInput,
    #[error("positive exponential moment does not exist on the full variance window")]
    MomentExplosion,
    #[error("unrepresentable CIR variance-window transform")]
    Numerical,
}
type Result<T> = std::result::Result<T, VarianceWindowTransformError>;
#[derive(Clone, Copy, Debug)]
struct Segment<T: Real> {
    p: PtdHestonPiece<T>,
    h: f64,
    on: bool,
    m: T,
}

#[derive(Clone, Debug)]
pub struct CirVarianceWindow<T: Real = f64> {
    initial: T,
    segments: Vec<Segment<T>>,
    mean: T,
    variance: T,
    sd: f64,
    nonlinear_scale: f64,
    deterministic: bool,
    birth: bool,
    zero_diffusion_risk: bool,
    flat_lower_tail: bool,
}
fn checked<T: Real>(z: Complex<T>) -> Result<Complex<T>> {
    (z.re.all_lanes_finite() && z.im.all_lanes_finite())
        .then_some(z)
        .ok_or(VarianceWindowTransformError::Numerical)
}
fn points(h: f64, k: f64, mut point: impl FnMut(f64, f64, f64)) {
    // Parameterize the two mean-reversion layers from their own boundaries.
    // Subtracting elapsed time from h loses the right-hand layer for κh≫1.
    let rule = gauss_legendre(16);
    let half = 0.5 * h;
    if k * h <= 6. {
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            point(half * (1. + x), half * (1. - x), half * w);
        }
        return;
    }
    let mut left = 0.;
    for z in [2., 6., 14., 30., 60., f64::INFINITY] {
        let right = (z / k).min(half);
        let dh = (right - left) * 0.5;
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let d = left + (1. + x) * dh;
            point(d, h - d, w * dh);
            point(h - d, d, w * dh);
        }
        if right >= half {
            break;
        }
        left = right;
    }
}
impl<T: Real> CirVarianceWindow<T> {
    pub fn new(
        model: &PiecewiseTimeDependentHestonModel<T>,
        state: T,
        as_of: f64,
        start: f64,
        end: f64,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| Self::build(model, state, as_of, start, end))
    }
    fn build(
        model: &PiecewiseTimeDependentHestonModel<T>,
        state: T,
        as_of: f64,
        start: f64,
        end: f64,
    ) -> Result<Self> {
        use VarianceWindowTransformError as E;
        if !as_of.is_finite()
            || !start.is_finite()
            || !end.is_finite()
            || as_of < 0.
            || start < as_of
            || end < start
        {
            return Err(E::InvalidInput);
        }
        let projector =
            HestonReturnProjector::new(model, as_of, state).map_err(|_| E::InvalidInput)?;
        let mean = projector
            .expected_integrated_variance(start, end)
            .map_err(|_| E::Numerical)?;
        let mut knots = vec![as_of, start, end];
        knots.extend(
            model
                .time_grid
                .iter()
                .copied()
                .filter(|x| *x > as_of && *x < end),
        );
        knots.sort_by(f64::total_cmp);
        knots.dedup();
        let mut m = state;
        let mut segments = vec![];
        for t in knots.windows(2) {
            let p = model.piece_at(t[0]);
            let h = t[1] - t[0];
            // Before the first accessible positive state there is no
            // Riccati pole, even if a later slab has positive immigration.
            if segments.is_empty()
                && passive_zero(m)
                && (passive_zero(p.kappa) || passive_zero(p.theta))
            {
                continue;
            }
            // Roll a deterministic prefix forward in state units. The
            // backward loading alone may underflow before meeting V₀.
            if segments.is_empty() && t[0] < start && passive_zero(p.sigma_v) {
                m = cir_level(m, p, h);
                continue;
            }
            segments.push(Segment {
                p,
                h,
                on: t[0] >= start,
                m,
            });
            m = cir_level(m, p, h);
        }
        let mut deterministic_start = true;
        let mut flat_lower_tail = false;
        for s in &segments {
            if s.on {
                // A fixed positive entry state or positive in-window immigration
                // makes the Laplace transform decay faster than any power at +∞.
                flat_lower_tail |= (deterministic_start && s.m.val() > 0.)
                    || (s.p.kappa.val() > 0. && s.p.theta.val() > 0.);
            }
            if s.p.sigma_v.val() > 0.
                && (s.m.val() > 0. || (s.p.kappa.val() > 0. && s.p.theta.val() > 0.))
            {
                deterministic_start = false
            }
        }
        let mut g = T::zero();
        let mut gram = vec![];
        let mut nonlinear_scale = 0_f64;
        let mut birth = false;
        let mut zero_diffusion_risk = false;
        for s in segments.iter().rev() {
            let p = s.p;
            let xi = p.sigma_v;
            let x = p.kappa * s.h;
            let clock = decay_ratio(x) * s.h;
            let accrued = if s.on { clock } else { T::zero() };
            if !passive_zero(xi) && (s.on || !passive_zero(g)) {
                let positive = s.m.val() > 0. || (p.kappa.val() > 0. && p.theta.val() > 0.);
                birth |= !positive
                    && xi.val() > 0.
                    && (!passive_zero(s.m) || (!passive_zero(p.kappa) && !passive_zero(p.theta)));
                zero_diffusion_risk |= positive && xi.val() == 0.;
                integrated_variance_terms(&mut gram, p, s.m, s.h, g, s.on);
                let scale = xi.val() * clock.val().sqrt() * (g.val() + accrued.val()).sqrt();
                nonlinear_scale = nonlinear_scale.max(scale);
            }
            g = g * (-x).exp() + accrued;
        }
        let variance = sum_products(&gram);
        let sd = if variance.val() >= f64::MIN_POSITIVE {
            variance.val().sqrt()
        } else {
            // Recover a representable width even when its square underflows.
            scaled_sqrt(gram.iter().fold(Wide::ZERO, |sum, (w, xs)| {
                sum + xs.iter().fold(*w, |a, x| a * x.val())
            }))
            .to_f64()
        };
        if !sd.is_finite() || !variance.all_lanes_finite() {
            return Err(E::Numerical);
        }
        Ok(Self {
            initial: segments.first().map_or(state, |s| s.m),
            segments,
            mean,
            variance,
            sd,
            nonlinear_scale,
            deterministic: gram.is_empty(),
            birth,
            zero_diffusion_risk,
            flat_lower_tail,
        })
    }
    pub fn mean(&self) -> T {
        self.mean
    }
    pub fn variance(&self) -> T {
        self.variance
    }
    /// Scalar normalization for transform frequencies: does not square a
    /// small representable standard deviation before taking its square root.
    pub fn standard_deviation(&self) -> f64 {
        self.sd
    }
    pub fn active_absorbing_boundary(&self) -> bool {
        self.birth
    }
    /// An active diffusion amplitude at zero can create an absolute-value option kink
    /// even when the first derivative of the variance of the integral is zero.
    pub fn active_zero_diffusion(&self) -> bool {
        self.zero_diffusion_risk
    }
    /// Sufficient for all strike derivatives of a put to vanish at zero.
    pub fn flat_lower_tail(&self) -> bool {
        self.flat_lower_tail
    }
    fn step(s: Segment<T>, h: f64, u: Complex<T>, d: Complex<T>) -> (Complex<T>, Complex<T>) {
        if s.on {
            // Changing the unit of time keeps the Riccati discriminant
            // finite when the correlation clock is extremely short.
            let mut p = s.p;
            let rate = p.kappa.val();
            let scale = if rate > 1e150 {
                p.kappa /= T::from_f64(rate);
                p.sigma_v /= T::from_f64(rate.sqrt());
                rate
            } else {
                1.
            };
            ptd_riccati_forcing_step(
                &p,
                T::from_f64(h * scale),
                u * T::from_f64(2. / scale),
                Complex::from_real(p.kappa),
                d,
            )
        } else {
            ptd_riccati_step(&s.p, T::from_f64(h), Complex::zero(), d)
        }
    }
    fn validate_transform(&self, u: Complex<T>) -> Result<()> {
        if !u.re.all_lanes_finite() || !u.im.all_lanes_finite() {
            return Err(VarianceWindowTransformError::InvalidInput);
        }
        let l = -u.re.val();
        if self.deterministic || l <= 0. {
            return Ok(());
        }
        // A pole skipped by a trigonometric Riccati formula is not a finite
        // moment. Check the first real blow-up time separately on every slab.
        // Scale the real forcing by the same law as the centered solve.
        let scale = if l > 1e60 { l } else { 1. };
        let l = l / scale;
        let mut d = 0.;
        for mut s in self.segments.iter().rev().copied() {
            s.p.sigma_v *= T::from_f64(scale.sqrt());
            let k = s.p.kappa.val();
            let xi = s.p.sigma_v.val();
            let q = if s.on { l } else { 0. };
            if xi > 0. {
                let b = xi * xi * d - k;
                let disc = k * k - 2. * xi * xi * q;
                let pole = if disc < 0. {
                    let y = (-disc).sqrt();
                    2. * y.atan2(b) / y
                } else if b > disc.sqrt() {
                    let y = disc.sqrt();
                    if y == 0. {
                        2. / b
                    } else {
                        (2. * y / (b - y)).ln_1p() / y
                    }
                } else {
                    f64::INFINITY
                };
                if pole <= s.h {
                    return Err(VarianceWindowTransformError::MomentExplosion);
                }
            }
            d = Self::step(s, s.h, Complex::from_f64(-l, 0.), Complex::from_f64(d, 0.))
                .0
                .re
                .val();
            if !d.is_finite() || d < 0. {
                return Err(VarianceWindowTransformError::Numerical);
            }
        }
        Ok(())
    }
    /// log E[exp(−u I)] in the finite-moment half-plane. Before the observation start the
    /// incoming exponent is propagated, but no variance is accumulated.
    pub fn log_laplace(&self, u: Complex<T>) -> Result<Complex<T>> {
        TapeScope::rollback_on_err(|| {
            TapeScope::probe(|| self.validate_transform(u))?;
            if self.deterministic {
                return checked(-u * self.mean);
            }
            let freq = u.re.val().hypot(u.im.val());
            if freq > 1e60 && self.small_nonlinearity(freq) {
                return checked(self.centered_integral(u, freq)? - u * self.mean);
            }
            self.raw_transform(u)
        })
    }
    fn raw_transform(&self, u: Complex<T>) -> Result<Complex<T>> {
        let (mut d, mut c) = (Complex::zero(), Complex::zero());
        for &s in self.segments.iter().rev() {
            let (dz, dc) = Self::step(s, s.h, u, d);
            d = checked(dz)?;
            c = c + dc;
        }
        checked(c + d * self.initial)
    }
    /// log E[exp(−u(I−E I))]. In the near-deterministic regime direct
    /// subtraction loses the characteristic phase. Integrating the centered
    /// Riccati identity `½∫E[V] (σD)² dt` removes the linear term analytically.
    pub fn centered_log_laplace(&self, u: Complex<T>) -> Result<Complex<T>> {
        TapeScope::rollback_on_err(|| {
            TapeScope::probe(|| self.validate_transform(u))?;
            if self.deterministic {
                return Ok(Complex::zero());
            }
            let freq = u.re.val().hypot(u.im.val());
            if self.small_nonlinearity(freq) {
                self.centered_integral(u, freq)
            } else {
                checked(self.raw_transform(u)? + u * self.mean)
            }
        })
    }
    fn small_nonlinearity(&self, freq: f64) -> bool {
        let root_freq = freq.sqrt();
        (root_freq * self.sd).powi(2) <= 1e-3 * (freq * self.mean.val()).min(1.0)
            && (root_freq * self.nonlinear_scale).powi(2) <= 0.05
    }
    fn centered_integral(&self, u: Complex<T>, freq: f64) -> Result<Complex<T>> {
        // A tiny diffusion can give a perfectly representable normalized
        // characteristic function at |u| so large that D² would overflow.
        // Solve for l*D, with scaled forcing l*u and diffusion sigma/sqrt(l).
        let l = if freq > 1e60 { 1. / freq } else { 1. };
        let su = u * T::from_f64(l);
        let mut d = Complex::zero();
        let mut out = Complex::zero();
        for &s in self.segments.iter().rev() {
            let mut scaled = s;
            scaled.p.sigma_v = s.p.sigma_v / l.sqrt();
            if !passive_zero(s.p.sigma_v) {
                points(s.h, s.p.kappa.val(), |t, remaining, wt| {
                    let b = Self::step(scaled, remaining, su, d).0 * (s.p.sigma_v / l);
                    out = out + b * b * (cir_level(s.m, s.p, t) * (0.5 * wt));
                });
            }
            d = checked(Self::step(scaled, s.h, su, d).0)?;
        }
        checked(out)
    }
}
