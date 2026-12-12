//! Laplace transform of an integrated CIR variance window, with an unobserved
//! forward start. This is quadratic variation, not a law for sampled returns.
use crate::{
    Complex, HestonReturnProjector, PiecewiseTimeDependentHestonModel, PtdHestonPiece,
    ptd_heston_and_asian::{ptd_riccati_forcing_step, ptd_riccati_step},
};
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_math::{ou_moments::decay_ratio, quadrature::gauss_legendre};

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
    birth: bool,
    zero_diffusion_risk: bool,
    flat_lower_tail: bool,
}
fn checked<T: Real>(z: Complex<T>) -> Result<Complex<T>> {
    (z.re.all_lanes_finite() && z.im.all_lanes_finite())
        .then_some(z)
        .ok_or(VarianceWindowTransformError::Numerical)
}
fn level<T: Real>(m: T, p: PtdHestonPiece<T>, u: f64) -> T {
    let x = p.kappa * u;
    m * (-x).exp() + p.theta * (-(-x).exp_m1())
}
fn points(h: f64, k: f64, mut point: impl FnMut(f64, f64)) {
    // Resolve the mean-reversion layers at either time boundary without
    // inserting a number of intervals proportional to k*h.
    let mut a = vec![0., h];
    if k * h > 6. {
        for z in [2., 6., 14., 30., 60.] {
            let d = z / k;
            if d < h {
                a.extend([d, h - d]);
            }
        }
    }
    a.sort_by(f64::total_cmp);
    a.dedup();
    let rule = gauss_legendre(16);
    for t in a.windows(2) {
        let dh = (t[1] - t[0]) * 0.5;
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            point(t[0] + (1. + x) * dh, w * dh);
        }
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
            segments.push(Segment {
                p,
                h,
                on: t[0] >= start,
                m,
            });
            m = level(m, p, h);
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
        let mut sd = 0_f64;
        let mut birth = false;
        let mut zero_diffusion_risk = false;
        for s in segments.iter().rev() {
            points(s.h, s.p.kappa.val(), |u, weight| {
                let rem = s.h - u;
                let x = s.p.kappa * rem;
                let b = g * (-x).exp()
                    + if s.on {
                        decay_ratio(x) * rem
                    } else {
                        T::zero()
                    };
                let mt = level(s.m, s.p, u);
                let xi = s.p.sigma_v;
                if mt.val() == 0.
                    && mt.has_nonzero_derivative_lanes()
                    && xi.val() > 0.
                    && b.val() > 0.
                {
                    birth = true;
                }
                zero_diffusion_risk |= xi.val() == 0.
                    && xi.has_nonzero_derivative_lanes()
                    && mt.val() > 0.
                    && b.val() > 0.;
                let component =
                    Wide::from_f64(xi.val()) * b.val() * mt.val().sqrt() * weight.sqrt();
                sd = sd.hypot(component.to_f64());
                gram.push((Wide::from_f64(weight), [mt, b, b, xi, xi]));
            });
            let x = s.p.kappa * s.h;
            g = g * (-x).exp()
                + if s.on {
                    decay_ratio(x) * s.h
                } else {
                    T::zero()
                };
        }
        let variance = sum_products(&gram);
        if !sd.is_finite() || !variance.all_lanes_finite() {
            return Err(E::Numerical);
        }
        Ok(Self {
            initial: state,
            segments,
            mean,
            variance,
            sd,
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
            ptd_riccati_forcing_step(
                &s.p,
                T::from_f64(h),
                u * T::from_f64(2.),
                Complex::from_real(s.p.kappa),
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
        if l <= 0. {
            return Ok(());
        }
        // A pole skipped by a trigonometric Riccati formula is not a finite
        // moment. Check the first real blow-up time separately on every slab.
        let mut d = 0.;
        for &s in self.segments.iter().rev() {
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
        self.validate_transform(u)?;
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
        self.validate_transform(u)?;
        let freq = u.re.val().hypot(u.im.val());
        let root_freq = freq.sqrt();
        let max_nonlin = self
            .segments
            .iter()
            .map(|s| {
                let sig_h = s.p.sigma_v.val() * s.h;
                if sig_h == 0. {
                    0.
                } else {
                    (sig_h * root_freq).powi(2)
                }
            })
            .fold(0.0_f64, f64::max);
        let var_phase = if self.sd == 0. {
            0.
        } else {
            (root_freq * self.sd).powi(2)
        };
        if var_phase > 1e-3 * (freq * self.mean.val()).min(1.0) || max_nonlin > 0.05 {
            return checked(self.log_laplace(u)? + u * self.mean);
        }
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
            points(s.h, s.p.kappa.val(), |t, wt| {
                let b = Self::step(scaled, s.h - t, su, d).0 * (s.p.sigma_v / l);
                out = out + b * b * (level(s.m, s.p, t) * (0.5 * wt));
            });
            d = checked(Self::step(scaled, s.h, su, d).0)?;
        }
        checked(out)
    }
}
