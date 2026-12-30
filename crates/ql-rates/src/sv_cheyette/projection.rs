//! CIR variance moments shared by the one- and two-factor swap projections.

use super::{ProjectedSegment, real_decay_moment2, real_decay_ratio};
use ql_ad::Real;

// Keep every model pillar, subdividing spans longer than a quarter year.
pub(crate) fn projection_intervals(
    horizon: f64,
    pillars: impl Iterator<Item = f64>,
) -> impl Iterator<Item = (f64, f64, usize, f64)> {
    pillars
        .take_while(move |&end| end < horizon)
        .chain(std::iter::once(horizon))
        .scan(0., |start, end| {
            let lo = *start;
            *start = end;
            let span = end - lo;
            let count = (span * 4. - 1e-11).ceil().max(1.) as usize;
            Some((lo, end, count, span / count as f64))
        })
}

// Integral over u in [0,1] of exp(-a(1-u) - b u). Anchor at the smaller
// exponent so fast mean reversion never forms 0 * infinity.
fn mixed_decay<T: Real>(a: T, b: T) -> T {
    let (lo, hi) = if a.val() < b.val() { (a, b) } else { (b, a) };
    (-lo).exp() * real_decay_ratio(hi - lo)
}

// Integral of E[V(u)] exp(-a(1-u)) over a normalized segment. V's drift
// in segment time is c - b V. The forcing term is symmetric in a and b.
fn weighted_mean<T: Real>(a: T, b: T, c: T, initial: T) -> T {
    let joint = mixed_decay(a, b);
    let source = if b.val().abs() >= a.val().abs() && b.val().abs() > 0.125 {
        (real_decay_ratio(a) - joint) / b
    } else if a.val().abs() > 0.125 {
        (real_decay_ratio(b) - joint) / a
    } else {
        // Sum (-1)^n (a^n + a^(n-1)b + ... + b^n)/(n+2)!.
        let (mut sum, mut power, mut homogeneous) = (T::from_f64(0.5), T::one(), T::one());
        for &coef in &ql_math::ou_moments::INV_FACTORIAL[3..=18] {
            power *= -b;
            homogeneous = power - a * homogeneous;
            sum += homogeneous * coef;
        }
        sum
    };
    initial * joint + c * source
}

fn mean_under_q<T: Real>(theta: T, v0: T, start: f64) -> T {
    let elapsed = theta * start;
    if elapsed.val() < 0.5 {
        v0 + (v0 - T::one()) * (-elapsed).exp_m1()
    } else {
        T::one() + (v0 - T::one()) * (-elapsed).exp()
    }
}

// Under Q, E[V(t)] = 1 + (V0-1)exp(-theta*t). Apply the same covariance
// integral to each entry of the auxiliary Lyapunov matrix.
pub(crate) fn lyapunov_increment<T: Real>(lambda: T, theta: T, v0: T, start: f64, dt: f64) -> T {
    let v_start = mean_under_q(theta, v0, start);
    weighted_mean(lambda * dt, theta * dt, theta * dt, v_start) * dt
}

pub(crate) struct VarianceStep<T: Real> {
    dt: f64,
    tilt: T,
    source: T,
    initial: T,
    average: T,
}

impl<T: Real> VarianceStep<T> {
    fn new(theta: T, tilt: T, initial: T, dt: f64) -> Self {
        let b = tilt * dt;
        let source = theta * dt;
        let average = initial * real_decay_ratio(b) + source * real_decay_moment2(b);
        Self {
            dt,
            tilt,
            source,
            initial,
            average,
        }
    }

    pub(crate) fn under_q(theta: T, v0: T, start: f64, dt: f64) -> Self {
        Self::new(theta, theta, mean_under_q(theta, v0, start), dt)
    }

    pub(crate) fn mass(&self) -> T {
        self.average * self.dt
    }

    // Normalize by mean variance so the constant segment volatility used in
    // the Riccati flow integrates to the correct expected normal variance.
    pub(crate) fn weight(&self, lambda: T) -> T {
        weighted_mean(
            lambda * self.dt,
            self.tilt * self.dt,
            self.source,
            self.initial,
        ) / self.average
    }

    // The common Gaussian loading is c(u) = exp(-a u) [c(0) + y (exp(-d u) - 1)].
    // Return the total variance and its covariance with the first factor.
    #[cold]
    pub(crate) fn pair_moments(&self, k1: T, k2: T, rho: T, x: T, y: T, common: T) -> (T, T) {
        let a = k1 * self.dt;
        let d = (k2 - k1) * self.dt;
        let b = self.tilt * self.dt;
        let mut sum = T::zero();
        let mut cross = T::zero();
        let mut integrate = |start: f64, end: f64| {
            ql_math::ou_moments::integrate_loadings(a.val().max(-b.val()), end - start, |u, w| {
                let t = end - u;
                let lag = (1. - end) + u;
                let mean =
                    self.initial * (-b * t).exp() + self.source * t * real_decay_ratio(b * t);
                let base = (-a * lag).exp();
                let loading = (common + y * (-d * lag).exp_m1()) * base;
                sum += loading * loading * mean * w;
                cross += loading * base * mean * w;
            });
        };
        // Resolve fast variance transients at the left endpoint as well.
        if b.val() > 40. {
            integrate(0., 40. / b.val());
            integrate(40. / b.val(), 1.);
        } else {
            integrate(0., 1.);
        }
        let orth = (T::one() - rho) * (T::one() + rho) * x * x * self.weight(k1 * 2.);
        (
            orth + sum / self.average,
            orth + rho * x * cross / self.average,
        )
    }
}

pub(crate) struct ProjectionMoments<T: Real> {
    theta: T,
    epsilon: T,
    mean: T,
    variance: T,
    covariance: T,
    skew_unit: f64,
    pub(crate) segments: Vec<ProjectedSegment<T>>,
    pub(crate) w_cum: T,
    pub(crate) skew_num: T,
    pub(crate) skew_den: T,
    pub(crate) rho_num: T,
}

impl<T: Real> ProjectionMoments<T> {
    pub(crate) fn new(theta: T, epsilon: T, v0: T) -> Self {
        Self {
            theta,
            epsilon,
            mean: v0,
            variance: T::zero(),
            covariance: T::zero(),
            skew_unit: 1.,
            segments: Vec::new(),
            w_cum: T::zero(),
            skew_num: T::zero(),
            skew_den: T::zero(),
            rho_num: T::zero(),
        }
    }

    pub(crate) fn interval(&self, dt: f64, tilt: T) -> VarianceStep<T> {
        VarianceStep::new(self.theta, tilt, self.mean, dt)
    }

    pub(crate) fn advance(&mut self, step: VarianceStep<T>, var_s: T, alpha: T, rho: T) {
        let VarianceStep {
            dt,
            tilt,
            source,
            initial,
            average,
        } = step;
        let b = tilt * dt;
        let decay = (-b).exp();
        let d = real_decay_ratio(b);
        self.mean = initial * decay + source * d;
        // Exact conditional CIR variance plus decayed prior variance.
        let next_variance = self.variance * decay * decay
            + self.epsilon * self.epsilon * dt * d * (initial * decay + source * d * 0.5);
        let sig_sq_dt = var_s * dt;
        let dw = average * sig_sq_dt;
        let next_covariance =
            self.covariance * decay + (self.variance + next_variance) * 0.5 * sig_sq_dt;
        // The skew ratio is homogeneous of degree zero. Both weights are
        // quadratic in rate variance, so keep its square and the derivative
        // of the quotient in range by changing their common unit together.
        let peak = self.w_cum.val().max(dw.val());
        if peak > 0. && !(peak / self.skew_unit).powi(4).is_normal() {
            let unit = peak.max(f64::MIN_POSITIVE);
            let scale = self.skew_unit / unit;
            self.skew_num = self.skew_num * scale * scale;
            self.skew_den = self.skew_den * scale * scale;
            self.skew_unit = unit;
        }
        let mixed = average * (self.w_cum + dw * 0.5) + (self.covariance + next_covariance) * 0.5;
        let weight = if self.skew_unit == 1. {
            sig_sq_dt * mixed
        } else {
            (sig_sq_dt / self.skew_unit) * (mixed / self.skew_unit)
        };
        self.skew_num += alpha * weight;
        self.skew_den += weight;
        self.rho_num += rho * dw;
        self.w_cum += dw;
        self.variance = next_variance;
        self.covariance = next_covariance;
        self.segments.push(ProjectedSegment {
            dt,
            sigma_s: if var_s.val() == 0. {
                T::zero()
            } else {
                var_s.sqrt()
            },
            rho_sv: rho,
            tilde_theta_v: tilt,
        });
    }
}
