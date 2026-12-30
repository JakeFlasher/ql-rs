//! Dated Cox survival: a CIR factor with deterministic shift or an explicitly
//! calibrated positive operational clock.
//! A given latent factor is not the state distribution of an unobserved survivor.
mod time_change;
pub use time_change::AffineClockSide;
use time_change::TimeChange;

use crate::{
    DefaultProbabilityTermStructure, SurvivalProbabilityCurve, credit_curves::RateIntegral,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::{CirRiccati, CirRiccatiError, cir_riccati, ou_moments::log_ratio};
use ql_time::{Date, DayCounter};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CirIntensity<T: Real = f64> {
    /// Initial raw CIR factor before any shift or clock speed (not its square root).
    pub x0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma: T,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineTail {
    Reject,
    /// Flat shift for supplied nodes, flat *market hazard* for a fitted curve.
    Flat,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AffineCondition<T: Real = f64> {
    /// Alive at the conditioning date, with the factor unobserved.
    Alive,
    /// Alive and observed raw CIR factor, Y[U(s)] for an operational clock
    /// (not the calendar intensity U′(s)Y[U(s)]). A different initial state
    /// is a scenario on the original fit, not a recalibration.
    State(T),
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineSurvivalPoint<T: Real = f64> {
    pub log_survival: T,
    pub survival: T,
    pub default_probability: T,
    /// Per unit model time. At market knots use the ending bucket, except at
    /// zero elapsed time where the instantaneous intensity uses the next bucket.
    pub hazard_rate: T,
    pub default_density: T,
}
/// Survival to the left endpoint and across the interval, under one original
/// information set. The stored quantities are natural logarithms, not two
/// rounded origin survival probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineDefaultInterval<T: Real = f64> {
    pub log_survival_to_left: T,
    pub log_survival_over_interval: T,
}
impl<T: Real> AffineDefaultInterval<T> {
    pub fn mass(self) -> Result<T> {
        self.weighted_mass(T::one())
    }
    /// Expected weighted amount on default in (left,right]. Apply the weight
    /// before rounding the probability or its derivative lanes.
    pub fn weighted_mass(self, weight: T) -> Result<T> {
        if !self.log_survival_to_left.all_lanes_finite()
            || self.log_survival_to_left.val() > 0.
            || !self.log_survival_over_interval.all_lanes_finite()
            || self.log_survival_over_interval.val() > 0.
            || !weight.all_lanes_finite()
        {
            return Err(AffineSurvivalError::Input);
        }
        TapeScope::rollback_on_err(|| self.discounted_mass(T::zero(), weight, Wide::from_f64(1.)))
    }
    pub(crate) fn discounted_mass(self, log_df: T, weight: T, scale: Wide) -> Result<T> {
        weighted_cash(
            self.log_survival_to_left,
            Some(self.log_survival_over_interval),
            log_df,
            weight,
            scale,
        )
    }
}

// weight * exp(dx) * (a + b * expm1(dy)) for centered log increments.
// Keep factors separate until they meet the cash scale, including when a
// small interval mass or a survival probability rounds to zero on its own.
pub(super) fn nested_exp_cash<T: Real>(weight: T, a: Wide, dx: T, b: Wide, dy: T) -> T {
    let order = T::derivative_order();
    let nx = if dx.has_nonzero_derivative_lanes() {
        order
    } else {
        0
    };
    let ny = if dy.has_nonzero_derivative_lanes() && !b.is_zero() {
        order
    } else {
        0
    };
    let mut terms = Vec::new();
    let mut y = [T::one(); 4];
    let mut cy = b;
    for j in 0..=ny {
        if j != 0 {
            cy = cy / j as f64;
            y[(j - 1) % y.len()] *= dy;
        }
        let mut factors = y;
        let mut coeff = if j == 0 { a } else { cy };
        for i in 0..=nx.min(order - j) {
            if i != 0 {
                coeff = coeff / i as f64;
                factors[(i + j - 1) % factors.len()] *= dx;
            }
            let [p, q, r, s] = factors;
            terms.push((coeff, [weight, p, q, r, s]));
        }
    }
    T::sum_products(&terms)
}

/// scale * weight * exp(log_q + log_df), optionally multiplied by the
/// local default probability. The two logs and weight keep their separate risks.
pub(crate) fn weighted_cash<T: Real>(
    log_q: T,
    log_step: Option<T>,
    log_df: T,
    weight: T,
    scale: Wide,
) -> Result<T> {
    use ql_math::scaled_math::{scaled_exp, scaled_exp_m1};
    let w = Wide::from_f64;
    let e = scale * scaled_exp(w(log_q.val()) + w(log_df.val()));
    let (a, b) = log_step.map_or((e, Wide::ZERO), |m| {
        (e * -scaled_exp_m1(w(m.val())), -e * exponential(m))
    });
    if T::derivative_order() > 2 {
        let dx = (log_q - log_q.val()) + (log_df - log_df.val());
        let dy = log_step.map_or(T::zero(), |m| m - m.val());
        return finite(nested_exp_cash(weight, a, dx, b, dy));
    }
    let v = a * weight.val();
    let bm = b * weight.val();
    finite(T::lift_jet2_fn(
        &[log_q, log_df, log_step.unwrap_or(T::zero()), weight],
        v.to_f64(),
        |i| match i {
            2 => bm,
            3 => a,
            _ => v,
        },
        |i, j| match (i, j) {
            (3, 3) => Wide::ZERO,
            (2, 3) | (3, 2) => b,
            (3, _) | (_, 3) => a,
            (2, _) | (_, 2) => bm,
            _ => v,
        },
    ))
}
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AffineSurvivalError {
    #[error("invalid CIR parameters, factor, market data or dated shift")]
    Input,
    #[error("CIR dates require ACT/360, ACT/365F or Business/252 on one clock")]
    Clock,
    #[error("before reference, reversed dates, or outside fitted support")]
    Range,
    #[error("fitted shift would permit negative pathwise intensity")]
    NegativeShift,
    #[error("a zero base marginal does not identify a deterministic clock")]
    UnidentifiedClock,
    #[error("target cumulative hazard is not in the finite operational-time range")]
    ClockRange,
    #[error("operational-clock speed or its requested risk is singular")]
    SingularClock,
    #[error("unrepresentable affine survival, hazard or risk")]
    Numerical,
    #[error(transparent)]
    Riccati(#[from] CirRiccatiError),
}
type Result<T> = std::result::Result<T, AffineSurvivalError>;

#[derive(Debug, Clone, Copy)]
enum Location {
    Endpoint(f64),
    Infinity,
    Vertex,
}
#[derive(Debug, Clone, Copy)]
struct Peak<T> {
    site: Location,
    y: T,
    margin: T,
    slope: T,
}
#[derive(Debug, Clone)]
enum Shift<T: Real> {
    TimeChanged(TimeChange<T>),
    Linear {
        times: Vec<f64>,
        rates: Vec<T>,
    },
    Fitted {
        market: SurvivalProbabilityCurve<T>,
        peaks: Vec<Peak<T>>,
    },
}
#[derive(Debug, Clone)]
pub struct DatedAffineSurvival<T: Real = f64> {
    origin: Date,
    clock: DayCounter,
    cir: CirIntensity<T>,
    tail: AffineTail,
    shift: Shift<T>,
}
// Use each absolute knot once. Differences of already rounded elapsed
// times can double or erase a narrow hazard bucket. Dated and quadrature
// queries can supply their own elapsed time even when the endpoints round.
fn bucket_spans(times: &[f64], s: f64, t: f64, d: f64) -> impl Iterator<Item = (usize, f64, Wide)> {
    let w = Wide::from_f64;
    let mut remaining = if d == t - s { w(t) - w(s) } else { w(d) };
    let mut i = times.partition_point(|&v| v <= s);
    let mut left = s;
    std::iter::from_fn(move || {
        if remaining.hi <= 0. {
            return None;
        }
        let end = times.get(i).copied().filter(|&v| v < t);
        let width = end
            .map(|v| w(v) - w(left))
            .filter(|&x| (x - remaining).hi < 0.)
            .unwrap_or(remaining);
        let bucket = (i, left, width);
        remaining = remaining - width;
        left = end.unwrap_or(t);
        i += 1;
        Some(bucket)
    })
}

fn market_integral<T: Real>(
    market: &SurvivalProbabilityCurve<T>,
    s: f64,
    t: f64,
    d: f64,
) -> RateIntegral<T> {
    let mut total = RateIntegral::zero();
    for (i, _, dt) in bucket_spans(&market.pillar_times, s, t, d) {
        total.add(
            market.hazard_rates[i.min(market.hazard_rates.len() - 1)],
            dt,
        );
    }
    total
}

fn positive<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.
}
fn finite<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(AffineSurvivalError::Numerical)
}
fn with_value<T: Real>(x: T, w: Wide) -> T {
    T::lift_jet2_fn(&[x], w.to_f64(), |_| Wide::from_f64(1.), |_, _| Wide::ZERO)
}
// Lift from the original log survival and hazard. Rounding exp(log) first
// loses exposure to a live hazard even when a large seed revives its derivative.
fn probability<T: Real>(log: T, e: Wide, loss: bool) -> T {
    let (value, slope) = if loss {
        (-log.val().exp_m1(), -e)
    } else {
        (log.val().exp(), e)
    };
    if T::derivative_order() > 2 {
        return nested_exp_cash(
            T::one(),
            Wide::from_f64(value),
            T::zero(),
            slope,
            log - log.val(),
        );
    }
    T::lift_jet2_fn(&[log], value, |_| slope, |_, _| slope)
}
pub(super) fn weighted_exp<T: Real>(log: T, weight: T) -> T {
    if log.val() < -700. {
        density(log, weight, exponential(log))
    } else {
        log.exp() * weight
    }
}
fn density<T: Real>(log: T, hazard: T, e: Wide) -> T {
    if T::derivative_order() > 2 {
        return nested_exp_cash(hazard, e, log - log.val(), Wide::ZERO, T::zero());
    }
    let v = e * hazard.val();
    T::lift_jet2_fn(
        &[log, hazard],
        v.to_f64(),
        |i| if i == 0 { v } else { e },
        |i, j| match (i, j) {
            (0, 0) => v,
            (1, 1) => Wide::ZERO,
            _ => e,
        },
    )
}
fn exponential<T: Real>(log: T) -> Wide {
    ql_math::scaled_math::scaled_exp(Wide::from_f64(log.val()))
}
impl<T: Real> CirIntensity<T> {
    fn validate(self, clock: &DayCounter) -> Result<()> {
        if !matches!(
            clock,
            DayCounter::Act360 | DayCounter::Act365Fixed | DayCounter::Business252(_)
        ) {
            return Err(AffineSurvivalError::Clock);
        }
        if [self.kappa, self.theta, self.sigma, self.x0]
            .into_iter()
            .all(positive)
        {
            Ok(())
        } else {
            Err(AffineSurvivalError::Input)
        }
    }
    fn kernel(self, t: f64) -> Result<CirRiccati<T>> {
        Ok(cir_riccati(self.kappa, self.sigma, T::from_f64(t))?)
    }
    fn scale(self) -> f64 {
        let a = self.kappa.val().max(self.sigma.val());
        if a == 0. { 1. } else { a }
    }
    // h_C=x0+L*y−C*y², y=scale·B. Scaling avoids squaring an unscaled volatility.
    fn polynomial(self) -> (T, T) {
        let s = self.scale();
        let v = self.sigma / s;
        (
            (self.kappa / s) * (self.theta - self.x0),
            (v * v) * (self.x0 * 0.5),
        )
    }
    fn carry(self, t: T, r: CirRiccati<T>, x: T) -> Result<T> {
        if r.b_prime.val() >= f64::MIN_POSITIVE {
            return Ok(x * r.b_prime);
        }
        // Two half-step loadings retain x·B′ even when B′ alone underflows.
        let half = cir_riccati(self.kappa, self.sigma, t * 0.5)?;
        let q = half.b_prime / (T::one() + self.u(half.b, half.b));
        Ok((x * q) * q)
    }
    fn mean(self, t: T, r: CirRiccati<T>, x: T) -> Result<T> {
        Ok((self.kappa * r.b).mul_add(self.theta, self.carry(t, r, x)?))
    }
    fn tail_y(self) -> T {
        let s = self.scale();
        let k = self.kappa / s;
        let v = self.sigma / s;
        T::from_f64(2.) / (k + (k * k + v * v * 2.).sqrt())
    }
    fn base(self, r: CirRiccati<T>) -> T {
        (self.kappa * r.integral) * self.theta
    }
    fn u(self, a: T, b: T) -> T {
        (self.sigma * a) * (self.sigma * b) * 0.5
    }
    /// Negative survivor-tilted log Laplace transform at loading b, divided by b.
    fn tilted_mean(self, x: T, t: T, r: CirRiccati<T>, b: T) -> Result<T> {
        let u = self.u(r.b, b);
        Ok((self.kappa * r.b * self.theta) * log_ratio(u) + self.carry(t, r, x)? / (T::one() + u))
    }
    // Certification is a sign decision against a binary64 market quote.
    // Already-rounded B and B′ can be on the wrong side of an adjacent quote.
    // Only the scalar endpoint check needs these wide intermediates; parameter
    // and state risk is differentiated with the shared Riccati primitive.
    fn endpoint(self, time: Option<f64>) -> (Wide, Wide) {
        use ql_math::scaled_math::{scaled_exp, scaled_exp_m1};
        let w = Wide::from_f64;
        if self.kappa.val() == 0. && self.sigma.val() == 0. {
            return (w(time.unwrap_or(0.)), w(1.));
        }
        let k = w(self.kappa.val());
        let v = w(self.sigma.val());
        let a = w(self.scale());
        let ka = k / a;
        let va = v / a;
        let square = ka * ka + va * va * 2.;
        let r = w(square.to_f64().sqrt());
        let g = (r + (square - r * r) / (r * 2.)) * a;
        let sum = k + g;
        let Some(t) = time else {
            return (w(2.) / sum, Wide::ZERO);
        };
        if t == 0. {
            return (Wide::ZERO, w(1.));
        }
        let z = -(g * t);
        let e = scaled_exp(z);
        let denom = sum + (v * v * 2. / sum) * e;
        let q = g * 2. / denom;
        (-scaled_exp_m1(z) * 2. / denom, q * q * e)
    }

    fn peak(self, m: T, lo: f64, hi: Option<f64>) -> Result<Peak<T>> {
        let (w, x) = (Wide::from_f64, self.x0);
        let a = w(self.kappa.val()) * (w(self.theta.val()) - w(x.val()));
        let twice_c = w(self.sigma.val()) * w(self.sigma.val()) * w(x.val());
        let left = self.endpoint(Some(lo));
        let right = self.endpoint(hi);
        let (l, c) = self.polynomial();
        let site = if (a - twice_c * left.0).hi <= 0. {
            Location::Endpoint(lo)
        } else if (a - twice_c * right.0).hi >= 0. {
            hi.map_or(Location::Infinity, Location::Endpoint)
        } else {
            Location::Vertex
        };
        // A truly zero market bucket cannot dominate a positive diffusion
        // marginal merely because the latter's exponential tail underflowed.
        if m.val() == 0. && (self.x0.val() > 0. || self.kappa.val() > 0. && self.theta.val() > 0.) {
            return Err(AffineSurvivalError::NegativeShift);
        }
        let (y, margin) = match site {
            Location::Vertex => {
                let y = (l / c) * 0.5;
                let margin = w(m.val()) - w(x.val()) - a * a / (twice_c * 2.);
                if margin.hi < 0. {
                    return Err(AffineSurvivalError::NegativeShift);
                }
                (y, with_value((m - x) - l * y * 0.5, margin))
            }
            place => {
                let (bt, db) = match place {
                    Location::Endpoint(t) if t == lo => left,
                    _ => right,
                };
                let (y, db_t) = match place {
                    Location::Infinity => (self.tail_y(), T::zero()),
                    Location::Endpoint(t) => {
                        let r = self.kernel(t)?;
                        (r.b * self.scale(), r.b_prime)
                    }
                    Location::Vertex => unreachable!(),
                };
                let y = with_value(y, bt * w(self.scale()));
                let sv = w(self.sigma.val()) * bt;
                let h = w(self.kappa.val()) * bt * w(self.theta.val()) + w(x.val()) * db;
                // Keep small positive or negative transients to a binding asymptote.
                let centered_theta = self.theta.val() >= x.val() && m.val() >= self.theta.val()
                    || (m.val() - self.theta.val()).abs() < (m.val() - x.val()).abs();
                let (primal, active) = if centered_theta {
                    let m0 = w(m.val()) - w(self.theta.val());
                    let v = (self.sigma / self.scale()) * y;
                    (
                        m0 + (w(self.theta.val()) - w(x.val())) * db
                            + w(self.theta.val()) * sv * sv * 0.5,
                        (m - self.theta) + (self.theta - x) * db_t + (self.theta * (v * 0.5)) * v,
                    )
                } else if h.to_f64() < 0.25 * x.val() {
                    (
                        w(m.val()) - h,
                        m - (self.kappa / self.scale()) * y * self.theta - x * db_t,
                    )
                } else {
                    (
                        (w(m.val()) - w(x.val())) - a * bt + w(x.val()) * sv * sv * 0.5,
                        (m - x) + y * (c * y - l),
                    )
                };
                let primal = if self.kappa.val() == 0. && self.sigma.val() == 0. {
                    primal
                } else {
                    let inf = self.endpoint(None).0;
                    let kth = w(self.kappa.val()) * w(self.theta.val());
                    let v2 = w(self.sigma.val()) * w(self.sigma.val());
                    let at_inf = if kth.is_zero() {
                        w(m.val())
                    } else {
                        // Rationalize m−h∞ via the stationary Riccati equation
                        // so equality to a rational limiting hazard is exact.
                        let z = w(m.val());
                        let k2t = w(self.kappa.val()) * kth * 2.;
                        (k2t * (z - w(self.theta.val())) + v2 * z * z)
                            / (k2t + v2 * (z + kth * inf))
                    };
                    let slope = a - twice_c * inf;
                    if matches!(place,Location::Endpoint(t) if t==lo)
                        && slope.hi < 0.
                        && at_inf.hi <= 0.
                    {
                        // A strictly decreasing terminal forward reaches its
                        // limit only asymptotically, even after exp underflow.
                        return Err(AffineSurvivalError::NegativeShift);
                    }
                    let gap = db * inf / (w(1.) + v2 * bt * inf * 0.5);
                    if matches!(place, Location::Infinity) || (gap / inf).to_f64() < 0.01 {
                        at_inf + gap * (slope + twice_c * gap * 0.5)
                    } else {
                        primal
                    }
                };
                if primal.hi < 0. {
                    return Err(AffineSurvivalError::NegativeShift);
                }
                (y, with_value(active, primal))
            }
        };
        let slope = match site {
            Location::Vertex => T::zero(),
            _ => l - (c * y) * 2.,
        };
        if ![y, margin, slope].into_iter().all(|v| v.all_lanes_finite()) {
            return Err(AffineSurvivalError::Numerical);
        }
        if margin.val() < 0. {
            return Err(AffineSurvivalError::NegativeShift);
        }
        Ok(Peak {
            site,
            y,
            margin,
            slope,
        })
    }
    /// Nonnegative, endpoint/vertex-centered shift. Near contact never form
    /// a tiny positive shift by subtracting two rounded marginal hazards.
    fn phi(self, peak: Peak<T>, s: f64, z: f64) -> Result<T> {
        let t = s + z;
        let (_, c) = self.polynomial();
        let y = if matches!(peak.site, Location::Vertex) {
            let dy = self.kernel(t)?.b * self.scale() - peak.y;
            dy.mul_add(c * dy, peak.margin)
        } else {
            // B(v+d)−B(v) = B'(v) B(d)/(1+σ²B(v)B(d)/2).
            let (base, r, step) = match peak.site {
                Location::Infinity => {
                    let r = self.kernel(t)?;
                    (
                        t,
                        r,
                        -peak.y
                            / (T::one()
                                + (self.sigma * r.b) * (self.sigma / self.scale()) * peak.y * 0.5),
                    )
                }
                Location::Endpoint(v) => {
                    let dx = (s - v) + z;
                    let base = if dx >= 0. { v } else { t };
                    let r = self.kernel(base)?;
                    let b = self.kernel(dx.abs())?.b;
                    let step = b * self.scale() / (T::one() + self.u(r.b, b));
                    (base, r, if dx >= 0. { step } else { -step })
                }
                Location::Vertex => unreachable!(),
            };
            let dy = step * r.b_prime;
            let coefficient = c * dy - peak.slope;
            if r.b_prime.val() < f64::MIN_POSITIVE {
                peak.margin + self.carry(T::from_f64(base), r, step * coefficient)?
            } else {
                dy.mul_add(coefficient, peak.margin)
            }
        };
        if positive(y) {
            Ok(y)
        } else {
            Err(AffineSurvivalError::Numerical)
        }
    }
    fn shift_area(self, peak: Peak<T>, s: f64, dt: f64) -> Result<T> {
        // Near a binding fit use the positive local shift itself. Geometric
        // panels resolve the CIR relaxation layer even on a long flat tail.
        const X: [f64; 4] = [
            0.1834346424956498,
            0.525532409916329,
            0.7966664774136267,
            0.9602898564975363,
        ];
        const W: [f64; 4] = [
            0.362683783378362,
            0.3137066458778873,
            0.2223810344533745,
            0.1012285362903763,
        ];
        let mut left = 0.;
        let mut width = dt.min(0.5 / self.scale());
        let mut area = T::zero();
        while left < dt {
            width = width.min(dt - left);
            let right = left + width;
            if right <= left {
                return Err(AffineSurvivalError::Numerical);
            }
            let mut average = T::zero();
            for (&x, &w) in X.iter().zip(&W) {
                for sign in [-1., 1.] {
                    average +=
                        self.phi(peak, s, left + width * (0.5 + sign * 0.5 * x))? * (0.5 * w);
                }
            }
            area += average * width;
            left = right;
            width *= 2.;
        }
        finite(area)
    }
}
impl<T: Real> DatedAffineSurvival<T> {
    /// Dates start at the origin and shifts interpolate linearly in model time.
    /// No default jumps; weak Feller parameters are permitted.
    pub fn from_shift(
        origin: Date,
        clock: DayCounter,
        cir: CirIntensity<T>,
        nodes: Vec<(Date, T)>,
        tail: AffineTail,
    ) -> Result<Self> {
        cir.validate(&clock)?;
        if nodes.first().map(|x| x.0) != Some(origin) || nodes.iter().any(|x| !positive(x.1)) {
            return Err(AffineSurvivalError::Input);
        }
        let (times, rates): (Vec<_>, Vec<_>) = nodes
            .into_iter()
            .map(|(d, p)| (clock.year_fraction(origin, d, None, None), p))
            .unzip();
        if times.windows(2).any(|w| w[0] >= w[1]) {
            return Err(AffineSurvivalError::Input);
        }
        Ok(Self {
            origin,
            clock,
            cir,
            tail,
            shift: Shift::Linear { times, rates },
        })
    }
    /// Fit ψ to the input's piecewise-constant market hazard. All pillar times
    /// use this clock from the market reference. Check the entire support,
    /// not just whether the implied shift is positive at the pillars.
    pub fn fit_market(
        clock: DayCounter,
        cir: CirIntensity<T>,
        market: SurvivalProbabilityCurve<T>,
        tail: AffineTail,
    ) -> Result<Self> {
        cir.validate(&clock)?;
        market
            .validate_nodes()
            .map_err(|_| AffineSurvivalError::Input)?;
        TapeScope::rollback_on_err(|| {
            let mut peaks = Vec::with_capacity(market.pillar_times.len() + 1);
            let mut lo = 0.;
            for (&hi, &m) in market.pillar_times.iter().zip(&market.hazard_rates) {
                peaks.push(cir.peak(m, lo, Some(hi))?);
                lo = hi;
            }
            if tail == AffineTail::Flat {
                peaks.push(cir.peak(*market.hazard_rates.last().unwrap(), lo, None)?);
            }
            Ok(Self {
                origin: market.reference_date,
                clock,
                cir,
                tail,
                shift: Shift::Fitted { market, peaks },
            })
        })
    }
    /// Original marginal, for product engines that specifically require a
    /// piecewise-flat hazard. Its own extrapolation convention still applies.
    pub fn fitted_market(&self) -> Option<&SurvivalProbabilityCurve<T>> {
        match &self.shift {
            Shift::Fitted { market, .. } => Some(market),
            Shift::TimeChanged(tc) => Some(&tc.market),
            Shift::Linear { .. } => None,
        }
    }
    pub fn reference_date(&self) -> Date {
        self.origin
    }
    pub fn day_counter(&self) -> &DayCounter {
        &self.clock
    }
    pub(crate) fn relaxation_geometry(
        &self,
        left: f64,
        right: f64,
        duration: f64,
    ) -> Result<(f64, f64, bool)> {
        let d = match &self.shift {
            Shift::TimeChanged(tc) => tc.primal_span(left, right, duration)?,
            _ => duration,
        };
        Ok((
            d,
            (self.cir.kappa.val() * d).hypot((self.cir.sigma.val() * d) * std::f64::consts::SQRT_2),
            matches!(self.shift, Shift::TimeChanged(_)),
        ))
    }
    /// Detached quadrature monitor only. Use both fractions locally at a
    /// strongly accelerating/decelerating clock, not a calendar-time surrogate.
    pub(crate) fn relaxation_position(
        &self,
        left: f64,
        right: f64,
        duration: f64,
        z: f64,
        span: f64,
    ) -> Result<(f64, f64)> {
        let Shift::TimeChanged(tc) = &self.shift else {
            return Ok((z, 1. - z));
        };
        if span == 0. || z == 0. || z == 1. {
            return Ok((z, 1. - z));
        }
        let width = right - left;
        let u = width.mul_add(z, left);
        let first = tc.primal_span(left, u, z * duration)? / span;
        if first <= 0.5 {
            Ok((first, 1. - first))
        } else {
            let last = tc.primal_span(u, right, (1. - z) * duration)? / span;
            Ok((1. - last, last))
        }
    }
    /// Absolute model times of shift or market-hazard knots, in input order.
    pub fn knot_times(&self) -> &[f64] {
        match &self.shift {
            Shift::TimeChanged(tc) => &tc.market.pillar_times,
            Shift::Linear { times, .. } => times,
            Shift::Fitted { market, .. } => &market.pillar_times,
        }
    }
    /// Default in (left,right], retaining the observation at anchor. All
    /// times are measured from this law's original reference on its clock.
    pub fn interval_times(
        &self,
        anchor: f64,
        left: f64,
        right: f64,
        condition: AffineCondition<T>,
    ) -> Result<AffineDefaultInterval<T>> {
        self.interval(
            [anchor, left, right, left - anchor, right - left],
            condition,
        )
    }
    pub(crate) fn interval(
        &self,
        window: [f64; 5],
        condition: AffineCondition<T>,
    ) -> Result<AffineDefaultInterval<T>> {
        TapeScope::rollback_on_err(|| {
            let [anchor, left, _, age, _] = window;
            let (l, _) = self.window([anchor, anchor, left, 0., age], condition, false)?;
            let (m, _) = self.window(window, condition, false)?;
            Ok(AffineDefaultInterval {
                log_survival_to_left: l,
                log_survival_over_interval: m,
            })
        })
    }
    pub fn interval_dates(
        &self,
        anchor: Date,
        left: Date,
        right: Date,
        condition: AffineCondition<T>,
    ) -> Result<AffineDefaultInterval<T>> {
        if anchor < self.origin || left < anchor || right < left {
            return Err(AffineSurvivalError::Range);
        }
        let time = |a, b| self.clock.year_fraction(a, b, None, None);
        let (s, a, b) = (
            time(self.origin, anchor),
            time(self.origin, left),
            time(self.origin, right),
        );
        self.interval([s, a, b, time(anchor, left), time(left, right)], condition)
    }
    pub(crate) fn log_survival_span(
        &self,
        s: f64,
        t: f64,
        elapsed: f64,
        condition: AffineCondition<T>,
    ) -> Result<T> {
        self.window([s, s, t, 0., elapsed], condition, false)
            .map(|p| p.0)
    }
    pub fn spot_at(&self, date: Date) -> Result<AffineSurvivalPoint<T>> {
        self.at_dates(self.origin, date, AffineCondition::Alive)
    }
    pub fn at_dates(
        &self,
        from: Date,
        to: Date,
        condition: AffineCondition<T>,
    ) -> Result<AffineSurvivalPoint<T>> {
        if from < self.origin || to < from {
            return Err(AffineSurvivalError::Range);
        }
        let time = |a, b| self.clock.year_fraction(a, b, None, None);
        self.evaluate(
            time(self.origin, from),
            time(self.origin, to),
            time(from, to),
            condition,
        )
    }
    pub fn at_times(
        &self,
        from: f64,
        to: f64,
        condition: AffineCondition<T>,
    ) -> Result<AffineSurvivalPoint<T>> {
        self.evaluate(from, to, to - from, condition)
    }
    fn evaluate(
        &self,
        s: f64,
        t: f64,
        d: f64,
        condition: AffineCondition<T>,
    ) -> Result<AffineSurvivalPoint<T>> {
        TapeScope::rollback_on_err(|| {
            let (log, hazard) = self.log_hazard(s, t, d, condition)?;
            let e = exponential(log);
            Ok(AffineSurvivalPoint {
                log_survival: log,
                survival: finite(probability(log, e, false))?,
                default_probability: finite(probability(log, e, true))?,
                hazard_rate: hazard,
                default_density: finite(density(log, hazard, e))?,
            })
        })
    }
    fn log_hazard(&self, s: f64, t: f64, d: f64, condition: AffineCondition<T>) -> Result<(T, T)> {
        self.window([s, s, t, 0., d], condition, true)
    }
    fn window(
        &self,
        window: [f64; 5],
        condition: AffineCondition<T>,
        need_hazard: bool,
    ) -> Result<(T, T)> {
        let [anchor, s, t, age, d] = window;
        let times = self.knot_times();
        if !anchor.is_finite()
            || anchor < 0.
            || s < anchor
            || !age.is_finite()
            || age < 0.
            || !d.is_finite()
            || d < 0.
            || !s.is_finite()
            || !t.is_finite()
            || s < 0.
            || t < s
            || self.tail == AffineTail::Reject && t > *times.last().unwrap()
        {
            return Err(AffineSurvivalError::Range);
        }
        if matches!(condition,AffineCondition::State(x) if !positive(x)) {
            return Err(AffineSurvivalError::Input);
        }
        if let Shift::TimeChanged(tc) = &self.shift {
            return tc.evaluate(self.cir, self.tail, window, condition, need_hazard);
        }
        let c = self.cir;
        let spans = || bucket_spans(times, s, t, d);
        let (h, hazard) = match &self.shift {
            Shift::TimeChanged(_) => unreachable!(),
            Shift::Linear { rates, .. } => {
                let r = c.kernel(d)?;
                let linear = |i: usize, at: f64, offset: Wide, scale: f64| {
                    let w = Wide::from_f64;
                    if i == 0 || i >= times.len() {
                        return rates[i.saturating_sub(1).min(rates.len() - 1)] * scale;
                    }
                    let (l, r) = (times[i - 1], times[i]);
                    let den = w(r) - w(l);
                    let wl = ((w(r) - w(at)) - offset) / den * scale;
                    let wr = ((w(at) - w(l)) + offset) / den * scale;
                    let levels = [rates[i - 1], rates[i]];
                    T::lift_jet2_fn(
                        &levels,
                        (w(levels[0].val()) * wl + w(levels[1].val()) * wr).to_f64(),
                        |j| if j == 0 { wl } else { wr },
                        |_, _| Wide::ZERO,
                    )
                };
                // A linear function integrates exactly at the local midpoint.
                // Apply the span before rounding any subnormal midpoint rate.
                let add = spans().fold(T::zero(), |sum, (i, a, z)| {
                    sum + linear(i, a, z * 0.5, z.to_f64())
                });
                let shift = linear(times.partition_point(|&x| x < t), t, Wide::ZERO, 1.);
                match condition {
                    AffineCondition::State(x) => {
                        let mu = if age == 0. {
                            x
                        } else {
                            c.tilted_mean(x, T::from_f64(age), c.kernel(age)?, r.b)?
                        };
                        let horizon = age + d;
                        let end = if age == 0. { r } else { c.kernel(horizon)? };
                        (
                            add + c.base(r) + mu * r.b,
                            shift + c.mean(T::from_f64(horizon), end, x)?,
                        )
                    }
                    AffineCondition::Alive => (
                        add + c.base(r)
                            + r.b * c.tilted_mean(c.x0, T::from_f64(s), c.kernel(s)?, r.b)?,
                        shift + c.mean(T::from_f64(t), c.kernel(t)?, c.x0)?,
                    ),
                }
            }
            Shift::Fitted { market, peaks } => {
                let ix = times
                    .partition_point(|&v| if s == t { v <= t } else { v < t })
                    .min(peaks.len() - 1);
                let market_rate = market.hazard_rates[ix.min(times.len() - 1)];
                let market_h = market_integral(market, s, t, d).resolved();
                match condition {
                    AffineCondition::Alive => (market_h, market_rate),
                    AffineCondition::State(x) => {
                        let r = c.kernel(d)?;
                        let mu = if age == 0. {
                            x
                        } else {
                            c.tilted_mean(x, T::from_f64(age), c.kernel(age)?, r.b)?
                        };
                        let correction = if anchor == 0. {
                            let rs = c.kernel(s)?;
                            c.carry(T::from_f64(s), rs, x - c.x0)? / (T::one() + c.u(rs.b, r.b))
                        } else {
                            mu - c.tilted_mean(c.x0, T::from_f64(s), c.kernel(s)?, r.b)?
                        };
                        let integrated = r.b.mul_add(correction, market_h);
                        // The adjustment cancels identically for the initialized state.
                        // Near zero conditional loss instead integrate the genuinely
                        // nonnegative compensator, retaining higher-order short PDs.
                        let h =
                            if correction.val() >= 0. || integrated.val() > 0.02 * market_h.val() {
                                integrated
                            } else {
                                spans().try_fold(T::zero(), |sum, (i, a, z)| {
                                    c.shift_area(peaks[i], a, z.to_f64()).map(|v| sum + v)
                                })? + c.base(r)
                                    + mu * r.b
                            };
                        let horizon = age + d;
                        let end = if age == 0. { r } else { c.kernel(horizon)? };
                        let centered = if end.b_prime.val() >= f64::MIN_POSITIVE {
                            (x - c.x0).mul_add(end.b_prime, market_rate)
                        } else {
                            market_rate + c.carry(T::from_f64(horizon), end, x - c.x0)?
                        };
                        let hazard = if anchor == 0.
                            && (x.val() >= c.x0.val() || centered.val() > 0.02 * market_rate.val())
                        {
                            centered
                        } else {
                            c.phi(peaks[ix], t, 0.)? + c.mean(T::from_f64(horizon), end, x)?
                        };
                        (h, hazard)
                    }
                }
            }
        };
        if !positive(h) || !positive(hazard) {
            return Err(AffineSurvivalError::Numerical);
        }
        Ok((-h, hazard))
    }
}
fn marginal<T: Real>(evaluate: impl FnOnce() -> Result<T>) -> T {
    TapeScope::rollback_on_err(evaluate).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// The trait is a spot marginal, not a conditioned market view. Its infallible
/// methods return NaN outside the supported range; use at_times for checked calls.
impl<T: Real> DefaultProbabilityTermStructure<T> for DatedAffineSurvival<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn survival_probability(&self, t: f64) -> T {
        marginal(|| {
            self.window([0., 0., t, 0., t], AffineCondition::Alive, false)
                .and_then(|(l, _)| finite(probability(l, exponential(l), false)))
        })
    }
    fn hazard_rate(&self, t: f64) -> T {
        marginal(|| {
            self.log_hazard(0., t, t, AffineCondition::Alive)
                .map(|(_, h)| h)
        })
    }
    fn default_density(&self, t: f64) -> T {
        marginal(|| {
            self.log_hazard(0., t, t, AffineCondition::Alive)
                .and_then(|(l, h)| finite(density(l, h, exponential(l))))
        })
    }
    fn default_probability(&self, lo: f64, hi: f64) -> T {
        marginal(|| {
            self.interval_times(0., lo, hi, AffineCondition::Alive)?
                .mass()
        })
    }
    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        marginal(|| {
            self.window([lo, lo, hi, 0., hi - lo], AffineCondition::Alive, false)
                .and_then(|(l, _)| finite(probability(l, exponential(l), true)))
        })
    }
}

impl DatedAffineSurvival<f64> {
    /// Parameters and elapsed raw-factor time for the exercise state *given life*.
    /// A survivor without a newly observed state retains the original prior.
    pub(crate) fn exercise_prior(
        &self,
        s: f64,
        e: f64,
        elapsed: f64,
        condition: AffineCondition<f64>,
    ) -> Result<(CirIntensity, f64, f64, Wide, Wide)> {
        let (raw, d) = match condition {
            AffineCondition::Alive => (self.cir.x0, self.operational_time(e)?),
            AffineCondition::State(x) if x.is_finite() && x >= 0. => {
                (x, self.operational_span_over(s, e, elapsed)?)
            }
            _ => return Err(AffineSurvivalError::Input),
        };
        let (b, bp) = self.cir.endpoint(Some(d));
        Ok((self.cir, raw, d, b, bp))
    }

    /// Keep a state-risk revaluation on the very same fitted curve; the
    /// unknown exercised factor, not a recalibrated x0, will be seeded.
    pub(crate) fn for_state_risk(
        &self,
        cache_entries: usize,
    ) -> Result<DatedAffineSurvival<ql_ad::Dual<1>>> {
        let c = ql_ad::Dual::from_f64;
        let p = CirIntensity {
            x0: c(self.cir.x0),
            kappa: c(self.cir.kappa),
            theta: c(self.cir.theta),
            sigma: c(self.cir.sigma),
        };
        let market = |v: &SurvivalProbabilityCurve<f64>| {
            SurvivalProbabilityCurve::try_new(
                v.reference_date,
                v.pillar_times.clone(),
                v.hazard_rates.iter().copied().map(c).collect(),
            )
            .map_err(|_| AffineSurvivalError::Input)
        };
        match &self.shift {
            Shift::Linear { times, rates } => Ok(DatedAffineSurvival {
                origin: self.origin,
                clock: self.clock.clone(),
                cir: p,
                tail: self.tail,
                shift: Shift::Linear {
                    times: times.clone(),
                    rates: rates.iter().copied().map(c).collect(),
                },
            }),
            Shift::Fitted { market: m, .. } => {
                DatedAffineSurvival::fit_market(self.clock.clone(), p, market(m)?, self.tail)
            }
            Shift::TimeChanged(tc) => {
                let mut v = DatedAffineSurvival::time_changed_market(
                    self.clock.clone(),
                    p,
                    market(&tc.market)?,
                    self.tail,
                )?;
                if let Shift::TimeChanged(tc) = &mut v.shift {
                    tc.memoize_exercise(cache_entries);
                }
                Ok(v)
            }
        }
    }
}
