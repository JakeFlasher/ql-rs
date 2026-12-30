//! Payment-forward-measure benchmark for locally clipped compounded overnight fixings.
//! Distinct future fixing IDs use a common Gaussian factor; a repeated date reuses one draw.
use crate::{OptionletModel, quadrature::gauss_legendre};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::scaled_math::{scaled_exp_m1, scaled_ln_1p};
use ql_time::Date;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LocalRfrFixing {
    Known(f64),
    /// Mean rate and total standard deviation (rate units or shifted log units) under the payment measure.
    Future {
        mean: f64,
        total_std_dev: f64,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct LocalRfrExposure {
    pub fixing_date: Date,
    pub weight: f64,
    pub fixing: LocalRfrFixing,
}
#[derive(Clone, Copy, Debug)]
pub struct LocalRfrJointModel {
    pub marginal: OptionletModel,
    /// Correlation of distinct latent Gaussian anchors, not of shifted-lognormal rates.
    pub correlation: f64,
    pub floor: f64,
    pub cap: f64,
}
#[derive(Debug, Error, PartialEq, Eq)]
pub enum LocalRfrJointError {
    #[error("invalid fixing law, clip bounds, correlation, or daily growth domain")]
    InvalidInput,
    #[error("inconsistent observations of the same fixing date")]
    ConflictingFixing,
    #[error("at most three applications of one stochastic fixing are supported")]
    SizeLimit,
    #[error("unrepresentable clipped compound expectation")]
    Numerical,
}

// Work in rate coordinates or the log return of the displaced fixing.
struct ShiftedRate {
    gross: f64,
    mean: f64,
    offset: f64,
}

impl ShiftedRate {
    fn rate(&self, x: f64) -> f64 {
        if x.abs() < 0.5 {
            self.gross.mul_add(x.exp_m1(), self.mean)
        } else {
            (self.gross.ln() + x).exp() - self.offset
        }
    }

    fn cut(&self, r: f64) -> f64 {
        if r + self.offset <= 0. {
            f64::NEG_INFINITY
        } else if (r - self.mean).abs() < 0.5 * self.gross {
            ((r - self.mean) / self.gross).ln_1p()
        } else {
            (r + self.offset).ln() - self.gross.ln()
        }
    }
}

struct Anchor {
    loc: f64,
    sd: f64,
    displacement: Option<ShiftedRate>,
    annual: bool,
    lower: f64,
    upper: f64,
    weights: [f64; 3],
    uses: usize,
}
fn finite(x: f64) -> Result<f64, LocalRfrJointError> {
    x.is_finite()
        .then_some(x)
        .ok_or(LocalRfrJointError::Numerical)
}
fn merge(a: f64, b: f64) -> f64 {
    a.mul_add(b, a + b)
}
fn prob(a: f64, b: f64) -> f64 {
    if a >= 0. {
        (-a).norm_cdf() - (-b).norm_cdf()
    } else {
        b.norm_cdf() - a.norm_cdf()
    }
}
impl Anchor {
    fn new(
        mean: f64,
        sd: f64,
        model: LocalRfrJointModel,
        spread: f64,
        annual: bool,
    ) -> Result<Self, LocalRfrJointError> {
        // Express the clipped quote in paid-rate units. Only the applied
        // daily growth has a positivity constraint.
        let (loc, lower, upper, displacement) = match model.marginal {
            OptionletModel::Normal => (finite(mean + spread)?, model.floor, model.cap, None),
            OptionletModel::ShiftedLognormal { shift } => {
                let law = ShiftedRate {
                    gross: finite(mean + shift)?,
                    mean: finite(mean + spread)?,
                    offset: finite(shift - spread)?,
                };
                (
                    finite(-0.5 * sd * sd)?,
                    law.cut(model.floor),
                    law.cut(model.cap),
                    Some(law),
                )
            }
        };
        Ok(Self {
            loc,
            sd,
            displacement,
            annual,
            lower,
            upper,
            weights: [0.; 3],
            uses: 0,
        })
    }
    fn add(&mut self, weight: f64) -> Result<(), LocalRfrJointError> {
        if self.uses == 3 {
            return Err(LocalRfrJointError::SizeLimit);
        }
        // Coefficients of the excess polynomial product_j(1 + weight_j * clipped_rate) − 1.
        for j in (1..=self.uses).rev() {
            self.weights[j] = finite(weight.mul_add(self.weights[j - 1], self.weights[j]))?;
        }
        self.weights[0] = finite(self.weights[0] + weight)?;
        self.uses += 1;
        Ok(())
    }
    fn excess(&self, x: f64) -> f64 {
        if self.annual {
            return (self.weights[0] * x.ln_1p()).exp_m1();
        }
        self.weights[..self.uses]
            .iter()
            .rev()
            .fold(0.0_f64, |a, &w| a.mul_add(x, w))
            * x
    }
    fn conditional(
        &self,
        z: f64,
        common: f64,
        residual: f64,
        model: LocalRfrJointModel,
    ) -> Result<f64, LocalRfrJointError> {
        let loc = finite((self.sd * common).mul_add(z, self.loc))?;
        let s = self.sd * residual;
        let clipped = |x: f64| {
            if x <= self.lower {
                model.floor
            } else if x >= self.upper {
                model.cap
            } else if let Some(law) = &self.displacement {
                law.rate(x)
            } else {
                x
            }
        };
        if s == 0. {
            return finite(self.excess(clipped(loc)));
        }
        let (a, b) = ((self.lower - loc) / s, (self.upper - loc) / s);
        let (left, right) = (a.norm_cdf(), (-b).norm_cdf());
        // Combine a thin interior before subtracting any moments. Its
        // small probability can otherwise introduce an error wider than the collar.
        if !self.annual && (b - a) * (1. + a.abs().max(b.abs()) + s) < 0.125 {
            let (base, edge, tail) = if left >= right {
                (self.excess(model.floor), self.excess(model.cap), right)
            } else {
                (self.excess(model.cap), self.excess(model.floor), left)
            };
            let mut excess = (edge - base).mul_add(tail, base);
            let rule = gauss_legendre(8);
            for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
                let t = (node + 1.) * 0.5;
                let x = (self.upper - self.lower).mul_add(t, self.lower);
                let u = (b - a).mul_add(t, a);
                let mass = 0.5 * w * (b - a) * u.norm_pdf();
                excess = (self.excess(clipped(x)) - base).mul_add(mass, excess);
            }
            return finite(excess);
        }
        // Evaluate the atoms at the bounds separately from the truncated interior moments.
        let mut excess = 0.;
        if left > 0. {
            excess += self.excess(model.floor) * left;
        }
        if right > 0. {
            excess += self.excess(model.cap) * right;
        }
        let p = prob(a, b);
        if p == 0. {
            return finite(excess);
        }
        if self.annual {
            // Repeated Business/252 observations share a single annual
            // fixing. Integrate its fractional power between the two atoms.
            let interior = ql_math::gauss_kronrod_integrate_report_with_relative_tol(
                |u| self.excess(clipped(s.mul_add(u, loc))) * u.norm_pdf(),
                a.max(-40.),
                b.min(40.),
                1e-18 * p,
                5e-14,
                2048,
            )
            .map_err(|_| LocalRfrJointError::Numerical)?;
            return finite(excess + interior.value);
        }
        let moments = match &self.displacement {
            None => {
                let (pa, pb) = (a.norm_pdf(), b.norm_pdf());
                let mut m = [p, 0., 0., 0.];
                for k in 1..=self.uses {
                    let j = k as i32 - 1;
                    // Integration by parts over the raw rate [floor,cap].
                    let edge = |r: f64, d: f64| if d == 0. { 0. } else { r.powi(j) * d };
                    m[k] = loc * m[k - 1] + s * (edge(model.floor, pa) - edge(model.cap, pb));
                    if k > 1 {
                        m[k] += (k - 1) as f64 * s * s * m[k - 2];
                    }
                }
                m
            }
            Some(law) => {
                let shared = self.sd * common;
                let log_mean = shared * (z - 0.5 * shared);
                // Center the moments when all the tilted Gaussians have
                // similar mass inside the bounds. For a distant tail keep
                // the truncated mass in log space instead.
                let tilt = s * self.uses as f64;
                let centered = tilt * a.max(tilt - b) <= 0.125;
                let mut m = [0.; 4];
                if !centered {
                    m[0] = p;
                }
                for (k, x) in m.iter_mut().enumerate().take(self.uses + 1).skip(1) {
                    let j = k as f64;
                    let js = j * s;
                    let log_scale = j * (log_mean + law.gross.ln()) + 0.5 * (j - 1.) * j * s * s;
                    if centered {
                        let shift = |u| ql_math::normal_cdf_increment(u, -js);
                        *x = log_scale.exp() * (shift(b) - shift(a));
                    } else {
                        let mass = prob(a - js, b - js);
                        if mass == 0. && log_scale > 700. {
                            return Err(LocalRfrJointError::Numerical);
                        }
                        if mass > 0. {
                            *x = (log_scale + mass.ln()).exp();
                        }
                    }
                }
                for degree in 1..=self.uses {
                    for k in (degree..=self.uses).rev() {
                        m[k] = (-law.offset).mul_add(m[k - 1], m[k]);
                    }
                }
                if centered {
                    let r = law.rate(log_mean);
                    m[1] = r.mul_add(p, m[1]);
                    if self.uses > 1 {
                        let gross = law.gross * log_mean.exp();
                        let t = (s * s).exp_m1();
                        let variance = gross * gross * t;
                        m[2] += r.mul_add(r, variance) * p;
                        m[3] += (3. * r + gross * t * (3. + t)).mul_add(variance, r * r * r) * p;
                    }
                }
                m
            }
        };
        finite(
            self.weights[..self.uses]
                .iter()
                .zip(&moments[1..])
                .fold(excess, |v, (&w, &m)| w.mul_add(m, v)),
        )
    }
}

/// Returns E[product(1 + weight * clip(rate)) − 1], before gearing, spread, annualization,
/// notional or discounting. Thin intervals use direct integration of the clipped payoff.
/// One-dimensional quadrature integrates the common factor. Each random fixing may occur at most three times.
/// Deterministic fixings and the number of distinct dates are not limited. No market calibration.
pub fn local_rfr_joint_excess(
    resets: &[LocalRfrExposure],
    model: LocalRfrJointModel,
) -> Result<f64, LocalRfrJointError> {
    finite(joint_excess(resets, model, 0., false)?.to_f64())
}

// Keep the excess separate from one and preserve the cross terms
// until a potentially offsetting coupon spread has been applied.
pub(super) fn accrue_known(previous: Wide, rate: Wide, weight: f64, annual: bool) -> Wide {
    let delta = if annual {
        scaled_exp_m1(scaled_ln_1p(rate) * weight)
    } else {
        rate * weight
    };
    previous + delta + previous * delta
}

pub(super) fn joint_excess(
    resets: &[LocalRfrExposure],
    model: LocalRfrJointModel,
    inside: f64,
    annual: bool,
) -> Result<Wide, LocalRfrJointError> {
    use LocalRfrJointError::{ConflictingFixing, InvalidInput};
    let LocalRfrJointModel {
        floor,
        cap,
        correlation: rho,
        marginal,
    } = model;
    if resets.is_empty()
        || !floor.is_finite()
        || !cap.is_finite()
        || floor > cap
        || !(0.0..=1.).contains(&rho)
        || matches!(marginal, OptionletModel::ShiftedLognormal{shift} if !shift.is_finite() || shift<0.)
    {
        return Err(InvalidInput);
    }
    let mut laws = BTreeMap::new();
    let mut anchors: BTreeMap<Date, Anchor> = BTreeMap::new();
    let mut known = Wide::ZERO;
    let clip = |x: f64| {
        let applied = Wide::from_f64(x) + Wide::from_f64(inside);
        if (applied - Wide::from_f64(floor)).hi < 0. {
            Wide::from_f64(floor)
        } else if (applied - Wide::from_f64(cap)).hi > 0. {
            Wide::from_f64(cap)
        } else {
            applied
        }
    };
    for r in resets {
        let w = r.weight;
        if !w.is_finite()
            || w <= 0.
            || (annual && floor <= -1.)
            || (!annual && (w.mul_add(floor, 1.) <= 0. || !w.mul_add(cap, 1.).is_finite()))
        {
            return Err(InvalidInput);
        }
        if laws
            .insert(r.fixing_date, r.fixing)
            .is_some_and(|prev| prev != r.fixing)
        {
            return Err(ConflictingFixing);
        }
        let x = match r.fixing {
            LocalRfrFixing::Known(x) if x.is_finite() => clip(x),
            LocalRfrFixing::Future {
                mean,
                total_std_dev: sd,
            } if mean.is_finite() && sd.is_finite() && sd >= 0. => {
                let always_capped = if let OptionletModel::ShiftedLognormal { shift } = marginal {
                    if !(mean + shift).is_finite() || mean + shift <= 0. {
                        return Err(InvalidInput);
                    }
                    cap <= inside - shift
                } else {
                    false
                };
                if always_capped {
                    Wide::from_f64(cap)
                } else if sd == 0. || floor == cap {
                    clip(mean)
                } else {
                    let a = match anchors.entry(r.fixing_date) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => {
                            e.insert(Anchor::new(mean, sd, model, inside, annual)?)
                        }
                    };
                    a.add(w)?;
                    continue;
                }
            }
            _ => return Err(InvalidInput),
        };
        known = accrue_known(known, x, w, annual);
    }
    if anchors.is_empty() {
        return Ok(known);
    }
    let known = finite(known.to_f64())?;
    // With just one distinct anchor its marginal already includes all its variance.
    let rho = if anchors.len() == 1 { 0. } else { rho };
    let common = rho.sqrt();
    let residual = (1. - rho).sqrt();
    let anchors: Vec<_> = anchors.into_values().collect();
    let at = |z| {
        anchors.iter().try_fold(known, |p, a| {
            finite(merge(p, a.conditional(z, common, residual, model)?))
        })
    };
    if rho == 0. {
        return at(0.).map(Wide::from_f64);
    }
    // Positive daily factors make the cap an upper bound and -1 a lower bound on the excess.
    let upper = anchors
        .iter()
        .try_fold(known, |p, a| finite(merge(p, a.excess(cap))))?;
    let log_bound = upper.abs().max(1.).ln();
    let mut cuts: Vec<_> = (-28..=28).map(|k| f64::from(k) * 2.).collect();
    let width = residual / common;
    if width < 0.25 {
        // Resolve narrow transitions and the exact kinks at perfect correlation.
        for a in &anchors {
            for edge in [a.lower, a.upper] {
                let kink = (edge - a.loc) / (a.sd * common);
                for c in [kink - 8. * width, kink, kink + 8. * width] {
                    if (-56.0..56.).contains(&c) {
                        cuts.push(c);
                    }
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
    }
    let rule = gauss_legendre(24);
    let log_sqrt_tau = 0.5 * std::f64::consts::TAU.ln();
    let (mut ans, mut roundoff) = (0., 0.);
    let mut prev = 0.;
    for end in [12., 24., 40., 56.] {
        for c in cuts.windows(2) {
            let half = (c[1] - c[0]) * 0.5;
            let mid = (c[0] + c[1]) * 0.5;
            if mid.abs() >= end || mid.abs() < prev {
                continue;
            }
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = half.mul_add(x, mid);
                let f = at(z)?;
                let density_times_payoff = if z.abs() < 32. || f == 0. {
                    f * z.norm_pdf()
                } else {
                    f.signum() * (f.abs().ln() - 0.5 * z * z - log_sqrt_tau).exp()
                };
                let y = half * w * density_times_payoff - roundoff;
                let next = ans + y;
                roundoff = (next - ans) - y;
                ans = next;
            }
        }
        // Gaussian tail (Mills bound) times the maximum possible payoff; this is a
        // truncation bound, not an error estimate for the interior quadrature.
        let log_tail =
            std::f64::consts::LN_2 - log_sqrt_tau - 0.5 * end * end - end.ln() + log_bound;
        if log_tail <= (8. * f64::EPSILON * ans.abs()).max(f64::from_bits(1)).ln() {
            break;
        }
        prev = end;
    }
    finite(ans).map(Wide::from_f64)
}
