//! Dated arithmetic average-price and average-strike Heston options with matched geometric controls.
use crate::{DatedForwardStartError, HestonEquityMarket, dated_heston_forward_start::per_unit};
use ql_ad::{ScaledJetCoeff as Wide, sum_products};
use ql_instruments::{DatedEquityIndex, EquityFixings, EquityReturnType, OptionType};
use ql_mc::{
    BridgeOrdering, HestonQeError, HestonQeStep, MonteCarloMoments, PhiloxRng, SobolFamily,
};
mod floating;
mod rqmc;
use ql_models::{ForwardStartIntegration, GeometricHestonAsian};
use ql_time::Date;
use thiserror::Error;

#[derive(Clone, Copy, Debug)]
pub struct ArithmeticAsianMonteCarlo {
    pub steps_per_interval: usize,
    pub pairs: usize,
    pub seed: u64,
    pub use_geometric_control: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArithmeticAsianPrice {
    pub price: f64,
    /// Sampling error over independent antithetic pairs; excludes time discretization.
    pub standard_error: f64,
    /// Fourier quadrature error of the analytic control or single-fixing price.
    pub estimated_integration_error: f64,
    pub evaluations: usize,
    pub pairs: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArithmeticAsianRqmc {
    pub steps_per_interval: usize,
    /// Power-of-two number of net points (not pairs).
    pub points_per_scramble: u32,
    pub scrambles: u32,
    /// Burley group g uses scramble_seed+g; the entire range must be nonzero.
    pub scramble_seed: u32,
    pub direction_seed: u32,
    pub family: SobolFamily,
    /// None uses time-major independent normals; Some bridges each factor
    /// on the actual substep times and returns variance-one innovations.
    pub bridge: Option<BridgeOrdering>,
    pub use_geometric_control: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArithmeticAsianRqmcPrice {
    pub price: f64,
    /// Sampling error across independent scrambled-net means, not net points.
    /// Excludes QE time-discretization bias.
    pub standard_error: f64,
    pub estimated_integration_error: f64,
    pub evaluations: usize,
    pub scrambles: u32,
    pub points_per_scramble: u32,
}

#[derive(Clone, Copy)]
enum Sampling {
    Pairs(ArithmeticAsianMonteCarlo),
    Nets(ArithmeticAsianRqmc),
}

impl Sampling {
    fn settings(self) -> (usize, bool) {
        match self {
            Self::Pairs(s) => (s.steps_per_interval, s.use_geometric_control),
            Self::Nets(s) => (s.steps_per_interval, s.use_geometric_control),
        }
    }
    fn validate(self, intervals: usize) -> Result<()> {
        let count = self
            .settings()
            .0
            .checked_mul(intervals)
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .ok_or(ArithmeticAsianError::Invalid)?;
        match self {
            Self::Pairs(s) if s.pairs < 2 => Err(ArithmeticAsianError::Invalid),
            Self::Nets(s) => s.validate(count),
            _ => Ok(()),
        }
    }
    fn sample(self, times: &[f64], law: &ResidualLaw<'_>) -> Result<(f64, f64, usize)> {
        match self {
            Self::Pairs(s) => {
                let (v, e) = law.sample_pairs(s)?;
                Ok((v, e, s.pairs))
            }
            Self::Nets(s) => {
                let (v, e) = s.sample(times, law)?;
                Ok((v, e, s.scrambles as usize))
            }
        }
    }
}

struct Estimate {
    price: f64,
    standard_error: f64,
    estimated_integration_error: f64,
    evaluations: usize,
    groups: usize,
}

#[derive(Debug, Error)]
pub enum ArithmeticAsianError {
    #[error(transparent)]
    Trade(#[from] DatedForwardStartError),
    #[error(transparent)]
    Path(#[from] HestonQeError),
    #[error("invalid arithmetic Asian contract, clock or sampling budget")]
    Invalid,
    #[error("unrepresentable arithmetic Asian cash or path result")]
    Numerical,
}
type Result<T> = std::result::Result<T, ArithmeticAsianError>;

#[derive(Debug, Clone)]
pub struct DatedArithmeticHestonAsian {
    index: DatedEquityIndex,
    fixings: Vec<Date>,
    exercise: Date,
    payment: Date,
    strike: f64,
    notional: f64,
    side: OptionType,
    floating_strike: bool,
}

impl DatedArithmeticHestonAsian {
    /// Each fixing entry has equal weight; a repeated date is one simulated
    /// level with multiple contractual observations. No principal is returned.
    pub fn new(
        index: DatedEquityIndex,
        fixings: Vec<Date>,
        exercise: Date,
        payment: Date,
        strike: f64,
        notional: f64,
        side: OptionType,
    ) -> Result<Self> {
        if index.return_type() != EquityReturnType::Price
            || fixings.is_empty()
            || fixings.windows(2).any(|p| p[0] > p[1])
            || fixings[fixings.len() - 1] > exercise
            || exercise > payment
            || fixings.iter().any(|d| !index.is_valid_fixing_date(*d))
            || !strike.is_finite()
            || strike < 0.
            || !notional.is_finite()
            || notional <= 0.
        {
            return Err(ArithmeticAsianError::Invalid);
        }
        Ok(Self {
            index,
            fixings,
            exercise,
            payment,
            strike,
            notional,
            side,
            floating_strike: false,
        })
    }

    /// Call pays (S_exercise − multiplier × arithmetic average)⁺ on payment;
    /// put pays the opposite positive part. Exercise itself must be a valid
    /// terminal stock observation even when absent from the averaging schedule.
    pub fn new_average_strike(
        index: DatedEquityIndex,
        fixings: Vec<Date>,
        exercise: Date,
        payment: Date,
        multiplier: f64,
        notional: f64,
        side: OptionType,
    ) -> Result<Self> {
        if !index.is_valid_fixing_date(exercise) {
            return Err(ArithmeticAsianError::Invalid);
        }
        let mut trade = Self::new(
            index, fixings, exercise, payment, multiplier, notional, side,
        )?;
        trade.floating_strike = true;
        Ok(trade)
    }

    /// Average-price uses a remaining geometric average at the residual strike;
    /// average-strike uses the full seasoned geometric strike against the same
    /// simulated terminal price. The control’s continuous-model expectation is
    /// combined with a QE-grid residual, not claimed to remove time-step bias.
    pub fn price(
        &self,
        t: Date,
        m: &HestonEquityMarket<'_>,
        history: &EquityFixings,
        include_payment_today: bool,
        simulation: ArithmeticAsianMonteCarlo,
        integration: ForwardStartIntegration,
    ) -> Result<ArithmeticAsianPrice> {
        let e = self.calculate(
            t,
            m,
            history,
            include_payment_today,
            Sampling::Pairs(simulation),
            integration,
        )?;
        Ok(ArithmeticAsianPrice {
            price: e.price,
            standard_error: e.standard_error,
            estimated_integration_error: e.estimated_integration_error,
            evaluations: e.evaluations,
            pairs: e.groups,
        })
    }

    /// Independent Burley/Owen scrambled nets on the same QE-M payoff and
    /// geometric control as price(). No individual net point is treated as an
    /// independent uncertainty observation.
    pub fn price_rqmc(
        &self,
        t: Date,
        m: &HestonEquityMarket<'_>,
        history: &EquityFixings,
        include_payment_today: bool,
        simulation: ArithmeticAsianRqmc,
        integration: ForwardStartIntegration,
    ) -> Result<ArithmeticAsianRqmcPrice> {
        let e = self.calculate(
            t,
            m,
            history,
            include_payment_today,
            Sampling::Nets(simulation),
            integration,
        )?;
        Ok(ArithmeticAsianRqmcPrice {
            price: e.price,
            standard_error: e.standard_error,
            estimated_integration_error: e.estimated_integration_error,
            evaluations: e.evaluations,
            scrambles: e.groups as u32,
            points_per_scramble: if e.groups == 0 {
                0
            } else {
                simulation.points_per_scramble
            },
        })
    }

    fn calculate(
        &self,
        t: Date,
        m: &HestonEquityMarket<'_>,
        history: &EquityFixings,
        include_payment_today: bool,
        sampling: Sampling,
        integration: ForwardStartIntegration,
    ) -> Result<Estimate> {
        if self.floating_strike {
            return self.calculate_floating(
                t,
                m,
                history,
                include_payment_today,
                sampling,
                integration,
            );
        }
        let (steps, control) = sampling.settings();
        if self.payment < t
            || (self.payment == t && !include_payment_today)
            || (self.strike == 0. && !self.side.is_call())
        {
            return fixed(0.);
        }
        if history.index() != &self.index {
            return Err(ArithmeticAsianError::Invalid);
        }
        let total = self.fixings.len() as f64;
        let known = self.fixings.partition_point(|&d| d <= t);
        let remaining = &self.fixings[known..];
        // Sum the observations against a single strike before division.
        // Individually subtracting K can erase an entire small fixing.
        let share = Wide::from_f64(1.) / total;
        let mut cash = Vec::with_capacity(known + 1);
        for &date in &self.fixings[..known] {
            cash.push((share, [m.observation(t, date, history)?, 1.]));
        }
        cash.push((-share, [self.strike, known as f64]));
        let past = finite(sum_products(&cash))?;
        let fraction = remaining.len() as f64 / total;
        cash[known] = (-share, [self.strike, total]);
        let k_budget = finite(-sum_products(&cash))?;
        if k_budget <= 0. && !self.side.is_call() {
            return fixed(0.);
        }
        let df = if t == self.payment {
            1.
        } else {
            m.funding
                .relative_discount(t, self.payment)
                .map_err(DatedForwardStartError::from)?
        };
        let discounted = |x: f64| (Wide::from_f64(x) * df * self.notional).to_f64();
        let side = if self.side.is_call() { 1. } else { -1. };
        if remaining.is_empty() {
            return fixed(discounted((side * past).max(0.)));
        }
        if !(m.spot.is_finite() && m.spot > 0.) {
            return Err(ArithmeticAsianError::Invalid);
        }
        let dates = grouped(remaining);
        let p = &m.params;
        let absorbing = p.v0 == 0. && (p.kappa == 0. || p.theta == 0.);
        let direct = k_budget <= 0. || absorbing;
        let mut log_forwards = Vec::with_capacity(dates.len());
        let mut net = Sum::default();
        net.add(past);
        for &(date, mult) in &dates {
            let (df, dq, ell) = m.carry(t, date)?;
            let kd = self.strike * df;
            let forward_minus_strike = if ell.abs() < 0.01 {
                m.spot.mul_add(ell.exp_m1(), m.spot - self.strike)
            } else if kd.is_normal() {
                // Preserve a small S0*Q - K*P before dividing by P.
                (m.spot.mul_add(dq, -kd) - self.strike.mul_add(df, -kd)) / df
            } else if ell.abs() < 0.5 {
                m.spot.mul_add(ell.exp_m1(), m.spot - self.strike)
            } else {
                (m.spot.ln() + ell).exp() - self.strike
            };
            if direct {
                net.add(forward_minus_strike * (mult as f64 / total));
            } else {
                let rel = fraction.mul_add(forward_minus_strike, past) / k_budget;
                let normalized = if rel.abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    m.spot.ln() + fraction.ln() - k_budget.ln() + ell
                };
                log_forwards.push((normalized, ell));
            }
        }
        if direct {
            if absorbing && k_budget > 0. {
                // Check the purported deterministic model, not an arbitrary invalid process.
                HestonQeStep::new(p, 1., 0.)?;
            }
            return fixed(discounted((side * finite(net.value())?).max(0.)));
        }
        // The control and path residual share one payment-date discount.
        let scale = Wide::from_f64(self.notional) * k_budget * df;
        let years = |d| m.model_clock.year_fraction(t, d, None, None);
        let times: Vec<_> = dates.iter().map(|&(d, _)| years(d)).collect();
        if times.iter().any(|&v| !v.is_finite() || v <= 0.)
            || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ArithmeticAsianError::Invalid);
        }
        if dates.len() > 1 {
            sampling.validate(dates.len())?;
        }
        let (mut center, mut numerical, mut evaluations) = (Wide::ZERO, 0., 0);
        if control || dates.len() == 1 {
            let mut ts = Vec::with_capacity(remaining.len());
            let mut forwards = Vec::with_capacity(ts.capacity());
            for ((&(_, mult), &time), &(c, _)) in dates.iter().zip(&times).zip(&log_forwards) {
                ts.extend(std::iter::repeat_n(time, mult));
                forwards.extend(std::iter::repeat_n(c, mult));
            }
            let asian = GeometricHestonAsian {
                spot: 1.,
                strike: 1.,
                expiry_time: years(self.exercise),
                payment_time: years(self.payment),
                discount_expiry: 1.,
                discount_payment: 1.,
                observed_count: 0,
                observed_log_sum: 0.,
                fixing_times: &ts,
                fixing_log_carries: &forwards,
            };
            let v = asian
                .price(p, self.side.is_call(), per_unit(integration, scale)?)
                .map_err(DatedForwardStartError::from)?;
            center = scale * v.price;
            numerical = finite((scale * v.estimated_error).to_f64())?;
            evaluations = v.evaluations;
            if dates.len() == 1 {
                return Ok(Estimate {
                    price: finite(center.to_f64())?,
                    standard_error: 0.,
                    estimated_integration_error: numerical,
                    evaluations,
                    groups: 0,
                });
            }
        }
        let mut segments = Vec::with_capacity(dates.len());
        let mut before = 0.;
        let (first_log, first_carry) = log_forwards[0];
        for ((&(_, mult), &time), &(fwd, carry)) in dates.iter().zip(&times).zip(&log_forwards) {
            // Simulate driftless, forward-normalized log spot. Restore the
            // deterministic carry at each observation, not in every substep.
            let relative = if fwd.abs().max(first_log.abs()) < carry.abs().max(first_carry.abs()) {
                fwd - first_log
            } else {
                carry - first_carry
            };
            segments.push((
                HestonQeStep::new(p, (time - before) / steps as f64, 0.)?,
                mult as f64 / remaining.len() as f64,
                relative,
            ));
            before = time;
        }
        let law = ResidualLaw {
            segments: &segments,
            initial_variance: p.v0,
            first_log,
            side,
            steps,
            control,
            floating: None,
        };
        let (mean, stderr, groups) = sampling.sample(&times, &law)?;
        Ok(Estimate {
            price: finite((center + scale * mean).to_f64())?,
            standard_error: finite((scale * stderr).to_f64())?,
            estimated_integration_error: numerical,
            evaluations,
            groups,
        })
    }
}

fn grouped(remaining: &[Date]) -> Vec<(Date, usize)> {
    let mut dates = Vec::<(Date, usize)>::new();
    for &date in remaining {
        if let Some((prev, mult)) = dates.last_mut()
            && *prev == date
        {
            *mult += 1;
        } else {
            dates.push((date, 1));
        }
    }
    dates
}

struct ResidualLaw<'a> {
    segments: &'a [(HestonQeStep, f64, f64)],
    initial_variance: f64,
    first_log: f64,
    side: f64,
    steps: usize,
    control: bool,
    floating: Option<floating::FloatingCash>,
}

// Accumulate pair moments in normalized payoff units. Squaring a scaled
// notional here could erase or overflow a perfectly representable standard error.
impl ResidualLaw<'_> {
    fn sample_pairs(&self, settings: ArithmeticAsianMonteCarlo) -> Result<(f64, f64)> {
        let mut observations = vec![[0.; 2]; self.segments.len()];
        let rng = PhiloxRng::new(settings.seed);
        let mut stats = MonteCarloMoments::default();
        for p in 0..settings.pairs {
            let value = self.path(&mut observations, [1., -1.], |j| {
                let z = rng.normal4(p as u64, j as u32);
                [z[0], z[1]]
            })?;
            stats
                .push_pair(value[0], value[1])
                .map_err(|_| ArithmeticAsianError::Numerical)?;
        }
        stats
            .estimate()
            .map_err(|_| ArithmeticAsianError::Numerical)
    }
    fn path<const P: usize>(
        &self,
        observations: &mut [[f64; P]],
        signs: [f64; P],
        mut normals: impl FnMut(usize) -> [f64; 2],
    ) -> Result<[f64; P]> {
        let (mut v, mut log_price, mut first) =
            ([self.initial_variance; P], [Sum::default(); P], [0.; P]);
        let mut ctr = 0;
        for (h, &(step, _, relative)) in self.segments.iter().enumerate() {
            for _ in 0..self.steps {
                let z = normals(ctr);
                ctr += 1;
                for (i, s) in signs.into_iter().enumerate() {
                    let (r, next) = step.advance(v[i], s * z[0], s * z[1])?;
                    v[i] = next;
                    log_price[i].add(r);
                }
            }
            for i in 0..P {
                if self.floating.is_some() {
                    // Keep separate log increments: the terminal ratio of two
                    // late fixings must not lose their tiny last shock.
                    observations[h][i] = log_price[i].value();
                    log_price[i] = Sum::default();
                    continue;
                }
                if h == 0 {
                    first[i] = log_price[i].value();
                    log_price[i] = Sum::default();
                }
                observations[h][i] = log_price[i].value() + relative;
            }
        }
        let mut payouts = [0.; P];
        for i in 0..P {
            if let Some(f) = &self.floating {
                payouts[i] = f.cash(self, observations, i)?;
                continue;
            }
            let mut mu = Sum::default();
            for (&(_, w, _), x) in self.segments.iter().zip(observations.iter()) {
                mu.add(x[i] * w);
            }
            let mu = mu.value();
            let mut log_g = Sum::default();
            log_g.add(self.first_log);
            log_g.add(first[i]);
            log_g.add(mu);
            let log_g = log_g.value();
            let g = log_g.exp_m1();
            let mut dispersion = Sum::default();
            for (&(_, w, _), x) in self.segments.iter().zip(observations.iter()) {
                dispersion.add(expm1_minus_x(x[i] - mu) * w);
            }
            // A−G = G × mean(exp(d)−1−d), d=log(S_i)−mean(log S).
            // Work in this nonnegative gap, not the difference of two ITM premiums.
            let gap = finite(log_g.exp() * dispersion.value())?;
            let ar = finite(g + gap)?;
            let cash = if !self.control {
                (self.side * ar).max(0.)
            } else if self.side > 0.0 {
                if g >= 0. { gap } else { ar.max(0.) }
            } else {
                -(-g).max(0.).min(gap)
            };
            payouts[i] = finite(cash)?;
        }

        Ok(payouts)
    }
}

#[derive(Clone, Copy, Default)]
struct Sum {
    main: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, v: f64) {
        let s = self.main + v;
        self.correction += if self.main.abs() >= v.abs() {
            (self.main - s) + v
        } else {
            (v - s) + self.main
        };
        self.main = s;
    }
    fn value(self) -> f64 {
        self.main + self.correction
    }
}
fn expm1_minus_x(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        x * x * (0.5 + x * (1. / 6. + x * (1. / 24. + x / 120.)))
    } else {
        x.exp_m1() - x
    }
}
fn finite(x: f64) -> Result<f64> {
    x.is_finite()
        .then_some(x)
        .ok_or(ArithmeticAsianError::Numerical)
}
fn fixed(x: f64) -> Result<Estimate> {
    Ok(Estimate {
        price: finite(x)?,
        standard_error: 0.,
        estimated_integration_error: 0.,
        evaluations: 0,
        groups: 0,
    })
}
