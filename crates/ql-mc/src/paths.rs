use core::simd::Simd;
use core::simd::num::SimdFloat;
use ql_ad::{Real, ScaledJetCoeff, SimdReal};
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

/// Apply a log return to a positive spot, including when the growth factor
/// alone would overflow or underflow before multiplication.
pub fn spot_from_log_return<T: Real>(spot: T, log_return: T) -> T {
    if log_return.val().abs() <= 700. {
        return spot * log_return.exp();
    }
    let level = ScaledJetCoeff::from_log_product(spot.val(), log_return.val()).to_f64();
    lift_terminal_spot(spot, log_return, level)
}

// Differentiate S = S₀ exp(X) at the recorded level. Re-exponentiating the
// cumulative return when replaying a stopped path can move a strike contact.
pub(crate) fn lift_terminal_spot<T: Real>(spot: T, log_return: T, level: f64) -> T {
    let (s, growth) = if level.is_normal() {
        let s = ScaledJetCoeff::from_f64(level);
        (s, s / spot.val())
    } else {
        let growth = ScaledJetCoeff::from_log_product(1., log_return.val());
        (growth * spot.val(), growth)
    };
    if T::derivative_order() > 2 && level.is_finite() {
        // (S + ΔS) exp(ΔX) around the recorded path. Keep each coefficient
        // scaled until it meets its seeds, even if exp(X) overflows.
        let dx = log_return - log_return.val();
        let ds = spot - spot.val();
        let mut terms = Vec::with_capacity(2 * T::derivative_order());
        let mut inv_factorial = ScaledJetCoeff::from_f64(1.);
        for n in 1..=T::derivative_order() {
            let mut mixed = vec![dx; n];
            mixed[0] = ds;
            terms.push((growth * inv_factorial, mixed));
            inv_factorial = inv_factorial / n as f64;
            terms.push((s * inv_factorial, vec![dx; n]));
        }
        return T::from_f64(level) + T::sum_product_terms(&terms);
    }
    T::lift_jet2_fn(
        &[spot, log_return],
        level,
        |i| if i == 0 { growth } else { s },
        |i, j| match i + j {
            0 => ScaledJetCoeff::ZERO,
            1 => growth,
            _ => s,
        },
    )
}

// Subdivide each mandatory interval without rounding away short maturities,
// distinct observation times or the endpoint of the last interval.
pub(crate) fn simulation_time_grid(
    expiry: f64,
    times: impl Iterator<Item = f64>,
    steps: usize,
    max_steps: usize,
) -> Result<Vec<f64>, &'static str> {
    let max_dt = expiry / steps as f64;
    if !max_dt.is_finite() || max_dt <= 0. || steps > max_steps {
        return Err("unrepresentable simulation grid");
    }
    let mut knots = Vec::new();
    for t in times {
        if !t.is_finite() {
            return Err("non-finite mandatory time");
        }
        if t > 0. && t < expiry {
            knots.push(t);
        }
    }
    knots.push(expiry);
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    let capacity = steps
        .checked_add(knots.len())
        .ok_or("step grid capacity overflow")?;
    let mut grid = Vec::new();
    grid.try_reserve_exact(capacity)
        .map_err(|_| "step grid capacity overflow")?;
    grid.push(0.);
    for knot in knots {
        let prev = *grid.last().unwrap();
        let span = knot - prev;
        let n = ((span / max_dt) - 1e-11).ceil().max(1.) as usize;
        if n > max_steps - (grid.len() - 1) {
            return Err("too many simulation steps");
        }
        let dt = span / n as f64;
        for j in 1..n {
            let t = prev + j as f64 * dt;
            if t <= *grid.last().unwrap() || t >= knot {
                return Err("unrepresentable simulation step");
            }
            grid.push(t);
        }
        grid.push(knot);
    }
    Ok(grid)
}

// Legacy Heston and AMC errors use population dispersion per observation.
pub(crate) fn population_estimate(values: impl ExactSizeIterator<Item = f64>) -> (f64, f64) {
    let n = values.len() as f64;
    let (price, sample_se) = crate::rng::sample_estimate(values);
    (price, sample_se * ((n - 1.) / n).sqrt())
}

// HHW and SLV report zero error for a single independent antithetic pair.
pub(crate) fn pair_estimate(
    pairs: &crate::MonteCarloMoments,
) -> Result<(f64, f64), crate::SampleError> {
    if pairs.count() == 1 {
        Ok((pairs.sample_mean()?, 0.))
    } else {
        pairs.estimate()
    }
}

// Retain the supplied reduction until a nonnegative cash amount or
// derivative lane would overflow, then halve both sum and denominator.
pub(crate) struct PayoffSum<T: Real> {
    total: T,
    scale: f64,
}

impl<T: Real> PayoffSum<T> {
    pub(crate) fn new() -> Self {
        Self {
            total: T::zero(),
            scale: 1.,
        }
    }

    pub(crate) fn add(&mut self, value: T) {
        let term = if self.scale == 1. {
            value
        } else {
            value * self.scale
        };
        if self.total.val() < f64::MAX - term.val() {
            let next = self.total + term;
            if next.all_lanes_finite() {
                self.total = next;
                return;
            }
        }
        self.total = self.total * 0.5 + term * 0.5;
        self.scale *= 0.5;
    }

    pub(crate) fn finish(self, normalize: impl FnOnce(T) -> T) -> T {
        let value = normalize(self.total);
        if self.scale == 1. {
            value
        } else {
            value / self.scale
        }
    }
}

pub(crate) fn intrinsic<T: Real>(s: T, strike: T, is_call: bool) -> T {
    (if is_call { s - strike } else { strike - s }).max_val(T::zero())
}

// A small log return may select the exercise branch without moving the
// rounded spot. Keep its change separate from the initial intrinsic.
fn near_strike(spot: f64, strike: f64) -> bool {
    (spot - strike).abs() <= 1e-8 * spot
}

pub(crate) fn small_gbm_moves(drift: f64, width: f64, n: usize) -> bool {
    let n = n as f64;
    drift.abs() * n <= 1e-8 && width.abs() * n.sqrt() <= 1e-8
}

// For tiny returns carry S_t − S_0, so that a nonzero increment can select
// the exercise branch even if adding it back to S_0 rounds away the move.
pub(crate) fn gbm_origin<T: Real>(spot: T, strike: T, drift: f64, width: f64, n: usize) -> T {
    if near_strike(spot.val(), strike.val()) && small_gbm_moves(drift, width, n) {
        spot
    } else {
        T::zero()
    }
}

pub(crate) fn gbm_step<T: Real>(level: T, change: T, origin: T) -> T {
    if origin.val() == 0. {
        spot_from_log_return(level, change)
    } else {
        level + (level + origin) * change.exp_m1()
    }
}

pub(crate) fn replay_gbm<T: Real>(spot: T, change: T, level: f64, origin: T) -> T {
    if origin.val() == 0. {
        lift_terminal_spot(spot, change, level)
    } else {
        let displacement = spot * change.exp_m1();
        T::from_f64(level) + (displacement - displacement.val())
    }
}

fn log_payoff<T: Real>(spot: T, change: T, strike: T, is_call: bool) -> T {
    if change.val().abs() <= 1e-8 && near_strike(spot.val(), strike.val()) {
        intrinsic(spot * change.exp_m1(), strike - spot, is_call)
    } else {
        intrinsic(spot_from_log_return(spot, change), strike, is_call)
    }
}

fn paired_payoff(pos: f64, neg: f64, strike: f64, is_call: bool) -> f64 {
    intrinsic(pos, strike, is_call).midpoint(intrinsic(neg, strike, is_call))
}

pub(crate) fn gbm_drift<T: Real>(rate: T, div: T, vol: T, dt: T) -> T {
    let half_var = 0.5 * vol.val() * vol.val();
    let drift = (rate.val() - div.val() - half_var) * dt.val();
    if drift.is_finite() && (half_var.is_normal() || vol.val() == 0.) {
        return (rate - div - vol * 0.5 * vol) * dt;
    }
    // The integrated drift can be finite when the annual variance or
    // difference of rates exceeds the range of a single scalar.
    let one = ScaledJetCoeff::from_f64(1.);
    T::sum_product_terms(&[
        (one, &[rate, dt][..]),
        (-one, &[div, dt][..]),
        (-one * 0.5, &[vol, vol, dt][..]),
    ])
}

pub(crate) fn grid_discount<T: Real>(rate: T, dt: T, step: usize) -> T {
    let j = step as f64;
    if (rate.val() * j).is_finite() {
        (-rate * j * dt).exp()
    } else {
        (-rate * dt * j).exp()
    }
}

// For an extreme carry or discount, simulate the discounted asset and
// compare to the discounted strike. Ordinary paths settle after pairing.
pub(crate) fn discount_before_payoff(
    spot: f64,
    strike: f64,
    rate: f64,
    div: f64,
    expiry: f64,
) -> bool {
    let rt = rate * expiry;
    rt > 700.
        || (rt < -700. && strike.ln() - rt < 700.)
        || (rt > 0. && rate != div && spot.ln() + (rate - div) * expiry > 700.)
}

fn settlement(spot: f64, strike: f64, rate: f64, div: f64, expiry: f64) -> (f64, f64, f64) {
    let rt = rate * expiry;
    if discount_before_payoff(spot, strike, rate, div, expiry) {
        (0., spot_from_log_return(strike, -rt), 1.)
    } else {
        (rate, strike, (-rt).exp())
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GbmSoaSimulator {
    pub spot: f64,
    pub vol: f64,
    pub rate: f64,
    pub div: f64,
    pub expiry: f64,
    pub n_paths: usize,
    pub n_steps: usize,
    pub seed: u64,
}

impl GbmSoaSimulator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spot: f64,
        vol: f64,
        rate: f64,
        div: f64,
        expiry: f64,
        n_paths: usize,
        n_steps: usize,
        seed: u64,
    ) -> Self {
        Self {
            spot,
            vol,
            rate,
            div,
            expiry,
            n_paths,
            n_steps,
            seed,
        }
    }

    // Uniform dates can coincide when T / n rounds in the subnormal range.
    // Evolve the same draws over a unit horizon with integrated parameters.
    fn rescaled_for_grid(&self) -> Option<Self> {
        (self.n_steps > 1 && self.expiry / (self.n_steps as f64) < f64::MIN_POSITIVE).then(|| {
            Self {
                vol: self.vol * self.expiry.sqrt(),
                rate: self.rate * self.expiry,
                div: self.div * self.expiry,
                expiry: 1.,
                ..*self
            }
        })
    }

    pub fn price_european(&self, strike: f64, is_call: bool) -> (f64, f64) {
        if self.expiry <= 0.0 {
            return (intrinsic(self.spot, strike, is_call), 0.0);
        }
        if let Some(unit) = self.rescaled_for_grid() {
            return unit.price_european(strike, is_call);
        }
        let rng = crate::PhiloxRng::new(self.seed);
        let steps = self.n_steps.max(1);
        let dt = self.expiry / steps as f64;
        let (rate, strike, df) = settlement(self.spot, strike, self.rate, self.div, self.expiry);
        let drift = Simd::<f64, 8>::splat(gbm_drift(rate, self.div, self.vol, dt));
        let vol_sqrt_dt = Simd::<f64, 8>::splat(self.vol * dt.sqrt());
        let k_vec = Simd::<f64, 8>::splat(strike);
        let zero = Simd::<f64, 8>::splat(0.0);

        let n_batches = self.n_paths.div_ceil(16);
        let close = near_strike(self.spot, strike);
        let payoff = |log_return: Simd<f64, 8>| {
            if close && log_return.abs().reduce_min() <= 1e-8 {
                return log_return
                    .to_array()
                    .map(|x| log_payoff(self.spot, x, strike, is_call));
            }
            let growth = SimdReal::exp(log_return);
            let mut spots = Simd::splat(self.spot) * growth;
            if !growth.is_normal().all() {
                for lane in 0..8 {
                    if !growth[lane].is_normal() {
                        spots[lane] = spot_from_log_return(self.spot, log_return[lane]);
                    }
                }
            }
            let signed = if is_call {
                spots - k_vec
            } else {
                k_vec - spots
            };
            signed.simd_max(zero).to_array()
        };
        let mut sum = 0.0;
        let mut pairs = crate::MonteCarloMoments::default();
        let mut singles = [0.0; 8];
        let mut n_singles = 0;
        for b in 0..n_batches {
            let mut log_pos = zero;
            let mut log_neg = zero;
            let base_path = (b as u64) * 2;
            for j in 0..steps {
                let z = rng.normal_simd8(base_path, j as u32);
                log_pos += drift + vol_sqrt_dt * z;
                log_neg += drift - vol_sqrt_dt * z;
            }
            let pos = payoff(log_pos);
            let neg = payoff(log_neg);
            // The first eight slots are positive draws. The next eight
            // supply their partners in the same lane order.
            let valid = (self.n_paths - b * 16).min(16);
            let paired = valid.saturating_sub(8);
            for lane in 0..paired {
                let pair = pos[lane].midpoint(neg[lane]) * df;
                if pairs
                    .push_discounted_pair(pos[lane], neg[lane], df)
                    .is_err()
                {
                    return (f64::NAN, f64::NAN);
                }
                sum += pair;
            }
            for &pay in &pos[paired..valid.min(8)] {
                singles[n_singles] = pay * df;
                n_singles += 1;
            }
        }
        if self.n_paths == 0 {
            return (0.0, 0.0);
        }
        let n = self.n_paths as f64;
        let k = pairs.count() as f64;
        let (pair_mean, pair_se) = if pairs.count() < 2 {
            (sum, 0.0)
        } else {
            pairs.estimate().unwrap_or((f64::NAN, f64::NAN))
        };
        let singles = &singles[..n_singles];
        // Keep the path-order price, but center the error on a stable mean.
        let mut center = pair_mean;
        for (i, &x) in singles.iter().enumerate() {
            center += (x - center) / (2.0 * k + (i + 1) as f64);
        }
        let total = 2.0 * sum + singles.iter().sum::<f64>();
        let mean = if total.is_finite() { total / n } else { center };
        // Population dispersion of independent pair sums and singleton draws.
        // Sum squared deviations of k pair means = k (k - 1) pair_se².
        let factor = 2.0 * k.sqrt() / n;
        let mut se =
            (pair_se * (factor * (k - 1.0).max(0.0).sqrt())).hypot((pair_mean - center) * factor);
        for &x in singles {
            se = se.hypot((x - center) / n);
        }
        (mean, se)
    }

    pub fn analytical(&self, strike: f64, is_call: bool) -> f64 {
        black_scholes_price(
            self.spot,
            strike,
            self.vol,
            self.expiry,
            self.rate,
            self.div,
            is_call,
        )
    }

    /// One Sobol point per requested path, with an antithetic partner.
    pub fn price_european_qmc(&self, strike: f64, is_call: bool) -> f64 {
        if self.expiry <= 0.0 {
            return intrinsic(self.spot, strike, is_call);
        }
        if let Some(unit) = self.rescaled_for_grid() {
            return unit.price_european_qmc(strike, is_call);
        }
        let steps = self.n_steps.max(1);
        let mut sob = crate::SobolGenerator::new(steps);
        let times = (1..=steps)
            .map(|i| {
                let numerator = self.expiry * i as f64;
                if numerator.is_finite() {
                    numerator / steps as f64
                } else {
                    self.expiry * (i as f64 / steps as f64)
                }
            })
            .collect::<Vec<_>>();
        let bridge = crate::BrownianBridge::new(times);
        let mut scratch = vec![0.; steps];
        let mut z = vec![0.0; steps];
        let mut dw = vec![0.0; steps];
        let dt = self.expiry / steps as f64;
        let (rate, strike, df) = settlement(self.spot, strike, self.rate, self.div, self.expiry);
        let drift = gbm_drift(rate, self.div, self.vol, dt);
        let (mean, _) = crate::rng::sample_estimate((0..self.n_paths.max(1)).map(|_| {
            sob.next_normal_point(&mut z);
            bridge
                .transform_with_scratch(&z, &mut dw, &mut scratch)
                .expect("finite bridge increments");
            let mut log_pos = 0.;
            let mut log_neg = 0.;
            for &w in &dw {
                log_pos += drift + self.vol * w;
                log_neg += drift - self.vol * w;
            }
            log_payoff(self.spot, log_pos, strike, is_call)
                .midpoint(log_payoff(self.spot, log_neg, strike, is_call))
        }));
        mean * df
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AsianArithmeticRqmcSpec<'a> {
    pub spot: f64,
    pub strike: f64,
    pub rate: f64,
    pub div: f64,
    pub vol: f64,
    pub fixing_times: &'a [f64],
    pub expiry: f64,
    pub is_call: bool,
    pub points_per_scramble: u32,
    pub scrambles: u32,
    pub seed: u32,
}

/// Randomized Owen-scrambled Sobol Asian arithmetic-average pricer using the
/// same Brownian bridge construction as the QMC simulator.
#[allow(clippy::too_many_arguments)]
pub fn price_asian_arithmetic_rqmc(
    spot: f64,
    strike: f64,
    rate: f64,
    div: f64,
    vol: f64,
    fixing_times: &[f64],
    expiry: f64,
    is_call: bool,
    points_per_scramble: u32,
    scrambles: u32,
    seed: u32,
) -> (f64, f64) {
    let spec = AsianArithmeticRqmcSpec {
        spot,
        strike,
        rate,
        div,
        vol,
        fixing_times,
        expiry,
        is_call,
        points_per_scramble,
        scrambles: if scrambles == 1 { 2 } else { scrambles },
        seed,
    };
    try_price_asian_arithmetic_rqmc(&spec).expect("valid RQMC Asian inputs")
}

pub fn try_price_asian_arithmetic_rqmc(
    spec: &AsianArithmeticRqmcSpec<'_>,
) -> Result<(f64, f64), String> {
    let AsianArithmeticRqmcSpec {
        spot,
        strike,
        rate,
        div,
        vol,
        fixing_times,
        expiry,
        is_call,
        points_per_scramble,
        scrambles,
        seed,
    } = *spec;
    if !spot.is_finite()
        || spot <= 0.0
        || !strike.is_finite()
        || strike < 0.0
        || !rate.is_finite()
        || !div.is_finite()
        || !vol.is_finite()
        || vol < 0.0
        || !expiry.is_finite()
        || expiry <= 0.0
    {
        return Err("RQMC Asian parameters must be finite with positive spot/expiry".into());
    }
    if fixing_times.is_empty() || fixing_times.len() > crate::MAX_SOBOL_DIMENSION {
        return Err("fixing count outside the supported Sobol dimension".into());
    }
    if !fixing_times
        .iter()
        .all(|t| t.is_finite() && *t > 0.0 && *t <= expiry)
        || !fixing_times.windows(2).all(|w| w[1] > w[0])
    {
        return Err(
            "fixing times must be finite, positive, strictly increasing, and <= expiry".into(),
        );
    }
    if points_per_scramble == 0 || scrambles < 2 {
        return Err("RQMC error estimation requires points and at least two scrambles".into());
    }
    // Averaging identical fixings can otherwise move an exact strike contact.
    if vol == 0. && rate == div {
        let value = spot_from_log_return(intrinsic(spot, strike, is_call), -rate * expiry);
        return value
            .is_finite()
            .then_some((value, 0.))
            .ok_or_else(|| "unrepresentable RQMC estimate".into());
    }
    let (carry, strike, df) = settlement(spot, strike, rate, div, expiry);
    let mut drifts = vec![0.; fixing_times.len()];
    let mut prev = 0.0;
    for i in 0..fixing_times.len() {
        let dt = fixing_times[i] - prev;
        drifts[i] = gbm_drift(carry, div, vol, dt);
        prev = fixing_times[i];
    }
    let n_fix = fixing_times.len() as f64;
    if !df.is_finite() || df <= 0. || !drifts.iter().all(|v| v.is_finite()) {
        return Err("nonfinite discount or GBM drift".into());
    }
    let bridge = crate::BrownianBridge::new(fixing_times.to_vec());
    let last = fixing_times[fixing_times.len() - 1];
    let center = carry == rate
        && near_strike(spot, strike)
        && (rate - div).abs() * last + vol * last.sqrt() <= 1e-8;
    let mut increments = vec![0.; fixing_times.len()];
    let mut scratch = vec![0.; fixing_times.len()];
    let estimate = crate::rqmc_estimate_with_stderr(
        fixing_times.len(),
        points_per_scramble,
        scrambles,
        seed,
        |normals| {
            if bridge
                .transform_with_scratch(normals, &mut increments, &mut scratch)
                .is_err()
            {
                return f64::NAN;
            }
            let mut log_pos = 0.;
            let mut log_neg = 0.;
            if center {
                let mut pos = crate::sample_moments::OrderedSum::default();
                let mut neg = crate::sample_moments::OrderedSum::default();
                for i in 0..fixing_times.len() {
                    log_pos += drifts[i] + vol * increments[i];
                    log_neg += drifts[i] - vol * increments[i];
                    pos.add(spot * log_pos.exp_m1());
                    neg.add(spot * log_neg.exp_m1());
                }
                return paired_payoff(
                    pos.value() / n_fix,
                    neg.value() / n_fix,
                    strike - spot,
                    is_call,
                ) * df;
            }
            let mut sum_pos = PayoffSum::new();
            let mut sum_neg = PayoffSum::new();
            for i in 0..fixing_times.len() {
                log_pos += drifts[i] + vol * increments[i];
                log_neg += drifts[i] - vol * increments[i];
                // The discounted process carries only dividends. Each fixing
                // still needs its own discount from observation to payment.
                let lag = if carry == rate {
                    0.
                } else {
                    rate * (expiry - fixing_times[i])
                };
                sum_pos.add(spot_from_log_return(spot, log_pos - lag));
                sum_neg.add(spot_from_log_return(spot, log_neg - lag));
            }
            let avg_pos = sum_pos.finish(|x| x / n_fix);
            let avg_neg = sum_neg.finish(|x| x / n_fix);
            if !avg_pos.is_finite() || !avg_neg.is_finite() {
                return f64::NAN;
            }
            paired_payoff(avg_pos, avg_neg, strike, is_call) * df
        },
    );
    if !estimate.0.is_finite() || !estimate.1.is_finite() {
        return Err("unrepresentable RQMC estimate".into());
    }
    Ok(estimate)
}

mod heston_qe;
pub use heston_qe::{HestonQeError, HestonQeStep};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonQeSimulator {
    pub params: HestonParams<f64>,
    pub spot: f64,
    pub rate: f64,
    pub div: f64,
    pub expiry: f64,
    pub n_paths: usize,
    pub n_steps: usize,
    pub seed: u64,
}

impl HestonQeSimulator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: HestonParams<f64>,
        spot: f64,
        rate: f64,
        div: f64,
        expiry: f64,
        n_paths: usize,
        n_steps: usize,
        seed: u64,
    ) -> Self {
        Self {
            params,
            spot,
            rate,
            div,
            expiry,
            n_paths,
            n_steps,
            seed,
        }
    }

    /// Each sample is an antithetic pair. An invalid QE transition, including
    /// a missing exponential moment, returns `(NaN, NaN)`.
    pub fn price_european(&self, strike: f64, is_call: bool) -> (f64, f64) {
        if self.expiry <= 0.0 {
            return (intrinsic(self.spot, strike, is_call), 0.0);
        }
        let rng = crate::PhiloxRng::new(self.seed);
        let steps = self.n_steps.max(1);
        let dt = self.expiry / steps as f64;
        let (rate, strike, df) = settlement(self.spot, strike, self.rate, self.div, self.expiry);
        let Ok(step) = HestonQeStep::new(&self.params, dt, (rate - self.div) * dt) else {
            return (f64::NAN, f64::NAN);
        };
        population_estimate((0..self.n_paths.max(1)).map(|p| {
            let mut log_pos = 0.;
            let mut v_pos = self.params.v0;
            let mut log_neg = 0.;
            let mut v_neg = v_pos;
            for j in 0..steps {
                let z = rng.normal4(p as u64, j as u32);
                let Ok((pos, v_next_pos)) = step.advance(v_pos, z[0], z[1]) else {
                    return f64::NAN;
                };
                let Ok((neg, v_next_neg)) = step.advance(v_neg, -z[0], -z[1]) else {
                    return f64::NAN;
                };
                log_pos += pos;
                log_neg += neg;
                v_pos = v_next_pos;
                v_neg = v_next_neg;
            }
            log_payoff(self.spot, log_pos, strike, is_call)
                .midpoint(log_payoff(self.spot, log_neg, strike, is_call))
                * df
        }))
    }
}

pub(crate) fn cash_unit(value: f64) -> f64 {
    f64::from_bits(value.abs().to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

/// Return the call price, delta, vega, rho and peak live tape length.
#[allow(clippy::too_many_arguments)]
pub fn mc_gbm_pathwise_tape(
    spot: f64,
    vol: f64,
    rate: f64,
    div: f64,
    strike: f64,
    expiry: f64,
    n_paths: usize,
    seed: u64,
) -> (f64, f64, f64, f64, usize) {
    // Choose a binary cash unit near the geometric midpoint of initial and
    // median terminal spot. Both ends of a long carry must remain representable.
    let (carry, strike, df) = settlement(spot, strike, rate, div, expiry);
    let discounted = carry != rate;
    let drift = gbm_drift(carry, div, vol, expiry);
    let midpoint = spot_from_log_return(spot, 0.5 * drift);
    let mut unit = cash_unit(midpoint.abs().max(strike.abs()));
    if !(spot / unit).is_normal() {
        // A large discounted strike can shift a tiny initial spot below
        // the smallest float. The geometric midpoint keeps both in range.
        let mid_unit = cash_unit(midpoint);
        unit = if (spot / mid_unit).is_normal() && (strike / mid_unit).is_finite() {
            mid_unit
        } else {
            cash_unit(spot.abs().max(strike.abs()))
        };
    }
    let guard = ql_ad::TapeScope::guard();
    let (s, v, r, k, drift, df) = ql_ad::TapeScope::with_active(|t| {
        let s = t.input(spot / unit);
        let v = t.input(vol);
        let r = t.input(rate);
        let k = if discounted {
            t.input(strike / unit)
        } else {
            ql_ad::TapeVar::from_f64(strike / unit)
        };
        let tenor = if discounted { 0. } else { expiry };
        let drift = t.record_binary(r, v, drift, tenor, -vol * expiry);
        let df = t.record_unary(r, df, -tenor * df);
        (s, v, r, k, drift, df)
    });
    let vol_sqrt_t = v * expiry.sqrt();
    ql_ad::TapeScope::set_mark();
    let mark = ql_ad::TapeScope::with_active(|tape| tape.mark());
    let mut peak = mark;
    let mut mark_adj = vec![0.0; mark];
    let mut price = 0.0;
    let mut adj_scratch: Vec<f64> = Vec::new();
    let rng = crate::PhiloxRng::new(seed);
    for p in 0..n_paths {
        let z = rng.normal4(p as u64, 0)[0];
        let shock = vol_sqrt_t * z;
        let pay_pos = log_payoff(s, drift + shock, k, true);
        let pay_neg = log_payoff(s, drift - shock, k, true);
        let pay = (pay_pos + pay_neg) * 0.5 * df;
        price += pay.val;
        ql_ad::TapeScope::with_active(|tape| {
            peak = peak.max(tape.len());
            adj_scratch.resize(tape.len(), 0.0);
            adj_scratch.fill(0.0);
            adj_scratch[pay.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj_scratch);
            for i in 0..mark {
                mark_adj[i] += adj_scratch[i];
            }
            tape.rewind_to_mark();
        });
    }
    ql_ad::TapeScope::with_active(|tape| tape.propagate_mark_to_start(&mut mark_adj));
    let _ = guard.stop();
    let n = n_paths.max(1) as f64;
    (
        price / n * unit,
        mark_adj.get(s.idx as usize).copied().unwrap_or(0.0) / n,
        mark_adj.get(v.idx as usize).copied().unwrap_or(0.0) / n * unit,
        if discounted {
            // The rate enters only through K exp(-rT) in settlement units.
            -(mark_adj[k.idx as usize] / n) * strike * expiry
        } else {
            mark_adj[r.idx as usize] / n * unit
        },
        peak,
    )
}
