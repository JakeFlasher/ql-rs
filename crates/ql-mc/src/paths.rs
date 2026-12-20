use core::simd::Simd;
use core::simd::num::SimdFloat;
use ql_ad::{Real, SimdReal};
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

// Legacy Heston and AMC errors use population dispersion per observation.
pub(crate) fn population_estimate(values: impl ExactSizeIterator<Item = f64>) -> (f64, f64) {
    let n = values.len() as f64;
    let (price, sample_se) = crate::rng::sample_estimate(values);
    (price, sample_se * ((n - 1.) / n).sqrt())
}

// Keep the path-order total in its original units until a nonnegative cash
// addition would overflow. Multiplying both sum and denominator by the same
// power of two preserves the price and its derivatives.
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
        if self.total.val() >= f64::MAX - term.val() {
            self.total = self.total * 0.5 + term * 0.5;
            self.scale *= 0.5;
        } else {
            self.total += term;
        }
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

fn paired_payoff(pos: f64, neg: f64, strike: f64, is_call: bool) -> f64 {
    intrinsic(pos, strike, is_call).midpoint(intrinsic(neg, strike, is_call))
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

    pub fn price_european(&self, strike: f64, is_call: bool) -> (f64, f64) {
        if self.expiry <= 0.0 {
            return (intrinsic(self.spot, strike, is_call), 0.0);
        }
        let rng = crate::PhiloxRng::new(self.seed);
        let steps = self.n_steps.max(1);
        let dt = self.expiry / steps as f64;
        let drift = Simd::<f64, 8>::splat((self.rate - self.div - 0.5 * self.vol * self.vol) * dt);
        let vol_sqrt_dt = Simd::<f64, 8>::splat(self.vol * dt.sqrt());
        let k_vec = Simd::<f64, 8>::splat(strike);
        let zero = Simd::<f64, 8>::splat(0.0);
        let df = (-self.rate * self.expiry).exp();

        let n_batches = self.n_paths.div_ceil(16);
        let log_spot = Simd::<f64, 8>::splat(self.spot.ln());
        let mut sum = 0.0;
        let mut pairs = crate::MonteCarloMoments::default();
        let mut singles = [0.0; 8];
        let mut n_singles = 0;
        for b in 0..n_batches {
            let mut log_s_pos = log_spot;
            let mut log_s_neg = log_s_pos;
            let base_path = (b as u64) * 2;
            for j in 0..steps {
                let z = rng.normal_simd8(base_path, j as u32);
                log_s_pos += drift + vol_sqrt_dt * z;
                log_s_neg += drift - vol_sqrt_dt * z;
            }
            let s_pos = SimdReal::exp(log_s_pos);
            let s_neg = SimdReal::exp(log_s_neg);
            let pay_pos = if is_call {
                (s_pos - k_vec).simd_max(zero)
            } else {
                (k_vec - s_pos).simd_max(zero)
            };
            let pay_neg = if is_call {
                (s_neg - k_vec).simd_max(zero)
            } else {
                (k_vec - s_neg).simd_max(zero)
            };
            let pos = pay_pos.to_array();
            let neg = pay_neg.to_array();
            // The first eight slots are positive draws. The next eight
            // supply their partners in the same lane order.
            let valid = (self.n_paths - b * 16).min(16);
            let paired = valid.saturating_sub(8);
            for lane in 0..paired {
                let pair = pos[lane].midpoint(neg[lane]) * df;
                if pairs.push(pair).is_err() {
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
        let steps = self.n_steps.max(1);
        let mut sob = crate::SobolGenerator::new(steps);
        let times = (1..=steps)
            .map(|i| self.expiry * i as f64 / steps as f64)
            .collect::<Vec<_>>();
        let bridge = crate::BrownianBridge::new(times);
        let mut scratch = vec![0.; steps];
        let mut z = vec![0.0; steps];
        let mut dw = vec![0.0; steps];
        let dt = self.expiry / steps as f64;
        let drift = (self.rate - self.div - 0.5 * self.vol * self.vol) * dt;
        let log_spot = self.spot.ln();
        let (mean, _) = crate::rng::sample_estimate((0..self.n_paths.max(1)).map(|_| {
            sob.next_normal_point(&mut z);
            bridge
                .transform_with_scratch(&z, &mut dw, &mut scratch)
                .expect("finite bridge increments");
            let mut log_s_pos = log_spot;
            let mut log_s_neg = log_s_pos;
            for &w in &dw {
                log_s_pos += drift + self.vol * w;
                log_s_neg += drift - self.vol * w;
            }
            paired_payoff(log_s_pos.exp(), log_s_neg.exp(), strike, is_call)
        }));
        mean * (-self.rate * self.expiry).exp()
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
    let times = fixing_times.to_vec();
    let bridge = crate::BrownianBridge::new(times);
    let mut drifts = vec![0.; fixing_times.len()];
    let mut prev = 0.0;
    for i in 0..fixing_times.len() {
        let dt = fixing_times[i] - prev;
        drifts[i] = (rate - div - 0.5 * vol * vol) * dt;
        prev = fixing_times[i];
    }
    let df = (-rate * expiry).exp();
    let log_spot = spot.ln();
    let n_fix = fixing_times.len() as f64;
    if !df.is_finite() || df <= 0. || !drifts.iter().all(|v| v.is_finite()) {
        return Err("nonfinite discount or GBM drift".into());
    }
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
            let mut log_pos = log_spot;
            let mut log_neg = log_spot;
            let mut sum_pos = PayoffSum::new();
            let mut sum_neg = PayoffSum::new();
            for i in 0..fixing_times.len() {
                log_pos += drifts[i] + vol * increments[i];
                log_neg += drifts[i] - vol * increments[i];
                sum_pos.add(log_pos.exp());
                sum_neg.add(log_neg.exp());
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
        let Ok(step) = HestonQeStep::new(&self.params, dt, (self.rate - self.div) * dt) else {
            return (f64::NAN, f64::NAN);
        };
        let df = (-self.rate * self.expiry).exp();
        let log_spot = self.spot.ln();
        population_estimate((0..self.n_paths.max(1)).map(|p| {
            let mut s_pos = log_spot;
            let mut v_pos = self.params.v0;
            let mut s_neg = s_pos;
            let mut v_neg = v_pos;
            for j in 0..steps {
                let z = rng.normal4(p as u64, j as u32);
                let Ok((pos, v_next_pos)) = step.advance(v_pos, z[0], z[1]) else {
                    return f64::NAN;
                };
                let Ok((neg, v_next_neg)) = step.advance(v_neg, -z[0], -z[1]) else {
                    return f64::NAN;
                };
                s_pos += pos;
                s_neg += neg;
                v_pos = v_next_pos;
                v_neg = v_next_neg;
            }
            paired_payoff(s_pos.exp(), s_neg.exp(), strike, is_call) * df
        }))
    }
}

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
    // A call is homogeneous in spot and strike. Record in binary cash units
    // so the price and its prefix adjoints can be summed before normalization.
    let unit = f64::from_bits(spot.abs().max(strike.abs()).to_bits() & f64::INFINITY.to_bits())
        .max(f64::MIN_POSITIVE);
    let guard = ql_ad::TapeScope::guard();
    let s = ql_ad::TapeScope::with_active(|t| t.input(spot / unit));
    let v = ql_ad::TapeScope::with_active(|t| t.input(vol));
    let r = ql_ad::TapeScope::with_active(|t| t.input(rate));
    let d = ql_ad::TapeScope::with_active(|t| t.input(div));
    let k = ql_ad::TapeScope::with_active(|t| t.input(strike / unit));
    let t = ql_ad::TapeScope::with_active(|t| t.input(expiry));
    let drift = (r - d - 0.5 * v * v) * t;
    let vol_sqrt_t = v * t.sqrt();
    let df = (-r * t).exp();
    ql_ad::TapeScope::set_mark();
    let mark = ql_ad::TapeScope::with_active(|tape| tape.mark());
    let mut mark_adj = vec![0.0; mark];
    let mut price = 0.0;
    let mut adj_scratch: Vec<f64> = Vec::new();
    let rng = crate::PhiloxRng::new(seed);
    for p in 0..n_paths {
        let z = rng.normal4(p as u64, 0)[0];
        let st_pos = s * (drift + vol_sqrt_t * z).exp();
        let st_neg = s * (drift - vol_sqrt_t * z).exp();
        let pay_pos = intrinsic(st_pos, k, true);
        let pay_neg = intrinsic(st_neg, k, true);
        let pay = (pay_pos + pay_neg) * 0.5 * df;
        price += pay.val;
        ql_ad::TapeScope::with_active(|tape| {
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
    let peak = ql_ad::TapeScope::with_active(|tape| {
        tape.propagate_mark_to_start(&mut mark_adj);
        tape.len()
    });
    let _ = guard.stop();
    let n = n_paths.max(1) as f64;
    (
        price / n * unit,
        mark_adj.get(s.idx as usize).copied().unwrap_or(0.0) / n,
        mark_adj.get(v.idx as usize).copied().unwrap_or(0.0) / n * unit,
        mark_adj.get(r.idx as usize).copied().unwrap_or(0.0) / n * unit,
        peak,
    )
}
