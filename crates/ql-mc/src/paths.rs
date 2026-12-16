use core::simd::Simd;
use core::simd::num::SimdFloat;
use ql_ad::{Real, SimdReal};
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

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
            let value = if is_call {
                (self.spot - strike).max(0.0)
            } else {
                (strike - self.spot).max(0.0)
            };
            return (value, 0.0);
        }
        let rng = crate::PhiloxRng::new(self.seed);
        let steps = self.n_steps.max(1);
        let dt = self.expiry / steps as f64;
        let drift = Simd::<f64, 8>::splat((self.rate - self.div - 0.5 * self.vol * self.vol) * dt);
        let vol_sqrt_dt = Simd::<f64, 8>::splat(self.vol * dt.sqrt());
        let k_vec = Simd::<f64, 8>::splat(strike);
        let zero = Simd::<f64, 8>::splat(0.0);
        let df = (-self.rate * self.expiry).exp();

        let n_batches = self.n_paths.max(1).div_ceil(16);
        let log_spot = Simd::<f64, 8>::splat(self.spot.ln());
        let mut sum = 0.0;
        let mut ss = 0.0;
        let mut samples = 0usize;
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
            let base = b * 16;
            for lane in 0..8 {
                let has_pos = base + lane < self.n_paths;
                let has_neg = base + lane + 8 < self.n_paths;
                if has_pos && has_neg {
                    // Treat an antithetic pair as one effective observation;
                    // reporting a path-level SE understates the estimator's
                    // uncertainty whenever the pair correlation is negative.
                    let pair = 0.5 * (pos[lane] + neg[lane]) * df;
                    sum += pair;
                    ss += pair * pair;
                    samples += 1;
                } else if has_pos {
                    let pay = pos[lane] * df;
                    sum += pay;
                    ss += pay * pay;
                    samples += 1;
                } else if has_neg {
                    let pay = neg[lane] * df;
                    sum += pay;
                    ss += pay * pay;
                    samples += 1;
                }
            }
        }
        let n_eff = samples.max(1) as f64;
        let mean = sum / n_eff;
        let se = ((ss / n_eff - mean * mean).max(0.0) / n_eff).sqrt();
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

    pub fn price_european_qmc(&self, strike: f64, is_call: bool) -> f64 {
        if self.expiry <= 0.0 {
            return if is_call {
                (self.spot - strike).max(0.0)
            } else {
                (strike - self.spot).max(0.0)
            };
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
        let mut sum = 0.0;
        let n = self.n_paths.max(1);
        for _ in 0..n {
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
            let s_pos = log_s_pos.exp();
            let s_neg = log_s_neg.exp();
            let pay_pos = if is_call {
                (s_pos - strike).max(0.0)
            } else {
                (strike - s_pos).max(0.0)
            };
            let pay_neg = if is_call {
                (s_neg - strike).max(0.0)
            } else {
                (strike - s_neg).max(0.0)
            };
            sum += 0.5 * (pay_pos + pay_neg);
        }
        sum / n as f64 * (-self.rate * self.expiry).exp()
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
    let n_fix = fixing_times.len().max(1) as f64;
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
            let mut sum_pos = 0.0;
            let mut sum_neg = 0.0;
            for i in 0..fixing_times.len() {
                log_pos += drifts[i] + vol * increments[i];
                log_neg += drifts[i] - vol * increments[i];
                sum_pos += log_pos.exp();
                sum_neg += log_neg.exp();
            }
            if !sum_pos.is_finite() || !sum_neg.is_finite() {
                return f64::NAN;
            }
            let avg_pos = sum_pos / n_fix;
            let avg_neg = sum_neg / n_fix;
            let payoff = |avg: f64| {
                if is_call {
                    (avg - strike).max(0.0)
                } else {
                    (strike - avg).max(0.0)
                }
            };
            0.5 * (payoff(avg_pos) + payoff(avg_neg)) * df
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

#[derive(Clone, Copy)]
struct HestonQeConstants {
    e: f64,
    k0_base: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    k4: f64,
    a_corr: f64,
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

    fn qe_constants(&self, dt: f64) -> HestonQeConstants {
        let kappa = self.params.kappa;
        let sigma_v = self.params.sigma_v;
        let rho = self.params.rho;
        let e = (-kappa * dt).exp();
        if sigma_v.abs() < 1e-14 {
            return HestonQeConstants {
                e,
                k0_base: 0.0,
                k1: 0.0,
                k2: 0.0,
                k3: 0.0,
                k4: 0.0,
                a_corr: 0.0,
            };
        }
        let rho_over_sig = rho / sigma_v;
        let g1 = 0.5;
        let g2 = 0.5;
        let k1 = g1 * dt * (kappa * rho_over_sig - 0.5) - rho_over_sig;
        let k2 = g2 * dt * (kappa * rho_over_sig - 0.5) + rho_over_sig;
        let k3 = g1 * dt * (1.0 - rho * rho);
        let k4 = g2 * dt * (1.0 - rho * rho);
        let a_corr = k2 + 0.5 * k4;
        HestonQeConstants {
            e,
            k0_base: -rho * kappa * self.params.theta * dt / sigma_v,
            k1,
            k2,
            k3,
            k4,
            a_corr,
        }
    }

    fn qe_step(
        &self,
        s: f64,
        v: f64,
        dt: f64,
        z_x: f64,
        z_v: f64,
        constants: HestonQeConstants,
    ) -> (f64, f64) {
        let kappa = self.params.kappa;
        let theta = self.params.theta;
        let sigma_v = self.params.sigma_v;
        let sig2 = sigma_v * sigma_v;
        let e = constants.e;
        let one_m_e = 1.0 - e;
        let m = theta + (v - theta) * e;
        if sigma_v.abs() < 1e-14 {
            let v_int = if kappa.abs() < 1e-12 {
                v * dt
            } else {
                theta * dt + (v - theta) * one_m_e / kappa
            }
            .max(0.0);
            let log_next = s + (self.rate - self.div - 0.5 * v_int / dt) * dt + v_int.sqrt() * z_x;
            return (log_next, m.max(0.0));
        }
        if m <= f64::MIN_POSITIVE {
            let v_int = (0.5 * v.max(0.0) * dt).max(0.0);
            let log_next = s + (self.rate - self.div) * dt - 0.5 * v_int + v_int.sqrt() * z_x;
            return (log_next, 0.0);
        }
        let s2 = if kappa.abs() < 1e-14 {
            (v * sig2 * dt).max(0.0)
        } else {
            (v * sig2 * e / kappa * one_m_e + theta * sig2 / (2.0 * kappa) * one_m_e * one_m_e)
                .max(0.0)
        };
        if s2 <= 0.0 {
            let v_int = if kappa.abs() < 1e-12 {
                v * dt
            } else {
                theta * dt + (v - theta) * one_m_e / kappa
            }
            .max(0.0);
            let log_next = s + (self.rate - self.div) * dt - 0.5 * v_int + v_int.sqrt() * z_x;
            return (log_next, m);
        }
        let cv = s2.sqrt() / m;
        let psi = cv * cv;
        if psi <= 0.0 {
            let v_int = (0.5 * (v.max(0.0) + m) * dt).max(0.0);
            let log_next = s + (self.rate - self.div) * dt - 0.5 * v_int + v_int.sqrt() * z_x;
            return (log_next, m);
        }
        let (b, aa, pp, beta, vv) = if psi <= 1.5 {
            let inv_psi = 2.0 / psi;
            let b2 = inv_psi - 1.0 + (inv_psi * (inv_psi - 1.0)).sqrt();
            let b = b2.sqrt();
            let aa = m / (1.0 + b2);
            (b, aa, 0.0, 0.0, aa * (b + z_v) * (b + z_v))
        } else {
            let pp = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - pp) / m;
            let uu = ql_ad::Real::norm_cdf(z_v);
            let vv = if uu <= pp {
                0.0
            } else {
                ((1.0 - pp) / (1.0 - uu)).ln() / beta
            };
            (0.0, 0.0, pp, beta, vv)
        };
        let vv = vv.max(0.0);

        // Andersen QE-M martingale correction (Eqs. 38--40).  The correction
        // is evaluated from the same conditional variance law as the state
        // transition, preserving E[S_{t+dt}|F_t] = S_t exp((r-q)dt).
        // Martingale correction used by the regular QE branch as well as the
        // QE-M branch.  Keeping this initialized avoids silently switching to
        // an uncorrected drift when a moment condition is near singular.
        let mut k0 = constants.k0_base;
        if psi <= 1.5 {
            let den = 1.0 - 2.0 * constants.a_corr * aa;
            if den > 1e-12 {
                k0 = -constants.a_corr * b * b * aa / den + 0.5 * den.ln()
                    - (constants.k1 + 0.5 * constants.k3) * v;
            }
        } else if beta > constants.a_corr + 1e-12 {
            k0 = -(pp + beta * (1.0 - pp) / (beta - constants.a_corr)).ln()
                - (constants.k1 + 0.5 * constants.k3) * v;
        }
        let s_next = s
            + (self.rate - self.div) * dt
            + k0
            + constants.k1 * v
            + constants.k2 * vv
            + ((constants.k3 * v + constants.k4 * vv).max(0.0)).sqrt() * z_x;
        (s_next, vv)
    }

    pub fn price_european(&self, strike: f64, is_call: bool) -> (f64, f64) {
        if self.expiry <= 0.0 {
            let value = if is_call {
                (self.spot - strike).max(0.0)
            } else {
                (strike - self.spot).max(0.0)
            };
            return (value, 0.0);
        }
        let rng = crate::PhiloxRng::new(self.seed);
        let steps = self.n_steps.max(1);
        let dt = self.expiry / steps as f64;
        let qe_step = HestonQeStep::new(&self.params, dt, (self.rate - self.div) * dt).ok();
        let qe_constants = self.qe_constants(dt);
        let df = (-self.rate * self.expiry).exp();
        let log_spot = self.spot.ln();
        let n = self.n_paths.max(1);
        let mut sum = 0.0;
        let mut ss = 0.0;
        for p in 0..n {
            let mut s_pos = log_spot;
            let mut v_pos = self.params.v0;
            let mut s_neg = s_pos;
            let mut v_neg = v_pos;
            for j in 0..steps {
                let z = rng.normal4(p as u64, j as u32);
                (s_pos, v_pos) = qe_step
                    .and_then(|step| step.advance(v_pos, z[0], z[1]).ok())
                    .map(|(ret, vn)| (s_pos + ret, vn))
                    .unwrap_or_else(|| self.qe_step(s_pos, v_pos, dt, z[0], z[1], qe_constants));
                (s_neg, v_neg) = qe_step
                    .and_then(|step| step.advance(v_neg, -z[0], -z[1]).ok())
                    .map(|(ret, vn)| (s_neg + ret, vn))
                    .unwrap_or_else(|| self.qe_step(s_neg, v_neg, dt, -z[0], -z[1], qe_constants));
            }
            let st_pos = s_pos.exp();
            let st_neg = s_neg.exp();
            let pay_pos = if is_call {
                (st_pos - strike).max(0.0)
            } else {
                (strike - st_pos).max(0.0)
            };
            let pay_neg = if is_call {
                (st_neg - strike).max(0.0)
            } else {
                (strike - st_neg).max(0.0)
            };
            let pay = 0.5 * (pay_pos + pay_neg) * df;
            sum += pay;
            ss += pay * pay;
        }
        let mean = sum / n as f64;
        let se = ((ss / n as f64 - mean * mean).max(0.0) / n as f64).sqrt();
        (mean, se)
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
    let guard = ql_ad::TapeScope::guard();
    let s = ql_ad::TapeScope::with_active(|t| t.input(spot));
    let v = ql_ad::TapeScope::with_active(|t| t.input(vol));
    let r = ql_ad::TapeScope::with_active(|t| t.input(rate));
    let d = ql_ad::TapeScope::with_active(|t| t.input(div));
    let k = ql_ad::TapeScope::with_active(|t| t.input(strike));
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
        let pay_pos = (st_pos - k).max_val(ql_ad::TapeVar::from_f64(0.0));
        let pay_neg = (st_neg - k).max_val(ql_ad::TapeVar::from_f64(0.0));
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
        price / n,
        mark_adj.get(s.idx as usize).copied().unwrap_or(0.0) / n,
        mark_adj.get(v.idx as usize).copied().unwrap_or(0.0) / n,
        mark_adj.get(r.idx as usize).copied().unwrap_or(0.0) / n,
        peak,
    )
}
