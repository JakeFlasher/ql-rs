use crate::HestonParams;
use ql_ad::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleHestonKernelSlvSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub maturity: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub v1_0: T,
    pub kappa1: T,
    pub theta1: T,
    pub sigma1: T,
    pub rho1: T,
    pub v2_0: T,
    pub kappa2: T,
    pub theta2: T,
    pub sigma2: T,
    pub rho2: T,
    pub target_dupire_local_vol: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleHestonKernelSlvReport<T: Real = f64> {
    pub fast_integrated_var_mean: T,
    pub slow_integrated_var_mean: T,
    pub total_integrated_var_mean: T,
    /// Log-return variance, including stochastic-variance and correlation terms.
    pub cumulant_c2_variance: T,
    /// Excess fourth log-return cumulant, mu4 - 3 * mu2^2 (not kurtosis).
    pub cumulant_c4_fourth: T,
    pub double_heston_atm_vol: T,
    pub double_heston_atm_skew: T,
    pub nadaraya_watson_conditional_var: T,
    pub gyongy_calibrated_leverage: T,
    pub slv_reconstructed_local_vol: T,
    pub gyongy_reconstruction_error: T,
}
// Log-return CGF: K(z,t) = A(z,t) + v0 D(z,t), with
// D' = (z²-z)/2 + (rho*sigma*z-kappa)D + sigma² D²/2, A'=kappa*theta*D.
// Propagate ordinary z coefficients through degree four; cumulants are n! K_n.
// RK4 avoids singular closed-form cancellations at kappa = 0.
fn heston_log_cumulants<T: Real>(v: T, k: T, theta: T, sigma: T, rho: T, t: T) -> (T, T) {
    let stiffness = k.val() * t.val();
    assert!(
        stiffness.is_finite() && stiffness <= 512.0,
        "Heston cumulant time scale too large"
    );
    let steps = 256_usize.max((stiffness * 32.0).ceil() as usize);
    let dt = t / steps as f64;
    let rhs = |state: [T; 8]| -> [T; 8] {
        let mut out = [T::zero(); 8];
        for n in 0..4 {
            out[n] = -k * state[n];
            if n == 0 {
                out[n] -= T::from_f64(0.5);
            }
            if n == 1 {
                out[n] += T::from_f64(0.5);
            }
            if n > 0 {
                out[n] += rho * sigma * state[n - 1];
                for j in 0..n {
                    out[n] += sigma * sigma * state[j] * state[n - 1 - j] * 0.5;
                }
            }
            out[n + 4] = k * theta * state[n];
        }
        out
    };
    let mut state = [T::zero(); 8];
    for _ in 0..steps {
        let a = rhs(state);
        let b = rhs(std::array::from_fn(|i| state[i] + dt * a[i] * 0.5));
        let c = rhs(std::array::from_fn(|i| state[i] + dt * b[i] * 0.5));
        let d = rhs(std::array::from_fn(|i| state[i] + dt * c[i]));
        for i in 0..8 {
            state[i] += dt * (a[i] + b[i] * 2.0 + c[i] * 2.0 + d[i]) / 6.0;
        }
    }
    (
        (state[5] + v * state[1]) * 2.0,
        (state[7] + v * state[3]) * 24.0,
    )
}

pub fn evaluate_double_heston_cumulants_and_kernel_slv<T: Real>(
    s: &DoubleHestonKernelSlvSpec<T>,
) -> DoubleHestonKernelSlvReport<T> {
    assert!(
        [
            s.maturity, s.v1_0, s.kappa1, s.theta1, s.sigma1, s.v2_0, s.kappa2, s.theta2, s.sigma2
        ]
        .iter()
        .all(|x| x.val().is_finite() && x.val() >= 0.0),
        "finite nonnegative Heston time and variance parameters required"
    );
    assert!(
        [s.rho1, s.rho2]
            .iter()
            .all(|x| (-1.0..=1.0).contains(&x.val())),
        "invalid Heston correlation"
    );
    let t = s.maturity;
    let e1 = (-s.kappa1 * t).exp();
    let e2 = (-s.kappa2 * t).exp();
    let m1 = s.theta1 * t
        + (s.v1_0 - s.theta1) * t * crate::short_rate::decay_integral_ratio(s.kappa1 * t);
    let m2 = s.theta2 * t
        + (s.v2_0 - s.theta2) * t * crate::short_rate::decay_integral_ratio(s.kappa2 * t);
    let (c21, c41) = heston_log_cumulants(s.v1_0, s.kappa1, s.theta1, s.sigma1, s.rho1, t);
    let (c22, c42) = heston_log_cumulants(s.v2_0, s.kappa2, s.theta2, s.sigma2, s.rho2, t);
    let term = m1 + m2;
    let vol = if t.val() == 0.0 {
        (s.v1_0 + s.v2_0).max_val(T::from_f64(1e-12)).sqrt()
    } else {
        (term / t).max_val(T::from_f64(1e-12)).sqrt()
    };
    let csv = |v: T, k: T, th: T, sig: T, rho: T, e: T| {
        let x = k * t;
        let (b, c) = if x.val().abs() < 1e-2 {
            (
                T::from_f64(0.5)
                    + x * (-T::from_f64(1.0 / 3.0)
                        + x * (T::from_f64(1.0 / 8.0)
                            + x * (-T::from_f64(1.0 / 30.0)
                                + x * (T::from_f64(1.0 / 144.0) - x / 840.0)))),
                x * (T::from_f64(1.0 / 3.0)
                    + x * (-T::from_f64(1.0 / 4.0)
                        + x * (T::from_f64(7.0 / 60.0)
                            + x * (-T::from_f64(1.0 / 24.0) + x * T::from_f64(31.0 / 2520.0))))),
            )
        } else {
            (
                (T::one() - e - x * e) / (x * x),
                (x - (T::one() - e) * 2.0 + (T::one() - e * e) * 0.5) / (x * x),
            )
        };
        rho * sig * t * t * (th * c + v * b)
    };
    let skew = (csv(s.v1_0, s.kappa1, s.theta1, s.sigma1, s.rho1, e1)
        + csv(s.v2_0, s.kappa2, s.theta2, s.sigma2, s.rho2, e2))
        / (T::from_f64(2.0) * term.max_val(T::from_f64(1e-12)).powf(1.5))
        * t.sqrt();
    const Z_GH9: [f64; 9] = [
        -4.51274586339978,
        -3.20542900285647,
        -2.07684798313409,
        -1.02325566378913,
        0.0,
        1.02325566378913,
        2.07684798313409,
        3.20542900285647,
        4.51274586339978,
    ];
    const W_GH9: [f64; 9] = [
        0.00002234584404,
        0.00278914132131,
        0.04991640676364,
        0.24409745015871,
        0.40634931182460,
        0.24409745015871,
        0.04991640676364,
        0.00278914132131,
        0.00002234584404,
    ];
    let v1_bar_t = s.theta1 + (s.v1_0 - s.theta1) * e1;
    let v2_bar_t = s.theta2 + (s.v2_0 - s.theta2) * e2;
    let sv1 = s.sigma1.abs()
        * (v1_bar_t.abs() * t * crate::short_rate::decay_integral_ratio(s.kappa1 * t * 2.0))
            .max_val(T::from_f64(1e-12))
            .sqrt();
    let sv2 = s.sigma2.abs()
        * (v2_bar_t.abs() * t * crate::short_rate::decay_integral_ratio(s.kappa2 * t * 2.0))
            .max_val(T::from_f64(1e-12))
            .sqrt();
    let sig_x = term.abs().max_val(T::from_f64(1e-12)).sqrt();
    let h_nw = (T::from_f64(0.5) * sig_x).max_val(T::from_f64(1e-3));
    let log_s0 = s.spot.max_val(T::from_f64(1e-8)).ln();
    let log_k = s.strike.max_val(T::from_f64(1e-8)).ln();
    let drift_x = log_s0 + (s.risk_free_rate - s.dividend_yield) * t - T::from_f64(0.5) * term;
    let mut num_nw = T::zero();
    let mut den_nw = T::zero();
    for q in 0..9 {
        let zq = T::from_f64(Z_GH9[q]);
        let log_st_q = drift_x + sig_x * zq;
        let v1_q = (v1_bar_t + s.rho1 * sv1 * zq).max_val(T::from_f64(1e-6));
        let v2_q = (v2_bar_t + s.rho2 * sv2 * zq).max_val(T::from_f64(1e-6));
        let diff_k = (log_st_q - log_k) / h_nw;
        let kw = T::from_f64(W_GH9[q]) * (-T::from_f64(0.5) * diff_k * diff_k).exp();
        num_nw += kw * (v1_q + v2_q);
        den_nw += kw;
    }
    let cond = num_nw / den_nw.max_val(T::from_f64(1e-16));
    let lev = s.target_dupire_local_vol / cond.max_val(T::from_f64(1e-12)).sqrt();
    let l_recon = lev * cond.sqrt();
    DoubleHestonKernelSlvReport {
        fast_integrated_var_mean: m1,
        slow_integrated_var_mean: m2,
        total_integrated_var_mean: term,
        cumulant_c2_variance: c21 + c22,
        cumulant_c4_fourth: c41 + c42,
        double_heston_atm_vol: vol,
        double_heston_atm_skew: skew,
        nadaraya_watson_conditional_var: cond,
        gyongy_calibrated_leverage: lev,
        slv_reconstructed_local_vol: l_recon,
        gyongy_reconstruction_error: (l_recon - s.target_dupire_local_vol).abs(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SlvLeverageSlice<T: Real> {
    pub time: f64,
    pub log_moneyness_grid: Vec<f64>,
    pub leverage: Vec<T>,
}
impl<T: Real> SlvLeverageSlice<T> {
    pub fn eval(&self, log_moneyness: T) -> T {
        let n = self.leverage.len().min(self.log_moneyness_grid.len());
        if n == 0 {
            return T::one();
        }
        if n == 1 {
            return self.leverage[0];
        }
        let x = log_moneyness.val();
        if x <= self.log_moneyness_grid[0] {
            return self.leverage[0];
        }
        if x >= self.log_moneyness_grid[n - 1] {
            return self.leverage[n - 1];
        }
        let i = self.log_moneyness_grid[..n]
            .partition_point(|z| *z <= x)
            .saturating_sub(1);
        let x0 = self.log_moneyness_grid[i];
        let x1 = self.log_moneyness_grid[i + 1];
        let w = (log_moneyness - T::from_f64(x0)) / T::from_f64(x1 - x0);
        self.leverage[i] * (T::one() - w) + self.leverage[i + 1] * w
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSlvModel<T: Real> {
    pub heston: HestonParams<T>,
    pub mixing_fraction: T,
    pub slices: Vec<SlvLeverageSlice<T>>,
}
impl<T: Real> CalibratedSlvModel<T> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let h = &self.heston;
        if [h.v0, h.kappa, h.theta, h.sigma_v]
            .iter()
            .any(|v| !v.val().is_finite() || v.val() < 0.0)
            || !(-1.0..=1.0).contains(&h.rho.val())
            || !(0.0..=1.0).contains(&self.mixing_fraction.val())
        {
            return Err("invalid SLV variance parameters");
        }
        if self.slices.len() > 4096 {
            return Err("too many SLV time slices");
        }
        let mut previous = -1.0;
        let mut nodes = 0usize;
        for slice in &self.slices {
            if !slice.time.is_finite()
                || slice.time < 0.0
                || slice.time <= previous
                || slice.leverage.is_empty()
                || slice.leverage.len() != slice.log_moneyness_grid.len()
                || slice
                    .leverage
                    .iter()
                    .any(|l| !l.val().is_finite() || l.val() <= 0.0)
                || slice.log_moneyness_grid.iter().any(|x| !x.is_finite())
                || slice.log_moneyness_grid.windows(2).any(|x| x[0] >= x[1])
            {
                return Err(
                    "SLV slices require ordered times, aligned sorted grids and positive leverage",
                );
            }
            nodes = nodes
                .checked_add(slice.leverage.len())
                .ok_or("SLV grid size overflow")?;
            if nodes > 1_000_000 {
                return Err("SLV leverage grid too large");
            }
            previous = slice.time;
        }
        Ok(())
    }

    pub fn leverage_at(&self, step_idx: usize, log_moneyness: T) -> T {
        let Some(s) = self
            .slices
            .get(step_idx.min(self.slices.len().saturating_sub(1)))
        else {
            return T::one();
        };
        s.eval(log_moneyness)
    }

    /// Linear calendar-time interpolation of spatially interpolated leverage,
    /// with constant tails. The second coordinate is log(S / forward(t)).
    /// Call `validate` once before repeated queries of a user-constructed model.
    pub fn leverage_at_time(&self, time: f64, log_moneyness: T) -> T {
        assert!(
            time.is_finite() && time >= 0.0 && log_moneyness.val().is_finite(),
            "invalid SLV leverage query"
        );
        let Some(first) = self.slices.first() else {
            return T::one();
        };
        if time <= first.time {
            return first.eval(log_moneyness);
        }
        let upper = self.slices.partition_point(|s| s.time <= time);
        if upper == self.slices.len() {
            return self.slices[upper - 1].eval(log_moneyness);
        }
        let (a, b) = (&self.slices[upper - 1], &self.slices[upper]);
        let weight = (time - a.time) / (b.time - a.time);
        a.eval(log_moneyness) * (1.0 - weight) + b.eval(log_moneyness) * weight
    }
}
/// Shared calibration/pricing shock, independent of particle count and traversal
/// order. Philox4x64-10 keeps all three coordinates in separate counter words:
/// addresses never alias for a fixed seed, though floating-point draws may repeat.
pub fn slv_particle_shock(seed: u64, step: u64, particle: u64, factor: u64) -> f64 {
    let mut counter = [step, particle, factor, 0];
    let mut key = [seed, 0_u64];
    for _ in 0..10 {
        let a = u128::from(counter[0]) * 0xD2E7_470E_E14C_6C93_u128;
        let b = u128::from(counter[2]) * 0xCA5A_8263_9512_1157_u128;
        counter = [
            (b >> 64) as u64 ^ counter[1] ^ key[0],
            b as u64,
            (a >> 64) as u64 ^ counter[3] ^ key[1],
            a as u64,
        ];
        key[0] = key[0].wrapping_add(0x9E37_79B9_7F4A_7C15);
        key[1] = key[1].wrapping_add(0xBB67_AE85_84CA_A73B);
    }
    // 52 bits plus a half-unit keeps both uniforms strictly inside (0, 1).
    let u = ((counter[0] >> 12) as f64 + 0.5) / 4503599627370496.0;
    let v = ((counter[1] >> 12) as f64 + 0.5) / 4503599627370496.0;
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}
#[allow(clippy::too_many_arguments)]
pub fn calibrate_slv_particle_leverage<T, LV>(
    spot: T,
    rate: T,
    div: T,
    expiry: f64,
    heston: &HestonParams<T>,
    mixing_fraction: T,
    dupire_local_vol: LV,
    n_steps: usize,
    n_particles: usize,
    n_grid: usize,
    seed: u64,
) -> CalibratedSlvModel<T>
where
    T: Real,
    LV: Fn(f64, T) -> T,
{
    let steps = n_steps.max(1);
    let np = n_particles.max(2);
    let ng = n_grid.max(3);
    let dt = expiry / steps as f64;
    let mut x = vec![T::zero(); np];
    let mut v = vec![heston.v0; np];
    let mut next_x = vec![T::zero(); np];
    let mut next_v = vec![T::zero(); np];
    let rho_compl = (T::one() - heston.rho * heston.rho)
        .max_val(T::zero())
        .sqrt();
    let mut slices = Vec::with_capacity(steps);
    for m in 0..steps {
        let t = (m as f64 * dt).max(1e-8);
        let fwd_t = spot * ((rate - div) * T::from_f64(t)).exp();
        let width = (heston.v0.val().max(1e-8).sqrt() * t.sqrt() * 3.5).max(0.1);
        let grid = (0..ng)
            .map(|i| -width + 2.0 * width * i as f64 / (ng - 1) as f64)
            .collect::<Vec<_>>();
        let mean_v = v.iter().copied().fold(T::zero(), |a, z| a + z) / np as f64;
        let sx = x.iter().map(|z| z.val()).sum::<f64>() / np as f64;
        let bw = (1.5 * x.iter().map(|z| (z.val() - sx).powi(2)).sum::<f64>().sqrt()
            / (np as f64).sqrt()
            * (np as f64).powf(-0.2))
        .max(0.02);
        let lev = grid
            .iter()
            .map(|&z| {
                let mut num = T::from_f64(1e-4) * mean_v;
                let mut den = T::from_f64(1e-4);
                for i in 0..np {
                    let u = (x[i] - T::from_f64(z)) / T::from_f64(bw);
                    let kw = (-u * u * 0.5).exp();
                    num += v[i] * kw;
                    den += kw;
                }
                let v_cond = (num / den).max_val(T::from_f64(1e-8));
                let dup = dupire_local_vol(t, fwd_t * T::from_f64(z).exp());
                dup / v_cond.sqrt()
            })
            .map(|z| z.max_val(T::from_f64(0.1)).min_val(T::from_f64(5.0)))
            .collect();
        slices.push(SlvLeverageSlice {
            time: m as f64 * dt,
            log_moneyness_grid: grid,
            leverage: lev,
        });
        let cur_slice = &slices[m];
        let sqdt = dt.sqrt();
        for i in 0..np {
            let z1 = slv_particle_shock(seed, m as u64, i as u64, 0);
            let z2 = slv_particle_shock(seed, m as u64, i as u64, 1);
            let zv = heston.rho * z1 + rho_compl * z2;
            let vv = v[i].max_val(T::zero());
            let sqrt_vv = vv.sqrt();
            next_v[i] = (vv
                + heston.kappa * (heston.theta - vv) * dt
                + mixing_fraction * heston.sigma_v * sqrt_vv * T::from_f64(sqdt) * zv)
                .max_val(T::zero());
            let l = cur_slice.eval(x[i]);
            next_x[i] =
                x[i] - l * l * vv * (dt * 0.5) + l * sqrt_vv * T::from_f64(sqdt) * T::from_f64(z1);
        }
        let mean_exp = next_x
            .iter()
            .copied()
            .map(|z| z.exp())
            .fold(T::zero(), |a, z| a + z)
            / np as f64;
        let shift = mean_exp.ln();
        for value in &mut next_x {
            *value -= shift;
        }
        std::mem::swap(&mut x, &mut next_x);
        std::mem::swap(&mut v, &mut next_v);
    }
    CalibratedSlvModel {
        heston: *heston,
        mixing_fraction,
        slices,
    }
}
#[allow(clippy::too_many_arguments)]
pub fn price_slv_european_mc<T: Real>(
    model: &CalibratedSlvModel<T>,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    expiry: f64,
    n_paths: usize,
    is_call: bool,
    seed: u64,
) -> T {
    try_price_slv_european_mc(
        model, spot, strike, rate, div, expiry, n_paths, is_call, seed,
    )
    .expect("invalid SLV pricing inputs")
}

/// Euler simulation on calibration knots clipped at expiry, subdividing gaps
/// to at most expiry / slice_count. Uniform calibrated grids retain RNG addresses.
#[allow(clippy::too_many_arguments)]
pub fn try_price_slv_european_mc<T: Real>(
    model: &CalibratedSlvModel<T>,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    expiry: f64,
    n_paths: usize,
    is_call: bool,
    seed: u64,
) -> Result<T, &'static str> {
    model.validate()?;
    if [spot, strike]
        .iter()
        .any(|x| !x.val().is_finite() || x.val() <= 0.0)
        || [rate, div].iter().any(|x| !x.val().is_finite())
        || !expiry.is_finite()
        || expiry < 0.0
    {
        return Err("finite SLV inputs, positive spot/strike and nonnegative expiry required");
    }
    if expiry == 0.0 {
        return Ok(if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        });
    }
    if n_paths < 2 {
        return Err("SLV pricing requires at least two paths");
    }
    let n = n_paths;
    let max_dt = expiry / model.slices.len().max(1) as f64;
    if max_dt <= 0.0 {
        return Err("SLV time step underflow");
    }
    let mut grid = Vec::with_capacity(2 * model.slices.len().max(1));
    let mut left = 0.0;
    for right in model
        .slices
        .iter()
        .map(|s| s.time)
        .filter(|t| *t > 0.0 && *t < expiry)
        .chain(std::iter::once(expiry))
    {
        let ratio = (right - left) / max_dt;
        let pieces = (ratio - 8.0 * f64::EPSILON * ratio.max(1.0))
            .ceil()
            .max(1.0) as usize;
        let dt = (right - left) / pieces as f64;
        for i in 0..pieces {
            grid.push((left + i as f64 * dt, dt, dt.sqrt()));
        }
        left = right;
    }
    if n.checked_mul(grid.len())
        .is_none_or(|work| work > 100_000_000)
    {
        return Err("SLV simulation work limit exceeded");
    }
    let rc = (T::one() - model.heston.rho * model.heston.rho)
        .max_val(T::zero())
        .sqrt();
    let drift_expiry = (rate - div) * T::from_f64(expiry);
    let mut sum = T::zero();
    for p in 0..n {
        // Even paths share calibration addresses; odd paths are antithetic partners.
        let sign = if p % 2 == 0 { 1. } else { -1. };
        let mut x = T::zero();
        let mut v = model.heston.v0;
        for (m, &(time, dt, sqdt)) in grid.iter().enumerate() {
            let z1 = slv_particle_shock(seed, m as u64, (p / 2) as u64, 0) * sign;
            let z2 = slv_particle_shock(seed, m as u64, (p / 2) as u64, 1) * sign;
            let zv = model.heston.rho * z1 + rc * z2;
            let vv = v.max_val(T::zero());
            let sqrt_vv = vv.sqrt();
            let l = model.leverage_at_time(time, x);
            x += -l * l * vv * (dt * 0.5) + l * sqrt_vv * T::from_f64(sqdt * z1);
            v = (vv
                + model.heston.kappa * (model.heston.theta - vv) * dt
                + model.mixing_fraction * model.heston.sigma_v * sqrt_vv * T::from_f64(sqdt) * zv)
                .max_val(T::zero());
            if !x.val().is_finite() || !v.val().is_finite() {
                return Err("non-finite SLV path");
            }
        }
        let st = spot * (drift_expiry + x).exp();
        sum += if is_call {
            (st - strike).max_val(T::zero())
        } else {
            (strike - st).max_val(T::zero())
        };
    }
    let price = sum / n as f64 * (-rate * T::from_f64(expiry)).exp();
    if !price.val().is_finite() {
        return Err("non-finite SLV price");
    }
    Ok(price)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarmonaDelarueMeanFieldSystemicSpec<T: Real = f64> {
    pub initial_log_reserve_spread: T,
    pub interbank_mean_reversion_a: T,
    pub control_quadratic_penalty_q: T,
    pub systemic_risk_preference_epsilon: T,
    pub terminal_systemic_penalty_c: T,
    pub idiosyncratic_vol_sigma: T,
    pub common_noise_corr_rho0: T,
    pub distress_barrier_d: T,
    pub horizon_t: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarmonaDelarueMeanFieldSystemicReport<T: Real = f64> {
    pub riccati_equilibrium_eta_t0: T,
    pub effective_closed_loop_mean_reversion: T,
    pub optimal_interbank_lending_rate: T,
    pub stationary_cross_sectional_variance: T,
    pub uncorrelated_no_flocking_variance: T,
    pub systemic_default_probability: T,
    pub mean_field_value_function_cost: T,
    pub price_of_anarchy_welfare_wedge: T,
}
pub fn solve_carmona_delarue_mean_field_systemic_interbank_game<T: Real>(
    s: &CarmonaDelarueMeanFieldSystemicSpec<T>,
) -> CarmonaDelarueMeanFieldSystemicReport<T> {
    let aq = s.interbank_mean_reversion_a + s.control_quadratic_penalty_q;
    let one_m_rho2 =
        (T::one() - s.common_noise_corr_rho0 * s.common_noise_corr_rho0).max_val(T::from_f64(1e-6));
    let disc = (aq * aq
        + one_m_rho2
            * (s.systemic_risk_preference_epsilon
                - s.control_quadratic_penalty_q * s.control_quadratic_penalty_q))
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let eta_plus = (-aq + disc) / one_m_rho2;
    let eta_minus = (-aq - disc) / one_m_rho2;
    let e_2dt = (-T::from_f64(2.0) * disc * s.horizon_t).exp();
    let c_term = s.terminal_systemic_penalty_c;
    let num = eta_plus * (c_term - eta_minus) - eta_minus * (c_term - eta_plus) * e_2dt;
    let den = (c_term - eta_minus) - (c_term - eta_plus) * e_2dt;
    let eta = num / den.max_val(T::from_f64(1e-12));
    let closed = s.interbank_mean_reversion_a + s.control_quadratic_penalty_q + one_m_rho2 * eta;
    let lending =
        -(s.control_quadratic_penalty_q + one_m_rho2 * eta) * s.initial_log_reserve_spread;
    let sigma2 = s.idiosyncratic_vol_sigma * s.idiosyncratic_vol_sigma;
    let var_unc = sigma2
        / (T::from_f64(2.0)
            * s.interbank_mean_reversion_a
                .abs()
                .max_val(T::from_f64(1e-8)));
    let stat_var =
        sigma2 * one_m_rho2 / (T::from_f64(2.0) * closed.abs().max_val(T::from_f64(1e-8)));
    let var = stat_var * (T::one() - (-T::from_f64(2.0) * closed * s.horizon_t).exp())
        + sigma2 * s.common_noise_corr_rho0 * s.common_noise_corr_rho0 * s.horizon_t;
    let mean_t = s.initial_log_reserve_spread * (-closed * s.horizon_t).exp();
    let z = (s.distress_barrier_d - mean_t) / var.max_val(T::from_f64(1e-12)).sqrt();
    let pd = z.norm_cdf();
    CarmonaDelarueMeanFieldSystemicReport {
        riccati_equilibrium_eta_t0: eta,
        effective_closed_loop_mean_reversion: closed,
        optimal_interbank_lending_rate: lending,
        stationary_cross_sectional_variance: stat_var,
        uncorrelated_no_flocking_variance: var_unc,
        systemic_default_probability: pd.max_val(T::zero()).min_val(T::one()),
        mean_field_value_function_cost: eta
            * s.initial_log_reserve_spread
            * s.initial_log_reserve_spread
            + var,
        price_of_anarchy_welfare_wedge: s.systemic_risk_preference_epsilon * var,
    }
}
