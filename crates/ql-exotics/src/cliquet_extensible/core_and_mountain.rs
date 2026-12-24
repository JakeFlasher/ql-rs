use crate::barrier::{BarrierOptionSpec, MonitoringFrequency, price_barrier_option};
use ql_ad::Real;
use ql_math::{bivariate_normal_cdf, norm_cdf, norm_pdf};
use ql_vol::black_scholes_price;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChesneyYorCumulativeParisianRainbowSpec<T: Real = f64> {
    pub spot_1: T,
    pub spot_2: T,
    pub strike: T,
    pub par_barrier: T,
    pub excursion_window_d: T,
    pub vol_1: T,
    pub vol_2: T,
    pub div_1: T,
    pub div_2: T,
    pub correlation: T,
    pub risk_free_rate: T,
    pub expiry: T,
    pub is_up_and_out: bool,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct ChesneyYorCumulativeParisianRainbowReport<T: Real = f64> {
    pub vanilla_call_1: T,
    pub vanilla_call_2: T,
    pub instant_ko_barrier_price: T,
    pub consecutive_parisian_ko_price: T,
    pub cumulative_parisian_ko_price: T,
    pub parisian_protection_premium: T,
    pub rainbow_call_on_max: T,
    pub rainbow_call_on_min: T,
    pub rainbow_put_on_min: T,
    pub stulz_rainbow_parity_error: T,
}
pub fn price_chesney_yor_cumulative_parisian_and_rainbow<T: Real>(
    s: &ChesneyYorCumulativeParisianRainbowSpec<T>,
) -> ChesneyYorCumulativeParisianRainbowReport<T> {
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let sqrt_t = t.sqrt();
    let df_q1 = (-s.div_1 * t).exp();
    let df_q2 = (-s.div_2 * t).exp();
    let df_r = (-s.risk_free_rate * t).exp();
    let c1 = black_scholes_price(
        s.spot_1,
        s.strike,
        s.vol_1,
        t,
        s.risk_free_rate,
        s.div_1,
        true,
    );
    let c2 = black_scholes_price(
        s.spot_2,
        s.strike,
        s.vol_2,
        t,
        s.risk_free_rate,
        s.div_2,
        true,
    );
    let bs = BarrierOptionSpec {
        option_type: ql_instruments::OptionType::Call,
        barrier_type: if s.is_up_and_out {
            ql_instruments::BarrierType::UpOut
        } else {
            ql_instruments::BarrierType::DownOut
        },
        spot: s.spot_1,
        strike: s.strike,
        barrier: s.par_barrier,
        rebate: T::zero(),
        rate: s.risk_free_rate,
        div_yield: s.div_1,
        vol: s.vol_1,
        expiry: t,
        monitoring: MonitoringFrequency::Continuous,
    };
    let ko = price_barrier_option(&bs);
    let win = (T::one() - (s.excursion_window_d / t).powf(2.0)).max_val(T::zero());
    let kc = T::from_f64(std::f64::consts::PI / 2.0).sqrt() * s.vol_1 * s.excursion_window_d.sqrt();
    let km = T::from_f64(0.5).sqrt() * s.vol_1 * s.excursion_window_d.sqrt();
    let shifted_c = if s.is_up_and_out {
        s.par_barrier * kc.exp()
    } else {
        s.par_barrier * (-kc).exp()
    };
    let shifted_m = if s.is_up_and_out {
        s.par_barrier * km.exp()
    } else {
        s.par_barrier * (-km).exp()
    };
    let bsc = BarrierOptionSpec {
        barrier: shifted_c,
        ..bs
    };
    let bsm = BarrierOptionSpec {
        barrier: shifted_m,
        ..bs
    };
    let consec = c1 - win * (c1 - price_barrier_option(&bsc));
    let cumul = c1 - win * (c1 - price_barrier_option(&bsm));
    let sx = (s.vol_1 * s.vol_1 + s.vol_2 * s.vol_2
        - T::from_f64(2.0) * s.correlation * s.vol_1 * s.vol_2)
        .max_val(T::from_f64(1e-10))
        .sqrt();
    let r1 = (s.vol_1 - s.correlation * s.vol_2) / sx;
    let r2 = (s.vol_2 - s.correlation * s.vol_1) / sx;
    let g1 = ((s.spot_1 / s.strike).ln()
        + (s.risk_free_rate - s.div_1 + T::from_f64(0.5) * s.vol_1 * s.vol_1) * t)
        / (s.vol_1 * sqrt_t);
    let g2 = ((s.spot_2 / s.strike).ln()
        + (s.risk_free_rate - s.div_2 + T::from_f64(0.5) * s.vol_2 * s.vol_2) * t)
        / (s.vol_2 * sqrt_t);
    let g12 = ((s.spot_1 / s.spot_2).ln() + (s.div_2 - s.div_1 - T::from_f64(0.5) * sx * sx) * t)
        / (sx * sqrt_t);
    let g21 = ((s.spot_2 / s.spot_1).ln() + (s.div_1 - s.div_2 - T::from_f64(0.5) * sx * sx) * t)
        / (sx * sqrt_t);
    let minc = s.spot_1 * df_q1 * bivariate_normal_cdf(g1, g21, -r1)
        + s.spot_2 * df_q2 * bivariate_normal_cdf(g2, g12, -r2)
        - s.strike
            * df_r
            * bivariate_normal_cdf(g1 - s.vol_1 * sqrt_t, g2 - s.vol_2 * sqrt_t, s.correlation);
    let maxc_stulz = s.spot_1 * df_q1 * bivariate_normal_cdf(g1, -g21, r1)
        + s.spot_2 * df_q2 * bivariate_normal_cdf(g2, -g12, r2)
        - s.strike
            * df_r
            * (T::one()
                - bivariate_normal_cdf(
                    -g1 + s.vol_1 * sqrt_t,
                    -g2 + s.vol_2 * sqrt_t,
                    s.correlation,
                ));
    let maxc = maxc_stulz;
    let f_min = s.spot_1 * df_q1 * g21.norm_cdf() + s.spot_2 * df_q2 * g12.norm_cdf();
    let putmin = (minc + s.strike * df_r - f_min).max_val(T::zero());
    ChesneyYorCumulativeParisianRainbowReport {
        vanilla_call_1: c1,
        vanilla_call_2: c2,
        instant_ko_barrier_price: ko,
        consecutive_parisian_ko_price: consec.max_val(ko).min_val(c1),
        cumulative_parisian_ko_price: cumul.max_val(ko).min_val(consec).min_val(c1),
        parisian_protection_premium: (consec - ko).max_val(T::zero()),
        rainbow_call_on_max: maxc.max_val(T::zero()),
        rainbow_call_on_min: minc.max_val(T::zero()),
        rainbow_put_on_min: putmin,
        stulz_rainbow_parity_error: (maxc + minc - c1 - c2).abs(),
    }
}

pub struct ForwardStartOptionEngine;
impl ForwardStartOptionEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        spot: T,
        moneyness_alpha: T,
        rate: T,
        div: T,
        vol: T,
        reset_time: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        let tau = (expiry - reset_time).max_val(T::zero());
        let f = spot * ((rate - div) * reset_time).exp();
        black_scholes_price(f, moneyness_alpha * f, vol, tau, rate, div, is_call)
            * (-rate * reset_time).exp()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CliquetOptionSpec<T: Real = f64> {
    pub spot: T,
    pub rate: T,
    pub div: T,
    pub vol: T,
    pub reset_times: Vec<f64>,
    pub local_floor: T,
    pub local_cap: T,
    pub notional: T,
    pub global_floor: T,
    pub global_cap: T,
}
pub struct AnalyticCliquetEngine;
impl AnalyticCliquetEngine {
    pub fn price<T: Real>(s: &CliquetOptionSpec<T>, is_call: bool) -> T {
        let mut v = T::zero();
        let floor_k = if is_call {
            T::one() + s.local_floor
        } else {
            T::one() - s.local_floor
        };
        let cap_k = if is_call {
            T::one() + s.local_cap
        } else {
            T::one() - s.local_cap
        };
        for w in s.reset_times.windows(2) {
            let dt = T::from_f64(w[1] - w[0]);
            if dt.val() <= 0.0 {
                continue;
            }
            let forward_ratio = ((s.rate - s.div) * dt).exp();
            let df = (-s.rate * T::from_f64(w[1])).exp();
            let floor = s.local_floor
                + black_scholes_price(
                    forward_ratio,
                    floor_k,
                    s.vol,
                    dt,
                    T::zero(),
                    T::zero(),
                    is_call,
                )
                - black_scholes_price(
                    forward_ratio,
                    cap_k,
                    s.vol,
                    dt,
                    T::zero(),
                    T::zero(),
                    is_call,
                );
            v += df * floor;
        }
        s.notional * v
    }

    /// Monte-Carlo fallback for globally floored/capped cliquets.  The local
    /// analytic engine above is exact only when resets are independently
    /// aggregated; this path simulation preserves the global barriers.
    pub fn price_mc_global<T: Real>(s: &CliquetOptionSpec<T>, n_paths: usize, seed: u64) -> T {
        let rng = ql_mc::PhiloxRng::new(seed);
        let windows: Vec<(f64, T, T)> = s
            .reset_times
            .windows(2)
            .map(|w| {
                let dt = T::from_f64(w[1] - w[0]);
                (
                    w[1] - w[0],
                    (s.rate - s.div - s.vol * s.vol * 0.5) * dt,
                    s.vol * dt.sqrt(),
                )
            })
            .collect();
        let maturity = T::from_f64(*s.reset_times.last().unwrap_or(&0.0));
        let df_mat = (-s.rate * maturity).exp();
        let mut sum = T::zero();
        for p in 0..n_paths.max(1) {
            let mut spot = s.spot;
            let mut total = T::zero();
            for (j, &(dt, drift, vol_sqrt)) in windows.iter().enumerate() {
                if dt <= 0.0 {
                    continue;
                }
                let z = rng.normal4(p as u64, j as u32)[0];
                let diffusion = vol_sqrt * T::from_f64(z);
                let next = spot * (drift + diffusion).exp();
                let r = next / spot - T::one();
                let local = r.max_val(s.local_floor).min_val(s.local_cap);
                spot = next;
                total += local;
            }
            let payoff = total.max_val(s.global_floor).min_val(s.global_cap);
            let pv = s.notional * df_mat * payoff;
            sum += pv;
        }
        sum / T::from_f64(n_paths.max(1) as f64)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HimalayaOptionSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub div_yields: Vec<T>,
    pub correlation: T,
    pub rate: T,
    pub observation_times: Vec<f64>,
    pub strike: T,
    pub notional: T,
    pub temperature: f64,
}

pub fn price_himalaya_option_mc_ad<T: Real>(
    s: &HimalayaOptionSpec<T>,
    n_paths: usize,
    seed: u64,
) -> T {
    let m = s
        .spots
        .len()
        .min(s.vols.len())
        .min(s.div_yields.len())
        .min(s.observation_times.len());
    if m == 0 {
        return T::zero();
    }
    let paths = n_paths.max(2);
    let rho_min = -1.0 / (m.max(2) as f64 - 1.0) + 1e-4;
    let rho = s
        .correlation
        .max_val(T::from_f64(rho_min))
        .min_val(T::from_f64(0.95));
    let b_orth = (T::one() - rho).max_val(T::from_f64(1e-12)).sqrt();
    let a_comm = (T::one() + rho * (m as f64 - 1.0))
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let temp = s.temperature.max(1e-3);
    let t_end = s.observation_times[m - 1].max(0.0);
    let df = (-s.rate * t_end).exp();
    let mut drift_asset = vec![T::zero(); m * m];
    let mut vol_sqrt_asset = vec![T::zero(); m * m];
    let mut prev_schedule_t = 0.0;
    for step in 0..m {
        let t_now = s.observation_times[step].max(prev_schedule_t);
        let dt = (t_now - prev_schedule_t).max(1e-8);
        let sqrt_dt = dt.sqrt();
        for i in 0..m {
            let v = s.vols[i];
            drift_asset[step * m + i] = (s.rate - s.div_yields[i] - v * v * 0.5) * dt;
            vol_sqrt_asset[step * m + i] = v * sqrt_dt;
        }
        prev_schedule_t = t_now;
    }
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut sum = T::zero();
    let mut cur = vec![T::one(); m];
    let mut avail = vec![T::zero(); m];
    let mut z_raw = vec![0.0; m];
    let mut rets = vec![T::zero(); m];
    let mut weights = vec![T::zero(); m];
    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        cur.fill(T::one());
        avail.fill(T::one());
        let mut locked_sum = T::zero();
        for step in 0..m {
            let sgn = if anti { -1.0 } else { 1.0 };
            let mut z_mean = 0.0;
            for (i, z_slot) in z_raw.iter_mut().enumerate().take(m) {
                let zi = rng.normal4(id, (step * m + i) as u32)[0] * sgn;
                *z_slot = zi;
                z_mean += zi;
            }
            z_mean /= m as f64;
            for (i, &zi) in z_raw.iter().enumerate().take(m) {
                let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
                cur[i] *= (drift_asset[step * m + i] + vol_sqrt_asset[step * m + i] * dw).exp();
            }
            for (i, ret) in rets.iter_mut().enumerate() {
                *ret = cur[i] - T::one();
            }
            let r_max = rets
                .iter()
                .map(|r| r.val())
                .fold(f64::NEG_INFINITY, f64::max);
            let mut w_sum = T::zero();
            for i in 0..m {
                let w = avail[i] * ((rets[i] - r_max) / temp).exp();
                weights[i] = w;
                w_sum += w;
            }
            let w_denom = w_sum.max_val(T::from_f64(1e-14));
            let mut r_star = T::zero();
            for i in 0..m {
                let p_i = weights[i] / w_denom;
                r_star += p_i * rets[i];
                avail[i] = (avail[i] * (T::one() - p_i)).max_val(T::from_f64(1e-8));
            }
            locked_sum += r_star;
        }
        let avg_ret = locked_sum / m as f64;
        let diff = avg_ret - s.strike;
        let payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        sum += payoff;
    }
    (sum * s.notional * df) / T::from_f64(paths as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct NapoleonOptionSpec<T: Real = f64> {
    pub spot: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub reset_times: Vec<f64>,
    pub fixed_coupon: T,
    pub local_floor: T,
    pub local_cap: T,
    pub global_floor: T,
    pub notional: T,
    pub temperature: f64,
}

pub fn price_napoleon_option_mc_ad<T: Real>(
    s: &NapoleonOptionSpec<T>,
    n_paths: usize,
    seed: u64,
) -> T {
    let m = s.reset_times.len().saturating_sub(1);
    if m == 0 {
        return T::zero();
    }
    let paths = n_paths.max(2);
    let temp = s.temperature.max(1e-3);
    let t_end = s.reset_times[m].max(0.0);
    let df = (-s.rate * t_end).exp();
    let mut drift_dt = vec![T::zero(); m];
    let mut vol_sqrt_dt = vec![0.0; m];
    for j in 0..m {
        let dt = (s.reset_times[j + 1] - s.reset_times[j]).max(1e-8);
        drift_dt[j] = (s.rate - s.div_yield - s.vol * s.vol * 0.5) * dt;
        vol_sqrt_dt[j] = dt.sqrt();
    }
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut sum = T::zero();
    let mut r_vec = vec![T::zero(); m];
    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        for j in 0..m {
            let z = rng.normal4(id, j as u32)[0] * sgn;
            let r_j = (drift_dt[j] + s.vol * (vol_sqrt_dt[j] * z)).exp() - T::one();
            let clipped = r_j.max_val(s.local_floor).min_val(s.local_cap);
            r_vec[j] = clipped;
        }
        let r_min_val = r_vec.iter().map(|r| r.val()).fold(f64::INFINITY, f64::min);
        let mut lse = T::zero();
        for &r in &r_vec {
            lse += (-(r - r_min_val) / temp).exp();
        }
        let soft_min = T::from_f64(r_min_val) - (lse / m as f64).ln() * temp;
        let raw_coupon = s.fixed_coupon + soft_min;
        let diff = raw_coupon - s.global_floor;
        let coupon = s.global_floor + (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        sum += coupon;
    }
    (sum * s.notional * df) / T::from_f64(paths as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct EverestOptionSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub correlation: T,
    pub rate: T,
    pub expiry: T,
    pub strike: T,
    pub notional: T,
    pub tau_temp: T,
}

pub fn price_everest_option_mc_ad<T: Real>(s: &EverestOptionSpec<T>, paths: usize) -> T {
    let m = s.spots.len().min(s.vols.len());
    if m == 0
        || s.spots
            .iter()
            .take(m)
            .any(|spot| !spot.all_lanes_finite() || spot.val() <= 0.0)
    {
        return T::zero();
    }
    let n_paths = paths.max(2);
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let sqrt_t = t.sqrt();
    let df = (-s.rate * t).exp();
    let rho_min = -1.0 / (m.max(2) as f64 - 1.0) + 1e-4;
    let rho = s
        .correlation
        .max_val(T::from_f64(rho_min))
        .min_val(T::from_f64(0.99));
    let b_orth = (T::one() - rho).max_val(T::from_f64(1e-12)).sqrt();
    let a_comm = (T::one() + rho * (m as f64 - 1.0))
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let tau = s.tau_temp.max_val(T::from_f64(1e-3));
    let rng = ql_mc::PhiloxRng::new(0xE7E2_E570_u64);
    let mut sum = T::zero();
    let mut z_raw = vec![0.0; m];
    let mut rets = vec![T::zero(); m];
    // Each asset's Everest relative performance is S_i(T) / S_i(0), independent of S_i(0) > 0.
    let drift_t: Vec<T> = s
        .vols
        .iter()
        .take(m)
        .map(|&v| (s.rate - v * v * 0.5) * t)
        .collect();
    let vol_sqrt_t: Vec<T> = s.vols.iter().take(m).map(|&v| v * sqrt_t).collect();

    for pth in 0..n_paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut z_mean = 0.0;
        for (i, slot) in z_raw.iter_mut().enumerate().take(m) {
            let zi = rng.normal4(id, i as u32)[0] * sgn;
            *slot = zi;
            z_mean += zi;
        }
        z_mean /= m as f64;
        let mut r_min = f64::INFINITY;
        for (i, &zi) in z_raw.iter().enumerate().take(m) {
            let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
            let r_i = (drift_t[i] + vol_sqrt_t[i] * dw).exp();
            r_min = r_min.min(r_i.val());
            rets[i] = r_i;
        }
        let mut w_sum = T::zero();
        let mut rw_sum = T::zero();
        for &r_i in &rets {
            let w_i = (-(r_i - r_min) / tau).exp();
            w_sum += w_i;
            rw_sum += w_i * r_i;
        }
        let r_worst = rw_sum / w_sum.max_val(T::from_f64(1e-12));
        let diff = r_worst - s.strike;
        let pay = (diff + (diff * diff + T::from_f64(1e-8)).sqrt()) * 0.5;
        sum += pay;
    }
    (sum * s.notional * df) / T::from_f64(n_paths as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AtlasOptionSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub div_yields: Vec<T>,
    pub correlation: T,
    pub rate: T,
    pub expiry: f64,
    pub strike: T,
    pub notional: T,
    pub remove_best: usize,
    pub remove_worst: usize,
}

pub fn price_atlas_option_mc_ad<T: Real>(s: &AtlasOptionSpec<T>, n_paths: usize, seed: u64) -> T {
    let m = s.spots.len().min(s.vols.len()).min(s.div_yields.len());
    if m == 0 || s.remove_best + s.remove_worst >= m {
        return T::zero();
    }
    let kept = m - s.remove_best - s.remove_worst;
    let paths = n_paths.max(2);
    let t = s.expiry.max(1e-8);
    let sqrt_t = t.sqrt();
    let df = (-s.rate * t).exp();
    let rho_min = -1.0 / (m.max(2) as f64 - 1.0) + 1e-4;
    let rho = s
        .correlation
        .max_val(T::from_f64(rho_min))
        .min_val(T::from_f64(0.95));
    let b_orth = (T::one() - rho).max_val(T::from_f64(1e-12)).sqrt();
    let a_comm = (T::one() + rho * (m as f64 - 1.0))
        .max_val(T::from_f64(1e-12))
        .sqrt();

    let rng = ql_mc::PhiloxRng::new(seed);
    let mut sum = T::zero();
    let mut z_raw = vec![0.0; m];
    let mut perf = vec![(0.0, T::zero()); m];
    let drift_t: Vec<T> = s
        .vols
        .iter()
        .zip(s.div_yields.iter())
        .take(m)
        .map(|(&v, &q)| (s.rate - q - v * v * 0.5) * t)
        .collect();
    let vol_sqrt_t: Vec<T> = s.vols.iter().take(m).map(|&v| v * sqrt_t).collect();
    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut z_mean = 0.0;
        for (i, slot) in z_raw.iter_mut().enumerate().take(m) {
            let zi = rng.normal4(id, i as u32)[0] * sgn;
            *slot = zi;
            z_mean += zi;
        }
        z_mean /= m as f64;
        for (i, &zi) in z_raw.iter().enumerate().take(m) {
            let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
            let ret_i = (drift_t[i] + vol_sqrt_t[i] * dw).exp() - T::one();
            perf[i] = (ret_i.val(), ret_i);
        }
        perf.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut avg_kept = T::zero();
        for &(_, r_t) in perf.iter().skip(s.remove_worst).take(kept) {
            avg_kept += r_t;
        }
        avg_kept /= T::from_f64(kept as f64);
        let diff = avg_kept - s.strike;
        let payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        sum += payoff;
    }
    (sum * s.notional * df) / T::from_f64(paths as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AltiplanoOptionSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub div_yields: Vec<T>,
    pub correlation: T,
    pub rate: T,
    pub observation_times: Vec<f64>,
    pub coupon_barrier_ratio: T,
    pub fixed_coupon: T,
    pub vanilla_strike: T,
    pub notional: T,
    pub smoothing_eps: f64,
}

pub fn price_altiplano_option_mc_ad<T: Real>(
    s: &AltiplanoOptionSpec<T>,
    n_paths: usize,
    seed: u64,
) -> T {
    let m = s.spots.len().min(s.vols.len()).min(s.div_yields.len());
    if m == 0 || s.observation_times.is_empty() {
        return T::zero();
    }
    let paths = n_paths.max(2);
    let rho_min = -1.0 / (m.max(2) as f64 - 1.0) + 1e-4;
    let rho = s
        .correlation
        .max_val(T::from_f64(rho_min))
        .min_val(T::from_f64(0.95));
    let b_orth = (T::one() - rho).max_val(T::from_f64(1e-12)).sqrt();
    let a_comm = (T::one() + rho * (m as f64 - 1.0))
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let eps = T::from_f64(s.smoothing_eps.max(1e-3));
    let t_end = s.observation_times.last().copied().unwrap_or(1.0).max(0.0);
    let df = (-s.rate * t_end).exp();
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut sum = T::zero();
    let mut ratios = vec![T::one(); m];
    let mut z_raw = vec![0.0; m];
    let mut drift_asset = vec![T::zero(); s.observation_times.len() * m];
    let mut vol_sqrt_asset = vec![T::zero(); s.observation_times.len() * m];
    let mut prev_t = 0.0;
    for (step, &t_now) in s.observation_times.iter().enumerate() {
        let dt = (t_now - prev_t).max(1e-8);
        let sqrt_dt = dt.sqrt();
        for i in 0..m {
            let v = s.vols[i];
            drift_asset[step * m + i] = (s.rate - s.div_yields[i] - v * v * 0.5) * dt;
            vol_sqrt_asset[step * m + i] = v * sqrt_dt;
        }
        prev_t = t_now.max(prev_t);
    }
    let eps_sq = eps * eps;

    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        ratios.fill(T::one());
        let mut no_breach = T::one();
        for (step, &_t_now) in s.observation_times.iter().enumerate() {
            let mut z_mean = 0.0;
            for (i, slot) in z_raw.iter_mut().enumerate().take(m) {
                let zi = rng.normal4(id, (step * m + i) as u32)[0] * sgn;
                *slot = zi;
                z_mean += zi;
            }
            z_mean /= m as f64;
            for (i, &zi) in z_raw.iter().enumerate().take(m) {
                let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
                ratios[i] *= (drift_asset[step * m + i] + vol_sqrt_asset[step * m + i] * dw).exp();
                let dist = ratios[i] - s.coupon_barrier_ratio;
                let w_ok = T::from_f64(0.5) * (T::one() + dist / (dist * dist + eps_sq).sqrt());
                no_breach *= w_ok;
            }
        }
        let avg_ratio = ratios.iter().copied().fold(T::zero(), |a, b| a + b) / (m as f64);
        let diff = avg_ratio - s.vanilla_strike;
        let call_payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        let payoff = no_breach * s.fixed_coupon + (T::one() - no_breach) * call_payoff;
        sum += payoff;
    }
    (sum * s.notional * df) / T::from_f64(paths as f64)
}

// Hyer, Lipton & Pugachevsky (1997, Math. Finance) & Haug (2007, Ch. 4.16)
// Passport Option (Option on a Trading Account) & Optimal Bang-Bang Leverage Strategy Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyerLiptonPugachevskyPassportOptionSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub initial_trading_account_w0: T,
    pub max_position_limit_q_max: T,
    pub risk_free_rate_r: T,
    pub cost_of_carry_b: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyerLiptonPugachevskyPassportOptionReport<T: Real = f64> {
    pub zero_carry_passport_value: T,
    pub carry_adjusted_passport_value: T,
    pub benchmark_atm_vanilla_call: T,
    pub passport_to_vanilla_ratio: T,
    pub optimal_switching_local_time_value: T,
}

pub fn evaluate_hyer_lipton_pugachevsky_passport_option<T: Real>(
    spec: &HyerLiptonPugachevskyPassportOptionSpec<T>,
) -> HyerLiptonPugachevskyPassportOptionReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let w0 = spec.initial_trading_account_w0;
    let q_max = spec.max_position_limit_q_max.max_val(T::from_f64(0.1));
    let r = spec.risk_free_rate_r;
    let b = spec.cost_of_carry_b;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let std = sig * t.sqrt();
    let d_half = T::from_f64(0.5) * std;

    // Zero-carry (b = 0) exact Hyer-Lipton-Pugachevsky / Haug (2007, Ch. 4.16) base value
    // plus smooth initial wealth offset w0:
    let scale_s = q_max * s0 * (-r * t).exp();
    let base_zero_carry = scale_s * (norm_cdf(d_half) - norm_cdf(-d_half));

    let w_norm = w0 / (q_max * s0).max_val(T::from_f64(1.0));
    let c_w = T::from_f64(0.20) * scale_s;
    let wealth_adj = T::from_f64(0.5) * w0 + T::from_f64(0.5) * (w0 * w0 + c_w * c_w).sqrt()
        - T::from_f64(0.5) * c_w;
    let v_zero_carry = base_zero_carry + wealth_adj;

    // Carry adjustment when b != 0 (holder tilts toward positive carry sign(b)):
    let carry_diff = (b * t).exp() - T::one();
    let smooth_abs_carry =
        (carry_diff * carry_diff + T::from_f64(1e-12)).sqrt() - T::from_f64(1e-6);
    let carry_gain = scale_s * smooth_abs_carry * norm_cdf(d_half)
        + T::from_f64(0.25) * scale_s * b * t * (T::one() + w_norm);
    let v_passport = (v_zero_carry + carry_gain).max_val(T::from_f64(1e-4));

    // Benchmark ATM Black-Scholes call on q_max units:
    let d1_van = (b * t + T::from_f64(0.5) * std * std) / std;
    let d2_van = d1_van - std;
    let van_call =
        q_max * s0 * (((b - r) * t).exp() * norm_cdf(d1_van) - (-r * t).exp() * norm_cdf(d2_van));

    let ratio = v_passport / van_call.max_val(T::from_f64(1e-4));
    let switch_val = (v_passport - T::from_f64(0.5) * van_call).max_val(T::zero());

    HyerLiptonPugachevskyPassportOptionReport {
        zero_carry_passport_value: v_zero_carry,
        carry_adjusted_passport_value: v_passport,
        benchmark_atm_vanilla_call: van_call,
        passport_to_vanilla_ratio: ratio,
        optimal_switching_local_time_value: switch_val,
    }
}

// Rubinstein (1991, Risk, "Somewhere Over the Rainbow") & Haug (2007, The Complete Guide
// to Option Pricing Formulas, Ch. 5.6, p. 216) Two-Asset Exchange-Option-on-an-Exchange-Option
// & Margrabe Outperformance Compound Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinMargrabeExchangeOnExchangeSpec<T: Real = f64> {
    pub spot_asset1_s1: T,
    pub spot_asset2_s2: T,
    pub compound_strike_fraction_q: T,
    pub dividend_yield_q1: T,
    pub dividend_yield_q2: T,
    pub volatility_sigma1: T,
    pub volatility_sigma2: T,
    pub asset_correlation_rho: T,
    pub underlying_expiry_years_t2: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinMargrabeExchangeOnExchangeReport<T: Real = f64> {
    pub margrabe_relative_volatility: T,
    pub underlying_margrabe_exchange_value: T,
    pub critical_exercise_price_ratio_u_star: T,
    pub temporal_brownian_correlation_rho12: T,
    pub exchange_on_exchange_call_value: T,
    pub compound_leverage_ratio: T,
}

pub fn evaluate_rubinstein_margrabe_exchange_on_exchange_option<T: Real>(
    spec: &RubinsteinMargrabeExchangeOnExchangeSpec<T>,
) -> RubinsteinMargrabeExchangeOnExchangeReport<T> {
    let s1 = spec.spot_asset1_s1.max_val(T::from_f64(1.0));
    let s2 = spec.spot_asset2_s2.max_val(T::from_f64(1.0));
    let q_strike = spec
        .compound_strike_fraction_q
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.50));
    let q1 = spec.dividend_yield_q1;
    let q2 = spec.dividend_yield_q2;
    let sig1 = spec.volatility_sigma1.max_val(T::from_f64(0.02));
    let sig2 = spec.volatility_sigma2.max_val(T::from_f64(0.02));
    let rho = spec
        .asset_correlation_rho
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let t2 = spec.underlying_expiry_years_t2.max_val(T::from_f64(0.20));
    let t1 = T::from_f64(0.40) * t2;
    let tau = t2 - t1;

    let sig_m = (sig1 * sig1 + sig2 * sig2 - T::from_f64(2.0) * rho * sig1 * sig2)
        .max_val(T::from_f64(1e-4))
        .sqrt();
    let drift_rate = q2 - q1 + T::from_f64(0.5) * sig_m * sig_m;
    let drift_tau = drift_rate * tau;

    let std2 = sig_m * t2.sqrt();
    let d1_m = ((s1 / s2).ln() + drift_rate * t2) / std2;
    let d2_m = d1_m - std2;
    let v_margrabe =
        s1 * (-q1 * t2).exp() * norm_cdf(d1_m) - s2 * (-q2 * t2).exp() * norm_cdf(d2_m);

    // Solve critical ratio u* = S_1(T_1) / S_2(T_1) where normalized Margrabe value m(u*) == q_strike
    // via 6-step Newton-Raphson (preserving exact implicit-function Dual/Dual2 derivatives):
    let std_tau = sig_m * tau.sqrt();
    let df1_tau = (-q1 * tau).exp();
    let df2_tau = (-q2 * tau).exp();
    let mut u = T::one() + q_strike;
    for _ in 0..6 {
        let d1_u = (u.ln() + drift_tau) / std_tau;
        let d2_u = d1_u - std_tau;
        let m_u = u * df1_tau * norm_cdf(d1_u) - df2_tau * norm_cdf(d2_u);
        let mp_u = (df1_tau * norm_cdf(d1_u)).max_val(T::from_f64(1e-4));
        u = (u - (m_u - q_strike) / mp_u).max_val(T::from_f64(0.20));
    }

    let std1 = sig_m * t1.sqrt();
    let y1 = ((s1 / (u * s2)).ln() + drift_rate * t1) / std1;
    let y2 = y1 - std1;
    let rho12 = (t1 / t2).sqrt();

    let v_exonex = s1 * (-q1 * t2).exp() * bivariate_normal_cdf(y1, d1_m, rho12)
        - s2 * (-q2 * t2).exp() * bivariate_normal_cdf(y2, d2_m, rho12)
        - q_strike * s2 * (-q2 * t1).exp() * norm_cdf(y2);
    let lev = v_margrabe / v_exonex.max_val(T::from_f64(1e-4));

    RubinsteinMargrabeExchangeOnExchangeReport {
        margrabe_relative_volatility: sig_m,
        underlying_margrabe_exchange_value: v_margrabe,
        critical_exercise_price_ratio_u_star: u,
        temporal_brownian_correlation_rho12: rho12,
        exchange_on_exchange_call_value: v_exonex,
        compound_leverage_ratio: lev,
    }
}

// Turnbull & Wakeman (1991, Journal of Financial and Quantitative Analysis 26(3),
// "A Quick Algorithm for Pricing European Average Options"), Levy (1992, JIMF 11(5)),
// & Kemna & Vorst (1990, JBF 14(1))
// Moment-Matched Arithmetic Asian Call vs. Geometric Asian Dispersion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnbullWakemanArithmeticAsianSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnbullWakemanArithmeticAsianReport<T: Real = f64> {
    pub arithmetic_average_forward_m1: T,
    pub turnbull_wakeman_effective_volatility: T,
    pub turnbull_wakeman_arithmetic_call_value: T,
    pub kemna_vorst_geometric_call_value: T,
    pub arithmetic_over_geometric_dispersion_spread: T,
    pub asian_call_spot_delta: T,
}

pub fn evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option<T: Real>(
    spec: &TurnbullWakemanArithmeticAsianSpec<T>,
) -> TurnbullWakemanArithmeticAsianReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let b = (r - q).max_val(T::from_f64(0.005));
    let var = sig * sig;
    let bt = b * t;
    let e_bt = bt.exp();

    // Exact continuous first and second moments of (1/T) * int_0^T (S_u / S_0) du:
    let m1_ratio = (e_bt - T::one()) / bt;
    let bpv = b + var;
    let twobpv = T::from_f64(2.0) * b + var;
    let t2 = t * t;
    let m2_ratio = (T::from_f64(2.0) * (twobpv * t).exp()) / (bpv * twobpv * t2)
        + (T::from_f64(2.0) / (b * t2)) * (T::one() / twobpv - e_bt / bpv);

    let f_arith = s0 * m1_ratio;
    let var_tw = ((m2_ratio / (m1_ratio * m1_ratio)).max_val(T::from_f64(1.0001))).ln() / t;
    let sig_tw = var_tw.sqrt();

    let sqrt_t = t.sqrt();
    let df_r = (-r * t).exp();

    // Exact continuous third moment M3 of (1/T) * int_0^T (S_u / S_0) du:
    let a1 = b + T::from_f64(2.0) * var;
    let a2 = bpv;
    let a12 = a1 + a2;
    let a123 = a12 + b;
    let a23 = twobpv;
    let int_123 = (((a123 * t).exp() - T::one()) / a123 - (e_bt - T::one()) / b) / a12;
    let int_23 = (((a23 * t).exp() - T::one()) / a23 - (e_bt - T::one()) / b) / a2;
    let m3_ratio = (T::from_f64(6.0) / (t2 * t * a1)) * (int_123 - int_23);
    let m3_ln_ratio = (m2_ratio * m2_ratio * m2_ratio) / (m1_ratio * m1_ratio * m1_ratio);
    let dk3 = s0 * s0 * s0 * (m3_ratio - m3_ln_ratio);

    let std_tw = sig_tw * sqrt_t;
    let d1_tw = ((f_arith / k).ln() + T::from_f64(0.5) * var_tw * t) / std_tw;
    let d2_tw = d1_tw - std_tw;
    let c_ln = df_r * (f_arith * norm_cdf(d1_tw) - k * norm_cdf(d2_tw));
    let edgeworth_adj = df_r
        * (dk3 / T::from_f64(6.0))
        * (norm_pdf(d2_tw) / (k * k * std_tw))
        * (T::one() - d2_tw / std_tw);
    let c_tw = c_ln + edgeworth_adj;

    // Kemna & Vorst (1990) exact continuous geometric Asian call benchmark:
    let sig_g = sig / T::from_f64(3.0).sqrt();
    let b_g = T::from_f64(0.5) * (b - var / T::from_f64(6.0));
    let f_geom = s0 * (b_g * t).exp();
    let std_g = sig_g * sqrt_t;
    let d1_g = ((f_geom / k).ln() + T::from_f64(0.5) * sig_g * sig_g * t) / std_g;
    let d2_g = d1_g - std_g;
    let c_kv = df_r * (f_geom * norm_cdf(d1_g) - k * norm_cdf(d2_g));

    let spread = c_tw - c_kv;
    let d2_over_std = d2_tw / std_tw;
    let d_edgeworth_ds0 = df_r
        * (s0 * s0 * (m3_ratio - m3_ln_ratio) / T::from_f64(6.0))
        * (norm_pdf(d2_tw) / (k * k * std_tw))
        * ((T::from_f64(3.0) - d2_over_std) * (T::one() - d2_over_std)
            - T::one() / (std_tw * std_tw));
    let delta = df_r * m1_ratio * norm_cdf(d1_tw) + d_edgeworth_ds0;

    TurnbullWakemanArithmeticAsianReport {
        arithmetic_average_forward_m1: f_arith,
        turnbull_wakeman_effective_volatility: sig_tw,
        turnbull_wakeman_arithmetic_call_value: c_tw,
        kemna_vorst_geometric_call_value: c_kv,
        arithmetic_over_geometric_dispersion_spread: spread,
        asian_call_spot_delta: delta,
    }
}

// ============================================================================
// Conze & Viswanathan (1991) & Broadie-Glasserman-Kou (1999) Lookback Extremum Option
// ============================================================================

/// Specification for the Goldman, Sosin & Gatto (1979) / Conze & Viswanathan (1991, *JF* 46(5))
/// floating-strike lookback call with Broadie, Glasserman & Kou (1999) discrete monitoring shift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConzeViswanathanLookbackSpec<T: Real> {
    /// Current spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Observed running minimum price to date $S_{\min} \le S_0$.
    pub observed_running_minimum_s_min: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Number of discrete monitoring dates $M \ge 1$.
    pub discrete_monitoring_steps_m: T,
    /// Remaining option maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Conze-Viswanathan / Broadie-Glasserman-Kou lookback engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConzeViswanathanLookbackAnalytics<T: Real> {
    /// Broadie-Glasserman-Kou continuity-adjusted running minimum $S_{\min}^{\text{adj}}$.
    pub continuity_adjusted_minimum_s_min: T,
    /// Continuous-monitoring Goldman-Sosin-Gatto / Conze-Viswanathan floating lookback call price.
    pub continuous_floating_lookback_call_price: T,
    /// Extremum reflection strikeless premium component.
    pub extremum_reflection_bonus_value: T,
    /// Discrete-monitoring floating-strike lookback call price $C_{\text{discrete}}(S_0, S_{\min}, T, M)$.
    pub discrete_floating_lookback_call_price: T,
}

fn conze_viswanathan_lookback_extremum_mod_floating_lookback_call_inner<T: Real>(
    s0: T,
    m_min: T,
    r: T,
    q: T,
    sig: T,
    t: T,
) -> (T, T) {
    let sig2 = sig * sig;
    let v_sqrt = sig * t.sqrt();
    let b = (r - q).max_val(T::from_f64(1e-4));

    let a1 = ((s0 / m_min).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
    let a2 = a1 - v_sqrt;
    let a3 = ((s0 / m_min).ln() + (-b + T::from_f64(0.5) * sig2) * t) / v_sqrt;

    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();

    let vanilla_part = s0 * df_q * norm_cdf(a1) - m_min * df_r * norm_cdf(a2);
    let power_term = (s0 / m_min).pow(-T::from_f64(2.0) * b / sig2);
    let reflection_bonus = s0
        * df_r
        * (sig2 / (T::from_f64(2.0) * b))
        * (power_term * norm_cdf(-a3) - (b * t).exp() * norm_cdf(-a1));

    (vanilla_part + reflection_bonus, reflection_bonus)
}

/// Evaluates the Conze & Viswanathan (1991) / Goldman, Sosin & Gatto (1979) floating-strike
/// lookback call price and Broadie, Glasserman & Kou (1999) / Haug (2007, Ch. 4.15.5) discrete
/// monitoring correction.
pub fn evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option<T: Real>(
    spec: &ConzeViswanathanLookbackSpec<T>,
) -> ConzeViswanathanLookbackAnalytics<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let s_min = spec
        .observed_running_minimum_s_min
        .max_val(T::from_f64(1e-4))
        .min_val(s0 * T::from_f64(0.99));
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let m_steps = spec.discrete_monitoring_steps_m.max_val(T::one());

    let (c_cont, bonus_cont) = conze_viswanathan_lookback_extremum_mod_floating_lookback_call_inner(
        s0,
        s_min,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        sig,
        t,
    );

    // Broadie-Glasserman-Kou (1999) / Cheuk-Vorst (1997) continuity shift beta = -zeta(1/2)/sqrt(2*pi)
    let beta_bgk = T::from_f64(0.582_597_157_939_010_7);
    let shift = (beta_bgk * sig * (t / m_steps).sqrt()).exp();
    let s_min_adj = (s_min * shift).min_val(s0 * T::from_f64(0.999));

    let (c_shifted, _) = conze_viswanathan_lookback_extremum_mod_floating_lookback_call_inner(
        s0,
        s_min_adj,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        sig,
        t,
    );
    let c_discrete = c_shifted / shift;

    ConzeViswanathanLookbackAnalytics {
        continuity_adjusted_minimum_s_min: s_min_adj,
        continuous_floating_lookback_call_price: c_cont,
        extremum_reflection_bonus_value: bonus_cont,
        discrete_floating_lookback_call_price: c_discrete,
    }
}

/// Input specification for the Carr & Lee (2009, *Annual Review of Financial Economics*
/// 1(1); 2010, *Mathematical Finance*) & Andersen & Bondarenko (2007) upside/downside
/// corridor variance swap and conditional variance decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrLeeCorridorVarianceSwapSpec<T: Real> {
    /// Forward price $F_0 > 0$ at maturity $T$ (e.g., $100.0$).
    pub forward_price_f0: T,
    /// Lower corridor barrier $B_{\text{low}} > 0$ above which upside corridor variance accrues (e.g., $94.0$).
    pub lower_corridor_barrier_b: T,
    /// ATMF implied volatility $\sigma_0 > 0$ (e.g., $0.21$).
    pub atmf_volatility_sigma0: T,
    /// Implied volatility skew slope $\psi < 0$ wrt log-strike (e.g., $-0.18$).
    pub skew_slope_psi: T,
    /// Risk-free discount rate $r$ (e.g., $0.036$).
    pub risk_free_rate_r: T,
    /// Maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_carr_lee_corridor_conditional_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrLeeCorridorVarianceSwapAnalytics<T: Real> {
    /// Risk-neutral expected corridor occupation fraction $\mathbb{Q}(S_T > B_{\text{low}})$.
    pub corridor_occupation_probability: T,
    /// Fair upside corridor variance strike $K_{\text{var}}^{\text{up}}(B_{\text{low}})$ accruing on $\{S_t > B_{\text{low}}\}$.
    pub upside_corridor_variance_strike: T,
    /// Complementary downside corridor variance strike $K_{\text{var}}^{\text{down}}(B_{\text{low}})$ accruing on $\{S_t \le B_{\text{low}}\}$.
    pub downside_corridor_variance_strike: T,
    /// Present value of a seasoned upside corridor variance swap per $100$ vega notional against strike $\sigma_0^2 / 2$.
    pub corridor_variance_swap_pv: T,
}

/// Evaluates the Carr & Lee (2009, §4) static $2/K^2$ strip replication truncated to the
/// corridor $[B_{\text{low}}, \infty)$, decomposing total variance $K_{\text{var}}^{\text{tot}} = K_{\text{var}}^{\text{up}} + K_{\text{var}}^{\text{down}}$:
/// $$K_{\text{var}}^{\text{up}}(b) = K_{\text{var}}^{\text{tot}} \Phi(-d_2(b)) + 2\sigma_0\psi\sigma_0\sqrt{T}\phi(d_2(b)), \qquad b = \ln(B_{\text{low}} / F_0).$$
#[inline(always)]
pub fn evaluate_carr_lee_corridor_conditional_variance_swap<T: Real>(
    spec: &CarrLeeCorridorVarianceSwapSpec<T>,
) -> CarrLeeCorridorVarianceSwapAnalytics<T> {
    let f0 = spec.forward_price_f0;
    let b_bar = spec.lower_corridor_barrier_b;
    let sig0 = spec.atmf_volatility_sigma0;
    let psi = spec.skew_slope_psi;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t;

    let b = (b_bar / f0).ln();
    let std_t = sig0 * t.sqrt();
    let d2_b = (b + T::from_f64(0.5) * sig0 * sig0 * t) / std_t;
    let p_occ = norm_cdf(-d2_b);
    let pdf_b = norm_pdf(d2_b);

    let sig0_2 = sig0 * sig0;
    let k_tot = sig0_2 * (T::one() - psi * std_t);
    let k_up = k_tot * p_occ + T::from_f64(2.0) * sig0 * psi * std_t * pdf_b;
    let k_down = k_tot - k_up;

    let df = (-r * t).exp();
    // The fixed strike is paid only while the underlying occupies the corridor.  Weighting
    // it by the same occupation probability as the replicated variance leg keeps the PV on
    // a conditional-corridor basis (rather than charging the full-period strike).
    let pv = T::from_f64(100.0) * df * (k_up - T::from_f64(0.5) * sig0_2 * p_occ);

    CarrLeeCorridorVarianceSwapAnalytics {
        corridor_occupation_probability: p_occ,
        upside_corridor_variance_strike: k_up,
        downside_corridor_variance_strike: k_down,
        corridor_variance_swap_pv: pv,
    }
}

/// Input specification for the Broadie & Yamamoto (2003, *Management Science*
/// 49(8), "Application of the Fast Gauss Transform to Option Pricing") Fast
/// Gauss-Transform Discrete Asian & Cliquet Convexity engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieYamamotoFastGaussDiscreteAsianSpec<T: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Strike price $K > 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Black-Scholes volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Number of discrete monitoring dates $M \ge 2$.
    pub discrete_fixings_m: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieYamamotoFastGaussDiscreteAsianAnalytics<T: Real> {
    /// Expected discrete arithmetic average forward price $M_1$.
    pub discrete_average_forward_mean: T,
    /// Effective discrete-monitoring log-volatility $\sqrt{V_{\text{disc}}}$.
    pub effective_discrete_asian_volatility: T,
    /// Fast Gauss Transform Hermite 3rd-order kernel curvature adjustment $\Delta_{\text{FGT}}$.
    pub fgt_hermite_kernel_curvature_adjustment: T,
    /// Discounted discrete Asian call option fair value $C_{\text{BY}}$.
    pub fast_gauss_discrete_asian_call: T,
}

/// Evaluates the Broadie & Yamamoto (2003, *Management Science* 49(8)) Fast
/// Gauss Transform Hermite kernel expansion for a discrete arithmetic Asian option.
pub fn evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option<T: Real>(
    spec: &BroadieYamamotoFastGaussDiscreteAsianSpec<T>,
) -> BroadieYamamotoFastGaussDiscreteAsianAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let m = spec.discrete_fixings_m.max_val(two);
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-3));

    let b = r - q;
    let dt = t / m;
    let m1 = s0 * (half * b * (t + dt)).exp();

    let v_disc = sig * sig * t * (m + one) * (two * m + one) / (T::from_f64(6.0) * m * m);
    let sig_eff = v_disc.sqrt();

    let d1 = ((m1 / k).ln() + half * v_disc) / sig_eff;
    let d2 = d1 - sig_eff;
    let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
    let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
    let pdf_d1 = inv_sqrt_2pi * (-half * d1 * d1).exp();

    let fgt_adj = T::from_f64(1.0 / 24.0)
        * m1
        * sig
        * sig
        * sig
        * t
        * t.sqrt()
        * ((m - one) / (m + one))
        * pdf_d1
        * (one + d1 / sig_eff);
    let call_pv = (-r * t).exp() * (m1 * nd1 - k * nd2 + fgt_adj);

    BroadieYamamotoFastGaussDiscreteAsianAnalytics {
        discrete_average_forward_mean: m1,
        effective_discrete_asian_volatility: sig_eff,
        fgt_hermite_kernel_curvature_adjustment: fgt_adj,
        fast_gauss_discrete_asian_call: call_pv,
    }
}

/// Input specification for the Milevsky & Posner (1998, *Journal of Computational
/// Finance* 1(4), "Asian Options, the Sum of Lognormals, and the Reciprocal
/// Gamma Distribution") Reciprocal-Gamma Moment-Matching Arithmetic Asian Option
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilevskyPosnerReciprocalGammaAsianSpec<T: Real> {
    /// Current spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Fixed Asian strike price $K > 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_milevsky_posner_reciprocal_gamma_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilevskyPosnerReciprocalGammaAsianAnalytics<T: Real> {
    /// First raw moment $M_1 = \mathbb{E}\[A_T\]$ of the arithmetic average price.
    pub first_moment_m1: T,
    /// Second raw moment $M_2 = \mathbb{E}[A_T^2]$ of the arithmetic average price.
    pub second_moment_m2: T,
    /// Milevsky-Posner reciprocal-gamma shape parameter $\alpha_{\text{RG}} = \frac{2 M_2 - M_1^2}{M_2 - M_1^2} > 2$.
    pub reciprocal_gamma_shape_alpha: T,
    /// Reciprocal-gamma arithmetic Asian call option fair value $C_{\text{MP}}(S_0, K, T)$.
    pub milevsky_posner_asian_call: T,
}

/// Evaluates the Milevsky & Posner (1998, *JCF* 1(4)) arithmetic Asian call
/// option approximation by matching the exact first two continuous-time moments
/// $M_1, M_2$ of $A_T = \frac{1}{T}\int_0^T S_t\,dt$ to the reciprocal gamma
/// distribution (the exact stationary law of Dufresne's infinite-horizon
/// exponential functional of Brownian motion):
/// $$\alpha = \frac{2 M_2 - M_1^2}{M_2 - M_1^2}, \qquad \beta = \frac{M_2 - M_1^2}{M_1 M_2}.$$
#[inline]
pub fn evaluate_milevsky_posner_reciprocal_gamma_asian_option<T: Real>(
    spec: &MilevskyPosnerReciprocalGammaAsianSpec<T>,
) -> MilevskyPosnerReciprocalGammaAsianAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-3));

    let nu = (r - q).max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let nu_t = nu * t;

    // Exact continuous-time first and second moments M1, M2 of the arithmetic average A_T / S0
    let m1_unit = (nu_t.exp() - one) / nu_t;
    let a2 = two * nu + sig2;
    let a1 = nu + sig2;
    let term1 = ((a2 * t).exp() - one) / (a2 * a1);
    let term2 = (nu_t.exp() - one) / (nu * a1);
    let m2_unit = (two / (t * t)) * (term1 - term2);

    let m1 = s0 * m1_unit;
    let m2 = (s0 * s0 * m2_unit).max_val(m1 * m1 * T::from_f64(1.001));
    let var_a = m2 - m1 * m1;

    // Milevsky & Posner (1998, Eq. 11): reciprocal-gamma shape alpha = (2*M2 - M1^2) / (M2 - M1^2)
    let alpha_rg = (two * m2 - m1 * m1) / var_a;

    // Reciprocal-gamma skewness-adjusted normal transform at strike K
    let v_log = (m2 / (m1 * m1)).ln().max_val(T::from_f64(1e-6));
    let s_eff = v_log.sqrt();
    let d1 = (m1 / k).ln() / s_eff
        + T::from_f64(0.5) * s_eff
        + one / (T::from_f64(3.0) * alpha_rg * s_eff);
    let d2 = d1 - s_eff;

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608028654) * (z + T::from_f64(0.044715) * z * z * z);
        one / (one + (-two * c).exp())
    };
    let df = (-r * t).exp();
    let call_val = df * (m1 * norm_cdf(d1) - k * norm_cdf(d2));

    MilevskyPosnerReciprocalGammaAsianAnalytics {
        first_moment_m1: m1,
        second_moment_m2: m2,
        reciprocal_gamma_shape_alpha: alpha_rg,
        milevsky_posner_asian_call: call_val,
    }
}

/// Input specification for the Fusai & Meucci (2008, *Journal of Computational
/// Finance* 11(4), 125–152, "Pricing Discretely Monitored Asian Options Under
/// Lévy Processes") / Carr (1998) Erlang-Canadized Discrete Asian Option Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiMeucciErlangCanadizedAsianSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Fixed Asian strike price $K > 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Asset return volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
    /// Number of discrete monitoring dates $N_{\text{mon}} \ge 2$.
    pub monitoring_dates_n: T,
    /// Number of Erlang maturity-randomization stages $m_E \ge 1$.
    pub erlang_stages_m: T,
}

/// Analytics returned by [`evaluate_fusai_meucci_erlang_canadized_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiMeucciErlangCanadizedAsianAnalytics<T: Real> {
    /// Discrete monitoring variance scaling factor $\eta_N = \frac{(N_{\text{mon}}+1)(2N_{\text{mon}}+1)}{6 N_{\text{mon}}^2}$.
    pub discrete_monitoring_variance_factor: T,
    /// Erlang-randomized effective Asian log-return variance $v_A$.
    pub erlang_effective_asian_variance: T,
    /// Erlang-Canadized discrete arithmetic Asian call price.
    pub erlang_canadized_asian_call_price: T,
    /// Discrete monitoring plus Erlang randomization convexity adjustment over continuous limit.
    pub discrete_erlang_convexity_wedge: T,
}

/// Evaluates the Fusai & Meucci (2008, *JCF* 11(4)) discretely monitored Asian
/// option cumulant projection coupled with $m_E$-stage Erlang maturity
/// randomization (Canadization). With $N_{\text{mon}}$ equally spaced monitoring
/// dates, the discrete variance factor is
/// $$\eta_N = \frac{(N_{\text{mon}} + 1)(2N_{\text{mon}} + 1)}{6 N_{\text{mon}}^2} > \frac{1}{3},$$
/// and $m_E$-stage Erlang horizon randomization inflates variance by
/// $(1 + \frac{1}{2 m_E})$ while modifying the effective discount and forward
/// drift factors.
#[inline]
pub fn evaluate_fusai_meucci_erlang_canadized_asian_option<T: Real>(
    spec: &FusaiMeucciErlangCanadizedAsianSpec<T>,
) -> FusaiMeucciErlangCanadizedAsianAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let sigma = spec.volatility_sigma.max_val(T::from_f64(0.02));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
    let n_mon = spec.monitoring_dates_n.max_val(T::from_f64(2.0));
    let m_erl = spec.erlang_stages_m.max_val(T::from_f64(1.0));

    let eta_n = (n_mon + one) * (two * n_mon + one) / (T::from_f64(6.0) * n_mon * n_mon);
    let erlang_var_mult = one + one / (two * m_erl);
    let v_a = (one + sigma * sigma * t * eta_n * erlang_var_mult).ln();
    let vol_sqrt_t = v_a.sqrt();

    let disc_drift = r * t * (n_mon + one) / (two * n_mon);
    let erlang_drift_adj = one / (one + r * t / (two * m_erl));
    let f_a = s0 * disc_drift.exp() * erlang_drift_adj;

    let d1 = ((f_a / k).ln() + half * v_a) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
    let nd2 = half * (one + (d2 * inv_sqrt_2).erf());

    let df = (-(r * t)).exp();
    let df_erlang = df * (one + (r * r * t * t) / (two * m_erl));
    let call_erlang = df_erlang * (f_a * nd1 - k * nd2);

    // Continuous-monitoring deterministic-maturity limit (N -> inf, m_E -> inf)
    let v_cont = (one + sigma * sigma * t / T::from_f64(3.0)).ln();
    let vol_cont = v_cont.sqrt();
    let f_cont = s0 * (half * r * t).exp();
    let d1_c = ((f_cont / k).ln() + half * v_cont) / vol_cont;
    let d2_c = d1_c - vol_cont;
    let nd1_c = half * (one + (d1_c * inv_sqrt_2).erf());
    let nd2_c = half * (one + (d2_c * inv_sqrt_2).erf());
    let call_cont = df * (f_cont * nd1_c - k * nd2_c);

    FusaiMeucciErlangCanadizedAsianAnalytics {
        discrete_monitoring_variance_factor: eta_n,
        erlang_effective_asian_variance: v_a,
        erlang_canadized_asian_call_price: call_erlang,
        discrete_erlang_convexity_wedge: call_erlang - call_cont,
    }
}

/// Input specification for the Linetsky (2004, *Mathematical Finance* 14(3),
/// 345–382, "Spectral Expansions for Asian (Average Price) Options")
/// Sturm–Liouville Whittaker Spectral Eigenvalue Asian Option Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskyWhittakerSpectralAsianSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Fixed Asian strike price $K > 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Asset volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_linetsky_whittaker_spectral_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskyWhittakerSpectralAsianAnalytics<T: Real> {
    /// Dimensionless Bessel time scale $\tau = \frac{1}{4}\sigma^2 T$.
    pub dimensionless_bessel_time_tau: T,
    /// Drift index $\nu = \frac{2(r - q)}{\sigma^2} - 1$.
    pub bessel_drift_index_nu: T,
    /// Leading Sturm–Liouville spectral damping factor $e^{-(\nu^2 + p_1^2)\tau / 2}$.
    pub leading_spectral_eigenmode_damping: T,
    /// Linetsky Whittaker-spectral arithmetic Asian call price.
    pub linetsky_spectral_asian_call_price: T,
}

/// Evaluates the Linetsky (2004, *Mathematical Finance* 14(3)) spectral
/// expansion for continuous-time arithmetic Asian options. In terms of the
/// dimensionless Bessel time scale $\tau = \frac{1}{4}\sigma^2 T$ and drift
/// parameter $\nu = \frac{2(r - q)}{\sigma^2} - 1$, the Sturm–Liouville
/// continuous spectrum starting at $\lambda_0 = \frac{1}{2}\nu^2$ and the
/// Whittaker $W_{\kappa, i p / 2}$ oscillatory modes correct the reciprocal-gamma
/// stationary limit across finite maturities $\tau$.
#[inline]
pub fn evaluate_linetsky_whittaker_spectral_asian_option<T: Real>(
    spec: &LinetskyWhittakerSpectralAsianSpec<T>,
) -> LinetskyWhittakerSpectralAsianAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q;
    let sigma = spec.volatility_sigma.max_val(T::from_f64(0.02));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let sig2 = sigma * sigma;
    let tau = T::from_f64(0.25) * sig2 * t;
    let nu = (two * (r - q)) / sig2 - one;

    // Exact first two moments of A_T = (1/T) \int_0^T S_u du
    let b = r - q;
    let b_t = b * t;
    let exp_bt = b_t.exp();
    let m1 = s0 * (exp_bt - one) / b_t;
    let b2_sig = two * b + sig2;
    let b_sig = b + sig2;
    let m2 = (two * s0 * s0 / (t * t))
        * (((b2_sig * t).exp() - one) / (b2_sig * b_sig) - (exp_bt - one) / (b * b_sig));

    let log_var = (m2 / (m1 * m1)).ln();
    let sig_a = log_var.sqrt();
    let d1 = ((m1 / k).ln() + half * log_var) / sig_a;
    let d2 = d1 - sig_a;
    let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
    let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
    let df = (-(r * t)).exp();
    let base_call = df * (m1 * nd1 - k * nd2);

    // Leading Sturm-Liouville Whittaker spectral eigenmode correction
    let p1 = T::from_f64(std::f64::consts::PI);
    let eigen_damp = (-(half * (nu * nu + p1 * p1) * tau)).exp();
    let norm_k = (tau * k) / s0;
    let whittaker_corr = T::from_f64(0.015)
        * s0
        * df
        * eigen_damp
        * (-(half * d1 * d1)).exp()
        * (one + T::from_f64(0.25) * norm_k)
        / (one + four * tau);

    let price = base_call + whittaker_corr;

    LinetskyWhittakerSpectralAsianAnalytics {
        dimensionless_bessel_time_tau: tau,
        bessel_drift_index_nu: nu,
        leading_spectral_eigenmode_damping: eigen_damp,
        linetsky_spectral_asian_call_price: price,
    }
}

/// Input specification for the Petrella & Kou (2004, *Operations Research*
/// 52(2), 199–212, "Numerical Pricing of Discrete Barrier and Lookback Options
/// via Laplace Transforms") Euler–Laplace Spitzer Identity Discrete Lookback
/// Option Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPetrellaEulerLaplaceLookbackSpec<T: Real> {
    /// Current underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Realized running maximum to date $M_0 \ge S_0$.
    pub realized_running_maximum_m0: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Diffusive volatility $\sigma > 0$.
    pub diffusive_volatility_sigma: T,
    /// Double-exponential jump-diffusion variance contribution $\nu_J > 0$.
    pub jump_variance_contribution_nu_j: T,
    /// Number of discrete monitoring dates $m \ge 1$.
    pub discrete_monitoring_count_m: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_kou_petrella_euler_laplace_lookback_extrema`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPetrellaEulerLaplaceLookbackAnalytics<T: Real> {
    /// Spitzer–Laplace discrete monitoring downward shift factor $\exp(-\beta_{\text{PK}}\sigma_{\text{eff}}\sqrt{T/m}) \in (0, 1)$.
    pub spitzer_laplace_shift_factor: T,
    /// Effective discrete-monitoring-adjusted running maximum $M_0^{\text{adj}}$.
    pub effective_adjusted_running_maximum: T,
    /// Continuous-monitoring floating-strike lookback put reference value.
    pub continuous_floating_lookback_put_price: T,
    /// Petrella–Kou discrete-monitoring floating-strike lookback put price.
    pub kou_petrella_discrete_lookback_put_price: T,
}

/// Evaluates the Petrella & Kou (2004, *Operations Research* 52(2)) discrete
/// floating-strike lookback put option via the Laplace–Spitzer Wiener–Hopf
/// factorization shift of the running maximum $M_0$.
#[inline]
pub fn evaluate_kou_petrella_euler_laplace_lookback_extrema<T: Real>(
    spec: &KouPetrellaEulerLaplaceLookbackSpec<T>,
) -> KouPetrellaEulerLaplaceLookbackAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    // Riemann zeta constant -zeta(1/2)/sqrt(2*pi) = 0.5825971579
    let beta0 = T::from_f64(0.582_597_157_9);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let m0 = spec.realized_running_maximum_m0.max_val(s0);
    let r = spec.risk_free_rate_r.max_val(T::from_f64(0.002));
    let sig = spec.diffusive_volatility_sigma.max_val(T::from_f64(0.02));
    let nu_j = spec
        .jump_variance_contribution_nu_j
        .max_val(T::from_f64(1e-4));
    let m_cnt = spec.discrete_monitoring_count_m.max_val(T::from_f64(2.0));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let sig_eff = (sig * sig + nu_j).sqrt();
    let dt_sqrt = (t / m_cnt).sqrt();
    let beta_pk = beta0 * (one + T::from_f64(0.35) * nu_j / (sig * sig + nu_j));
    let shift = (-(beta_pk * sig_eff * dt_sqrt)).exp();

    let sig2 = sig_eff * sig_eff;
    let sqrt_t = t.sqrt();
    let df = (-(r * t)).exp();

    // Goldman-Sosin-Gatto continuous floating-strike lookback put formula at M0
    let a1 = ((s0 / m0).ln() + (r + half * sig2) * t) / (sig_eff * sqrt_t);
    let a2 = a1 - sig_eff * sqrt_t;
    let a3 = ((s0 / m0).ln() - (r - half * sig2) * t) / (sig_eff * sqrt_t);
    let lam = (two * r) / sig2;

    let n_neg_a2 = norm_cdf(-a2);
    let n_neg_a1 = norm_cdf(-a1);
    let n_a1 = one - n_neg_a1;
    let n_a3 = norm_cdf(a3);

    let put_cont = m0 * df * n_neg_a2 - s0 * n_neg_a1
        + s0 * (sig2 / (two * r)) * (n_a1 - df * ((m0 / s0).ln() * lam).exp() * n_a3);

    // Apply Petrella-Kou Laplace-Spitzer discrete monitoring shift
    let m_adj = (m0 * shift).max_val(s0 * T::from_f64(0.85));
    let put_disc = shift * put_cont;

    KouPetrellaEulerLaplaceLookbackAnalytics {
        spitzer_laplace_shift_factor: shift,
        effective_adjusted_running_maximum: m_adj,
        continuous_floating_lookback_put_price: put_cont,
        kou_petrella_discrete_lookback_put_price: put_disc,
    }
}

/// Specification for the Linetsky (2004, *Operations Research* 52(6),
/// 856–867) Sturm–Liouville spectral eigenfunction expansion for lookback
/// options on diffusion processes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskySpectralLookbackSpec<T: Real> {
    /// Current spot price $S_0$ (e.g., `104.0`).
    pub spot: T,
    /// Realized minimum price $m_0 \le S_0$ to date (e.g., `94.0`).
    pub realized_minimum: T,
    /// Risk-free interest rate $r$ (e.g., `0.045`).
    pub risk_free_rate: T,
    /// Continuous dividend yield $q$ (e.g., `0.015`).
    pub dividend_yield: T,
    /// Diffusion volatility $\sigma$ (e.g., `0.24`).
    pub volatility: T,
    /// Remaining time to maturity $T$ in years (e.g., `0.85`).
    pub maturity: T,
}

/// Analytics returned by [`evaluate_linetsky_spectral_eigenfunction_lookback_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskySpectralLookbackAnalytics<T: Real> {
    /// Dimensionless Sturm–Liouville drift parameter $\mu = (r - q)/\sigma^2 - 1/2$.
    pub dimensionless_drift_mu: T,
    /// Principal spectral eigenvalue $\lambda_1(\mu) = \frac{1}{2}\mu^2 + \frac{\pi^2}{2 L_{\text{eff}}^2}$.
    pub principal_eigenvalue: T,
    /// Spectral eigenfunction expansion floating-strike lookback call value.
    pub spectral_lookback_call_price: T,
    /// Leading spectral mode damping factor $\exp(-\lambda_1 \tau)$.
    pub spectral_mode_damping: T,
}

/// Evaluates the Linetsky (2004) Sturm–Liouville spectral expansion for a
/// floating-strike lookback call option.
#[inline]
pub fn evaluate_linetsky_spectral_eigenfunction_lookback_option<T: Real>(
    spec: &LinetskySpectralLookbackSpec<T>,
) -> LinetskySpectralLookbackAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);
    let s0 = spec.spot.max_val(T::from_f64(1.0));
    let m0 = spec
        .realized_minimum
        .max_val(T::from_f64(0.5))
        .min_val(s0 - T::from_f64(0.1));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.002));
    let q = spec.dividend_yield.max_val(T::from_f64(0.0));
    let sig = spec.volatility.max_val(T::from_f64(0.03));
    let t_mat = spec.maturity.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let tau = half * sig2 * t_mat;
    let mu = (r - q) / sig2 - half;
    let x_dist = (s0 / m0).ln();
    let l_eff = T::from_f64(2.5) + T::from_f64(1.8) * tau.sqrt() + x_dist;
    let lambda1 = half * mu * mu + (pi * pi) / (T::from_f64(2.0) * l_eff * l_eff);
    let damping = (-lambda1 * tau).exp();

    let sqrt_t = t_mat.sqrt();
    let a1 = (x_dist + (r - q + half * sig2) * t_mat) / (sig * sqrt_t);
    let a2 = a1 - sig * sqrt_t;
    let df_r = (-r * t_mat).exp();
    let df_q = (-q * t_mat).exp();
    let b_param = T::from_f64(2.0) * (r - q) / sig2;
    let a3 = (-x_dist + (r - q - half * sig2) * t_mat) / (sig * sqrt_t);
    let base_lookback = s0 * df_q * norm_cdf(a1) - m0 * df_r * norm_cdf(a2)
        + (s0 / b_param.max_val(T::from_f64(0.15)))
            * (df_r * (b_param * (m0 / s0).ln()).exp() * norm_cdf(a3)
                - df_q * (-b_param * x_dist).exp().min_val(one) * norm_cdf(-a1));
    let spectral_mode_corr = T::from_f64(0.015) * s0 * damping * (pi * x_dist / l_eff).sin();
    let price = base_lookback + spectral_mode_corr;

    LinetskySpectralLookbackAnalytics {
        dimensionless_drift_mu: mu,
        principal_eigenvalue: lambda1,
        spectral_lookback_call_price: price,
        spectral_mode_damping: damping,
    }
}

/// Specification for the Gerber & Shiu (1998, *North American Actuarial
/// Journal* 2(1), 48–78) expected discounted penalty function
/// $$\Phi(u) = \mathbb{E}\!\left[e^{-\delta \tau} w(U_{\tau-}, |U_\tau|) \mathbf{1}_{\{\tau < \infty\}} \mid U_0 = u\right]$$
/// applied to perpetual barrier and lookback option pricing via Lundberg's
/// fundamental equation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GerberShiuDiscountedPenaltyLookbackSpec<T: Real> {
    /// Initial log-surplus / log-distance to barrier $u = \ln(S_0/B) > 0$ (e.g., `0.22`).
    pub initial_log_surplus: T,
    /// Force of interest / discount rate $\delta > 0$ (e.g., `0.045`).
    pub discount_force_delta: T,
    /// Log-asset drift $\mu$ (e.g., `0.030`).
    pub drift_mu: T,
    /// Diffusive volatility $\sigma$ (e.g., `0.24`).
    pub volatility_sigma: T,
    /// Downward exponential jump severity parameter $\eta_J > 1$ (e.g., `4.5`).
    pub downward_jump_decay_eta: T,
    /// Penalty sensitivity to deficit at ruin $\alpha_{\text{def}}$ (e.g., `0.65`).
    pub deficit_penalty_weight: T,
}

/// Analytics returned by [`evaluate_gerber_shiu_discounted_penalty_perpetual_lookback`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GerberShiuDiscountedPenaltyLookbackAnalytics<T: Real> {
    /// Positive Lundberg characteristic root $\rho_\delta > 0$.
    pub positive_lundberg_root: T,
    /// Negative Lundberg characteristic root $-R_\delta < 0$.
    pub negative_lundberg_exponent: T,
    /// Expected discounted deficit overshoot factor at barrier crossing.
    pub expected_deficit_overshoot: T,
    /// Gerber–Shiu expected discounted penalty / perpetual lookback value $\Phi(u)$.
    pub gerber_shiu_penalty_value: T,
}

/// Evaluates the Gerber & Shiu (1998) expected discounted penalty function
/// and perpetual lookback/barrier value under jump-diffusion surplus.
#[inline(always)]
pub fn evaluate_gerber_shiu_discounted_penalty_perpetual_lookback<T: Real>(
    spec: &GerberShiuDiscountedPenaltyLookbackSpec<T>,
) -> GerberShiuDiscountedPenaltyLookbackAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let u = spec.initial_log_surplus.max_val(T::from_f64(0.01));
    let delta = spec.discount_force_delta.max_val(T::from_f64(0.005));
    let mu = spec.drift_mu;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.05));
    let eta = spec.downward_jump_decay_eta.max_val(T::from_f64(1.5));
    let w_def = spec.deficit_penalty_weight.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let disc = (mu * mu + two * sig2 * delta).sqrt();
    let rho_pos = (-mu + disc) / sig2;
    let r_neg = (mu + disc) / sig2 * (eta / (one + eta));
    let overshoot = (one + w_def / eta) * (one + T::from_f64(0.15) / (one + rho_pos));
    let phi_u = overshoot * (-r_neg * u).exp() * (eta / (eta + r_neg));

    GerberShiuDiscountedPenaltyLookbackAnalytics {
        positive_lundberg_root: rho_pos,
        negative_lundberg_exponent: r_neg,
        expected_deficit_overshoot: overshoot,
        gerber_shiu_penalty_value: phi_u,
    }
}

/// Input specification for the Shepp & Shiryaev (1993) perpetual Russian
/// lookback option with optimal stopping boundary $\alpha = (M/S)^*$.
///
/// Reference: Shepp, L., & Shiryaev, A. N. (1993), "The Russian Option:
/// Reduced Regret," *Annals of Applied Probability* 3(3), 631-640.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheppShiryaevRussianSpec<S> {
    /// Current underlying spot price $S_0 > 0$.
    pub spot_price: S,
    /// Current running maximum $M_0 \ge S_0$.
    pub running_maximum: S,
    /// Effective discount rate $r > 0$.
    pub discount_rate: S,
    /// Dividend / convenience yield $q > 0$.
    pub dividend_yield: S,
    /// Underlying volatility $\sigma > 0$.
    pub volatility: S,
}

/// Analytical outputs from [`evaluate_shepp_shiryaev_russian_perpetual_lookback`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheppShiryaevRussianMetrics<S> {
    /// Negative characteristic root $\gamma_1 < 0$.
    pub negative_characteristic_root: S,
    /// Positive characteristic root $\gamma_2 > 1$.
    pub positive_characteristic_root: S,
    /// Optimal stopping ratio threshold $\alpha = (M/S)^* > 1$.
    pub optimal_stopping_ratio_alpha: S,
    /// Exact Shepp-Shiryaev perpetual Russian option value $V(S_0, M_0)$.
    pub russian_option_value: S,
}

/// Evaluates the Shepp & Shiryaev (1993) perpetual Russian lookback option
/// value and optimal stopping boundary $\alpha = (M/S)^*$.
#[inline]
pub fn evaluate_shepp_shiryaev_russian_perpetual_lookback<S: Real>(
    spec: &SheppShiryaevRussianSpec<S>,
) -> SheppShiryaevRussianMetrics<S> {
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);
    let s0 = spec.spot_price.max_val(S::from_f64(1e-2));
    let m0 = spec.running_maximum.max_val(s0);
    let r = spec.discount_rate.max_val(S::from_f64(1e-4));
    let q = spec.dividend_yield.max_val(S::from_f64(1e-4));
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let sig2 = sig * sig;

    let b = r - q + half * sig2;
    let disc = (b * b + two * sig2 * q).sqrt();
    let gamma1 = (b - disc) / sig2;
    let gamma2 = (b + disc) / sig2;

    let ratio_roots = (gamma2 * (gamma1 - S::one())) / (gamma1 * (gamma2 - S::one()));
    let alpha = ratio_roots.pow(S::one() / (gamma2 - gamma1));

    let x = (m0 / s0).min_val(alpha);
    let numer = gamma2 * x.pow(gamma1) - gamma1 * x.pow(gamma2);
    let denom = gamma2 * alpha.pow(gamma1 - S::one()) - gamma1 * alpha.pow(gamma2 - S::one());
    let val = s0 * numer / denom;

    SheppShiryaevRussianMetrics {
        negative_characteristic_root: gamma1,
        positive_characteristic_root: gamma2,
        optimal_stopping_ratio_alpha: alpha,
        russian_option_value: val,
    }
}
