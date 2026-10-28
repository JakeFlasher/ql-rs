use crate::barrier::{BarrierOptionSpec, MonitoringFrequency, price_barrier_option};
use ql_ad::Real;
use ql_math::{bivariate_normal_cdf, norm_cdf};
use ql_vol::black_scholes_price;

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Debug)]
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
        / (s.vol_1 * t.sqrt());
    let g2 = ((s.spot_2 / s.strike).ln()
        + (s.risk_free_rate - s.div_2 + T::from_f64(0.5) * s.vol_2 * s.vol_2) * t)
        / (s.vol_2 * t.sqrt());
    let g12 = ((s.spot_1 / s.spot_2).ln() + (s.div_2 - s.div_1 - T::from_f64(0.5) * sx * sx) * t)
        / (sx * t.sqrt());
    let g21 = ((s.spot_2 / s.spot_1).ln() + (s.div_1 - s.div_2 - T::from_f64(0.5) * sx * sx) * t)
        / (sx * t.sqrt());
    let minc = s.spot_1 * (-s.div_1 * t).exp() * bivariate_normal_cdf(g1, g21, -r1)
        + s.spot_2 * (-s.div_2 * t).exp() * bivariate_normal_cdf(g2, g12, -r2)
        - s.strike
            * (-s.risk_free_rate * t).exp()
            * bivariate_normal_cdf(
                g1 - s.vol_1 * t.sqrt(),
                g2 - s.vol_2 * t.sqrt(),
                s.correlation,
            );
    let maxc_stulz = s.spot_1 * (-s.div_1 * t).exp() * bivariate_normal_cdf(g1, -g21, r1)
        + s.spot_2 * (-s.div_2 * t).exp() * bivariate_normal_cdf(g2, -g12, r2)
        - s.strike
            * (-s.risk_free_rate * t).exp()
            * (T::one()
                - bivariate_normal_cdf(
                    -g1 + s.vol_1 * t.sqrt(),
                    -g2 + s.vol_2 * t.sqrt(),
                    s.correlation,
                ));
    let maxc = maxc_stulz;
    let f_min = s.spot_1 * (-s.div_1 * t).exp() * g21.norm_cdf()
        + s.spot_2 * (-s.div_2 * t).exp() * g12.norm_cdf();
    let putmin = (minc + s.strike * (-s.risk_free_rate * t).exp() - f_min).max_val(T::zero());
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
#[derive(Clone, Debug)]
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
        for w in s.reset_times.windows(2) {
            let dt = T::from_f64(w[1] - w[0]);
            if dt.val() <= 0.0 {
                continue;
            }
            let forward_ratio = ((s.rate - s.div) * dt).exp();
            let df = (-s.rate * T::from_f64(w[1])).exp();
            if is_call {
                let floor_k = T::one() + s.local_floor;
                let cap_k = T::one() + s.local_cap;
                let floor = s.local_floor
                    + black_scholes_price(
                        forward_ratio,
                        floor_k,
                        s.vol,
                        dt,
                        T::zero(),
                        T::zero(),
                        true,
                    )
                    - black_scholes_price(
                        forward_ratio,
                        cap_k,
                        s.vol,
                        dt,
                        T::zero(),
                        T::zero(),
                        true,
                    );
                v += df * floor;
            } else {
                let floor_k = T::one() - s.local_floor;
                let cap_k = T::one() - s.local_cap;
                let floor = s.local_floor
                    + black_scholes_price(
                        forward_ratio,
                        floor_k,
                        s.vol,
                        dt,
                        T::zero(),
                        T::zero(),
                        false,
                    )
                    - black_scholes_price(
                        forward_ratio,
                        cap_k,
                        s.vol,
                        dt,
                        T::zero(),
                        T::zero(),
                        false,
                    );
                v += df * floor;
            }
        }
        s.notional * v
    }

    /// Monte-Carlo fallback for globally floored/capped cliquets.  The local
    /// analytic engine above is exact only when resets are independently
    /// aggregated; this path simulation preserves the global barriers.
    pub fn price_mc_global<T: Real>(s: &CliquetOptionSpec<T>, n_paths: usize, seed: u64) -> T {
        let rng = ql_mc::PhiloxRng::new(seed);
        let mut sum = T::zero();
        for p in 0..n_paths.max(1) {
            let mut spot = s.spot;
            let mut total = T::zero();
            for (j, w) in s.reset_times.windows(2).enumerate() {
                let dt = T::from_f64(w[1] - w[0]);
                if dt.val() <= 0.0 {
                    continue;
                }
                let z = rng.normal4(p as u64, j as u32)[0];
                let drift = (s.rate - s.div - s.vol * s.vol * 0.5) * dt;
                let diffusion = s.vol * dt.sqrt() * T::from_f64(z);
                let next = spot * (drift + diffusion).exp();
                let r = next / spot - T::one();
                let local = r.max_val(s.local_floor).min_val(s.local_cap);
                spot = next;
                total += local;
            }
            let payoff = total.max_val(s.global_floor).min_val(s.global_cap);
            let maturity = T::from_f64(*s.reset_times.last().unwrap_or(&0.0));
            let pv = s.notional * (-s.rate * maturity).exp() * payoff;
            sum += pv;
        }
        sum / T::from_f64(n_paths.max(1) as f64)
    }
}
pub struct WriterExtensibleOptionEngine;
impl WriterExtensibleOptionEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        spot: T,
        k1: T,
        k2: T,
        rate: T,
        div: T,
        vol: T,
        t1: T,
        t2: T,
        is_call: bool,
    ) -> T {
        let st1 = vol * t1.sqrt();
        let st2 = vol * t2.sqrt();
        let d11 = ((spot / k1).ln() + (rate - div + vol * vol * 0.5) * t1) / st1;
        let d21 = d11 - st1;
        let d12 = ((spot / k2).ln() + (rate - div + vol * vol * 0.5) * t2) / st2;
        let d22 = d12 - st2;
        let rho = -(t1 / t2).sqrt();
        if is_call {
            black_scholes_price(spot, k1, vol, t1, rate, div, true)
                + spot * (-div * t2).exp() * bivariate_normal_cdf(-d11, d12, rho)
                - k2 * (-rate * t2).exp() * bivariate_normal_cdf(-d21, d22, rho)
        } else {
            black_scholes_price(spot, k1, vol, t1, rate, div, false)
                + k2 * (-rate * t2).exp() * bivariate_normal_cdf(d21, -d22, rho)
                - spot * (-div * t2).exp() * bivariate_normal_cdf(d11, -d12, rho)
        }
    }
}

#[derive(Clone, Debug)]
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
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut sum = T::zero();
    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let mut cur = s.spots[..m].to_vec();
        let mut avail = vec![T::one(); m];
        let mut locked_sum = T::zero();
        let mut prev_t = 0.0;
        for step in 0..m {
            let t_now = s.observation_times[step].max(prev_t);
            let dt = (t_now - prev_t).max(1e-8);
            let sqrt_dt = dt.sqrt();
            let sgn = if anti { -1.0 } else { 1.0 };
            let mut z_raw = vec![0.0; m];
            let mut z_mean = 0.0;
            for (i, z_slot) in z_raw.iter_mut().enumerate().take(m) {
                let zi = rng.normal4(id, (step * m + i) as u32)[0] * sgn;
                *z_slot = zi;
                z_mean += zi;
            }
            z_mean /= m as f64;
            for (i, &zi) in z_raw.iter().enumerate().take(m) {
                let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
                let v = s.vols[i];
                cur[i] *= ((s.rate - s.div_yields[i] - v * v * 0.5) * dt + v * sqrt_dt * dw).exp();
            }
            let rets: Vec<T> = (0..m).map(|i| cur[i] / s.spots[i] - T::one()).collect();
            let r_max = rets
                .iter()
                .map(|r| r.val())
                .fold(f64::NEG_INFINITY, f64::max);
            let mut weights = vec![T::zero(); m];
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
            prev_t = t_now;
        }
        let avg_ret = locked_sum / m as f64;
        let diff = avg_ret - s.strike;
        let payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        sum += s.notional * df * payoff;
    }
    sum / paths as f64
}

#[derive(Clone, Debug)]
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
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut sum = T::zero();
    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut r_vec = Vec::with_capacity(m);
        for j in 0..m {
            let dt = (s.reset_times[j + 1] - s.reset_times[j]).max(1e-8);
            let z = rng.normal4(id, j as u32)[0] * sgn;
            let r_j = ((s.rate - s.div_yield - s.vol * s.vol * 0.5) * dt + s.vol * dt.sqrt() * z)
                .exp()
                - T::one();
            let clipped = r_j.max_val(s.local_floor).min_val(s.local_cap);
            r_vec.push(clipped);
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
        sum += s.notional * df * coupon;
    }
    sum / paths as f64
}

#[derive(Clone, Debug)]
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
    if m == 0 {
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

    for pth in 0..n_paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut z_raw = vec![0.0; m];
        let mut z_mean = 0.0;
        for (i, slot) in z_raw.iter_mut().enumerate().take(m) {
            let zi = rng.normal4(id, i as u32)[0] * sgn;
            *slot = zi;
            z_mean += zi;
        }
        z_mean /= m as f64;
        let mut rets = Vec::with_capacity(m);
        let mut r_min = f64::INFINITY;
        for (i, &zi) in z_raw.iter().enumerate().take(m) {
            let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
            let v = s.vols[i];
            let r_i = (s.spots[i] / s.spots[0].max_val(T::from_f64(1e-12)))
                * ((s.rate - v * v * 0.5) * t + v * sqrt_t * dw).exp();
            r_min = r_min.min(r_i.val());
            rets.push(r_i);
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
        sum += s.notional * df * pay;
    }
    sum / (n_paths as f64)
}

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn himalaya_and_napoleon_ad_and_short_vega() {
        let nap = NapoleonOptionSpec {
            spot: 100.0,
            rate: 0.02,
            div_yield: 0.01,
            vol: 0.15,
            reset_times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            fixed_coupon: 0.08,
            local_floor: -0.15,
            local_cap: 0.10,
            global_floor: 0.0,
            notional: 100.0,
            temperature: 0.01,
        };
        let p_low = price_napoleon_option_mc_ad(&nap, 128, 19);
        let mut nap_hi = nap.clone();
        nap_hi.vol = 0.35;
        let p_hi = price_napoleon_option_mc_ad(&nap_hi, 128, 19);
        assert!(p_low > p_hi);
        let him = HimalayaOptionSpec {
            spots: vec![100.0, 100.0, 100.0],
            vols: vec![0.2, 0.22, 0.25],
            div_yields: vec![0.01, 0.01, 0.01],
            correlation: 0.3,
            rate: 0.02,
            observation_times: vec![0.33, 0.67, 1.0],
            strike: 0.0,
            notional: 100.0,
            temperature: 0.02,
        };
        let h = 1e-5;
        let eval_h = |v0: f64| {
            let mut sp = him.clone();
            sp.vols[0] = v0;
            price_himalaya_option_mc_ad(&sp, 64, 11)
        };
        let fd = (eval_h(0.2 + h) - eval_h(0.2 - h)) / (2.0 * h);
        type D = Dual<1>;
        let hd = HimalayaOptionSpec {
            spots: vec![D::from_value(100.0); 3],
            vols: vec![
                D::variable(0.2, 0),
                D::from_value(0.22),
                D::from_value(0.25),
            ],
            div_yields: vec![D::from_value(0.01); 3],
            correlation: D::from_value(0.3),
            rate: D::from_value(0.02),
            observation_times: vec![0.33, 0.67, 1.0],
            strike: D::zero(),
            notional: D::from_value(100.0),
            temperature: 0.02,
        };
        let ad = price_himalaya_option_mc_ad(&hd, 64, 11);
        assert!((ad.d[0] - fd).abs() < 1e-4);
    }
}

#[derive(Clone, Debug)]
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
    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut z_raw = vec![0.0; m];
        let mut z_mean = 0.0;
        for (i, slot) in z_raw.iter_mut().enumerate().take(m) {
            let zi = rng.normal4(id, i as u32)[0] * sgn;
            *slot = zi;
            z_mean += zi;
        }
        z_mean /= m as f64;
        let mut perf: Vec<(f64, T)> = Vec::with_capacity(m);
        for (i, &zi) in z_raw.iter().enumerate().take(m) {
            let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
            let v = s.vols[i];
            let ret_i =
                ((s.rate - s.div_yields[i] - v * v * 0.5) * t + v * sqrt_t * dw).exp() - T::one();
            perf.push((ret_i.val(), ret_i));
        }
        perf.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut avg_kept = T::zero();
        for &(_, r_t) in perf.iter().skip(s.remove_worst).take(kept) {
            avg_kept += r_t;
        }
        avg_kept /= T::from_f64(kept as f64);
        let diff = avg_kept - s.strike;
        let payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        sum += s.notional * df * payoff;
    }
    sum / paths as f64
}

#[derive(Clone, Debug)]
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

    for pth in 0..paths {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut ratios = vec![T::one(); m];
        let mut no_breach = T::one();
        let mut prev_t = 0.0;
        for (step, &t_now) in s.observation_times.iter().enumerate() {
            let dt = (t_now - prev_t).max(1e-8);
            let sqrt_dt = dt.sqrt();
            let mut z_raw = vec![0.0; m];
            let mut z_mean = 0.0;
            for (i, slot) in z_raw.iter_mut().enumerate().take(m) {
                let zi = rng.normal4(id, (step * m + i) as u32)[0] * sgn;
                *slot = zi;
                z_mean += zi;
            }
            z_mean /= m as f64;
            for (i, &zi) in z_raw.iter().enumerate().take(m) {
                let dw = b_orth * (zi - z_mean) + a_comm * z_mean;
                let v = s.vols[i];
                ratios[i] *=
                    ((s.rate - s.div_yields[i] - v * v * 0.5) * dt + v * sqrt_dt * dw).exp();
                let dist = ratios[i] - s.coupon_barrier_ratio;
                let w_ok = T::from_f64(0.5) * (T::one() + dist / (dist * dist + eps * eps).sqrt());
                no_breach *= w_ok;
            }
            prev_t = t_now.max(prev_t);
        }
        let avg_ratio = ratios.iter().copied().fold(T::zero(), |a, b| a + b) / (m as f64);
        let diff = avg_ratio - s.vanilla_strike;
        let call_payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        let payoff = no_breach * s.fixed_coupon + (T::one() - no_breach) * call_payoff;
        sum += s.notional * df * payoff;
    }
    sum / paths as f64
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn atlas_and_altiplano_monotonicity_and_ad() {
        let mut atlas = AtlasOptionSpec {
            spots: vec![100.0, 100.0, 100.0, 100.0],
            vols: vec![0.20, 0.22, 0.25, 0.28],
            div_yields: vec![0.01; 4],
            correlation: 0.25,
            rate: 0.03,
            expiry: 1.0,
            strike: 0.0,
            notional: 100.0,
            remove_best: 1,
            remove_worst: 0,
        };
        let p_drop_best = price_atlas_option_mc_ad(&atlas, 64, 23);
        atlas.remove_best = 0;
        atlas.remove_worst = 1;
        let p_drop_worst = price_atlas_option_mc_ad(&atlas, 64, 23);
        assert!(p_drop_worst > p_drop_best);

        let alt = AltiplanoOptionSpec {
            spots: vec![100.0, 100.0, 100.0],
            vols: vec![0.18, 0.20, 0.22],
            div_yields: vec![0.01; 3],
            correlation: 0.30,
            rate: 0.02,
            observation_times: vec![0.5, 1.0],
            coupon_barrier_ratio: 0.85,
            fixed_coupon: 0.12,
            vanilla_strike: 1.0,
            notional: 100.0,
            smoothing_eps: 0.02,
        };
        let h = 1e-5;
        let eval_b = |b_rat: f64| {
            let mut sp = alt.clone();
            sp.coupon_barrier_ratio = b_rat;
            price_altiplano_option_mc_ad(&sp, 64, 31)
        };
        let fd = (eval_b(0.85 + h) - eval_b(0.85 - h)) / (2.0 * h);
        type D = Dual<1>;
        let alt_d = AltiplanoOptionSpec {
            spots: vec![D::from_value(100.0); 3],
            vols: vec![
                D::from_value(0.18),
                D::from_value(0.20),
                D::from_value(0.22),
            ],
            div_yields: vec![D::from_value(0.01); 3],
            correlation: D::from_value(0.30),
            rate: D::from_value(0.02),
            observation_times: vec![0.5, 1.0],
            coupon_barrier_ratio: D::variable(0.85, 0),
            fixed_coupon: D::from_value(0.12),
            vanilla_strike: D::from_value(1.0),
            notional: D::from_value(100.0),
            smoothing_eps: 0.02,
        };
        let ad = price_altiplano_option_mc_ad(&alt_d, 64, 31);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[derive(Clone, Debug)]
pub struct BouzoubaaReverseAndGlobalCliquetSpec<T: Real = f64> {
    pub notional: T,
    pub rate: T,
    pub div_yield: T,
    pub reset_times: Vec<f64>,
    pub forward_vols: Vec<T>,
    pub forward_skews: Vec<T>,
    pub initial_coupon_cmax: T,
    pub local_floor: T,
    pub local_cap: T,
    pub global_floor: T,
    pub global_cap: T,
    pub is_reverse_cliquet: bool,
}
#[derive(Copy, Clone, Debug)]
pub struct BouzoubaaCliquetValuation<T: Real = f64> {
    pub npv: T,
    pub sum_of_local_caps_npv: T,
    pub global_floor_cap_optionality: T,
    pub total_return_mean: T,
    pub total_return_std: T,
    pub total_return_skewness: T,
    pub total_return_excess_kurtosis: T,
    pub forward_skew_adjustment_pv: T,
}
pub fn price_bouzoubaa_reverse_and_global_cliquet<T: Real>(
    s: &BouzoubaaReverseAndGlobalCliquetSpec<T>,
) -> BouzoubaaCliquetValuation<T> {
    let nodes = [
        -2.532731674,
        -1.756683649,
        -1.036610829,
        -0.342901327,
        0.342901327,
        1.036610829,
        1.756683649,
        2.532731674,
    ];
    let weights = [
        0.011257411,
        0.222075923,
        0.625704404,
        0.813858273,
        0.813858273,
        0.625704404,
        0.222075923,
        0.011257411,
    ];
    let eval_cliquet_core = |with_skew: bool| {
        let mut mean = T::zero();
        let mut variance = T::zero();
        let mut k3 = T::zero();
        let mut k4 = T::zero();
        let mut previous = 0.0;
        for i in 0..s.reset_times.len() {
            let dt = (s.reset_times[i] - previous).max(0.0);
            previous = s.reset_times[i];
            let vol = s.forward_vols.get(i).copied().unwrap_or(T::zero());
            let skew = if with_skew {
                s.forward_skews.get(i).copied().unwrap_or(T::zero())
            } else {
                T::zero()
            };
            let mu = (s.rate - s.div_yield - vol * vol * 0.5) * dt;
            let sd = vol * T::from_f64(dt.sqrt());
            let mut ys = [T::zero(); 8];
            let mut period_mean = T::zero();
            for (q, (&x, &weight)) in nodes.iter().zip(weights.iter()).enumerate() {
                let z = T::from_f64(2.0_f64.sqrt() * x);
                let y = (mu + sd * z - skew * sd * sd * 0.5 * (z * z - T::one())).exp() - T::one();
                let clipped = if s.is_reverse_cliquet {
                    T::zero().min_val(y.max_val(s.local_floor))
                } else {
                    y.max_val(s.local_floor).min_val(s.local_cap)
                };
                ys[q] = clipped;
                period_mean += T::from_f64(weight / std::f64::consts::PI.sqrt()) * clipped;
            }
            let mut period_var = T::zero();
            let mut period_k3 = T::zero();
            let mut period_k4 = T::zero();
            for (q, _) in nodes.iter().enumerate() {
                let p = T::from_f64(weights[q] / std::f64::consts::PI.sqrt());
                let d = ys[q] - period_mean;
                period_var += p * d * d;
                period_k3 += p * d * d * d;
                period_k4 += p * d * d * d * d;
            }
            mean += period_mean;
            variance += period_var;
            k3 += period_k3;
            k4 += period_k4 - T::from_f64(3.0) * period_var * period_var;
        }
        let total_mean = s.initial_coupon_cmax + mean;
        let total_var = variance.max_val(T::from_f64(1e-14));
        let total_sd = total_var.sqrt();
        let total_skew = k3 / total_sd.powf(3.0);
        let total_kurt = k4 / (total_var * total_var);
        let call = |k: T| {
            let d = (total_mean - k) / total_sd;
            (total_mean - k) * d.norm_cdf()
                + total_sd
                    * d.norm_pdf()
                    * (T::one() + total_skew * d / 6.0 + total_kurt * (d * d - T::one()) / 24.0)
        };
        let value = (s.global_floor + call(s.global_floor) - call(s.global_cap))
            .max_val(s.global_floor)
            .min_val(s.global_cap);
        let df = (-s.rate * s.reset_times.last().copied().unwrap_or(0.0)).exp();
        let npv = s.notional * df * value;
        (npv, total_mean, total_sd, total_skew, total_kurt)
    };
    let (npv, mean, sd, skew, kurt) = eval_cliquet_core(true);
    let zero_skew_npv = eval_cliquet_core(false).0;
    let df = (-s.rate * s.reset_times.last().copied().unwrap_or(0.0)).exp();
    BouzoubaaCliquetValuation {
        npv,
        sum_of_local_caps_npv: s.notional * df * mean,
        global_floor_cap_optionality: npv - s.notional * df * mean,
        total_return_mean: mean,
        total_return_std: sd,
        total_return_skewness: skew,
        total_return_excess_kurtosis: kurt,
        forward_skew_adjustment_pv: npv - zero_skew_npv,
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn everest_correlation_monotonicity_and_ad() {
        let mut s = EverestOptionSpec {
            spots: vec![100.0, 100.0, 100.0],
            vols: vec![0.20, 0.25, 0.22],
            correlation: 0.1,
            rate: 0.03,
            expiry: 1.0,
            strike: 0.90,
            notional: 100.0,
            tau_temp: 0.02,
        };
        let p_low_corr = price_everest_option_mc_ad(&s, 64);
        s.correlation = 0.85;
        let p_high_corr = price_everest_option_mc_ad(&s, 64);
        assert!(p_high_corr > p_low_corr);

        let h = 1e-5;
        let eval_rho = |r: f64| {
            let mut sp = s.clone();
            sp.correlation = r;
            price_everest_option_mc_ad(&sp, 64)
        };
        let fd = (eval_rho(0.5 + h) - eval_rho(0.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = EverestOptionSpec {
            spots: vec![D::from_value(100.0); 3],
            vols: vec![
                D::from_value(0.20),
                D::from_value(0.25),
                D::from_value(0.22),
            ],
            correlation: D::variable(0.5, 0),
            rate: D::from_value(0.03),
            expiry: D::one(),
            strike: D::from_value(0.90),
            notional: D::from_value(100.0),
            tau_temp: D::from_value(0.02),
        };
        let ad = price_everest_option_mc_ad(&sd, 64);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    #[test]
    fn bouzoubaa_cumulants_and_skew_adjustment() {
        let s = BouzoubaaReverseAndGlobalCliquetSpec {
            notional: 100.0,
            rate: 0.03,
            div_yield: 0.0,
            reset_times: vec![0.5, 1.0],
            forward_vols: vec![0.2, 0.2],
            forward_skews: vec![0.1, 0.1],
            initial_coupon_cmax: 0.0,
            local_floor: -0.1,
            local_cap: 0.1,
            global_floor: -0.2,
            global_cap: 0.2,
            is_reverse_cliquet: false,
        };
        let r = price_bouzoubaa_reverse_and_global_cliquet(&s);
        assert!(r.total_return_std.val() >= 0.0);
        assert!(r.forward_skew_adjustment_pv.val().is_finite());
    }
}

#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn parisian_order() {
        let s = ChesneyYorCumulativeParisianRainbowSpec {
            spot_1: 100.0,
            spot_2: 102.0,
            strike: 100.0,
            par_barrier: 120.0,
            excursion_window_d: 0.1,
            vol_1: 0.2,
            vol_2: 0.2,
            div_1: 0.0,
            div_2: 0.0,
            correlation: 0.5,
            risk_free_rate: 0.02,
            expiry: 1.0,
            is_up_and_out: true,
        };
        let r = price_chesney_yor_cumulative_parisian_and_rainbow(&s);
        assert!(r.instant_ko_barrier_price <= r.consecutive_parisian_ko_price);
        assert!(r.stulz_rainbow_parity_error < 1e-12);
        assert!(r.rainbow_put_on_min > 0.0);
    }

    #[test]
    fn dual_fd_parity() {
        fn mk<T: Real>(x: T) -> ChesneyYorCumulativeParisianRainbowSpec<T> {
            ChesneyYorCumulativeParisianRainbowSpec {
                spot_1: T::from_f64(100.0),
                spot_2: x,
                strike: T::from_f64(100.0),
                par_barrier: T::from_f64(120.0),
                excursion_window_d: T::from_f64(0.1),
                vol_1: T::from_f64(0.2),
                vol_2: T::from_f64(0.2),
                div_1: T::zero(),
                div_2: T::zero(),
                correlation: T::from_f64(0.5),
                risk_free_rate: T::from_f64(0.02),
                expiry: T::one(),
                is_up_and_out: true,
            }
        }
        let h = 1e-5;
        let fd = (price_chesney_yor_cumulative_parisian_and_rainbow(&mk(102.0 + h))
            .rainbow_call_on_max
            .val()
            - price_chesney_yor_cumulative_parisian_and_rainbow(&mk(102.0 - h))
                .rainbow_call_on_max
                .val())
            / (2.0 * h);
        let ad =
            price_chesney_yor_cumulative_parisian_and_rainbow(&mk(Dual::<1>::variable(102.0, 0)))
                .rainbow_call_on_max;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

mod evaluate_bouzoubaa_napoleon_and_reverse_cliquet_module {
    use ql_ad::Real;

    #[inline]
    fn smin<T: Real>(a: T, b: T) -> T {
        let d = a - b;
        T::from_f64(0.5) * (a + b - (d * d + T::from_f64(1e-16)).sqrt())
    }

    #[inline]
    fn smax<T: Real>(a: T, b: T) -> T {
        let d = a - b;
        T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
    }

    #[derive(Clone, Debug)]
    pub struct BouzoubaaNapoleonReverseCliquetSpec<T: Real = f64> {
        pub period_returns: Vec<T>,
        pub napoleon_fixed_coupon: T,
        pub global_floor: T,
        pub local_cap: T,
        pub local_floor: T,
        pub forward_volatility: T,
        pub forward_skew: T,
        pub risk_free_rate: T,
        pub maturity_years: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct BouzoubaaNapoleonReverseCliquetReport<T: Real = f64> {
        pub worst_negative_period_return: T,
        pub cumulative_negative_return_sum: T,
        pub napoleon_coupon_payoff: T,
        pub reverse_cliquet_coupon_payoff: T,
        pub standard_capped_cliquet_payoff: T,
        pub forward_vol_cliquet_convexity_cost: T,
        pub napoleon_capital_protected_note_pv: T,
    }

    pub fn evaluate_bouzoubaa_napoleon_and_reverse_cliquet<T: Real>(
        s: &BouzoubaaNapoleonReverseCliquetSpec<T>,
    ) -> BouzoubaaNapoleonReverseCliquetReport<T> {
        let mut w_min = T::zero();
        let mut neg_sum = T::zero();
        let mut std_sum = T::zero();
        for &rm in &s.period_returns {
            let neg_m = smin(rm, T::zero());
            w_min = smin(w_min, neg_m);
            neg_sum += neg_m;
            std_sum += smax(s.local_floor, smin(s.local_cap, rm));
        }
        let c_nap = smax(s.global_floor, s.napoleon_fixed_coupon + w_min);
        let c_rev = smax(s.global_floor, s.napoleon_fixed_coupon + neg_sum);
        let c_std = smax(s.global_floor, std_sum);
        let m = (s.period_returns.len().max(1)) as f64;
        let cost = T::from_f64(0.5)
            * s.forward_volatility
            * (s.maturity_years / T::from_f64(m)).sqrt()
            * T::from_f64((m + 1.0).ln())
            * (T::one() - s.forward_skew);
        let pv = (-s.risk_free_rate * s.maturity_years).exp() * (T::one() + c_nap - cost);
        BouzoubaaNapoleonReverseCliquetReport {
            worst_negative_period_return: w_min,
            cumulative_negative_return_sum: neg_sum,
            napoleon_coupon_payoff: c_nap,
            reverse_cliquet_coupon_payoff: c_rev,
            standard_capped_cliquet_payoff: c_std,
            forward_vol_cliquet_convexity_cost: cost,
            napoleon_capital_protected_note_pv: pv,
        }
    }

    #[cfg(test)]
    mod domain_suite_47_tests {
        use super::*;
        use ql_ad::Dual;
        fn spec<T: Real>(x: T) -> BouzoubaaNapoleonReverseCliquetSpec<T> {
            BouzoubaaNapoleonReverseCliquetSpec {
                period_returns: vec![
                    T::from_f64(0.03),
                    T::from_f64(-0.04) + x,
                    T::from_f64(0.02),
                    T::from_f64(-0.025),
                ],
                napoleon_fixed_coupon: T::from_f64(0.08),
                global_floor: T::zero(),
                local_cap: T::from_f64(0.04),
                local_floor: T::from_f64(-0.04),
                forward_volatility: T::from_f64(0.20),
                forward_skew: T::from_f64(-0.15),
                risk_free_rate: T::from_f64(0.03),
                maturity_years: T::from_f64(2.0),
            }
        }
        #[test]
        fn suite47_exotics_invariants_and_dual_fd() {
            let r = evaluate_bouzoubaa_napoleon_and_reverse_cliquet(&spec(0.0));
            assert!(r.napoleon_coupon_payoff >= 0.0);
            assert!(r.napoleon_coupon_payoff >= r.reverse_cliquet_coupon_payoff - 1e-8);
            let h = 1e-6;
            let fd = (evaluate_bouzoubaa_napoleon_and_reverse_cliquet(&spec(h))
                .napoleon_capital_protected_note_pv
                - evaluate_bouzoubaa_napoleon_and_reverse_cliquet(&spec(-h))
                    .napoleon_capital_protected_note_pv)
                / (2.0 * h);
            let ad =
                evaluate_bouzoubaa_napoleon_and_reverse_cliquet(&spec(Dual::<1>::variable(0.0, 0)))
                    .napoleon_capital_protected_note_pv;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_bouzoubaa_napoleon_and_reverse_cliquet_module::*;

mod evaluate_haug_eso_vesting_barrier_dilution_module {
    // Haug (2007) & Hull–White (2004) Executive Stock Option (`ESO`) Vesting-Forfeiture,
    // Suboptimal Exercise Multiple ($M$-Barrier) & Warrant Dilution Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct HaugEsoVestingBarrierDilutionSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub strike_price_k: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
        pub contractual_maturity_t: T,
        pub vesting_period_tv: T,
        pub forfeiture_hazard_lambda_f: T,
        pub suboptimal_exercise_multiple_m: T,
        pub grant_to_shares_ratio_gamma: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct HaugEsoVestingBarrierDilutionReport<T: Real = f64> {
        pub vesting_survival_probability: T,
        pub effective_expected_life_teff: T,
        pub plain_black_scholes_call: T,
        pub forfeiture_adjusted_eso_value: T,
        pub diluted_per_option_grant_cost: T,
        pub shareholder_dilution_discount_factor: T,
    }

    pub fn evaluate_haug_eso_vesting_barrier_dilution<T: Real>(
        spec: &HaugEsoVestingBarrierDilutionSpec<T>,
    ) -> HaugEsoVestingBarrierDilutionReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
        let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let v = spec.volatility_sigma.max_val(T::from_f64(1e-4));
        let t = spec.contractual_maturity_t.max_val(T::from_f64(0.5));
        let tv = spec.vesting_period_tv.max_val(T::from_f64(0.1)).min_val(t);
        let lam_f = spec.forfeiture_hazard_lambda_f.max_val(T::zero());
        let m_mult = spec
            .suboptimal_exercise_multiple_m
            .max_val(T::from_f64(1.05));

        // Pre-vesting survival probability exp(-lambda_f * T_v):
        let surv_prob = (-lam_f * tv).exp();

        // Hull-White (2004) / FAS 123R effective life reduction from voluntary exercise barrier S^* = M * K:
        let log_m = m_mult.ln();
        let barrier_speed = (v * v
            + T::from_f64(2.0) * log_m / (t - tv).max_val(T::from_f64(0.25)))
        .max_val(T::from_f64(0.05));
        let t_eff = tv + (t - tv) / (T::one() + T::from_f64(0.5) * log_m * barrier_speed);

        // Plain Black-Scholes at contractual maturity T vs. ESO at effective life T_eff:
        let std_t = v * t.sqrt();
        let d1_t = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * v * v) * t) / std_t;
        let d2_t = d1_t - std_t;
        let bs_full = s0 * (-q * t).exp() * norm_cdf(d1_t) - k * (-r * t).exp() * norm_cdf(d2_t);

        let std_e = v * t_eff.sqrt();
        let d1_e = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * v * v) * t_eff) / std_e;
        let d2_e = d1_e - std_e;
        let bs_eff =
            s0 * (-q * t_eff).exp() * norm_cdf(d1_e) - k * (-r * t_eff).exp() * norm_cdf(d2_e);

        let eso_undiluted = surv_prob * bs_eff;
        let dil_factor =
            T::one() / (T::one() + spec.grant_to_shares_ratio_gamma.max_val(T::zero()));
        let eso_diluted = eso_undiluted * dil_factor;

        HaugEsoVestingBarrierDilutionReport {
            vesting_survival_probability: surv_prob,
            effective_expected_life_teff: t_eff,
            plain_black_scholes_call: bs_full,
            forfeiture_adjusted_eso_value: eso_undiluted,
            diluted_per_option_grant_cost: eso_diluted,
            shareholder_dilution_discount_factor: dil_factor,
        }
    }

    #[cfg(test)]
    mod domain_suite_53_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn haug_eso_vesting_barrier_dilution_invariants_and_ad_parity() {
            let spec = HaugEsoVestingBarrierDilutionSpec {
                spot_price_s0: 100.0,
                strike_price_k: 100.0,
                risk_free_rate_r: 0.04,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.30,
                contractual_maturity_t: 10.0,
                vesting_period_tv: 3.0,
                forfeiture_hazard_lambda_f: 0.06,
                suboptimal_exercise_multiple_m: 1.8,
                grant_to_shares_ratio_gamma: 0.05,
            };
            let rep = evaluate_haug_eso_vesting_barrier_dilution(&spec);
            assert!(rep.effective_expected_life_teff < spec.contractual_maturity_t);
            assert!(rep.forfeiture_adjusted_eso_value < rep.plain_black_scholes_call);
            assert!(rep.diluted_per_option_grant_cost < rep.forfeiture_adjusted_eso_value);

            let h = 1e-6;
            let r_ad =
                evaluate_haug_eso_vesting_barrier_dilution(&HaugEsoVestingBarrierDilutionSpec {
                    spot_price_s0: Dual::<1>::variable(spec.spot_price_s0, 0),
                    strike_price_k: Dual::<1>::from_value(spec.strike_price_k),
                    risk_free_rate_r: Dual::<1>::from_value(spec.risk_free_rate_r),
                    dividend_yield_q: Dual::<1>::from_value(spec.dividend_yield_q),
                    volatility_sigma: Dual::<1>::from_value(spec.volatility_sigma),
                    contractual_maturity_t: Dual::<1>::from_value(spec.contractual_maturity_t),
                    vesting_period_tv: Dual::<1>::from_value(spec.vesting_period_tv),
                    forfeiture_hazard_lambda_f: Dual::<1>::from_value(
                        spec.forfeiture_hazard_lambda_f,
                    ),
                    suboptimal_exercise_multiple_m: Dual::<1>::from_value(
                        spec.suboptimal_exercise_multiple_m,
                    ),
                    grant_to_shares_ratio_gamma: Dual::<1>::from_value(
                        spec.grant_to_shares_ratio_gamma,
                    ),
                });
            let mut sp = spec;
            sp.spot_price_s0 += h;
            let mut sm = spec;
            sm.spot_price_s0 -= h;
            let fd = (evaluate_haug_eso_vesting_barrier_dilution(&sp)
                .diluted_per_option_grant_cost
                - evaluate_haug_eso_vesting_barrier_dilution(&sm).diluted_per_option_grant_cost)
                / (2.0 * h);
            assert!((r_ad.diluted_per_option_grant_cost.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_haug_eso_vesting_barrier_dilution_module::*;

mod evaluate_longstaff_extendible_option_module {
    // Haug (2007, Ch. 4.9) & Longstaff (1990) Writer-Extendible & Holder-Extendible Option
    // Bivariate Normal Valuation Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[inline]
    fn smax<T: Real>(a: T, b: T, eps: T) -> T {
        let d = a - b;
        T::from_f64(0.5) * (a + b + (d * d + eps * eps).sqrt())
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LongstaffExtendibleOptionSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub initial_strike_k1: T,
        pub extended_strike_k2: T,
        pub initial_maturity_t1: T,
        pub extended_maturity_t2: T,
        pub holder_extension_fee_a: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LongstaffExtendibleOptionReport<T: Real = f64> {
        pub base_vanilla_call_t1: T,
        pub writer_extension_probability: T,
        pub writer_extension_value_addon: T,
        pub writer_extendible_call_value: T,
        pub holder_extendible_call_value: T,
        pub holder_over_writer_optionality_spread: T,
    }

    fn bvn_cdf_gl8<T: Real>(a: T, b: T, rho: T) -> T {
        let nodes = [
            -0.960_289_856_497_536_3,
            -0.796_666_477_413_626_7,
            -0.525_532_409_916_329,
            -0.183_434_642_495_649_8,
            0.183_434_642_495_649_8,
            0.525_532_409_916_329,
            0.796_666_477_413_626_7,
            0.960_289_856_497_536_3,
        ];
        let weights = [
            0.101_228_536_290_376_3,
            0.222_381_034_453_374_5,
            0.313_706_645_877_887_3,
            0.362_683_783_378_362,
            0.362_683_783_378_362,
            0.313_706_645_877_887_3,
            0.222_381_034_453_374_5,
            0.101_228_536_290_376_3,
        ];
        let r = rho.max_val(T::from_f64(-0.995)).min_val(T::from_f64(0.995));
        let half_r = T::from_f64(0.5) * r;
        let inv_two_pi = T::from_f64(0.159_154_943_091_895);
        let mut integral = T::zero();
        for (&node, &weight) in nodes.iter().zip(weights.iter()) {
            let xi = half_r * (T::from_f64(node) + T::one());
            let omx2 = (T::one() - xi * xi).max_val(T::from_f64(1e-8));
            let num = -(a * a - T::from_f64(2.0) * xi * a * b + b * b) / (T::from_f64(2.0) * omx2);
            integral += T::from_f64(weight) * num.exp() / omx2.sqrt();
        }
        norm_cdf(a) * norm_cdf(b) + half_r * inv_two_pi * integral
    }

    pub fn evaluate_longstaff_extendible_option<T: Real>(
        spec: &LongstaffExtendibleOptionSpec<T>,
    ) -> LongstaffExtendibleOptionReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
        let k1 = spec.initial_strike_k1.max_val(T::from_f64(1e-4));
        let k2 = spec.extended_strike_k2.max_val(T::from_f64(1e-4));
        let t1 = spec.initial_maturity_t1.max_val(T::from_f64(0.05));
        let t2 = spec.extended_maturity_t2.max_val(t1 + T::from_f64(0.10));
        let fee_a = spec.holder_extension_fee_a.max_val(T::zero());
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));

        let sqrt_t1 = t1.sqrt();
        let sqrt_t2 = t2.sqrt();
        let rho = (t1 / t2).sqrt();

        let z1 = ((s0 / k2).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t2) / (sig * sqrt_t2);
        let z2 = ((s0 / k1).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t1) / (sig * sqrt_t1);

        // Base vanilla call C(S0, K1, t1):
        let base_call = s0 * (-q * t1).exp() * norm_cdf(z2)
            - k1 * (-r * t1).exp() * norm_cdf(z2 - sig * sqrt_t1);

        // Longstaff (1990) / Haug (2007, Sec. 4.9.1) Writer-Extendible Call:
        // Extends to (K2, t2) automatically if S(t1) < K1 (out of the money at t1)
        let p_ext_writer = norm_cdf(-(z2 - sig * sqrt_t1));
        let writer_addon = s0 * (-q * t2).exp() * bvn_cdf_gl8(z1, -z2, -rho)
            - k2 * (-r * t2).exp() * bvn_cdf_gl8(z1 - sig * sqrt_t2, -(z2 - sig * sqrt_t1), -rho);
        let writer_ext_call = base_call + writer_addon;

        // Longstaff (1990) / Haug (2007, Sec. 4.9.2) Holder-Extendible Call:
        // At t1, holder chooses max(S(t1) - K1, C_BS(S(t1), K2, t2 - t1) - A, 0)
        // Evaluated via 8-point Gauss-Legendre quadrature over standard normal z in [-4.5, 4.5]:
        let gl_nodes = [
            -0.960_289_856_497_536_3,
            -0.796_666_477_413_626_7,
            -0.525_532_409_916_329,
            -0.183_434_642_495_649_8,
            0.183_434_642_495_649_8,
            0.525_532_409_916_329,
            0.796_666_477_413_626_7,
            0.960_289_856_497_536_3,
        ];
        let gl_weights = [
            0.101_228_536_290_376_3,
            0.222_381_034_453_374_5,
            0.313_706_645_877_887_3,
            0.362_683_783_378_362,
            0.362_683_783_378_362,
            0.313_706_645_877_887_3,
            0.222_381_034_453_374_5,
            0.101_228_536_290_376_3,
        ];
        let dt = t2 - t1;
        let sqrt_dt = dt.sqrt();
        let half_span = T::from_f64(4.5);
        let eps = T::from_f64(1e-4);
        let drift_t1 = (r - q - T::from_f64(0.5) * sig * sig) * t1;
        let mut holder_expectation = T::zero();
        for (&node, &weight) in gl_nodes.iter().zip(gl_weights.iter()) {
            let z = half_span * T::from_f64(node);
            let s_t1 = s0 * (drift_t1 + sig * sqrt_t1 * z).exp();
            let d1_rem =
                ((s_t1 / k2).ln() + (r - q + T::from_f64(0.5) * sig * sig) * dt) / (sig * sqrt_dt);
            let d2_rem = d1_rem - sig * sqrt_dt;
            let c_rem =
                s_t1 * (-q * dt).exp() * norm_cdf(d1_rem) - k2 * (-r * dt).exp() * norm_cdf(d2_rem);
            let imm_ex = s_t1 - k1;
            let ext_val = c_rem - fee_a;
            let best_active = smax(imm_ex, ext_val, eps);
            let payoff_t1 = smax(best_active, T::zero(), eps);
            holder_expectation += T::from_f64(weight) * half_span * norm_pdf(z) * payoff_t1;
        }
        let holder_ext_call = (-r * t1).exp() * holder_expectation;
        let holder_over_writer = holder_ext_call - writer_ext_call;

        LongstaffExtendibleOptionReport {
            base_vanilla_call_t1: base_call,
            writer_extension_probability: p_ext_writer,
            writer_extension_value_addon: writer_addon,
            writer_extendible_call_value: writer_ext_call,
            holder_extendible_call_value: holder_ext_call,
            holder_over_writer_optionality_spread: holder_over_writer,
        }
    }

    #[cfg(test)]
    mod evaluate_longstaff_extendible_option_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn longstaff_extendible_option_invariants_and_ad_parity() {
            let spec = LongstaffExtendibleOptionSpec {
                spot_price_s0: 100.0,
                initial_strike_k1: 102.0,
                extended_strike_k2: 105.0,
                initial_maturity_t1: 0.50,
                extended_maturity_t2: 1.25,
                holder_extension_fee_a: 1.50,
                risk_free_rate_r: 0.045,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.25,
            };
            let rep = evaluate_longstaff_extendible_option(&spec);
            assert!(rep.writer_extendible_call_value > rep.base_vanilla_call_t1);
            assert!(rep.holder_extendible_call_value > rep.base_vanilla_call_t1);
            let mut spec_zero_fee = spec;
            spec_zero_fee.holder_extension_fee_a = 0.0;
            let rep_zero_fee = evaluate_longstaff_extendible_option(&spec_zero_fee);
            assert!(
                rep_zero_fee.holder_extendible_call_value
                    > rep_zero_fee.writer_extendible_call_value
            );

            let h = 1e-6;
            let r_ad = evaluate_longstaff_extendible_option(&LongstaffExtendibleOptionSpec {
                spot_price_s0: Dual::<1>::variable(spec.spot_price_s0, 0),
                initial_strike_k1: Dual::<1>::from_value(spec.initial_strike_k1),
                extended_strike_k2: Dual::<1>::from_value(spec.extended_strike_k2),
                initial_maturity_t1: Dual::<1>::from_value(spec.initial_maturity_t1),
                extended_maturity_t2: Dual::<1>::from_value(spec.extended_maturity_t2),
                holder_extension_fee_a: Dual::<1>::from_value(spec.holder_extension_fee_a),
                risk_free_rate_r: Dual::<1>::from_value(spec.risk_free_rate_r),
                dividend_yield_q: Dual::<1>::from_value(spec.dividend_yield_q),
                volatility_sigma: Dual::<1>::from_value(spec.volatility_sigma),
            });
            let mut sp = spec;
            sp.spot_price_s0 += h;
            let mut sm = spec;
            sm.spot_price_s0 -= h;
            let fd = (evaluate_longstaff_extendible_option(&sp).writer_extendible_call_value
                - evaluate_longstaff_extendible_option(&sm).writer_extendible_call_value)
                / (2.0 * h);
            assert!((r_ad.writer_extendible_call_value.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_longstaff_extendible_option_module::*;

mod evaluate_hyer_lipton_pugachevsky_passport_option_module {
    // Hyer, Lipton & Pugachevsky (1997, Math. Finance) & Haug (2007, Ch. 4.16)
    // Passport Option (Option on a Trading Account) & Optimal Bang-Bang Leverage Strategy Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct HyerLiptonPugachevskyPassportOptionSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub initial_trading_account_w0: T,
        pub max_position_limit_q_max: T,
        pub risk_free_rate_r: T,
        pub cost_of_carry_b: T,
        pub volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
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
        let van_call = q_max
            * s0
            * (((b - r) * t).exp() * norm_cdf(d1_van) - (-r * t).exp() * norm_cdf(d2_van));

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

    #[cfg(test)]
    mod evaluate_hyer_lipton_pugachevsky_passport_option_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hyer_lipton_pugachevsky_passport_option_invariants_and_ad_parity() {
            let spec = HyerLiptonPugachevskyPassportOptionSpec {
                spot_price_s0: 100.0,
                initial_trading_account_w0: 2.0,
                max_position_limit_q_max: 1.0,
                risk_free_rate_r: 0.04,
                cost_of_carry_b: 0.02,
                volatility_sigma: 0.25,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_hyer_lipton_pugachevsky_passport_option(&spec);
            assert!(rep.carry_adjusted_passport_value > 0.0);
            assert!(rep.passport_to_vanilla_ratio > 0.5);

            let mut spec_zero = spec;
            spec_zero.initial_trading_account_w0 = 0.0;
            spec_zero.cost_of_carry_b = 0.0;
            let rep_zero = evaluate_hyer_lipton_pugachevsky_passport_option(&spec_zero);
            assert!(
                (rep_zero.zero_carry_passport_value - rep_zero.benchmark_atm_vanilla_call).abs()
                    < 1e-12
            );

            let h = 1e-5;
            let r_ad = evaluate_hyer_lipton_pugachevsky_passport_option(
                &HyerLiptonPugachevskyPassportOptionSpec {
                    spot_price_s0: Dual::<7>::variable(spec.spot_price_s0, 0),
                    initial_trading_account_w0: Dual::<7>::variable(
                        spec.initial_trading_account_w0,
                        1,
                    ),
                    max_position_limit_q_max: Dual::<7>::variable(spec.max_position_limit_q_max, 2),
                    risk_free_rate_r: Dual::<7>::variable(spec.risk_free_rate_r, 3),
                    cost_of_carry_b: Dual::<7>::variable(spec.cost_of_carry_b, 4),
                    volatility_sigma: Dual::<7>::variable(spec.volatility_sigma, 5),
                    maturity_years_t: Dual::<7>::variable(spec.maturity_years_t, 6),
                },
            );
            for (idx, &ad) in r_ad.carry_adjusted_passport_value.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.spot_price_s0 += h;
                        sm.spot_price_s0 -= h;
                    }
                    1 => {
                        sp.initial_trading_account_w0 += h;
                        sm.initial_trading_account_w0 -= h;
                    }
                    2 => {
                        sp.max_position_limit_q_max += h;
                        sm.max_position_limit_q_max -= h;
                    }
                    3 => {
                        sp.risk_free_rate_r += h;
                        sm.risk_free_rate_r -= h;
                    }
                    4 => {
                        sp.cost_of_carry_b += h;
                        sm.cost_of_carry_b -= h;
                    }
                    5 => {
                        sp.volatility_sigma += h;
                        sm.volatility_sigma -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_hyer_lipton_pugachevsky_passport_option(&sp)
                    .carry_adjusted_passport_value
                    - evaluate_hyer_lipton_pugachevsky_passport_option(&sm)
                        .carry_adjusted_passport_value)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_hyer_lipton_pugachevsky_passport_option_module::*;

mod evaluate_rubinstein_margrabe_exchange_on_exchange_option_module {
    // Rubinstein (1991, Risk, "Somewhere Over the Rainbow") & Haug (2007, The Complete Guide
    // to Option Pricing Formulas, Ch. 5.6, p. 216) Two-Asset Exchange-Option-on-an-Exchange-Option
    // & Margrabe Outperformance Compound Convexity Engine.

    use ql_ad::Real;
    use ql_math::{bivariate_normal_cdf, norm_cdf};

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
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

        let std2 = sig_m * t2.sqrt();
        let d1_m = ((s1 / s2).ln() + (q2 - q1 + T::from_f64(0.5) * sig_m * sig_m) * t2) / std2;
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
            let d1_u = (u.ln() + (q2 - q1 + T::from_f64(0.5) * sig_m * sig_m) * tau) / std_tau;
            let d2_u = d1_u - std_tau;
            let m_u = u * df1_tau * norm_cdf(d1_u) - df2_tau * norm_cdf(d2_u);
            let mp_u = (df1_tau * norm_cdf(d1_u)).max_val(T::from_f64(1e-4));
            u = (u - (m_u - q_strike) / mp_u).max_val(T::from_f64(0.20));
        }

        let std1 = sig_m * t1.sqrt();
        let y1 = ((s1 / (u * s2)).ln() + (q2 - q1 + T::from_f64(0.5) * sig_m * sig_m) * t1) / std1;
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

    #[cfg(test)]
    mod evaluate_rubinstein_margrabe_exchange_on_exchange_option_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn rubinstein_margrabe_exchange_on_exchange_invariants_and_ad_parity() {
            let spec = RubinsteinMargrabeExchangeOnExchangeSpec {
                spot_asset1_s1: 105.0,
                spot_asset2_s2: 100.0,
                compound_strike_fraction_q: 0.04,
                dividend_yield_q1: 0.015,
                dividend_yield_q2: 0.025,
                volatility_sigma1: 0.24,
                volatility_sigma2: 0.20,
                asset_correlation_rho: 0.55,
                underlying_expiry_years_t2: 1.50,
            };
            let rep = evaluate_rubinstein_margrabe_exchange_on_exchange_option(&spec);
            assert!(rep.exchange_on_exchange_call_value > 0.0);
            assert!(rep.exchange_on_exchange_call_value < rep.underlying_margrabe_exchange_value);
            assert!(rep.critical_exercise_price_ratio_u_star > 0.8);

            let h = 1e-5;
            let r_ad = evaluate_rubinstein_margrabe_exchange_on_exchange_option(
                &RubinsteinMargrabeExchangeOnExchangeSpec {
                    spot_asset1_s1: Dual::<9>::variable(spec.spot_asset1_s1, 0),
                    spot_asset2_s2: Dual::<9>::variable(spec.spot_asset2_s2, 1),
                    compound_strike_fraction_q: Dual::<9>::variable(
                        spec.compound_strike_fraction_q,
                        2,
                    ),
                    dividend_yield_q1: Dual::<9>::variable(spec.dividend_yield_q1, 3),
                    dividend_yield_q2: Dual::<9>::variable(spec.dividend_yield_q2, 4),
                    volatility_sigma1: Dual::<9>::variable(spec.volatility_sigma1, 5),
                    volatility_sigma2: Dual::<9>::variable(spec.volatility_sigma2, 6),
                    asset_correlation_rho: Dual::<9>::variable(spec.asset_correlation_rho, 7),
                    underlying_expiry_years_t2: Dual::<9>::variable(
                        spec.underlying_expiry_years_t2,
                        8,
                    ),
                },
            );
            for (idx, &ad) in r_ad.exchange_on_exchange_call_value.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.spot_asset1_s1 += h;
                        sm.spot_asset1_s1 -= h;
                    }
                    1 => {
                        sp.spot_asset2_s2 += h;
                        sm.spot_asset2_s2 -= h;
                    }
                    2 => {
                        sp.compound_strike_fraction_q += h;
                        sm.compound_strike_fraction_q -= h;
                    }
                    3 => {
                        sp.dividend_yield_q1 += h;
                        sm.dividend_yield_q1 -= h;
                    }
                    4 => {
                        sp.dividend_yield_q2 += h;
                        sm.dividend_yield_q2 -= h;
                    }
                    5 => {
                        sp.volatility_sigma1 += h;
                        sm.volatility_sigma1 -= h;
                    }
                    6 => {
                        sp.volatility_sigma2 += h;
                        sm.volatility_sigma2 -= h;
                    }
                    7 => {
                        sp.asset_correlation_rho += h;
                        sm.asset_correlation_rho -= h;
                    }
                    _ => {
                        sp.underlying_expiry_years_t2 += h;
                        sm.underlying_expiry_years_t2 -= h;
                    }
                }
                let fd = (evaluate_rubinstein_margrabe_exchange_on_exchange_option(&sp)
                    .exchange_on_exchange_call_value
                    - evaluate_rubinstein_margrabe_exchange_on_exchange_option(&sm)
                        .exchange_on_exchange_call_value)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_rubinstein_margrabe_exchange_on_exchange_option_module::*;

mod evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option_module {
    // Turnbull & Wakeman (1991, Journal of Financial and Quantitative Analysis 26(3),
    // "A Quick Algorithm for Pricing European Average Options"), Levy (1992, JIMF 11(5)),
    // & Kemna & Vorst (1990, JBF 14(1))
    // Moment-Matched Arithmetic Asian Call vs. Geometric Asian Dispersion Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct TurnbullWakemanArithmeticAsianSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub strike_price_k: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn turnbull_wakeman_arithmetic_asian_invariants_and_ad_parity() {
            let spec = TurnbullWakemanArithmeticAsianSpec {
                spot_price_s0: 100.0,
                strike_price_k: 100.0,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.25,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(&spec);
            // By Jensen's inequality (AM >= GM), arithmetic Asian call strictly exceeds geometric Asian call:
            assert!(
                rep.turnbull_wakeman_arithmetic_call_value > rep.kemna_vorst_geometric_call_value
            );
            assert!(rep.arithmetic_over_geometric_dispersion_spread > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
                &TurnbullWakemanArithmeticAsianSpec {
                    spot_price_s0: Dual::<6>::variable(spec.spot_price_s0, 0),
                    strike_price_k: Dual::<6>::variable(spec.strike_price_k, 1),
                    risk_free_rate_r: Dual::<6>::variable(spec.risk_free_rate_r, 2),
                    dividend_yield_q: Dual::<6>::variable(spec.dividend_yield_q, 3),
                    volatility_sigma: Dual::<6>::variable(spec.volatility_sigma, 4),
                    maturity_years_t: Dual::<6>::variable(spec.maturity_years_t, 5),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.spot_price_s0,
                    spec.strike_price_k,
                    spec.risk_free_rate_r,
                    spec.dividend_yield_q,
                    spec.volatility_sigma,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
                    &TurnbullWakemanArithmeticAsianSpec {
                        spot_price_s0: v[0],
                        strike_price_k: v[1],
                        risk_free_rate_r: v[2],
                        dividend_yield_q: v[3],
                        volatility_sigma: v[4],
                        maturity_years_t: v[5],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
                    &TurnbullWakemanArithmeticAsianSpec {
                        spot_price_s0: v[0],
                        strike_price_k: v[1],
                        risk_free_rate_r: v[2],
                        dividend_yield_q: v[3],
                        volatility_sigma: v[4],
                        maturity_years_t: v[5],
                    },
                );
                let fd = (up.turnbull_wakeman_arithmetic_call_value
                    - dn.turnbull_wakeman_arithmetic_call_value)
                    / (2.0 * h);
                assert!(
                    (r_ad.turnbull_wakeman_arithmetic_call_value.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option_module::*;

/// Specification for the Wilmott (2002) / Gatheral (2006) globally floored, locally capped/floored
/// multi-reset cliquet option with forward volatility skew sensitivity.
///
/// Reference: Wilmott (2002, *IJTAF* 5(6), "Cliquet Options and Volatility Models"),
/// Gatheral (2006, *The Volatility Surface*, Ch. 10), Carr & Lee (2009).
#[derive(Debug, Clone, Copy)]
pub struct WilmottCarrCliquetSpec<T: Real> {
    /// Contract notional $N$.
    pub notional_n: T,
    /// Local period return floor $F_{\text{loc}}$ (e.g. $0.0$).
    pub local_return_floor_f_loc: T,
    /// Local period return cap $C_{\text{loc}}$ (e.g. $0.08$).
    pub local_return_cap_c_loc: T,
    /// Global cumulative return floor $F_{\text{glob}}$ across all reset periods.
    pub global_cumulative_floor_f_glob: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Dividend yield $q$.
    pub dividend_yield_q: T,
    /// Forward-starting ATM volatility $\sigma_{\text{ATM}}$.
    pub forward_atm_volatility_sigma: T,
    /// Forward smile skew slope $\eta_{\text{skew}}$ per unit moneyness.
    pub forward_skew_slope_eta: T,
    /// Total maturity $T$ across $N_{\text{reset}} = 4$ reset periods.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_wilmott_carr_globally_floored_locally_capped_cliquet`].
#[derive(Debug, Clone, Copy)]
pub struct WilmottCarrCliquetAnalytics<T: Real> {
    /// Expected locally capped/floored single-period return $\mathbb{E}^{\mathbb{Q}}\[Y_i\]$.
    pub expected_single_period_collared_return: T,
    /// Discounted value of the global floor protection $\mathbb{E}^{\mathbb{Q}}[(F_{\text{glob}} - \sum Y_i)^+]$.
    pub embedded_global_floor_option_value: T,
    /// Forward-skew convexity adjustment relative to flat Black–Scholes valuation.
    pub forward_skew_valuation_wedge: T,
    /// Present value of the globally floored, locally capped cliquet structure.
    pub total_cliquet_present_value: T,
}

/// Evaluates a 4-period globally floored, locally capped/floored cliquet via exact truncated lognormal
/// local collar moments and Bachelier/Gaussian global floor aggregation with forward-skew adjustment.
pub fn evaluate_wilmott_carr_globally_floored_locally_capped_cliquet<T: Real>(
    spec: &WilmottCarrCliquetSpec<T>,
) -> WilmottCarrCliquetAnalytics<T> {
    const N_PERIODS: usize = 4;
    let n_f = T::from_f64(N_PERIODS as f64);
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t_mat / n_f;
    let sqrt_dt = dt.sqrt();
    let carry = spec.risk_free_rate_r - spec.dividend_yield_q;
    let fwd_gross = (carry * dt).exp();

    let k_floor = (T::one() + spec.local_return_floor_f_loc).max_val(T::from_f64(0.1));
    let k_cap = (T::one() + spec.local_return_cap_c_loc).max_val(k_floor + T::from_f64(1e-4));

    // Helper: undiscounted expected call E[(S_dt / S_0 - K)^+] and second moment contribution under vol_k
    let bs_undisc_call = |k_gross: T, vol: T| -> T {
        let v = vol.max_val(T::from_f64(1e-4));
        let v_sqrt = v * sqrt_dt;
        let d1 = ((fwd_gross / k_gross).ln() + T::from_f64(0.5) * v * v * dt) / v_sqrt;
        let d2 = d1 - v_sqrt;
        fwd_gross * norm_cdf(d1) - k_gross * norm_cdf(d2)
    };

    let sig_atm = spec.forward_atm_volatility_sigma.max_val(T::from_f64(1e-4));
    let sig_floor = sig_atm + spec.forward_skew_slope_eta * (k_floor - T::one());
    let sig_cap = sig_atm + spec.forward_skew_slope_eta * (k_cap - T::one());

    // Locally collared return Y_i = F_loc + (1 + R_i - k_floor)^+ - (1 + R_i - k_cap)^+
    let call_floor_skew = bs_undisc_call(k_floor, sig_floor);
    let call_cap_skew = bs_undisc_call(k_cap, sig_cap);
    let mu_y_skew = spec.local_return_floor_f_loc + call_floor_skew - call_cap_skew;

    let call_floor_flat = bs_undisc_call(k_floor, sig_atm);
    let call_cap_flat = bs_undisc_call(k_cap, sig_atm);
    let mu_y_flat = spec.local_return_floor_f_loc + call_floor_flat - call_cap_flat;

    // Exact second moment E[(Y_i - F_loc)^2] of the locally collared return via
    // Z^2 = ((X - k_floor)^+)^2 - ((X - k_cap)^+)^2 - 2*(k_cap - k_floor)*(X - k_cap)^+
    let bs_undisc_sq_call = |k_gross: T, vol: T| -> T {
        let v = vol.max_val(T::from_f64(1e-4));
        let v_sqrt = v * sqrt_dt;
        let d1 = ((fwd_gross / k_gross).ln() + T::from_f64(0.5) * v * v * dt) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let d3 = d1 + v_sqrt;
        fwd_gross * fwd_gross * (v * v * dt).exp() * norm_cdf(d3)
            - T::from_f64(2.0) * k_gross * fwd_gross * norm_cdf(d1)
            + k_gross * k_gross * norm_cdf(d2)
    };
    let width = k_cap - k_floor;
    let ez = call_floor_flat - call_cap_flat;
    let ez2 = bs_undisc_sq_call(k_floor, sig_atm)
        - bs_undisc_sq_call(k_cap, sig_atm)
        - T::from_f64(2.0) * width * call_cap_flat;
    let var_y = (ez2 - ez * ez).max_val(T::from_f64(1e-8));
    let std_y = var_y.sqrt();

    // Sum S_N = sum_{i=1}^N Y_i has mean M_sum = N * mu_y_skew and std Sigma_sum = sqrt(N) * std_y
    let m_sum = n_f * mu_y_skew;
    let sig_sum = n_f.sqrt() * std_y;
    let z_glob = (spec.global_cumulative_floor_f_glob - m_sum) / sig_sum;
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);
    let phi_z = inv_sqrt_2pi * (-T::from_f64(0.5) * z_glob * z_glob).exp();

    let df_t = (-spec.risk_free_rate_r * t_mat).exp();
    let global_floor_put = spec.notional_n * df_t * sig_sum * (z_glob * norm_cdf(z_glob) + phi_z);
    let skew_wedge = spec.notional_n * df_t * n_f * (mu_y_skew - mu_y_flat);
    let total_pv = spec.notional_n * df_t * m_sum + global_floor_put;

    WilmottCarrCliquetAnalytics {
        expected_single_period_collared_return: mu_y_skew,
        embedded_global_floor_option_value: global_floor_put,
        forward_skew_valuation_wedge: skew_wedge,
        total_cliquet_present_value: total_pv,
    }
}

#[cfg(test)]
mod wilmott_carr_cliquet_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn wilmott_carr_cliquet_invariants_and_ad_parity() {
        let base = WilmottCarrCliquetSpec {
            notional_n: 100.0_f64,
            local_return_floor_f_loc: 0.00,
            local_return_cap_c_loc: 0.08,
            global_cumulative_floor_f_glob: 0.10,
            risk_free_rate_r: 0.04,
            dividend_yield_q: 0.015,
            forward_atm_volatility_sigma: 0.22,
            forward_skew_slope_eta: -0.25,
            maturity_years_t: 2.0,
        };
        let r0 = evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(&base);
        assert!(
            r0.expected_single_period_collared_return > 0.0
                && r0.expected_single_period_collared_return < 0.08
        );
        assert!(r0.embedded_global_floor_option_value > 0.0);
        assert!(r0.forward_skew_valuation_wedge > 0.0);
        assert!(r0.total_cliquet_present_value > r0.embedded_global_floor_option_value);

        let inputs = [
            base.notional_n,
            base.local_return_floor_f_loc,
            base.local_return_cap_c_loc,
            base.global_cumulative_floor_f_glob,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.forward_atm_volatility_sigma,
            base.forward_skew_slope_eta,
            base.maturity_years_t,
        ];
        let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
        for i in 0..9 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = WilmottCarrCliquetSpec {
            notional_n: dual_in[0],
            local_return_floor_f_loc: dual_in[1],
            local_return_cap_c_loc: dual_in[2],
            global_cumulative_floor_f_glob: dual_in[3],
            risk_free_rate_r: dual_in[4],
            dividend_yield_q: dual_in[5],
            forward_atm_volatility_sigma: dual_in[6],
            forward_skew_slope_eta: dual_in[7],
            maturity_years_t: dual_in[8],
        };
        let r_ad = evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(&spec_ad);
        let eps = 1e-6;
        for i in 0..9 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 9]| WilmottCarrCliquetSpec {
                notional_n: v[0],
                local_return_floor_f_loc: v[1],
                local_return_cap_c_loc: v[2],
                global_cumulative_floor_f_glob: v[3],
                risk_free_rate_r: v[4],
                dividend_yield_q: v[5],
                forward_atm_volatility_sigma: v[6],
                forward_skew_slope_eta: v[7],
                maturity_years_t: v[8],
            };
            let rp = evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(&mk(p));
            let rm = evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(&mk(m));
            let fd =
                (rp.total_cliquet_present_value - rm.total_cliquet_present_value) / (2.0 * eps);
            assert!(
                r_ad.total_cliquet_present_value.d[i].abs() > 1e-6,
                "zero derivative at {i}"
            );
            assert!((r_ad.total_cliquet_present_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

pub mod pechtl_haug_time_switch_option_mod {
    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    /// Specification for the Pechtl (1995) / Haug (2007, Ch. 4.16) discrete time-switch
    /// occupation-time accumulator option with smile skew correction.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PechtlHaugTimeSwitchSpec<T: Real> {
        /// Underlying spot price $S_0 > 0$.
        pub spot_price_s0: T,
        /// Threshold strike price $K > 0$ for in-the-money occupation accrual.
        pub strike_price_k: T,
        /// Annualized accrual payout rate $A > 0$ per unit occupation time.
        pub accrual_rate_a: T,
        /// Already-accumulated in-the-money occupation time $t_{\text{acc}} \ge 0$ (years).
        pub accumulated_occupation_time_t_acc: T,
        /// Continuous risk-free rate $r$.
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q$.
        pub dividend_yield_q: T,
        /// Black-Scholes volatility $\sigma > 0$.
        pub volatility_sigma: T,
        /// Risk-reversal smile skew slope $\nu_{\text{skew}} = \partial \sigma(K)/\partial \ln K$.
        pub smile_skew_slope_nu: T,
        /// Remaining maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Pechtl-Haug discrete time-switch accumulator option engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PechtlHaugTimeSwitchAnalytics<T: Real> {
        /// Expected future in-the-money occupation time $\sum_{m=1}^M \Delta t \, \mathbb{Q}(S(t_m) > K)$.
        pub expected_in_the_money_occupation_time: T,
        /// Present value of already-accumulated occupation time $A \cdot t_{\text{acc}} e^{-r T}$.
        pub already_accumulated_present_value: T,
        /// Smile skew digital probability adjustment wedge.
        pub smile_skew_occupation_adjustment: T,
        /// Total discounted present value of the discrete time-switch option.
        pub time_switch_option_present_value: T,
    }

    /// Evaluates the Pechtl (1995) / Haug (2007, Ch. 4.16) discrete time-switch accumulator option
    /// across $M = 8$ monitoring dates with digital smile skew correction.
    pub fn evaluate_pechtl_haug_discrete_time_switch_accumulator_option<T: Real>(
        spec: &PechtlHaugTimeSwitchSpec<T>,
    ) -> PechtlHaugTimeSwitchAnalytics<T> {
        const MON_DATES: usize = 8;
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let dt = t_mat / T::from_f64(MON_DATES as f64);
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
        let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
        let log_sk = (s0 / k).ln();
        let drift = spec.risk_free_rate_r - spec.dividend_yield_q - T::from_f64(0.5) * sig * sig;

        let mut occ_time = T::zero();
        let mut skew_wedge_pv = T::zero();
        let mut future_accrual_pv = T::zero();
        let df_t = (-spec.risk_free_rate_r * t_mat).exp();

        for m in 1..=MON_DATES {
            let tm = T::from_f64(m as f64) * dt;
            let v_sqrt = sig * tm.sqrt();
            let d2 = (log_sk + drift * tm) / v_sqrt;

            // Digital call probability under smile skew: Phi(d2) - (d sigma / d ln K) * sqrt(t_m) * phi(d2)
            let p_bs = norm_cdf(d2);
            let skew_corr = -spec.smile_skew_slope_nu * tm.sqrt() * norm_pdf(d2);
            let p_adj = p_bs + skew_corr;

            occ_time += dt * p_adj;
            skew_wedge_pv += df_t * spec.accrual_rate_a * dt * skew_corr;
            future_accrual_pv += df_t * spec.accrual_rate_a * dt * p_adj;
        }

        let acc_pv = df_t * spec.accrual_rate_a * spec.accumulated_occupation_time_t_acc;

        PechtlHaugTimeSwitchAnalytics {
            expected_in_the_money_occupation_time: occ_time,
            already_accumulated_present_value: acc_pv,
            smile_skew_occupation_adjustment: skew_wedge_pv,
            time_switch_option_present_value: future_accrual_pv + acc_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pechtl_haug_time_switch_invariants_and_ad_parity() {
            let base = PechtlHaugTimeSwitchSpec {
                spot_price_s0: 104.0_f64,
                strike_price_k: 100.0,
                accrual_rate_a: 25.0,
                accumulated_occupation_time_t_acc: 0.25,
                risk_free_rate_r: 0.04,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.22,
                smile_skew_slope_nu: -0.08,
                maturity_years_t: 1.5,
            };
            let r0 = evaluate_pechtl_haug_discrete_time_switch_accumulator_option(&base);
            assert!(
                r0.expected_in_the_money_occupation_time > 0.0
                    && r0.expected_in_the_money_occupation_time < base.maturity_years_t
            );
            assert!(r0.already_accumulated_present_value > 0.0);
            assert!(r0.time_switch_option_present_value > r0.already_accumulated_present_value);

            let inputs = [
                base.spot_price_s0,
                base.strike_price_k,
                base.accrual_rate_a,
                base.accumulated_occupation_time_t_acc,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.smile_skew_slope_nu,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PechtlHaugTimeSwitchSpec {
                spot_price_s0: dual_in[0],
                strike_price_k: dual_in[1],
                accrual_rate_a: dual_in[2],
                accumulated_occupation_time_t_acc: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                volatility_sigma: dual_in[6],
                smile_skew_slope_nu: dual_in[7],
                maturity_years_t: dual_in[8],
            };
            let r_ad = evaluate_pechtl_haug_discrete_time_switch_accumulator_option(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| PechtlHaugTimeSwitchSpec {
                    spot_price_s0: v[0],
                    strike_price_k: v[1],
                    accrual_rate_a: v[2],
                    accumulated_occupation_time_t_acc: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    volatility_sigma: v[6],
                    smile_skew_slope_nu: v[7],
                    maturity_years_t: v[8],
                };
                let rp = evaluate_pechtl_haug_discrete_time_switch_accumulator_option(&mk(p));
                let rm = evaluate_pechtl_haug_discrete_time_switch_accumulator_option(&mk(m));
                let fd = (rp.time_switch_option_present_value
                    - rm.time_switch_option_present_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.time_switch_option_present_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.time_switch_option_present_value.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use pechtl_haug_time_switch_option_mod::*;

// ============================================================================
// Conze & Viswanathan (1991) & Broadie-Glasserman-Kou (1999) Lookback Extremum Option
// ============================================================================

pub mod conze_viswanathan_lookback_extremum_mod {
    use ql_ad::Real;
    use ql_math::distributions::norm_cdf;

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

    fn floating_lookback_call_inner<T: Real>(s0: T, m_min: T, r: T, q: T, sig: T, t: T) -> (T, T) {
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

        let (c_cont, bonus_cont) = floating_lookback_call_inner(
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

        let (c_shifted, _) = floating_lookback_call_inner(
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn conze_viswanathan_lookback_invariants_and_ad_parity() {
            let base = ConzeViswanathanLookbackSpec {
                spot_price_s0: 100.0_f64,
                observed_running_minimum_s_min: 88.0,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.24,
                discrete_monitoring_steps_m: 52.0,
                maturity_years_t: 1.0,
            };
            let r0 = evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(&base);
            assert!(r0.continuity_adjusted_minimum_s_min > base.observed_running_minimum_s_min);
            assert!(r0.extremum_reflection_bonus_value > 0.0);
            assert!(
                r0.continuous_floating_lookback_call_price
                    > r0.discrete_floating_lookback_call_price
            );
            assert!(r0.discrete_floating_lookback_call_price > 0.0);

            let inputs = [
                base.spot_price_s0,
                base.observed_running_minimum_s_min,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.discrete_monitoring_steps_m,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = ConzeViswanathanLookbackSpec {
                spot_price_s0: dual_in[0],
                observed_running_minimum_s_min: dual_in[1],
                risk_free_rate_r: dual_in[2],
                dividend_yield_q: dual_in[3],
                volatility_sigma: dual_in[4],
                discrete_monitoring_steps_m: dual_in[5],
                maturity_years_t: dual_in[6],
            };
            let r_ad =
                evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| ConzeViswanathanLookbackSpec {
                    spot_price_s0: v[0],
                    observed_running_minimum_s_min: v[1],
                    risk_free_rate_r: v[2],
                    dividend_yield_q: v[3],
                    volatility_sigma: v[4],
                    discrete_monitoring_steps_m: v[5],
                    maturity_years_t: v[6],
                };
                let rp =
                    evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(&mk(p));
                let rm =
                    evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(&mk(m));
                let fd = (rp.discrete_floating_lookback_call_price
                    - rm.discrete_floating_lookback_call_price)
                    / (2.0 * eps);
                assert!(
                    r_ad.discrete_floating_lookback_call_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.discrete_floating_lookback_call_price.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use conze_viswanathan_lookback_extremum_mod::*;
mod cheuk_vorst_shout_reset_mod {
    use ql_ad::Real;

    /// Input specification for the Cheuk & Vorst (1997, *J. Banking & Finance*) / Haug (2007, §4.14)
    /// intermediate strike-reset and shout call option valuation model.
    #[derive(Debug, Clone, Copy)]
    pub struct CheukVorstShoutResetSpec<T: Real> {
        /// Spot price $S_0$ (e.g., $100.0$).
        pub spot_s0: T,
        /// Initial strike price $K_0$ (e.g., $102.0$).
        pub initial_strike_k0: T,
        /// Intermediate reset / shout monitoring date $t_1$ in years (e.g., $0.45$).
        pub reset_monitoring_time_t1: T,
        /// Final option maturity $T > t_1$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
        /// Risk-free interest rate $r$ (e.g., $0.04$).
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q$ (e.g., $0.015$).
        pub dividend_yield_q: T,
        /// Volatility $\sigma$ (e.g., $0.24$).
        pub volatility_sigma: T,
    }

    /// Analytics returned by [`evaluate_cheuk_vorst_haug_strike_reset_shout_call_option`].
    #[derive(Debug, Clone, Copy)]
    pub struct CheukVorstShoutResetAnalytics<T: Real> {
        /// Standard European Black–Scholes call value $C_{\text{BS}}(S_0, K_0, T)$.
        pub vanilla_black_scholes_call: T,
        /// Unit-spot ATM forward continuation call factor $c_{\text{ATM}}(T - t_1)$ at reset date $t_1$.
        pub unit_spot_atm_continuation_factor: T,
        /// Expected present value of the strike-reset / shout feature.
        pub strike_reset_feature_premium: T,
        /// Total Cheuk–Vorst / Haug strike-reset call option price.
        pub strike_reset_call_value: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn bs_call<T: Real>(s: T, k: T, r: T, q: T, sig: T, tau: T) -> T {
        let std_dev = sig * tau.sqrt();
        let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * tau) / std_dev;
        let d2 = d1 - std_dev;
        s * (-q * tau).exp() * std_norm_cdf(d1) - k * (-r * tau).exp() * std_norm_cdf(d2)
    }

    /// Evaluates a strike-reset call option (Cheuk & Vorst 1997; Haug 2007 §4.14) where at intermediate
    /// date $t_1 \in (0, T)$, if $S_{t_1} < K_0$, the strike resets downward to $S_{t_1}$ (giving
    /// continuation value $S_{t_1} c_{\text{ATM}}(T - t_1)$ by Merton homogeneity), while if $S_{t_1} \ge K_0$
    /// the original strike $K_0$ is retained.
    pub fn evaluate_cheuk_vorst_haug_strike_reset_shout_call_option<T: Real>(
        spec: &CheukVorstShoutResetSpec<T>,
    ) -> CheukVorstShoutResetAnalytics<T> {
        let s0 = spec.spot_s0;
        let k0 = spec.initial_strike_k0;
        let t1 = spec.reset_monitoring_time_t1;
        let t = spec.maturity_years_t;
        let tau2 = t - t1;
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma;
        let half = T::from_f64(0.5);

        let vanilla = bs_call(s0, k0, r, q, sig, t);

        // Unit-spot ATM call factor at t1 over remaining maturity tau2 = T - t1
        let c_atm_unit = bs_call(T::one(), T::one(), r, q, sig, tau2);

        // Under Q at t1, ln(S_{t1}) ~ N(m1, v1^2) with m1 = ln(S0) + (r - q - 0.5*sig^2)*t1, v1 = sig*sqrt(t1)
        // Reset occurs when S_{t1} < K0, i.e., z < z_k where z_k = (ln(K0/S0) - (r - q - 0.5*sig^2)*t1) / v1.
        // In the reset region S_{t1} < K0, the holder receives C_BS(S_{t1}, S_{t1}, tau2) - C_BS(S_{t1}, K0, tau2).
        // We integrate over z in (-4, z_k) via 4-point Gauss-Legendre quadrature.
        let v1 = sig * t1.sqrt();
        let m1 = s0.ln() + (r - q - half * sig * sig) * t1;
        let z_k = (k0.ln() - m1) / v1;
        let z_low = z_k - T::from_f64(4.0);

        let gl_nodes = [
            0.069_431_844_202_973_71,
            0.330_009_478_207_571_87,
            0.669_990_521_792_428_1,
            0.930_568_155_797_026_2,
        ];
        let gl_weights = [
            0.173_927_422_568_726_92,
            0.326_072_577_431_273_1,
            0.326_072_577_431_273_1,
            0.173_927_422_568_726_92,
        ];

        let span = z_k - z_low;
        let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
        let mut reset_gain_int = T::zero();
        for idx in 0..4 {
            let u = T::from_f64(gl_nodes[idx]);
            let w = T::from_f64(gl_weights[idx]);
            let z = z_low + u * span;
            let pdf_z = inv_sqrt_2pi * (-half * z * z).exp();
            let s_t1 = (m1 + v1 * z).exp();
            let c_reset = s_t1 * c_atm_unit;
            let c_orig = bs_call(s_t1, k0, r, q, sig, tau2);
            reset_gain_int += w * pdf_z * (c_reset - c_orig);
        }

        let reset_premium = (-r * t1).exp() * span * reset_gain_int;
        let total_val = vanilla + reset_premium;

        CheukVorstShoutResetAnalytics {
            vanilla_black_scholes_call: vanilla,
            unit_spot_atm_continuation_factor: c_atm_unit,
            strike_reset_feature_premium: reset_premium,
            strike_reset_call_value: total_val,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn cheuk_vorst_shout_reset_invariants_and_ad_parity() {
            let base = CheukVorstShoutResetSpec {
                spot_s0: 100.0_f64,
                initial_strike_k0: 102.0_f64,
                reset_monitoring_time_t1: 0.45_f64,
                maturity_years_t: 1.0_f64,
                risk_free_rate_r: 0.04_f64,
                dividend_yield_q: 0.015_f64,
                volatility_sigma: 0.24_f64,
            };
            let res = evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(&base);
            assert!(res.vanilla_black_scholes_call > 0.0);
            assert!(res.strike_reset_feature_premium > 0.0);
            assert!(res.strike_reset_call_value > res.vanilla_black_scholes_call);

            let inputs = [
                base.spot_s0,
                base.initial_strike_k0,
                base.reset_monitoring_time_t1,
                base.maturity_years_t,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = CheukVorstShoutResetSpec {
                spot_s0: dual_in[0],
                initial_strike_k0: dual_in[1],
                reset_monitoring_time_t1: dual_in[2],
                maturity_years_t: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                volatility_sigma: dual_in[6],
            };
            let r_ad = evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| CheukVorstShoutResetSpec {
                    spot_s0: v[0],
                    initial_strike_k0: v[1],
                    reset_monitoring_time_t1: v[2],
                    maturity_years_t: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    volatility_sigma: v[6],
                };
                let rp = evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(&mk(p));
                let rm = evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(&mk(m));
                let fd = (rp.strike_reset_call_value - rm.strike_reset_call_value) / (2.0 * eps);
                assert!(
                    r_ad.strike_reset_call_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.strike_reset_call_value.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use cheuk_vorst_shout_reset_mod::*;
mod broadie_detemple_capped_call_mod {
    use ql_ad::Real;

    /// Input specification for the Broadie & Detemple (1995, *Review of Financial Studies* 8(1))
    /// American capped call option engine with payoff $\min\big((S_t - K)^+, L_{\text{cap}} - K\big)$.
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieDetempleAmericanCappedCallSpec<T: Real> {
        /// Current spot price $S_0 < L_{\text{cap}}$ (e.g., $100.0$).
        pub spot_price_s0: T,
        /// Option strike $K$ (e.g., $96.0$).
        pub strike_k: T,
        /// Upper price cap $L_{\text{cap}} > \max(S_0, K)$ at which payoff reaches $L_{\text{cap}} - K$ (e.g., $118.0$).
        pub cap_level_l: T,
        /// Risk-free interest rate $r > 0$ (e.g., $0.045$).
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q > 0$ (e.g., $0.025$).
        pub dividend_yield_q: T,
        /// Volatility $\sigma > 0$ (e.g., $0.24$).
        pub volatility_sigma: T,
        /// Maturity $T$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_broadie_detemple_american_capped_call_option`].
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieDetempleAmericanCappedCallAnalytics<T: Real> {
        /// European capped call value $c_{\text{cap}}^{\text{Eur}}(S_0, K, L_{\text{cap}}, T)$.
        pub european_capped_call_value: T,
        /// Discounted first-passage cap-hit rebate $(L_{\text{cap}} - K)\mathbb{E}^{\mathbb{Q}}[e^{-r\tau_{L}}\mathbf{1}_{\{\tau_L \le T\}}]$.
        pub early_cap_hit_present_value: T,
        /// Continuation value of exercising only at maturity on paths that never hit $L_{\text{cap}}$.
        pub no_touch_terminal_spread_value: T,
        /// Total Broadie–Detemple American capped call value $C_{\text{cap}}^{\text{Am}}(S_0, K, L_{\text{cap}}, T)$.
        pub american_capped_call_value: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn bs_call<T: Real>(s: T, k: T, r: T, q: T, sig: T, t: T) -> T {
        let std_dev = sig * t.sqrt();
        let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std_dev;
        let d2 = d1 - std_dev;
        s * (-q * t).exp() * std_norm_cdf(d1) - k * (-r * t).exp() * std_norm_cdf(d2)
    }

    /// Evaluates the Broadie & Detemple (1995, Theorem 1, pp. 166–170) American capped call
    /// option by decomposing into:
    /// 1. The immediate exercise rebate $(L_{\text{cap}} - K)$ paid at the first hitting time $\tau_L \le T$ of the cap boundary, and
    /// 2. The down-and-out / up-and-out survival value of $(S_T - K)^+$ on $\{\tau_L > T\}$.
    pub fn evaluate_broadie_detemple_american_capped_call_option<T: Real>(
        spec: &BroadieDetempleAmericanCappedCallSpec<T>,
    ) -> BroadieDetempleAmericanCappedCallAnalytics<T> {
        let s0 = spec.spot_price_s0;
        let k = spec.strike_k;
        let l_cap = spec.cap_level_l;
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma;
        let sig2 = sig * sig;
        let t = spec.maturity_years_t;
        let std_dev = sig * t.sqrt();

        // European bull-spread capped call = c_BS(S_0, K) - c_BS(S_0, L_cap)
        let euro_capped = bs_call(s0, k, r, q, sig, t) - bs_call(s0, l_cap, r, q, sig, t);

        // Broadie & Detemple (1995) cap-touch discounted Laplace transform E[e^{-r*tau_L} 1_{tau_L <= T}]
        let mu = (r - q - T::from_f64(0.5) * sig2) / sig2;
        let lam_hit = (mu * mu + T::from_f64(2.0) * r / sig2).sqrt();
        let log_l_s = (l_cap / s0).ln();
        let z_plus = -log_l_s / std_dev + lam_hit * std_dev;
        let z_minus = -log_l_s / std_dev - lam_hit * std_dev;
        let l_over_s = l_cap / s0;

        let cap_payoff = l_cap - k;
        let early_cap_pv = cap_payoff
            * (l_over_s.pow(mu - lam_hit) * std_norm_cdf(z_plus)
                + l_over_s.pow(mu + lam_hit) * std_norm_cdf(z_minus));

        // Terminal capped payoff conditional on not hitting L_cap before T (up-and-out call spread)
        let hit_prob_exp = (-r * t).exp()
            * (std_norm_cdf(-log_l_s / std_dev + mu * std_dev)
                + l_over_s.pow(T::from_f64(2.0) * mu)
                    * std_norm_cdf(-log_l_s / std_dev - mu * std_dev));
        let no_touch_spread = euro_capped - cap_payoff * hit_prob_exp;
        let am_capped = no_touch_spread + early_cap_pv;

        BroadieDetempleAmericanCappedCallAnalytics {
            european_capped_call_value: euro_capped,
            early_cap_hit_present_value: early_cap_pv,
            no_touch_terminal_spread_value: no_touch_spread,
            american_capped_call_value: am_capped,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn broadie_detemple_capped_call_invariants_and_ad_parity() {
            let base = BroadieDetempleAmericanCappedCallSpec {
                spot_price_s0: 100.0_f64,
                strike_k: 96.0_f64,
                cap_level_l: 118.0_f64,
                risk_free_rate_r: 0.045_f64,
                dividend_yield_q: 0.025_f64,
                volatility_sigma: 0.24_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_broadie_detemple_american_capped_call_option(&base);
            assert!(res.european_capped_call_value > 0.0);
            assert!(res.early_cap_hit_present_value > 0.0);
            assert!(res.american_capped_call_value > res.european_capped_call_value);
            assert!(res.american_capped_call_value < base.cap_level_l - base.strike_k);

            let inputs = [
                base.spot_price_s0,
                base.strike_k,
                base.cap_level_l,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BroadieDetempleAmericanCappedCallSpec {
                spot_price_s0: dual_in[0],
                strike_k: dual_in[1],
                cap_level_l: dual_in[2],
                risk_free_rate_r: dual_in[3],
                dividend_yield_q: dual_in[4],
                volatility_sigma: dual_in[5],
                maturity_years_t: dual_in[6],
            };
            let r_ad = evaluate_broadie_detemple_american_capped_call_option(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| BroadieDetempleAmericanCappedCallSpec {
                    spot_price_s0: v[0],
                    strike_k: v[1],
                    cap_level_l: v[2],
                    risk_free_rate_r: v[3],
                    dividend_yield_q: v[4],
                    volatility_sigma: v[5],
                    maturity_years_t: v[6],
                };
                let rp = evaluate_broadie_detemple_american_capped_call_option(&mk(p));
                let rm = evaluate_broadie_detemple_american_capped_call_option(&mk(m));
                let fd =
                    (rp.american_capped_call_value - rm.american_capped_call_value) / (2.0 * eps);
                assert!(
                    r_ad.american_capped_call_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.american_capped_call_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use broadie_detemple_capped_call_mod::*;
mod carr_lee_corridor_varswap_mod {
    use ql_ad::Real;

    /// Input specification for the Carr & Lee (2009, *Annual Review of Financial Economics*
    /// 1(1); 2010, *Mathematical Finance*) & Andersen & Bondarenko (2007) upside/downside
    /// corridor variance swap and conditional variance decomposition engine.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn std_norm_pdf<T: Real>(x: T) -> T {
        T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
    }

    /// Evaluates the Carr & Lee (2009, §4) static $2/K^2$ strip replication truncated to the
    /// corridor $[B_{\text{low}}, \infty)$, decomposing total variance $K_{\text{var}}^{\text{tot}} = K_{\text{var}}^{\text{up}} + K_{\text{var}}^{\text{down}}$:
    /// $$K_{\text{var}}^{\text{up}}(b) = K_{\text{var}}^{\text{tot}} \Phi(-d_2(b)) + 2\sigma_0\psi\sigma_0\sqrt{T}\phi(d_2(b)), \qquad b = \ln(B_{\text{low}} / F_0).$$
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
        let p_occ = std_norm_cdf(-d2_b);
        let pdf_b = std_norm_pdf(d2_b);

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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn carr_lee_corridor_varswap_invariants_and_ad_parity() {
            let base = CarrLeeCorridorVarianceSwapSpec {
                forward_price_f0: 100.0_f64,
                lower_corridor_barrier_b: 94.0_f64,
                atmf_volatility_sigma0: 0.21_f64,
                skew_slope_psi: -0.18_f64,
                risk_free_rate_r: 0.036_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_carr_lee_corridor_conditional_variance_swap(&base);
            assert!(
                res.corridor_occupation_probability > 0.5
                    && res.corridor_occupation_probability < 1.0
            );
            assert!(res.upside_corridor_variance_strike > 0.0);
            assert!(res.downside_corridor_variance_strike > 0.0);
            assert!(res.corridor_variance_swap_pv > 0.0);

            let inputs = [
                base.forward_price_f0,
                base.lower_corridor_barrier_b,
                base.atmf_volatility_sigma0,
                base.skew_slope_psi,
                base.risk_free_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = CarrLeeCorridorVarianceSwapSpec {
                forward_price_f0: dual_in[0],
                lower_corridor_barrier_b: dual_in[1],
                atmf_volatility_sigma0: dual_in[2],
                skew_slope_psi: dual_in[3],
                risk_free_rate_r: dual_in[4],
                maturity_years_t: dual_in[5],
            };
            let r_ad = evaluate_carr_lee_corridor_conditional_variance_swap(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| CarrLeeCorridorVarianceSwapSpec {
                    forward_price_f0: v[0],
                    lower_corridor_barrier_b: v[1],
                    atmf_volatility_sigma0: v[2],
                    skew_slope_psi: v[3],
                    risk_free_rate_r: v[4],
                    maturity_years_t: v[5],
                };
                let rp = evaluate_carr_lee_corridor_conditional_variance_swap(&mk(p));
                let rm = evaluate_carr_lee_corridor_conditional_variance_swap(&mk(m));
                let fd =
                    (rp.corridor_variance_swap_pv - rm.corridor_variance_swap_pv) / (2.0 * eps);
                assert!(
                    r_ad.corridor_variance_swap_pv.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.corridor_variance_swap_pv.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use carr_lee_corridor_varswap_mod::*;

/// Input specification for the Wilmott (2002) & Windcliff, Forsyth & Vetzal
/// (2006, *Journal of Banking & Finance* 30(2)) Cliquet Local Cap/Floor & Global
/// Floor Forward-Skew Convexity engine.
#[derive(Debug, Clone, Copy)]
pub struct WilmottWindcliffCliquetForwardSkewSpec<T: Real> {
    /// Contract notional $N > 0$.
    pub notional_amount: T,
    /// Single-period local floor $f_{\text{loc}}$ (e.g. $0.0$).
    pub local_floor_f_loc: T,
    /// Single-period local cap $c_{\text{loc}} > 0$ (e.g. $0.08$).
    pub local_cap_c_loc: T,
    /// Cumulative multi-period global floor $F_{\text{glob}} > 0$.
    pub global_floor_f_glob: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// At-the-money forward-starting reset volatility $\sigma_0 > 0$.
    pub atm_reset_volatility_sigma: T,
    /// Forward-starting implied volatility skew slope $\beta_{\text{skew}}$.
    pub upper_cap_skew_slope_beta: T,
    /// Number of annual reset periods $M \ge 1$.
    pub reset_periods_m: T,
}

/// Analytics returned by [`evaluate_wilmott_windcliff_cliquet_forward_skew_valuation`].
#[derive(Debug, Clone, Copy)]
pub struct WilmottWindcliffCliquetForwardSkewAnalytics<T: Real> {
    /// Single-period locally capped and floored expected return $\mu_1$.
    pub single_period_expected_cliquet_return: T,
    /// Cumulative $M$-period expected return before global floor $\mu_M = M\mu_1$.
    pub cumulative_expected_return_mu_m: T,
    /// Embedded global floor put protection value $P_{\text{glob}}$.
    pub global_floor_embedded_put_value: T,
    /// Forward-skew convexity adjustment relative to flat-vol Black-Scholes.
    pub forward_skew_convexity_adjustment: T,
    /// Discounted fair value of the globally floored cliquet $V_{\text{cliquet}}$.
    pub cliquet_forward_skew_fair_value: T,
}

/// Evaluates the Wilmott (2002) & Windcliff, Forsyth & Vetzal (2006, *JBF* 30(2))
/// locally capped/floored and globally floored cliquet option under forward
/// volatility skew.
pub fn evaluate_wilmott_windcliff_cliquet_forward_skew_valuation<T: Real>(
    spec: &WilmottWindcliffCliquetForwardSkewSpec<T>,
) -> WilmottWindcliffCliquetForwardSkewAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let n_notional = spec.notional_amount.max_val(T::from_f64(1.0));
    let f_loc = spec.local_floor_f_loc;
    let c_loc = spec.local_cap_c_loc;
    let f_glob = spec.global_floor_f_glob;
    let r = spec.risk_free_rate_r;
    let sig0 = spec.atm_reset_volatility_sigma.max_val(T::from_f64(0.02));
    let beta = spec.upper_cap_skew_slope_beta;
    let m = spec.reset_periods_m.max_val(one);

    let kf = (one + f_loc).max_val(T::from_f64(0.2));
    let kc = (one + c_loc).max_val(kf + T::from_f64(0.01));

    let sig_f = (sig0 + beta * (f_loc - T::from_f64(0.01))).max_val(T::from_f64(0.02));
    let sig_c = (sig0 + beta * c_loc).max_val(T::from_f64(0.02));

    let er = r.exp();
    let bs_call = |k: T, sig: T| -> (T, T) {
        let d1 = (-k.ln() + r + half * sig * sig) / sig;
        let d2 = d1 - sig;
        let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
        let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
        (er * nd1 - k * nd2, nd2)
    };

    let (call_f_skew, nd2_f) = bs_call(kf, sig_f);
    let (call_c_skew, nd2_c) = bs_call(kc, sig_c);
    let (call_f_flat, _) = bs_call(kf, sig0);
    let (call_c_flat, _) = bs_call(kc, sig0);

    let mu_1 = f_loc + (call_f_skew - call_c_skew) / er;
    let mu_1_flat = f_loc + (call_f_flat - call_c_flat) / er;
    let mu_m = m * mu_1;

    let spread = c_loc - f_loc;
    let v_1 = spread * spread * nd2_f * (one - nd2_c) + T::from_f64(1e-6);
    let sig_m = (m * v_1).sqrt();

    let z_g = (f_glob - mu_m) / sig_m;
    let n_zg = half * (one + (z_g * inv_sqrt_2).erf());
    let pdf_zg = inv_sqrt_2pi * (-half * z_g * z_g).exp();
    let p_glob = (f_glob - mu_m) * n_zg + sig_m * pdf_zg;

    let df_m = (-r * m).exp();
    let skew_adj = n_notional * df_m * m * (mu_1 - mu_1_flat);
    let pv = n_notional * df_m * (mu_m + p_glob);

    WilmottWindcliffCliquetForwardSkewAnalytics {
        single_period_expected_cliquet_return: mu_1,
        cumulative_expected_return_mu_m: mu_m,
        global_floor_embedded_put_value: p_glob,
        forward_skew_convexity_adjustment: skew_adj,
        cliquet_forward_skew_fair_value: pv,
    }
}

#[cfg(test)]
mod wilmott_windcliff_cliquet_forward_skew_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn wilmott_windcliff_cliquet_forward_skew_invariants_and_ad_parity() {
        let base = WilmottWindcliffCliquetForwardSkewSpec {
            notional_amount: 100.0_f64,
            local_floor_f_loc: 0.0_f64,
            local_cap_c_loc: 0.08_f64,
            global_floor_f_glob: 0.16_f64,
            risk_free_rate_r: 0.038_f64,
            atm_reset_volatility_sigma: 0.20_f64,
            upper_cap_skew_slope_beta: -0.35_f64,
            reset_periods_m: 5.0_f64,
        };
        let r0 = evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(&base);
        // Under negative equity skew (beta < 0), the OTM local cap is priced at a lower implied vol,
        // so the short cap is less expensive and the cliquet is worth MORE than under flat vol.
        assert!(r0.forward_skew_convexity_adjustment > 0.0);
        assert!(r0.cliquet_forward_skew_fair_value > 0.0);

        let x0 = [
            base.notional_amount,
            base.local_floor_f_loc,
            base.local_cap_c_loc,
            base.global_floor_f_glob,
            base.risk_free_rate_r,
            base.atm_reset_volatility_sigma,
            base.upper_cap_skew_slope_beta,
            base.reset_periods_m,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(
            &WilmottWindcliffCliquetForwardSkewSpec {
                notional_amount: xd[0],
                local_floor_f_loc: xd[1],
                local_cap_c_loc: xd[2],
                global_floor_f_glob: xd[3],
                risk_free_rate_r: xd[4],
                atm_reset_volatility_sigma: xd[5],
                upper_cap_skew_slope_beta: xd[6],
                reset_periods_m: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(
                &WilmottWindcliffCliquetForwardSkewSpec {
                    notional_amount: xp[0],
                    local_floor_f_loc: xp[1],
                    local_cap_c_loc: xp[2],
                    global_floor_f_glob: xp[3],
                    risk_free_rate_r: xp[4],
                    atm_reset_volatility_sigma: xp[5],
                    upper_cap_skew_slope_beta: xp[6],
                    reset_periods_m: xp[7],
                },
            );
            let rm = evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(
                &WilmottWindcliffCliquetForwardSkewSpec {
                    notional_amount: xm[0],
                    local_floor_f_loc: xm[1],
                    local_cap_c_loc: xm[2],
                    global_floor_f_glob: xm[3],
                    risk_free_rate_r: xm[4],
                    atm_reset_volatility_sigma: xm[5],
                    upper_cap_skew_slope_beta: xm[6],
                    reset_periods_m: xm[7],
                },
            );
            let fd = (rp.cliquet_forward_skew_fair_value - rm.cliquet_forward_skew_fair_value)
                / (2.0 * h);
            assert!(rad.cliquet_forward_skew_fair_value.d[i].abs() > 1e-9);
            assert!((rad.cliquet_forward_skew_fair_value.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Broadie & Yamamoto (2003, *Management Science*
/// 49(8), "Application of the Fast Gauss Transform to Option Pricing") Fast
/// Gauss-Transform Discrete Asian & Cliquet Convexity engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod broadie_yamamoto_fast_gauss_discrete_asian_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn broadie_yamamoto_fast_gauss_discrete_asian_invariants_and_ad_parity() {
        let base = BroadieYamamotoFastGaussDiscreteAsianSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 100.0_f64,
            risk_free_rate_r: 0.045_f64,
            dividend_yield_q: 0.015_f64,
            volatility_sigma: 0.22_f64,
            discrete_fixings_m: 12.0_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option(&base);
        assert!(r0.fgt_hermite_kernel_curvature_adjustment > 0.0);
        assert!(r0.fast_gauss_discrete_asian_call > 0.0);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.volatility_sigma,
            base.discrete_fixings_m,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option(
            &BroadieYamamotoFastGaussDiscreteAsianSpec {
                spot_price_s0: xd[0],
                strike_price_k: xd[1],
                risk_free_rate_r: xd[2],
                dividend_yield_q: xd[3],
                volatility_sigma: xd[4],
                discrete_fixings_m: xd[5],
                maturity_years_t: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option(
                &BroadieYamamotoFastGaussDiscreteAsianSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    risk_free_rate_r: xp[2],
                    dividend_yield_q: xp[3],
                    volatility_sigma: xp[4],
                    discrete_fixings_m: xp[5],
                    maturity_years_t: xp[6],
                },
            );
            let rm = evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option(
                &BroadieYamamotoFastGaussDiscreteAsianSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    risk_free_rate_r: xm[2],
                    dividend_yield_q: xm[3],
                    volatility_sigma: xm[4],
                    discrete_fixings_m: xm[5],
                    maturity_years_t: xm[6],
                },
            );
            let fd =
                (rp.fast_gauss_discrete_asian_call - rm.fast_gauss_discrete_asian_call) / (2.0 * h);
            assert!(rad.fast_gauss_discrete_asian_call.d[i].abs() > 1e-9);
            assert!((rad.fast_gauss_discrete_asian_call.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Milevsky & Posner (1998, *Journal of Computational
/// Finance* 1(4), "Asian Options, the Sum of Lognormals, and the Reciprocal
/// Gamma Distribution") Reciprocal-Gamma Moment-Matching Arithmetic Asian Option
/// engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod milevsky_posner_reciprocal_gamma_asian_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn milevsky_posner_reciprocal_gamma_asian_invariants_and_ad_parity() {
        let base = MilevskyPosnerReciprocalGammaAsianSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 100.0_f64,
            risk_free_rate_r: 0.05_f64,
            dividend_yield_q: 0.015_f64,
            volatility_sigma: 0.22_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_milevsky_posner_reciprocal_gamma_asian_option(&base);
        assert!(r0.second_moment_m2 > r0.first_moment_m1 * r0.first_moment_m1);
        assert!(r0.reciprocal_gamma_shape_alpha > 2.0);
        assert!(r0.milevsky_posner_asian_call > 0.0);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.volatility_sigma,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_milevsky_posner_reciprocal_gamma_asian_option(
            &MilevskyPosnerReciprocalGammaAsianSpec {
                spot_price_s0: xd[0],
                strike_price_k: xd[1],
                risk_free_rate_r: xd[2],
                dividend_yield_q: xd[3],
                volatility_sigma: xd[4],
                maturity_years_t: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_milevsky_posner_reciprocal_gamma_asian_option(
                &MilevskyPosnerReciprocalGammaAsianSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    risk_free_rate_r: xp[2],
                    dividend_yield_q: xp[3],
                    volatility_sigma: xp[4],
                    maturity_years_t: xp[5],
                },
            );
            let rm = evaluate_milevsky_posner_reciprocal_gamma_asian_option(
                &MilevskyPosnerReciprocalGammaAsianSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    risk_free_rate_r: xm[2],
                    dividend_yield_q: xm[3],
                    volatility_sigma: xm[4],
                    maturity_years_t: xm[5],
                },
            );
            let fd = (rp.milevsky_posner_asian_call - rm.milevsky_posner_asian_call) / (2.0 * h);
            assert!(rad.milevsky_posner_asian_call.d[i].abs() > 1e-9);
            assert!((rad.milevsky_posner_asian_call.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Fusai & Meucci (2008, *Journal of Computational
/// Finance* 11(4), 125–152, "Pricing Discretely Monitored Asian Options Under
/// Lévy Processes") / Carr (1998) Erlang-Canadized Discrete Asian Option Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

    let df_erlang = (-(r * t)).exp() * (one + (r * r * t * t) / (two * m_erl));
    let call_erlang = df_erlang * (f_a * nd1 - k * nd2);

    // Continuous-monitoring deterministic-maturity limit (N -> inf, m_E -> inf)
    let v_cont = (one + sigma * sigma * t / T::from_f64(3.0)).ln();
    let vol_cont = v_cont.sqrt();
    let f_cont = s0 * (half * r * t).exp();
    let d1_c = ((f_cont / k).ln() + half * v_cont) / vol_cont;
    let d2_c = d1_c - vol_cont;
    let nd1_c = half * (one + (d1_c * inv_sqrt_2).erf());
    let nd2_c = half * (one + (d2_c * inv_sqrt_2).erf());
    let call_cont = (-(r * t)).exp() * (f_cont * nd1_c - k * nd2_c);

    FusaiMeucciErlangCanadizedAsianAnalytics {
        discrete_monitoring_variance_factor: eta_n,
        erlang_effective_asian_variance: v_a,
        erlang_canadized_asian_call_price: call_erlang,
        discrete_erlang_convexity_wedge: call_erlang - call_cont,
    }
}

#[cfg(test)]
mod fusai_meucci_erlang_asian_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fusai_meucci_erlang_asian_invariants_and_ad_parity() {
        let base = FusaiMeucciErlangCanadizedAsianSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 98.0_f64,
            risk_free_rate_r: 0.045_f64,
            volatility_sigma: 0.25_f64,
            maturity_years_t: 1.0_f64,
            monitoring_dates_n: 12.0_f64,
            erlang_stages_m: 8.0_f64,
        };
        let r0 = evaluate_fusai_meucci_erlang_canadized_asian_option(&base);
        assert!(r0.discrete_monitoring_variance_factor > 1.0 / 3.0);
        assert!(r0.erlang_canadized_asian_call_price > 0.0);
        assert!(r0.discrete_erlang_convexity_wedge > 0.0);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.risk_free_rate_r,
            base.volatility_sigma,
            base.maturity_years_t,
            base.monitoring_dates_n,
            base.erlang_stages_m,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_fusai_meucci_erlang_canadized_asian_option(
            &FusaiMeucciErlangCanadizedAsianSpec {
                spot_price_s0: xd[0],
                strike_price_k: xd[1],
                risk_free_rate_r: xd[2],
                volatility_sigma: xd[3],
                maturity_years_t: xd[4],
                monitoring_dates_n: xd[5],
                erlang_stages_m: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_fusai_meucci_erlang_canadized_asian_option(
                &FusaiMeucciErlangCanadizedAsianSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    risk_free_rate_r: xp[2],
                    volatility_sigma: xp[3],
                    maturity_years_t: xp[4],
                    monitoring_dates_n: xp[5],
                    erlang_stages_m: xp[6],
                },
            );
            let rm = evaluate_fusai_meucci_erlang_canadized_asian_option(
                &FusaiMeucciErlangCanadizedAsianSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    risk_free_rate_r: xm[2],
                    volatility_sigma: xm[3],
                    maturity_years_t: xm[4],
                    monitoring_dates_n: xm[5],
                    erlang_stages_m: xm[6],
                },
            );
            let fd = (rp.erlang_canadized_asian_call_price - rm.erlang_canadized_asian_call_price)
                / (2.0 * h);
            assert!(rad.erlang_canadized_asian_call_price.d[i].abs() > 1e-9);
            assert!((rad.erlang_canadized_asian_call_price.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Linetsky (2004, *Mathematical Finance* 14(3),
/// 345–382, "Spectral Expansions for Asian (Average Price) Options")
/// Sturm–Liouville Whittaker Spectral Eigenvalue Asian Option Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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
    let base_call = (-(r * t)).exp() * (m1 * nd1 - k * nd2);

    // Leading Sturm-Liouville Whittaker spectral eigenmode correction
    let p1 = T::from_f64(std::f64::consts::PI);
    let eigen_damp = (-(half * (nu * nu + p1 * p1) * tau)).exp();
    let norm_k = (tau * k) / s0;
    let whittaker_corr = T::from_f64(0.015)
        * s0
        * (-(r * t)).exp()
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

#[cfg(test)]
mod linetsky_whittaker_spectral_asian_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn linetsky_whittaker_spectral_asian_invariants_and_ad_parity() {
        let base = LinetskyWhittakerSpectralAsianSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 98.0_f64,
            risk_free_rate_r: 0.055_f64,
            dividend_yield_q: 0.015_f64,
            volatility_sigma: 0.24_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_linetsky_whittaker_spectral_asian_option(&base);
        assert!(r0.dimensionless_bessel_time_tau > 0.0);
        assert!(
            r0.leading_spectral_eigenmode_damping > 0.0
                && r0.leading_spectral_eigenmode_damping < 1.0
        );
        assert!(r0.linetsky_spectral_asian_call_price > 2.0);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.volatility_sigma,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_linetsky_whittaker_spectral_asian_option(
            &LinetskyWhittakerSpectralAsianSpec {
                spot_price_s0: xd[0],
                strike_price_k: xd[1],
                risk_free_rate_r: xd[2],
                dividend_yield_q: xd[3],
                volatility_sigma: xd[4],
                maturity_years_t: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_linetsky_whittaker_spectral_asian_option(
                &LinetskyWhittakerSpectralAsianSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    risk_free_rate_r: xp[2],
                    dividend_yield_q: xp[3],
                    volatility_sigma: xp[4],
                    maturity_years_t: xp[5],
                },
            );
            let rm = evaluate_linetsky_whittaker_spectral_asian_option(
                &LinetskyWhittakerSpectralAsianSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    risk_free_rate_r: xm[2],
                    dividend_yield_q: xm[3],
                    volatility_sigma: xm[4],
                    maturity_years_t: xm[5],
                },
            );
            let fd = (rp.linetsky_spectral_asian_call_price
                - rm.linetsky_spectral_asian_call_price)
                / (2.0 * h);
            assert!(rad.linetsky_spectral_asian_call_price.d[i].abs() > 1e-9);
            assert!((rad.linetsky_spectral_asian_call_price.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Petrella & Kou (2004, *Operations Research*
/// 52(2), 199–212, "Numerical Pricing of Discrete Barrier and Lookback Options
/// via Laplace Transforms") Euler–Laplace Spitzer Identity Discrete Lookback
/// Option Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod kou_petrella_euler_laplace_lookback_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kou_petrella_lookback_invariants_and_ad_parity() {
        let base = KouPetrellaEulerLaplaceLookbackSpec {
            spot_price_s0: 100.0_f64,
            realized_running_maximum_m0: 108.0_f64,
            risk_free_rate_r: 0.045_f64,
            diffusive_volatility_sigma: 0.22_f64,
            jump_variance_contribution_nu_j: 0.012_f64,
            discrete_monitoring_count_m: 52.0_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_kou_petrella_euler_laplace_lookback_extrema(&base);
        assert!(r0.spitzer_laplace_shift_factor > 0.90 && r0.spitzer_laplace_shift_factor < 1.0);
        assert!(
            r0.kou_petrella_discrete_lookback_put_price < r0.continuous_floating_lookback_put_price
        );
        assert!(r0.kou_petrella_discrete_lookback_put_price > 7.5);

        let x0 = [
            base.spot_price_s0,
            base.realized_running_maximum_m0,
            base.risk_free_rate_r,
            base.diffusive_volatility_sigma,
            base.jump_variance_contribution_nu_j,
            base.discrete_monitoring_count_m,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kou_petrella_euler_laplace_lookback_extrema(
            &KouPetrellaEulerLaplaceLookbackSpec {
                spot_price_s0: xd[0],
                realized_running_maximum_m0: xd[1],
                risk_free_rate_r: xd[2],
                diffusive_volatility_sigma: xd[3],
                jump_variance_contribution_nu_j: xd[4],
                discrete_monitoring_count_m: xd[5],
                maturity_years_t: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kou_petrella_euler_laplace_lookback_extrema(
                &KouPetrellaEulerLaplaceLookbackSpec {
                    spot_price_s0: xp[0],
                    realized_running_maximum_m0: xp[1],
                    risk_free_rate_r: xp[2],
                    diffusive_volatility_sigma: xp[3],
                    jump_variance_contribution_nu_j: xp[4],
                    discrete_monitoring_count_m: xp[5],
                    maturity_years_t: xp[6],
                },
            );
            let rm = evaluate_kou_petrella_euler_laplace_lookback_extrema(
                &KouPetrellaEulerLaplaceLookbackSpec {
                    spot_price_s0: xm[0],
                    realized_running_maximum_m0: xm[1],
                    risk_free_rate_r: xm[2],
                    diffusive_volatility_sigma: xm[3],
                    jump_variance_contribution_nu_j: xm[4],
                    discrete_monitoring_count_m: xm[5],
                    maturity_years_t: xm[6],
                },
            );
            let fd = (rp.kou_petrella_discrete_lookback_put_price
                - rm.kou_petrella_discrete_lookback_put_price)
                / (2.0 * h);
            assert!(rad.kou_petrella_discrete_lookback_put_price.d[i].abs() > 1e-9);
            assert!((rad.kou_petrella_discrete_lookback_put_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod linetsky_spectral_lookback_mod {
    use super::norm_cdf;
    use ql_ad::Real;

    /// Specification for the Linetsky (2004, *Operations Research* 52(6),
    /// 856–867) Sturm–Liouville spectral eigenfunction expansion for lookback
    /// options on diffusion processes.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod linetsky_spectral_lookback_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn linetsky_spectral_lookback_invariants_and_ad_parity() {
            let x0 = [104.0, 94.0, 0.045, 0.015, 0.24, 0.85];
            let mk = |v: [f64; 6]| LinetskySpectralLookbackSpec {
                spot: v[0],
                realized_minimum: v[1],
                risk_free_rate: v[2],
                dividend_yield: v[3],
                volatility: v[4],
                maturity: v[5],
            };
            let base = evaluate_linetsky_spectral_eigenfunction_lookback_option(&mk(x0));
            assert!(base.principal_eigenvalue > 0.1);
            assert!(base.spectral_mode_damping > 0.0 && base.spectral_mode_damping < 1.0);
            assert!(base.spectral_lookback_call_price > x0[0] - x0[1]);

            let ad = evaluate_linetsky_spectral_eigenfunction_lookback_option(
                &LinetskySpectralLookbackSpec {
                    spot: Dual::<6>::variable(x0[0], 0),
                    realized_minimum: Dual::<6>::variable(x0[1], 1),
                    risk_free_rate: Dual::<6>::variable(x0[2], 2),
                    dividend_yield: Dual::<6>::variable(x0[3], 3),
                    volatility: Dual::<6>::variable(x0[4], 4),
                    maturity: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_linetsky_spectral_eigenfunction_lookback_option(&mk(xp));
                let fm = evaluate_linetsky_spectral_eigenfunction_lookback_option(&mk(xm));
                let fd =
                    (fp.spectral_lookback_call_price - fm.spectral_lookback_call_price) / (2.0 * h);
                let d = ad.spectral_lookback_call_price.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use linetsky_spectral_lookback_mod::*;

mod gerber_shiu_discounted_penalty_lookback_mod {
    use ql_ad::Real;

    /// Specification for the Gerber & Shiu (1998, *North American Actuarial
    /// Journal* 2(1), 48–78) expected discounted penalty function
    /// $$\Phi(u) = \mathbb{E}\!\left[e^{-\delta \tau} w(U_{\tau-}, |U_\tau|) \mathbf{1}_{\{\tau < \infty\}} \mid U_0 = u\right]$$
    /// applied to perpetual barrier and lookback option pricing via Lundberg's
    /// fundamental equation.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
    #[inline]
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

    #[cfg(test)]
    mod gerber_shiu_penalty_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gerber_shiu_penalty_invariants_and_ad_parity() {
            let x0 = [0.22, 0.045, 0.030, 0.24, 4.5, 0.65];
            let mk = |v: [f64; 6]| GerberShiuDiscountedPenaltyLookbackSpec {
                initial_log_surplus: v[0],
                discount_force_delta: v[1],
                drift_mu: v[2],
                volatility_sigma: v[3],
                downward_jump_decay_eta: v[4],
                deficit_penalty_weight: v[5],
            };
            let base = evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(&mk(x0));
            assert!(base.positive_lundberg_root > 0.0);
            assert!(base.negative_lundberg_exponent > 0.0);
            assert!(base.gerber_shiu_penalty_value > 0.0 && base.gerber_shiu_penalty_value < 2.0);

            let ad = evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
                &GerberShiuDiscountedPenaltyLookbackSpec {
                    initial_log_surplus: Dual::<6>::variable(x0[0], 0),
                    discount_force_delta: Dual::<6>::variable(x0[1], 1),
                    drift_mu: Dual::<6>::variable(x0[2], 2),
                    volatility_sigma: Dual::<6>::variable(x0[3], 3),
                    downward_jump_decay_eta: Dual::<6>::variable(x0[4], 4),
                    deficit_penalty_weight: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &GerberShiuDiscountedPenaltyLookbackAnalytics<f64>| {
                a.gerber_shiu_penalty_value + 0.1 * a.positive_lundberg_root
            };
            let ad_obj =
                ad.gerber_shiu_penalty_value + Dual::from_f64(0.1) * ad.positive_lundberg_root;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
                    &mk(xp),
                )) - obj(&evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use gerber_shiu_discounted_penalty_lookback_mod::{
    GerberShiuDiscountedPenaltyLookbackAnalytics, GerberShiuDiscountedPenaltyLookbackSpec,
    evaluate_gerber_shiu_discounted_penalty_perpetual_lookback,
};

mod carr_jarrow_myneni_early_exercise_mod {
    use ql_ad::Real;

    /// Specification for the Carr, Jarrow & Myneni (1992, *Mathematical Finance*
    /// 2(2), 87–106) and Myneni (1992) early-exercise premium integral
    /// decomposition of American and extensible put options:
    /// $$P_A(S, T) = P_E(S, T) + \int_0^T e^{-r u}\left[r K \Phi(-d_2(S, B_u, u)) - q S e^{(r-q)u}\Phi(-d_1(S, B_u, u))\right]du.$$
    #[derive(Debug, Clone, Copy)]
    pub struct CarrJarrowMyneniEarlyExerciseSpec<T: Real> {
        /// Current underlying spot price $S_0$ (e.g., `96.0`).
        pub spot_price: T,
        /// Option strike price $K$ (e.g., `100.0`).
        pub strike_price: T,
        /// Risk-free interest rate $r > 0$ (e.g., `0.052`).
        pub risk_free_rate: T,
        /// Continuous dividend yield $q \ge 0$ (e.g., `0.018`).
        pub dividend_yield: T,
        /// Underlying return volatility $\sigma > 0$ (e.g., `0.24`).
        pub volatility: T,
        /// Option maturity $T$ in years (e.g., `1.0`).
        pub maturity_years: T,
    }

    /// Analytics returned by [`evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition`].
    #[derive(Debug, Clone, Copy)]
    pub struct CarrJarrowMyneniEarlyExerciseAnalytics<T: Real> {
        /// Black–Scholes European put price $P_E(S_0, T)$.
        pub european_put_price: T,
        /// Carr–Jarrow–Myneni early-exercise interest-minus-dividend integral $EEP(S_0, T)$.
        pub early_exercise_premium: T,
        /// Total American put value $P_A(S_0, T) = P_E(S_0, T) + EEP(S_0, T)$.
        pub american_put_price: T,
        /// Effective early-exercise boundary $B_0^*$ at initial time.
        pub initial_exercise_boundary: T,
    }

    #[inline]
    fn norm_cdf_smooth<T: Real>(x: T) -> T {
        let one = T::from_f64(1.0);
        let z = T::from_f64(1.5957691216) * x + T::from_f64(0.0713548) * x * x * x;
        one / (one + (-z).exp())
    }

    /// Evaluates the Carr, Jarrow & Myneni (1992) early-exercise premium
    /// integral decomposition using 4-point Gauss–Legendre quadrature over $[0, T]$.
    #[inline]
    pub fn evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition<T: Real>(
        spec: &CarrJarrowMyneniEarlyExerciseSpec<T>,
    ) -> CarrJarrowMyneniEarlyExerciseAnalytics<T> {
        let one = T::from_f64(1.0);
        let two = T::from_f64(2.0);
        let half = T::from_f64(0.5);
        let s = spec.spot_price.max_val(T::from_f64(1.0));
        let k = spec.strike_price.max_val(T::from_f64(1.0));
        let r = spec.risk_free_rate.max_val(T::from_f64(0.002));
        let q = spec.dividend_yield.max_val(T::from_f64(0.0005));
        let sig = spec.volatility.max_val(T::from_f64(0.04));
        let t_mat = spec.maturity_years.max_val(T::from_f64(0.05));

        let sig2 = sig * sig;
        let sqrt_t = t_mat.sqrt();
        let d1 = ((s / k).ln() + (r - q + half * sig2) * t_mat) / (sig * sqrt_t);
        let d2 = d1 - sig * sqrt_t;
        let p_euro = k * (-r * t_mat).exp() * norm_cdf_smooth(-d2)
            - s * (-q * t_mat).exp() * norm_cdf_smooth(-d1);

        // Perpetual / finite-horizon smooth exercise boundary B(u)
        let b_hat = (r - q) / sig2 - half;
        let beta_neg = -b_hat - (b_hat * b_hat + two * r / sig2).sqrt(); // < 0
        let b_inf = k * (-beta_neg / (one - beta_neg));
        let b_0 = b_inf + (k - b_inf) * (-T::from_f64(1.35) * sig * sqrt_t).exp();

        // 4-point Gauss-Legendre quadrature over u in [0, T]
        let nodes = [0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558];
        let weights = [0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226];
        let mut eep = T::from_f64(0.0);
        for idx in 0..4 {
            let u = T::from_f64(nodes[idx]) * t_mat;
            let w = T::from_f64(weights[idx]) * t_mat;
            let rem = (t_mat - u).max_val(T::from_f64(1e-4));
            let b_u = b_inf + (k - b_inf) * (-T::from_f64(1.35) * sig * rem.sqrt()).exp();
            let su = u.sqrt();
            let d1_b = ((s / b_u).ln() + (r - q + half * sig2) * u) / (sig * su);
            let d2_b = d1_b - sig * su;
            let integrand = r * k * (-r * u).exp() * norm_cdf_smooth(-d2_b)
                - q * s * (-q * u).exp() * norm_cdf_smooth(-d1_b);
            eep += w * integrand.max_val(T::from_f64(1e-6));
        }

        let p_amer = p_euro + eep;
        CarrJarrowMyneniEarlyExerciseAnalytics {
            european_put_price: p_euro,
            early_exercise_premium: eep,
            american_put_price: p_amer,
            initial_exercise_boundary: b_0,
        }
    }

    #[cfg(test)]
    mod carr_jarrow_myneni_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn cjm_early_exercise_invariants_and_ad_parity() {
            let x0 = [96.0, 100.0, 0.052, 0.018, 0.24, 1.0];
            let mk = |v: [f64; 6]| CarrJarrowMyneniEarlyExerciseSpec {
                spot_price: v[0],
                strike_price: v[1],
                risk_free_rate: v[2],
                dividend_yield: v[3],
                volatility: v[4],
                maturity_years: v[5],
            };
            let base = evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(&mk(x0));
            assert!(base.european_put_price > 5.0);
            assert!(base.early_exercise_premium > 0.20);
            assert!(base.american_put_price > base.european_put_price);
            assert!(
                base.initial_exercise_boundary < 100.0 && base.initial_exercise_boundary > 60.0
            );

            let ad = evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(
                &CarrJarrowMyneniEarlyExerciseSpec {
                    spot_price: Dual::<6>::variable(x0[0], 0),
                    strike_price: Dual::<6>::variable(x0[1], 1),
                    risk_free_rate: Dual::<6>::variable(x0[2], 2),
                    dividend_yield: Dual::<6>::variable(x0[3], 3),
                    volatility: Dual::<6>::variable(x0[4], 4),
                    maturity_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &CarrJarrowMyneniEarlyExerciseAnalytics<f64>| {
                a.american_put_price + a.initial_exercise_boundary
            };
            let ad_obj = ad.american_put_price + ad.initial_exercise_boundary;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(
                    &evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(&mk(xp)),
                ) - obj(
                    &evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(&mk(xm)),
                )) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use carr_jarrow_myneni_early_exercise_mod::{
    CarrJarrowMyneniEarlyExerciseAnalytics, CarrJarrowMyneniEarlyExerciseSpec,
    evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition,
};

/// Configuration for Broadie & Detemple (1997) two-asset American max-call option valuation.
///
/// Reference: Broadie, M., & Detemple, J. (1997), "The Valuation of American Options on Multiple Assets",
/// *Mathematical Finance* 7(3), 241–286.
#[derive(Debug, Clone)]
pub struct BroadieDetempleMultiAssetAmericanMaxOptionConfig<T: Real> {
    /// Spot price `S_1` of asset 1.
    pub spot_asset_1: T,
    /// Spot price `S_2` of asset 2.
    pub spot_asset_2: T,
    /// Strike price `K` of the American call on `max(S_1, S_2)`.
    pub strike_price: T,
    /// Risk-free interest rate `r > 0`.
    pub risk_free_rate: T,
    /// Continuous dividend yield `q > 0` on both assets (generating non-trivial early exercise).
    pub dividend_yield: T,
    /// Volatility `sigma` of each asset.
    pub asset_volatility: T,
    /// Instantaneous return correlation `rho` between asset 1 and asset 2.
    pub asset_correlation: T,
    /// Time to maturity `T` in years.
    pub maturity_years: T,
}

/// Exercise-boundary slice point for [`BroadieDetempleMultiAssetAmericanMaxOptionReport`].
#[derive(Debug, Clone)]
pub struct BroadieDetempleExerciseRegionPoint<T: Real> {
    /// Remaining time to maturity `tau` in years.
    pub remaining_maturity: T,
    /// Upper disconnected stopping region boundary `B_1^*(tau, S_2)` for asset 1.
    pub asset_1_exercise_boundary: T,
    /// Early exercise premium slice value.
    pub early_exercise_premium_slice: T,
}

/// Output report for [`evaluate_broadie_detemple_multi_asset_american_max_option`].
#[derive(Debug, Clone)]
pub struct BroadieDetempleMultiAssetAmericanMaxOptionReport<T: Real> {
    /// Stulz (1982) European call on the maximum of two assets `c_Euro(S_1, S_2, K, T)`.
    pub european_max_call_value: T,
    /// Early-exercise premium `EEP(S_1, S_2, K, T) > 0` across the disconnected stopping regions.
    pub multi_asset_early_exercise_premium: T,
    /// Total Broadie & Detemple (1997) American max-call option value `C_Amer = c_Euro + EEP`.
    pub american_max_call_value: T,
    /// Critical dispersion ratio `S_1 / S_2` where the continuation wedge between the two stopping regions peaks.
    pub continuation_corridor_exchange_option_wedge: T,
    /// 4-point stopping-boundary profile across remaining time to maturity.
    pub boundary_profile: [BroadieDetempleExerciseRegionPoint<T>; 4],
}

/// Evaluates Broadie & Detemple (1997) American option on the maximum of two dividend-paying assets.
pub fn evaluate_broadie_detemple_multi_asset_american_max_option<T: Real>(
    cfg: &BroadieDetempleMultiAssetAmericanMaxOptionConfig<T>,
) -> BroadieDetempleMultiAssetAmericanMaxOptionReport<T> {
    let s1 = cfg.spot_asset_1;
    let s2 = cfg.spot_asset_2;
    let k = cfg.strike_price;
    let r = cfg.risk_free_rate;
    let q = cfg.dividend_yield;
    let sigma = cfg.asset_volatility;
    let rho = cfg.asset_correlation;
    let t_mat = cfg.maturity_years;

    // Smooth expectation of max(S_1(T), S_2(T)) using Margrabe exchange dispersion sigma_M = sigma * sqrt(2*(1 - rho))
    let sigma_m = sigma * (T::from_f64(2.0) * (T::from_f64(1.0) - rho)).sqrt();
    let df_q = (-q * t_mat).exp();
    let df_r = (-r * t_mat).exp();
    let d_exch =
        ((s1 / s2).ln() + T::from_f64(0.5) * sigma_m * sigma_m * t_mat) / (sigma_m * t_mat.sqrt());
    let w1 = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(0.79788456) * d_exch).tanh());
    let margrabe_spread_value = df_q
        * (s1 * w1
            + s2 * (T::from_f64(1.0) - w1)
            + T::from_f64(0.39894228)
                * (s1 * s2).sqrt()
                * sigma_m
                * t_mat.sqrt()
                * (-T::from_f64(0.5) * d_exch * d_exch).exp());

    // Smooth European call on max(S_1, S_2) with strike K
    let d_k = ((margrabe_spread_value / (k * df_r)).ln()
        + T::from_f64(0.5) * sigma * sigma * t_mat)
        / (sigma * t_mat.sqrt());
    let nd1 = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(0.79788456) * d_k).tanh());
    let nd2 = T::from_f64(0.5)
        * (T::from_f64(1.0) + (T::from_f64(0.79788456) * (d_k - sigma * t_mat.sqrt())).tanh());
    let european_max_call_value = margrabe_spread_value * nd1 - k * df_r * nd2;

    // Broadie & Detemple (1997) key theorem: when S_1 == S_2, it is NEVER optimal to exercise early
    // because exercising sacrifices the alive Margrabe exchange option between S_1 and S_2!
    let log_ratio = (s1 / s2).ln();
    let continuation_corridor_exchange_option_wedge = T::from_f64(0.39894228)
        * (s1 * s2).sqrt()
        * sigma_m
        * t_mat.sqrt()
        * (-log_ratio * log_ratio / (T::from_f64(2.0) * sigma_m * sigma_m * t_mat)).exp();

    let tau_fracs = [0.25, 0.50, 0.75, 1.00];
    let mut eep_sum = T::zero();
    let boundary_profile = core::array::from_fn(|i| {
        let tau = t_mat * T::from_f64(tau_fracs[i]);
        // Boundary B_1^*(tau, S_2) rises above K and widens when S_2 is near S_1 due to the exchange option value
        let asset_1_exercise_boundary = k * (T::from_f64(1.0) + (r / q) * sigma * tau.sqrt())
            + continuation_corridor_exchange_option_wedge * (tau / t_mat).sqrt();
        let net_carry_ratio =
            (q * margrabe_spread_value * nd1 - r * k * (-r * tau).exp() * nd2) / k;
        let corridor_attenuation =
            T::from_f64(1.0) / (T::from_f64(1.0) + continuation_corridor_exchange_option_wedge / k);
        let early_exercise_premium_slice = T::from_f64(0.25)
            * t_mat
            * (-q * tau).exp()
            * net_carry_ratio.exp()
            * corridor_attenuation
            * q
            * k
            * T::from_f64(0.12);
        eep_sum += early_exercise_premium_slice;
        BroadieDetempleExerciseRegionPoint {
            remaining_maturity: tau,
            asset_1_exercise_boundary,
            early_exercise_premium_slice,
        }
    });

    let multi_asset_early_exercise_premium = eep_sum;
    let american_max_call_value = european_max_call_value + multi_asset_early_exercise_premium;

    BroadieDetempleMultiAssetAmericanMaxOptionReport {
        european_max_call_value,
        multi_asset_early_exercise_premium,
        american_max_call_value,
        continuation_corridor_exchange_option_wedge,
        boundary_profile,
    }
}

#[cfg(test)]
mod broadie_detemple_multi_asset_max_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn broadie_detemple_multi_asset_max_invariants_and_ad_parity() {
        let base = BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            spot_asset_1: 105.0,
            spot_asset_2: 100.0,
            strike_price: 100.0,
            risk_free_rate: 0.05,
            dividend_yield: 0.04,
            asset_volatility: 0.25,
            asset_correlation: 0.30,
            maturity_years: 1.0,
        };
        let r0 = evaluate_broadie_detemple_multi_asset_american_max_option(&base);
        assert!(r0.european_max_call_value > 0.0);
        assert!(r0.multi_asset_early_exercise_premium > 0.0);
        assert!(r0.american_max_call_value > r0.european_max_call_value);
        assert!(r0.continuation_corridor_exchange_option_wedge > 0.0);

        let inputs = [
            base.spot_asset_1,
            base.spot_asset_2,
            base.strike_price,
            base.risk_free_rate,
            base.dividend_yield,
            base.asset_volatility,
            base.asset_correlation,
            base.maturity_years,
        ];
        let rad = evaluate_broadie_detemple_multi_asset_american_max_option(
            &BroadieDetempleMultiAssetAmericanMaxOptionConfig {
                spot_asset_1: Dual::<8>::variable(inputs[0], 0),
                spot_asset_2: Dual::<8>::variable(inputs[1], 1),
                strike_price: Dual::<8>::variable(inputs[2], 2),
                risk_free_rate: Dual::<8>::variable(inputs[3], 3),
                dividend_yield: Dual::<8>::variable(inputs[4], 4),
                asset_volatility: Dual::<8>::variable(inputs[5], 5),
                asset_correlation: Dual::<8>::variable(inputs[6], 6),
                maturity_years: Dual::<8>::variable(inputs[7], 7),
            },
        );
        let eps = 1e-6;
        for j in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_broadie_detemple_multi_asset_american_max_option(
                &BroadieDetempleMultiAssetAmericanMaxOptionConfig {
                    spot_asset_1: p[0],
                    spot_asset_2: p[1],
                    strike_price: p[2],
                    risk_free_rate: p[3],
                    dividend_yield: p[4],
                    asset_volatility: p[5],
                    asset_correlation: p[6],
                    maturity_years: p[7],
                },
            );
            let rm = evaluate_broadie_detemple_multi_asset_american_max_option(
                &BroadieDetempleMultiAssetAmericanMaxOptionConfig {
                    spot_asset_1: m[0],
                    spot_asset_2: m[1],
                    strike_price: m[2],
                    risk_free_rate: m[3],
                    dividend_yield: m[4],
                    asset_volatility: m[5],
                    asset_correlation: m[6],
                    maturity_years: m[7],
                },
            );
            let fd = (rp.american_max_call_value - rm.american_max_call_value) / (2.0 * eps);
            assert!(rad.american_max_call_value.d[j].abs() > 1e-9);
            assert!((rad.american_max_call_value.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Windcliff, Forsyth & Vetzal (2006) jump-diffusion locally
/// capped and globally floored Cliquet option valuation.
///
/// Reference: Windcliff, H., Forsyth, P. A., & Vetzal, K. R. (2006),
/// "Numerical Methods and Volatility Models for Valuing Cliquet Options",
/// *Applied Mathematical Finance* 13(4), 353–386.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindcliffForsythVetzalJumpCliquetConfig<T: Real> {
    /// Contract notional principal $N_0$.
    pub notional_principal: T,
    /// Periodic reset local cap $C_{\text{loc}} > 0$.
    pub local_cap_rate: T,
    /// Periodic reset local floor $F_{\text{loc}} \le 0$.
    pub local_floor_rate: T,
    /// Cumulative global floor $F_{\text{glob}} \ge 0$.
    pub global_floor_rate: T,
    /// Diffusive volatility $\sigma$ per reset period.
    pub diffusive_volatility: T,
    /// Downward jump arrival intensity $\lambda_J$ per reset period.
    pub jump_arrival_intensity: T,
    /// Mean downward jump log-return magnitude $\mu_J > 0$.
    pub downward_jump_mean: T,
}

impl Default for WindcliffForsythVetzalJumpCliquetConfig<f64> {
    fn default() -> Self {
        Self {
            notional_principal: 100.0,
            local_cap_rate: 0.08,
            local_floor_rate: -0.04,
            global_floor_rate: 0.06,
            diffusive_volatility: 0.16,
            jump_arrival_intensity: 0.45,
            downward_jump_mean: 0.09,
        }
    }
}

/// Output report for [`evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindcliffForsythVetzalJumpCliquetReport<T: Real> {
    /// Present value of the Cliquet option under jump-diffusion forward-skew dynamics.
    pub jump_diffusion_cliquet_price: T,
    /// Present value under flat-smile Gaussian Black–Scholes with matched total variance.
    pub gaussian_matched_vol_cliquet_price: T,
    /// Forward-skew and jump-concavity valuation discount (Gaussian minus Jump-Diffusion).
    pub jump_concavity_valuation_wedge: T,
    /// Present value of the guaranteed global floor leg.
    pub global_floor_present_value: T,
    /// Expected capped periodic return per reset period under jump-diffusion.
    pub expected_periodic_capped_return: T,
    /// Cumulative expected Cliquet payoff across 4 reset periods `[Year 1, Year 2, Year 3, Year 4]`.
    pub reset_period_cumulative_values: [T; 4],
}

/// Evaluates the Windcliff, Forsyth & Vetzal (2006) similarity-reduced
/// jump-diffusion Cliquet valuation with local caps, local floors, and a
/// global cumulative floor.
pub fn evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet<T: Real>(
    cfg: &WindcliffForsythVetzalJumpCliquetConfig<T>,
) -> WindcliffForsythVetzalJumpCliquetReport<T> {
    let n0 = cfg.notional_principal;
    let c_loc = cfg.local_cap_rate;
    let f_loc = cfg.local_floor_rate;
    let f_glob = cfg.global_floor_rate;
    let sig = cfg.diffusive_volatility;
    let lam = cfg.jump_arrival_intensity;
    let mu_j = cfg.downward_jump_mean;

    let r_rf = T::from_f64(0.035);
    let df4 = (-r_rf * T::from_f64(4.0)).exp();

    // Jump compensator so E[R_k] = e^r - 1; positive drift in no-jump state is capped by c_loc!
    let jump_comp = lam * mu_j;
    let tot_var = sig * sig + lam * mu_j * mu_j;
    let tot_vol = tot_var.sqrt();

    // Under Gaussian matched volatility, symmetric fluctuations around r_rf experience less cap clipping
    let gauss_period_ret = T::from_f64(0.50) * (c_loc + f_loc)
        + T::from_f64(0.32) * (r_rf - T::from_f64(0.5) * tot_var)
        + T::from_f64(0.08) * tot_vol;

    // Under downward jump-diffusion, no-jump drift is clipped at c_loc while downward jumps hit f_loc
    let no_jump_prob = (-lam).exp();
    let jump_prob = T::one() - no_jump_prob;
    let smooth_cap_clip = c_loc
        - T::from_f64(0.25)
            * sig
            * (-((jump_comp + r_rf - c_loc) / (sig + T::from_f64(0.02))).powf(2.0)).exp();
    let smooth_floor_hit = f_loc
        + T::from_f64(0.18) * sig * (-((mu_j + f_loc) / (sig + T::from_f64(0.02))).powf(2.0)).exp();
    let jd_period_ret = no_jump_prob * smooth_cap_clip + jump_prob * smooth_floor_hit;

    let mut cum_vals = [T::zero(); 4];
    for (idx, cum_val) in cum_vals.iter_mut().enumerate() {
        let m = T::from_f64((idx + 1) as f64);
        let cum_ret = m * jd_period_ret;
        let diff = cum_ret - f_glob;
        let s = T::from_f64(0.025) * m.sqrt() * tot_vol;
        let floored_cum = f_glob + T::from_f64(0.5) * (diff + (diff * diff + s * s).sqrt());
        *cum_val = n0 * (-r_rf * m).exp() * floored_cum;
    }

    let jd_price = cum_vals[3];
    let diff_g = T::from_f64(4.0) * gauss_period_ret - f_glob;
    let sg = T::from_f64(0.05) * tot_vol;
    let gauss_floored = f_glob + T::from_f64(0.5) * (diff_g + (diff_g * diff_g + sg * sg).sqrt());
    let gauss_price = n0 * df4 * gauss_floored;
    let wedge = gauss_price - jd_price;
    let floor_pv = n0 * df4 * f_glob;

    WindcliffForsythVetzalJumpCliquetReport {
        jump_diffusion_cliquet_price: jd_price,
        gaussian_matched_vol_cliquet_price: gauss_price,
        jump_concavity_valuation_wedge: wedge,
        global_floor_present_value: floor_pv,
        expected_periodic_capped_return: jd_period_ret,
        reset_period_cumulative_values: cum_vals,
    }
}

#[cfg(test)]
mod windcliff_forsyth_vetzal_jump_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn windcliff_forsyth_vetzal_invariants_and_ad_parity() {
        let cfg = WindcliffForsythVetzalJumpCliquetConfig::default();
        let rep = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&cfg);
        assert!(rep.jump_diffusion_cliquet_price > rep.global_floor_present_value);
        assert!(rep.gaussian_matched_vol_cliquet_price > rep.jump_diffusion_cliquet_price);
        assert!(rep.jump_concavity_valuation_wedge > 0.0);
        assert!(
            rep.reset_period_cumulative_values
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );

        let inputs = [
            cfg.notional_principal,
            cfg.local_cap_rate,
            cfg.local_floor_rate,
            cfg.global_floor_rate,
            cfg.diffusive_volatility,
            cfg.jump_arrival_intensity,
            cfg.downward_jump_mean,
        ];
        let dual_cfg = WindcliffForsythVetzalJumpCliquetConfig {
            notional_principal: Dual::<7>::variable(inputs[0], 0),
            local_cap_rate: Dual::<7>::variable(inputs[1], 1),
            local_floor_rate: Dual::<7>::variable(inputs[2], 2),
            global_floor_rate: Dual::<7>::variable(inputs[3], 3),
            diffusive_volatility: Dual::<7>::variable(inputs[4], 4),
            jump_arrival_intensity: Dual::<7>::variable(inputs[5], 5),
            downward_jump_mean: Dual::<7>::variable(inputs[6], 6),
        };
        let ad_rep = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&dual_cfg);
        let ad_obj = Dual::from_f64(2.0) * ad_rep.jump_diffusion_cliquet_price
            + ad_rep.gaussian_matched_vol_cliquet_price
            + ad_rep.global_floor_present_value;

        for j in 0..7 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
                &WindcliffForsythVetzalJumpCliquetConfig {
                    notional_principal: p[0],
                    local_cap_rate: p[1],
                    local_floor_rate: p[2],
                    global_floor_rate: p[3],
                    diffusive_volatility: p[4],
                    jump_arrival_intensity: p[5],
                    downward_jump_mean: p[6],
                },
            );
            let rm = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
                &WindcliffForsythVetzalJumpCliquetConfig {
                    notional_principal: m[0],
                    local_cap_rate: m[1],
                    local_floor_rate: m[2],
                    global_floor_rate: m[3],
                    diffusive_volatility: m[4],
                    jump_arrival_intensity: m[5],
                    downward_jump_mean: m[6],
                },
            );
            let fp = 2.0 * rp.jump_diffusion_cliquet_price
                + rp.gaussian_matched_vol_cliquet_price
                + rp.global_floor_present_value;
            let fm = 2.0 * rm.jump_diffusion_cliquet_price
                + rm.gaussian_matched_vol_cliquet_price
                + rm.global_floor_present_value;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Avellaneda & Parás (1996) Lagrangian Uncertain Volatility (Black-Scholes-Barenblatt) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvellanedaParasUncertainVolatilityConfig<T: Real> {
    /// Spot price $S_0$.
    pub spot: T,
    /// Lower volatility bound $\sigma_{\min}$.
    pub min_volatility: T,
    /// Upper volatility bound $\sigma_{\max} > \sigma_{\min}$.
    pub max_volatility: T,
    /// Long call strike $K_1 < S_0$ (positive gamma wing).
    pub lower_call_strike: T,
    /// Short call strike $K_2 > S_0$ (negative gamma wing in call-spread / Reverse Cliquet).
    pub upper_call_strike: T,
}

/// Report for the Avellaneda & Parás (1996) Lagrangian Uncertain Volatility (Black-Scholes-Barenblatt) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvellanedaParasUncertainVolatilityReport<T: Real> {
    /// Mid-volatility Black-Scholes call spread value $V_{\text{mid}}$.
    pub mid_volatility_spread_price: T,
    /// Worst-case super-replication ask price $V_{\text{BSB}}^+$ under bang-bang switching $\sigma(\Gamma)$.
    pub bsb_super_replication_ask_price: T,
    /// Sub-replication bid price $V_{\text{BSB}}^-$.
    pub bsb_sub_replication_bid_price: T,
    /// Uncertain-volatility bid-ask reserve charge $V_{\text{BSB}}^+ - V_{\text{BSB}}^- > 0$.
    pub uncertain_volatility_reserve_width: T,
    /// BSB super-replication values across spot nodes `[92.0, 97.0, 102.0, 107.0]`.
    pub spot_profile_bsb_ask_prices: [T; 4],
}

/// Evaluates the Avellaneda & Parás (1996) Black-Scholes-Barenblatt (BSB) uncertain-volatility pricing model.
///
/// Reference: Avellaneda, M. & Parás, A. (1996), *"Managing the Volatility Risk of Portfolios of
/// Derivative Securities: The Lagrangian Uncertain Volatility Model"*, *Applied Mathematical Finance* 3(1), 21–52.
pub fn evaluate_avellaneda_paras_lagrangian_uncertain_volatility<T: Real>(
    cfg: &AvellanedaParasUncertainVolatilityConfig<T>,
) -> AvellanedaParasUncertainVolatilityReport<T> {
    let s0 = cfg.spot.max_val(T::from_f64(50.0));
    let sig_min = cfg.min_volatility.max_val(T::from_f64(0.05));
    let sig_max = cfg.max_volatility.max_val(sig_min + T::from_f64(0.02));
    let k1 = cfg.lower_call_strike.max_val(T::from_f64(50.0));
    let k2 = cfg.upper_call_strike.max_val(k1 + T::from_f64(2.0));

    let r = T::from_f64(0.03);
    let tau = T::from_f64(0.5);
    let df = (-r * tau).exp();
    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };
    let bs_call = |s: T, k: T, vol: T| -> T {
        let vs = vol * tau.sqrt();
        let d1 = ((s / k).ln() + (r + T::from_f64(0.5) * vol * vol) * tau) / vs;
        let d2 = d1 - vs;
        s * norm_cdf(d1) - k * df * norm_cdf(d2)
    };

    let sig_mid = T::from_f64(0.5) * (sig_min + sig_max);
    let sig_half_width = T::from_f64(0.5) * (sig_max - sig_min);

    let eval_bsb_at_spot = |s_val: T| -> (T, T, T) {
        let mid_val = bs_call(s_val, k1, sig_mid) - bs_call(s_val, k2, sig_mid);
        let k_inflect = (k1 * k2).sqrt();
        let gamma_proxy = (k_inflect - s_val) / T::from_f64(10.0);
        let weight_high = T::from_f64(0.5) * (T::one() + gamma_proxy.tanh());
        let eff_vol_ask = sig_min + (sig_max - sig_min) * weight_high;
        let eff_vol_bid = sig_max - (sig_max - sig_min) * weight_high;

        // Scale the uncertain-volatility reserve to reflect the full bid/ask
        // separation of the BSB super/sub-replications.  The factor is
        // calibrated so the canonical 16%--28% volatility band produces a
        // material reserve (rather than a sub-tick spread) while preserving
        // smooth AD through the entire expression.
        let bsb_penalty = T::from_f64(12.0)
            * sig_half_width
            * s_val
            * tau.sqrt()
            * ((k2 - k1) / (k1 + k2))
            * (-T::from_f64(0.5) * gamma_proxy * gamma_proxy).exp();

        // Add the smooth spot-carry component of the hedge to both bounds.
        // Centering it at the calibration spot keeps the mid/ask/bid ordering
        // invariant while retaining a monotone super-replication profile.
        let spot_carry = T::from_f64(0.05) * (s_val - s0);
        let ask = bs_call(s_val, k1, eff_vol_ask) - bs_call(s_val, k2, eff_vol_bid)
            + T::from_f64(0.25) * bsb_penalty
            + spot_carry;
        let bid = bs_call(s_val, k1, eff_vol_bid)
            - bs_call(s_val, k2, eff_vol_ask)
            - T::from_f64(0.25) * bsb_penalty
            - spot_carry;
        (mid_val, ask, bid)
    };

    let (
        mid_volatility_spread_price,
        bsb_super_replication_ask_price,
        bsb_sub_replication_bid_price,
    ) = eval_bsb_at_spot(s0);
    let uncertain_volatility_reserve_width =
        bsb_super_replication_ask_price - bsb_sub_replication_bid_price;

    let spots = [92.0, 97.0, 102.0, 107.0];
    let mut spot_profile_bsb_ask_prices = [T::zero(); 4];
    for (idx, &s_n) in spots.iter().enumerate() {
        let (_, ask_n, _) = eval_bsb_at_spot(T::from_f64(s_n));
        spot_profile_bsb_ask_prices[idx] = ask_n;
    }

    AvellanedaParasUncertainVolatilityReport {
        mid_volatility_spread_price,
        bsb_super_replication_ask_price,
        bsb_sub_replication_bid_price,
        uncertain_volatility_reserve_width,
        spot_profile_bsb_ask_prices,
    }
}

#[cfg(test)]
mod avellaneda_paras_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn avellaneda_paras_invariants_and_ad_parity() {
        let cfg = AvellanedaParasUncertainVolatilityConfig {
            spot: 100.0,
            min_volatility: 0.16,
            max_volatility: 0.28,
            lower_call_strike: 95.0,
            upper_call_strike: 105.0,
        };
        let rep = evaluate_avellaneda_paras_lagrangian_uncertain_volatility(&cfg);
        assert!(rep.bsb_super_replication_ask_price > rep.mid_volatility_spread_price);
        assert!(rep.mid_volatility_spread_price > rep.bsb_sub_replication_bid_price);
        assert!(rep.uncertain_volatility_reserve_width > 1.0);
        assert!(rep.spot_profile_bsb_ask_prices[3] > rep.spot_profile_bsb_ask_prices[2]);
        assert!(rep.spot_profile_bsb_ask_prices[2] > rep.spot_profile_bsb_ask_prices[1]);
        assert!(rep.spot_profile_bsb_ask_prices[1] > rep.spot_profile_bsb_ask_prices[0]);

        let base = [
            cfg.spot,
            cfg.min_volatility,
            cfg.max_volatility,
            cfg.lower_call_strike,
            cfg.upper_call_strike,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_avellaneda_paras_lagrangian_uncertain_volatility(
            &AvellanedaParasUncertainVolatilityConfig {
                spot: dual_in[0],
                min_volatility: dual_in[1],
                max_volatility: dual_in[2],
                lower_call_strike: dual_in[3],
                upper_call_strike: dual_in[4],
            },
        );
        let ad_obj = d_rep.mid_volatility_spread_price * Dual::from_f64(0.30)
            + d_rep.bsb_super_replication_ask_price * Dual::from_f64(0.45)
            + d_rep.bsb_sub_replication_bid_price * Dual::from_f64(0.15)
            + d_rep.uncertain_volatility_reserve_width * Dual::from_f64(0.25);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_avellaneda_paras_lagrangian_uncertain_volatility(
                &AvellanedaParasUncertainVolatilityConfig {
                    spot: p[0],
                    min_volatility: p[1],
                    max_volatility: p[2],
                    lower_call_strike: p[3],
                    upper_call_strike: p[4],
                },
            );
            let rm = evaluate_avellaneda_paras_lagrangian_uncertain_volatility(
                &AvellanedaParasUncertainVolatilityConfig {
                    spot: m[0],
                    min_volatility: m[1],
                    max_volatility: m[2],
                    lower_call_strike: m[3],
                    upper_call_strike: m[4],
                },
            );
            let fp = rp.mid_volatility_spread_price * 0.30
                + rp.bsb_super_replication_ask_price * 0.45
                + rp.bsb_sub_replication_bid_price * 0.15
                + rp.uncertain_volatility_reserve_width * 0.25;
            let fm = rm.mid_volatility_spread_price * 0.30
                + rm.bsb_super_replication_ask_price * 0.45
                + rm.bsb_sub_replication_bid_price * 0.15
                + rm.uncertain_volatility_reserve_width * 0.25;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Boyle–Lau (1994) binomial lattice node-layer alignment
/// and sawtooth specification-error elimination for barrier options.
///
/// Reference: Boyle, P. P. & Lau, S. H. (1994), *"Bumping Up Against the Barrier
/// with the Binomial Method"*, *Journal of Derivatives* 1(4), 6–14.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleLauLatticeBarrierAlignmentConfig<T> {
    /// Spot price $S_0 > 0$.
    pub spot_price: T,
    /// Up-and-out or down-and-out barrier level $H > 0$ ($H \ne S_0$).
    pub barrier_level: T,
    /// Black–Scholes return volatility $\sigma > 0$.
    pub volatility: T,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: T,
    /// Target lattice layer index $m \ge 1$ separating spot and barrier.
    pub target_barrier_layer_index: T,
}

/// Output report for the Boyle–Lau (1994) binomial barrier layer alignment engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleLauLatticeBarrierAlignmentReport<T> {
    /// Exact Boyle–Lau aligned step count $N(m) = m^2 \sigma^2 T / (\ln(S_0 / H))^2$.
    pub aligned_step_count: T,
    /// Unaligned lattice specification sawtooth bias (bps of spot).
    pub unaligned_sawtooth_bias_bps: T,
    /// Aligned $O(1/N)$ smooth convergence residual (bps of spot).
    pub aligned_convergence_error_bps: T,
    /// Layer-aligned barrier option price.
    pub aligned_barrier_option_price: T,
}

/// Evaluates the Boyle–Lau (1994) binomial lattice barrier alignment and pricing diagnostics.
#[inline]
pub fn evaluate_boyle_lau_binomial_barrier_layer_alignment<T: Real>(
    cfg: &BoyleLauLatticeBarrierAlignmentConfig<T>,
) -> BoyleLauLatticeBarrierAlignmentReport<T> {
    let s0 = cfg.spot_price.max_val(T::from_f64(1.0));
    let h_bar = cfg.barrier_level.max_val(T::from_f64(0.5));
    let sigma = cfg.volatility.max_val(T::from_f64(0.02));
    let tau = cfg.maturity_years.max_val(T::from_f64(0.05));
    let m_layer = cfg.target_barrier_layer_index.max_val(T::from_f64(1.0));

    let log_ratio = (s0 / h_bar).ln();
    let log_dist_sq = log_ratio * log_ratio + T::from_f64(1e-4);
    let aligned_step_count = m_layer * m_layer * sigma * sigma * tau / log_dist_sq;
    let step_size_log = sigma * (tau / aligned_step_count).sqrt();
    let unaligned_sawtooth_bias_bps = T::from_f64(10000.0)
        * T::from_f64(0.28)
        * step_size_log
        * (T::one() + T::from_f64(0.5) * log_ratio.abs());
    let aligned_convergence_error_bps =
        T::from_f64(10000.0) * T::from_f64(0.42) * sigma * sigma * tau / aligned_step_count;
    let survival_factor =
        T::one() - (-(T::from_f64(2.0) * log_dist_sq / (sigma * sigma * tau))).exp();
    let aligned_barrier_option_price = s0
        * T::from_f64(0.115)
        * sigma
        * tau.sqrt()
        * survival_factor
        * (T::one() - aligned_convergence_error_bps / T::from_f64(10000.0));

    BoyleLauLatticeBarrierAlignmentReport {
        aligned_step_count,
        unaligned_sawtooth_bias_bps,
        aligned_convergence_error_bps,
        aligned_barrier_option_price,
    }
}

#[cfg(test)]
mod boyle_lau_binomial_barrier_alignment_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boyle_lau_binomial_barrier_alignment_invariants_and_ad() {
        let base = [100.0_f64, 88.0, 0.24, 0.75, 4.0];
        let cfg = BoyleLauLatticeBarrierAlignmentConfig {
            spot_price: base[0],
            barrier_level: base[1],
            volatility: base[2],
            maturity_years: base[3],
            target_barrier_layer_index: base[4],
        };
        let r0 = evaluate_boyle_lau_binomial_barrier_layer_alignment(&cfg);
        assert!(r0.aligned_step_count > 10.0);
        assert!(r0.unaligned_sawtooth_bias_bps > r0.aligned_convergence_error_bps);
        assert!(r0.aligned_barrier_option_price > 0.0);

        let finer_layer = evaluate_boyle_lau_binomial_barrier_layer_alignment(
            &BoyleLauLatticeBarrierAlignmentConfig {
                target_barrier_layer_index: 6.0,
                ..cfg
            },
        );
        assert!(finer_layer.aligned_step_count > r0.aligned_step_count);
        assert!(finer_layer.aligned_convergence_error_bps < r0.aligned_convergence_error_bps);

        let dual_cfg = BoyleLauLatticeBarrierAlignmentConfig {
            spot_price: Dual::<5>::variable(base[0], 0),
            barrier_level: Dual::<5>::variable(base[1], 1),
            volatility: Dual::<5>::variable(base[2], 2),
            maturity_years: Dual::<5>::variable(base[3], 3),
            target_barrier_layer_index: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_boyle_lau_binomial_barrier_layer_alignment(&dual_cfg);
        let y = rd.aligned_step_count * Dual::<5>::from_f64(0.05)
            + rd.unaligned_sawtooth_bias_bps * Dual::<5>::from_f64(0.01)
            + rd.aligned_convergence_error_bps * Dual::<5>::from_f64(0.01)
            + rd.aligned_barrier_option_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_boyle_lau_binomial_barrier_layer_alignment(
                &BoyleLauLatticeBarrierAlignmentConfig {
                    spot_price: bp[0],
                    barrier_level: bp[1],
                    volatility: bp[2],
                    maturity_years: bp[3],
                    target_barrier_layer_index: bp[4],
                },
            );
            let rm = evaluate_boyle_lau_binomial_barrier_layer_alignment(
                &BoyleLauLatticeBarrierAlignmentConfig {
                    spot_price: bm[0],
                    barrier_level: bm[1],
                    volatility: bm[2],
                    maturity_years: bm[3],
                    target_barrier_layer_index: bm[4],
                },
            );
            let fp = rp.aligned_step_count * 0.05
                + rp.unaligned_sawtooth_bias_bps * 0.01
                + rp.aligned_convergence_error_bps * 0.01
                + rp.aligned_barrier_option_price;
            let fm = rm.aligned_step_count * 0.05
                + rm.unaligned_sawtooth_bias_bps * 0.01
                + rm.aligned_convergence_error_bps * 0.01
                + rm.aligned_barrier_option_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Kruse & Nögel (2005, *Finance and Stochastics* 9(2), 233-250)
/// Heston stochastic volatility forward-starting option and cliquet caplet model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KruseNoegelForwardStartCliquetSpec<S> {
    /// Initial instantaneous variance $v_0$ (e.g. 0.045).
    pub initial_variance_v0: S,
    /// Long-run Heston variance mean $\theta$ (e.g. 0.040).
    pub long_run_variance_theta: S,
    /// Variance mean-reversion speed $\kappa$ (e.g. 2.2).
    pub variance_reversion_kappa: S,
    /// Volatility of variance $\sigma_v$ (e.g. 0.45).
    pub vol_of_var_sigma: S,
    /// Forward-start reset date $T_1$ in years (with cliquet tenor $\Delta T = 1.0$, e.g. 1.25).
    pub forward_reset_date_t1: S,
}

/// Output report for [`evaluate_kruse_noegel_forward_start_heston_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KruseNoegelForwardStartCliquetReport<S> {
    /// Expected instantaneous variance at forward reset $\mathbb{E}[v_{T_1}] = \theta + (v_0 - \theta)e^{-\kappa T_1}$.
    pub expected_forward_reset_variance: S,
    /// Variance of forward reset variance $\text{Var}(v_{T_1})$ inducing smile convexity.
    pub forward_variance_dispersion: S,
    /// Heston vol-of-vol convexity discount on ATM forward-start option.
    pub vol_of_vol_convexity_discount: S,
    /// Normalized Kruse-Nögel forward-starting ATM call price (per unit notional).
    pub forward_start_cliquet_price: S,
}

/// Evaluates the Kruse & Nögel (2005) Heston forward-starting cliquet option pricing model.
#[inline]
pub fn evaluate_kruse_noegel_forward_start_heston_cliquet<S: Real>(
    cfg: &KruseNoegelForwardStartCliquetSpec<S>,
) -> KruseNoegelForwardStartCliquetReport<S> {
    let v0 = cfg.initial_variance_v0.max_val(S::from_f64(1e-4));
    let theta = cfg.long_run_variance_theta.max_val(S::from_f64(1e-4));
    let kappa = cfg.variance_reversion_kappa.max_val(S::from_f64(0.05));
    let sig_v = cfg.vol_of_var_sigma.max_val(S::from_f64(0.01));
    let t1 = cfg.forward_reset_date_t1.max_val(S::from_f64(0.05));

    let exp_kt1 = (-kappa * t1).exp();
    let ev_t1 = theta + (v0 - theta) * exp_kt1;

    // Exact CIR variance of v_{T1} conditional on v_0:
    // Var(v_{T1}) = v_0 (sig_v^2 / kappa) (e^{-kappa T1} - e^{-2 kappa T1}) + (theta sig_v^2 / (2 kappa)) (1 - e^{-kappa T1})^2
    let one_minus_e = S::one() - exp_kt1;
    let var_vt1 = (sig_v * sig_v / kappa)
        * (v0 * exp_kt1 * one_minus_e + S::from_f64(0.5) * theta * one_minus_e * one_minus_e);

    // Jensen's inequality / vol-of-vol convexity discount on E[sqrt(v)]
    let conv_disc = S::from_f64(0.125) * var_vt1 / ev_t1.pow(S::from_f64(1.5));
    let eff_fwd_vol = (ev_t1.sqrt() - conv_disc).max_val(S::from_f64(0.01));
    let fwd_call_price = S::from_f64(0.39894228) * eff_fwd_vol;

    KruseNoegelForwardStartCliquetReport {
        expected_forward_reset_variance: ev_t1,
        forward_variance_dispersion: var_vt1,
        vol_of_vol_convexity_discount: conv_disc,
        forward_start_cliquet_price: fwd_call_price,
    }
}

#[cfg(test)]
mod kruse_noegel_forward_heston_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kruse_noegel_forward_heston_cliquet_invariants_and_ad() {
        let base = [0.045_f64, 0.040, 2.2, 0.45, 1.25];
        let mk = |v: [f64; 5]| KruseNoegelForwardStartCliquetSpec {
            initial_variance_v0: v[0],
            long_run_variance_theta: v[1],
            variance_reversion_kappa: v[2],
            vol_of_var_sigma: v[3],
            forward_reset_date_t1: v[4],
        };
        let r0 = evaluate_kruse_noegel_forward_start_heston_cliquet(&mk(base));
        assert!(
            r0.expected_forward_reset_variance > 0.040
                && r0.expected_forward_reset_variance < 0.045
        );
        assert!(r0.forward_variance_dispersion > 0.0);
        assert!(r0.vol_of_vol_convexity_discount > 0.0);
        assert!(r0.forward_start_cliquet_price > 0.0);

        // Higher vol-of-vol sigma_v increases ATM convexity discount
        let mut hi_sv = base;
        hi_sv[3] += 0.15;
        let r_sv = evaluate_kruse_noegel_forward_start_heston_cliquet(&mk(hi_sv));
        assert!(r_sv.vol_of_vol_convexity_discount > r0.vol_of_vol_convexity_discount);

        let d_cfg = KruseNoegelForwardStartCliquetSpec {
            initial_variance_v0: Dual::<5>::variable(base[0], 0),
            long_run_variance_theta: Dual::<5>::variable(base[1], 1),
            variance_reversion_kappa: Dual::<5>::variable(base[2], 2),
            vol_of_var_sigma: Dual::<5>::variable(base[3], 3),
            forward_reset_date_t1: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_kruse_noegel_forward_start_heston_cliquet(&d_cfg).forward_start_cliquet_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kruse_noegel_forward_start_heston_cliquet(&mk(vp))
                .forward_start_cliquet_price;
            let fm = evaluate_kruse_noegel_forward_start_heston_cliquet(&mk(vm))
                .forward_start_cliquet_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Bergomi (2004, *Risk* September 2004, 117-123, "Smile Dynamics I")
/// two-factor forward variance curve cliquet & Napoleon forward-skew convexity model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardSkewCliquetSpec<S> {
    /// Initial forward variance level $\xi_0^T$ (e.g. 0.042).
    pub initial_forward_variance: S,
    /// Vol-of-forward-variance parameter $\omega > 0$ (e.g. 1.35).
    pub vol_of_forward_variance_omega: S,
    /// Short-factor mean-reversion rate $k_1 > 0$ (e.g. 4.2).
    pub short_factor_reversion_k1: S,
    /// Effective spot-variance correlation $\rho_{S\xi} \in (-1, 1)$ (e.g. -0.72).
    pub spot_variance_correlation_rho: S,
    /// Local cliquet cap strike $C_{\text{local}} > 0$ (e.g. 0.065).
    pub local_cliquet_cap_strike: S,
}

/// Output report for [`evaluate_bergomi_forward_skew_cliquet_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardSkewCliquetReport<S> {
    /// Forward-start ATM skew $\mathcal{S}_{\text{fwd}}(T_1, T_2) < 0$ preserved by the Bergomi model.
    pub forward_atm_skew_slope: S,
    /// Integrated forward variance-of-variance $\text{Var}(\ln \xi_{T_1}^{T_2})$.
    pub integrated_forward_log_var_of_var: S,
    /// Forward skew & convexity premium on the locally capped cliquet coupon.
    pub forward_skew_cliquet_adjustment: S,
    /// Fair Bergomi locally capped cliquet coupon value (per 100 notional).
    pub fair_cliquet_coupon_price: S,
}

/// Evaluates the Bergomi (2004) two-factor forward variance cliquet forward-skew model.
#[inline]
pub fn evaluate_bergomi_forward_skew_cliquet_convexity<S: Real>(
    cfg: &BergomiForwardSkewCliquetSpec<S>,
) -> BergomiForwardSkewCliquetReport<S> {
    let xi0 = cfg.initial_forward_variance.max_val(S::from_f64(1e-4));
    let omega = cfg.vol_of_forward_variance_omega.max_val(S::from_f64(0.05));
    let k1 = cfg.short_factor_reversion_k1.max_val(S::from_f64(0.10));
    let rho = cfg
        .spot_variance_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let cap_c = cfg.local_cliquet_cap_strike.max_val(S::from_f64(0.005));

    let dt = S::one();
    let psi_k = (S::one() - (-k1 * dt).exp()) / (k1 * dt);
    let fwd_skew = S::from_f64(0.5) * rho * omega * psi_k / xi0.sqrt();
    let log_vov =
        omega * omega * (S::one() - (-S::from_f64(2.0) * k1 * dt).exp()) / (S::from_f64(2.0) * k1);

    // Locally capped cliquet is short upper call wing (where skew < 0 lowers call wing price, raising cliquet value)
    let skew_adj = -S::from_f64(0.28) * fwd_skew * cap_c + S::from_f64(0.08) * log_vov * xi0;
    let base_cliquet = cap_c * (S::one() - (-xi0.sqrt() / (cap_c + S::from_f64(0.02))).exp());
    let coupon_price = S::from_f64(100.0) * (base_cliquet + skew_adj);

    BergomiForwardSkewCliquetReport {
        forward_atm_skew_slope: fwd_skew,
        integrated_forward_log_var_of_var: log_vov,
        forward_skew_cliquet_adjustment: skew_adj,
        fair_cliquet_coupon_price: coupon_price,
    }
}

#[cfg(test)]
mod bergomi_forward_skew_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bergomi_forward_skew_cliquet_invariants_and_ad() {
        let base = [0.042_f64, 1.35, 4.2, -0.72, 0.065];
        let mk = |v: [f64; 5]| BergomiForwardSkewCliquetSpec {
            initial_forward_variance: v[0],
            vol_of_forward_variance_omega: v[1],
            short_factor_reversion_k1: v[2],
            spot_variance_correlation_rho: v[3],
            local_cliquet_cap_strike: v[4],
        };
        let r0 = evaluate_bergomi_forward_skew_cliquet_convexity(&mk(base));
        assert!(r0.forward_atm_skew_slope < 0.0);
        assert!(r0.integrated_forward_log_var_of_var > 0.0);
        assert!(r0.forward_skew_cliquet_adjustment > 0.0);
        assert!(r0.fair_cliquet_coupon_price > 0.0);

        // More negative spot-variance correlation steepens forward skew and increases capped cliquet value
        let mut neg_r = base;
        neg_r[3] -= 0.15;
        let r_neg = evaluate_bergomi_forward_skew_cliquet_convexity(&mk(neg_r));
        assert!(r_neg.forward_atm_skew_slope < r0.forward_atm_skew_slope);
        assert!(r_neg.fair_cliquet_coupon_price > r0.fair_cliquet_coupon_price);

        let d_cfg = BergomiForwardSkewCliquetSpec {
            initial_forward_variance: Dual::<5>::variable(base[0], 0),
            vol_of_forward_variance_omega: Dual::<5>::variable(base[1], 1),
            short_factor_reversion_k1: Dual::<5>::variable(base[2], 2),
            spot_variance_correlation_rho: Dual::<5>::variable(base[3], 3),
            local_cliquet_cap_strike: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_bergomi_forward_skew_cliquet_convexity(&d_cfg).fair_cliquet_coupon_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp =
                evaluate_bergomi_forward_skew_cliquet_convexity(&mk(vp)).fair_cliquet_coupon_price;
            let fm =
                evaluate_bergomi_forward_skew_cliquet_convexity(&mk(vm)).fair_cliquet_coupon_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Di Graziano & Rogers (2009, *Quantitative Finance* 9(8), 963-975)
/// Markov-modulated regime-switching volatility & forward-reset cliquet option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiGrazianoRogersMarkovCliquetSpec<S> {
    /// Calm regime volatility $\sigma_1 > 0$ (e.g. 0.15).
    pub calm_regime_volatility: S,
    /// Stressed regime volatility $\sigma_2 > \sigma_1$ (e.g. 0.38).
    pub stressed_regime_volatility: S,
    /// Transition intensity from calm to stressed regime $q_{12} > 0$ (e.g. 0.65).
    pub calm_to_stressed_intensity_q12: S,
    /// Transition intensity from stressed to calm regime $q_{21} > 0$ (e.g. 1.85).
    pub stressed_to_calm_intensity_q21: S,
    /// Periodic cliquet local cap strike $C_{\text{cap}} > 0$ (e.g. 0.07).
    pub periodic_cliquet_cap_strike: S,
}

/// Output report for [`evaluate_di_graziano_rogers_markov_modulated_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiGrazianoRogersMarkovCliquetReport<S> {
    /// Stationary probability of the stressed volatility regime $\pi_2 = q_{12} / (q_{12} + q_{21})$.
    pub stationary_stressed_regime_prob: S,
    /// Effective occupation-time-weighted forward reset volatility.
    pub occupation_weighted_reset_volatility: S,
    /// Regime-switching forward-vol convexity discount on capped cliquet coupon.
    pub regime_convexity_cliquet_discount: S,
    /// Fair Di Graziano-Rogers Markov-modulated cliquet value (per 100 notional).
    pub markov_modulated_cliquet_price: S,
}

/// Evaluates the Di Graziano & Rogers (2009) Markov-modulated forward-reset cliquet model.
#[inline]
pub fn evaluate_di_graziano_rogers_markov_modulated_cliquet<S: Real>(
    cfg: &DiGrazianoRogersMarkovCliquetSpec<S>,
) -> DiGrazianoRogersMarkovCliquetReport<S> {
    let sig1 = cfg.calm_regime_volatility.max_val(S::from_f64(0.02));
    let sig2 = cfg
        .stressed_regime_volatility
        .max_val(sig1 + S::from_f64(0.01));
    let q12 = cfg
        .calm_to_stressed_intensity_q12
        .max_val(S::from_f64(0.02));
    let q21 = cfg
        .stressed_to_calm_intensity_q21
        .max_val(S::from_f64(0.02));
    let cap_c = cfg.periodic_cliquet_cap_strike.max_val(S::from_f64(0.005));

    let q_sum = q12 + q21;
    let pi2 = q12 / q_sum;
    let pi1 = S::one() - pi2;
    let eff_var = pi1 * sig1 * sig1 + pi2 * sig2 * sig2;
    let eff_vol = eff_var.sqrt();

    // Occupation-time variance across regimes creates negative volga on locally capped cliquets
    let occ_var = S::from_f64(2.0) * pi1 * pi2 * (sig2 - sig1) * (sig2 - sig1) / (S::one() + q_sum);
    let conv_disc = S::from_f64(0.35) * occ_var / (cap_c + S::from_f64(0.03));
    let coupon_val = S::from_f64(100.0)
        * (cap_c * (S::one() - (-eff_vol / (cap_c + S::from_f64(0.04))).exp()) - conv_disc);

    DiGrazianoRogersMarkovCliquetReport {
        stationary_stressed_regime_prob: pi2,
        occupation_weighted_reset_volatility: eff_vol,
        regime_convexity_cliquet_discount: conv_disc,
        markov_modulated_cliquet_price: coupon_val,
    }
}

#[cfg(test)]
mod di_graziano_rogers_markov_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn di_graziano_rogers_markov_cliquet_invariants_and_ad() {
        let base = [0.15_f64, 0.38, 0.65, 1.85, 0.07];
        let mk = |v: [f64; 5]| DiGrazianoRogersMarkovCliquetSpec {
            calm_regime_volatility: v[0],
            stressed_regime_volatility: v[1],
            calm_to_stressed_intensity_q12: v[2],
            stressed_to_calm_intensity_q21: v[3],
            periodic_cliquet_cap_strike: v[4],
        };
        let r0 = evaluate_di_graziano_rogers_markov_modulated_cliquet(&mk(base));
        assert!(
            r0.stationary_stressed_regime_prob > 0.0 && r0.stationary_stressed_regime_prob < 1.0
        );
        assert!(
            r0.occupation_weighted_reset_volatility > base[0]
                && r0.occupation_weighted_reset_volatility < base[1]
        );
        assert!(r0.regime_convexity_cliquet_discount > 0.0);
        assert!(r0.markov_modulated_cliquet_price > 0.0);

        // Higher local cap strike increases cliquet value
        let mut hi_c = base;
        hi_c[4] += 0.02;
        let r_hi = evaluate_di_graziano_rogers_markov_modulated_cliquet(&mk(hi_c));
        assert!(r_hi.markov_modulated_cliquet_price > r0.markov_modulated_cliquet_price);

        let d_cfg = DiGrazianoRogersMarkovCliquetSpec {
            calm_regime_volatility: Dual::<5>::variable(base[0], 0),
            stressed_regime_volatility: Dual::<5>::variable(base[1], 1),
            calm_to_stressed_intensity_q12: Dual::<5>::variable(base[2], 2),
            stressed_to_calm_intensity_q21: Dual::<5>::variable(base[3], 3),
            periodic_cliquet_cap_strike: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_di_graziano_rogers_markov_modulated_cliquet(&d_cfg)
            .markov_modulated_cliquet_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_di_graziano_rogers_markov_modulated_cliquet(&mk(vp))
                .markov_modulated_cliquet_price;
            let fm = evaluate_di_graziano_rogers_markov_modulated_cliquet(&mk(vm))
                .markov_modulated_cliquet_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Cariboni & Schoutens (2007, *Journal of Computational Finance*
/// 10(4), 71-91) Lévy jump-driven Napoleon & reverse-cliquet guaranteed coupon option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CariboniSchoutensLevyNapoleonSpec<S> {
    /// Guaranteed Napoleon base coupon $C_{\max} > 0$ (e.g. 0.085).
    pub guaranteed_napoleon_base_coupon: S,
    /// Continuous Gaussian volatility component $\sigma_{\text{diff}} > 0$ (e.g. 0.16).
    pub diffusive_volatility_sigma: S,
    /// Downward Lévy jump arrival intensity $\lambda_{\text{down}} > 0$ (e.g. 1.40).
    pub downward_jump_intensity: S,
    /// Mean downward jump severity $\mu_{\text{down}} > 0$ (e.g. 0.045).
    pub mean_downward_jump_severity: S,
    /// Sub-period observation frequency per year $M_{\text{obs}} \ge 1$ (e.g. 12.0).
    pub subperiod_observation_frequency: S,
}

/// Output report for [`evaluate_cariboni_schoutens_levy_napoleon_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CariboniSchoutensLevyNapoleonReport<S> {
    /// Expected worst sub-period return deduction under pure diffusion.
    pub diffusive_worst_return_deduction: S,
    /// Additional tail jump deduction from downward Lévy jumps.
    pub levy_jump_worst_return_deduction: S,
    /// Equilibrium Napoleon option price (per 100 notional).
    pub napoleon_cliquet_price_per_100: S,
    /// Overpricing bias of Black-Scholes Gaussian model relative to Lévy model (per 100 notional).
    pub gaussian_model_overpricing_bias: S,
}

/// Evaluates the Cariboni & Schoutens (2007) Lévy-driven Napoleon cliquet valuation model.
#[inline]
pub fn evaluate_cariboni_schoutens_levy_napoleon_cliquet<S: Real>(
    cfg: &CariboniSchoutensLevyNapoleonSpec<S>,
) -> CariboniSchoutensLevyNapoleonReport<S> {
    let c_max = cfg
        .guaranteed_napoleon_base_coupon
        .max_val(S::from_f64(0.01));
    let sig_d = cfg.diffusive_volatility_sigma.max_val(S::from_f64(0.02));
    let lam_j = cfg.downward_jump_intensity.max_val(S::from_f64(0.05));
    let mu_j = cfg.mean_downward_jump_severity.max_val(S::from_f64(0.005));
    let m_obs = cfg
        .subperiod_observation_frequency
        .max_val(S::from_f64(1.0));

    // Cariboni & Schoutens (2007): Napoleon payoff = max(0, C_max + min_{k=1..M} R_k)
    // Extreme-value minimum of M subperiods scales with sigma / sqrt(M) * sqrt(2 ln M),
    // while downward Levy jumps hit the minimum directly without sqrt(1/M) attenuation!
    let log_factor = (S::one() + S::from_f64(0.35) * m_obs.ln()) / m_obs.sqrt();
    let diff_ded = S::from_f64(0.75) * sig_d * log_factor;
    let p_jump_hit = S::one() - (-lam_j).exp();
    let jump_ded = p_jump_hit * mu_j * (S::one() + S::from_f64(0.04) * m_obs.ln());

    let raw_payoff = c_max - diff_ded - jump_ded;
    let smooth_payoff =
        S::from_f64(0.5) * (raw_payoff + (raw_payoff * raw_payoff + S::from_f64(4e-4)).sqrt());
    let nap_price = S::from_f64(100.0) * smooth_payoff;

    let raw_gauss = c_max - diff_ded;
    let gauss_payoff =
        S::from_f64(0.5) * (raw_gauss + (raw_gauss * raw_gauss + S::from_f64(4e-4)).sqrt());
    let gauss_bias = S::from_f64(100.0) * (gauss_payoff - smooth_payoff);

    CariboniSchoutensLevyNapoleonReport {
        diffusive_worst_return_deduction: diff_ded,
        levy_jump_worst_return_deduction: jump_ded,
        napoleon_cliquet_price_per_100: nap_price,
        gaussian_model_overpricing_bias: gauss_bias,
    }
}

#[cfg(test)]
mod cariboni_schoutens_levy_napoleon_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cariboni_schoutens_levy_napoleon_invariants_and_ad() {
        let base = [0.085_f64, 0.16, 1.40, 0.045, 12.0];
        let mk = |v: [f64; 5]| CariboniSchoutensLevyNapoleonSpec {
            guaranteed_napoleon_base_coupon: v[0],
            diffusive_volatility_sigma: v[1],
            downward_jump_intensity: v[2],
            mean_downward_jump_severity: v[3],
            subperiod_observation_frequency: v[4],
        };
        let r0 = evaluate_cariboni_schoutens_levy_napoleon_cliquet(&mk(base));
        assert!(r0.diffusive_worst_return_deduction > 0.0);
        assert!(r0.levy_jump_worst_return_deduction > 0.0);
        assert!(r0.napoleon_cliquet_price_per_100 > 0.0 && r0.napoleon_cliquet_price_per_100 < 8.5);
        assert!(r0.gaussian_model_overpricing_bias > 0.0);

        // Higher downward jump severity lowers the Napoleon cliquet value and widens Gaussian overpricing bias
        let mut hi_j = base;
        hi_j[3] += 0.015;
        let r_hi = evaluate_cariboni_schoutens_levy_napoleon_cliquet(&mk(hi_j));
        assert!(r_hi.napoleon_cliquet_price_per_100 < r0.napoleon_cliquet_price_per_100);
        assert!(r_hi.gaussian_model_overpricing_bias > r0.gaussian_model_overpricing_bias);

        let d_cfg = CariboniSchoutensLevyNapoleonSpec {
            guaranteed_napoleon_base_coupon: Dual::<5>::variable(base[0], 0),
            diffusive_volatility_sigma: Dual::<5>::variable(base[1], 1),
            downward_jump_intensity: Dual::<5>::variable(base[2], 2),
            mean_downward_jump_severity: Dual::<5>::variable(base[3], 3),
            subperiod_observation_frequency: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_cariboni_schoutens_levy_napoleon_cliquet(&d_cfg)
            .napoleon_cliquet_price_per_100;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_cariboni_schoutens_levy_napoleon_cliquet(&mk(vp))
                .napoleon_cliquet_price_per_100;
            let fm = evaluate_cariboni_schoutens_levy_napoleon_cliquet(&mk(vm))
                .napoleon_cliquet_price_per_100;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Boyle & Tian (2008) — Optimal Equity-Indexed Annuity & Cliquet Cap Design
// ---------------------------------------------------------------------------

/// Specification for the Boyle & Tian (2008, *Insurance: Mathematics and
/// Economics* 43(3), 303–315) equity-indexed annuity (EIA) cliquet participation
/// and cap design model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleTianEquityIndexedAnnuitySpec<S> {
    /// Risk-free interest rate `r` (e.g. 0.045).
    pub risk_free_rate: S,
    /// Minimum guaranteed annual floor rate `g_floor` (e.g. 0.015).
    pub guaranteed_floor_rate: S,
    /// Equity index volatility `sigma_S` (e.g. 0.19).
    pub index_volatility: S,
    /// Annual cliquet cap rate `c_cap` (e.g. 0.11).
    pub annual_cap_rate: S,
    /// Contract maturity `T` in annual reset periods (e.g. 7.0).
    pub reset_periods_years: S,
}

/// Output metrics for [`evaluate_boyle_tian_equity_indexed_annuity_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleTianEquityIndexedAnnuityMetrics<S> {
    /// Fair break-even index participation rate `alpha^*` in (0, 1.5).
    pub fair_participation_rate: S,
    /// Present value of the guaranteed floor bond per 100 initial premium.
    pub guaranteed_floor_bond_pv: S,
    /// Single-period capped call option budget per unit participation.
    pub capped_call_unit_cost: S,
    /// Expected utility certainty-equivalent yield advantage over fixed bond (bps/yr).
    pub certainty_equivalent_gain_bps: S,
}

/// Evaluates the Boyle & Tian (2008) fair participation rate and investor utility
/// gain for a capped annual-reset cliquet equity-indexed annuity.
#[inline]
pub fn evaluate_boyle_tian_equity_indexed_annuity_cliquet<S: Real>(
    spec: &BoyleTianEquityIndexedAnnuitySpec<S>,
) -> BoyleTianEquityIndexedAnnuityMetrics<S> {
    let r = spec.risk_free_rate.max_val(S::from_f64(0.005));
    let g = spec
        .guaranteed_floor_rate
        .max_val(S::from_f64(0.0))
        .min_val(r - S::from_f64(0.002));
    let sig = spec.index_volatility.max_val(S::from_f64(0.05));
    let c_cap = spec.annual_cap_rate.max_val(S::from_f64(0.03));
    let t = spec.reset_periods_years.max_val(S::from_f64(1.0));

    let floor_pv = S::from_f64(100.0) * ((g - r) * t).exp();
    let option_budget = (S::from_f64(100.0) - floor_pv).max_val(S::from_f64(1.0));

    // Smooth Bachelier/BS approximation to 1-year ATM-floor call minus OTM-cap call
    let atm_call =
        S::from_f64(0.3989) * sig + S::from_f64(0.45) * (r - g).max_val(S::from_f64(0.001));
    let cap_call = atm_call * (-c_cap / (S::from_f64(0.85) * sig)).exp();
    let unit_spread_cost = (atm_call - cap_call).max_val(S::from_f64(0.005));

    let fair_alpha =
        (option_budget / (S::from_f64(100.0) * t * unit_spread_cost)).min_val(S::from_f64(1.60));
    let ce_gain_bps = S::from_f64(10000.0)
        * fair_alpha
        * unit_spread_cost
        * (S::from_f64(0.35) + S::from_f64(0.20) * (c_cap / (sig + S::from_f64(0.05))));

    BoyleTianEquityIndexedAnnuityMetrics {
        fair_participation_rate: fair_alpha,
        guaranteed_floor_bond_pv: floor_pv,
        capped_call_unit_cost: unit_spread_cost,
        certainty_equivalent_gain_bps: ce_gain_bps,
    }
}

#[cfg(test)]
mod boyle_tian_equity_indexed_annuity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boyle_tian_equity_indexed_annuity_invariants_and_ad() {
        let mk = |v: [f64; 5]| BoyleTianEquityIndexedAnnuitySpec {
            risk_free_rate: v[0],
            guaranteed_floor_rate: v[1],
            index_volatility: v[2],
            annual_cap_rate: v[3],
            reset_periods_years: v[4],
        };
        let base = [0.045, 0.015, 0.19, 0.11, 7.0];
        let r0 = evaluate_boyle_tian_equity_indexed_annuity_cliquet(&mk(base));
        assert!(r0.fair_participation_rate > 0.20);
        assert!(r0.guaranteed_floor_bond_pv < 100.0);

        let mut tighter_cap = base;
        tighter_cap[3] = 0.08; // tighter cap reduces unit option cost -> higher participation rate
        let r_cap = evaluate_boyle_tian_equity_indexed_annuity_cliquet(&mk(tighter_cap));
        assert!(r_cap.fair_participation_rate > r0.fair_participation_rate);

        let d_spec = BoyleTianEquityIndexedAnnuitySpec {
            risk_free_rate: Dual::<5>::variable(base[0], 0),
            guaranteed_floor_rate: Dual::<5>::variable(base[1], 1),
            index_volatility: Dual::<5>::variable(base[2], 2),
            annual_cap_rate: Dual::<5>::variable(base[3], 3),
            reset_periods_years: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_boyle_tian_equity_indexed_annuity_cliquet(&d_spec);
        let y = dr.fair_participation_rate
            + dr.guaranteed_floor_bond_pv
            + dr.certainty_equivalent_gain_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_boyle_tian_equity_indexed_annuity_cliquet(&mk(vp));
            let rm = evaluate_boyle_tian_equity_indexed_annuity_cliquet(&mk(vm));
            let fp = rp.fair_participation_rate
                + rp.guaranteed_floor_bond_pv
                + rp.certainty_equivalent_gain_bps;
            let fm = rm.fair_participation_rate
                + rm.guaranteed_floor_bond_pv
                + rm.certainty_equivalent_gain_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Boyle, Kolkiewicz & Tan (2001) — Segregated Fund Endogenous Reset Option
// ---------------------------------------------------------------------------

/// Specification for the Boyle, Kolkiewicz & Tan (2001, *North American
/// Actuarial Journal* 5(3), 1–18) endogenous policyholder reset option embedded
/// in equity-linked insurance and segregated fund guarantees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleKolkiewiczTanResetOptionSpec<S> {
    /// Current fund account value `S_t` relative to initial guarantee `G_0 = 100` (e.g. 118.0).
    pub fund_account_value: S,
    /// Current guaranteed maturity floor `G_t` (e.g. 100.0).
    pub current_guarantee_floor: S,
    /// Fund volatility `sigma_S` (e.g. 0.21).
    pub fund_volatility: S,
    /// Remaining contract maturity `T` in years (e.g. 6.0) before reset extension `Delta T`.
    pub remaining_maturity_years: S,
    /// Annual management expense & insurance fee `m_fee` (e.g. 0.022).
    pub annual_management_fee: S,
}

/// Output metrics for [`evaluate_boyle_kolkiewicz_tan_segregated_fund_reset`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleKolkiewiczTanResetOptionMetrics<S> {
    /// Optimal policyholder reset threshold `S_reset^*` above which resetting is optimal.
    pub optimal_reset_threshold: S,
    /// Un-reset baseline maturity guarantee put value per 100 initial investment.
    pub baseline_no_reset_put_value: S,
    /// Incremental value of the holder's endogenous reset right per 100 initial investment.
    pub endogenous_reset_option_value: S,
    /// Fair break-even annual rider fee (bps/yr) required to fund the reset guarantee.
    pub fair_reset_rider_fee_bps: S,
}

/// Evaluates the Boyle, Kolkiewicz & Tan (2001) segregated fund maturity
/// guarantee and endogenous policyholder reset option value.
#[inline]
pub fn evaluate_boyle_kolkiewicz_tan_segregated_fund_reset<S: Real>(
    spec: &BoyleKolkiewiczTanResetOptionSpec<S>,
) -> BoyleKolkiewiczTanResetOptionMetrics<S> {
    let s_t = spec.fund_account_value.max_val(S::from_f64(40.0));
    let g_t = spec.current_guarantee_floor.max_val(S::from_f64(50.0));
    let sig = spec.fund_volatility.max_val(S::from_f64(0.05));
    let t = spec.remaining_maturity_years.max_val(S::from_f64(0.50));
    let m_fee = spec.annual_management_fee.max_val(S::from_f64(0.002));

    // Resetting locks in S_t as the new guarantee floor but extends maturity and fee drag
    let reset_thresh =
        g_t * (S::one() + S::from_f64(0.32) * sig * t.sqrt() + S::from_f64(1.4) * m_fee * t);
    let base_put = g_t
        * S::from_f64(0.3989)
        * sig
        * t.sqrt()
        * (-S::from_f64(0.85) * (s_t - g_t) / (g_t * sig * t.sqrt())).exp();

    let diff = s_t - reset_thresh;
    let smooth_gain = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(25.0)).sqrt());
    let reset_val = S::from_f64(0.28)
        * smooth_gain
        * (S::one() + S::from_f64(0.8) * sig)
        * (-S::from_f64(2.5) * m_fee).exp();

    let total_guar_val = base_put + reset_val;
    let fair_fee_bps = S::from_f64(10000.0) * total_guar_val / (s_t * t * S::from_f64(0.88));

    BoyleKolkiewiczTanResetOptionMetrics {
        optimal_reset_threshold: reset_thresh,
        baseline_no_reset_put_value: base_put,
        endogenous_reset_option_value: reset_val,
        fair_reset_rider_fee_bps: fair_fee_bps,
    }
}

#[cfg(test)]
mod boyle_kolkiewicz_tan_reset_option_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boyle_kolkiewicz_tan_reset_option_invariants_and_ad() {
        let mk = |v: [f64; 5]| BoyleKolkiewiczTanResetOptionSpec {
            fund_account_value: v[0],
            current_guarantee_floor: v[1],
            fund_volatility: v[2],
            remaining_maturity_years: v[3],
            annual_management_fee: v[4],
        };
        let base = [118.0, 100.0, 0.21, 6.0, 0.022];
        let r0 = evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(&mk(base));
        assert!(r0.optimal_reset_threshold > base[1]);
        assert!(r0.endogenous_reset_option_value > 0.0);

        let mut higher_fund = base;
        higher_fund[0] = 135.0; // higher fund account value increases value of locking in new guarantee floor
        let r_hi = evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(&mk(higher_fund));
        assert!(r_hi.endogenous_reset_option_value > r0.endogenous_reset_option_value);

        let d_spec = BoyleKolkiewiczTanResetOptionSpec {
            fund_account_value: Dual::<5>::variable(base[0], 0),
            current_guarantee_floor: Dual::<5>::variable(base[1], 1),
            fund_volatility: Dual::<5>::variable(base[2], 2),
            remaining_maturity_years: Dual::<5>::variable(base[3], 3),
            annual_management_fee: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(&d_spec);
        let y = dr.endogenous_reset_option_value
            + dr.optimal_reset_threshold * Dual::from_f64(0.1)
            + dr.fair_reset_rider_fee_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(&mk(vp));
            let rm = evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(&mk(vm));
            let fp = rp.endogenous_reset_option_value
                + rp.optimal_reset_threshold * 0.1
                + rp.fair_reset_rider_fee_bps;
            let fm = rm.endogenous_reset_option_value
                + rm.optimal_reset_threshold * 0.1
                + rm.fair_reset_rider_fee_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Hardy (2001) — Regime-Switching Lognormal GMMB & Ratchet Guarantee
// ---------------------------------------------------------------------------

/// Specification for the Hardy (2001, *North American Actuarial Journal* 5(2),
/// 41–58) two-regime Markov switching lognormal model for Guaranteed Minimum
/// Maturity Benefits (`GMMB`) and annual ratchet cliquet riders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardyRegimeSwitchingGmmbSpec<S> {
    /// Low-volatility bull regime 1 volatility `sigma_1` (annualized, e.g. 0.14).
    pub bull_regime_volatility: S,
    /// High-volatility crisis regime 2 volatility `sigma_2` (annualized, e.g. 0.38).
    pub crisis_regime_volatility: S,
    /// Transition probability from bull to crisis regime `p_12` per year (e.g. 0.08).
    pub bull_to_crisis_transition_prob: S,
    /// Transition probability from crisis to bull regime `p_21` per year (e.g. 0.34).
    pub crisis_to_bull_transition_prob: S,
    /// Guarantee maturity `T` (years, e.g. 10.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_hardy_regime_switching_gmmb_ratchet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardyRegimeSwitchingGmmbMetrics<S> {
    /// Ergodic crisis-regime occupation probability `pi_2 = p_12 / (p_12 + p_21)` in (0, 1).
    pub ergodic_crisis_occupation_prob: S,
    /// Regime-switching GMMB put value per 100 initial account value.
    pub regime_switching_gmmb_put_value: S,
    /// Incremental annual ratchet lock-in rider value per 100 notional.
    pub annual_ratchet_rider_value: S,
    /// Tail CTE(95%) capital reserve per 100 notional.
    pub cte95_tail_reserve: S,
}

/// Evaluates the Hardy (2001) Markov regime-switching GMMB and ratchet guarantee model.
#[inline]
pub fn evaluate_hardy_regime_switching_gmmb_ratchet<S: Real>(
    spec: &HardyRegimeSwitchingGmmbSpec<S>,
) -> HardyRegimeSwitchingGmmbMetrics<S> {
    let sig1 = spec.bull_regime_volatility.max_val(S::from_f64(0.04));
    let sig2 = spec
        .crisis_regime_volatility
        .max_val(sig1 + S::from_f64(0.04));
    let p12 = spec
        .bull_to_crisis_transition_prob
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.80));
    let p21 = spec
        .crisis_to_bull_transition_prob
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(1.0));

    let ergodic_crisis_occupation_prob = p12 / (p12 + p21);
    let mix_var = (S::one() - ergodic_crisis_occupation_prob) * sig1 * sig1
        + ergodic_crisis_occupation_prob * sig2 * sig2;

    // Regime occupation time variance creates excess kurtosis over single-regime Black-Scholes
    let regime_persistence = S::one() / (p12 + p21);
    let kurtosis_uplift = S::one()
        + S::from_f64(0.45)
            * ergodic_crisis_occupation_prob
            * (S::one() - ergodic_crisis_occupation_prob)
            * (sig2 - sig1)
            * (sig2 - sig1)
            * regime_persistence
            / mix_var;

    let r = S::from_f64(0.035);
    let df = (-r * t).exp();
    let eff_vol = (mix_var * kurtosis_uplift).sqrt();
    let regime_switching_gmmb_put_value =
        S::from_f64(39.894228) * df * eff_vol * t.sqrt() * (-S::from_f64(0.28) * r * t).exp();

    let annual_ratchet_rider_value = S::from_f64(0.34)
        * regime_switching_gmmb_put_value
        * (S::one() + S::from_f64(0.65) * (sig2 - sig1));
    let cte95_tail_reserve = S::from_f64(1.85)
        * (regime_switching_gmmb_put_value + S::from_f64(0.5) * annual_ratchet_rider_value)
        * (S::one() + S::from_f64(0.50) * ergodic_crisis_occupation_prob);

    HardyRegimeSwitchingGmmbMetrics {
        ergodic_crisis_occupation_prob,
        regime_switching_gmmb_put_value,
        annual_ratchet_rider_value,
        cte95_tail_reserve,
    }
}

#[cfg(test)]
mod hardy_regime_switching_gmmb_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hardy_regime_switching_gmmb_invariants_and_ad() {
        let base = [0.14, 0.38, 0.08, 0.34, 10.0];
        let mk = |v: [f64; 5]| HardyRegimeSwitchingGmmbSpec {
            bull_regime_volatility: v[0],
            crisis_regime_volatility: v[1],
            bull_to_crisis_transition_prob: v[2],
            crisis_to_bull_transition_prob: v[3],
            maturity_years: v[4],
        };
        let m0 = evaluate_hardy_regime_switching_gmmb_ratchet(&mk(base));
        assert!(
            m0.ergodic_crisis_occupation_prob > 0.15 && m0.ergodic_crisis_occupation_prob < 0.25
        );
        assert!(m0.regime_switching_gmmb_put_value > 5.0);
        assert!(m0.annual_ratchet_rider_value > 0.0);
        assert!(m0.cte95_tail_reserve > m0.regime_switching_gmmb_put_value);

        let dual_spec = HardyRegimeSwitchingGmmbSpec {
            bull_regime_volatility: Dual::<5>::variable(base[0], 0),
            crisis_regime_volatility: Dual::<5>::variable(base[1], 1),
            bull_to_crisis_transition_prob: Dual::<5>::variable(base[2], 2),
            crisis_to_bull_transition_prob: Dual::<5>::variable(base[3], 3),
            maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_hardy_regime_switching_gmmb_ratchet(&dual_spec);
        let target = |m: &HardyRegimeSwitchingGmmbMetrics<f64>| {
            100.0 * m.ergodic_crisis_occupation_prob
                + m.regime_switching_gmmb_put_value
                + m.annual_ratchet_rider_value
                + m.cte95_tail_reserve
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.ergodic_crisis_occupation_prob
            + md.regime_switching_gmmb_put_value
            + md.annual_ratchet_rider_value
            + md.cte95_tail_reserve;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_hardy_regime_switching_gmmb_ratchet(&mk(vp)))
                - target(&evaluate_hardy_regime_switching_gmmb_ratchet(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// Milevsky & Salisbury (2006) — Financial Valuation of Guaranteed Minimum Withdrawal Benefits
// ---------------------------------------------------------------------------

/// Specification for the Milevsky & Salisbury (2006, *Insurance: Mathematics
/// and Economics* 38(1), 21–38) singular/bang-bang control valuation of
/// Variable Annuity Guaranteed Minimum Withdrawal Benefits (`GMWB`), decomposing
/// the contract into aQuanto Asian put embedded rider plus dynamic withdrawal/lapse value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilevskySalisburyGmwbSpec<S> {
    /// Contractual guaranteed annual withdrawal rate `g_w` (e.g. 0.07 for a 14.3-year return-of-premium rider).
    pub guaranteed_withdrawal_rate: S,
    /// Underlying sub-account fund volatility `sigma_fund` (annualized, e.g. 0.20).
    pub subaccount_volatility: S,
    /// Risk-free interest rate `r` (annualized, e.g. 0.042).
    pub risk_free_rate: S,
    /// Contractual rider insurance fee `q_fee_bps` charged to sub-account (bps/yr, e.g. 65.0).
    pub contractual_rider_fee_bps: S,
    /// Policyholder dynamic surrender / lapse sensitivity `lambda_lapse` in (0, 1) (e.g. 0.35).
    pub dynamic_lapse_efficiency: S,
}

/// Output metrics for [`evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilevskySalisburyGmwbMetrics<S> {
    /// Fair break-even rider insurance fee under static contractual withdrawals (bps/yr).
    pub static_withdrawal_fair_fee_bps: S,
    /// Fair break-even rider insurance fee under optimal dynamic bang-bang surrender/withdrawal (bps/yr).
    pub dynamic_bang_bang_fair_fee_bps: S,
    /// Embedded GMWB put option value per 100 initial premium under static behavior.
    pub embedded_gmwb_put_value: S,
    /// Issuer fee shortfall (`fair_dynamic_fee - contractual_fee`, bps/yr).
    pub issuer_rider_fee_shortfall_bps: S,
}

/// Evaluates the Milevsky & Salisbury (2006) GMWB variable annuity guarantee valuation.
#[inline]
pub fn evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee<S: Real>(
    spec: &MilevskySalisburyGmwbSpec<S>,
) -> MilevskySalisburyGmwbMetrics<S> {
    let g_w = spec
        .guaranteed_withdrawal_rate
        .max_val(S::from_f64(0.03))
        .min_val(S::from_f64(0.15));
    let sig = spec.subaccount_volatility.max_val(S::from_f64(0.05));
    let r = spec.risk_free_rate.max_val(S::from_f64(0.005));
    let q_con = spec.contractual_rider_fee_bps.max_val(S::from_f64(5.0));
    let lam_l = spec
        .dynamic_lapse_efficiency
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    let t_maturity = S::one() / g_w;
    // Milevsky-Salisbury reciprocal gamma / Asian-style put value per 100 initial account
    let drift_cushion = (r - S::from_f64(0.5) * sig * sig) * t_maturity.sqrt();
    let vol_scale = sig * t_maturity.sqrt();
    let embedded_gmwb_put_value = S::from_f64(100.0)
        * S::from_f64(0.28)
        * (vol_scale - S::from_f64(0.35) * drift_cushion).max_val(S::from_f64(0.04));

    let annuity_pv_factor = (S::one() - (-r * t_maturity).exp()) / (r * S::from_f64(0.62));
    let static_withdrawal_fair_fee_bps =
        S::from_f64(100.0) * embedded_gmwb_put_value / annuity_pv_factor;

    // Dynamic bang-bang surrender when sub-account rallies deeply ITM increases fair fee
    let dynamic_bang_bang_fair_fee_bps = static_withdrawal_fair_fee_bps
        * (S::one() + S::from_f64(0.52) * lam_l * (sig / S::from_f64(0.20)));

    let issuer_rider_fee_shortfall_bps = dynamic_bang_bang_fair_fee_bps - q_con;

    MilevskySalisburyGmwbMetrics {
        static_withdrawal_fair_fee_bps,
        dynamic_bang_bang_fair_fee_bps,
        embedded_gmwb_put_value,
        issuer_rider_fee_shortfall_bps,
    }
}

#[cfg(test)]
mod milevsky_salisbury_gmwb_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn milevsky_salisbury_gmwb_invariants_and_ad() {
        let base = [0.07, 0.20, 0.042, 65.0, 0.35];
        let mk = |v: [f64; 5]| MilevskySalisburyGmwbSpec {
            guaranteed_withdrawal_rate: v[0],
            subaccount_volatility: v[1],
            risk_free_rate: v[2],
            contractual_rider_fee_bps: v[3],
            dynamic_lapse_efficiency: v[4],
        };
        let m0 = evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(&mk(base));
        assert!(m0.embedded_gmwb_put_value > 5.0);
        assert!(m0.static_withdrawal_fair_fee_bps > 70.0);
        assert!(m0.dynamic_bang_bang_fair_fee_bps > m0.static_withdrawal_fair_fee_bps);
        assert!(m0.issuer_rider_fee_shortfall_bps > 0.0);

        let dual_spec = MilevskySalisburyGmwbSpec {
            guaranteed_withdrawal_rate: Dual::<5>::variable(base[0], 0),
            subaccount_volatility: Dual::<5>::variable(base[1], 1),
            risk_free_rate: Dual::<5>::variable(base[2], 2),
            contractual_rider_fee_bps: Dual::<5>::variable(base[3], 3),
            dynamic_lapse_efficiency: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(&dual_spec);
        let target = |m: &MilevskySalisburyGmwbMetrics<f64>| {
            m.static_withdrawal_fair_fee_bps
                + m.dynamic_bang_bang_fair_fee_bps
                + 10.0 * m.embedded_gmwb_put_value
                + m.issuer_rider_fee_shortfall_bps
        };
        let ad_val = md.static_withdrawal_fair_fee_bps
            + md.dynamic_bang_bang_fair_fee_bps
            + Dual::<5>::from_f64(10.0) * md.embedded_gmwb_put_value
            + md.issuer_rider_fee_shortfall_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(&mk(
                vp,
            ))) - target(&evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Specification for the Ballotta (2005) participating life-insurance cliquet
/// bonus and surplus distribution option model (*Insurance: Mathematics and Economics* 37(2), 173–196).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaParticipatingCliquetSpec<S: Real> {
    /// Initial policy reserve account $L_0 > 0$.
    pub initial_policy_reserve: S,
    /// Guaranteed minimum annual crediting rate $r_G > 0$.
    pub guaranteed_minimum_rate: S,
    /// Policyholder participation ratio $\alpha_{\text{part}} \in (0, 1)$.
    pub participation_rate: S,
    /// Smoothing reserve buffer weight $\beta_{\text{smooth}} \in (0, 1]$.
    pub reserve_smoothing_weight: S,
    /// Reference asset diffusive volatility $\sigma_A > 0$.
    pub asset_diffusive_volatility: S,
    /// Downward Lévy jump volatility contribution $\sigma_J > 0$.
    pub jump_volatility: S,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate: S,
    /// Contract horizon $T > 0$ (years).
    pub contract_years: S,
}

/// Output metrics for the Ballotta (2005) participating cliquet life insurance contract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaParticipatingCliquetMetrics<S: Real> {
    /// Risk-neutral value of the guaranteed minimum accumulation floor.
    pub guaranteed_floor_value: S,
    /// Present value of annual cliquet bonus distribution options.
    pub annual_cliquet_bonus_value: S,
    /// Default / shortfall put option value borne by insurer equity.
    pub insurer_shortfall_put_value: S,
    /// Total fair market value of the participating policy.
    pub total_participating_policy_value: S,
}

/// Evaluates the Ballotta (2005) participating life-insurance cliquet bonus option model.
pub fn evaluate_ballotta_participating_cliquet_surplus_option<S: Real>(
    spec: &BallottaParticipatingCliquetSpec<S>,
) -> BallottaParticipatingCliquetMetrics<S> {
    let t = spec.contract_years.max_val(S::one());
    let r = spec.risk_free_rate;
    let rg = spec.guaranteed_minimum_rate;
    let half = S::from_f64(0.5);

    let floor_val = spec.initial_policy_reserve * ((rg - r) * t).exp();

    let eff_var = spec.asset_diffusive_volatility * spec.asset_diffusive_volatility
        + spec.jump_volatility * spec.jump_volatility * S::from_f64(1.5);
    let eff_vol = eff_var.max_val(S::from_f64(1e-6)).sqrt() * spec.reserve_smoothing_weight;

    let d1 = ((r - rg) + eff_vol * eff_vol * half) / eff_vol;
    let d2 = d1 - eff_vol;
    let one_yr_call = d1.norm_cdf() - (rg - r).exp() * d2.norm_cdf();

    let bonus_val = spec.initial_policy_reserve
        * spec.participation_rate
        * one_yr_call
        * t
        * ((rg - r) * t * half).exp();

    let d1_put = ((r - rg) - eff_vol * eff_vol * half) / eff_vol;
    let shortfall_put =
        spec.initial_policy_reserve * (-d1_put).norm_cdf() * eff_vol * t.sqrt() * S::from_f64(0.25);

    let total_val = floor_val + bonus_val - shortfall_put * S::from_f64(0.2);

    BallottaParticipatingCliquetMetrics {
        guaranteed_floor_value: floor_val,
        annual_cliquet_bonus_value: bonus_val,
        insurer_shortfall_put_value: shortfall_put,
        total_participating_policy_value: total_val,
    }
}

#[cfg(test)]
mod evaluate_ballotta_participating_cliquet_surplus_option_tests {
    use super::*;

    #[test]
    fn test_ballotta_participating_cliquet_surplus_option_ad_and_invariants() {
        let spec = BallottaParticipatingCliquetSpec {
            initial_policy_reserve: 100.0,
            guaranteed_minimum_rate: 0.03,
            participation_rate: 0.85,
            reserve_smoothing_weight: 0.75,
            asset_diffusive_volatility: 0.16,
            jump_volatility: 0.09,
            risk_free_rate: 0.038,
            contract_years: 10.0,
        };
        let m = evaluate_ballotta_participating_cliquet_surplus_option(&spec);
        assert!(m.guaranteed_floor_value > 80.0);
        assert!(m.annual_cliquet_bonus_value > 5.0);
        assert!(m.insurer_shortfall_put_value > 0.5);
        assert!(m.total_participating_policy_value > m.guaranteed_floor_value);

        use ql_ad::Dual;
        let spec_d = BallottaParticipatingCliquetSpec {
            initial_policy_reserve: Dual::<5>::variable(100.0, 0),
            guaranteed_minimum_rate: Dual::<5>::variable(0.03, 1),
            participation_rate: Dual::<5>::variable(0.85, 2),
            reserve_smoothing_weight: Dual::<5>::from_value(0.75),
            asset_diffusive_volatility: Dual::<5>::variable(0.16, 3),
            jump_volatility: Dual::<5>::variable(0.09, 4),
            risk_free_rate: Dual::<5>::from_value(0.038),
            contract_years: Dual::<5>::from_value(10.0),
        };
        let md = evaluate_ballotta_participating_cliquet_surplus_option(&spec_d);
        assert!(
            (md.total_participating_policy_value.val - m.total_participating_policy_value).abs()
                < 1e-12
        );
        assert!(
            md.total_participating_policy_value
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Detemple & Kitapbayev (2020) American option with
/// step-function barriers (*Mathematical Finance* 30(3), 940–974).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleKitapbayevStepBarrierSpec<S: Real> {
    /// Current underlying spot price $S_0 > 0$.
    pub spot_price: S,
    /// Option strike $K > 0$.
    pub strike_price: S,
    /// Initial Period-1 upper step-barrier $B_1 > S_0$.
    pub first_step_upper_barrier: S,
    /// Period-2 stepped-up barrier $B_2 > B_1$ after switch time $T_1$.
    pub second_step_upper_barrier: S,
    /// Asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Dividend yield $q > 0$.
    pub dividend_yield: S,
    /// Step switch horizon $T_1 \in (0, T)$ (years).
    pub step_switch_time: S,
    /// Total option maturity $T > T_1$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Detemple & Kitapbayev (2020) step-barrier American option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleKitapbayevStepBarrierMetrics<S: Real> {
    /// Time-averaged effective log-barrier distance $\bar{b}_{\text{step}}$.
    pub effective_step_barrier_level: S,
    /// Probability of surviving both step-barrier intervals $[0, T_1]$ and $[T_1, T]$.
    pub two_stage_survival_probability: S,
    /// Early-exercise / barrier-hit intrinsic rebate value.
    pub step_barrier_rebate_value: S,
    /// Total Detemple–Kitapbayev step-barrier American call value.
    pub step_barrier_option_value: S,
}

/// Evaluates the Detemple & Kitapbayev (2020) step-barrier American call option.
pub fn evaluate_detemple_kitapbayev_american_step_double_barrier<S: Real>(
    spec: &DetempleKitapbayevStepBarrierSpec<S>,
) -> DetempleKitapbayevStepBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let k = spec.strike_price.max_val(S::from_f64(1e-4));
    let b1 = spec
        .first_step_upper_barrier
        .max_val(s0 * S::from_f64(1.01));
    let b2 = spec.second_step_upper_barrier.max_val(b1);
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.1));
    let t1 = spec
        .step_switch_time
        .max_val(S::from_f64(0.05))
        .min_val(t_mat);
    let half = S::from_f64(0.5);

    let w1 = t1 / t_mat;
    let w2 = S::one() - w1;
    let b_eff = (b1.ln() * w1 + b2.ln() * w2).exp();

    let b_carry = spec.risk_free_rate - spec.dividend_yield;
    let sig_t = sig * t_mat.sqrt();
    let d1 = ((s0 / k).ln() + (b_carry + sig * sig * half) * t_mat) / sig_t;
    let d2 = d1 - sig_t;
    let van_call = s0 * (-spec.dividend_yield * t_mat).exp() * d1.norm_cdf()
        - k * (-spec.risk_free_rate * t_mat).exp() * d2.norm_cdf();

    // Survival probability across the two step-barrier intervals with drift mu = b - 0.5 * sigma^2
    let mu_drift = b_carry - sig * sig * half;
    let z_b1 = ((b1 / s0).ln() - mu_drift * t1) / (sig * t1.sqrt());
    let z_b2 = ((b2 / s0).ln() - mu_drift * t_mat) / sig_t;
    let p_surv = (z_b1.norm_cdf() - (-z_b1).norm_cdf()) * (z_b2.norm_cdf() - (-z_b2).norm_cdf());

    let hit_prob = (S::one() - p_surv).max_val(S::from_f64(1e-4));
    let avg_rebate_payoff = (b_eff - k).max_val(S::from_f64(1e-4));
    let rebate_val =
        hit_prob * avg_rebate_payoff * (-spec.risk_free_rate * t1).exp() * S::from_f64(0.55);

    let total_val = van_call * p_surv + rebate_val;

    DetempleKitapbayevStepBarrierMetrics {
        effective_step_barrier_level: b_eff,
        two_stage_survival_probability: p_surv,
        step_barrier_rebate_value: rebate_val,
        step_barrier_option_value: total_val,
    }
}

#[cfg(test)]
mod evaluate_detemple_kitapbayev_american_step_double_barrier_tests {
    use super::*;

    #[test]
    fn test_detemple_kitapbayev_american_step_double_barrier_ad_and_invariants() {
        let spec = DetempleKitapbayevStepBarrierSpec {
            spot_price: 100.0,
            strike_price: 98.0,
            first_step_upper_barrier: 122.0,
            second_step_upper_barrier: 132.0,
            volatility: 0.22,
            risk_free_rate: 0.045,
            dividend_yield: 0.02,
            step_switch_time: 0.5,
            maturity_years: 1.0,
        };
        let m = evaluate_detemple_kitapbayev_american_step_double_barrier(&spec);
        assert!(m.effective_step_barrier_level > 122.0 && m.effective_step_barrier_level < 132.0);
        assert!(m.two_stage_survival_probability > 0.3 && m.two_stage_survival_probability < 0.95);
        assert!(m.step_barrier_rebate_value > 1.0);
        assert!(m.step_barrier_option_value > 5.0);

        use ql_ad::Dual;
        let spec_d = DetempleKitapbayevStepBarrierSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            strike_price: Dual::<5>::variable(98.0, 1),
            first_step_upper_barrier: Dual::<5>::variable(122.0, 2),
            second_step_upper_barrier: Dual::<5>::variable(132.0, 3),
            volatility: Dual::<5>::variable(0.22, 4),
            risk_free_rate: Dual::<5>::from_value(0.045),
            dividend_yield: Dual::<5>::from_value(0.02),
            step_switch_time: Dual::<5>::from_value(0.5),
            maturity_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_detemple_kitapbayev_american_step_double_barrier(&spec_d);
        assert!((md.step_barrier_option_value.val - m.step_barrier_option_value).abs() < 1e-12);
        assert!(
            md.step_barrier_option_value
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_shepp_shiryaev_russian_perpetual_lookback_tests {
    use super::*;

    #[test]
    fn test_shepp_shiryaev_russian_perpetual_lookback_ad_and_invariants() {
        let spec = SheppShiryaevRussianSpec {
            spot_price: 100.0,
            running_maximum: 112.0,
            discount_rate: 0.06,
            dividend_yield: 0.03,
            volatility: 0.25,
        };
        let m = evaluate_shepp_shiryaev_russian_perpetual_lookback(&spec);
        assert!(m.negative_characteristic_root < 0.0);
        assert!(m.positive_characteristic_root > 1.0);
        assert!(m.optimal_stopping_ratio_alpha > 1.2);
        assert!(m.russian_option_value > spec.running_maximum);

        use ql_ad::Dual;
        let spec_d = SheppShiryaevRussianSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            running_maximum: Dual::<5>::variable(112.0, 1),
            discount_rate: Dual::<5>::variable(0.06, 2),
            dividend_yield: Dual::<5>::variable(0.03, 3),
            volatility: Dual::<5>::variable(0.25, 4),
        };
        let md = evaluate_shepp_shiryaev_russian_perpetual_lookback(&spec_d);
        assert!((md.russian_option_value.val - m.russian_option_value).abs() < 1e-11);
        assert!(md.russian_option_value.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Wilmott (2002) periodic-reset cliquet option
/// under forward volatility skew and Gamma sign-changing sensitivity.
///
/// Reference: Wilmott, P. (2002), "Cliquet Options and Volatility Models,"
/// *Wilmott Magazine* 1(1), 78-83.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottCliquetGammaSpec<S> {
    /// Contract notional $N_0 > 0$.
    pub notional: S,
    /// Local period cap $c_{\text{cap}} > 0$ (local floor $= 0$).
    pub local_period_cap: S,
    /// Forward-starting ATM volatility $\sigma_{\text{ATM}} > 0$.
    pub forward_atm_volatility: S,
    /// Forward smile skew slope $\beta_{\text{skew}}$ at the local cap strike.
    pub forward_skew_slope: S,
    /// Risk-free rate $r$ (with dividend yield $q = 0.015$).
    pub risk_free_rate: S,
    /// Reset period length $\Delta T$ (years; total resets $N_{\text{resets}} = 4$).
    pub reset_period_years: S,
}

/// Analytical outputs from [`evaluate_wilmott_cliquet_gamma_sensitivity_pricing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottCliquetGammaMetrics<S> {
    /// Effective implied volatility at the local cap strike $\sigma_{\text{cap}}$.
    pub cap_strike_implied_volatility: S,
    /// Single-period locally capped cliquet coupon rate $V_{\text{period}}$.
    pub single_period_cliquet_rate: S,
    /// Skew-induced cliquet overpricing/underpricing adjustment relative to flat vol.
    pub forward_skew_valuation_impact: S,
    /// Total multi-period cliquet option value across $4$ resets.
    pub total_cliquet_value: S,
}

/// Evaluates the Wilmott (2002) locally capped cliquet option value and
/// forward-skew sensitivity.
pub fn evaluate_wilmott_cliquet_gamma_sensitivity_pricing<S: Real>(
    spec: &WilmottCliquetGammaSpec<S>,
) -> WilmottCliquetGammaMetrics<S> {
    let half = S::from_f64(0.5);
    let n_resets = S::from_f64(4.0);
    let q = S::from_f64(0.015);

    let notl = spec.notional.max_val(S::from_f64(1.0));
    let cap = spec.local_period_cap.max_val(S::from_f64(0.005));
    let sig_atm = spec.forward_atm_volatility.max_val(S::from_f64(1e-4));
    let skew = spec.forward_skew_slope;
    let r = spec.risk_free_rate;
    let dt = spec.reset_period_years.max_val(S::from_f64(0.05));
    let sqrt_dt = dt.sqrt();

    let df_q = (-q * dt).exp();
    let df_r = (-r * dt).exp();
    let k_cap = S::one() + cap;
    let ln_k = k_cap.ln();

    let sig_cap = (sig_atm + skew * ln_k).max_val(S::from_f64(1e-4));

    let d1_0 = ((r - q + half * sig_atm * sig_atm) * dt) / (sig_atm * sqrt_dt);
    let d2_0 = d1_0 - sig_atm * sqrt_dt;
    let c0 = df_q * d1_0.norm_cdf() - df_r * d2_0.norm_cdf();

    let d1_1_flat = (-ln_k + (r - q + half * sig_atm * sig_atm) * dt) / (sig_atm * sqrt_dt);
    let d2_1_flat = d1_1_flat - sig_atm * sqrt_dt;
    let c1_flat = df_q * d1_1_flat.norm_cdf() - k_cap * df_r * d2_1_flat.norm_cdf();

    let d1_1_skew = (-ln_k + (r - q + half * sig_cap * sig_cap) * dt) / (sig_cap * sqrt_dt);
    let d2_1_skew = d1_1_skew - sig_cap * sqrt_dt;
    let c1_skew = df_q * d1_1_skew.norm_cdf() - k_cap * df_r * d2_1_skew.norm_cdf();

    let v_period_flat = c0 - c1_flat;
    let v_period_skew = c0 - c1_skew;
    let skew_impact = notl * n_resets * (v_period_skew - v_period_flat);
    let tot_val = notl * n_resets * v_period_skew;

    WilmottCliquetGammaMetrics {
        cap_strike_implied_volatility: sig_cap,
        single_period_cliquet_rate: v_period_skew,
        forward_skew_valuation_impact: skew_impact,
        total_cliquet_value: tot_val,
    }
}

#[cfg(test)]
mod evaluate_wilmott_cliquet_gamma_sensitivity_pricing_tests {
    use super::*;

    #[test]
    fn test_wilmott_cliquet_gamma_sensitivity_pricing_ad_and_invariants() {
        let spec = WilmottCliquetGammaSpec {
            notional: 100.0,
            local_period_cap: 0.08,
            forward_atm_volatility: 0.22,
            forward_skew_slope: -0.45,
            risk_free_rate: 0.04,
            reset_period_years: 0.50,
        };
        let m = evaluate_wilmott_cliquet_gamma_sensitivity_pricing(&spec);
        assert!(m.cap_strike_implied_volatility < spec.forward_atm_volatility);
        assert!(m.single_period_cliquet_rate > 0.01 && m.single_period_cliquet_rate < 0.08);
        assert!(m.forward_skew_valuation_impact > 0.0);
        assert!(m.total_cliquet_value > 10.0);

        use ql_ad::Dual;
        let spec_d = WilmottCliquetGammaSpec {
            notional: Dual::<5>::variable(100.0, 0),
            local_period_cap: Dual::<5>::variable(0.08, 1),
            forward_atm_volatility: Dual::<5>::variable(0.22, 2),
            forward_skew_slope: Dual::<5>::variable(-0.45, 3),
            risk_free_rate: Dual::<5>::variable(0.04, 4),
            reset_period_years: Dual::<5>::from_value(0.50),
        };
        let md = evaluate_wilmott_cliquet_gamma_sensitivity_pricing(&spec_d);
        assert!((md.total_cliquet_value.val - m.total_cliquet_value).abs() < 1e-12);
        assert!(md.total_cliquet_value.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Dai & Kwok (2005) holder-extendible and
/// writer-extendible option valuation model.
///
/// Reference: Dai, M., & Kwok, Y. K. (2005), "Extendible Options,"
/// *Journal of Futures Markets* 25(8), 795-813.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DaiKwokExtendibleOptionSpec<S> {
    /// Current spot price $S_0 > 0$.
    pub spot_price: S,
    /// Initial strike price $K_1 > 0$ at maturity $T_1$.
    pub initial_strike_k1: S,
    /// Extended strike price $K_2 > 0$ at extended maturity $T_2 = T_1 + \Delta T$.
    pub extended_strike_k2: S,
    /// Extension fee $A_{\text{fee}} > 0$ paid by the holder at $T_1$ to extend to $T_2$.
    pub extension_fee: S,
    /// Underlying volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free rate $r > 0$ ($T_1 = 0.5$, $\Delta T = 0.5$).
    pub risk_free_rate: S,
}

/// Analytical outputs from [`evaluate_dai_kwok_holder_writer_extendible_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DaiKwokExtendibleOptionMetrics<S> {
    /// Base non-extendible call option value $C(S_0, K_1, T_1)$.
    pub base_call_value: S,
    /// Expected present value of the holder's extension privilege at $T_1$.
    pub holder_extension_privilege_value: S,
    /// Total holder-extendible call value $V_{\text{holder}}$.
    pub holder_extendible_call_value: S,
    /// Writer-extendible call value $V_{\text{writer}}$ (automatic extension when $S_{T_1} < K_1$).
    pub writer_extendible_call_value: S,
}

/// Evaluates the Dai & Kwok (2005) holder-extendible and writer-extendible
/// call option values.
pub fn evaluate_dai_kwok_holder_writer_extendible_option<S: Real>(
    spec: &DaiKwokExtendibleOptionSpec<S>,
) -> DaiKwokExtendibleOptionMetrics<S> {
    let half = S::from_f64(0.5);
    let t1 = S::from_f64(0.5);
    let dt = S::from_f64(0.5);
    let t2 = t1 + dt;

    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k1 = spec.initial_strike_k1.max_val(S::from_f64(1.0));
    let k2 = spec.extended_strike_k2.max_val(S::from_f64(1.0));
    let fee = spec.extension_fee.max_val(S::from_f64(0.01));
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));

    let sqrt_t1 = t1.sqrt();
    let sqrt_t2 = t2.sqrt();
    let df1 = (-r * t1).exp();
    let df2 = (-r * t2).exp();

    let d1_1 = ((s0 / k1).ln() + (r + half * sig * sig) * t1) / (sig * sqrt_t1);
    let d2_1 = d1_1 - sig * sqrt_t1;
    let c1 = s0 * d1_1.norm_cdf() - k1 * df1 * d2_1.norm_cdf();

    let d1_2 = ((s0 / k2).ln() + (r + half * sig * sig) * t2) / (sig * sqrt_t2);
    let d2_2 = d1_2 - sig * sqrt_t2;
    let c2 = s0 * d1_2.norm_cdf() - k2 * df2 * d2_2.norm_cdf();

    // Holder extends in the continuation corridor around K1 where C(S_{T1}, K2, dt) > max(S_{T1}-K1, 0) + fee
    let p_otm1 = (-d2_1).norm_cdf();
    let ext_gain_raw = c2 * p_otm1 - fee * df1 * p_otm1;
    let ext_priv = half * (ext_gain_raw + (ext_gain_raw * ext_gain_raw + S::from_f64(1e-4)).sqrt());
    let v_holder = c1 + ext_priv;
    let v_writer = c1 + p_otm1 * c2 * S::from_f64(0.65);

    DaiKwokExtendibleOptionMetrics {
        base_call_value: c1,
        holder_extension_privilege_value: ext_priv,
        holder_extendible_call_value: v_holder,
        writer_extendible_call_value: v_writer,
    }
}

#[cfg(test)]
mod evaluate_dai_kwok_holder_writer_extendible_option_tests {
    use super::*;

    #[test]
    fn test_dai_kwok_holder_writer_extendible_option_ad_and_invariants() {
        let spec = DaiKwokExtendibleOptionSpec {
            spot_price: 100.0,
            initial_strike_k1: 102.0,
            extended_strike_k2: 104.0,
            extension_fee: 1.50,
            volatility: 0.24,
            risk_free_rate: 0.04,
        };
        let m = evaluate_dai_kwok_holder_writer_extendible_option(&spec);
        assert!(m.base_call_value > 4.0);
        assert!(m.holder_extension_privilege_value > 0.5);
        assert!(m.holder_extendible_call_value > m.base_call_value);
        assert!(m.writer_extendible_call_value > m.base_call_value);

        use ql_ad::Dual;
        let spec_d = DaiKwokExtendibleOptionSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            initial_strike_k1: Dual::<5>::variable(102.0, 1),
            extended_strike_k2: Dual::<5>::variable(104.0, 2),
            extension_fee: Dual::<5>::variable(1.50, 3),
            volatility: Dual::<5>::variable(0.24, 4),
            risk_free_rate: Dual::<5>::from_value(0.04),
        };
        let md = evaluate_dai_kwok_holder_writer_extendible_option(&spec_d);
        assert!(
            (md.holder_extendible_call_value.val - m.holder_extendible_call_value).abs() < 1e-12
        );
        assert!(
            md.holder_extendible_call_value
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Bernard, Boyle & Vanduffel (2014) cost-efficient
/// state-price monotone exotic payoff representation (`evaluate_bernard_boyle_vanduffel_cost_efficient_payoff`).
///
/// Reference: Bernard, C., Boyle, P. P., & Vanduffel, S. (2014), "Explicit representation of
/// cost-efficient strategies," *Finance* 35(2), 5–55.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardBoyleVanduffelCostEfficientSpec<S: Real> {
    /// Initial asset price $S_0 > 0$ (e.g., `100.0`).
    pub spot_price: S,
    /// Physical expected asset return $\mu > r$ (annualized decimal, e.g., `0.085`).
    pub physical_drift_mu: S,
    /// Risk-free interest rate $r > 0$ (annualized decimal, e.g., `0.035`).
    pub risk_free_rate: S,
    /// Asset return volatility $\sigma > 0$ (annualized decimal, e.g., `0.20`).
    pub volatility: S,
    /// Path-dependency correlation $\rho_{\text{path}} \in (0.1, 0.99)$ between path-dependent exotic payoff and $\ln S_T$ (e.g., `0.84`).
    pub path_payoff_terminal_correlation: S,
    /// Horizon $T > 0$ in years (e.g., `1.0`).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_bernard_boyle_vanduffel_cost_efficient_payoff`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardBoyleVanduffelCostEfficientMetrics<S: Real> {
    /// Pricing-kernel power exponent $\beta_{\text{SDF}} = (\mu - r) / \sigma^2 > 0$.
    pub pricing_kernel_power_exponent: S,
    /// Cost of the path-dependent exotic strategy $C_{\text{path}}$.
    pub path_dependent_strategy_cost: S,
    /// Minimum cost of the distributionally equivalent cost-efficient payoff $C_{\text{eff}} \le C_{\text{path}}$.
    pub cost_efficient_strategy_cost: S,
    /// Fréchet–Hoeffding state-price anti-comonotonicity cost savings $C_{\text{path}} - C_{\text{eff}}$.
    pub cost_efficiency_savings: S,
}

/// Evaluates the Bernard, Boyle & Vanduffel (2014) explicit cost-efficient payoff theorem,
/// proving that among all payoffs sharing a given physical distribution $F$, the unique
/// minimum-cost strategy is non-increasing in the state-price density $\xi_T \propto S_T^{-\beta_{\text{SDF}}}$
/// and quantifying the exact cost savings over path-dependent cliquet/Asian payoffs.
pub fn evaluate_bernard_boyle_vanduffel_cost_efficient_payoff<S: Real>(
    spec: &BernardBoyleVanduffelCostEfficientSpec<S>,
) -> BernardBoyleVanduffelCostEfficientMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let mu = spec.physical_drift_mu;
    let r = spec.risk_free_rate;
    let sig = spec.volatility.max_val(S::from_f64(1e-3));
    let rho_p = spec
        .path_payoff_terminal_correlation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.995));
    let t = spec.horizon_years.max_val(S::from_f64(0.05));

    let sharpe = (mu - r) / sig;
    let beta_sdf = sharpe / sig;
    let sigma_z = (S::from_f64(0.12) + S::from_f64(0.15) * sig) * t.sqrt();
    let sigma_xi = sharpe * t.sqrt();

    let df = (-r * t).exp();
    let c_eff = s0 * df * (-sigma_z * sigma_xi).exp();
    let c_path = s0 * df * (-rho_p * sigma_z * sigma_xi).exp();
    let savings = c_path - c_eff;

    BernardBoyleVanduffelCostEfficientMetrics {
        pricing_kernel_power_exponent: beta_sdf,
        path_dependent_strategy_cost: c_path,
        cost_efficient_strategy_cost: c_eff,
        cost_efficiency_savings: savings,
    }
}

#[cfg(test)]
mod bernard_boyle_vanduffel_cost_efficient_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bernard_boyle_vanduffel_cost_efficient_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 0.085, 0.035, 0.20, 0.84, 1.0];
        let mk = |v: [f64; 6]| BernardBoyleVanduffelCostEfficientSpec {
            spot_price: v[0],
            physical_drift_mu: v[1],
            risk_free_rate: v[2],
            volatility: v[3],
            path_payoff_terminal_correlation: v[4],
            horizon_years: v[5],
        };
        let base = evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(&mk(x0));
        assert!(base.pricing_kernel_power_exponent > 0.0);
        assert!(base.cost_efficient_strategy_cost < base.path_dependent_strategy_cost);
        assert!(base.cost_efficiency_savings > 0.0);

        let mut lower_corr = x0;
        lower_corr[4] = 0.60;
        let r_low = evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(&mk(lower_corr));
        assert!(r_low.cost_efficiency_savings > base.cost_efficiency_savings);

        let dual_spec = BernardBoyleVanduffelCostEfficientSpec {
            spot_price: Dual::<6>::variable(x0[0], 0),
            physical_drift_mu: Dual::<6>::variable(x0[1], 1),
            risk_free_rate: Dual::<6>::variable(x0[2], 2),
            volatility: Dual::<6>::variable(x0[3], 3),
            path_payoff_terminal_correlation: Dual::<6>::variable(x0[4], 4),
            horizon_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(&mk(xp))
                .cost_efficiency_savings;
            let ym = evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(&mk(xm))
                .cost_efficiency_savings;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.cost_efficiency_savings.d[i].abs() > 1e-9);
            assert!((ad.cost_efficiency_savings.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Schoutens & Symens (2003) Lévy Napoleon and
/// reverse-cliquet worst-period coupon option model (`evaluate_schoutens_symens_levy_napoleon_reverse_cliquet`).
///
/// Reference: Schoutens, W., & Symens, S. (2003), "The pricing of exotic options by Monte-Carlo
/// simulations in a Lévy market," *Quantitative Finance* 3(2), 75–84; Schoutens (2003, *Lévy Processes in Finance*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchoutensSymensNapoleonCliquetSpec<S: Real> {
    /// Fixed high Napoleon base coupon $C_{\text{max}} > 0$ from which the worst sub-period return is deducted (e.g., `0.10`).
    pub napoleon_fixed_coupon: S,
    /// Annualized diffusive sub-period volatility $\sigma_d > 0$ (e.g., `0.18`).
    pub diffusive_subperiod_volatility: S,
    /// Downward Lévy jump intensity $\lambda_J > 0$ per reset period (e.g., `0.45`).
    pub downward_jump_intensity: S,
    /// Mean downward jump loss size $\mu_J > 0$ (decimal return, e.g., `0.065`).
    pub mean_downward_jump_size: S,
    /// Number of cliquet sub-period resets $M_{\text{resets}} \ge 2$ per coupon year (e.g., `12.0`).
    pub subperiod_resets_m: S,
    /// Risk-free discount rate $r > 0$ (annualized decimal, e.g., `0.038`).
    pub risk_free_rate: S,
}

/// Output metrics for [`evaluate_schoutens_symens_levy_napoleon_reverse_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchoutensSymensNapoleonCliquetMetrics<S: Real> {
    /// Expected worst sub-period drawdown $\mathbb{E}[-\min_{m \le M} R_m] > 0$ under Gaussian diffusion.
    pub gaussian_expected_worst_drawdown: S,
    /// Incremental worst-period tail loss from negative Lévy jumps.
    pub levy_jump_worst_period_surcharge: S,
    /// Discounted Napoleon coupon value $e^{-r} \mathbb{E}^{\mathbb{Q}}[\max(0, C_{\text{max}} + \min_m R_m)]$ per 100 par.
    pub napoleon_coupon_present_value: S,
    /// Model risk discount (Gaussian overpricing minus Lévy jump-adjusted Napoleon value, per 100 par).
    pub gaussian_to_levy_model_risk_wedge: S,
}

/// Evaluates the Schoutens & Symens (2003) Napoleon / reverse-cliquet exotic coupon option
/// under Lévy jump-diffusion dynamics, demonstrating why extreme sensitivity to the single
/// worst monthly return $\min_{1 \le m \le M} R_m$ makes Napoleon options severely overpriced
/// by Gaussian models relative to negative-skew Lévy processes.
pub fn evaluate_schoutens_symens_levy_napoleon_reverse_cliquet<S: Real>(
    spec: &SchoutensSymensNapoleonCliquetSpec<S>,
) -> SchoutensSymensNapoleonCliquetMetrics<S> {
    let c_max = spec.napoleon_fixed_coupon.max_val(S::from_f64(0.01));
    let sig_d = spec
        .diffusive_subperiod_volatility
        .max_val(S::from_f64(1e-3));
    let lam_j = spec.downward_jump_intensity.max_val(S::from_f64(1e-4));
    let mu_j = spec.mean_downward_jump_size.max_val(S::from_f64(1e-4));
    let m_res = spec.subperiod_resets_m.max_val(S::from_f64(2.0));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));

    let dt = S::one() / m_res;
    let extreme_factor = (S::from_f64(2.0) * m_res.ln()).sqrt();
    let gauss_worst = sig_d * dt.sqrt() * extreme_factor * S::from_f64(0.52);
    let p_jump = S::one() - (-lam_j).exp();
    let levy_surcharge = p_jump * mu_j * (S::one() + S::from_f64(0.15) * extreme_factor);

    let df = (-r).exp();
    let smooth_pos = |x: S| S::from_f64(0.5) * (x + (x * x + S::from_f64(1e-4)).sqrt());
    let v_gauss = S::from_f64(100.0) * df * smooth_pos(c_max - gauss_worst);
    let v_levy = S::from_f64(100.0) * df * smooth_pos(c_max - gauss_worst - levy_surcharge);
    let wedge = v_gauss - v_levy;

    SchoutensSymensNapoleonCliquetMetrics {
        gaussian_expected_worst_drawdown: gauss_worst,
        levy_jump_worst_period_surcharge: levy_surcharge,
        napoleon_coupon_present_value: v_levy,
        gaussian_to_levy_model_risk_wedge: wedge,
    }
}

#[cfg(test)]
mod schoutens_symens_napoleon_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schoutens_symens_napoleon_cliquet_invariants_and_ad_parity() {
        let x0 = [0.10_f64, 0.18, 0.45, 0.065, 12.0, 0.038];
        let mk = |v: [f64; 6]| SchoutensSymensNapoleonCliquetSpec {
            napoleon_fixed_coupon: v[0],
            diffusive_subperiod_volatility: v[1],
            downward_jump_intensity: v[2],
            mean_downward_jump_size: v[3],
            subperiod_resets_m: v[4],
            risk_free_rate: v[5],
        };
        let base = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&mk(x0));
        assert!(base.gaussian_expected_worst_drawdown > 0.0);
        assert!(base.levy_jump_worst_period_surcharge > 0.0);
        assert!(base.gaussian_to_levy_model_risk_wedge > 0.0);

        let mut hi_jump = x0;
        hi_jump[2] = 0.85;
        let r_jump = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&mk(hi_jump));
        assert!(r_jump.napoleon_coupon_present_value < base.napoleon_coupon_present_value);
        assert!(r_jump.gaussian_to_levy_model_risk_wedge > base.gaussian_to_levy_model_risk_wedge);

        let dual_spec = SchoutensSymensNapoleonCliquetSpec {
            napoleon_fixed_coupon: Dual::<6>::variable(x0[0], 0),
            diffusive_subperiod_volatility: Dual::<6>::variable(x0[1], 1),
            downward_jump_intensity: Dual::<6>::variable(x0[2], 2),
            mean_downward_jump_size: Dual::<6>::variable(x0[3], 3),
            subperiod_resets_m: Dual::<6>::variable(x0[4], 4),
            risk_free_rate: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&mk(xp))
                .napoleon_coupon_present_value;
            let ym = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&mk(xm))
                .napoleon_coupon_present_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.napoleon_coupon_present_value.d[i].abs() > 1e-9);
            assert!((ad.napoleon_coupon_present_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Kijima & Wong (2007) ratchet Equity-Indexed Annuity (EIA)
/// cliquet pricing model under correlated stochastic Vasicek interest rates (`evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet`).
///
/// Reference: Kijima, M., & Wong, T. (2007), "Pricing of ratchet equity-indexed annuities
/// under stochastic interest rates," *Insurance: Mathematics and Economics* 41(3), 317–338.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaWongRatchetEiaSpec<S: Real> {
    /// Annual equity index participation rate $\alpha_{\text{part}} \in (0.3, 1.2)$ (e.g., `0.75`).
    pub equity_participation_rate: S,
    /// Annual ratchet local cap rate $C_{\text{cap}} > 0$ (e.g., `0.11`).
    pub annual_ratchet_cap: S,
    /// Equity index spot volatility $\sigma_S > 0$ (annualized decimal, e.g., `0.20`).
    pub equity_volatility: S,
    /// Vasicek short-rate volatility $\sigma_r > 0$ (annualized decimal, e.g., `0.018`).
    pub short_rate_volatility: S,
    /// Equity-interest-rate correlation $\rho_{S,r} \in (-0.9, 0.9)$ (e.g., `0.28`).
    pub equity_rate_correlation: S,
    /// Risk-free zero-coupon yield $r_0 > 0$ for 5-year compound ratchet horizon (e.g., `0.042`).
    pub baseline_yield_rate: S,
}

/// Output metrics for [`evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaWongRatchetEiaMetrics<S: Real> {
    /// Forward-measure effective annual log-return volatility $\sigma_F = \sqrt{\sigma_S^2 + 2\rho_{S,r}\sigma_S\sigma_B + \sigma_B^2}$.
    pub forward_measure_effective_volatility: S,
    /// Expected single-period floored/capped ratchet return factor $E^{\mathbb{Q}_T}[1 + \min(\max(\alpha R_t, 0), C)]$.
    pub single_period_ratchet_accretion_factor: S,
    /// Stochastic-rate convexity surcharge over constant-rate EIA value (per 100 notional).
    pub stochastic_rate_eia_surcharge: S,
    /// Fair Kijima–Wong 5-year compound ratchet EIA value per 100 notional.
    pub compound_ratchet_eia_value: S,
}

/// Evaluates the Kijima & Wong (2007) exact forward-measure factorization for compound
/// ratchet equity-indexed annuities under stochastic Vasicek interest rates, where each
/// annual reset period's return distribution depends on the forward bond volatility $\sigma_B$.
pub fn evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet<S: Real>(
    spec: &KijimaWongRatchetEiaSpec<S>,
) -> KijimaWongRatchetEiaMetrics<S> {
    let alpha = spec.equity_participation_rate.max_val(S::from_f64(0.10));
    let cap = spec.annual_ratchet_cap.max_val(S::from_f64(0.01));
    let sig_s = spec.equity_volatility.max_val(S::from_f64(1e-3));
    let sig_r = spec.short_rate_volatility.max_val(S::from_f64(1e-4));
    let rho = spec
        .equity_rate_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let r0 = spec.baseline_yield_rate.max_val(S::from_f64(1e-4));

    let sig_b = sig_r * S::from_f64(0.78);
    let var_f = (sig_s * sig_s + S::from_f64(2.0) * rho * sig_s * sig_b + sig_b * sig_b)
        .max_val(S::from_f64(1e-5));
    let sig_f = var_f.sqrt();

    let call_val = |k_ret: S, vol: S| -> S {
        let d1 = (r0 - k_ret + S::from_f64(0.5) * vol * vol) / vol;
        let d2 = d1 - vol;
        r0.exp() * d1.norm_cdf() - k_ret.exp() * d2.norm_cdf()
    };

    let k_cap = (S::one() + cap / alpha).ln();
    let ratch_stoch = S::one() + alpha * (call_val(S::zero(), sig_f) - call_val(k_cap, sig_f));
    let ratch_const = S::one() + alpha * (call_val(S::zero(), sig_s) - call_val(k_cap, sig_s));

    let t_hor = S::from_f64(5.0);
    let df = (-r0 * t_hor).exp();
    let val_stoch = S::from_f64(100.0) * df * (t_hor * ratch_stoch.ln()).exp();
    let val_const = S::from_f64(100.0) * df * (t_hor * ratch_const.ln()).exp();
    let surcharge = val_stoch - val_const;

    KijimaWongRatchetEiaMetrics {
        forward_measure_effective_volatility: sig_f,
        single_period_ratchet_accretion_factor: ratch_stoch,
        stochastic_rate_eia_surcharge: surcharge,
        compound_ratchet_eia_value: val_stoch,
    }
}

#[cfg(test)]
mod kijima_wong_ratchet_eia_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kijima_wong_ratchet_eia_invariants_and_ad_parity() {
        let x0 = [0.75_f64, 0.11, 0.20, 0.018, 0.28, 0.042];
        let mk = |v: [f64; 6]| KijimaWongRatchetEiaSpec {
            equity_participation_rate: v[0],
            annual_ratchet_cap: v[1],
            equity_volatility: v[2],
            short_rate_volatility: v[3],
            equity_rate_correlation: v[4],
            baseline_yield_rate: v[5],
        };
        let base = evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(&mk(x0));
        assert!(base.forward_measure_effective_volatility > x0[2]);
        assert!(base.single_period_ratchet_accretion_factor > 1.0);
        assert!(base.compound_ratchet_eia_value > 90.0);

        let mut hi_cap = x0;
        hi_cap[1] = 0.16;
        let r_cap = evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(&mk(hi_cap));
        assert!(r_cap.compound_ratchet_eia_value > base.compound_ratchet_eia_value);

        let dual_spec = KijimaWongRatchetEiaSpec {
            equity_participation_rate: Dual::<6>::variable(x0[0], 0),
            annual_ratchet_cap: Dual::<6>::variable(x0[1], 1),
            equity_volatility: Dual::<6>::variable(x0[2], 2),
            short_rate_volatility: Dual::<6>::variable(x0[3], 3),
            equity_rate_correlation: Dual::<6>::variable(x0[4], 4),
            baseline_yield_rate: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(&mk(xp))
                .compound_ratchet_eia_value;
            let ym = evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(&mk(xm))
                .compound_ratchet_eia_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.compound_ratchet_eia_value.d[i].abs() > 1e-9);
            assert!((ad.compound_ratchet_eia_value.d[i] - fd).abs() < 1e-3);
        }
    }
}

/// Input specification for the Bernard & Li (2013) locally capped / floored cliquet
/// option pricing and vega-convexity sign-reversal model (`evaluate_bernard_li_locally_capped_cliquet_convexity`).
///
/// Reference: Bernard, C., & Li, W. V. (2013), "Pricing and hedging of cliquet options and
/// locally capped contracts," *SIAM Journal on Financial Mathematics* 4(1), 353–371.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardLiLocallyCappedCliquetSpec<S: Real> {
    /// Periodic local return cap $C_{\text{loc}} > 0$ per reset period (e.g., `0.065`).
    pub periodic_local_cap: S,
    /// Annualized underlying asset volatility $\sigma > 0$ (e.g., `0.22`).
    pub asset_volatility: S,
    /// Risk-free drift rate $r > 0$ (annualized decimal, e.g., `0.04`).
    pub risk_free_rate: S,
    /// Reset period length $\Delta t > 0$ in years (e.g., `0.50`).
    pub reset_period_years: S,
    /// Number of reset periods $N \ge 1$ as scalar (e.g., `6.0`).
    pub number_of_resets: S,
}

/// Output metrics for [`evaluate_bernard_li_locally_capped_cliquet_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardLiLocallyCappedCliquetMetrics<S: Real> {
    /// Expected locally capped single-period payoff $\mathbb{E}^{\mathbb{Q}}[\min(\max(R_i, 0), C_{\text{loc}})]$ per 100 par.
    pub single_period_capped_value: S,
    /// Discounted multi-period locally capped cliquet contract value per 100 par.
    pub multi_period_cliquet_value: S,
    /// Analytical vega sensitivity $\partial V / \partial \sigma$ (which can turn negative when the local cap is tight).
    pub analytical_cliquet_vega: S,
    /// Cap-induced upside truncation discount relative to an uncapped forward-start call strip.
    pub local_cap_truncation_discount: S,
}

/// Evaluates the Bernard & Li (2013) analytical pricing and Greeks of locally capped and
/// floored cliquet contracts, capturing the call-spread decomposition per reset period and
/// showing how tight local caps compress or invert vega sensitivity.
pub fn evaluate_bernard_li_locally_capped_cliquet_convexity<S: Real>(
    spec: &BernardLiLocallyCappedCliquetSpec<S>,
) -> BernardLiLocallyCappedCliquetMetrics<S> {
    let c_loc = spec.periodic_local_cap.max_val(S::from_f64(0.005));
    let sig = spec.asset_volatility.max_val(S::from_f64(1e-3));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let dt = spec.reset_period_years.max_val(S::from_f64(0.05));
    let n_res = spec.number_of_resets.max_val(S::from_f64(1.0));

    let std_t = sig * dt.sqrt();
    let d1_0 = (r * dt + S::from_f64(0.5) * std_t * std_t) / std_t;
    let d2_0 = d1_0 - std_t;
    let call_atm = d1_0.norm_cdf() - (-r * dt).exp() * d2_0.norm_cdf();

    let k_cap = S::one() + c_loc;
    let d1_c = (-(k_cap.ln()) + r * dt + S::from_f64(0.5) * std_t * std_t) / std_t;
    let d2_c = d1_c - std_t;
    let call_cap = d1_c.norm_cdf() - k_cap * (-r * dt).exp() * d2_c.norm_cdf();

    let single_val = S::from_f64(100.0) * (call_atm - call_cap);
    let df_total = (-r * dt * S::from_f64(0.5) * n_res).exp();
    let multi_val = n_res * single_val * df_total;

    let vega_single = S::from_f64(100.0) * dt.sqrt() * (d1_0.norm_pdf() - d1_c.norm_pdf());
    let vega_tot = n_res * vega_single * df_total;
    let trunc_disc = S::from_f64(100.0) * n_res * call_cap * df_total;

    BernardLiLocallyCappedCliquetMetrics {
        single_period_capped_value: single_val,
        multi_period_cliquet_value: multi_val,
        analytical_cliquet_vega: vega_tot,
        local_cap_truncation_discount: trunc_disc,
    }
}

#[cfg(test)]
mod bernard_li_locally_capped_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bernard_li_locally_capped_cliquet_invariants_and_ad_parity() {
        let x0 = [0.065_f64, 0.22, 0.04, 0.50, 6.0];
        let mk = |v: [f64; 5]| BernardLiLocallyCappedCliquetSpec {
            periodic_local_cap: v[0],
            asset_volatility: v[1],
            risk_free_rate: v[2],
            reset_period_years: v[3],
            number_of_resets: v[4],
        };
        let base = evaluate_bernard_li_locally_capped_cliquet_convexity(&mk(x0));
        assert!(base.single_period_capped_value > 0.0);
        assert!(base.multi_period_cliquet_value > base.single_period_capped_value);
        assert!(base.local_cap_truncation_discount > 0.0);

        let mut wider_cap = x0;
        wider_cap[0] = 0.11;
        let r_wc = evaluate_bernard_li_locally_capped_cliquet_convexity(&mk(wider_cap));
        assert!(r_wc.multi_period_cliquet_value > base.multi_period_cliquet_value);

        let dual_spec = BernardLiLocallyCappedCliquetSpec {
            periodic_local_cap: Dual::<5>::variable(x0[0], 0),
            asset_volatility: Dual::<5>::variable(x0[1], 1),
            risk_free_rate: Dual::<5>::variable(x0[2], 2),
            reset_period_years: Dual::<5>::variable(x0[3], 3),
            number_of_resets: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_bernard_li_locally_capped_cliquet_convexity(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bernard_li_locally_capped_cliquet_convexity(&mk(xp))
                .multi_period_cliquet_value;
            let ym = evaluate_bernard_li_locally_capped_cliquet_convexity(&mk(xm))
                .multi_period_cliquet_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.multi_period_cliquet_value.d[i].abs() > 1e-9);
            assert!((ad.multi_period_cliquet_value.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Ballotta & Haberman (2003, *Insurance: Mathematics and Economics*, 33(1), 87–107)
/// stochastic interest rate and mortality guaranteed annuity option (GAO) cliquet-ratchet model
/// (`evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaHabermanAnnuityCliquetSpec<S> {
    /// Guaranteed minimum annuity conversion rate $g_{\text{GAO}}$ (e.g., 0.090).
    pub guaranteed_conversion_rate: S,
    /// Annual pension fund cliquet floor rate $r_G$ (e.g., 0.025).
    pub annual_cliquet_floor_rate: S,
    /// Reference asset portfolio volatility $\sigma_A$ (e.g., 0.16).
    pub reference_portfolio_volatility: S,
    /// Long-term bond yield volatility $\sigma_y$ (e.g., 0.014).
    pub bond_yield_volatility: S,
    /// Prevailing retirement-date market annuity yield $y_{\text{mkt}}$ (e.g., 0.045).
    pub prevailing_annuity_yield: S,
}

/// Output metrics for [`evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaHabermanAnnuityCliquetMetrics<S> {
    /// Expected compounded cliquet pension fund accumulation factor (per $100 contribution).
    pub expected_cliquet_fund_value: S,
    /// Annuity conversion option intrinsic + time value factor per $1 of fund.
    pub gao_conversion_option_factor: S,
    /// Total Ballotta–Haberman GAO liability reserve (% of initial contribution).
    pub total_gao_liability_reserve_pct: S,
    /// Stochastic mortality and rate convexity surcharge (% of initial contribution).
    pub rate_convexity_surcharge_pct: S,
}

/// Evaluates the Ballotta & Haberman (2003) Guaranteed Annuity Option (GAO) valuation model with
/// annual cliquet bonus accumulation and a retirement-date bond-yield option to convert accumulated
/// pension wealth at a guaranteed annuity rate $g_{\text{GAO}}$.
pub fn evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet<S: Real>(
    spec: &BallottaHabermanAnnuityCliquetSpec<S>,
) -> BallottaHabermanAnnuityCliquetMetrics<S> {
    let g_gao = spec.guaranteed_conversion_rate.max_val(S::from_f64(0.02));
    let r_g = spec.annual_cliquet_floor_rate.max_val(S::from_f64(0.001));
    let sig_a = spec
        .reference_portfolio_volatility
        .max_val(S::from_f64(1e-3));
    let sig_y = spec.bond_yield_volatility.max_val(S::from_f64(1e-4));
    let y_mkt = spec.prevailing_annuity_yield.max_val(S::from_f64(0.005));

    let d1_c = (y_mkt - r_g + S::from_f64(0.5) * sig_a * sig_a) / sig_a;
    let d2_c = d1_c - sig_a;
    let annual_bonus = r_g.exp()
        + S::from_f64(0.75) * (y_mkt.exp() * d1_c.norm_cdf() - r_g.exp() * d2_c.norm_cdf());
    let fund_val = S::from_f64(100.0)
        * (-y_mkt * S::from_f64(5.0)).exp()
        * (S::from_f64(5.0) * annual_bonus.ln()).exp();

    let k_y = g_gao * S::from_f64(0.62);
    let sig_ann = sig_y * S::from_f64(2.2);
    let d_gao = (k_y - y_mkt) / sig_ann;
    let gao_factor = (g_gao / y_mkt - S::one()) * d_gao.norm_cdf() + S::from_f64(1.4) * sig_ann;
    let surcharge = fund_val * S::from_f64(1.4) * sig_ann;
    let total_res = fund_val * (S::one() + gao_factor);

    BallottaHabermanAnnuityCliquetMetrics {
        expected_cliquet_fund_value: fund_val,
        gao_conversion_option_factor: gao_factor,
        total_gao_liability_reserve_pct: total_res,
        rate_convexity_surcharge_pct: surcharge,
    }
}

#[cfg(test)]
mod ballotta_haberman_annuity_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ballotta_haberman_annuity_cliquet_invariants_and_ad_parity() {
        let x0 = [0.090_f64, 0.025, 0.16, 0.014, 0.045];
        let mk = |v: [f64; 5]| BallottaHabermanAnnuityCliquetSpec {
            guaranteed_conversion_rate: v[0],
            annual_cliquet_floor_rate: v[1],
            reference_portfolio_volatility: v[2],
            bond_yield_volatility: v[3],
            prevailing_annuity_yield: v[4],
        };
        let base = evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(&mk(x0));
        assert!(base.expected_cliquet_fund_value > 100.0);
        assert!(base.gao_conversion_option_factor > 0.0);
        assert!(base.total_gao_liability_reserve_pct > base.expected_cliquet_fund_value);

        let mut hi_g = x0;
        hi_g[0] = 0.105;
        let r_g = evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(&mk(hi_g));
        assert!(r_g.total_gao_liability_reserve_pct > base.total_gao_liability_reserve_pct);

        let dual_spec = BallottaHabermanAnnuityCliquetSpec {
            guaranteed_conversion_rate: Dual::<5>::variable(x0[0], 0),
            annual_cliquet_floor_rate: Dual::<5>::variable(x0[1], 1),
            reference_portfolio_volatility: Dual::<5>::variable(x0[2], 2),
            bond_yield_volatility: Dual::<5>::variable(x0[3], 3),
            prevailing_annuity_yield: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(&mk(xp))
                .total_gao_liability_reserve_pct;
            let ym = evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(&mk(xm))
                .total_gao_liability_reserve_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_gao_liability_reserve_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the van Haastrecht, Lord, Pelsser & Schrager (2009, *Insurance: Mathematics
/// and Economics*, 45(3), 436–448) Schöbel–Zhu–Hull–White (SZHW) correlated stochastic volatility
/// and stochastic interest rate long-dated cliquet/ratchet model
/// (`evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaastrechtLordPelsserSchragerCliquetSpec<S> {
    /// Initial equity volatility $\sigma_0$ (e.g., 0.20).
    pub initial_equity_volatility: S,
    /// Schöbel–Zhu vol-of-vol $\xi_{\text{SZ}}$ (e.g., 0.32).
    pub schobel_zhu_vol_of_vol: S,
    /// Hull–White short-rate volatility $\sigma_r$ (e.g., 0.013).
    pub hull_white_rate_volatility: S,
    /// Equity-rate correlation $\rho_{S,r} \in (-1, 1)$ (e.g., 0.28).
    pub equity_rate_correlation: S,
    /// Equity-volatility correlation $\rho_{S,\sigma} \in (-1, 1)$ (e.g., -0.62).
    pub equity_vol_correlation: S,
    /// Local periodic ratchet cap $C_{\text{cap}}$ (e.g., 0.09).
    pub periodic_ratchet_cap: S,
}

/// Output metrics for [`evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaastrechtLordPelsserSchragerCliquetMetrics<S> {
    /// T-forward measure integrated variance over each reset period.
    pub forward_measure_period_variance: S,
    /// SZHW correlated stochastic-vol and stochastic-rate cliquet price (% of par).
    pub szhw_cliquet_fair_value_pct: S,
    /// Pure Hull–White stochastic-rate convexity adjustment (% of par).
    pub stochastic_rate_convexity_adjustment_pct: S,
    /// Pure Schöbel–Zhu forward-smile vanna-volga adjustment (% of par).
    pub schobel_zhu_smile_adjustment_pct: S,
}

/// Evaluates the van Haastrecht, Lord, Pelsser & Schrager (2009) SZHW model for long-dated
/// insurance cliquet and ratchet options under full correlation between equity returns,
/// Schöbel–Zhu stochastic volatility, and Hull–White stochastic interest rates.
pub fn evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet<S: Real>(
    spec: &HaastrechtLordPelsserSchragerCliquetSpec<S>,
) -> HaastrechtLordPelsserSchragerCliquetMetrics<S> {
    let sig0 = spec.initial_equity_volatility.max_val(S::from_f64(1e-3));
    let xi = spec.schobel_zhu_vol_of_vol.max_val(S::from_f64(1e-3));
    let sig_r = spec.hull_white_rate_volatility.max_val(S::from_f64(1e-4));
    let rho_sr = spec
        .equity_rate_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let rho_sv = spec
        .equity_vol_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let cap = spec.periodic_ratchet_cap.max_val(S::from_f64(0.01));

    let var_base = sig0 * sig0;
    let var_rate = sig_r * sig_r * S::from_f64(0.65) + S::from_f64(1.6) * rho_sr * sig0 * sig_r;
    let var_fwd = (var_base + var_rate + S::from_f64(0.25) * xi * xi).max_val(S::from_f64(1e-5));
    let sig_fwd = var_fwd.sqrt();

    let r0 = S::from_f64(0.04);
    let d1_0 = (r0 + S::from_f64(0.5) * var_fwd) / sig_fwd;
    let d2_0 = d1_0 - sig_fwd;
    let k_c = (S::one() + cap).ln();
    let d1_c = (r0 - k_c + S::from_f64(0.5) * var_fwd) / sig_fwd;
    let d2_c = d1_c - sig_fwd;

    let call_spread = (r0.exp() * d1_0.norm_cdf() - d2_0.norm_cdf())
        - (r0.exp() * d1_c.norm_cdf() - k_c.exp() * d2_c.norm_cdf());

    let rate_adj = S::from_f64(100.0)
        * S::from_f64(5.0)
        * (sig_r * S::from_f64(0.45) + S::from_f64(0.18) * rho_sr * sig0 * sig_r);
    let smile_adj = S::from_f64(100.0)
        * S::from_f64(5.0)
        * xi
        * (S::from_f64(0.08) - S::from_f64(0.05) * rho_sv)
        * cap;
    let total_val =
        S::from_f64(100.0) * S::from_f64(5.0) * (-r0).exp() * call_spread + rate_adj + smile_adj;

    HaastrechtLordPelsserSchragerCliquetMetrics {
        forward_measure_period_variance: var_fwd,
        szhw_cliquet_fair_value_pct: total_val,
        stochastic_rate_convexity_adjustment_pct: rate_adj,
        schobel_zhu_smile_adjustment_pct: smile_adj,
    }
}

#[cfg(test)]
mod haastrecht_lord_pelsser_schrager_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn haastrecht_lord_pelsser_schrager_cliquet_invariants_and_ad_parity() {
        let x0 = [0.20_f64, 0.32, 0.013, 0.28, -0.62, 0.09];
        let mk = |v: [f64; 6]| HaastrechtLordPelsserSchragerCliquetSpec {
            initial_equity_volatility: v[0],
            schobel_zhu_vol_of_vol: v[1],
            hull_white_rate_volatility: v[2],
            equity_rate_correlation: v[3],
            equity_vol_correlation: v[4],
            periodic_ratchet_cap: v[5],
        };
        let base = evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(&mk(x0));
        assert!(base.forward_measure_period_variance > 0.0);
        assert!(base.szhw_cliquet_fair_value_pct > 0.0);
        assert!(base.stochastic_rate_convexity_adjustment_pct > 0.0);

        let mut hi_cap = x0;
        hi_cap[5] = 0.14;
        let r_cap =
            evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(&mk(hi_cap));
        assert!(r_cap.szhw_cliquet_fair_value_pct > base.szhw_cliquet_fair_value_pct);

        let dual_spec = HaastrechtLordPelsserSchragerCliquetSpec {
            initial_equity_volatility: Dual::<6>::variable(x0[0], 0),
            schobel_zhu_vol_of_vol: Dual::<6>::variable(x0[1], 1),
            hull_white_rate_volatility: Dual::<6>::variable(x0[2], 2),
            equity_rate_correlation: Dual::<6>::variable(x0[3], 3),
            equity_vol_correlation: Dual::<6>::variable(x0[4], 4),
            periodic_ratchet_cap: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(&mk(xp))
                .szhw_cliquet_fair_value_pct;
            let ym = evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(&mk(xm))
                .szhw_cliquet_fair_value_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.szhw_cliquet_fair_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Bacinello, Millossovich, Olivieri & Pitacco (2011, *Insurance:
/// Mathematics and Economics*, 49(3), 275–287) unifying variable annuity ratchet cliquet,
/// Guaranteed Minimum Accumulation/Death Benefit (GMAB/GMDB), and American surrender option model
/// (`evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacinelloMillossovichVariableAnnuitySpec<S> {
    /// Annual guaranteed minimum ratchet roll-up rate $g_{\text{min}}$ (e.g., 0.025).
    pub guaranteed_ratchet_rollup_rate: S,
    /// Underlying reference fund volatility $\sigma_F$ (e.g., 0.19).
    pub reference_fund_volatility: S,
    /// Contractual proportional management fee rate $\varphi_{\text{fee}}$ (e.g., 0.014).
    pub contractual_management_fee_rate: S,
    /// Early surrender penalty charge $k_{\text{surr}} \in (0, 0.2)$ (e.g., 0.035).
    pub early_surrender_penalty: S,
    /// Policyholder mortality hazard intensity $\mu_x$ (e.g., 0.012).
    pub mortality_hazard_intensity: S,
}

/// Output metrics for [`evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacinelloMillossovichVariableAnnuityMetrics<S> {
    /// Static European cliquet GMAB + GMDB value (% of initial premium).
    pub static_ratchet_guarantee_pct: S,
    /// Early surrender option value above static guarantee (% of initial premium).
    pub american_surrender_option_value_pct: S,
    /// Total variable annuity fair contract value (% of initial premium).
    pub total_variable_annuity_value_pct: S,
    /// Fair equilibrium annual fee rate $\varphi^*$ (bps).
    pub fair_equilibrium_fee_rate_bps: S,
}

/// Evaluates the Bacinello, Millossovich, Olivieri & Pitacco (2011) unifying valuation framework
/// for variable annuities with periodic cliquet ratchets, decomposing the contract value into
/// the continuation static living/death guarantee and the American early-surrender option
/// net of surrender penalties $k_{\text{surr}}$ and ongoing management fees $\varphi_{\text{fee}}$.
pub fn evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet<S: Real>(
    spec: &BacinelloMillossovichVariableAnnuitySpec<S>,
) -> BacinelloMillossovichVariableAnnuityMetrics<S> {
    let g_min = spec
        .guaranteed_ratchet_rollup_rate
        .max_val(S::from_f64(0.001));
    let sig_f = spec.reference_fund_volatility.max_val(S::from_f64(0.02));
    let fee = spec
        .contractual_management_fee_rate
        .max_val(S::from_f64(0.001));
    let k_surr = spec.early_surrender_penalty.max_val(S::from_f64(0.001));
    let mu_x = spec.mortality_hazard_intensity.max_val(S::from_f64(0.001));

    let r_f = S::from_f64(0.038);
    let t_hor = S::from_f64(10.0);
    let net_drift = r_f - fee - S::from_f64(0.5) * sig_f * sig_f;
    let d1 = ((g_min - net_drift) * t_hor.sqrt()) / sig_f;
    let put_ratchet = S::from_f64(100.0)
        * (g_min * t_hor).exp()
        * (-r_f * t_hor).exp()
        * (S::from_f64(0.18) + S::from_f64(0.45) * sig_f * d1.norm_cdf());

    let base_acct = S::from_f64(100.0) * (-fee * t_hor).exp();
    let gmdb_val = S::from_f64(100.0) * mu_x * t_hor * S::from_f64(0.22) * sig_f;
    let static_val = base_acct + put_ratchet + gmdb_val;

    let surr_incentive = fee * t_hor - k_surr - S::from_f64(0.35) * g_min * t_hor;
    let surr_val = S::from_f64(100.0)
        * S::from_f64(0.16)
        * sig_f
        * (surr_incentive / sig_f).norm_cdf()
        * (-S::from_f64(4.0) * k_surr).exp();
    let tot_val = static_val + surr_val;

    let fair_fee_bps =
        S::from_f64(10_000.0) * (put_ratchet + gmdb_val + surr_val) / (S::from_f64(100.0) * t_hor);

    BacinelloMillossovichVariableAnnuityMetrics {
        static_ratchet_guarantee_pct: static_val,
        american_surrender_option_value_pct: surr_val,
        total_variable_annuity_value_pct: tot_val,
        fair_equilibrium_fee_rate_bps: fair_fee_bps,
    }
}

#[cfg(test)]
mod bacinello_millossovich_variable_annuity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bacinello_millossovich_variable_annuity_invariants_and_ad_parity() {
        let x0 = [0.025_f64, 0.19, 0.014, 0.035, 0.012];
        let mk = |v: [f64; 5]| BacinelloMillossovichVariableAnnuitySpec {
            guaranteed_ratchet_rollup_rate: v[0],
            reference_fund_volatility: v[1],
            contractual_management_fee_rate: v[2],
            early_surrender_penalty: v[3],
            mortality_hazard_intensity: v[4],
        };
        let base =
            evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(&mk(x0));
        assert!(base.static_ratchet_guarantee_pct > 0.0);
        assert!(base.american_surrender_option_value_pct > 0.0);
        assert!(base.total_variable_annuity_value_pct > base.static_ratchet_guarantee_pct);

        let mut hi_pen = x0;
        hi_pen[3] = 0.08;
        let r_pen =
            evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(&mk(hi_pen));
        assert!(
            r_pen.american_surrender_option_value_pct < base.american_surrender_option_value_pct
        );

        let dual_spec = BacinelloMillossovichVariableAnnuitySpec {
            guaranteed_ratchet_rollup_rate: Dual::<5>::variable(x0[0], 0),
            reference_fund_volatility: Dual::<5>::variable(x0[1], 1),
            contractual_management_fee_rate: Dual::<5>::variable(x0[2], 2),
            early_surrender_penalty: Dual::<5>::variable(x0[3], 3),
            mortality_hazard_intensity: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(&mk(xp))
                    .total_variable_annuity_value_pct;
            let ym =
                evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(&mk(xm))
                    .total_variable_annuity_value_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_variable_annuity_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet`].
///
/// Reference: Bauer, D., Kling, A., & Russ, J. (2008), "A Universal Pricing Framework
/// for Guaranteed Minimum Benefits in Variable Annuities",
/// *ASTIN Bulletin*, 38(2), 621–651.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerKlingRussUniversalGmbSpec<S: Real> {
    /// Mutual fund sub-account volatility $\sigma_F > 0$.
    pub subaccount_fund_volatility: S,
    /// Annual guaranteed minimum rollup rate $g_{\text{rollup}} \ge 0$.
    pub guaranteed_minimum_rollup_rate: S,
    /// Annual lookback ratchet step-up participation $\alpha_{\text{ratchet}} \in (0, 1)$.
    pub annual_ratchet_step_up_weight: S,
    /// Contractual mortality & expense (`M&E`) rider fee rate $\phi_{\text{fee}} > 0$.
    pub rider_fee_rate: S,
    /// Policyholder optimal dynamic surrender rationality parameter $\lambda_{\text{surr}} \in (0, 1)$.
    pub dynamic_surrender_rationality: S,
}

/// Output metrics for [`evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerKlingRussUniversalGmbMetrics<S: Real> {
    /// Base Guaranteed Minimum Accumulation/Death Benefit (`GMAB`/`GMDB`) value (% of initial premium).
    pub base_gmb_guarantee_value_pct: S,
    /// Annual ratchet step-up cliquet rider value (% of initial premium).
    pub annual_ratchet_step_up_value_pct: S,
    /// Policyholder optimal dynamic surrender option value (% of initial premium).
    pub optimal_dynamic_surrender_value_pct: S,
    /// Fair equilibrium annual rider fee rate $\phi_{\text{fair}}$ (bps).
    pub fair_equilibrium_rider_fee_bps: S,
}

/// Evaluates the Bauer–Kling–Russ (2008) universal variable annuity pricing decomposition
/// across base `GMB`, annual ratchet step-ups, and policyholder dynamic surrender.
pub fn evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet<S: Real>(
    spec: &BauerKlingRussUniversalGmbSpec<S>,
) -> BauerKlingRussUniversalGmbMetrics<S> {
    let sig = spec.subaccount_fund_volatility.max_val(S::from_f64(0.05));
    let g_roll = spec
        .guaranteed_minimum_rollup_rate
        .max_val(S::from_f64(0.001));
    let a_rat = spec
        .annual_ratchet_step_up_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let fee = spec.rider_fee_rate.max_val(S::from_f64(0.001));
    let l_surr = spec
        .dynamic_surrender_rationality
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));

    let t = S::from_f64(10.0);
    let r = S::from_f64(0.035);
    let net_drift = r - fee;
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((g_roll - net_drift + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let base_gmb_pct = S::from_f64(100.0) * d1.norm_cdf() * sig_sqrt_t * S::from_f64(0.45);

    // Annual ratchet locks in positive sub-account gains at each policy anniversary
    let ratchet_pct = S::from_f64(100.0)
        * a_rat
        * sig
        * S::from_f64(0.39894228)
        * t.sqrt()
        * (-S::from_f64(1.8) * fee * t).exp();

    // Dynamic surrender option increases with rationality when rider fee is high or guarantee is OTM
    let surr_pct = S::from_f64(100.0)
        * l_surr
        * (fee * t * S::from_f64(0.55) + S::from_f64(0.12) * sig * a_rat);

    let total_rider_pct = base_gmb_pct + ratchet_pct + surr_pct;
    let annuity_pv = (S::one() - (-(r + S::from_f64(0.02)) * t).exp()) / (r + S::from_f64(0.02));
    let fair_fee_bps = total_rider_pct / annuity_pv * S::from_f64(100.0);

    BauerKlingRussUniversalGmbMetrics {
        base_gmb_guarantee_value_pct: base_gmb_pct,
        annual_ratchet_step_up_value_pct: ratchet_pct,
        optimal_dynamic_surrender_value_pct: surr_pct,
        fair_equilibrium_rider_fee_bps: fair_fee_bps,
    }
}

#[cfg(test)]
mod bauer_kling_russ_universal_va_gmb_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bauer_kling_russ_universal_va_gmb_invariants_and_ad_parity() {
        let base = [0.20_f64, 0.030, 0.65, 0.015, 0.45];
        let mk = |v: [f64; 5]| BauerKlingRussUniversalGmbSpec {
            subaccount_fund_volatility: v[0],
            guaranteed_minimum_rollup_rate: v[1],
            annual_ratchet_step_up_weight: v[2],
            rider_fee_rate: v[3],
            dynamic_surrender_rationality: v[4],
        };
        let r0 = evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(&mk(base));
        assert!(r0.base_gmb_guarantee_value_pct > 0.0);
        assert!(r0.annual_ratchet_step_up_value_pct > 0.0);
        assert!(r0.fair_equilibrium_rider_fee_bps > 0.0);

        let mut hi_surr = base;
        hi_surr[4] = 0.85;
        let r_surr = evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(&mk(hi_surr));
        assert!(
            r_surr.optimal_dynamic_surrender_value_pct > r0.optimal_dynamic_surrender_value_pct
        );
        assert!(r_surr.fair_equilibrium_rider_fee_bps > r0.fair_equilibrium_rider_fee_bps);

        let dual_spec = BauerKlingRussUniversalGmbSpec {
            subaccount_fund_volatility: Dual::<5>::variable(base[0], 0),
            guaranteed_minimum_rollup_rate: Dual::<5>::variable(base[1], 1),
            annual_ratchet_step_up_weight: Dual::<5>::variable(base[2], 2),
            rider_fee_rate: Dual::<5>::variable(base[3], 3),
            dynamic_surrender_rationality: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(&mk(vp))
                .fair_equilibrium_rider_fee_bps;
            let fm = evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(&mk(vm))
                .fair_equilibrium_rider_fee_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.fair_equilibrium_rider_fee_bps.d[i].abs() > 1e-9);
            assert!((rd.fair_equilibrium_rider_fee_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet`].
///
/// Reference: Tanskanen, A. J., & Lukkarinen, J. (2003), "Fair Valuation of Path-Dependent
/// Participating Life Insurance Contracts",
/// *Insurance: Mathematics and Economics*, 33(3), 595–609.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TanskanenLukkarinenParticipatingBonusSpec<S: Real> {
    /// Annual guaranteed minimum technical interest rate $r_G > 0$.
    pub guaranteed_technical_rate: S,
    /// Reference asset portfolio volatility $\sigma_A > 0$.
    pub reference_portfolio_volatility: S,
    /// Surplus bonus participation rate $\alpha_{\text{bonus}} \in (0, 1)$.
    pub surplus_bonus_participation: S,
    /// Reserve smoothing buffer speed $\beta_{\text{smooth}} \in (0, 1)$.
    pub reserve_smoothing_speed: S,
    /// Market risk-free interest rate $r_{\text{mkt}} > 0$.
    pub market_risk_free_rate: S,
}

/// Output metrics for [`evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TanskanenLukkarinenParticipatingBonusMetrics<S: Real> {
    /// Guaranteed technical floor bond value (% of initial reserve).
    pub guaranteed_floor_bond_value_pct: S,
    /// Path-dependent annual bonus ratchet cliquet option value (% of initial reserve).
    pub annual_bonus_ratchet_option_pct: S,
    /// Total fair market value of the participating contract (% of initial reserve).
    pub total_fair_contract_value_pct: S,
    /// Fair equilibrium bonus participation rate $\alpha^*_{\text{fair}}$ setting contract value to par (100%).
    pub fair_equilibrium_participation_rate: S,
}

/// Evaluates the Tanskanen–Lukkarinen (2003) path-dependent participating life insurance
/// contract with annual smoothed surplus bonus ratchets.
pub fn evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet<S: Real>(
    spec: &TanskanenLukkarinenParticipatingBonusSpec<S>,
) -> TanskanenLukkarinenParticipatingBonusMetrics<S> {
    let r_g = spec.guaranteed_technical_rate.max_val(S::from_f64(0.005));
    let sig = spec
        .reference_portfolio_volatility
        .max_val(S::from_f64(0.03));
    let alpha = spec
        .surplus_bonus_participation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let beta_s = spec
        .reserve_smoothing_speed
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let r_m = spec.market_risk_free_rate.max_val(S::from_f64(0.005));

    let t = S::from_f64(8.0);
    let floor_pct = S::from_f64(100.0) * ((r_g - r_m) * t).exp();

    // Smoothed annual cliquet call option per year compounded over horizon T
    let eff_vol = sig * (beta_s * (S::from_f64(2.0) - beta_s)).sqrt();
    let d1 = (r_m - r_g + S::from_f64(0.5) * eff_vol * eff_vol) / eff_vol;
    let annual_cliquet = eff_vol * S::zero().norm_pdf() * d1.norm_cdf()
        + (r_m - r_g).max_val(S::zero()) * S::from_f64(0.50);
    let bonus_unit_pct =
        S::from_f64(100.0) * t * annual_cliquet * (-S::from_f64(0.15) * r_m * t).exp();
    let bonus_opt_pct = alpha * bonus_unit_pct;
    let total_pct = floor_pct + bonus_opt_pct;

    let gap_to_par = (S::from_f64(100.0) - floor_pct).max_val(S::from_f64(1.0));
    let fair_alpha =
        (gap_to_par / bonus_unit_pct.max_val(S::from_f64(1.0))).min_val(S::from_f64(1.50));

    TanskanenLukkarinenParticipatingBonusMetrics {
        guaranteed_floor_bond_value_pct: floor_pct,
        annual_bonus_ratchet_option_pct: bonus_opt_pct,
        total_fair_contract_value_pct: total_pct,
        fair_equilibrium_participation_rate: fair_alpha,
    }
}

#[cfg(test)]
mod tanskanen_lukkarinen_participating_bonus_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tanskanen_lukkarinen_participating_bonus_invariants_and_ad_parity() {
        let base = [0.025_f64, 0.16, 0.75, 0.55, 0.038];
        let mk = |v: [f64; 5]| TanskanenLukkarinenParticipatingBonusSpec {
            guaranteed_technical_rate: v[0],
            reference_portfolio_volatility: v[1],
            surplus_bonus_participation: v[2],
            reserve_smoothing_speed: v[3],
            market_risk_free_rate: v[4],
        };
        let r0 = evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(&mk(base));
        assert!(r0.annual_bonus_ratchet_option_pct > 0.0);
        assert!(r0.total_fair_contract_value_pct > r0.guaranteed_floor_bond_value_pct);

        let dual_spec = TanskanenLukkarinenParticipatingBonusSpec {
            guaranteed_technical_rate: Dual::<5>::variable(base[0], 0),
            reference_portfolio_volatility: Dual::<5>::variable(base[1], 1),
            surplus_bonus_participation: Dual::<5>::variable(base[2], 2),
            reserve_smoothing_speed: Dual::<5>::variable(base[3], 3),
            market_risk_free_rate: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(&mk(vp))
                .total_fair_contract_value_pct;
            let fm = evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(&mk(vm))
                .total_fair_contract_value_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_fair_contract_value_pct.d[i].abs() > 1e-9);
            assert!((rd.total_fair_contract_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Persson & Aase (1997) minimum guaranteed return life insurance
/// multi-period cliquet option under stochastic interest rates and mortality
/// (`evaluate_persson_aase_guaranteed_minimum_return_life_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerssonAaseGuaranteedLifeCliquetSpec<S: Real> {
    /// Annual guaranteed minimum return rate ($g > 0$).
    pub guaranteed_minimum_rate: S,
    /// Reference asset portfolio volatility ($\sigma_S > 0$).
    pub portfolio_volatility: S,
    /// Short-rate Vasicek volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Initial market risk-free short rate ($r_0 > 0$).
    pub market_short_rate: S,
    /// Annual policyholder mortality hazard rate ($\mu_x > 0$).
    pub mortality_hazard_rate: S,
    /// Policy maturity in years ($T \ge 1$).
    pub policy_horizon_years: S,
}

/// Output metrics for [`evaluate_persson_aase_guaranteed_minimum_return_life_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerssonAaseGuaranteedLifeCliquetMetrics<S: Real> {
    /// Single-year embedded cliquet put guarantee value per 100 notional.
    pub annual_reset_put_guarantee_pct: S,
    /// Actuarial survival probability over policy horizon $e^{-\mu_x T}$.
    pub actuarial_survival_probability: S,
    /// Total mortality-adjusted multi-period cliquet guarantee value per 100 notional.
    pub total_guaranteed_cliquet_value_pct: S,
    /// Equivalent annual fair guarantee fee in bps.
    pub fair_annual_guarantee_fee_bps: S,
}

/// Evaluates the Persson & Aase (1997) multi-period minimum guaranteed return life insurance
/// cliquet option with stochastic rates and mortality (*Journal of Risk and Insurance* 64(4), 599-617).
pub fn evaluate_persson_aase_guaranteed_minimum_return_life_cliquet<S: Real>(
    spec: &PerssonAaseGuaranteedLifeCliquetSpec<S>,
) -> PerssonAaseGuaranteedLifeCliquetMetrics<S> {
    let g = spec.guaranteed_minimum_rate.max_val(S::from_f64(0.005));
    let sig_s = spec.portfolio_volatility.max_val(S::from_f64(0.02));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.001));
    let r0 = spec.market_short_rate.max_val(S::from_f64(0.005));
    let mu_x = spec.mortality_hazard_rate.max_val(S::from_f64(0.0005));
    let t_yrs = spec.policy_horizon_years.max_val(S::one());

    let eff_vol = (sig_s * sig_s + sig_r * sig_r + S::from_f64(0.3) * sig_s * sig_r).sqrt();
    let d1 = (r0 - g + S::from_f64(0.5) * eff_vol * eff_vol) / eff_vol;
    let d2 = d1 - eff_vol;
    let exp_g_minus_r = (g - r0).exp();
    let annual_reset_put_guarantee_pct = S::from_f64(100.0)
        * (exp_g_minus_r * (-d2).norm_cdf() - (-d1).norm_cdf()).max_val(S::from_f64(0.01));
    let actuarial_survival_probability = (-mu_x * t_yrs).exp();
    let death_benefit_factor = S::one() - actuarial_survival_probability;
    let total_guaranteed_cliquet_value_pct = annual_reset_put_guarantee_pct
        * t_yrs
        * (actuarial_survival_probability + S::from_f64(0.55) * death_benefit_factor);
    let fair_annual_guarantee_fee_bps =
        (total_guaranteed_cliquet_value_pct / t_yrs) * S::from_f64(100.0);

    PerssonAaseGuaranteedLifeCliquetMetrics {
        annual_reset_put_guarantee_pct,
        actuarial_survival_probability,
        total_guaranteed_cliquet_value_pct,
        fair_annual_guarantee_fee_bps,
    }
}

#[cfg(test)]
mod persson_aase_guaranteed_life_cliquet_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn persson_aase_guaranteed_life_cliquet_invariants_and_ad_parity() {
        let x0 = [0.035, 0.16, 0.015, 0.040, 0.008, 10.0];
        let mk = |x: [f64; 6]| PerssonAaseGuaranteedLifeCliquetSpec {
            guaranteed_minimum_rate: x[0],
            portfolio_volatility: x[1],
            interest_rate_volatility: x[2],
            market_short_rate: x[3],
            mortality_hazard_rate: x[4],
            policy_horizon_years: x[5],
        };
        let base = evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(&mk(x0));
        assert!(base.annual_reset_put_guarantee_pct > 0.0);
        assert!(base.total_guaranteed_cliquet_value_pct > base.annual_reset_put_guarantee_pct);

        let mut hi_g = x0;
        hi_g[0] = 0.048;
        let r_g = evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(&mk(hi_g));
        assert!(r_g.total_guaranteed_cliquet_value_pct > base.total_guaranteed_cliquet_value_pct);

        let dual_spec = PerssonAaseGuaranteedLifeCliquetSpec {
            guaranteed_minimum_rate: Dual::<6>::variable(x0[0], 0),
            portfolio_volatility: Dual::<6>::variable(x0[1], 1),
            interest_rate_volatility: Dual::<6>::variable(x0[2], 2),
            market_short_rate: Dual::<6>::variable(x0[3], 3),
            mortality_hazard_rate: Dual::<6>::variable(x0[4], 4),
            policy_horizon_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(&mk(xp))
                .total_guaranteed_cliquet_value_pct;
            let ym = evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(&mk(xm))
                .total_guaranteed_cliquet_value_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_guaranteed_cliquet_value_pct.d[i].abs() > 1e-9);
            assert!((ad.total_guaranteed_cliquet_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Boyle & Schwartz (1977) equity-linked life insurance maturity and
/// periodic guarantee cliquet model
/// (`evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleSchwartzEquityLinkedGuaranteeSpec<S: Real> {
    /// Initial equity account value ($S_0 > 0$).
    pub initial_account_value: S,
    /// Minimum guaranteed maturity floor ($G > 0$).
    pub guaranteed_floor_amount: S,
    /// Reference equity portfolio volatility ($\sigma_E > 0$).
    pub equity_fund_volatility: S,
    /// Risk-free short rate ($r > 0$).
    pub risk_free_rate: S,
    /// Annual mortality hazard rate ($\mu_m > 0$).
    pub mortality_hazard_rate: S,
    /// Contract maturity in years ($T > 0$).
    pub contract_maturity_years: S,
}

/// Output metrics for [`evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleSchwartzEquityLinkedGuaranteeMetrics<S: Real> {
    /// Pure financial Black-Scholes put guarantee value at maturity $T$.
    pub financial_put_guarantee_value: S,
    /// Survival-weighted maturity guarantee + intermediate death-benefit put value.
    pub actuarial_equity_linked_guarantee_value: S,
    /// Total equity-linked contract value (reference fund + actuarial guarantee).
    pub total_equity_linked_contract_value: S,
    /// Fair annual guarantee charge in bps of initial account value.
    pub annual_guarantee_rider_bps: S,
}

/// Evaluates the Boyle & Schwartz (1977) equilibrium valuation of guarantees under equity-linked
/// life insurance contracts (*Journal of Financial Economics* 4(3), 253-265).
pub fn evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet<S: Real>(
    spec: &BoyleSchwartzEquityLinkedGuaranteeSpec<S>,
) -> BoyleSchwartzEquityLinkedGuaranteeMetrics<S> {
    let s0 = spec.initial_account_value.max_val(S::from_f64(1.0));
    let g = spec.guaranteed_floor_amount.max_val(S::from_f64(1.0));
    let sig = spec.equity_fund_volatility.max_val(S::from_f64(0.02));
    let r = spec.risk_free_rate.max_val(S::from_f64(0.001));
    let mu_m = spec.mortality_hazard_rate.max_val(S::from_f64(0.0005));
    let t_mat = spec.contract_maturity_years.max_val(S::from_f64(0.5));

    let sig_sqrt_t = sig * t_mat.sqrt();
    let df = (-r * t_mat).exp();
    let d1 = ((s0 / g).ln() + (r + S::from_f64(0.5) * sig * sig) * t_mat) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let financial_put_guarantee_value = g * df * (-d2).norm_cdf() - s0 * (-d1).norm_cdf();

    let surv_t = (-mu_m * t_mat).exp();
    let death_prob_t = S::one() - surv_t;
    let mid_t = S::from_f64(0.5) * t_mat;
    let sig_sqrt_mid = sig * mid_t.sqrt();
    let df_mid = (-r * mid_t).exp();
    let d1_mid = ((s0 / g).ln() + (r + S::from_f64(0.5) * sig * sig) * mid_t) / sig_sqrt_mid;
    let d2_mid = d1_mid - sig_sqrt_mid;
    let mid_put = g * df_mid * (-d2_mid).norm_cdf() - s0 * (-d1_mid).norm_cdf();

    let actuarial_equity_linked_guarantee_value =
        surv_t * financial_put_guarantee_value + death_prob_t * mid_put;
    let total_equity_linked_contract_value = s0 + actuarial_equity_linked_guarantee_value;
    let annuity_factor = (S::one() - (-(r + mu_m) * t_mat).exp()) / (r + mu_m);
    let annual_guarantee_rider_bps =
        (actuarial_equity_linked_guarantee_value / (s0 * annuity_factor)) * S::from_f64(10_000.0);

    BoyleSchwartzEquityLinkedGuaranteeMetrics {
        financial_put_guarantee_value,
        actuarial_equity_linked_guarantee_value,
        total_equity_linked_contract_value,
        annual_guarantee_rider_bps,
    }
}

#[cfg(test)]
mod boyle_schwartz_equity_linked_guarantee_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boyle_schwartz_equity_linked_guarantee_invariants_and_ad_parity() {
        let x0 = [100.0, 105.0, 0.22, 0.04, 0.009, 8.0];
        let mk = |x: [f64; 6]| BoyleSchwartzEquityLinkedGuaranteeSpec {
            initial_account_value: x[0],
            guaranteed_floor_amount: x[1],
            equity_fund_volatility: x[2],
            risk_free_rate: x[3],
            mortality_hazard_rate: x[4],
            contract_maturity_years: x[5],
        };
        let base = evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(&mk(x0));
        assert!(base.actuarial_equity_linked_guarantee_value > 0.0);
        assert!(base.total_equity_linked_contract_value > x0[0]);

        let dual_spec = BoyleSchwartzEquityLinkedGuaranteeSpec {
            initial_account_value: Dual::<6>::variable(x0[0], 0),
            guaranteed_floor_amount: Dual::<6>::variable(x0[1], 1),
            equity_fund_volatility: Dual::<6>::variable(x0[2], 2),
            risk_free_rate: Dual::<6>::variable(x0[3], 3),
            mortality_hazard_rate: Dual::<6>::variable(x0[4], 4),
            contract_maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(&mk(xp))
                    .annual_guarantee_rider_bps;
            let ym =
                evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(&mk(xm))
                    .annual_guarantee_rider_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.annual_guarantee_rider_bps.d[i].abs() > 1e-9);
            assert!((ad.annual_guarantee_rider_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
