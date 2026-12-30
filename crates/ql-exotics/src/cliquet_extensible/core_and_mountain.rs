use crate::barrier::{BarrierOptionSpec, MonitoringFrequency, price_barrier_option};
use crate::lookback::{
    discrete_shift, floating_lookback_with_shift, price_floating_lookback_continuous,
};
use crate::{RainbowKind, StulzRainbowEngine};
use ql_ad::{Real, smooth_positive_part};
use ql_instruments::OptionType;
use ql_math::{bivariate_normal_cdf, norm_cdf, norm_pdf};
use ql_vol::{black_scholes_price, black76_with_difference};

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
    let t = s.expiry.max_val(T::zero());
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
    // Shifted-barrier approximation for the two Parisian monitoring rules.
    let (consec, cumul) = if s.excursion_window_d.val() <= 0. {
        (ko, ko)
    } else if s.excursion_window_d.val() >= t.val() {
        (c1, c1)
    } else {
        let win = T::one() - (s.excursion_window_d / t).powf(2.0);
        let st = s.vol_1 * s.excursion_window_d.sqrt();
        let kc = st * (std::f64::consts::PI / 2.0).sqrt();
        let km = st * std::f64::consts::FRAC_1_SQRT_2;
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
        (consec, cumul)
    };
    let rainbow = |kind| {
        StulzRainbowEngine::price(
            s.spot_1,
            s.spot_2,
            s.strike,
            s.risk_free_rate,
            s.div_1,
            s.div_2,
            s.vol_1,
            s.vol_2,
            s.correlation,
            t,
            kind,
        )
    };
    let minc = rainbow(RainbowKind::CallOnMin);
    let maxc = rainbow(RainbowKind::CallOnMax);
    let putmin = rainbow(RainbowKind::PutOnMin).max_val(T::zero());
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
        // The prepaid reset spot carries only the dividend discount.
        let prepaid = spot * (-div * reset_time).exp();
        prepaid * black_scholes_price(T::one(), moneyness_alpha, vol, tau, rate, div, is_call)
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
// Undiscounted collar on X−1 (call) or 1−X (put), X = S_end/S_start.
// Use the return gap directly so tight caps survive addition to 1.
pub(super) fn collared_return<T: Real>(
    growth: T,
    dt: T,
    floor: T,
    cap: T,
    floor_vol: T,
    cap_vol: T,
    is_call: bool,
) -> T {
    let forward = growth.exp();
    let net = growth.exp_m1();
    let option = |level: T, vol: T| {
        let strike_shift = if is_call { level } else { -level };
        black76_with_difference(
            forward,
            T::one() + strike_shift,
            net - strike_shift,
            vol,
            dt,
            is_call,
        )
    };
    if floor_vol.val() == cap_vol.val()
        && floor_vol.val() > 0.
        && dt.val() > 0.
        && floor.val().is_finite()
        && cap.val().is_finite()
    {
        let shift = if is_call { floor } else { -floor };
        let width = cap - floor;
        if let Some((mean, _)) = crate::compound::narrow_spread(
            forward,
            T::one() + shift,
            net - shift,
            width,
            floor_vol * dt.sqrt(),
            is_call,
        ) {
            let flat = floor + width * mean;
            // Equal marks may have different skew sensitivities.
            if cap_vol.has_nonzero_derivative_lanes() || floor_vol.has_nonzero_derivative_lanes() {
                return flat + (option(cap, floor_vol) - option(cap, cap_vol));
            }
            return flat;
        }
    }
    let floored = if floor.val() == f64::NEG_INFINITY || (is_call && floor.val() <= -1.) {
        if is_call { net } else { -net }
    } else {
        floor + option(floor, floor_vol)
    };
    if cap.val() == f64::INFINITY || (!is_call && cap.val() >= 1.) {
        floored
    } else {
        floored - option(cap, cap_vol)
    }
}

pub struct AnalyticCliquetEngine;
impl AnalyticCliquetEngine {
    /// Locally collared returns paid on each reset end date. For a global
    /// collar and a single maturity payment use [`Self::price_mc_global`].
    pub fn price<T: Real>(s: &CliquetOptionSpec<T>, is_call: bool) -> T {
        let mut v = T::zero();
        for w in s.reset_times.windows(2) {
            let dt = T::from_f64(w[1] - w[0]);
            if dt.val() <= 0.0 {
                continue;
            }
            let local = collared_return(
                (s.rate - s.div) * dt,
                dt,
                s.local_floor,
                s.local_cap,
                s.vol,
                s.vol,
                is_call,
            );
            v += (-s.rate * w[1]).exp() * local;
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
                let dt = (w[1] - w[0]).max(0.);
                (
                    dt,
                    (s.rate - s.div - s.vol * s.vol * 0.5) * dt,
                    s.vol * dt.sqrt(),
                )
            })
            .collect();
        let maturity = T::from_f64(*s.reset_times.last().unwrap_or(&0.0));
        let df_mat = (-s.rate * maturity).exp();
        let mut sum = T::zero();
        for p in 0..n_paths.max(1) {
            let mut total = T::zero();
            for (j, &(dt, drift, vol_sqrt)) in windows.iter().enumerate() {
                if dt <= 0.0 {
                    continue;
                }
                let z = rng.normal4(p as u64, j as u32)[0];
                let diffusion = vol_sqrt * T::from_f64(z);
                let r = (drift + diffusion).exp_m1();
                total += r.max_val(s.local_floor).min_val(s.local_cap);
            }
            let payoff = total.max_val(s.global_floor).min_val(s.global_cap);
            let pv = s.notional * df_mat * payoff;
            sum += pv;
        }
        sum / T::from_f64(n_paths.max(1) as f64)
    }
}

// Square root of an equicorrelation matrix on the mean and orthogonal
// subspaces. The two singular PSD endpoints have zero loading in one subspace.
struct MountainShocks<T: Real> {
    rng: ql_mc::PhiloxRng,
    raw: Vec<f64>,
    orthogonal: T,
    common: T,
}

impl<T: Real> MountainShocks<T> {
    fn new(n: usize, rho: T, seed: u64) -> Self {
        let lower = -1. / (n.max(2) - 1) as f64;
        let rho = rho.max_val(T::from_f64(lower)).min_val(T::one());
        Self {
            rng: ql_mc::PhiloxRng::new(seed),
            raw: vec![0.; n],
            orthogonal: if rho.val() >= 1. {
                T::zero()
            } else {
                (T::one() - rho).sqrt()
            },
            common: if n > 1 && rho.val() <= lower {
                T::zero()
            } else {
                (T::one() + rho * (n - 1) as f64).sqrt()
            },
        }
    }

    fn draw(&mut self, path: usize, step: usize) -> impl Iterator<Item = T> + '_ {
        let sign = if path % 2 == 1 { -1. } else { 1. };
        let n = self.raw.len();
        let mut mean = 0.;
        for (i, z) in self.raw.iter_mut().enumerate() {
            *z = self.rng.normal4((path / 2) as u64, (step * n + i) as u32)[0] * sign;
            mean += *z;
        }
        mean /= n as f64;
        let (orthogonal, common) = (self.orthogonal, self.common);
        self.raw
            .iter()
            .map(move |&z| orthogonal * (z - mean) + common * mean)
    }
}

fn mountain_steps<T: Real>(vols: &[T], divs: &[T], rate: T, dates: &[f64]) -> Vec<Vec<(T, T)>> {
    let mut previous = 0.;
    dates
        .iter()
        .map(|&date| {
            let dt = (date - previous).max(0.);
            previous = previous.max(date);
            let sqrt_dt = dt.sqrt();
            vols.iter()
                .zip(divs)
                .map(|(&v, &q)| ((rate - q - v * v * 0.5) * dt, v * sqrt_dt))
                .collect()
        })
        .collect()
}

// Allocate a single observation across the remaining shares. If a softmax
// allocation exceeds a name's remaining share, exhaust it and redistribute.
fn lock_himalaya<T: Real>(
    returns: &[T],
    available: &mut [T],
    weights: &mut [T],
    temperature: f64,
) -> T {
    let mut left = T::one();
    let mut locked = T::zero();
    while left.val() > 0. {
        let best = returns
            .iter()
            .zip(available.iter())
            .filter(|(_, a)| a.val() > 0.)
            .map(|(r, _)| r.val())
            .fold(f64::NEG_INFINITY, f64::max);
        if !best.is_finite() {
            break;
        }
        let mut mass = T::zero();
        for ((w, &r), &a) in weights.iter_mut().zip(returns).zip(available.iter()) {
            *w = if a.val() <= 0. {
                T::zero()
            } else if temperature > 0. {
                a * ((r - best) / temperature).exp()
            } else if r.val() == best {
                a
            } else {
                T::zero()
            };
            mass += *w;
        }
        if mass.val() <= 0. {
            break;
        }
        if mass.val() < left.val() {
            // At least the best name is saturated.
            for (&r, a) in returns.iter().zip(available.iter_mut()) {
                if r.val() == best && a.val() > 0. {
                    locked += *a * r;
                    left -= *a;
                    *a = T::zero();
                }
            }
        } else {
            for ((&r, &w), a) in returns.iter().zip(weights.iter()).zip(available.iter_mut()) {
                let allocation = left * (w / mass);
                locked += allocation * r;
                *a -= allocation;
            }
            break;
        }
    }
    locked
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
    /// Soft selection temperature. Zero selects the best remaining performance,
    /// splitting exact ties by remaining share.
    pub temperature: f64,
}

/// Lock one relative return on each fixing, up to the number of names.
/// A name can contribute at most one unit across the entire schedule.
pub fn price_himalaya_option_mc_ad<T: Real>(
    s: &HimalayaOptionSpec<T>,
    n_paths: usize,
    seed: u64,
) -> T {
    let n = s.spots.len().min(s.vols.len()).min(s.div_yields.len());
    let m = n.min(s.observation_times.len());
    if m == 0 {
        return T::zero();
    }
    let paths = n_paths.max(2);
    let df = (-s.rate * s.observation_times[m - 1].max(0.)).exp();
    let terms = mountain_steps(
        &s.vols[..n],
        &s.div_yields[..n],
        s.rate,
        &s.observation_times[..m],
    );
    let mut shocks = MountainShocks::new(n, s.correlation, seed);
    let mut sum = T::zero();
    let mut ratios = vec![T::one(); n];
    let mut available = vec![T::one(); n];
    let mut returns = vec![T::zero(); n];
    let mut weights = vec![T::zero(); n];
    for path in 0..paths {
        ratios.fill(T::one());
        available.fill(T::one());
        let mut locked = T::zero();
        for (step, increments) in terms.iter().enumerate() {
            for (i, z) in shocks.draw(path, step).enumerate() {
                let (mu, sigma) = increments[i];
                ratios[i] *= (mu + sigma * z).exp();
                returns[i] = ratios[i] - T::one();
            }
            if step + 1 == n {
                // All remaining shares must be selected on the final fixing.
                for (&a, &r) in available.iter().zip(&returns) {
                    locked += a * r;
                }
            } else {
                locked += lock_himalaya(&returns, &mut available, &mut weights, s.temperature);
            }
        }
        let diff = locked / m as f64 - s.strike;
        sum += smooth_positive_part(diff, 1e-4).0;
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
    let temp = s.temperature;
    let t_end = s.reset_times[m].max(0.0);
    let df = (-s.rate * t_end).exp();
    let mut drift_dt = vec![T::zero(); m];
    let mut vol_sqrt_dt = vec![0.0; m];
    for j in 0..m {
        let dt = (s.reset_times[j + 1] - s.reset_times[j]).max(0.);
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
            let r_j = (drift_dt[j] + s.vol * (vol_sqrt_dt[j] * z)).exp_m1();
            let clipped = r_j.max_val(s.local_floor).min_val(s.local_cap);
            r_vec[j] = clipped;
        }
        let r_min_val = r_vec.iter().map(|r| r.val()).fold(f64::INFINITY, f64::min);
        let soft_min = if temp > 0. {
            let mut lse = T::zero();
            for &r in &r_vec {
                lse += (-(r - r_min_val) / temp).exp();
            }
            T::from_f64(r_min_val) - (lse / m as f64).ln() * temp
        } else {
            r_vec.iter().copied().fold(r_vec[0], T::min_val)
        };
        let raw_coupon = s.fixed_coupon + soft_min;
        let diff = raw_coupon - s.global_floor;
        let coupon = s.global_floor + smooth_positive_part(diff, 1e-4).0;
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
    if s.expiry.val() <= 0. {
        return s.notional * smooth_positive_part(T::one() - s.strike, 1e-4).0;
    }
    let t = s.expiry;
    let sqrt_t = t.sqrt();
    let df = (-s.rate * t).exp();
    let tau = s.tau_temp;
    let mut shocks = MountainShocks::new(m, s.correlation, 0xE7E2_E570_u64);
    let mut sum = T::zero();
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
        let mut r_min = f64::INFINITY;
        for (i, dw) in shocks.draw(pth, 0).enumerate() {
            let r_i = (drift_t[i] + vol_sqrt_t[i] * dw).exp();
            r_min = r_min.min(r_i.val());
            rets[i] = r_i;
        }
        let mut w_sum = T::zero();
        let mut rw_sum = T::zero();
        for &r_i in &rets {
            let w_i = if tau.val() > 0. {
                (-(r_i - r_min) / tau).exp()
            } else if r_i.val() == r_min {
                T::one()
            } else {
                T::zero()
            };
            w_sum += w_i;
            rw_sum += w_i * r_i;
        }
        let r_worst = rw_sum / w_sum;
        let diff = r_worst - s.strike;
        sum += smooth_positive_part(diff, 1e-4).0;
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
    if m == 0 || s.remove_best.saturating_add(s.remove_worst) >= m {
        return T::zero();
    }
    let kept = m - s.remove_best - s.remove_worst;
    let paths = n_paths.max(2);
    let t = s.expiry.max(0.);
    let df = (-s.rate * t).exp();
    let mut shocks = MountainShocks::new(m, s.correlation, seed);
    let mut sum = T::zero();
    let mut perf = vec![(0.0, T::zero()); m];
    let terms = mountain_steps(&s.vols[..m], &s.div_yields[..m], s.rate, &[t]);
    for pth in 0..paths {
        for (i, dw) in shocks.draw(pth, 0).enumerate() {
            let (mu, sigma) = terms[0][i];
            let ret_i = (mu + sigma * dw).exp_m1();
            perf[i] = (ret_i.val(), ret_i);
        }
        perf.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut avg_kept = T::zero();
        for &(_, r_t) in perf.iter().skip(s.remove_worst).take(kept) {
            avg_kept += r_t;
        }
        avg_kept /= T::from_f64(kept as f64);
        let diff = avg_kept - s.strike;
        sum += smooth_positive_part(diff, 1e-4).0;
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
    let t_end = s.observation_times.last().copied().unwrap_or(0.).max(0.0);
    let df = (-s.rate * t_end).exp();
    let mut shocks = MountainShocks::new(m, s.correlation, seed);
    let mut sum = T::zero();
    let mut ratios = vec![T::one(); m];
    let terms = mountain_steps(
        &s.vols[..m],
        &s.div_yields[..m],
        s.rate,
        &s.observation_times,
    );
    for pth in 0..paths {
        ratios.fill(T::one());
        let mut no_breach = T::one();
        for (step, increments) in terms.iter().enumerate() {
            for (i, dw) in shocks.draw(pth, step).enumerate() {
                let (mu, sigma) = increments[i];
                ratios[i] *= (mu + sigma * dw).exp();
                let dist = ratios[i] - s.coupon_barrier_ratio;
                no_breach *= smooth_positive_part(dist, s.smoothing_eps.max(1e-3)).1;
            }
        }
        let avg_ratio = ratios.iter().copied().fold(T::zero(), |a, b| a + b) / (m as f64);
        let diff = avg_ratio - s.vanilla_strike;
        let call_payoff = smooth_positive_part(diff, 1e-4).0;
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

// Integrate Cov(S_s,S_t) on the ordered triangle with sigma² T
// factored out. This also covers zero carry and zero variance.
fn continuous_average_moments<T: Real>(x: T, w: T) -> (T, T) {
    use ql_math::ou_moments::decay_ratio;
    let m = decay_ratio(-x);
    let mut covariance = T::zero();
    let rule = ql_math::quadrature::gauss_legendre(16);
    for (&z, &p) in rule.nodes().iter().zip(rule.weights()) {
        let s = (z + 1.) * 0.5;
        let f = (x * s).exp();
        let remaining = f * decay_ratio(-x * (1. - s)) * (1. - s);
        covariance += f * remaining * p * (decay_ratio(-w * s) * s);
    }
    (m, covariance / (m * m))
}

/// Continuous arithmetic average from valuation through expiry. The forward
/// and effective volatility are Turnbull–Wakeman moment diagnostics. The
/// legacy price and delta fields use Večer's PDE throughout, since the
/// truncated Edgeworth correction can exceed the value of the average.
pub fn evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option<T: Real>(
    spec: &TurnbullWakemanArithmeticAsianSpec<T>,
) -> TurnbullWakemanArithmeticAsianReport<T> {
    use ql_ad::Jet1;
    let spot = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let x = (r - q) * t;
    let w = sig * t * sig;
    let (m, factor) = continuous_average_moments(x, w);
    let fwd = spot * m;
    let sigma_tw = sig * (factor * ql_math::ou_moments::log_ratio(factor * w)).sqrt();
    let c = Jet1::<T>::constant;
    let (call, delta) = match ql_mc::ql_pde::price_vecer_continuous_call(
        Jet1::variable(spot),
        c(k),
        c(r),
        c(q),
        c(sig),
        c(t),
    ) {
        Ok(price) if (sig.val() == 0. || t.val() == 0.) && fwd.val() == k.val() => {
            (price.v, (-r * t).exp() * m * 0.5)
        }
        Ok(price) => (price.v, price.dv),
        Err(_) => (T::from_f64(f64::NAN), T::from_f64(f64::NAN)),
    };
    let geometric =
        crate::price_geometric_asian_continuous(spot, k, r, q, sig, t, OptionType::Call);
    TurnbullWakemanArithmeticAsianReport {
        arithmetic_average_forward_m1: fwd,
        turnbull_wakeman_effective_volatility: sigma_tw,
        turnbull_wakeman_arithmetic_call_value: call,
        kemna_vorst_geometric_call_value: geometric,
        arithmetic_over_geometric_dispersion_spread: call - geometric,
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

/// Evaluates the Conze & Viswanathan (1991) / Goldman, Sosin & Gatto (1979) floating-strike
/// lookback call price and Broadie, Glasserman & Kou (1999) / Haug (2007, Ch. 4.15.5) discrete
/// monitoring correction.
pub fn evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option<T: Real>(
    spec: &ConzeViswanathanLookbackSpec<T>,
) -> ConzeViswanathanLookbackAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let s_min = spec.observed_running_minimum_s_min.min_val(s0);
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let c_cont = price_floating_lookback_continuous(s0, s_min, r, q, sig, t, OptionType::Call);
    let bonus_cont = c_cont - black_scholes_price(s0, s_min, sig, t, r, q, true);
    let shift = discrete_shift(sig, t, spec.discrete_monitoring_steps_m);
    let s_min_adj = s_min * shift.deflator();
    let c_discrete = floating_lookback_with_shift(s0, s_min, r, q, sig, t, OptionType::Call, shift);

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

/// Discrete arithmetic call with M equally spaced observations after inception.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieYamamotoFastGaussDiscreteAsianSpec<T: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Strike price $K \ge 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Black-Scholes volatility $\sigma \ge 0$.
    pub volatility_sigma: T,
    /// Number of discrete monitoring dates $M \ge 1$.
    pub discrete_fixings_m: T,
    /// Option maturity in years $T \ge 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieYamamotoFastGaussDiscreteAsianAnalytics<T: Real> {
    /// Expected discrete arithmetic average forward price $M_1$.
    pub discrete_average_forward_mean: T,
    /// Standard deviation of the log geometric average.
    pub effective_discrete_asian_volatility: T,
    /// Discounted conditional residual correction over Jensen’s lower bound.
    pub fgt_hermite_kernel_curvature_adjustment: T,
    /// Discounted discrete Asian call option fair value $C_{\text{BY}}$.
    pub fast_gauss_discrete_asian_call: T,
}

fn discrete_asian_terms<T: Real>([s, k, r, q, v, t]: [T; 6], n: T) -> Option<usize> {
    let count = n.val();
    ([s, k, r, q, v, t, n].iter().all(Real::all_lanes_finite)
        && s.val() > 0.
        && k.val() >= 0.
        && v.val() >= 0.
        && t.val() >= 0.
        && !n.has_nonzero_derivative_lanes()
        && count.fract() == 0.
        && (1. ..=crate::choi_basket::MAX_CHOI_DIM as f64).contains(&count))
    .then_some(count as usize)
}

fn discrete_asian<T: Real>(
    [spot, strike, risk_free_rate, dividend_yield, vol, t]: [T; 6],
    n: usize,
) -> crate::CurranRogersShiArithmeticAsianSpec<T> {
    crate::CurranRogersShiArithmeticAsianSpec {
        spot,
        strike,
        risk_free_rate,
        dividend_yield,
        vol,
        fixing_times: (1..=n).map(|j| t * (j as f64 / n as f64)).collect(),
    }
}

// Evaluate the conditioning grid and any quadrature trials off the caller's tape.
fn asian_jet<T: Real, const N: usize, const M: usize>(
    inputs: [T; N],
    eval: impl FnOnce([ql_ad::Dual2<N>; N]) -> [ql_ad::Dual2<N>; M],
) -> Option<[T; M]> {
    if !inputs.iter().any(|x| x.shares_recorded_node(x)) || T::derivative_order() > 2 {
        return None;
    }
    let w = ql_ad::ScaledJetCoeff::from_f64;
    let vars = std::array::from_fn(|i| ql_ad::Dual2::variable(inputs[i].val(), i));
    Some(eval(vars).map(|v| T::lift_jet2_fn(&inputs, v.val, |i| w(v.d1[i]), |i, j| w(v.d2[i][j]))))
}

fn discrete_curran<T: Real>(inputs: [T; 6], n: usize) -> [T; 2] {
    let report = crate::price_curran_rogers_shi_arithmetic_asian(&discrete_asian(inputs, n));
    let price = report.curran_full_conditioned_price;
    [price, price - report.curran_jensen_lower_bound_i1]
}

/// Compatibility name for a discrete fixed-strike arithmetic call. Prices use
/// Curran's geometric conditioning and conditional residual approximation.
/// The legacy FGT field reports the discounted correction over Jensen's bound.
/// Dates are jT/M for j=1,…,M. A fixed integer M in 1..=1024 is required.
/// Invalid terms and failed numerical valuations give NaN.
pub fn evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option<T: Real>(
    spec: &BroadieYamamotoFastGaussDiscreteAsianSpec<T>,
) -> BroadieYamamotoFastGaussDiscreteAsianAnalytics<T> {
    let s = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let v = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let inputs = [s, k, r, q, v, t];
    let (mean, width, [price, adjustment]) =
        if let Some(n) = discrete_asian_terms(inputs, spec.discrete_fixings_m) {
            let nf = n as f64;
            let x = (r - q) * t;
            // The arithmetic forward is the mean of the forwards, including
            // all carry between successive observations.
            let mean =
                s * ql_math::ou_moments::decay_ratio(-x) / ql_math::ou_moments::decay_ratio(x / nf);
            let width = if t.val() == 0. {
                T::zero()
            } else {
                v * t.sqrt() * variance_factor(nf).sqrt()
            };
            let report = asian_jet(inputs, |x| discrete_curran(x, n))
                .unwrap_or_else(|| discrete_curran(inputs, n));
            (mean, width, report)
        } else {
            let nan = T::from_f64(f64::NAN);
            (nan, nan, [nan; 2])
        };
    BroadieYamamotoFastGaussDiscreteAsianAnalytics {
        discrete_average_forward_mean: mean,
        effective_discrete_asian_volatility: width,
        fgt_hermite_kernel_curvature_adjustment: adjustment,
        fast_gauss_discrete_asian_call: price,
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
/// exponential functional of Brownian motion). The shape tends to infinity
/// for deterministic returns. Below 1e−10 relative variance the matched
/// lognormal limit is used for the call.
/// $$\alpha = \frac{2 M_2 - M_1^2}{M_2 - M_1^2}, \qquad \beta = \frac{M_2 - M_1^2}{M_1 M_2}.$$
#[inline]
pub fn evaluate_milevsky_posner_reciprocal_gamma_asian_option<T: Real>(
    spec: &MilevskyPosnerReciprocalGammaAsianSpec<T>,
) -> MilevskyPosnerReciprocalGammaAsianAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t.max_val(T::zero());
    let sigma = spec.volatility_sigma.max_val(T::zero());
    let w = sigma * t * sigma;
    let (m, factor) = continuous_average_moments((r - spec.dividend_yield_q) * t, w);
    let rel_var = factor * w;
    let m1 = s0 * m;
    let m2 = m1 * m1 * (T::one() + rel_var);
    let alpha_rg = if rel_var.val() > 0. {
        T::one() / rel_var + 2.
    } else {
        T::from_f64(f64::INFINITY)
    };
    let undiscounted = if rel_var.val() < 1e-10 || k.val() <= 0. {
        // At very large shape the two gamma probabilities differ by less
        // than their evaluation accuracy. Use the matched lognormal limit.
        let effective = sigma * (factor * ql_math::ou_moments::log_ratio(rel_var)).sqrt();
        ql_vol::black76_undiscounted(m1, k, effective, t, true)
    } else {
        let a = alpha_rg - T::one();
        let x = (m1 / k) * a;
        m1 * ql_math::incomplete_gamma_p(a, x) - k * ql_math::incomplete_gamma_p(alpha_rg, x)
    };
    let call_val = (-r * t).exp() * undiscounted.max_val(T::zero());

    MilevskyPosnerReciprocalGammaAsianAnalytics {
        first_moment_m1: m1,
        second_moment_m2: m2,
        reciprocal_gamma_shape_alpha: alpha_rg,
        milevsky_posner_asian_call: call_val,
    }
}

/// Arithmetic average over N observations at equal fractions of a random maturity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiMeucciErlangCanadizedAsianSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Fixed Asian strike price $K \ge 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r \ge 0$.
    pub risk_free_rate_r: T,
    /// Asset return volatility $\sigma \ge 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T \ge 0$.
    pub maturity_years_t: T,
    /// Number of discrete monitoring dates $N_{\text{mon}} \ge 1$.
    pub monitoring_dates_n: T,
    /// Number of Erlang maturity-randomization stages $m_E \ge 1$.
    pub erlang_stages_m: T,
}

/// Analytics returned by [`evaluate_fusai_meucci_erlang_canadized_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiMeucciErlangCanadizedAsianAnalytics<T: Real> {
    /// Discrete monitoring variance scaling factor $\eta_N = \frac{(N_{\text{mon}}+1)(2N_{\text{mon}}+1)}{6 N_{\text{mon}}^2}$.
    pub discrete_monitoring_variance_factor: T,
    /// Unconditional variance of the log geometric average.
    pub erlang_effective_asian_variance: T,
    /// Discounted conditional Jensen lower bound for the randomized call.
    pub erlang_canadized_asian_call_price: T,
    /// Randomized discrete estimate minus the fixed-horizon continuous call.
    pub discrete_erlang_convexity_wedge: T,
}

fn variance_factor(n: f64) -> f64 {
    (n + 1.) * (2. * n + 1.) / (6. * n * n)
}

// Zero stock volatility leaves the exercise date random. A fixed quadrature
// mesh would miss the curvature from moving the exercise boundary.
fn erlang_forward_payoff<T: Real>([s, k, r, v, t]: [T; 5], n: usize, m: f64, mass: f64) -> T {
    let count = n as f64;
    let rt = r * t;
    let discount = |u: f64| (rt * (u / m)).ln_1p() * -m;
    let lags = || (0..n).map(|j| j as f64 / count);
    if s.val() >= k.val() || r.val() == 0. {
        let carry = lags().fold(T::zero(), |a, u| a + discount(u).exp_m1()) / count;
        let gap = s.mul_add(carry, s - k) - k * discount(1.).exp_m1();
        if s.val() == k.val() && r.val() == 0. {
            // Fixed-moneyness right vega scales with E[sqrt(tau)].
            let expected = ql_math::gauss_kronrod_integrate(
                |z| erlang_weight(z, m) * (z / (2. * m.sqrt())).exp() / mass,
                -44.,
                10.,
                1e-13,
                2048,
            )
            .unwrap_or(f64::NAN);
            return gap * 0.5
                + s * v * (t * (variance_factor(count) / std::f64::consts::TAU)).sqrt() * expected;
        }
        return gap.max_val(T::zero());
    }

    // Solve log(mean(exp(x j/N))) = log(K/S) for x = r tau*.
    // Normalize by exp(x) and start from Jensen's upper bracket.
    let target = ql_math::scaled_math::log_ratio(k, s);
    let mut x = target * 2.;
    for _ in 0..8 {
        let (mut change, mut slope) = (T::zero(), T::zero());
        for u in lags() {
            let g = (-x * u).exp_m1();
            change += g;
            slope += (T::one() + g) * (1. - u);
        }
        x -= ((change / count).ln_1p() + x - target) * (change + count) / slope;
    }
    let h = x / rt * m;
    // Exponential tilting of the gamma tail for each discounted fixing.
    let tail = |u| discount(u).exp() * ql_math::incomplete_gamma_q(T::from_f64(m), h + x * u);
    let mut price = s * (lags().fold(T::zero(), |a, u| a + tail(u)) / count) - k * tail(1.);
    if v.has_nonzero_derivative_lanes() {
        // The second volatility derivative is the squared projected
        // diffusion loading times the density at the exercise boundary.
        let mut slope = T::zero();
        let mut loading = T::zero();
        for u in lags() {
            let f = (-x * u).exp() * (1. - u);
            slope += f;
            loading += f * ((1. + u + 1. / count) * 0.5);
        }
        let z = m.sqrt() * ql_math::scaled_math::log_ratio(x.val(), rt.val());
        let density = erlang_weight(z, m) * m.sqrt() / mass;
        price += v
            * v
            * s
            * (loading * loading / slope)
            * (density / (2. * count * variance_factor(count)))
            / r;
    }
    price
}

fn erlang_weight(z: f64, stages: f64) -> f64 {
    (-z * z * ql_math::ou_moments::decay_moment2(-z / stages.sqrt())).exp()
}

fn erlang_curran<T: Real>([s, k, r, v, t]: [T; 5], n: usize, stages: f64) -> T {
    // With z = sqrt(m) log(tau/T), the Erlang density apart from its
    // normalizer is exp[-m (exp(z/sqrt(m)) - 1 - z/sqrt(m))]. It retains
    // unit scale as m grows and resolves the square-root payoff at tau=0.
    let width = stages.sqrt();
    let density = |z: f64| erlang_weight(z, stages);
    // Chernoff bounds outside this interval sum to less than 3e-19.
    // The discounted conditional call is bounded by spot at nonnegative r.
    let (lo, hi) = (-44., 10.);
    let Ok(mass) = ql_math::gauss_kronrod_integrate(density, lo, hi, 1e-13, 2048) else {
        return T::from_f64(f64::NAN);
    };
    if v.val() == 0. || k.val() == 0. {
        return erlang_forward_payoff([s, k, r, v, t], n, stages, mass);
    }
    let integrand = |z| {
        let weight = density(z) / mass;
        if weight < 1e-22 {
            return T::zero();
        }
        let tau = t * (z / width).exp();
        let spec = discrete_asian([s, k, r, T::zero(), v, tau], n);
        crate::asian::curran_jensen(&spec) * weight
    };
    ql_math::gauss_kronrod_integrate_report_with_relative_tol(
        integrand,
        lo,
        hi,
        1e-13 * s.val(),
        1e-10,
        4095,
    )
    .map_or_else(|_| T::from_f64(f64::NAN), |report| report.value)
}

/// Integrate Curran's conditional Jensen lower bound over Carr's independent
/// Erlang maturity tau with mean T and variance T²/m. Each realization fixes
/// at j tau/N for j=1,…,N and discounts to tau. The quadrature tolerance
/// controls integration of the bound, not its gap to the true option price.
/// The wedge compares this estimate with Večer's continuous call at fixed T.
/// Requires nonnegative rates and passive positive integer N and m, N <= 1024.
/// Invalid terms or failed integration give NaN.
pub fn evaluate_fusai_meucci_erlang_canadized_asian_option<T: Real>(
    spec: &FusaiMeucciErlangCanadizedAsianSpec<T>,
) -> FusaiMeucciErlangCanadizedAsianAnalytics<T> {
    let s = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let r = spec.risk_free_rate_r;
    let v = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let m = spec.erlang_stages_m.val();
    let inputs = [s, k, r, v, t];
    let [eta, variance, price, wedge] = if let Some(n) =
        discrete_asian_terms([s, k, r, T::zero(), v, t], spec.monitoring_dates_n)
        && r.val() >= 0.
        && spec.erlang_stages_m.all_lanes_finite()
        && !spec.erlang_stages_m.has_nonzero_derivative_lanes()
        && m >= 1.
        && m.fract() == 0.
    {
        let nf = n as f64;
        let eta = variance_factor(nf);
        let w = v * t * v;
        let mean_log = (r * t - w * 0.5) * ((nf + 1.) / (2. * nf));
        // Total variance of log G: conditional Brownian variance plus
        // the variance of the conditional log mean as maturity varies.
        let variance = w * eta + mean_log * mean_log / m;
        let (price, continuous) = if t.val() == 0. {
            // At expiry use the same exercise side for both averages, before
            // asian_jet seeds passive inputs on behalf of a reverse tape.
            if t.has_nonzero_derivative_lanes()
                && (s.val() > k.val() || (s.val() == k.val() && v.val() == 0. && r.val() > 0.))
            {
                let rt = r * t;
                let fixed = s * ql_math::ou_moments::decay_ratio(rt) - k * (-rt).exp();
                (erlang_forward_payoff(inputs, n, m, 1.), fixed)
            } else {
                let intrinsic = (s - k).max_val(T::zero());
                (intrinsic, intrinsic)
            }
        } else {
            let [price] = asian_jet(inputs, |x| [erlang_curran(x, n, m)])
                .unwrap_or_else(|| [erlang_curran(inputs, n, m)]);
            let continuous = ql_mc::ql_pde::price_vecer_continuous_call(s, k, r, T::zero(), v, t)
                .unwrap_or_else(|_| T::from_f64(f64::NAN));
            (price, continuous)
        };
        [T::from_f64(eta), variance, price, price - continuous]
    } else {
        [T::from_f64(f64::NAN); 4]
    };
    FusaiMeucciErlangCanadizedAsianAnalytics {
        discrete_monitoring_variance_factor: eta,
        erlang_effective_asian_variance: variance,
        erlang_canadized_asian_call_price: price,
        discrete_erlang_convexity_wedge: wedge,
    }
}

/// Continuous-average call with spectral diagnostics following Linetsky
/// (2004, "Spectral Expansions for Asian (Average Price) Options").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskyWhittakerSpectralAsianSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Fixed Asian strike price $K \ge 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Asset volatility $\sigma \ge 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T \ge 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_linetsky_whittaker_spectral_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskyWhittakerSpectralAsianAnalytics<T: Real> {
    /// Dimensionless Bessel time scale $\tau = \frac{1}{4}\sigma^2 T$.
    pub dimensionless_bessel_time_tau: T,
    /// Drift index $\nu = \frac{2(r - q)}{\sigma^2} - 1$.
    pub bessel_drift_index_nu: T,
    /// Spectral damping at frequency $p=\pi$, $e^{-(\nu^2 + p^2)\tau / 2}$.
    pub leading_spectral_eigenmode_damping: T,
    /// Continuous arithmetic Asian call price.
    pub linetsky_spectral_asian_call_price: T,
}

/// Linetsky's dimensionless time, drift and fixed-frequency damping
/// diagnostics. The continuous-average call uses Večer's one-dimensional PDE.
pub fn evaluate_linetsky_whittaker_spectral_asian_option<T: Real>(
    spec: &LinetskyWhittakerSpectralAsianSpec<T>,
) -> LinetskyWhittakerSpectralAsianAnalytics<T> {
    let bessel = crate::evaluate_geman_yor_bessel_laplace_asian_option(
        &crate::GemanYorBesselLaplaceAsianSpec {
            spot_price_s0: spec.spot_price_s0,
            strike_price_k: spec.strike_price_k,
            risk_free_rate_r: spec.risk_free_rate_r,
            dividend_yield_q: spec.dividend_yield_q,
            volatility_sigma: spec.volatility_sigma,
            maturity_years_t: spec.maturity_years_t,
        },
    );
    let tau = bessel.bessel_normalized_maturity_h;
    let nu = bessel.bessel_drift_index_nu;
    let sigma = spec.volatility_sigma;
    let eigen_damp = if spec.maturity_years_t.val() == 0. {
        T::one()
    } else if sigma.val() == 0. {
        if nu.val().is_finite() {
            T::one()
        } else {
            T::zero()
        }
    } else {
        // Form nu sqrt(tau) before squaring when sigma² underflows.
        let tilt = ((spec.risk_free_rate_r - spec.dividend_yield_q) / sigma - sigma * 0.5)
            * spec.maturity_years_t.sqrt();
        (-(tilt * tilt + tau * std::f64::consts::PI.powi(2)) * 0.5).exp()
    };
    let price = bessel.geman_yor_asian_call_price;

    LinetskyWhittakerSpectralAsianAnalytics {
        dimensionless_bessel_time_tau: tau,
        bessel_drift_index_nu: nu,
        leading_spectral_eigenmode_damping: eigen_damp,
        linetsky_spectral_asian_call_price: price,
    }
}

/// Inputs to the variance-matched diffusion approximation for a discrete lookback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPetrellaEulerLaplaceLookbackSpec<T: Real> {
    /// Current underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Realized running maximum to date $M_0 \ge S_0$.
    pub realized_running_maximum_m0: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Diffusive volatility $\sigma \ge 0$.
    pub diffusive_volatility_sigma: T,
    /// Additional annual log-return variance $\nu_J \ge 0$.
    pub jump_variance_contribution_nu_j: T,
    /// Number of future monitoring dates, including expiry for $m \ge 1$.
    pub discrete_monitoring_count_m: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_kou_petrella_euler_laplace_lookback_extrema`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPetrellaEulerLaplaceLookbackAnalytics<T: Real> {
    /// BGK deflator for the future maximum. One with no intermediate observation.
    pub spitzer_laplace_shift_factor: T,
    /// Effective discrete-monitoring-adjusted running maximum $M_0^{\text{adj}}$.
    pub effective_adjusted_running_maximum: T,
    /// Continuous-monitoring floating-strike lookback put reference value.
    pub continuous_floating_lookback_put_price: T,
    /// Variance-matched discrete floating-strike lookback put price.
    pub kou_petrella_discrete_lookback_put_price: T,
}

/// The inputs supply total variance without a jump intensity or jump-size law.
/// Match it with a diffusion and apply the BGK continuity correction. The
/// historical maximum in the continuous formula is divided by the future deflator.
#[inline]
pub fn evaluate_kou_petrella_euler_laplace_lookback_extrema<T: Real>(
    spec: &KouPetrellaEulerLaplaceLookbackSpec<T>,
) -> KouPetrellaEulerLaplaceLookbackAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let m0 = spec.realized_running_maximum_m0.max_val(s0);
    let r = spec.risk_free_rate_r;
    let sig = spec.diffusive_volatility_sigma;
    let nu_j = spec.jump_variance_contribution_nu_j.max_val(T::zero());
    let t = spec.maturity_years_t;
    let scale = sig.val().abs().max(nu_j.val().sqrt());
    let sig_eff = if scale == 0. {
        sig
    } else {
        let d = sig / scale;
        (d * d + (nu_j / scale) / scale).sqrt() * scale
    };
    let log_shift = discrete_shift(sig_eff, t, spec.discrete_monitoring_count_m);
    let shift = log_shift.deflator();
    let m_adj = m0 / shift;
    let put_cont =
        price_floating_lookback_continuous(s0, m0, r, T::zero(), sig_eff, t, OptionType::Put);
    let put_disc =
        floating_lookback_with_shift(s0, m0, r, T::zero(), sig_eff, t, OptionType::Put, log_shift);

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
    /// Continuous floating-strike lookback call value.
    pub spectral_lookback_call_price: T,
    /// Leading spectral mode damping factor $\exp(-\lambda_1 \tau)$.
    pub spectral_mode_damping: T,
}

/// Exact continuous GBM floating-strike lookback call. The drift, first
/// mode and damping are separate finite-domain spectral diagnostics.
#[inline]
pub fn evaluate_linetsky_spectral_eigenfunction_lookback_option<T: Real>(
    spec: &LinetskySpectralLookbackSpec<T>,
) -> LinetskySpectralLookbackAnalytics<T> {
    let s0 = spec.spot;
    let m0 = spec.realized_minimum.min_val(s0);
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sig = spec.volatility;
    let t_mat = spec.maturity;
    let sig2 = sig * sig;
    let tau = sig2 * t_mat * 0.5;
    let mu = (r - q) / sig2 - 0.5;
    let x_dist = ql_math::scaled_math::log_ratio(s0, m0);
    let root_tau = if tau.val() > 0. {
        tau.sqrt()
    } else {
        T::zero()
    };
    let l_eff = T::from_f64(2.5) + root_tau * 1.8 + x_dist;
    let lambda1 = mu * mu * 0.5 + T::from_f64(std::f64::consts::PI.powi(2) * 0.5) / (l_eff * l_eff);
    let damping = (-lambda1 * tau).exp();
    let price = price_floating_lookback_continuous(s0, m0, r, q, sig, t_mat, OptionType::Call);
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
    let x = crate::lookback::perpetual_maximum(
        spec.spot_price,
        spec.running_maximum,
        spec.discount_rate,
        spec.dividend_yield,
        spec.volatility,
    );
    SheppShiryaevRussianMetrics {
        negative_characteristic_root: -x.p_minus_one,
        positive_characteristic_root: x.n + 1.,
        optimal_stopping_ratio_alpha: S::one() / x.ratio,
        russian_option_value: x.value,
    }
}
