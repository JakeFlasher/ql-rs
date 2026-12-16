use ql_ad::{Real, TapeScope, smooth_min_slice};
use thiserror::Error;

/// Typed failures for the Monte Carlo autocallable service boundary.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AutocallableError {
    #[error("invalid autocallable input: {0}")]
    InvalidInput(String),
}
#[derive(Clone, Debug, PartialEq)]
pub struct WorstOfAutocallableSpec<T: Real> {
    pub notional: T,
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub divs: Vec<T>,
    pub rate: T,
    pub correlation: Vec<Vec<T>>,
    pub observation_times: Vec<f64>,
    pub autocall_barriers: Vec<T>,
    pub redemption_bonuses: Vec<T>,
    pub coupon_barriers: Vec<T>,
    pub coupon_rates: Vec<T>,
    pub memory_coupon: bool,
    pub knock_in_barrier: T,
    pub put_strike: T,
    pub observe_ki_all_dates: bool,
    pub smoothing_half_width: f64,
    pub smooth_min_temp: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AutocallableRiskReport {
    pub price: f64,
    pub stderr: f64,
    pub autocall_probabilities: Vec<f64>,
    pub expected_life: f64,
    pub spot_deltas: Vec<f64>,
    pub vegas: Vec<f64>,
    pub rate_rho: f64,
    pub corr_cega: Vec<Vec<f64>>,
    pub corr_cega_stderr: Vec<Vec<f64>>,
}
fn nrm(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    let u = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    let v = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
    (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}
fn chol<T: Real>(c: &[Vec<T>]) -> Result<Vec<T>, String> {
    let n = c.len();
    if n == 0 || c.iter().any(|r| r.len() != n) {
        return Err("invalid correlation".into());
    }
    let mut l = vec![T::zero(); n * n];
    chol_recurrence(n, |i, j| c[i][j], &mut l)?;
    Ok(l)
}
fn chol_flat_into<T: Real>(c: &[T], n: usize, l: &mut [T]) -> Result<(), String> {
    if n == 0 || c.len() != n * n || l.len() != n * n {
        return Err("invalid correlation".into());
    }
    l.fill(T::zero());
    chol_recurrence(n, |i, j| c[i * n + j], l)
}
fn chol_recurrence<T: Real>(
    n: usize,
    entry: impl Fn(usize, usize) -> T,
    l: &mut [T],
) -> Result<(), String> {
    for i in 0..n {
        for j in 0..=i {
            let mut z = entry(i, j);
            for k in 0..j {
                z -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if z.val() <= 0. {
                    return Err("non positive correlation".into());
                }
                l[i * n + j] = z.sqrt();
            } else {
                l[i * n + j] = z / l[j * n + j];
            }
        }
    }
    Ok(())
}

fn ref_spot(v: f64) -> f64 {
    if !v.is_finite() || v <= 1e-12 {
        return v.max(1e-12);
    }
    // Snap only tiny relative FD perturbations (<= 2e-7 * v) onto a 6-sig-digit
    // scale-relative grid so +/-1e-5 FD bumps around clean spots hold S_ref fixed
    // without quantizing small spots (e.g. 0.00014) or creating half-tick cliffs.
    let exp = (v.log10().floor() as i32) - 5;
    if !(-290..=290).contains(&exp) {
        return v;
    }
    let c = if exp < 0 {
        let inv_step = 10f64.powi(-exp);
        (v * inv_step).round() / inv_step
    } else {
        let step = 10f64.powi(exp);
        (v / step).round() * step
    };
    if c > 0.0 && c.is_finite() && (v - c).abs() <= 2e-7 * v {
        c
    } else {
        v
    }
}

fn validate_dimensions<T: Real>(s: &WorstOfAutocallableSpec<T>) -> Result<usize, String> {
    let n = s.spots.len();
    if s.observation_times.is_empty() {
        return Err("empty observation_times".into());
    }
    if n == 0 || s.vols.len() != n || s.divs.len() != n {
        return Err("dimension mismatch".into());
    }
    if s.correlation.len() != n
        || s.correlation.iter().any(|row| row.len() != n)
        || s.autocall_barriers.is_empty()
        || s.redemption_bonuses.is_empty()
        || s.coupon_barriers.is_empty()
        || s.coupon_rates.is_empty()
    {
        return Err("dimension mismatch".into());
    }
    Ok(n)
}

pub fn price_worst_of_autocallable<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    np: usize,
    seed: u64,
) -> Result<T, String> {
    TapeScope::rollback_on_err(|| {
        let n = validate_dimensions(s)?;
        let l = chol(&s.correlation)?;
        let m = s.observation_times.len();
        let mut drift_dt = vec![T::zero(); m * n];
        let mut vol_sqrt_dt = vec![T::zero(); m * n];
        let mut dfs = Vec::with_capacity(m);
        let mut prev = 0.0;
        for &time in &s.observation_times {
            let dt = (time - prev).max(1e-12);
            // Keep the per-asset drift and diffusion terms in the same operation
            // order as the path loop while moving their invariant work outside it.
            for i in 0..n {
                drift_dt[dfs.len() * n + i] =
                    (s.rate - s.divs[i] - s.vols[i] * s.vols[i] * 0.5) * T::from_f64(dt);
                vol_sqrt_dt[dfs.len() * n + i] = s.vols[i] * T::from_f64(dt.sqrt());
            }
            dfs.push((-s.rate * T::from_f64(time)).exp());
            prev = time;
        }
        let mut total = T::zero();
        let inv_refs: Vec<T> = s
            .spots
            .iter()
            .map(|z| T::from_f64(1.0 / ref_spot(z.val())))
            .collect();
        let mut x = s.spots.clone();
        let mut uniforms = vec![0.0; n];
        let mut z = vec![T::zero(); n];
        let mut rel = vec![T::zero(); n];
        for p in 0..np.max(1) {
            x.clone_from_slice(&s.spots);
            let mut alive = T::one();
            let mut mem = T::zero();
            let mut pv = T::zero();
            let mut ki = T::zero();
            let mut rng = seed.wrapping_add(p as u64);
            let mut worst = T::zero();
            for (k, _) in s.observation_times.iter().enumerate() {
                for value in &mut uniforms {
                    *value = nrm(&mut rng);
                }
                z.fill(T::zero());
                for i in 0..n {
                    for j in 0..=i {
                        z[i] += l[i * n + j] * T::from_f64(uniforms[j]);
                    }
                }
                for i in 0..n {
                    x[i] *= (drift_dt[k * n + i] + vol_sqrt_dt[k * n + i] * z[i]).exp();
                }
                for (i, (slot, &xi)) in rel.iter_mut().zip(&x).enumerate() {
                    *slot = xi * inv_refs[i];
                }
                worst = smooth_min_slice(&rel, s.smooth_min_temp);
                let w = worst;
                let call = w.smooth_heaviside_c2(
                    s.autocall_barriers[k.min(s.autocall_barriers.len() - 1)],
                    s.smoothing_half_width,
                );
                let cp = w.smooth_heaviside_c2(
                    s.coupon_barriers[k.min(s.coupon_barriers.len() - 1)],
                    s.smoothing_half_width,
                );
                let cpn = s.coupon_rates[k.min(s.coupon_rates.len() - 1)] + mem;
                pv += alive * dfs[k] * cp * cpn;
                if s.memory_coupon {
                    mem = (T::one() - cp) * cpn;
                } else {
                    mem = T::zero();
                }
                pv += alive
                    * dfs[k]
                    * call
                    * (T::one() + s.redemption_bonuses[k.min(s.redemption_bonuses.len() - 1)]);
                alive *= T::one() - call;
                let hit = s
                    .knock_in_barrier
                    .smooth_heaviside_c2(w, s.smoothing_half_width);
                if s.observe_ki_all_dates {
                    ki = ki + (T::one() - ki) * hit;
                } else {
                    ki = hit;
                }
            }
            pv += alive * dfs[m - 1] * (T::one() - ki * (s.put_strike - worst).max_val(T::zero()));
            pv *= s.notional;
            total += pv;
        }
        Ok(total / np.max(1) as f64)
    })
}

pub fn price_worst_of_autocallable_aad(
    s: &WorstOfAutocallableSpec<f64>,
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, String> {
    type D = ql_ad::Dual<16>;
    let n = validate_dimensions(s)?;
    let m = s.observation_times.len();
    let total_lanes = 2 * n + 1 + n * (n - 1) / 2;
    let inv_refs: Vec<D> = s
        .spots
        .iter()
        .map(|&v| D::from_f64(1.0 / ref_spot(v)))
        .collect();
    let n_paths = np.max(1);
    let n_bins = bins.clamp(1, n_paths);
    let t_last = *s.observation_times.last().unwrap();
    let mut all_d = vec![0.0; total_lanes];
    let mut price = 0.0;
    let mut stderr = 0.0;
    let mut call_probs = vec![0.0; m];
    let mut expected_life = 0.0;
    let mut bin_cega = vec![0.0; n_bins * n * n];
    let mut bin_counts = vec![0usize; n_bins];
    let mut spots = vec![D::from_f64(0.0); n];
    let mut vols = vec![D::from_f64(0.0); n];
    let mut corr = vec![D::from_f64(0.0); n * n];
    let mut l = vec![D::from_f64(0.0); n * n];
    let mut drift_dt = vec![D::from_f64(0.0); m * n];
    let mut vol_sqrt_dt = vec![D::from_f64(0.0); m * n];
    let mut dfs = vec![D::from_f64(0.0); m];
    let mut x = vec![D::from_f64(0.0); n];
    let mut uniforms = vec![0.0; n];
    let mut z = vec![D::from_f64(0.0); n];
    let mut rel = vec![D::from_f64(0.0); n];
    for chunk_base in (0..total_lanes).step_by(16) {
        let mk = |v: f64, g: Option<usize>| {
            let mut d = [0.0; 16];
            if let Some(idx) = g
                && idx >= chunk_base
                && idx < chunk_base + 16
            {
                d[idx - chunk_base] = 1.0;
            }
            D { val: v, d }
        };
        for (i, &v) in s.spots.iter().enumerate() {
            spots[i] = mk(v, Some(i));
        }
        for (i, &v) in s.vols.iter().enumerate() {
            vols[i] = mk(v, Some(n + i));
        }
        let rate = mk(s.rate, Some(2 * n));
        for i in 0..n {
            for j in 0..n {
                corr[i * n + j] = mk(s.correlation[i][j], None);
            }
        }
        let mut g_idx = 2 * n + 1;
        for i in 0..n {
            for j in 0..i {
                corr[i * n + j] = mk(s.correlation[i][j], Some(g_idx));
                corr[j * n + i] = corr[i * n + j];
                g_idx += 1;
            }
        }
        chol_flat_into(&corr, n, &mut l)?;
        let mut prev = 0.0;
        for (k, &time) in s.observation_times.iter().enumerate() {
            let dt = (time - prev).max(1e-12);
            for i in 0..n {
                let div_i = D::from_f64(s.divs[i]);
                drift_dt[k * n + i] = (rate - div_i - vols[i] * vols[i] * 0.5) * dt;
                vol_sqrt_dt[k * n + i] = vols[i] * D::from_f64(dt.sqrt());
            }
            dfs[k] = (-rate * D::from_f64(time)).exp();
            prev = time;
        }
        let mut total = D::from_f64(0.0);
        let mut sum_sq = 0.0;
        let mut exp_life = 0.0;
        for p in 0..n_paths {
            x.clone_from_slice(&spots);
            let mut alive = D::from_f64(1.0);
            let mut mem = D::from_f64(0.0);
            let mut pv = D::from_f64(0.0);
            let mut ki = D::from_f64(0.0);
            let mut rng = seed.wrapping_add(p as u64);
            let mut worst = D::from_f64(0.0);
            for (k, &time) in s.observation_times.iter().enumerate() {
                for value in &mut uniforms {
                    *value = nrm(&mut rng);
                }
                z.fill(D::from_f64(0.0));
                for i in 0..n {
                    for j in 0..=i {
                        z[i] += l[i * n + j] * D::from_f64(uniforms[j]);
                    }
                }
                for i in 0..n {
                    x[i] *= (drift_dt[k * n + i] + vol_sqrt_dt[k * n + i] * z[i]).exp();
                }
                for (i, (slot, &xi)) in rel.iter_mut().zip(&x).enumerate() {
                    *slot = xi * inv_refs[i];
                }
                worst = smooth_min_slice(&rel, s.smooth_min_temp);
                let w = worst;
                let call = w.smooth_heaviside_c2(
                    D::from_f64(s.autocall_barriers[k.min(s.autocall_barriers.len() - 1)]),
                    s.smoothing_half_width,
                );
                let cp = w.smooth_heaviside_c2(
                    D::from_f64(s.coupon_barriers[k.min(s.coupon_barriers.len() - 1)]),
                    s.smoothing_half_width,
                );
                let cpn = D::from_f64(s.coupon_rates[k.min(s.coupon_rates.len() - 1)]) + mem;
                let df = dfs[k];
                pv += alive * df * cp * cpn;
                if s.memory_coupon {
                    mem = (D::from_f64(1.0) - cp) * cpn;
                } else {
                    mem = D::from_f64(0.0);
                }
                if chunk_base == 0 {
                    let trig = (alive * call).val();
                    call_probs[k] += trig;
                    exp_life += trig * time;
                }
                pv += alive
                    * df
                    * (D::from_f64(
                        1.0 + s.redemption_bonuses[k.min(s.redemption_bonuses.len() - 1)],
                    ))
                    * call;
                alive *= D::from_f64(1.0) - call;
                let hit =
                    D::from_f64(s.knock_in_barrier).smooth_heaviside_c2(w, s.smoothing_half_width);
                if s.observe_ki_all_dates {
                    ki = ki + (D::from_f64(1.0) - ki) * hit;
                } else {
                    ki = hit;
                }
            }
            if chunk_base == 0 {
                exp_life += alive.val() * t_last;
            }
            pv += alive
                * dfs[m - 1]
                * (D::from_f64(1.0)
                    - ki * (D::from_f64(s.put_strike) - worst).max_val(D::from_f64(0.0)));
            pv *= D::from_f64(s.notional);
            total += pv;
            let b = p * n_bins / n_paths;
            if chunk_base == 0 {
                sum_sq += pv.val * pv.val;
                bin_counts[b] += 1;
            }
            for i in 0..n {
                for j in 0..i {
                    let g_q = 2 * n + 1 + i * (i - 1) / 2 + j;
                    if g_q >= chunk_base && g_q < chunk_base + 16 {
                        let d_val = pv.d[g_q - chunk_base];
                        bin_cega[(b * n + i) * n + j] += d_val;
                        bin_cega[(b * n + j) * n + i] += d_val;
                    }
                }
            }
        }
        let inv_n = 1.0 / n_paths as f64;
        let out = total * inv_n;
        if chunk_base == 0 {
            price = out.val;
            let var = (sum_sq * inv_n - out.val * out.val).max(0.0);
            stderr = (var / n_paths as f64).sqrt();
            for prob in &mut call_probs {
                *prob *= inv_n;
            }
            expected_life = exp_life * inv_n;
        }
        for offset in 0..16 {
            if chunk_base + offset < total_lanes {
                all_d[chunk_base + offset] = out.d[offset];
            }
        }
    }
    let mut c = vec![vec![0.0; n]; n];
    let mut c_err = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..i {
            let g_q = 2 * n + 1 + i * (i - 1) / 2 + j;
            c[i][j] = all_d[g_q];
            c[j][i] = all_d[g_q];
            if n_bins > 1 {
                let means: Vec<f64> = (0..n_bins)
                    .filter(|&b| bin_counts[b] > 0)
                    .map(|b| bin_cega[(b * n + i) * n + j] / bin_counts[b] as f64)
                    .collect();
                let bm = means.iter().sum::<f64>() / means.len() as f64;
                let bv = means.iter().map(|&x| (x - bm) * (x - bm)).sum::<f64>()
                    / (means.len() * (means.len() - 1).max(1)) as f64;
                c_err[i][j] = bv.sqrt();
                c_err[j][i] = c_err[i][j];
            }
        }
    }
    Ok(AutocallableRiskReport {
        price,
        stderr,
        autocall_probabilities: call_probs,
        expected_life,
        spot_deltas: all_d[0..n].to_vec(),
        vegas: all_d[n..(2 * n)].to_vec(),
        rate_rho: all_d[2 * n],
        corr_cega: c,
        corr_cega_stderr: c_err,
    })
}

pub fn price_worst_of_autocallable_typed<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    np: usize,
    seed: u64,
) -> Result<T, AutocallableError> {
    price_worst_of_autocallable(s, np, seed).map_err(AutocallableError::InvalidInput)
}

pub fn price_worst_of_autocallable_aad_typed(
    s: &WorstOfAutocallableSpec<f64>,
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, AutocallableError> {
    price_worst_of_autocallable_aad(s, np, bins, seed).map_err(AutocallableError::InvalidInput)
}

fn validate_checked_autocallable<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    paths: usize,
) -> Result<(), String> {
    let n = validate_dimensions(s)?;
    let m = s.observation_times.len();
    if paths == 0
        || !s.smoothing_half_width.is_finite()
        || s.smoothing_half_width < 0.0
        || !s.smooth_min_temp.is_finite()
        || s.smooth_min_temp < 0.0
        || s.observation_times
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0)
        || s.observation_times.windows(2).any(|w| w[1] <= w[0])
        || [s.notional, s.rate, s.knock_in_barrier, s.put_strike]
            .iter()
            .any(|x| !x.all_lanes_finite())
        || s.notional.val() < 0.0
        || s.knock_in_barrier.val() < 0.0
        || s.put_strike.val() < 0.0
        || s.spots
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
        || s.vols
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
        || s.divs.iter().any(|x| !x.all_lanes_finite())
        || [
            &s.autocall_barriers,
            &s.redemption_bonuses,
            &s.coupon_barriers,
            &s.coupon_rates,
        ]
        .iter()
        .any(|xs| xs.len() != m || xs.iter().any(|x| !x.all_lanes_finite()))
    {
        return Err("invalid autocallable inputs".into());
    }
    for i in 0..n {
        if s.correlation[i][i].val() != 1.0 {
            return Err("correlation diagonal must be one".into());
        }
        for j in 0..n {
            let x = s.correlation[i][j];
            if !x.all_lanes_finite() || x.val().abs() > 1.0 || x.val() != s.correlation[j][i].val()
            {
                return Err("finite symmetric correlation required".into());
            }
        }
    }
    if chol(&s.correlation)?.iter().any(|x| !x.all_lanes_finite()) {
        return Err("non-finite correlation factor".into());
    }
    Ok(())
}

/// Strict service boundary. Correlation tangents follow the legacy lower-triangle extension.
pub fn try_price_worst_of_autocallable<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    paths: usize,
    seed: u64,
) -> Result<T, String> {
    TapeScope::rollback_on_err(|| {
        validate_checked_autocallable(s, paths)?;
        let price = price_worst_of_autocallable(s, paths, seed)?;
        if !price.all_lanes_finite() {
            return Err("non-finite autocallable price".into());
        }
        Ok(price)
    })
}

/// Strict counterpart of the legacy symmetric-correlation AAD report.
pub fn try_price_worst_of_autocallable_aad(
    s: &WorstOfAutocallableSpec<f64>,
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, String> {
    validate_checked_autocallable(s, paths)?;
    if bins == 0 {
        return Err("positive bin count required".into());
    }
    price_worst_of_autocallable_aad(s, paths, bins, seed)
}
