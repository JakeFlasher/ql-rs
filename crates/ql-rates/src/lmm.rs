use crate::market_model::accrual_factor;
use ql_ad::Real;
use ql_math::sample_moments::OrderedSum;
use ql_mc::PhiloxRng;

#[derive(Clone, Debug, PartialEq)]
pub struct ForwardMarketModel<T: Real> {
    pub tenor_times: Vec<f64>,
    pub initial_forwards: Vec<T>,
    pub initial_df_t0: T,
    pub displacements: Vec<T>,
    pub volatilities: Vec<T>,
    pub corr_decay: f64,
    pub corr_floor: f64,
    /// Approximate compounded RFRs with full volatility until accrual starts,
    /// then linear decay to zero by the end of each period.
    pub backward_looking_rfr: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TarnSpec<T: Real> {
    pub notional: T,
    pub target_coupon: T,
    pub fixed_rate: T,
    pub gearing: T,
    pub coupon_floor: T,
    pub coupon_cap: T,
    /// Target transition half-width in accrued coupon units. Zero selects exact redemption.
    pub smoothing_eps: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CallableRangeAccrualSpec<T: Real> {
    pub notional: T,
    pub coupon_rate: T,
    pub lower_bound: T,
    pub upper_bound: T,
    pub call_period_indices: Vec<usize>,
    /// Rate transition half-width. Zero selects the exact range [lower, upper).
    pub smoothing_eps: f64,
}
impl<T: Real> ForwardMarketModel<T> {
    pub fn discount_factor_0(&self, period_idx: usize) -> T {
        let i = period_idx
            .min(self.initial_forwards.len())
            .min(self.tenor_times.len().saturating_sub(1));
        let mut df = self.initial_df_t0;
        for j in 0..i {
            let tau = self.tenor_times[j + 1] - self.tenor_times[j];
            df /= accrual_factor(self.initial_forwards[j], tau);
        }
        df
    }

    fn corr_chol(&self) -> Vec<f64> {
        let m = self
            .initial_forwards
            .len()
            .min(self.tenor_times.len().saturating_sub(1));
        let floor = self.corr_floor.clamp(0.0, 1.0);
        let decay = self.corr_decay.max(0.0);
        let mut l = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                let ti = self.tenor_times.get(i).copied().unwrap_or(i as f64);
                let tj = self.tenor_times.get(j).copied().unwrap_or(j as f64);
                let c = if i == j {
                    1.0
                } else {
                    floor + (1.0 - floor) * (-decay * (ti - tj).abs()).exp()
                };
                let mut s = c;
                for k in 0..j {
                    s -= l[i * m + k] * l[j * m + k];
                }
                l[i * m + j] = if i == j {
                    s.max(0.0).sqrt()
                } else if l[j * m + j] == 0. {
                    0.
                } else {
                    s / l[j * m + j]
                };
            }
        }
        l
    }

    fn for_each_terminal_path<F>(&self, n_paths: usize, seed: u64, mut visit: F)
    where
        F: FnMut(&[T], &[T], &[f64]),
    {
        let m = self
            .initial_forwards
            .len()
            .min(self.tenor_times.len().saturating_sub(1));
        if m == 0 {
            return;
        }
        let l = self.corr_chol();
        let rng = PhiloxRng::new(seed);
        let df_terminal = self.discount_factor_0(m);
        let in_arrears = usize::from(self.backward_looking_rfr);
        let taus: Vec<f64> = (0..m)
            .map(|i| self.tenor_times[i + 1] - self.tenor_times[i])
            .collect();
        let disps: Vec<T> = (0..m)
            .map(|i| self.displacements.get(i).copied().unwrap_or(T::zero()))
            .collect();
        // Deterministic rates stay at their initial value, including negative
        // fixings. A zero volatility with a live sensitivity still needs its shock.
        let vols: Vec<_> = (0..m)
            .map(|i| {
                self.volatilities
                    .get(i)
                    .copied()
                    .filter(|v| v.val() != 0.0 || v.has_nonzero_derivative_lanes())
            })
            .collect();
        let gross = |i: usize, rate: T| {
            let g = accrual_factor(rate, taus[i]);
            if g.val() <= 0. { T::from_f64(1e-6) } else { g }
        };
        let loading = |i: usize, rate: T, vol: T| (rate + disps[i]) * vol / gross(i, rate);
        let advance = |i: usize, rate: T, inc: T| {
            let shifted = rate + disps[i];
            if shifted.val() >= 0. && inc.val().abs() <= 0.5 {
                rate + shifted * inc.exp_m1()
            } else {
                shifted.max_val(T::zero()) * inc.exp() - disps[i]
            }
        };
        let mut tau_rho = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                let mut rho_ij = 0.0;
                for k in 0..=j {
                    rho_ij += l[i * m + k] * l[j * m + k];
                }
                tau_rho[i * m + j] = taus[j] * rho_ij;
                if j != i {
                    tau_rho[j * m + i] = taus[i] * rho_ij;
                }
            }
        }
        let mut f = vec![T::zero(); m];
        let mut z_raw = vec![0.0; m];
        let mut z = vec![0.0; m];
        let mut g_pred = vec![T::zero(); m];
        let mut g_corr = vec![T::zero(); m];
        let mut drift0 = vec![T::zero(); m];
        let mut numeraire_dfs = vec![T::zero(); m];
        for p in 0..n_paths.max(1) {
            f.copy_from_slice(&self.initial_forwards[..m]);
            let mut prev_t = 0.0;
            for (step, &time) in self.tenor_times.iter().take(m + in_arrears).enumerate() {
                let t = time.max(prev_t);
                let dt = t - prev_t;
                prev_t = t;
                if dt <= 0. {
                    continue;
                }
                let sqrt_dt = dt.sqrt();
                let first = step.saturating_sub(in_arrears);
                let mut bridge = 0.0;
                for (j, value) in z_raw.iter_mut().enumerate() {
                    let normals = rng.normal4(p as u64, (step * m + j) as u32);
                    *value = normals[0];
                    if j == first {
                        bridge = normals[2];
                    }
                }
                for i in first..m {
                    let mut acc = 0.0;
                    for j in 0..=i {
                        acc += l[i * m + j] * z_raw[j];
                    }
                    z[i] = acc;
                }
                for j in (first + 1)..m {
                    if let Some(vj) = vols[j] {
                        g_pred[j] = loading(j, f[j], vj);
                    }
                }
                for i in first..m {
                    let Some(vi) = vols[i] else { continue };
                    let mut mu = T::zero();
                    for j in (i + 1)..m {
                        mu -= g_pred[j] * tau_rho[i * m + j];
                    }
                    drift0[i] = mu * vi;
                    // Only later forwards enter the terminal-measure drift.
                    if i > first {
                        let predicted = advance(
                            i,
                            f[i],
                            (drift0[i] - vi * vi * 0.5) * dt + vi * (sqrt_dt * z[i]),
                        );
                        g_corr[i] = loading(i, predicted, vi);
                    }
                }
                for i in first..m {
                    let Some(vi) = vols[i] else { continue };
                    let mut mu1 = T::zero();
                    for j in (i + 1)..m {
                        mu1 -= g_corr[j] * tau_rho[i * m + j];
                    }
                    let drift = (drift0[i] + mu1 * vi) * 0.5;
                    let (log_drift, shock) = if i < step {
                        // Linear decay gives half the covariance with later rates
                        // and one third of the variance. The bridge supplies the
                        // independent residual. A period in progress starts below 1.
                        let w = dt / taus[i];
                        (
                            drift * (0.5 * w) - vi * vi * (w * w / 6.0),
                            w * (0.5 * z[i] + bridge / 12.0_f64.sqrt()),
                        )
                    } else {
                        (drift - vi * vi * 0.5, z[i])
                    };
                    f[i] = advance(i, f[i], log_drift * dt + vi * (sqrt_dt * shock));
                }
            }
            let mut acc = df_terminal;
            for i in (0..m).rev() {
                numeraire_dfs[i] = acc;
                acc *= gross(i, f[i]);
            }
            visit(&f, &numeraire_dfs, &taus);
        }
    }

    pub fn price_caplet_mc(&self, period_idx: usize, strike: T, n_paths: usize, seed: u64) -> T {
        if period_idx >= self.initial_forwards.len() || self.tenor_times.len() < period_idx + 2 {
            return T::zero();
        }
        let mut sum = T::zero();
        let mut count = 0usize;
        self.for_each_terminal_path(n_paths, seed, |f, dfs, taus| {
            sum += (f[period_idx] - strike).max_val(T::zero()) * taus[period_idx] * dfs[period_idx];
            count += 1;
        });
        sum / count as f64
    }

    pub fn price_tarn_mc(&self, spec: &TarnSpec<T>, n_paths: usize, seed: u64) -> T {
        let m = self
            .initial_forwards
            .len()
            .min(self.tenor_times.len().saturating_sub(1));
        if m == 0 {
            return T::zero();
        }
        let eps = spec.smoothing_eps.max(0.);
        let mut total = T::zero();
        let mut count = 0usize;
        self.for_each_terminal_path(n_paths, seed, |f, dfs, taus| {
            let mut accrued = OrderedSum::<T>::default();
            let mut pv = T::zero();
            for i in 0..m {
                // Subtract the balance before folding in the low part. A
                // rounded balance can equal the target just before a hit.
                let (balance, residual) = accrued.split_value();
                let remaining = (spec.target_coupon - balance) - residual;
                if remaining.val() <= 0. {
                    break;
                }
                let tau = taus[i];
                let c = (spec.fixed_rate - spec.gearing * f[i])
                    .max_val(spec.coupon_floor)
                    .min_val(spec.coupon_cap);
                let gate = remaining.smooth_heaviside_c2(T::zero(), eps);
                let period_cpn = c * tau;
                let paid = period_cpn.min_val(remaining) * gate;
                pv += paid * dfs[i];
                accrued.add(period_cpn);
            }
            total += pv * spec.notional;
            count += 1;
        });
        total / count as f64
    }

    pub fn price_callable_range_accrual_mc(
        &self,
        spec: &CallableRangeAccrualSpec<T>,
        n_paths: usize,
        seed: u64,
    ) -> T {
        let m = self
            .initial_forwards
            .len()
            .min(self.tenor_times.len().saturating_sub(1));
        if m == 0 {
            return T::zero();
        }
        let np = n_paths.max(1);
        let eps = spec.smoothing_eps.max(0.);
        let mut cf = vec![T::zero(); np * m];
        let mut f_vals = vec![0.0; np * m];
        let mut path = 0usize;
        self.for_each_terminal_path(n_paths, seed, |f, dfs, taus| {
            for i in 0..m {
                let ind = f[i].smooth_heaviside_c2(spec.lower_bound, eps)
                    * (T::one() - f[i].smooth_heaviside_c2(spec.upper_bound, eps));
                let tau = taus[i];
                cf[path * m + i] = spec.notional * spec.coupon_rate * tau * ind * dfs[i];
                f_vals[path * m + i] = f[i].val();
            }
            path += 1;
        });
        let mut cont: Vec<T> = (0..np).map(|p| cf[p * m + m - 1]).collect();
        for i in (0..(m - 1)).rev() {
            if spec.call_period_indices.contains(&(i + 1)) {
                let f_mean = (0..np).map(|p| f_vals[p * m + i]).sum::<f64>() / np as f64;
                let y_mean = cont.iter().map(|v| v.val()).sum::<f64>() / np as f64;
                let mut cov = 0.0;
                let mut var = 1e-12;
                for p in 0..np {
                    let dx = f_vals[p * m + i] - f_mean;
                    cov += dx * (cont[p].val() - y_mean);
                    var += dx * dx;
                }
                let beta = cov / var;
                let rem_tau = self.tenor_times[m] - self.tenor_times[i + 1];
                let call_threshold =
                    (spec.notional * spec.coupon_rate * T::from_f64(0.5 * rem_tau))
                        * self.discount_factor_0(i + 1);
                for p in 0..np {
                    let expected_cont = y_mean + beta * (f_vals[p * m + i] - f_mean);
                    if expected_cont > call_threshold.val() {
                        cont[p] = call_threshold;
                    }
                }
            }
            for p in 0..np {
                cont[p] += cf[p * m + i];
            }
        }
        cont.into_iter().fold(T::zero(), |a, z| a + z) / np as f64
    }
}

pub fn price_tarn_lmm<T: Real>(
    m: &ForwardMarketModel<T>,
    s: &TarnSpec<T>,
    np: usize,
    seed: u64,
) -> T {
    m.price_tarn_mc(s, np, seed)
}

pub fn price_callable_range_accrual_lmm<T: Real>(
    m: &ForwardMarketModel<T>,
    s: &CallableRangeAccrualSpec<T>,
    np: usize,
    seed: u64,
) -> T {
    m.price_callable_range_accrual_mc(s, np, seed)
}
