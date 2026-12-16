use crate::PhiloxRng;
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
#[derive(Clone, Debug, PartialEq)]
pub struct ExerciseBoundaryPolicy {
    pub coeffs: Vec<Vec<f64>>,
    pub spot_scale: f64,
    pub in_sample_continuation: f64,
    pub is_call: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AmcEngine {
    pub n_calibration_paths: usize,
    pub n_valuation_paths: usize,
    pub n_steps: usize,
    pub basis_degree: usize,
    pub seed: u64,
}
fn basis_into(x: f64, d: usize, b: &mut [f64]) {
    debug_assert_eq!(b.len(), d + 1);
    b[0] = 1.;
    if d > 0 {
        b[1] = x;
    }
    for k in 2..=d {
        b[k] = 2. * x * b[k - 1] - b[k - 2];
    }
}
fn intrinsic(s: f64, k: f64, call: bool) -> f64 {
    if call {
        (s - k).max(0.)
    } else {
        (k - s).max(0.)
    }
}
impl AmcEngine {
    pub fn calibrate_policy(
        &self,
        strike: f64,
        spot: f64,
        vol: f64,
        rate: f64,
        expiry: f64,
        is_call: bool,
    ) -> ExerciseBoundaryPolicy {
        if strike.abs() < 1e-12 {
            let in_sample_continuation = if is_call { spot.max(0.0) } else { 0.0 };
            return ExerciseBoundaryPolicy {
                coeffs: vec![Vec::new(); self.n_steps.max(1)],
                spot_scale: spot.max(1.0),
                in_sample_continuation,
                is_call,
            };
        }
        self.calibrate_policy_with_div(strike, spot, vol, rate, 0.0, expiry, is_call)
    }

    /// Calibrate a Longstaff--Schwartz policy under a continuous dividend
    /// yield.  The policy basis is unchanged; only the risk-neutral drift is
    /// shifted from `rate` to `rate-div`.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_policy_with_div(
        &self,
        strike: f64,
        spot: f64,
        vol: f64,
        rate: f64,
        div: f64,
        expiry: f64,
        is_call: bool,
    ) -> ExerciseBoundaryPolicy {
        if strike.abs() < 1e-12 {
            let in_sample_continuation = if is_call {
                spot.max(0.0) * (-div * expiry).exp()
            } else {
                0.0
            };
            return ExerciseBoundaryPolicy {
                coeffs: vec![Vec::new(); self.n_steps.max(1)],
                spot_scale: spot.max(1.0),
                in_sample_continuation,
                is_call,
            };
        }
        let n = self.n_steps.max(1);
        let paths = self.n_calibration_paths.max(self.basis_degree + 2);
        let dt = expiry / n as f64;
        let mut s = vec![0.; paths * (n + 1)];
        let mut b_scratch = vec![0.; self.basis_degree + 1];
        let rng = PhiloxRng::new(self.seed);
        let drift_dt = (rate - div - 0.5 * vol * vol) * dt;
        let vol_sqrt_dt = vol * dt.sqrt();
        let df_step = (-rate * dt).exp();
        for p in 0..paths {
            let base = p * (n + 1);
            s[base] = spot;
            for j in 0..n {
                let z = rng.normal4(p as u64, j as u32)[0];
                s[base + j + 1] = s[base + j] * (drift_dt + vol_sqrt_dt * z).exp();
            }
        }
        let mut cf = (0..paths)
            .map(|p| intrinsic(s[p * (n + 1) + n], strike, is_call))
            .collect::<Vec<_>>();
        let mut coeffs = vec![Vec::new(); n];
        let mut itm = Vec::with_capacity(paths);
        for j in (1..n).rev() {
            for x in &mut cf {
                *x *= df_step;
            }
            itm.clear();
            itm.extend((0..paths).filter_map(|p| {
                let g = intrinsic(s[p * (n + 1) + j], strike, is_call);
                (g > 0.).then_some((p, g))
            }));
            if itm.len() > self.basis_degree + 1 {
                let mut a = DMatrix::zeros(itm.len(), self.basis_degree + 1);
                let mut y = DVector::zeros(itm.len());
                for (r, &(p, _)) in itm.iter().enumerate() {
                    basis_into(
                        s[p * (n + 1) + j] / strike - 1.,
                        self.basis_degree,
                        &mut b_scratch,
                    );
                    for c in 0..b_scratch.len() {
                        a[(r, c)] = b_scratch[c];
                    }
                    y[r] = cf[p];
                }
                if let Ok(beta) = a.svd(true, true).solve(&y, 1e-10)
                    && beta.iter().all(|w| w.is_finite())
                {
                    coeffs[j] = beta.iter().copied().collect();
                    for &(p, g) in &itm {
                        basis_into(
                            s[p * (n + 1) + j] / strike - 1.,
                            self.basis_degree,
                            &mut b_scratch,
                        );
                        let cont = (0..=self.basis_degree)
                            .map(|c| coeffs[j][c] * b_scratch[c])
                            .sum::<f64>();
                        if g >= cont {
                            cf[p] = g;
                        }
                    }
                }
            }
        }
        let in_sample_continuation = cf.iter().sum::<f64>() * df_step / (paths as f64);
        ExerciseBoundaryPolicy {
            coeffs,
            spot_scale: spot.max(strike),
            in_sample_continuation,
            is_call,
        }
    }

    pub fn calibrate_put_policy_with_div(
        &self,
        strike: f64,
        spot: f64,
        vol: f64,
        rate: f64,
        div: f64,
        expiry: f64,
    ) -> ExerciseBoundaryPolicy {
        self.calibrate_policy_with_div(strike, spot, vol, rate, div, expiry, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_policy(
        &self,
        policy: &ExerciseBoundaryPolicy,
        strike: f64,
        spot: f64,
        vol: f64,
        rate: f64,
        expiry: f64,
        is_call: bool,
    ) -> (f64, f64) {
        self.price_with_policy_and_div(policy, strike, spot, vol, rate, 0.0, expiry, is_call)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_with_policy_and_div(
        &self,
        policy: &ExerciseBoundaryPolicy,
        strike: f64,
        spot: f64,
        vol: f64,
        rate: f64,
        div: f64,
        expiry: f64,
        is_call: bool,
    ) -> (f64, f64) {
        let immediate = intrinsic(spot, strike, is_call);
        if immediate > 0.0 && immediate >= policy.in_sample_continuation {
            return (immediate, 0.0);
        }
        let n = self.n_steps.max(1);
        let dt = expiry / n as f64;
        let rng = PhiloxRng::new(self.seed + 1_000_000);
        let mut b_scratch = vec![0.; self.basis_degree + 1];
        let drift_dt = (rate - div - 0.5 * vol * vol) * dt;
        let vol_sqrt_dt = vol * dt.sqrt();
        let mut dfs = vec![1.0; n + 1];
        for (j, df) in dfs.iter_mut().enumerate().skip(1) {
            *df = (-rate * j as f64 * dt).exp();
        }
        dfs[n] = (-rate * expiry).exp();
        let mut sum = 0.;
        let mut ss = 0.;
        let n_paths_f = self.n_valuation_paths.max(1) as f64;
        for p in 0..self.n_valuation_paths.max(1) {
            let mut s = spot;
            let mut payoff = None;
            for j in 1..=n {
                let z = rng.normal4(p as u64, j as u32)[0];
                s *= (drift_dt + vol_sqrt_dt * z).exp();
                let g = intrinsic(s, strike, is_call);
                let coeffs = policy.coeffs.get(j).map(Vec::as_slice).unwrap_or(&[]);
                if j < n && !coeffs.is_empty() && g > 0. {
                    basis_into(s / strike - 1., self.basis_degree, &mut b_scratch);
                    let c = coeffs
                        .iter()
                        .zip(b_scratch.iter())
                        .map(|(x, y)| x * y)
                        .sum::<f64>();
                    if g >= c {
                        payoff = Some(g * dfs[j]);
                        break;
                    }
                }
                if j == n {
                    payoff = Some(g * dfs[n]);
                }
            }
            let x = payoff.unwrap_or(0.);
            sum += x;
            ss += x * x;
        }
        let mean = sum / n_paths_f;
        let se = ((ss / n_paths_f - mean * mean).max(0.) / n_paths_f).sqrt();
        (mean, se)
    }

    /// Pathwise AD valuation with a frozen exercise policy.  The stopping
    /// decision is deliberately made on primal values (the envelope theorem),
    /// while the discounted payoff remains in the generic AD domain.
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_policy_ad<T: Real>(
        &self,
        policy: &ExerciseBoundaryPolicy,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
    ) -> T {
        self.price_with_policy_ad_and_div(
            policy,
            spot,
            strike,
            rate,
            div,
            vol,
            expiry,
            policy.is_call,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_with_policy_ad_and_div<T: Real>(
        &self,
        policy: &ExerciseBoundaryPolicy,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        let immediate = if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
        if immediate.val() > 0.0 && immediate.val() >= policy.in_sample_continuation {
            return immediate;
        }
        let n = self.n_steps.max(1);
        let dt = expiry / T::from_f64(n as f64);
        let rng = PhiloxRng::new(self.seed + 1_000_000);
        let mut b_scratch = vec![0.; self.basis_degree + 1];
        let drift_dt = (rate - div - vol * vol * 0.5) * dt;
        let vol_sqrt_dt = vol * dt.sqrt();
        let mut dfs = vec![T::one(); n + 1];
        for (j, df) in dfs.iter_mut().enumerate().skip(1) {
            *df = (-rate * (j as f64) * dt).exp();
        }
        dfs[n] = (-rate * expiry).exp();
        let mut total = T::zero();
        for p in 0..self.n_valuation_paths.max(1) {
            let mut s = spot;
            let mut payoff = T::zero();
            for (j, &df) in dfs.iter().enumerate().skip(1) {
                let z = rng.normal4(p as u64, j as u32)[0];
                s *= (drift_dt + vol_sqrt_dt * z).exp();
                let exercise = if is_call {
                    (s - strike).max_val(T::zero())
                } else {
                    (strike - s).max_val(T::zero())
                };
                let coeffs = policy.coeffs.get(j).map(Vec::as_slice).unwrap_or(&[]);
                let cont = if j < n && !coeffs.is_empty() {
                    let x = s.val() / strike.val() - 1.0;
                    basis_into(x, self.basis_degree, &mut b_scratch);
                    coeffs
                        .iter()
                        .zip(b_scratch.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                } else {
                    f64::INFINITY
                };
                let ex_val = exercise.val();
                if j == n || (ex_val >= cont && ex_val > 0.0) {
                    payoff = exercise * df;
                    break;
                }
            }
            total += payoff;
        }
        total / self.n_valuation_paths.max(1) as f64
    }
    pub fn price_american(
        &self,
        strike: f64,
        spot: f64,
        vol: f64,
        rate: f64,
        expiry: f64,
        is_call: bool,
    ) -> (f64, f64) {
        let p = self.calibrate_policy(strike, spot, vol, rate, expiry, is_call);
        self.price_with_policy(&p, strike, spot, vol, rate, expiry, is_call)
    }
}
