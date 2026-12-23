use crate::{
    PhiloxRng,
    paths::{PayoffSum, intrinsic, population_estimate},
};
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
impl AmcEngine {
    fn valuation_rng(&self) -> PhiloxRng {
        PhiloxRng::new(self.seed.wrapping_add(1_000_000))
    }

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
        let mut continuation = PayoffSum::new();
        for payoff in cf {
            continuation.add(payoff);
        }
        let in_sample_continuation = continuation.finish(|sum| sum * df_step / paths as f64);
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
        let (cont_val, cont_se) = population_estimate(
            self.discounted_payoffs(policy, spot, strike, rate, div, vol, expiry, is_call),
        );
        if policy.in_sample_continuation != f64::INFINITY
            && immediate > 0.0
            && immediate >= cont_val
        {
            return (immediate, 0.0);
        }
        (cont_val, cont_se)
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
        let immediate = intrinsic(spot, strike, is_call);
        let payoffs =
            self.discounted_payoffs(policy, spot, strike, rate, div, vol, expiry, is_call);
        let n = payoffs.len();
        let mut sum = PayoffSum::new();
        for payoff in payoffs {
            sum.add(payoff);
        }
        let cont_val = sum.finish(|total| total / n as f64);
        if policy.in_sample_continuation != f64::INFINITY
            && immediate.val() > 0.0
            && immediate.val() >= cont_val.val()
        {
            return immediate;
        }
        cont_val
    }

    #[allow(clippy::too_many_arguments)]
    fn discounted_payoffs<T: Real>(
        &self,
        policy: &ExerciseBoundaryPolicy,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> impl ExactSizeIterator<Item = T> {
        let n = self.n_steps.max(1);
        let dt = expiry / T::from_f64(n as f64);
        let rng = self.valuation_rng();
        let mut b_scratch = vec![0.; self.basis_degree + 1];
        let drift_dt = (rate - div - vol * vol * 0.5) * dt;
        let vol_sqrt_dt = vol * dt.sqrt();
        let mut dfs = vec![T::one(); n + 1];
        for (j, df) in dfs.iter_mut().enumerate().skip(1) {
            *df = (-rate * (j as f64) * dt).exp();
        }
        dfs[n] = (-rate * expiry).exp();
        (0..self.n_valuation_paths.max(1)).map(move |p| {
            let mut s = spot;
            let mut payoff = T::zero();
            for (j, &df) in dfs.iter().enumerate().skip(1) {
                let z = rng.normal4(p as u64, j as u32)[0];
                s *= (drift_dt + vol_sqrt_dt * z).exp();
                let exercise = intrinsic(s, strike, is_call);
                let coeffs = policy.coeffs.get(j).map(Vec::as_slice).unwrap_or(&[]);
                let stop = if j == n {
                    true
                } else if coeffs.is_empty() || exercise.val() <= 0. {
                    false
                } else if strike.val() == 0. {
                    // The normalized basis is singular. Use the constant policy.
                    exercise.val() >= coeffs[0]
                } else {
                    let x = s.val() / strike.val() - 1.;
                    basis_into(x, self.basis_degree, &mut b_scratch);
                    exercise.val() >= coeffs.iter().zip(&b_scratch).map(|(a, b)| a * b).sum()
                };
                if stop {
                    payoff = exercise * df;
                    break;
                }
            }
            payoff
        })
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
