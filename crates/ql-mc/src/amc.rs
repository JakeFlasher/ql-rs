use crate::{
    PhiloxRng,
    paths::{
        PayoffSum, gbm_drift, gbm_origin, gbm_step, grid_discount, intrinsic, population_estimate,
        replay_gbm, spot_from_log_return,
    },
    sample_moments::AntitheticMean,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct ExerciseBoundaryPolicy {
    pub coeffs: Vec<Vec<f64>>,
    pub spot_scale: f64,
    /// Fitted continuation at the training spot. Positive infinity disables
    /// immediate exercise. Repricing replays the policy on the calibration
    /// stream at current inputs before drawing held-out valuation paths.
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
impl ExerciseBoundaryPolicy {
    // The fitted coefficient count, independent of the pricing engine's
    // training settings, determines the Chebyshev degree.
    pub(crate) fn continuation<T: Real>(&self, step: usize, spot: T, strike: T) -> Option<T> {
        let (constant, tail) = self.coeffs.get(step)?.split_first()?;
        let mut value = T::from_f64(*constant);
        if strike.val() == 0. || tail.is_empty() {
            return Some(value);
        }
        let x = spot / strike - T::one();
        let (mut prev, mut curr) = (T::one(), x);
        value += curr * tail[0];
        for &c in &tail[1..] {
            let next = x * curr * 2. - prev;
            value += next * c;
            prev = curr;
            curr = next;
        }
        Some(value)
    }
}

enum Pass {
    Calibration,
    Valuation,
}

fn mean_payoff<T: Real>(payoffs: impl Iterator<Item = T>) -> T {
    let mut mean = AntitheticMean::new(false);
    for payoff in payoffs {
        mean.push(payoff);
    }
    mean.finish().expect("at least one AMC path")
}

// Both stopping bases put the constant in column zero. Even with singular
// values below ε discarded, |1ᵀ residual| ≤ ε ‖target‖₂. Refit the
// intercept if the decomposition loses that identity on nearly equal rows.
pub(crate) fn fit_continuation(
    design: DMatrix<f64>,
    target: DVector<f64>,
) -> Result<(Vec<f64>, DVector<f64>), &'static str> {
    const EPS: f64 = 1e-10;
    if design.iter().chain(target.iter()).any(|x| !x.is_finite()) {
        return Err("non-finite continuation regression inputs");
    }
    let mut beta = design.clone().svd(true, true).solve(&target, EPS)?;
    let mut fitted = &design * &beta;
    let correction = mean_payoff(target.iter().zip(&fitted).map(|(&y, &f)| y - f));
    if correction.abs() > EPS * target.amax() {
        beta[0] += correction;
        fitted = &design * &beta;
    }
    if beta.iter().chain(fitted.iter()).any(|x| !x.is_finite()) {
        return Err("non-finite fitted continuation");
    }
    Ok((beta.data.into(), fitted))
}

impl AmcEngine {
    fn calibration_paths(&self) -> usize {
        self.n_calibration_paths.max(self.basis_degree + 2)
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
        if strike == 0. {
            let in_sample_continuation = if is_call {
                spot_from_log_return(spot.max(0.), -div * expiry)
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
        let paths = self.calibration_paths();
        let dt = expiry / n as f64;
        let mut s = vec![0.; paths * (n + 1)];
        let mut b_scratch = vec![0.; self.basis_degree + 1];
        let rng = PhiloxRng::new(self.seed);
        let drift_dt = gbm_drift(rate, div, vol, dt);
        let vol_sqrt_dt = vol * dt.sqrt();
        let origin = gbm_origin(spot, strike, drift_dt, vol_sqrt_dt, n);
        let shifted_strike = strike - origin;
        let df_step = (-rate * dt).exp();
        for p in 0..paths {
            let base = p * (n + 1);
            s[base] = spot - origin;
            for j in 0..n {
                let z = rng.normal4(p as u64, j as u32)[0];
                s[base + j + 1] = gbm_step(s[base + j], drift_dt + vol_sqrt_dt * z, origin);
            }
        }
        let mut cf = (0..paths)
            .map(|p| intrinsic(s[p * (n + 1) + n], shifted_strike, is_call))
            .collect::<Vec<_>>();
        let mut coeffs = vec![Vec::new(); n];
        let mut itm = Vec::with_capacity(paths);
        for j in (1..n).rev() {
            for x in &mut cf {
                *x *= df_step;
            }
            itm.clear();
            itm.extend((0..paths).filter_map(|p| {
                let g = intrinsic(s[p * (n + 1) + j], shifted_strike, is_call);
                (g > 0.).then_some((p, g))
            }));
            if vol == 0. && !itm.is_empty() {
                // Every state and discounted target is the same at this date.
                coeffs[j] = vec![cf[0]];
                if itm[0].1 >= cf[0] {
                    cf.fill(itm[0].1);
                }
            } else if itm.len() > self.basis_degree + 1 {
                let mut a = DMatrix::zeros(itm.len(), self.basis_degree + 1);
                let mut y = DVector::zeros(itm.len());
                for (r, &(p, _)) in itm.iter().enumerate() {
                    basis_into(
                        (s[p * (n + 1) + j] + origin) / strike - 1.,
                        self.basis_degree,
                        &mut b_scratch,
                    );
                    for c in 0..b_scratch.len() {
                        a[(r, c)] = b_scratch[c];
                    }
                    y[r] = cf[p];
                }
                if let Ok((beta, fitted)) = fit_continuation(a, y) {
                    coeffs[j] = beta;
                    for (&(p, g), &cont) in itm.iter().zip(&fitted) {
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

    /// Price and conditional sampling error for a frozen exercise policy.
    /// The error uses the population variance of the held-out paths divided
    /// by their count, excluding training uncertainty. Exercise at time zero
    /// is decided on the calibration stream and has zero sampling error.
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
        if self.exercise_now(policy, spot, strike, rate, div, vol, expiry, is_call) {
            return (intrinsic(spot, strike, is_call), 0.);
        }
        population_estimate(self.discounted_payoffs(
            policy,
            spot,
            strike,
            rate,
            div,
            vol,
            expiry,
            is_call,
            Pass::Valuation,
        ))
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
        if self.exercise_now(policy, spot, strike, rate, div, vol, expiry, is_call) {
            return intrinsic(spot, strike, is_call);
        }
        mean_payoff(self.discounted_payoffs(
            policy,
            spot,
            strike,
            rate,
            div,
            vol,
            expiry,
            is_call,
            Pass::Valuation,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exercise_now<T: Real>(
        &self,
        policy: &ExerciseBoundaryPolicy,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> bool {
        let immediate = intrinsic(spot.val(), strike.val(), is_call);
        if immediate <= 0. || policy.in_sample_continuation == f64::INFINITY {
            return false;
        }
        let calibration = self.discounted_payoffs(
            policy,
            spot.val(),
            strike.val(),
            rate.val(),
            div.val(),
            vol.val(),
            expiry.val(),
            is_call,
            Pass::Calibration,
        );
        immediate >= mean_payoff(calibration)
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
        pass: Pass,
    ) -> impl ExactSizeIterator<Item = T> {
        let n = self.n_steps.max(1);
        let dt = expiry / T::from_f64(n as f64);
        let (count, rng, offset) = match pass {
            Pass::Calibration => (self.calibration_paths(), PhiloxRng::new(self.seed), 1),
            Pass::Valuation => (
                self.n_valuation_paths.max(1),
                PhiloxRng::new(self.seed.wrapping_add(1_000_000)),
                0,
            ),
        };
        let drift_dt = gbm_drift(rate, div, vol, dt);
        let vol_sqrt_dt = vol * dt.sqrt();
        let origin = gbm_origin(spot, strike, drift_dt.val(), vol_sqrt_dt.val(), n);
        let shifted_strike = strike - origin;
        let mut dfs = vec![T::one(); n + 1];
        for (j, df) in dfs[..n].iter_mut().enumerate().skip(1) {
            *df = grid_discount(rate, dt, j);
        }
        dfs[n] = (-rate * expiry).exp();
        (0..count).map(move |p| {
            // The exercise rule is frozen. Record only the selected payoff.
            let mut s = spot.val() - origin.val();
            let mut z_sum = 0.;
            let mut payoff = T::zero();
            for (j, &df) in dfs.iter().enumerate().skip(1) {
                let z = rng.normal4(p as u64, (j - offset) as u32)[0];
                z_sum += z;
                s = gbm_step(s, drift_dt.val() + vol_sqrt_dt.val() * z, origin.val());
                let exercise = intrinsic(s, shifted_strike.val(), is_call);
                let stop = j == n
                    || (exercise > 0.
                        && policy
                            .continuation(j, s + origin.val(), strike.val())
                            .is_some_and(|cont| exercise >= cont));
                if stop {
                    let log_return = drift_dt * (j as f64) + vol_sqrt_dt * z_sum;
                    let level = replay_gbm(spot, log_return, s, origin);
                    payoff = intrinsic(level, shifted_strike, is_call) * df;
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
