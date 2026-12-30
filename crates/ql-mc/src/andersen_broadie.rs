use crate::{
    AmcEngine, ExerciseBoundaryPolicy,
    paths::{gbm_drift, gbm_origin, gbm_step, intrinsic},
    sample_moments::{AntitheticMean, AntitheticStats, OrderedSum},
};
use ql_ad::Real;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndersenBroadieBounds<T: Real = f64> {
    pub lower_bound: T,
    pub lower_se: f64,
    pub upper_bound: T,
    pub upper_se: f64,
    pub point_estimate: T,
    pub duality_gap: T,
    pub ci_95_low: f64,
    pub ci_95_high: f64,
}
impl AmcEngine {
    /// The outer sample uses `n_valuation_paths` (at least one). Each conditional
    /// expectation uses `n_inner` draws (at least two).
    /// Time-zero exercise uses the calibration stream at current inputs.
    /// Standard errors use the unclamped outer samples, accounting for
    /// antithetic pairs and an optional final unpaired draw.
    #[allow(clippy::too_many_arguments)]
    pub fn andersen_broadie_primal_dual_bounds<T: Real>(
        &self,
        policy: &ExerciseBoundaryPolicy,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
        n_inner: usize,
    ) -> AndersenBroadieBounds<T> {
        let n = self.n_valuation_paths.max(1);
        let steps = self.n_steps.max(1);
        let dt = expiry / T::from_f64(steps as f64);
        let sqrt_dt = dt.sqrt();
        let drift_dt = gbm_drift(rate, div, vol, dt);
        let vol_sqrt_dt = vol * sqrt_dt;
        let origin = gbm_origin(spot, strike, drift_dt.val(), vol_sqrt_dt.val(), steps);
        let shifted_strike = strike - origin;
        let disc_step = (-rate * dt).exp();
        let mut lo = AntitheticMean::new(true);
        let mut hi = AntitheticMean::new(true);
        let mut errors = [(); 2].map(|_| (AntitheticStats::new(true), true));
        let inner_paths = n_inner.max(2);
        // Keep the original stream IDs for grids up to 1024 dates.
        let stride = steps.max(1024) as u64;
        let rng = crate::PhiloxRng::new(self.seed.wrapping_add(2_000_000));
        let inner = crate::PhiloxRng::new(self.seed ^ 0x9e37_79b9_7f4a_7c15);
        let initial_ex = intrinsic(spot, strike, is_call);
        let exercise_at_zero =
            self.exercise_now(policy, spot, strike, rate, div, vol, expiry, is_call);
        for p in 0..n {
            let mut s = spot - origin;
            let mut best = if exercise_at_zero {
                initial_ex
            } else {
                T::zero()
            };
            let mut exercised = exercise_at_zero;
            let mut pi = OrderedSum::default();
            let mut prev_s = s;
            // The dual supremum includes the initial exercise opportunity.  It
            // is accumulated raw; the lower-bound clamp is applied only to the
            // reported estimate below.
            let mut maxv = initial_ex;
            let mut disc = T::one();
            for k in 1..=steps {
                // Use deterministic counter-based normals so the result is
                // reproducible and antithetic pairs share exactly the same
                // random stream as the rest of the MC crate.
                let pid = (p / 2) as u64;
                let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
                let z = rng.normal4(pid, (k - 1) as u32)[0] * sign;
                s = gbm_step(s, drift_dt + vol_sqrt_dt * z, origin);
                disc *= disc_step;
                let ex = intrinsic(s, shifted_strike, is_call);
                let discounted = disc * ex;
                // Exercise decisions are frozen to the supplied Longstaff--
                // Schwartz policy while propagating generic `T` through the
                // continuation polynomial in both outer and nested terms.
                let eval_cont_ad = |sv: T| policy.continuation(k, sv + origin, strike);
                let cont_ad = eval_cont_ad(s);
                let mut cond = AntitheticMean::new(false);
                for m in 0..inner_paths.div_ceil(2) {
                    let zi = inner.normal4((p as u64) * stride + k as u64, m as u32)[0];
                    let shock = vol_sqrt_dt * zi;
                    for i in 0..(inner_paths - 2 * m).min(2) {
                        let step = if i == 0 {
                            drift_dt + shock
                        } else {
                            drift_dt - shock
                        };
                        let sn = gbm_step(prev_s, step, origin);
                        let en = intrinsic(sn, shifted_strike, is_call);
                        let vn = match eval_cont_ad(sn) {
                            Some(cn) => en.max_val(cn.max_val(T::zero())),
                            None => en,
                        };
                        cond.push(disc * vn);
                    }
                }
                let cond = cond
                    .finish_with_reciprocal()
                    .expect("at least two inner draws");
                let v_outer = disc
                    * match cont_ad {
                        Some(c) => ex.max_val(c.max_val(T::zero())),
                        None => ex,
                    };
                // Keep the conditional mean when the outer value cancels
                // the exercise cashflow in the dual supremum.
                pi.add_pair(v_outer, -cond);
                let mut excess = pi;
                excess.add(-discounted);
                maxv = maxv.max_val(-excess.value());
                prev_s = s;
                if !exercised
                    && (k == steps
                        || (ex.val() > 0.0 && cont_ad.is_some_and(|c| ex.val() >= c.val())))
                {
                    best = discounted;
                    exercised = true;
                }
            }
            for ((stats, valid), value) in errors.iter_mut().zip([best, maxv]) {
                *valid &= stats.push(value.val()).is_ok();
            }
            lo.push(best);
            hi.push(maxv);
        }
        let lo = lo.finish().expect("at least one outer draw");
        let hi = hi.finish().expect("at least one outer draw").max_val(lo);
        let sum = lo + hi;
        let point_estimate = if sum.all_lanes_finite() {
            sum * 0.5
        } else {
            lo * 0.5 + hi * 0.5
        };
        let gap = hi - lo;
        // Estimate sampling error from the unclamped primal observations.
        let [lo_se, hi_se] = errors.map(|(stats, valid)| match stats.finish() {
            Ok((_, se)) if valid => se,
            _ => f64::NAN,
        });
        AndersenBroadieBounds {
            lower_bound: lo,
            lower_se: lo_se,
            upper_bound: hi,
            upper_se: hi_se,
            point_estimate,
            duality_gap: gap,
            ci_95_low: lo.val() - 1.96 * lo_se,
            ci_95_high: hi.val() + 1.96 * hi_se,
        }
    }
}
