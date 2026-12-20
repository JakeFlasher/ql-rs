use crate::{
    AmcEngine, ExerciseBoundaryPolicy,
    paths::{PayoffSum, intrinsic},
    sample_moments::AntitheticStats,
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
        let drift_dt = (rate - div - vol * vol * 0.5) * dt;
        let vol_sqrt_dt = vol * sqrt_dt;
        let disc_step = (-rate * dt).exp();
        let mut lo = PayoffSum::new();
        let mut hi = PayoffSum::new();
        let midpoint = |x: T, y: T| {
            if x.val() > f64::MAX - y.val() {
                x * 0.5 + y * 0.5
            } else {
                (x + y) * 0.5
            }
        };
        let mut errors = [(); 2].map(|_| (AntitheticStats::new(true), true));
        let mut pending = None;
        let inner_paths = n_inner.max(2);
        let inv_inner = T::from_f64(1.0 / inner_paths as f64);
        // Keep the original stream IDs for grids up to 1024 dates.
        let stride = steps.max(1024) as u64;
        let e_drift = drift_dt.exp();
        let rng = crate::PhiloxRng::new(self.seed.wrapping_add(2_000_000));
        let inner = crate::PhiloxRng::new(self.seed ^ 0x9e37_79b9_7f4a_7c15);
        let initial_ex = intrinsic(spot, strike, is_call);
        let exercise_at_zero =
            initial_ex.val() > 0.0 && initial_ex.val() >= policy.in_sample_continuation;
        for p in 0..n {
            let mut s = spot;
            let mut best = if exercise_at_zero {
                initial_ex
            } else {
                T::zero()
            };
            let mut exercised = exercise_at_zero;
            let mut pi = T::zero();
            let mut prev_s = spot;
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
                let u_outer = (vol_sqrt_dt * T::from_f64(z)).exp();
                s *= e_drift * u_outer;
                disc *= disc_step;
                let ex = intrinsic(s, strike, is_call);
                let discounted = disc * ex;
                // Exercise decisions are frozen to the supplied Longstaff--
                // Schwartz policy while propagating generic `T` through the
                // continuation polynomial in both outer and nested terms.
                let eval_cont_ad = |sv: T| -> Option<T> {
                    let c = policy.coeffs.get(k)?;
                    if c.is_empty() {
                        return None;
                    }
                    if strike.val().abs() <= 1e-14 {
                        return Some(T::from_f64(c[0]));
                    }
                    let x = sv / strike - T::one();
                    let mut b0 = T::one();
                    let mut b1 = x;
                    let mut value = T::from_f64(c[0]);
                    if c.len() > 1 {
                        value += b1 * c[1];
                    }
                    for &coeff in c.iter().skip(2) {
                        let b2 = x * b1 * 2.0 - b0;
                        value += b2 * coeff;
                        b0 = b1;
                        b1 = b2;
                    }
                    Some(value)
                };
                let cont_ad = eval_cont_ad(s);
                let mut cond = PayoffSum::new();
                for m in 0..inner_paths.div_ceil(2) {
                    let zi = inner.normal4((p as u64) * stride + k as u64, m as u32)[0];
                    let u_inner = (vol_sqrt_dt * T::from_f64(zi)).exp();
                    for i in 0..(inner_paths - 2 * m).min(2) {
                        let step = if i == 0 {
                            e_drift * u_inner
                        } else {
                            e_drift / u_inner
                        };
                        let sn = prev_s * step;
                        let en = intrinsic(sn, strike, is_call);
                        let vn = match eval_cont_ad(sn) {
                            Some(cn) => en.max_val(cn.max_val(T::zero())),
                            None => en,
                        };
                        cond.add(disc * vn);
                    }
                }
                let cond = cond.finish(|total| total * inv_inner);
                let v_outer = disc
                    * match cont_ad {
                        Some(c) => ex.max_val(c.max_val(T::zero())),
                        None => ex,
                    };
                pi += v_outer - cond;
                maxv = maxv.max_val(discounted - pi);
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
            if let Some((prev_lo, prev_hi)) = pending.take() {
                lo.add(midpoint(prev_lo, best));
                hi.add(midpoint(prev_hi, maxv));
            } else {
                pending = Some((best, maxv));
            }
        }
        let mut weight = (n / 2) as f64;
        if let Some((last_lo, last_hi)) = pending {
            // A lone path needs no rescaling, which could round away tiny cash.
            let tail = if n == 1 { 1.0 } else { 0.5 };
            lo.add(last_lo * tail);
            hi.add(last_hi * tail);
            weight += tail;
        }
        let den = T::from_f64(weight);
        let lo = lo.finish(|total| total / den);
        let hi = hi.finish(|total| total / den).max_val(lo);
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
            point_estimate: midpoint(lo, hi),
            duality_gap: gap,
            ci_95_low: lo.val() - 1.96 * lo_se,
            ci_95_high: hi.val() + 1.96 * hi_se,
        }
    }
}
