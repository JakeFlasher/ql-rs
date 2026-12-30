//! Gaussian reflection terms shared with American digitals.

use ql_ad::Real;

/// Evaluates $\ln \Phi(z)$ smoothly in `T: Real` without underflow for $z \ll 0$.
#[inline]
pub fn log_norm_cdf_real<T: Real>(z: T) -> T {
    if z.val() > -25.0 {
        z.norm_cdf().ln()
    } else {
        // Asymptotic Mills-ratio expansion:
        // Phi(z) = phi(z) / (-z) * (1 - u + 3 u^2 - 15 u^3 + 105 u^4 - 945 u^5
        //                           + 10395 u^6 - 135135 u^7 + 2027025 u^8), u = 1 / z^2.
        let u = T::one() / (z * z);
        let poly = T::one()
            - u * (T::from_f64(3.0)
                - u * (T::from_f64(15.0)
                    - u * (T::from_f64(105.0)
                        - u * (T::from_f64(945.0)
                            - u * (T::from_f64(10_395.0)
                                - u * (T::from_f64(135_135.0) - u * 2_027_025.0))))));
        let series_m1 = -u * poly;
        -z * z * 0.5 - (-z).ln() - 0.5 * std::f64::consts::TAU.ln() + series_m1.ln_1p()
    }
}

/// Evaluates $\exp(\text{log\_power}) \cdot \Phi(z)$ in `T: Real` without intermediate
/// overflow/underflow `inf * 0 = NaN` at small volatility or large carry.
#[inline]
pub fn exp_power_times_norm_cdf<T: Real>(log_power: T, z: T) -> T {
    if log_power.val().abs() < 200.0 && z.val() > -25.0 {
        log_power.exp() * z.norm_cdf()
    } else {
        let total_log = log_power + log_norm_cdf_real(z);
        if total_log.val() < -745.0 {
            T::zero()
        } else {
            total_log.exp()
        }
    }
}

// z is the drift less the distance to the wall. Supplying it
// directly preserves the difference when the terms nearly coincide.
pub fn discounted_probability<T: Real>(a: T, drift: T, z: T, knock_in: bool, power: T) -> T {
    let image = drift + a;
    let h = a * 2.;
    if !knock_in && h.val() * (1. + drift.val().abs()) < 1e-3 {
        if z.val() >= 0. {
            // Integrate −M'(x) = 1−xM(x) over the short interval. Keep the
            // common density with the payment so neither tail disappears.
            let slope = |x: T| T::one() - x * ql_math::normal_mills_ratio_ad(x);
            let step = a / 3_f64.sqrt();
            let drop = a * (slope(drift - step) + slope(drift + step));
            return (power - z * z * 0.5).exp() * drop / std::f64::consts::TAU.sqrt();
        }
        // Near a wall both CDFs can round to the same number. Integrate over
        // their narrow gap, retaining the quadratic density correction.
        let shift = h * drift;
        let band = drift.norm_pdf() * h * (T::one() + (shift * shift - h * h) / 24.);
        return power.exp() * (band - shift.exp_m1() * (-image).norm_cdf()).max_val(T::zero());
    }
    let reflected = if image.val() > 0. {
        (power - z * z * 0.5).exp() * ql_math::normal_mills_ratio_ad(image)
            / std::f64::consts::TAU.sqrt()
    } else {
        exp_power_times_norm_cdf(power + h * drift, -image)
    };
    if knock_in {
        exp_power_times_norm_cdf(power, z) + reflected
    } else {
        (exp_power_times_norm_cdf(power, -z) - reflected).max_val(T::zero())
    }
}
