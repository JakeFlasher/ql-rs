use crate::time_changed_and_sato::PricingExponent;
use crate::{LevyModel, QlError};
use ql_ad::Real;
use ql_instruments::OptionType;
pub(crate) use ql_math::scaled_math::forward_log_ratio;

#[inline]
pub(crate) fn prepaid_difference<T: Real>(asset: T, cash: T, log_m: T) -> T {
    if log_m.val().abs() < 0.01 {
        cash * log_m.exp_m1()
    } else {
        asset - cash
    }
}

// Both COS grids include zero, so the put payoff integrates on [a,0].
#[inline]
pub(crate) fn coeff_put<T: Real>(a: T, w: T, exp_m1: T, n: usize, u: T) -> T {
    let v = if n == 0 {
        ql_math::cos_put_vk_zero_unscaled(a, exp_m1)
    } else if a.val() < 0. {
        let angle = -a * u;
        ql_math::cos_put_vk_phasor_unscaled(exp_m1, u, angle.cos(), angle.sin())
    } else {
        return T::zero();
    };
    (v * 2.) / w
}

#[allow(clippy::too_many_arguments)]
pub fn cos_levy_price<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> T {
    cos_levy_price_strip(
        model,
        spot,
        &[strike],
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )[0]
}

#[allow(clippy::too_many_arguments)]
pub fn cos_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Vec<T> {
    try_cos_levy_price_strip(
        model,
        spot,
        strikes,
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )
    .expect("invalid COS pricing inputs")
}

#[allow(clippy::too_many_arguments)]
pub fn try_cos_levy_price<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Result<T, QlError> {
    Ok(try_cos_levy_price_strip(
        model,
        spot,
        &[strike],
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )?[0])
}

#[allow(clippy::too_many_arguments)]
pub fn try_cos_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Result<Vec<T>, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        crate::fft::validate_fft_inputs(spot, strikes, rate, div_yield, expiry)?;
        if expiry.val() > 0.0 && !(1..=65_536).contains(&n_terms) {
            return Err(QlError::InvalidArgument("COS requires 1..=65536 terms"));
        }
        if model.exponential_moment_is_finite(1.0)? == Some(false) {
            return Err(QlError::InvalidArgument("Levy process has no stock moment"));
        }
        if strikes.is_empty() {
            return Ok(Vec::new());
        }
        if expiry.val() <= 0.0 {
            let intrinsic = crate::intrinsic_strip(spot, strikes, option_type);
            if intrinsic.iter().any(|p| !p.all_lanes_finite()) {
                return Err(QlError::InvalidArgument("non-finite COS intrinsic price"));
            }
            return Ok(intrinsic);
        }
        let carry = (rate - div_yield) * expiry;
        let sigma = model.gaussian_diffusion_vol();
        let (c1, c2, c4) = if let Some(vol) = sigma {
            // Validate the same grid budget even for analytic Gaussian quotes.
            let sd = vol.val() * expiry.val().sqrt();
            let variance = T::from_f64(sd * sd);
            (-variance * 0.5, variance, T::zero())
        } else {
            model.cumulants(T::zero(), T::zero(), expiry)
        };
        if [c1, c2, c4].iter().any(|x| !x.all_lanes_finite()) || c2.val() < 0.0 {
            return Err(QlError::InvalidArgument("invalid COS cumulants"));
        }
        let width = (c2.val() + c4.val().max(0.).sqrt()).sqrt() * 12.;
        let gaussian = |sigma| {
            crate::fft::gaussian_strip(
                spot,
                strikes,
                rate,
                div_yield,
                expiry,
                |_| option_type,
                sigma,
            )
        };
        let conditional = |last_frequency| {
            crate::fft::conditional_jump_strip(
                model,
                spot,
                strikes,
                rate,
                div_yield,
                expiry,
                |_| option_type,
                last_frequency,
            )
        };
        if width < 1e-12 && (c2.val() == 0. || sigma.is_some()) {
            if let Some(prices) = conditional(0.) {
                return prices;
            }
            if sigma.is_none()
                && (c2.has_nonzero_derivative_lanes() || c4.has_nonzero_derivative_lanes())
            {
                return Err(QlError::InvalidArgument(
                    "unresolved COS sensitivities at zero variance",
                ));
            }
            return gaussian(sigma.unwrap_or(T::zero()));
        }
        // One grid covers every strike-shifted density and the exercise boundary.
        // Moving endpoints stay in T so the discretization has consistent Greeks.
        let center = |k| forward_log_ratio(spot, k, carry) + c1;
        let mut lo = center(strikes[0]);
        let mut hi = lo;
        for &k in &strikes[1..] {
            let x = center(k);
            lo = lo.min_val(x);
            hi = hi.max_val(x);
        }
        let bounds =
            |left: T, right: T| (T::zero().min_val(lo - left), T::zero().max_val(hi + right));
        let terms = |a: T, b: T| (n_terms as f64 * ((b.val() - a.val()) / (width * 2.))).ceil();
        let standard = || {
            let kurt = if c4.val() > 0. { c4.sqrt() } else { T::zero() };
            let span = (c2 + kurt).sqrt() * 12.;
            bounds(span, span)
        };
        let (a, b) = if sigma.is_none()
            && let Some(crate::LevyComponent::Cgmy(cgmy)) = model.conditional_component()
        {
            // Intensity derivatives retain tempered tails as C tends to
            // zero, where a sqrt(c4) window has singular derivatives. Add
            // the tempering lengths at machine precision when the requested
            // frequency spacing fits. At C=0 they are essential for risk.
            let spread = c2.sqrt() * 12.;
            let tail = T::from_f64(-f64::EPSILON.ln());
            let (a, b) = bounds(spread + tail / cgmy.g, spread + tail / cgmy.m);
            let budget = 65_536.min(16_777_216 / strikes.len());
            if cgmy.c.val() == 0. || terms(a, b) <= budget as f64 {
                (a, b)
            } else {
                standard()
            }
        } else {
            standard()
        };
        let w = b - a;
        // Preserve the requested frequency resolution when the union is wider.
        let required = terms(a, b);
        if !required.is_finite() || required > 65_536.0 {
            return Err(QlError::InvalidArgument(
                "COS union grid exceeds 65536 terms",
            ));
        }
        let count = (required as usize).max(n_terms);
        if count
            .checked_mul(strikes.len())
            .is_none_or(|work| work > 16_777_216)
        {
            return Err(QlError::InvalidArgument("COS strip work limit exceeded"));
        }
        if let Some(vol) = sigma {
            return gaussian(vol);
        }
        if let Some(prices) = conditional((count - 1) as f64 * std::f64::consts::PI / w.val()) {
            return prices;
        }
        let drift = model.pricing_compensator();
        if !drift.all_lanes_finite() {
            return Err(QlError::InvalidArgument("non-finite COS drift"));
        }
        let mut terms = Vec::with_capacity(count);
        let exp_m1 = a.exp_m1();
        for n in 0..count {
            let u = T::from_f64(n as f64 * std::f64::consts::PI) / w;
            let (re, im) = model.pricing_exponent(u, T::zero());
            let amp = (re * expiry).exp();
            let phase = (im + u * drift) * expiry;
            terms.push((
                u,
                amp * phase.cos(),
                amp * phase.sin(),
                coeff_put(a, w, exp_m1, n, u),
            ));
        }
        let df_r = crate::fft::discount(rate, expiry);
        let spot_df_q = crate::fft::discount(div_yield, expiry)(spot);
        let prices: Vec<T> = strikes
            .iter()
            .map(|&k| {
                let x0 = forward_log_ratio(spot, k, carry);
                let delta = T::from_f64(std::f64::consts::PI) * (x0 - a) / w;
                let delta_re = delta.cos();
                let delta_im = delta.sin();
                let mut phase_re = T::one();
                let mut phase_im = T::zero();
                let mut sum = T::zero();
                for (n, &(u, pr, pi, coeff)) in terms.iter().enumerate() {
                    if n != 0 {
                        if n % 64 == 0 {
                            let phase = u * (x0 - a);
                            phase_re = phase.cos();
                            phase_im = phase.sin();
                        } else {
                            let next_re = phase_re * delta_re - phase_im * delta_im;
                            phase_im = phase_re * delta_im + phase_im * delta_re;
                            phase_re = next_re;
                        }
                    }
                    let term = (pr * phase_re - pi * phase_im) * coeff;
                    sum += if n == 0 { term * 0.5 } else { term };
                }
                let cash = df_r(k);
                let put = cash * sum;
                if option_type.is_call() {
                    put + prepaid_difference(spot_df_q, cash, x0)
                } else {
                    put
                }
            })
            .collect();
        if prices.iter().any(|p| !p.all_lanes_finite()) {
            return Err(QlError::InvalidArgument("non-finite COS price"));
        }
        Ok(prices)
    })
}
