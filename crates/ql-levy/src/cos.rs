use crate::{LevyModel, QlError};
use ql_ad::Real;
use ql_instruments::OptionType;

pub(crate) fn coeff_put<T: Real>(a: T, b: T, n: usize, om: T) -> T {
    let c = a;
    let d = b.min_val(T::zero());
    if d.val() <= c.val() {
        return T::zero();
    }
    let angle = om * (d - a);
    let psi = if n == 0 { d - c } else { angle.sin() / om };
    let chi = (d.exp() * (angle.cos() + om * angle.sin()) - c.exp()) / (T::one() + om * om);
    (psi - chi) * 2.0 / (b - a)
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
        let (c1, c2, c4) = model.cumulants(rate, div_yield, expiry);
        if [c1, c2, c4].iter().any(|x| !x.all_lanes_finite()) || c2.val() < 0.0 {
            return Err(QlError::InvalidArgument("invalid COS cumulants"));
        }
        let width = T::from_f64(12.0) * (c2 + c4.max_val(T::zero()).sqrt()).sqrt();
        let gaussian = |sigma| {
            crate::fft::gaussian_strip(spot, strikes, rate, div_yield, expiry, option_type, sigma)
        };
        if width.val() < 1e-12 {
            return gaussian(model.gaussian_diffusion_vol().unwrap_or(T::zero()));
        }
        // One grid covers every strike-shifted density and the exercise boundary.
        // Moving endpoints stay in T so the discretization has consistent Greeks.
        let mut a = T::zero();
        let mut b = T::zero();
        for &k in strikes {
            let center = spot.ln() - k.ln() + c1;
            a = a.min_val(center - width);
            b = b.max_val(center + width);
        }
        let w = b - a;
        // Preserve the requested frequency resolution when the union is wider.
        let required = (n_terms as f64 * (w / (width * 2.0)).val()).ceil();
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
        // The COS put coefficient subtracts terms down to order variance.
        if c2.val() <= f64::EPSILON.sqrt()
            && let Some(sigma) = model.gaussian_diffusion_vol()
        {
            return gaussian(sigma);
        }
        let drift = rate - div_yield + model.martingale_compensator();
        if !drift.all_lanes_finite() {
            return Err(QlError::InvalidArgument("non-finite COS drift"));
        }
        let mut terms = Vec::with_capacity(count);
        for n in 0..count {
            let u = T::from_f64(n as f64 * std::f64::consts::PI) / w;
            let (re, im) = model.char_exponent(u);
            let amp = (re * expiry).exp();
            let phase = (im + u * drift) * expiry;
            terms.push((
                u,
                amp * phase.cos(),
                amp * phase.sin(),
                coeff_put(a, b, n, u),
            ));
        }
        let df_r = (-rate * expiry).exp();
        let spot_df_q = spot * (-div_yield * expiry).exp();
        let prices: Vec<T> = strikes
            .iter()
            .map(|&k| {
                let x0 = spot.ln() - k.ln();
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
                let put = k * df_r * sum;
                if option_type.is_call() {
                    put + spot_df_q - k * df_r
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
