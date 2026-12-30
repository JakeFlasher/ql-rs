use crate::LevyModel;
use crate::time_changed_and_sato::PricingExponent;
use ql_ad::Real;
use ql_instruments::OptionType;

/// Checked Fourier/COS input and numerical-domain errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QlError {
    InvalidArgument(&'static str),
}
impl From<&'static str> for QlError {
    fn from(message: &'static str) -> Self {
        Self::InvalidArgument(message)
    }
}
impl std::fmt::Display for QlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument(message) => f.write_str(message),
        }
    }
}
impl std::error::Error for QlError {}

// An individual discount factor can overflow or underflow while the
// discounted leg remains representable. Split only outside the normal range.
pub(crate) fn discount<T: Real>(rate: T, expiry: T) -> impl Fn(T) -> T {
    let log_df = -rate * expiry;
    let split = log_df.val().abs() > 700.;
    let factor = if split { log_df * 0.25 } else { log_df }.exp();
    move |amount| {
        if split {
            amount * factor * factor * factor * factor
        } else {
            amount * factor
        }
    }
}

// A finite grid can miss the no-jump atom or narrow conditional densities.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conditional_jump_strip<T: Real>(
    model: &impl LevyModel<T>,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    kind: impl Fn(usize) -> OptionType,
    last_frequency: f64,
) -> Option<Result<Vec<T>, crate::QlError>> {
    let m = match model.conditional_component()? {
        crate::LevyComponent::Kou(kou) => {
            return kou.conditional_strip(spot, strikes, rate, div, expiry, kind);
        }
        crate::LevyComponent::VarianceGamma(vg) => {
            return vg.narrow_atm(spot, strikes, rate, div, expiry, kind);
        }
        crate::LevyComponent::Merton(m) => m,
        _ => return None,
    };
    let sd = m.sigma.val() * expiry.val().sqrt();
    let mean = m.lambda_j.val() * expiry.val();
    let jump = m.mu_j.val().hypot(m.delta_j.val());
    // Resolve the diffusion through at least six standard deviations
    // and avoid a moving COS window dominated by a single rare jump.
    if m.gaussian_diffusion_vol().is_some()
        || (sd * last_frequency >= 6. && 2. * sd >= jump && mean > f64::EPSILON.sqrt().sqrt())
    {
        return None;
    }
    // Bound the series under both measures, retaining the Fourier method
    // for the high-intensity diffusion limit.
    let tilted = mean * (m.mu_j.val() + m.delta_j.val().powi(2) * 0.5).exp();
    if mean.max(tilted) > 4096. {
        return None;
    }
    let budget = (8_388_608 / strikes.len().max(1)).min(2048);
    Some(
        strikes
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                m.try_merton_series_price(spot, k, rate, div, expiry, kind(i), budget)
                    .map_err(Into::into)
            })
            .collect(),
    )
}

// Pure diffusion can retain a right vega even when its variance is exactly zero.
pub(crate) fn gaussian_strip<T: Real>(
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    kind: impl Fn(usize) -> OptionType,
    sigma: T,
) -> Result<Vec<T>, QlError> {
    if !sigma.all_lanes_finite() || sigma.val() < 0. {
        return Err(QlError::InvalidArgument("invalid Gaussian strip inputs"));
    }
    strikes
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let value =
                ql_vol::black_scholes_price(spot, k, sigma, expiry, rate, div, kind(i).is_call());
            value
                .all_lanes_finite()
                .then_some(value)
                .ok_or(QlError::InvalidArgument("non-finite Gaussian strip price"))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn lewis_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_quad: usize,
) -> Vec<T> {
    validate_fft_inputs(spot, strikes, rate, div_yield, expiry).expect("invalid Lewis-Levy inputs");
    assert!(
        n_quad <= (1usize << 20),
        "Lewis-Levy quadrature grid exceeds the supported bound"
    );
    assert!(
        model.martingale_compensator().all_lanes_finite(),
        "invalid Levy martingale compensator"
    );
    if expiry.val() <= 0.0 {
        return crate::intrinsic_strip(spot, strikes, option_type);
    }
    let n = n_quad.max(128);
    let (_, c2, _) = model.cumulants(rate, div_yield, expiry);
    if c2.val() <= f64::EPSILON.sqrt()
        && let Some(sigma) = model.gaussian_diffusion_vol()
    {
        return gaussian_strip(
            spot,
            strikes,
            rate,
            div_yield,
            expiry,
            |_| option_type,
            sigma,
        )
        .expect("invalid Lewis Gaussian strip");
    }
    if let Some(prices) = conditional_jump_strip(
        model,
        spot,
        strikes,
        rate,
        div_yield,
        expiry,
        |_| option_type,
        f64::MAX,
    ) {
        return prices.expect("invalid Lewis conditional jump price");
    }
    let c_u = if c2.val().is_finite() {
        (1.0 / c2.val().max(1e-12).sqrt()).clamp(0.5, 1e5)
    } else {
        10.0
    };
    let carry = (rate - div_yield) * expiry;
    let drift = model.pricing_compensator();
    let beta = T::from_f64(0.5);
    // Map u(s) = 0.5 * sinh(s), where du / (u^2 + 1/4) = 2 * sech(s) * ds has a smooth O(1)
    // kernel across both the u ~ O(1) Lorentzian peak and exponentially wide high-frequency tails.
    let (re_probe, _) = model.pricing_exponent(T::from_f64(20.0 * c_u), beta);
    let fast_decay = ((drift * 0.5 + re_probe) * expiry).val() < -36.0;
    let s_max = if fast_decay {
        (40.0 * c_u).asinh().clamp(6.0, 24.0)
    } else {
        (2.0e4 * c_u).asinh().clamp(18.0, 24.0)
    };
    let ds = s_max / n as f64;
    let mut phi = Vec::with_capacity(n);
    for j in 0..n {
        let s = (j as f64 + 0.5) * ds;
        let u_f = 0.5 * s.sinh();
        let u = T::from_f64(u_f);
        let (re_psi, im_psi) = model.pricing_exponent(u, beta);
        assert!(
            re_psi.all_lanes_finite() && im_psi.all_lanes_finite(),
            "invalid Levy characteristic exponent"
        );
        let weight = 2.0 * ds / s.cosh();
        let amp = ((drift * 0.5 + re_psi) * expiry).exp() * T::from_f64(weight);
        let ph = (u * drift + im_psi) * expiry;
        assert!(
            amp.all_lanes_finite() && ph.all_lanes_finite(),
            "non-finite Lewis-Levy integrand"
        );
        phi.push((u, amp * ph.cos(), amp * ph.sin()));
    }
    // Factor the forward out of the half-shift transform. The common
    // integral is the discounted expectation of min(S_T, K).
    let df_r = discount(rate, expiry);
    let asset = discount(div_yield, expiry)(spot);
    assert!(
        asset.all_lanes_finite(),
        "non-finite Lewis-Levy discounted spot"
    );
    let scale = discount(div_yield, expiry * 0.5)(spot.sqrt()) / std::f64::consts::PI;
    let half_df_r = discount(rate, expiry * 0.5);
    strikes
        .iter()
        .map(|&k| {
            let x = ql_math::scaled_math::forward_log_ratio(spot, k, carry);
            let mut integral = T::zero();
            for &(u, pr, pi) in &phi {
                let ux = u * x;
                integral += pr * ux.cos() - pi * ux.sin();
            }
            let leg = if option_type.is_call() {
                asset
            } else {
                df_r(k)
            };
            let price = leg - scale * half_df_r(k.sqrt()) * integral;
            assert!(price.all_lanes_finite(), "non-finite Lewis-Levy price");
            price.max_val(T::zero())
        })
        .collect()
}

/// In-place radix-2 Cooley-Tukey FFT (`inverse == false`: $\sum_k x_k e^{-i 2\pi j k / N}$;
/// `inverse == true`: $\frac{1}{N}\sum_k x_k e^{+i 2\pi j k / N}$).
pub(crate) fn radix2_fft_in_place<T: Real>(buf: &mut [(T, T)], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    let mut twiddles = Vec::with_capacity(n / 2);
    while len <= n {
        let half = len / 2;
        let ang = sign * std::f64::consts::TAU / len as f64;
        twiddles.clear();
        for k in 0..half {
            let theta = ang * k as f64;
            twiddles.push((T::from_f64(theta.cos()), T::from_f64(theta.sin())));
        }
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (wr, wi) = twiddles[k];
                let (ur, ui) = buf[start + k];
                let (vr, vi) = buf[start + k + half];
                let tr = vr * wr - vi * wi;
                let ti = vr * wi + vi * wr;
                buf[start + k] = (ur + tr, ui + ti);
                buf[start + k + half] = (ur - tr, ui - ti);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for slot in buf.iter_mut() {
            slot.0 = slot.0 * inv_n;
            slot.1 = slot.1 * inv_n;
        }
    }
}

// Sum_j f_j exp(-i * spacing * j * m), with independent Fourier/strike spacing.
pub(crate) fn chirp_z_in_place<T: Real>(values: &mut [(T, T)], spacing: f64) {
    let n = values.len();
    let size = (2 * n - 1).next_power_of_two();
    let mut a = vec![(T::zero(), T::zero()); size];
    let mut b = a.clone();
    let phase = |j: usize| {
        let angle = 0.5 * spacing * (j as f64).powi(2);
        (T::from_f64(angle.cos()), T::from_f64(angle.sin()))
    };
    for j in 0..n {
        let (c, s) = phase(j);
        let (re, im) = values[j];
        a[j] = (re * c + im * s, im * c - re * s);
        b[j] = (c, s);
        if j != 0 {
            b[size - j] = (c, s);
        }
    }
    radix2_fft_in_place(&mut a, false);
    radix2_fft_in_place(&mut b, false);
    for (a, b) in a.iter_mut().zip(b) {
        *a = (a.0 * b.0 - a.1 * b.1, -(a.0 * b.1 + a.1 * b.0));
    }
    radix2_fft_in_place(&mut a, false);
    for j in 0..n {
        let (c, s) = phase(j);
        let (re, im) = (a[j].0 / size as f64, -a[j].1 / size as f64);
        values[j] = (re * c + im * s, im * c - re * s);
    }
}

pub(crate) fn validate_fft_inputs<T: Real>(
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
) -> Result<(), &'static str> {
    if !spot.all_lanes_finite()
        || spot.val() <= 0.0
        || strikes
            .iter()
            .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
        || !rate.all_lanes_finite()
        || !div.all_lanes_finite()
        || !expiry.all_lanes_finite()
        || expiry.val() < 0.0
    {
        return Err(
            "Fourier pricing requires finite inputs, positive spot/strikes and nonnegative expiry",
        );
    }
    Ok(())
}

/// Legacy strip API: use Lewis' half-moment integral when Carr-Madan is rejected.
/// This fallback is not a certification of FFT accuracy. Invalid
/// process/financial inputs still fail explicitly.
#[allow(clippy::too_many_arguments)]
pub fn carr_madan_fft_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    fft_power_of_two: usize,
    damping_alpha: f64,
) -> Vec<T> {
    validate_fft_inputs(spot, strikes, rate, div_yield, expiry).expect("invalid Fourier inputs");
    let moment = model
        .exponential_moment_is_finite(1.0)
        .expect("invalid Levy process");
    assert_ne!(moment, Some(false), "Levy process has no stock moment");
    assert!(
        model.martingale_compensator().all_lanes_finite(),
        "invalid Levy compensator"
    );
    try_carr_madan_fft_levy_price_strip(
        model,
        spot,
        strikes,
        rate,
        div_yield,
        expiry,
        option_type,
        fft_power_of_two,
        damping_alpha,
    )
    .unwrap_or_else(|_| {
        lewis_levy_price_strip(
            model,
            spot,
            strikes,
            rate,
            div_yield,
            expiry,
            option_type,
            1usize << fft_power_of_two.clamp(8, 13),
        )
    })
}

/// Checked Carr-Madan strip; alpha must be positive and beta=alpha+1 must
/// lie strictly inside a known exponential-moment strip. No damping is clamped.
#[allow(clippy::too_many_arguments)]
pub fn try_carr_madan_fft_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    fft_power_of_two: usize,
    damping_alpha: f64,
) -> Result<Vec<T>, QlError> {
    let n = 1usize << fft_power_of_two.clamp(8, 13);
    let eta = 0.15;
    let lambda = std::f64::consts::TAU / (n as f64 * eta);
    try_carr_madan_on_grid(
        model,
        spot,
        strikes,
        rate,
        div_yield,
        expiry,
        option_type,
        n,
        damping_alpha,
        eta,
        lambda,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_carr_madan_on_grid<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n: usize,
    damping_alpha: f64,
    eta: f64,
    lambda: f64,
    fractional: bool,
) -> Result<Vec<T>, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !eta.is_finite()
            || eta <= 0.0
            || !lambda.is_finite()
            || lambda <= 0.0
            || !(256..=8192).contains(&n)
            || !n.is_power_of_two()
        {
            return Err(QlError::InvalidArgument("invalid Carr-Madan grid"));
        }
        validate_fft_inputs(spot, strikes, rate, div_yield, expiry)?;
        if !damping_alpha.is_finite() || damping_alpha <= 0.0 {
            return Err(QlError::InvalidArgument(
                "Carr-Madan damping alpha must be finite and positive",
            ));
        }
        match model.exponential_moment_is_finite(damping_alpha + 1.0)? {
            Some(true) => (),
            Some(false) => {
                return Err(QlError::InvalidArgument(
                    "Carr-Madan damping lies outside the open moment strip",
                ));
            }
            None => {
                return Err(QlError::InvalidArgument(
                    "Carr-Madan requires a known exponential-moment strip",
                ));
            }
        }
        if expiry.val() <= 0.0 {
            let intrinsic = crate::intrinsic_strip(spot, strikes, option_type);
            if intrinsic.iter().any(|p| !p.all_lanes_finite()) {
                return Err(QlError::InvalidArgument(
                    "non-finite Carr-Madan intrinsic price",
                ));
            }
            return Ok(intrinsic);
        }
        let alpha = damping_alpha;
        let b = 0.5 * n as f64 * lambda;
        // Four-point Catmull-Rom interpolation needs nodes i-1 through i+2.
        let lower = -b + lambda;
        let upper = -b + (n - 2) as f64 * lambda;
        if !b.is_finite()
            || !lower.is_finite()
            || !upper.is_finite()
            || strikes.iter().any(|k| {
                let x = ql_math::scaled_math::log_ratio(k.val(), spot.val());
                !x.is_finite() || x < lower || x > upper
            })
        {
            return Err(QlError::InvalidArgument(
                "strike outside Carr-Madan interpolation stencil",
            ));
        }

        let compensator = model.pricing_compensator();
        let drift = rate - div_yield + compensator;
        if !drift.all_lanes_finite() {
            return Err(QlError::InvalidArgument("non-finite Levy drift"));
        }
        let beta = T::from_f64(alpha + 1.0);
        // Normalize the damped transform by the prepaid underlying.
        let drift_beta = (rate - div_yield) * alpha + compensator * beta;
        let df_r = discount(rate, expiry);
        let spot_df_q = discount(div_yield, expiry)(spot);
        if !spot_df_q.all_lanes_finite() || strikes.iter().any(|&k| !df_r(k).all_lanes_finite()) {
            return Err(QlError::InvalidArgument(
                "non-finite discounted spot or strike",
            ));
        }
        // The last Gaussian frequency must resolve the tail below exp(-18).
        if let Some(sigma) = model.gaussian_diffusion_vol()
            && sigma.val() * expiry.val().sqrt() * (n - 1) as f64 * eta < 6.
        {
            return gaussian_strip(
                spot,
                strikes,
                rate,
                div_yield,
                expiry,
                |_| option_type,
                sigma,
            );
        }
        if let Some(prices) = conditional_jump_strip(
            model,
            spot,
            strikes,
            rate,
            div_yield,
            expiry,
            |_| option_type,
            (n - 1) as f64 * eta,
        ) {
            return prices;
        }
        let mut buf = vec![(T::zero(), T::zero()); n];
        for (j, slot) in buf.iter_mut().enumerate() {
            let v_f = j as f64 * eta;
            let v = T::from_f64(v_f);
            let (re_psi, im_psi) = model.pricing_exponent(v, beta);
            let amp = ((drift_beta + re_psi) * expiry).exp();
            let ph = (v * drift + im_psi) * expiry + T::from_f64(b * v_f);
            if !amp.all_lanes_finite() || !ph.all_lanes_finite() {
                return Err(QlError::InvalidArgument("non-finite Carr-Madan transform"));
            }
            let phi_r = amp * ph.cos();
            let phi_i = amp * ph.sin();
            let den_r = alpha * alpha + alpha - v_f * v_f;
            let den_i = (2.0 * alpha + 1.0) * v_f;
            let den_norm = den_r * den_r + den_i * den_i;
            let simpson = eta / 3.0
                * if j == 0 {
                    1.0
                } else if j % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
            let scale = T::from_f64(simpson / den_norm);
            let qr = (phi_r * T::from_f64(den_r) + phi_i * T::from_f64(den_i)) * scale;
            let qi = (phi_i * T::from_f64(den_r) - phi_r * T::from_f64(den_i)) * scale;
            *slot = (qr, qi);
        }
        if fractional {
            chirp_z_in_place(&mut buf, eta * lambda);
        } else {
            radix2_fft_in_place(&mut buf, false);
        }
        let inv_pi = 1.0 / std::f64::consts::PI;
        // Only undamp requested stencils: unused extreme ordinates can overflow.
        let grid_call = |m: usize| {
            let km = -b + m as f64 * lambda;
            buf[m].0 * T::from_f64((-alpha * km).exp() * inv_pi)
        };
        strikes
            .iter()
            .map(|&k| {
                let log_k = ql_math::scaled_math::log_ratio(k, spot);
                let u = (log_k + T::from_f64(b)) / T::from_f64(lambda);
                let idx = (u.val().floor() as isize).clamp(1, n as isize - 3) as usize;
                let t = u - T::from_f64(idx as f64);
                let y0 = grid_call(idx - 1);
                let y1 = grid_call(idx);
                let y2 = grid_call(idx + 1);
                let y3 = grid_call(idx + 2);
                let c0 = y1;
                let c1 = (y2 - y0) * 0.5;
                let c2 = y0 - y1 * 2.5 + y2 * 2.0 - y3 * 0.5;
                let c3 = (y3 - y0) * 0.5 + (y1 - y2) * 1.5;
                let call = spot_df_q * (c0 + t * (c1 + t * (c2 + t * c3)));
                let strike_df_r = df_r(k);
                let (price, lower, upper) = if option_type.is_call() {
                    (
                        call,
                        (spot_df_q - strike_df_r).val().max(0.0),
                        spot_df_q.val(),
                    )
                } else {
                    (
                        call - spot_df_q + strike_df_r,
                        (strike_df_r - spot_df_q).val().max(0.0),
                        strike_df_r.val(),
                    )
                };
                // Admission, not an accuracy certificate. Never scale by the
                // computed price, the undamping factor, or an unrelated payoff.
                let tolerance = 1e-8 * upper;
                if !price.all_lanes_finite()
                    || price.val() < lower - tolerance
                    || price.val() > upper + tolerance
                {
                    Err(QlError::InvalidArgument(
                        "Carr-Madan price violates no-arbitrage bounds",
                    ))
                } else {
                    Ok(price)
                }
            })
            .collect()
    })
}
