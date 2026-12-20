use implied_vol::{DefaultSpecialFn, ImpliedBlackVolatility, ImpliedBlackVolatilityNormalised};
use ql_ad::{Dual2, Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d};
use ql_math::brent_solve;
use thiserror::Error;
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum VolError {
    #[error("invalid option inputs")]
    InvalidInput,
    #[error("implied volatility solver failed")]
    SolverFailed,
}
fn intrinsic_delta(forward: f64, strike: f64, is_call: bool) -> f64 {
    let call = if forward > strike {
        1.0
    } else if forward < strike {
        0.0
    } else {
        0.5
    };
    if is_call { call } else { call - 1.0 }
}

fn discounted_black_delta<T: Real>(d1: T, discount: T, is_call: bool) -> T {
    if is_call {
        discount * d1.norm_cdf()
    } else {
        -discount * (-d1).norm_cdf()
    }
}

fn small_black_d1<T: Real>(gap: T, strike: T, std_dev: T) -> Option<T> {
    (0. < std_dev.val() && std_dev.val() <= 1e-4 && (gap.val() / strike.val()).abs() <= 1e-4)
        .then(|| (gap / strike).ln_1p() / std_dev + std_dev * 0.5)
}

/// At zero volatility and positive-time ATM, returns fixed-forward/strike
/// right volatility jets. The caller must keep F and K equal in every lane;
/// primal equality alone does not identify a joint F/K/volatility Hessian.
#[inline]
pub fn black76_undiscounted<T: Real>(forward: T, strike: T, vol: T, expiry: T, is_call: bool) -> T {
    black76_with_difference(forward, strike, forward - strike, vol, expiry, is_call)
}

/// Black value using a separately computed forward-minus-strike. The caller
/// must supply the *same economic difference*, e.g. before a large common
/// displacement rounds the two levels together. Volatility is annualized.
pub fn black76_with_difference<T: Real>(
    forward: T,
    strike: T,
    d: T,
    vol: T,
    expiry: T,
    is_call: bool,
) -> T {
    if forward.val().is_nan()
        || strike.val().is_nan()
        || vol.val().is_nan()
        || expiry.val().is_nan()
    {
        return T::from_f64(f64::NAN);
    }
    let intrinsic = (if is_call { d } else { -d }).max_val(T::zero());
    if expiry.val() <= 0.0 || forward.val() <= 0.0 || strike.val() <= 0.0 {
        return intrinsic;
    }
    if vol.val() <= 0.0 {
        if vol.val() == 0.0 && d.val() == 0. {
            let v = vol * expiry.sqrt();
            return forward * (v - v * v * v / 24.0) / std::f64::consts::TAU.sqrt();
        }
        return intrinsic;
    }
    let s = expiry.sqrt();
    let vs = vol * s;
    if d.val() == 0. && 0. < vs.val() && vs.val() <= 1e-4 {
        // At d = F-K = 0, the F,K Taylor jet is m*erf(vs/sqrt(8)) ± d/2
        // + d²*phi(vs/2)/(2*m*vs), m=(F+K)/2. Keep the d terms: F and K
        // have equal primals here but need not have the same sensitivities.
        let mid = forward - d * 0.5;
        let w = vs * vs;
        // Even the second derivative of the omitted O(vs^7) term is below
        // roundoff in this range. Multiply m*vs first for subnormal vs.
        let mass = mid * vs * (T::one() + w * (w / 640. - 1. / 24.)) / std::f64::consts::TAU.sqrt();
        let value = mass + d * if is_call { 0.5 } else { -0.5 };
        return if T::needs_second_order() {
            // The quadratic coefficient's derivatives do not enter this jet.
            value + (d * d / mid.val()) * (0.5 * (0.5 * vs.val()).norm_pdf()) / vs.val()
        } else {
            value
        };
    }
    if 0. < vs.val() && vs.val() <= 1e-4 && (d.val() / strike.val()).abs() <= 1e-4 {
        return small_near_option(forward.val(), strike, d, vs, is_call);
    }
    let d1 = ((forward / strike).ln() + T::from_f64(0.5) * vol * vol * expiry) / vs;
    let d2 = d1 - vs;
    if is_call {
        forward * d1.norm_cdf() - strike * d2.norm_cdf()
    } else {
        strike * (-d2).norm_cdf() - forward * (-d1).norm_cdf()
    }
}
// Centered Gaussian interval and analytic local jet in (D=F−K, K, s=σ√t).
// In these coordinates the direct derivative for a shared shift is the CDF
// interval itself, not a subtraction of two separately rounded deltas.
fn small_near_option<T: Real>(f: f64, k: T, d: T, std: T, call: bool) -> T {
    let (s, dk, kk) = (std.val(), d.val(), k.val());
    let r = dk / kk;
    let log = r.ln_1p();
    let u = if r.abs() < f64::MIN_POSITIVE && (kk * s).is_normal() {
        dk / (kk * s)
    } else if r.abs() < f64::MIN_POSITIVE {
        (dk / s) / kk
    } else {
        log / s
    };
    if u.abs() > 96. {
        return (if call { d } else { -d }).max_val(T::zero());
    }
    let (d1, d2) = (u + s / 2., u - s / 2.);
    let vega = scaled_normal_density(f, d1);
    // Midpoint expansion for Φ(u+s/2)−Φ(u−s/2); |u*s| and s are <= 0.00011.
    let (l2, s2) = (log * log, s * s);
    let correction = 1. + (l2 - s2) / 24. + (l2 * l2 - 6. * s2 * l2 + 3. * s2 * s2) / 1920.;
    let interval = (u.norm_pdf() * s) * correction;
    let delta = if call {
        d1.norm_cdf()
    } else {
        -(-d1).norm_cdf()
    };
    let price = if u.abs() < 12. {
        if call {
            dk.mul_add(d2.norm_cdf(), scaled_normal_density(f * s, u) * correction)
        } else {
            (-dk).mul_add(
                (-d1).norm_cdf(),
                scaled_normal_density(kk * s, u) * correction,
            )
        }
    } else {
        // Integrating Black vega from zero avoids subtracting two almost equal
        // tail terms. J=1-|u|Φ(-|u|)/φ(u) by the Mills-ratio expansion.
        let inv = 1. / (u * u);
        let mut term = inv;
        let mut j = term;
        for n in 1..48 {
            term *= -(2 * n + 1) as f64 * inv;
            j += term;
            if term.abs() <= f64::EPSILON * j {
                break;
            }
        }
        let j2 = (1. - u * u * j) / 3.;
        let time_value = scaled_normal_density(kk * s, u) * (0.5 * log).exp() * (j - s2 * j2 / 8.);
        (if call { dk } else { -dk }).max(0.) + time_value
    };
    let (dd, kl, ds) = (d - dk, k - kk, std - s);
    let linear = dd.mul_add(
        T::from_f64(delta),
        kl.mul_add(
            T::from_f64(interval),
            ds.mul_add(T::from_f64(vega), T::from_f64(price)),
        ),
    );
    if !T::needs_second_order() {
        return linear;
    }
    // Contract the Hessian before rounding the cancelling 1/s terms. Keep
    // (K δD − D δK)² on one scale so a proportional rate move has zero gamma.
    let phi = ScaledJetCoeff::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * d1 * d1);
    let rel = ScaledJetCoeff::from_f64(dk) / kk;
    let weight = phi * 0.5 / f / s / kk / kk;
    let cross = phi * u / s;
    let (k0, d0, one) = (T::from_f64(kk), T::from_f64(dk), T::one());
    linear
        + T::sum_products(&[
            (weight, [dd, k0, dd, k0]),
            (weight * -2., [dd, k0, kl, d0]),
            (weight, [kl, d0, kl, d0]),
            (phi * 0.5 - cross, [dd, ds, one, one]),
            (phi + (phi * 0.5 + cross) * rel, [kl, ds, one, one]),
            ((cross * u - phi * s * 0.25) * f * 0.5, [ds, ds, one, one]),
        ])
}
#[inline]
fn scaled_normal_density(scale: f64, x: f64) -> f64 {
    if x.abs() < 32. || scale == 0. {
        scale * x.norm_pdf()
    } else {
        (scale.ln() - 0.5 * x * x - 0.5 * std::f64::consts::TAU.ln()).exp()
    }
}
#[inline]
pub fn black76_price<T: Real>(
    forward: T,
    strike: T,
    vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> T {
    discount * black76_undiscounted(forward, strike, vol, expiry, is_call)
}
pub fn black_scholes_price<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    rate: T,
    dividend: T,
    is_call: bool,
) -> T {
    let f = spot * ((rate - dividend) * expiry).exp();
    let d = (-(rate) * expiry).exp();
    black76_price(f, strike, vol, expiry, d, is_call)
}

/// Black--Scholes spot delta with a continuous carry/dividend yield.
///
/// The boolean selects a call (`true`) or put (`false`).  Degenerate inputs
/// use the same intrinsic-value convention as [`black_scholes_price`], while
/// retaining the AD type of the inputs.
pub fn black_scholes_delta<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    rate: T,
    dividend: T,
    is_call: bool,
) -> T {
    if expiry.val() <= 0.0 {
        return T::from_f64(intrinsic_delta(spot.val(), strike.val(), is_call));
    }
    let carry = (-dividend * expiry).exp();
    if spot.val() <= 0.0 || strike.val() <= 0.0 {
        return carry * intrinsic_delta(spot.val(), strike.val(), is_call);
    }
    if vol.val() <= 0.0 {
        let forward = spot.val() * ((rate.val() - dividend.val()) * expiry.val()).exp();
        return carry * intrinsic_delta(forward, strike.val(), is_call);
    }
    let std_dev = vol * expiry.sqrt();
    if std_dev.val() <= 1e-4 {
        let forward = spot * ((rate - dividend) * expiry).exp();
        if let Some(d1) = small_black_d1(forward - strike, strike, std_dev) {
            return discounted_black_delta(d1, carry, is_call);
        }
    }
    let d1 = ((spot / strike).ln() + (rate - dividend + T::from_f64(0.5) * vol * vol) * expiry)
        / std_dev;
    discounted_black_delta(d1, carry, is_call)
}
/// Zero-price ATM uses the same fixed-ATM right-jet convention as
/// [`black76_undiscounted`]; zero-expiry volatility is unidentifiable.
pub fn implied_black_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    undiscounted_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    TapeScope::rollback_on_err(|| {
        if ![forward, strike, expiry, undiscounted_price]
            .iter()
            .all(|x| x.all_lanes_finite())
            || expiry.val() <= 0.0
        {
            return Err(VolError::InvalidInput);
        }
        implied_black_with_difference(
            forward,
            strike,
            forward - strike,
            expiry,
            undiscounted_price,
            is_call,
        )
    })
}

pub(crate) fn implied_black_with_difference<T: Real>(
    forward: T,
    strike: T,
    d: T,
    expiry: T,
    undiscounted_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    TapeScope::rollback_on_err(|| {
        if ![forward, strike, d, expiry, undiscounted_price]
            .iter()
            .all(|x| x.all_lanes_finite())
            || expiry.val() <= 0.0
        {
            return Err(VolError::InvalidInput);
        }
        let tv = undiscounted_price.val() - (if is_call { d.val() } else { -d.val() }).max(0.);
        let rel = d.val() / strike.val();
        // Work with the log ratio and normalized *time value* directly: recreating
        // these from rounded displaced rates would undo the small-spread pricing fix.
        let small = forward.val() > 0.
            && strike.val() > 0.
            && expiry.val() > 0.
            && d.val() != 0.
            && rel.abs() <= 1e-4
            && tv > 0.
            && tv / strike.val() <= 1e-4;
        let sigma = if small {
            let log = rel.ln_1p();
            ImpliedBlackVolatilityNormalised::builder()
                .log_moneyness(log)
                .normalised_price((tv / strike.val()) * (-0.5 * log).exp())
                .build()
                .and_then(|x| x.calculate::<DefaultSpecialFn>())
                .map(|v| v / expiry.val().sqrt())
        } else {
            ImpliedBlackVolatility::builder()
                .option_price(undiscounted_price.val())
                .forward(forward.val())
                .strike(strike.val())
                .expiry(expiry.val())
                .is_call(is_call)
                .build()
                .and_then(|x| x.calculate::<DefaultSpecialFn>())
        }
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or(VolError::SolverFailed)?;
        if d.val() == 0. && undiscounted_price.val() == 0.0 {
            let u = undiscounted_price * std::f64::consts::TAU.sqrt() / (forward * expiry.sqrt());
            let out = u + expiry * u * u * u / 24.0;
            if !out.all_lanes_finite() {
                return Err(VolError::SolverFailed);
            }
            return Ok(out);
        }
        let residual = |v: T| {
            black76_with_difference(forward, strike, d, v, expiry, is_call) - undiscounted_price
        };
        let ss = T::from_f64(sigma);
        let sq = expiry.sqrt();
        let d1 = if small {
            (d / strike).ln_1p() / (ss * sq) + (ss * sq) * 0.5
        } else {
            ((forward / strike).ln() + T::from_f64(0.5) * ss * ss * expiry) / (ss * sq)
        };
        let vega = forward * d1.norm_pdf() * sq;
        let volga = vega * d1 * (d1 - ss * sq) / ss;
        let out = try_ift_lift_1d(sigma, residual, vega, volga.val())
            .map_err(|_| VolError::SolverFailed)?;
        if !out.all_lanes_finite() {
            return Err(VolError::SolverFailed);
        }
        Ok(out)
    })
}

pub(crate) fn bracket_otm_vol_brent(
    initial_hi: f64,
    target_price: f64,
    tol: f64,
    max_iter: usize,
    price_fn: impl Fn(f64) -> f64,
) -> Result<f64, VolError> {
    let mut hi = initial_hi;
    for _ in 0..32 {
        if price_fn(hi) >= target_price {
            break;
        }
        hi *= 2.0;
    }
    brent_solve(|v| price_fn(v) - target_price, 0.0, hi, tol, max_iter)
        .map_err(|_| VolError::SolverFailed)
}

pub(crate) fn black_otm_primal_implied_vol(
    forward: f64,
    strike: f64,
    diff: f64,
    expiry: f64,
    otm_price: f64,
    is_call: bool,
    newton_polish_steps: usize,
) -> Result<f64, VolError> {
    if otm_price <= 0.0 {
        return Err(VolError::SolverFailed);
    }
    let mut sigma = if let Ok(v) =
        implied_black_with_difference(forward, strike, diff, expiry, otm_price, is_call)
        && v.is_finite()
        && v > 0.0
    {
        v
    } else {
        let init_hi = 4.0 / expiry.sqrt().max(1e-2);
        bracket_otm_vol_brent(init_hi, otm_price, 1e-15, 150, |v| {
            black76_undiscounted(forward, strike, v, expiry, is_call)
        })?
    };
    if newton_polish_steps > 0 {
        let sq = expiry.sqrt();
        let log_fk = (forward / strike).ln();
        for _ in 0..newton_polish_steps {
            let err = black76_undiscounted(forward, strike, sigma, expiry, is_call) - otm_price;
            let d1 = (log_fk + 0.5 * sigma * sigma * expiry) / (sigma * sq);
            let vega = forward * d1.norm_pdf() * sq;
            if vega <= 1e-24 {
                break;
            }
            let next = sigma - err / vega;
            if next > 0.0 && next.is_finite() {
                sigma = next;
            }
        }
    }
    Ok(sigma)
}

pub(crate) fn lift_black_otm_sigma<T: Real>(
    sigma: f64,
    forward: T,
    strike: T,
    expiry: T,
    otm_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    let ss = T::from_f64(sigma);
    let sq = expiry.sqrt();
    let d1 = ((forward / strike).ln() + T::from_f64(0.5) * ss * ss * expiry) / (ss * sq);
    let vega = forward * d1.norm_pdf() * sq;
    let volga = (vega * d1 * (d1 - ss * sq) / ss).val();
    try_ift_lift_1d(
        sigma,
        |v| black76_undiscounted(forward, strike, v, expiry, is_call) - otm_price,
        vega,
        volga,
    )
    .map_err(|_| VolError::SolverFailed)
}

pub(crate) fn lift_black_otm_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    otm_price: T,
    is_call: bool,
    newton_polish_steps: usize,
) -> Result<T, VolError> {
    if newton_polish_steps == 0
        && let Ok(iv) = implied_black_with_difference(
            forward,
            strike,
            forward - strike,
            expiry,
            otm_price,
            is_call,
        )
    {
        return Ok(iv);
    }
    let sigma = black_otm_primal_implied_vol(
        forward.val(),
        strike.val(),
        (forward - strike).val(),
        expiry.val(),
        otm_price.val(),
        is_call,
        newton_polish_steps,
    )?;
    lift_black_otm_sigma(sigma, forward, strike, expiry, otm_price, is_call)
}

/// Explicit four-input second-order wrapper for benchmark and risk callers.
pub fn implied_black_vol_dual2(
    forward: Dual2<4>,
    strike: Dual2<4>,
    expiry: Dual2<4>,
    undiscounted_price: Dual2<4>,
    is_call: bool,
) -> Result<Dual2<4>, VolError> {
    implied_black_vol(forward, strike, expiry, undiscounted_price, is_call)
}

/// Returns (price, delta, gamma, vega, theta, rho, vanna, volga).
/// At positive-time zero-vol ATM, vega is a fixed-ATM right derivative and
/// gamma is NaN (the deterministic forward payoff has a kink).
pub fn black76_greeks<T: Real>(
    forward: T,
    strike: T,
    vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> (T, T, T, T, T, T, T, T) {
    if expiry.val() <= 0.0 || vol.val() <= 0.0 || forward.val() <= 0.0 || strike.val() <= 0.0 {
        let p = black76_price(forward, strike, vol, expiry, discount, is_call);
        let delta_undisc = intrinsic_delta(forward.val(), strike.val(), is_call);
        let right_atm = expiry.val() > 0.0
            && vol.val() == 0.0
            && forward.val() > 0.0
            && forward.val() == strike.val();
        let vega = if right_atm {
            discount * forward * expiry.sqrt() * (vol * expiry.sqrt() * 0.5).norm_pdf()
        } else {
            T::zero()
        };
        return (
            p,
            discount * T::from_f64(delta_undisc),
            if right_atm {
                T::from_f64(f64::NAN)
            } else {
                T::zero()
            },
            vega,
            T::zero(),
            -expiry * p,
            T::zero(),
            T::zero(),
        );
    }
    let s = expiry.sqrt();
    let vs = vol * s;
    let d = forward - strike;
    let small_d1 = small_black_d1(d, strike, vs);
    let d1 = small_d1
        .unwrap_or_else(|| ((forward / strike).ln() + T::from_f64(0.5) * vol * vol * expiry) / vs);
    let d2 = d1 - vs;
    let pdf = d1.norm_pdf();
    let delta = discounted_black_delta(d1, discount, is_call);
    let undiscounted = if small_d1.is_some() {
        black76_with_difference(forward, strike, d, vol, expiry, is_call)
    } else if is_call {
        forward * d1.norm_cdf() - strike * d2.norm_cdf()
    } else {
        strike * (-d2).norm_cdf() - forward * (-d1).norm_cdf()
    };
    let p = discount * undiscounted;
    let gamma = discount * pdf / (forward * vol * s);
    let vega = discount * forward * pdf * s;
    let theta = -(discount * forward * pdf * vol) / (T::from_f64(2.0) * s);
    let rho = -expiry * p;
    let vanna = discount * pdf * s * (T::one() - d1 / vs);
    let volga = vega * d1 * d2 / vol;
    (p, delta, gamma, vega, theta, rho, vanna, volga)
}
