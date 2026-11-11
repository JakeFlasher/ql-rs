use implied_vol::{DefaultSpecialFn, ImpliedBlackVolatility};
use ql_ad::{Dual2, Real, ift_lift_1d};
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

/// At zero volatility and positive-time ATM, returns fixed-forward/strike
/// right volatility jets. The caller must keep F and K equal in every lane;
/// primal equality alone does not identify a joint F/K/volatility Hessian.
#[inline]
pub fn black76_undiscounted<T: Real>(forward: T, strike: T, vol: T, expiry: T, is_call: bool) -> T {
    if forward.val().is_nan()
        || strike.val().is_nan()
        || vol.val().is_nan()
        || expiry.val().is_nan()
    {
        return T::from_f64(f64::NAN);
    }
    let intrinsic = if is_call {
        (forward - strike).max_val(T::zero())
    } else {
        (strike - forward).max_val(T::zero())
    };
    if expiry.val() <= 0.0 || forward.val() <= 0.0 || strike.val() <= 0.0 {
        return intrinsic;
    }
    if vol.val() <= 0.0 {
        if vol.val() == 0.0 && forward.val() == strike.val() {
            let v = vol * expiry.sqrt();
            return forward * (v - v * v * v / 24.0) / std::f64::consts::TAU.sqrt();
        }
        return intrinsic;
    }
    let s = expiry.sqrt();
    let vs = vol * s;
    let d1 = ((forward / strike).ln() + T::from_f64(0.5) * vol * vol * expiry) / vs;
    let d2 = d1 - vs;
    if is_call {
        forward * d1.norm_cdf() - strike * d2.norm_cdf()
    } else {
        strike * (-d2).norm_cdf() - forward * (-d1).norm_cdf()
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
    if expiry.val() <= 0.0 || spot.val() <= 0.0 || strike.val() <= 0.0 {
        return T::from_f64(intrinsic_delta(spot.val(), strike.val(), is_call));
    }
    if vol.val() <= 0.0 {
        let carry = (-dividend * expiry).exp();
        let discounted_strike = strike * (-rate * expiry).exp();
        return carry * intrinsic_delta((spot * carry).val(), discounted_strike.val(), is_call);
    }
    let sqrt_t = expiry.sqrt();
    let d1 = ((spot / strike).ln() + (rate - dividend + T::from_f64(0.5) * vol * vol) * expiry)
        / (vol * sqrt_t);
    let discount = (-dividend * expiry).exp();
    if is_call {
        discount * d1.norm_cdf()
    } else {
        discount * (d1.norm_cdf() - T::one())
    }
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
    if expiry.val() <= 0.0 {
        return Err(VolError::InvalidInput);
    }
    let sigma = ImpliedBlackVolatility::builder()
        .forward(forward.val())
        .strike(strike.val())
        .expiry(expiry.val())
        .option_price(undiscounted_price.val())
        .is_call(is_call)
        .build()
        .and_then(|x| x.calculate::<DefaultSpecialFn>())
        .ok_or(VolError::SolverFailed)?;
    if forward.val() == strike.val() && undiscounted_price.val() == 0.0 {
        let u = undiscounted_price * std::f64::consts::TAU.sqrt() / (forward * expiry.sqrt());
        return Ok(u + expiry * u * u * u / 24.0);
    }
    let residual =
        |v: T| black76_undiscounted(forward, strike, v, expiry, is_call) - undiscounted_price;
    let ss = T::from_f64(sigma);
    let sq = expiry.sqrt();
    let d1 = ((forward / strike).ln() + T::from_f64(0.5) * ss * ss * expiry) / (ss * sq);
    let vega = forward * d1.norm_pdf() * sq;
    let volga = vega * d1 * (d1 - ss * sq) / ss;
    Ok(ift_lift_1d(sigma, residual, vega, volga.val()))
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
    let d1 = ((forward / strike).ln() + T::from_f64(0.5) * vol * vol * expiry) / vs;
    let d2 = d1 - vs;
    let pdf = d1.norm_pdf();
    let (undiscounted, delta) = if is_call {
        let n1 = d1.norm_cdf();
        let n2 = d2.norm_cdf();
        (forward * n1 - strike * n2, discount * n1)
    } else {
        let n1 = (-d1).norm_cdf();
        let n2 = (-d2).norm_cdf();
        (strike * n2 - forward * n1, -discount * n1)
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
