use crate::black::{VolError, bracket_otm_vol_brent};
use implied_vol::{DefaultSpecialFn, ImpliedNormalVolatility};
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
const FRAC_1_SQRT_2PI: f64 = 0.3989422804014327;
pub fn bachelier_price<T: Real>(
    forward: T,
    strike: T,
    normal_vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> T {
    if forward.val().is_nan()
        || strike.val().is_nan()
        || normal_vol.val().is_nan()
        || expiry.val().is_nan()
        || discount.val().is_nan()
    {
        return T::from_f64(f64::NAN);
    }
    if expiry.val() <= 0.0 || normal_vol.val() <= 0.0 {
        // Fixed-ATM right volatility derivative, not a joint F/K/vol Hessian.
        if expiry.val() > 0.0 && normal_vol.val() == 0.0 && forward.val() == strike.val() {
            return discount * normal_vol * expiry.sqrt() * FRAC_1_SQRT_2PI;
        }
        return discount
            * if is_call {
                (forward - strike).max_val(T::zero())
            } else {
                (strike - forward).max_val(T::zero())
            };
    }
    let s = normal_vol * expiry.sqrt();
    let d = (forward - strike) / s;
    let p = if is_call {
        (forward - strike) * d.norm_cdf() + s * d.norm_pdf()
    } else {
        (strike - forward) * (-d).norm_cdf() + s * d.norm_pdf()
    };
    discount * p
}
pub fn implied_normal_vol<T: Real>(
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
        {
            return Err(VolError::InvalidInput);
        }
        let sigma = ImpliedNormalVolatility::builder()
            .forward(forward.val())
            .strike(strike.val())
            .expiry(expiry.val())
            .option_price(undiscounted_price.val())
            .is_call(is_call)
            .build()
            .and_then(|x| x.calculate::<DefaultSpecialFn>())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or(VolError::SolverFailed)?;
        // The validated fixed-ATM inverse is linear in undiscounted price,
        // including its positive-time right derivative at zero price.
        if expiry.val() > 0.0 && forward.val() == strike.val() && undiscounted_price.val() == 0.0 {
            let out = undiscounted_price * (T::from_f64(std::f64::consts::TAU) / expiry).sqrt();
            if !out.all_lanes_finite() {
                return Err(VolError::SolverFailed);
            }
            return Ok(out);
        }
        if sigma == 0.0 {
            return Ok(T::zero());
        }
        let residual = |v: T| {
            bachelier_price(forward, strike, v, expiry, T::one(), is_call) - undiscounted_price
        };
        let ss = T::from_f64(sigma);
        let sq = expiry.sqrt();
        let d = (forward - strike) / (ss * sq);
        let vega = sq * d.norm_pdf();
        let volga = vega * d * d / ss;
        let out = try_ift_lift_1d(sigma, residual, vega, volga.val())
            .map_err(|_| VolError::SolverFailed)?;
        if !out.all_lanes_finite() {
            return Err(VolError::SolverFailed);
        }
        Ok(out)
    })
}

pub(crate) fn bachelier_otm_primal_implied_vol(
    forward: f64,
    strike: f64,
    expiry: f64,
    otm_price: f64,
    is_call: bool,
    newton_polish_steps: usize,
) -> Result<f64, VolError> {
    if otm_price <= 0.0 {
        return Err(VolError::SolverFailed);
    }
    let mut sigma = if let Some(v) = ImpliedNormalVolatility::builder()
        .forward(forward)
        .strike(strike)
        .expiry(expiry)
        .option_price(otm_price)
        .is_call(is_call)
        .build()
        .and_then(|x| x.calculate::<DefaultSpecialFn>())
        && v.is_finite()
        && v > 0.0
    {
        v
    } else {
        let init_hi = ((otm_price + (forward - strike).abs()) * 4.0 / expiry.sqrt()).max(1e-2);
        bracket_otm_vol_brent(init_hi, otm_price, 1e-15, 120, |v| {
            bachelier_price(forward, strike, v, expiry, 1.0, is_call)
        })?
    };
    if newton_polish_steps > 0 {
        let sq = expiry.sqrt();
        for _ in 0..newton_polish_steps {
            let err = bachelier_price(forward, strike, sigma, expiry, 1.0, is_call) - otm_price;
            let d = (forward - strike) / (sigma * sq);
            let vega = sq * d.norm_pdf();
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

pub(crate) fn lift_bachelier_otm_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    otm_price: T,
    is_call: bool,
    newton_polish_steps: usize,
) -> Result<T, VolError> {
    let sigma = bachelier_otm_primal_implied_vol(
        forward.val(),
        strike.val(),
        expiry.val(),
        otm_price.val(),
        is_call,
        newton_polish_steps,
    )?;
    let ss = T::from_f64(sigma);
    let sq = expiry.sqrt();
    let d = (forward - strike) / (ss * sq);
    let vega = sq * d.norm_pdf();
    let volga = (vega * d * d / ss).val();
    try_ift_lift_1d(
        sigma,
        |v| bachelier_price(forward, strike, v, expiry, T::one(), is_call) - otm_price,
        vega,
        volga,
    )
    .map_err(|_| VolError::SolverFailed)
}
/// At positive-time deterministic ATM, delta/gamma are undefined; vega
/// retains the fixed-ATM right-volatility derivative.
pub fn bachelier_greeks<T: Real>(
    forward: T,
    strike: T,
    vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> (T, T, T, T, T, T, T, T) {
    if expiry.val() <= 0.0 || vol.val() <= 0.0 {
        let price = bachelier_price(forward, strike, vol, expiry, discount, is_call);
        let atm_kink = expiry.val() > 0.0 && vol.val() == 0.0 && forward.val() == strike.val();
        let vega = if atm_kink {
            discount * expiry.sqrt() * FRAC_1_SQRT_2PI
        } else {
            T::zero()
        };
        let delta_undisc = if is_call {
            if forward.val() > strike.val() {
                1.0
            } else if forward.val() < strike.val() {
                0.0
            } else {
                0.5
            }
        } else if forward.val() < strike.val() {
            -1.0
        } else if forward.val() > strike.val() {
            0.0
        } else {
            -0.5
        };
        return (
            price,
            if atm_kink {
                T::from_f64(f64::NAN)
            } else {
                discount * delta_undisc
            },
            if atm_kink {
                T::from_f64(f64::NAN)
            } else {
                T::zero()
            },
            vega,
            T::zero(),
            -expiry * price,
            T::zero(),
            T::zero(),
        );
    }
    let sqrt_t = expiry.sqrt();
    let s = vol * sqrt_t;
    let d = (forward - strike) / s;
    let pdf = d.norm_pdf();
    let (undiscounted, delta) = if is_call {
        let cdf = d.norm_cdf();
        ((forward - strike) * cdf + s * pdf, discount * cdf)
    } else {
        let cdf = (-d).norm_cdf();
        ((strike - forward) * cdf + s * pdf, -discount * cdf)
    };
    let price = discount * undiscounted;
    let gamma = discount * pdf / s;
    let vega = discount * sqrt_t * pdf;
    let theta = discount * (-T::from_f64(0.5) * vol / sqrt_t) * pdf;
    let rho = -expiry * price;
    let vanna = -discount * d * pdf / vol;
    let volga = discount * sqrt_t * pdf * d * d / vol;
    (price, delta, gamma, vega, theta, rho, vanna, volga)
}
