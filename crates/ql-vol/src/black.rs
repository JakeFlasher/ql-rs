use crate::bachelier::{AtmRisk, fixed_atm, intrinsic_rho};
use crate::implied::{Distribution, Otm, fixed_atm_inverse};
use ql_ad::{Dual2, Real, ScaledJetCoeff, TapeScope};
use ql_math::scaled_math::forward_gap;
use thiserror::Error;
pub(crate) mod scaled;
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum VolError {
    #[error("invalid option inputs")]
    InvalidInput,
    #[error("implied volatility solver failed")]
    SolverFailed,
}
pub(crate) fn intrinsic_delta(forward: f64, strike: f64, is_call: bool) -> f64 {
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

const SMALL_WIDTH: f64 = 0.002;

#[inline]
fn small_gap(gap: f64, k: f64, s: f64) -> bool {
    0. < s && s <= SMALL_WIDTH && gap.abs() <= 0.004 * k
}

fn small_black_d1<T: Real>(gap: T, strike: T, std_dev: T) -> Option<T> {
    small_gap(gap.val(), strike.val(), std_dev.val())
        .then(|| (gap / strike).ln_1p() / std_dev + std_dev * 0.5)
}

/// Value of a cash digital with total standard deviation `std_dev`.
/// Supply the discounted cash amount and the forward-minus-strike gap
/// before any common displacement. Deterministic equality pays half cash.
pub fn black76_digital_with_difference<T: Real>(
    forward: T,
    strike: T,
    gap: T,
    std_dev: T,
    cash: T,
    is_call: bool,
) -> T {
    let sign = if is_call { 1. } else { -1. };
    if std_dev.val() <= 0. || forward.val() <= 0. || strike.val() <= 0. {
        return cash * (sign * intrinsic_delta(gap.val(), 0., is_call));
    }
    let raw = [forward.val(), strike.val(), std_dev.val(), 1., cash.val()];
    match scaled::region(raw, gap.val()) {
        scaled::Region::Intrinsic => {
            return if sign * gap.val() > 0. {
                cash
            } else {
                T::zero()
            };
        }
        scaled::Region::Direct => {}
        _ => {
            return scaled::Black::new(raw, gap.val(), is_call)
                .digital(forward, strike, gap, std_dev, cash, sign);
        }
    }
    let log = if gap.val().abs() <= 0.5 * strike.val() {
        (gap / strike).ln_1p()
    } else {
        (forward / strike).ln()
    };
    cash * ((log / std_dev - std_dev * 0.5) * sign).norm_cdf()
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
    black76_price_with_difference(forward, strike, d, vol, expiry, T::one(), is_call)
}

/// Discounted version of [`black76_with_difference`]. Supplying the
/// discount or cash annuity here preserves representable tail prices
/// even if the corresponding unit premium rounds to zero.
#[inline]
pub fn black76_price_with_difference<T: Real>(
    forward: T,
    strike: T,
    d: T,
    vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> T {
    let args = [forward, strike, vol, expiry, discount];
    if !(forward.val() > 0. && strike.val() > 0. && expiry.val() > 0. && vol.val() > 0.) {
        if args.iter().any(|x| x.val().is_nan()) {
            return T::from_f64(f64::NAN);
        }
        if vol.val() == 0. && d.val() == 0. && expiry.val() > 0. && forward.val() > 0. {
            return fixed_atm(
                Some((forward, ScaledJetCoeff::from_f64(1.))),
                vol,
                expiry,
                discount,
                AtmRisk::Price,
            );
        }
        return discount * (if is_call { d } else { -d }).max_val(T::zero());
    }
    match scaled::region(args.map(Real::val), d.val()) {
        scaled::Region::Direct => {
            discount * ordinary_price(forward, strike, d, vol, expiry, is_call)
        }
        scaled::Region::Intrinsic => discount * (if is_call { d } else { -d }).max_val(T::zero()),
        region @ scaled::Region::Tail(..) => scaled::tail_price(region, args, d, is_call),
        scaled::Region::Scaled => {
            let point = scaled::Black::new(args.map(Real::val), d.val(), is_call);
            point.price(args, Some(d), T::one())
        }
    }
}

fn ordinary_price<T: Real>(forward: T, strike: T, d: T, vol: T, expiry: T, is_call: bool) -> T {
    let s = expiry.sqrt();
    let vs = vol * s;
    if small_gap(d.val(), strike.val(), vs.val()) {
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
    let u = if r.abs() < f64::MIN_POSITIVE {
        dk / (kk * s)
    } else {
        log / s
    };
    let (d1, d2) = (u + s / 2., u - s / 2.);
    // Midpoint expansion for Φ(u+s/2)−Φ(u−s/2); |u*s| < 0.0041 and s <= 0.002.
    let (l2, s2) = (log * log, s * s);
    let correction = 1. + (l2 - s2) / 24. + (l2 * l2 - 6. * s2 * l2 + 3. * s2 * s2) / 1920.;
    let interval = (u.norm_pdf() * s) * correction;
    let price = if call {
        dk.mul_add(d2.norm_cdf(), f * interval)
    } else {
        (-dk).mul_add((-d1).norm_cdf(), kk * interval)
    };
    if !T::needs_second_order() && ![d, k, std].iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(price);
    }
    if T::derivative_order() > 2 {
        let raw = [f, kk, s, 1., 1.];
        let point = scaled::Black::with_premium(raw, dk, call, Some(price));
        return point.price(
            [T::from_f64(f), k, std, T::one(), T::one()],
            Some(d),
            T::one(),
        );
    }
    let delta = if call {
        d1.norm_cdf()
    } else {
        -(-d1).norm_cdf()
    };
    let phi = d1.norm_pdf();
    let vega = f * phi;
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
    // Complete the square before contracting the 1/s terms. This keeps
    // proportional cash and volatility moves on their common scale.
    let m = dd - kl * r - ds * (f * u);
    let cross = dd * 0.5 + kl * (1. + 0.5 * r) - ds * (f * s * 0.125);
    // Scale both factors before squaring. A squared seed can overflow
    // or underflow even if its contribution to the price is finite.
    let normalized = m * (0.5 * phi / f / s).sqrt();
    linear + (normalized * normalized + ds * cross * phi)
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
    black76_price_with_difference(
        forward,
        strike,
        forward - strike,
        vol,
        expiry,
        discount,
        is_call,
    )
}

/// Whether Black pricing uses scaled prepaid cash instead of a quoted forward.
#[doc(hidden)]
pub fn wide_carry(s: f64, k: f64, t: f64, r: f64, q: f64) -> bool {
    t > 0.
        && s > 0.
        && k > 0.
        && ((r - q).abs() * t > 600.
            || !(1e-40..=1e40).contains(&s)
            || r.abs() * t > 700.
            || q.abs() * t > 700.)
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
    if wide_carry(
        spot.val(),
        strike.val(),
        expiry.val(),
        rate.val(),
        dividend.val(),
    ) {
        return scaled::Black::spot([spot, strike, vol, expiry, rate, dividend], is_call, false);
    }
    let carry = (rate - dividend) * expiry;
    let f = spot * carry.exp();
    let d = (-rate * expiry).exp();
    black76_price_with_difference(
        f,
        strike,
        forward_gap(spot, strike, carry, f),
        vol,
        expiry,
        d,
        is_call,
    )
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
    let args = [spot, strike, vol, expiry, rate, dividend];
    if wide_carry(
        spot.val(),
        strike.val(),
        expiry.val(),
        rate.val(),
        dividend.val(),
    ) {
        return scaled::Black::spot(args, is_call, true);
    }
    let carry = (-dividend * expiry).exp();
    if spot.val() <= 0.0 || strike.val() <= 0.0 {
        return carry * intrinsic_delta(spot.val(), strike.val(), is_call);
    }
    let growth = (rate.val() - dividend.val()) * expiry.val();
    if vol.val() <= 0.0 {
        let gap = forward_gap(spot.val(), strike.val(), growth, spot.val() * growth.exp());
        return carry * intrinsic_delta(gap, 0., is_call);
    }
    let f = spot.val() * growth.exp();
    if scaled::needed(
        [f, strike.val(), vol.val(), expiry.val(), carry.val()],
        f - strike.val(),
    ) {
        return scaled::Black::spot(args, is_call, true);
    }
    let std_dev = vol * expiry.sqrt();
    if std_dev.val() <= SMALL_WIDTH {
        let carry_rate = (rate - dividend) * expiry;
        let gap = forward_gap(spot, strike, carry_rate, spot * carry_rate.exp());
        if let Some(d1) = small_black_d1(gap, strike, std_dev) {
            return discounted_black_delta(d1, carry, is_call);
        }
    }
    let d1 = ((spot / strike).ln() + (rate - dividend + T::from_f64(0.5) * vol * vol) * expiry)
        / std_dev;
    discounted_black_delta(d1, carry, is_call)
}
// Subtract discounted intrinsic in one sum. Rounding F−K before
// applying parity can erase most of the time value of an ITM quote.
pub(crate) fn quoted_time_value<T: Real>(
    forward: T,
    strike: T,
    discount: T,
    price: T,
    call: bool,
) -> (T, bool) {
    let (a, b) = if call {
        (forward, strike)
    } else {
        (strike, forward)
    };
    if a.val() <= b.val() {
        return (price, call);
    }
    // A quote at displayed intrinsic keeps its existing boundary treatment.
    if price.val() == (a.val() - b.val()) * discount.val() {
        return (T::zero(), !call);
    }
    let one = ScaledJetCoeff::from_f64(1.);
    let premium = T::sum_products(&[
        (one, [price, T::one()]),
        (-one, [discount, a]),
        (one, [discount, b]),
    ]);
    (premium, !call)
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
    implied_black(forward, strike, None, expiry, undiscounted_price, is_call)
}

/// Invert [`black76_with_difference`] without losing a spread to rounding
/// after a common displacement. Pass the shifted levels and the original
/// forward minus strike, including the same sensitivities as their difference.
/// The premium is undiscounted. Zero-price ATM follows [`implied_black_vol`].
pub fn implied_black_with_difference<T: Real>(
    forward: T,
    strike: T,
    gap: T,
    expiry: T,
    undiscounted_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    implied_black(
        forward,
        strike,
        Some(gap),
        expiry,
        undiscounted_price,
        is_call,
    )
}

fn implied_black<T: Real>(
    forward: T,
    strike: T,
    difference: Option<T>,
    expiry: T,
    undiscounted_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    TapeScope::rollback_on_err(|| {
        let gap = difference.unwrap_or_else(|| forward - strike);
        if ![forward, strike, gap, expiry, undiscounted_price]
            .iter()
            .all(Real::all_lanes_finite)
            || expiry.val() <= 0.
        {
            return Err(VolError::InvalidInput);
        }
        let cap = if is_call { forward } else { strike };
        if forward.val() <= 0. || strike.val() <= 0. || undiscounted_price.val() >= cap.val() {
            return Err(VolError::SolverFailed);
        }
        if gap.val() == 0. && undiscounted_price.val() == 0. {
            return fixed_atm_inverse(Some(forward), expiry, undiscounted_price);
        }
        let (a, b) = if difference.is_some() {
            (gap, T::zero())
        } else {
            (forward, strike)
        };
        let (premium, call) = quoted_time_value(a, b, T::one(), undiscounted_price, is_call);
        let quote = Otm {
            law: Distribution::Black { gap },
            forward,
            strike,
            expiry,
            discount: T::one(),
            premium,
            call,
        };
        if quote.near_black_cap(premium.val()) {
            let w = ScaledJetCoeff::from_f64;
            let gap = difference.map_or_else(|| w(forward.val()) - w(strike.val()), |d| w(d.val()));
            let cap = w(forward.val().min(strike.val()));
            return quote.implied_black_near_cap(undiscounted_price, is_call, gap, cap);
        }
        quote.implied_vol(0)
    })
}

pub(crate) fn lift_black_otm_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    premium: T,
    call: bool,
    newton_polish_steps: usize,
) -> Result<T, VolError> {
    TapeScope::rollback_on_err(|| {
        Otm {
            law: Distribution::Black {
                gap: forward - strike,
            },
            forward,
            strike,
            expiry,
            discount: T::one(),
            premium,
            call,
        }
        .implied_vol(newton_polish_steps)
    })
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
        let (vega, rho) = if right_atm {
            let risk = |kind| {
                fixed_atm(
                    Some((forward, ScaledJetCoeff::from_f64(1.))),
                    vol,
                    expiry,
                    discount,
                    kind,
                )
            };
            (risk(AtmRisk::Vega), risk(AtmRisk::Rho))
        } else {
            (
                T::zero(),
                intrinsic_rho(forward, strike, expiry, discount, is_call, p),
            )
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
            rho,
            T::zero(),
            T::zero(),
        );
    }
    let d = forward - strike;
    let args = [forward, strike, vol, expiry, discount];
    let raw = args.map(Real::val);
    let region = scaled::region(raw, d.val());
    if !matches!(region, scaled::Region::Direct) {
        let point = scaled::Black::with_premium(
            raw,
            d.val(),
            is_call,
            region.tail_value(raw, d.val(), is_call),
        );
        use scaled::Sensitivity::*;
        let p = point.price(args, Some(d), T::one());
        if T::derivative_order() > 2 {
            let [delta, gamma, vega, theta, vanna, volga] =
                point.partials(0., false).nested_greeks(args);
            let rho = point.price(args, Some(d), -expiry);
            return (p, delta, gamma, vega, theta, rho, vanna, volga);
        }
        let risk = |kind| point.greek(args, kind);
        return (
            p,
            risk(Delta),
            risk(Gamma),
            risk(Vega),
            risk(Theta),
            point.price(args, Some(d), -expiry),
            risk(Vanna),
            risk(Volga),
        );
    }
    let s = expiry.sqrt();
    let vs = vol * s;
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
