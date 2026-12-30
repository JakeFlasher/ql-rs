//! Simple chooser and quanto Black--Scholes analytics.

use crate::{DecisionVanilla, EquityDecisionError, EquityDecisionLaw};
use ql_ad::{Real, TapeScope};
use ql_instruments::OptionType;
use ql_vol::{black_scholes_price, black76_price_with_difference};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ComplexChooserSpec<T: Real> {
    pub spot: T,
    pub strike_call: T,
    pub strike_put: T,
    pub choosing_time: T,
    pub call_expiry: T,
    pub put_expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

/// Rubinstein simple chooser with decision date `chooser_time`.  The holder
/// chooses a call or put with common maturity `expiry`; the decomposition is
/// a vanilla call plus a put with adjusted strike and expiry at the decision
/// date.
#[allow(clippy::too_many_arguments)]
pub fn price_simple_chooser<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    chooser_time: T,
) -> T {
    black_scholes_price(spot, strike, vol, expiry, rate, dividend, true)
        + chooser_put(spot, strike, rate, dividend, vol, expiry, chooser_time)
}

fn chooser_put<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    chooser_time: T,
) -> T {
    let tc = chooser_time
        .max_val(T::zero())
        .min_val(expiry.max_val(T::zero()));
    // The discounted strike and prepaid spot both run to final maturity.
    // Only the uncertainty stops on the choice date.
    let effective = if tc.val() > 0. {
        vol * (tc.sqrt() / expiry.sqrt())
    } else {
        T::zero()
    };
    black_scholes_price(spot, strike, effective, expiry, rate, dividend, false)
}

/// Quanto European option.  Under the domestic measure the foreign asset's
/// effective dividend yield is `r_dom - r_for + rho*sigma_s*sigma_fx`
/// (giving drift `r_dom - effective_div = r_for - rho*sigma_s*sigma_fx`).
#[allow(clippy::too_many_arguments)]
pub fn price_quanto_option<T: Real>(
    spot: T,
    strike: T,
    vol_asset: T,
    expiry: T,
    domestic_rate: T,
    foreign_rate: T,
    fx_vol: T,
    correlation: T,
    is_call: bool,
) -> T {
    let carry = foreign_rate - correlation * vol_asset * fx_vol;
    let growth = carry * expiry;
    let funding = domestic_rate * expiry;
    if !(spot.val() * growth.val().exp()).is_normal() || !(-funding.val()).exp().is_normal() {
        return black_scholes_price(
            spot,
            strike,
            vol_asset,
            expiry,
            domestic_rate,
            domestic_rate - carry,
            is_call,
        );
    }
    let (forward, gap) = crate::forward_and_gap(spot, strike, growth);
    black76_price_with_difference(
        forward,
        strike,
        gap,
        vol_asset,
        expiry,
        (-funding).exp(),
        is_call,
    )
}

pub fn price_complex_chooser<T: Real>(s: &ComplexChooserSpec<T>) -> T {
    let tc = s.choosing_time;
    if tc.val() <= 0. || s.vol.val() == 0. || s.spot.val() == 0. {
        // No information arrives before the choice. Compare present values,
        // including each daughter's own payment date.
        let value =
            |k, t, call| black_scholes_price(s.spot, k, s.vol, t, s.rate, s.div_yield, call);
        return value(s.strike_call, s.call_expiry, true).max_val(value(
            s.strike_put,
            s.put_expiry,
            false,
        ));
    }
    TapeScope::rollback_on_err(|| {
        let branch = |is_call, strike, expiry: T| {
            let rem = expiry - tc;
            DecisionVanilla {
                is_call,
                forward: s.spot * ((s.rate - s.div_yield) * expiry).exp(),
                strike,
                discount: (-s.rate * rem).exp(),
                stddev: if rem.val() == 0. {
                    T::zero()
                } else {
                    s.vol * rem.sqrt()
                },
            }
        };
        let call = branch(true, s.strike_call, s.call_expiry);
        let put = if s.call_expiry.same_value_and_risk(&s.put_expiry) {
            DecisionVanilla {
                is_call: false,
                strike: s.strike_put,
                ..call
            }
        } else {
            branch(false, s.strike_put, s.put_expiry)
        };
        let law = EquityDecisionLaw::Chooser { call, put };
        let mark = law.expectation(s.vol * tc.sqrt())?.value * (-s.rate * tc).exp();
        mark.all_lanes_finite()
            .then_some(mark)
            .ok_or(EquityDecisionError::Numerical)
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Convenience alias accepting an instrument option type.
#[allow(clippy::too_many_arguments)]
pub fn price_quanto_option_type<T: Real>(
    spot: T,
    strike: T,
    vol_asset: T,
    expiry: T,
    domestic_rate: T,
    foreign_rate: T,
    fx_vol: T,
    correlation: T,
    option_type: OptionType,
) -> T {
    price_quanto_option(
        spot,
        strike,
        vol_asset,
        expiry,
        domestic_rate,
        foreign_rate,
        fx_vol,
        correlation,
        option_type.is_call(),
    )
}
// Bouzoubaa & Osseiran (2010) & Haug (2007) Rubinstein (1991) Chooser Option
// Put–Call Parity Decomposition & Decision-Flexibility Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinChooserOptionSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub volatility: T,
    pub choice_date_tc: T,
    pub final_maturity_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinChooserOptionReport<T: Real = f64> {
    pub underlying_call_t: T,
    pub underlying_put_t: T,
    pub choice_date_effective_put_tc: T,
    pub rubinstein_chooser_price: T,
    pub straddle_upper_bound: T,
    pub decision_flexibility_premium: T,
}

pub fn evaluate_rubinstein_simple_chooser_option<T: Real>(
    spec: &RubinsteinChooserOptionSpec<T>,
) -> RubinsteinChooserOptionReport<T> {
    let s = spec.spot_price;
    let k = spec.strike_price;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let v = spec.volatility;
    let t = spec.final_maturity_t;
    let call_t = black_scholes_price(s, k, v, t, r, q, true);
    let put_t = black_scholes_price(s, k, v, t, r, q, false);
    let put_tc = chooser_put(s, k, r, q, v, t, spec.choice_date_tc);
    let chooser = call_t + put_tc;
    let straddle = call_t + put_t;
    let max_cp = if call_t > put_t { call_t } else { put_t };
    let flex_prem = chooser - max_cp;

    RubinsteinChooserOptionReport {
        underlying_call_t: call_t,
        underlying_put_t: put_t,
        choice_date_effective_put_tc: put_tc,
        rubinstein_chooser_price: chooser,
        straddle_upper_bound: straddle,
        decision_flexibility_premium: flex_prem,
    }
}
