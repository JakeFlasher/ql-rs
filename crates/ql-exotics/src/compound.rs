use crate::{DecisionVanilla, EquityDecisionError};
use ql_ad::{Real, TapeScope};
use ql_instruments::OptionType;
use ql_vol::{black_scholes_price, black76_price_with_difference};

/// Mean and variance of a tight vertical spread in units of its own width.
/// Integrate the digital over strike, using the complementary payoff near
/// the cap so its small variance survives subtraction of the squared mean.
pub(crate) fn narrow_spread<T: Real>(
    forward: T,
    strike: T,
    gap: T,
    width: T,
    stddev: T,
    is_call: bool,
) -> Option<(T, T)> {
    if !(stddev.val() > 0.
        && forward.val() > 0.
        && strike.val() > 0.
        && width.val() >= 0.
        && width.val() / strike.val() <= 1e-3 * stddev.val().min(1.))
    {
        return None;
    }
    let m = if gap.val().abs() < 0.5 * strike.val() {
        (gap / strike).ln_1p()
    } else {
        ql_math::scaled_math::log_ratio(forward, strike)
    };
    let sign = if is_call { 1. } else { -1. };
    let shift = width / strike * sign;
    let complement = sign * (m.val() / stddev.val() - stddev.val() * 0.5) > 0.;
    let (mut first, mut second) = (T::zero(), T::zero());
    let rule = ql_math::quadrature::gauss_legendre(4);
    for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
        let u = (1. + x) * 0.5;
        let d2 = (m - (shift * u).ln_1p()) / stddev - stddev * 0.5;
        let p = (d2 * if complement { -sign } else { sign }).norm_cdf() * (w * 0.5);
        first += p;
        second += p * (2. * if complement { 1. - u } else { u });
    }
    let mean = if complement { T::one() - first } else { first };
    Some((mean, second - first * first))
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CompoundOptionSpec<T: Real> {
    pub mother_type: OptionType,
    pub daughter_type: OptionType,
    pub spot: T,
    pub strike_mother: T,
    pub strike_daughter: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry_mother: T,
    pub expiry_daughter: T,
}

/// A daughter expiring with the mother leaves a piecewise-linear payoff.
/// Earlier daughter dates retain the legacy coincident-expiry convention.
fn terminal_compound_value<T: Real>(spec: &CompoundOptionSpec<T>) -> T {
    let t = spec.expiry_mother.max_val(T::zero());
    let df_r = (-spec.rate * t).exp();
    let k = spec.strike_daughter;
    let fee = spec.strike_mother;
    let call = spec.daughter_type.is_call();
    let shift = if call { fee } else { -fee };
    let vol = spec.vol.max_val(T::zero());
    let (forward, gap) = crate::forward_and_gap(spec.spot, k, (spec.rate - spec.div_yield) * t);
    let bs = |offset: T, is_call: bool| {
        let strike = k + offset;
        if strike.val() <= 0.0 {
            if is_call {
                spec.spot * (-spec.div_yield * t).exp() - strike * df_r
            } else {
                T::zero()
            }
        } else if forward.val().is_normal() && df_r.val().is_normal() {
            black76_price_with_difference(forward, strike, gap - offset, vol, t, df_r, is_call)
        } else {
            black_scholes_price(
                spec.spot,
                strike,
                vol,
                t,
                spec.rate,
                spec.div_yield,
                is_call,
            )
        }
    };
    if spec.mother_type.is_call() {
        return bs(shift, call);
    }
    let cash = fee * df_r;
    if fee.val() >= 0. && k.val() >= 0. {
        // A put on a call is a put spread. A put on a put is a call spread.
        if t.val() > 0.
            && vol.val() > 0.
            && let Some((mean, _)) =
                narrow_spread(forward, k + shift, gap - shift, fee, vol * t.sqrt(), !call)
        {
            return cash * mean;
        }
        if (call && gap.val() > 0.) || (!call && gap.val() < 0.) {
            return bs(shift, !call) - bs(T::zero(), !call);
        }
    }
    cash - bs(T::zero(), call) + bs(shift, call)
}

impl<T: Real> CompoundOptionSpec<T> {
    fn daughter(&self) -> T {
        black_scholes_price(
            self.spot,
            self.strike_daughter,
            self.vol,
            self.expiry_daughter,
            self.rate,
            self.div_yield,
            self.daughter_type.is_call(),
        )
    }

    fn continuation(&self) -> DecisionVanilla<T> {
        let tau = self.expiry_daughter - self.expiry_mother;
        DecisionVanilla {
            is_call: self.daughter_type.is_call(),
            forward: self.spot * ((self.rate - self.div_yield) * self.expiry_daughter).exp(),
            strike: self.strike_daughter,
            discount: (-self.rate * tau).exp(),
            stddev: if tau.val() <= 0. {
                T::zero()
            } else {
                self.vol * tau.sqrt()
            },
        }
    }

    fn boundary(&self) -> Result<T, EquityDecisionError> {
        let tau = self.expiry_daughter - self.expiry_mother;
        let v = self.continuation();
        if self.strike_mother.val() == 0. && self.vol.val() > 0. && tau.val() > 0. {
            return Ok(T::zero());
        }
        let carry = ((self.rate - self.div_yield) * tau).exp();
        if v.stddev.val() == 0. || self.strike_daughter.val() == 0. {
            let sign = if v.is_call { 1. } else { -1. };
            return Ok((self.strike_daughter + self.strike_mother / v.discount * sign) / carry);
        }
        // Normalize to the daughter's strike. The critical spot is independent
        // of today's spot, and also scales exactly with both contractual strikes.
        let normalized = DecisionVanilla {
            forward: self.strike_daughter,
            ..v
        };
        let x = normalized.compound_boundary(self.strike_mother)?;
        Ok(self.strike_daughter * x.exp() / carry)
    }

    fn value(&self, boundary: Option<T>) -> Result<T, EquityDecisionError> {
        if self.expiry_daughter.val() <= self.expiry_mother.val() {
            return Ok(terminal_compound_value(self));
        }
        let call = self.mother_type.is_call();
        let k1 = self.strike_mother;
        let t1 = self.expiry_mother.max_val(T::zero());
        let df = (-self.rate * t1).exp();
        if t1.val() == 0. || self.vol.val() <= 0. || self.spot.val() == 0. || k1.val() <= 0. {
            // With no new information before exercise, compare both present
            // values. Each leg retains its own payment date.
            let diff = self.daughter() - k1 * df;
            return Ok((if call { diff } else { -diff }).max_val(T::zero()));
        }
        let v = self.continuation();
        if !v.is_call && k1.val() >= (v.strike * v.discount).val() {
            return Ok(if call {
                T::zero()
            } else {
                k1 * df - self.daughter()
            });
        }
        let s = self.vol * t1.sqrt();
        let first = self.spot * ((self.rate - self.div_yield) * t1).exp();
        let trigger = match boundary {
            Some(x) => x,
            None => self.boundary()?,
        };
        let z = crate::equity_decision_law::log_ratio(trigger, first) / s + s * 0.5;
        Ok(df * v.restricted_payoff(s, z, call != v.is_call, k1, call)?)
    }
}

pub fn price_compound_option<T: Real>(spec: &CompoundOptionSpec<T>) -> T {
    TapeScope::rollback_on_err(|| {
        let value = spec.value(None)?;
        value
            .all_lanes_finite()
            .then_some(value)
            .ok_or(EquityDecisionError::Numerical)
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeskeCompoundOptionSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub compound_strike_k1: T,
    pub underlying_strike_k2: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub volatility: T,
    pub compound_expiry_t1: T,
    pub underlying_expiry_t2: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeskeCompoundOptionReport<T: Real = f64> {
    pub critical_spot_s_star: T,
    pub critical_spot_inversion_error: T,
    pub temporal_correlation_rho12: T,
    pub underlying_bs_call_price: T,
    pub call_on_call_price: T,
    pub put_on_call_price: T,
    pub geske_compound_parity_error: T,
}

pub fn evaluate_geske_compound_call_and_put_on_call<T: Real>(
    spec: &GeskeCompoundOptionSpec<T>,
) -> GeskeCompoundOptionReport<T> {
    let c = CompoundOptionSpec {
        mother_type: OptionType::Call,
        daughter_type: OptionType::Call,
        spot: spec.spot_price_s0,
        strike_mother: spec.compound_strike_k1,
        strike_daughter: spec.underlying_strike_k2,
        rate: spec.risk_free_rate,
        div_yield: spec.dividend_yield,
        vol: spec.volatility,
        expiry_mother: spec.compound_expiry_t1,
        expiry_daughter: spec.underlying_expiry_t2,
    };
    let p = CompoundOptionSpec {
        mother_type: OptionType::Put,
        ..c
    };
    let t1 = c.expiry_mother;
    let t2 = c.expiry_daughter;
    let [root, err, underlying, cc, pc, parity] = TapeScope::rollback_on_err(|| {
        let root = c.boundary()?;
        let err = (black_scholes_price(
            root,
            c.strike_daughter,
            c.vol,
            t2 - t1,
            c.rate,
            c.div_yield,
            true,
        ) - c.strike_mother)
            .abs();
        let underlying = c.daughter();
        let cc = c.value(Some(root))?;
        let pc = p.value(Some(root))?;
        let parity = ((cc - pc) - (underlying - c.strike_mother * (-c.rate * t1).exp())).abs();
        let out = [root, err, underlying, cc, pc, parity];
        out.iter()
            .all(Real::all_lanes_finite)
            .then_some(out)
            .ok_or(EquityDecisionError::Numerical)
    })
    .unwrap_or_else(|_| [T::from_f64(f64::NAN); 6]);
    GeskeCompoundOptionReport {
        critical_spot_s_star: root,
        critical_spot_inversion_error: err,
        temporal_correlation_rho12: if t1.val() > 0. {
            (t1 / t2).sqrt()
        } else {
            T::zero()
        },
        underlying_bs_call_price: underlying,
        call_on_call_price: cc,
        put_on_call_price: pc,
        geske_compound_parity_error: parity,
    }
}
