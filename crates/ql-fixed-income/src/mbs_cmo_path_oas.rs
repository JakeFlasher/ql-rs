//! Single deterministic rate ramp with an illustrative burnout rule.
//! Use `try_price_stochastic_cmo_waterfall` for stochastic rates and tranche prices.
use ql_ad::{Real, TapeScope};
use ql_math::solve_monotone_spread_brent;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum MbsPathOasError {
    InvalidInput(&'static str),
    SolverFailed,
}
impl fmt::Display for MbsPathOasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for MbsPathOasError {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmoClass {
    Pac,
    Support,
    InterestOnly,
    PrincipalOnly,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MbsPathOasSpec<T: Real = f64> {
    pub principal: T,
    pub coupon: T,
    /// Payment count through maturity, when the remaining balance is repaid.
    pub periods: usize,
    pub dt: T,
    pub base_rate: T,
    pub volatility: T,
    pub burnout: T,
    /// One target per class, filled in input order. Interest-only classes receive
    /// no principal. The first principal class takes any excess. Leave both lists
    /// empty for an untranched pool.
    pub tranche_targets: Vec<T>,
    pub classes: Vec<CmoClass>,
    pub oas: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MbsPathOasReport<T: Real = f64> {
    /// Discounted pool cashflows before allocation to classes.
    pub price: T,
    pub oas: T,
    pub cashflows: Vec<T>,
    pub tranche_principal: Vec<T>,
    /// Fixed-cashflow discount sensitivities for parallel 1, 100 and 500 bp bumps.
    pub key_rate_durations: Vec<T>,
    /// Symmetric convexities in the same order as `key_rate_durations`.
    pub key_rate_convexities: Vec<T>,
    pub principal_conservation_error: T,
}

pub fn try_price_mbs_cmo_path_oas<T: Real>(
    s: &MbsPathOasSpec<T>,
) -> Result<MbsPathOasReport<T>, MbsPathOasError> {
    TapeScope::rollback_on_err(|| value(s, None))
}

pub fn solve_mbs_cmo_oas<T: Real>(
    s: &MbsPathOasSpec<T>,
    target_price: T,
) -> Result<MbsPathOasReport<T>, MbsPathOasError> {
    TapeScope::rollback_on_err(|| {
        if !target_price.all_lanes_finite() || target_price.val() <= 0.0 {
            return Err(MbsPathOasError::InvalidInput(
                "target price must be finite and positive",
            ));
        }
        value(s, Some(target_price))
    })
}

// The OAS only discounts the pool. Project each path once, including during calibration.
fn project<T: Real>(s: &MbsPathOasSpec<T>) -> Result<(Vec<T>, T), MbsPathOasError> {
    if [
        s.principal,
        s.coupon,
        s.dt,
        s.base_rate,
        s.volatility,
        s.burnout,
        s.oas,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || s.principal.val() < 0.0
        || s.periods == 0
        || s.dt.val() <= 0.0
        || s.coupon.val() < 0.0
        || s.volatility.val() < 0.
        || s.burnout.val() < 0.
        || s.tranche_targets.len() != s.classes.len()
        || s.tranche_targets
            .iter()
            .any(|t| !t.all_lanes_finite() || t.val() < 0.0)
    {
        return Err(MbsPathOasError::InvalidInput("invalid MBS terms"));
    }
    let mut flows = Vec::new();
    flows
        .try_reserve_exact(s.periods)
        .map_err(|_| MbsPathOasError::InvalidInput("invalid period count"))?;
    let mut balance = s.principal;
    let mut paid = T::zero();
    for k in 0..s.periods {
        let principal = if k + 1 == s.periods {
            balance
        } else {
            let t = s.dt * (k as f64 + 1.0);
            let rate =
                s.base_rate + s.volatility * (2.0 * (k as f64 + 0.5) / s.periods as f64 - 1.0);
            let burnout = (-(s.burnout * rate.abs() * t)).exp();
            let smm = (T::from_f64(0.01)
                + T::from_f64(0.08) * (-(rate - s.base_rate)).exp() * burnout)
                .min_val(T::from_f64(0.95));
            balance * smm
        };
        let cash = balance * s.coupon * s.dt + principal;
        if !cash.all_lanes_finite() {
            return Err(MbsPathOasError::SolverFailed);
        }
        flows.push(cash);
        balance -= principal;
        paid += principal;
    }
    Ok((flows, paid))
}

// Only lifetime principal totals are reported, so fill each target once.
fn allocate<T: Real>(s: &MbsPathOasSpec<T>, mut paid: T) -> Result<Vec<T>, MbsPathOasError> {
    if s.classes.is_empty() {
        return Ok(vec![paid]);
    }
    let residual = s
        .classes
        .iter()
        .position(|&class| class != CmoClass::InterestOnly)
        .ok_or(MbsPathOasError::InvalidInput("no principal tranche"))?;
    let mut tranches = vec![T::zero(); s.classes.len()];
    for (i, &class) in s.classes.iter().enumerate() {
        if class != CmoClass::InterestOnly {
            tranches[i] = paid.min_val(s.tranche_targets[i]);
            paid -= tranches[i];
        }
    }
    tranches[residual] += paid;
    Ok(tranches)
}

// Exact symmetric discount bumps. Factor exp(±ht) before subtracting
// nearly equal prices so even short payments contribute their convexity.
pub(crate) fn discount_bump<T: Real>(t: T, h: f64) -> (T, T) {
    let x = t * h;
    let half = (x * 0.5).sinh() * (2. / h);
    (x.sinh() / h, half * half)
}

pub(crate) fn fitted_spread<T: Real>(
    flows: &[T],
    time_units: impl Fn(usize) -> f64,
    unit: T,
    base_rate: T,
    initial: T,
    target: T,
) -> Option<T> {
    let payments = flows
        .iter()
        .enumerate()
        .map(|(i, &cash)| (time_units(i), cash));
    fit_timed_spread(payments, unit, base_rate, initial, target)
}

// Cash is independent of the continuous spread. Use primal-only clocks in
// trial valuations, then differentiate with the contractual time unit in AD.
pub(crate) fn fit_timed_spread<T: Real>(
    flows: impl Iterator<Item = (f64, T)> + Clone,
    unit: T,
    base_rate: T,
    initial: T,
    target: T,
) -> Option<T> {
    if !target.all_lanes_finite() || target.val() <= 0. || !flows.clone().any(|(_, c)| c.val() > 0.)
    {
        return None;
    }
    let scale = target.val();
    let residual = |rate: f64| {
        let pv = flows.clone().fold(0., |v, (time, cash)| {
            v + cash.val() * (-rate * (unit.val() * time)).exp()
        });
        pv.is_finite().then_some((pv - scale) / pv.max(scale))
    };
    let spread = if residual(base_rate.val() + initial.val()) == Some(0.) {
        initial.val()
    } else {
        let at_zero = residual(0.)?;
        solve_monotone_spread_brent(at_zero, at_zero.signum(), 200, (), |rate| {
            Ok(residual(rate))
        })
        .ok()?
            - base_rate.val()
    };
    let mut pv = T::zero();
    let mut slope = T::zero();
    let mut curvature = 0.;
    for (time, cash) in flows.clone() {
        let t = unit * time;
        let value = cash * (-(base_rate + spread) * t).exp();
        pv += value;
        slope -= (value / scale) * t;
        curvature += (value.val() / scale) * t.val() * t.val();
    }
    if !pv.all_lanes_finite() || (pv.val() - scale).abs() / scale > 1e-12 {
        return None;
    }
    ql_instruments::try_lift_cashflow_rate(
        spread,
        || (pv - target) / scale,
        slope,
        curvature,
        |z| {
            let price = flows.clone().fold(T::zero(), |p, (time, cash)| {
                p + cash * (-(base_rate + z) * (unit * time)).exp()
            });
            Ok((price - target) / scale)
        },
        |_| (),
    )
    .ok()
}

fn value<T: Real>(
    s: &MbsPathOasSpec<T>,
    target: Option<T>,
) -> Result<MbsPathOasReport<T>, MbsPathOasError> {
    let (cashflows, paid) = project(s)?;
    let tranche_principal = allocate(s, paid)?;
    let principal_conservation_error = (s.principal
        - tranche_principal
            .iter()
            .copied()
            .fold(T::zero(), |a, b| a + b))
    .abs();
    let oas = match target {
        Some(price) => fitted_spread(
            &cashflows,
            |i| i as f64 + 1.,
            s.dt,
            s.base_rate,
            s.oas,
            price,
        )
        .ok_or(MbsPathOasError::SolverFailed)?,
        None => s.oas,
    };
    let rate = s.base_rate + oas;
    let discounted = || {
        cashflows.iter().enumerate().map(|(i, &cash)| {
            let t = s.dt * (i as f64 + 1.);
            (t, cash * (-rate * t).exp())
        })
    };
    let price = discounted().fold(T::zero(), |pv, (_, cash)| pv + cash);
    if !price.all_lanes_finite()
        || (s.principal.val() > 0.0 && price.val() <= 0.0)
        || !principal_conservation_error.all_lanes_finite()
        || tranche_principal.iter().any(|x| !x.all_lanes_finite())
    {
        return Err(MbsPathOasError::SolverFailed);
    }
    let mut key_rate_durations = vec![T::zero(); 3];
    let mut key_rate_convexities = vec![T::zero(); 3];
    if price.val() > 0. {
        for (t, cash) in discounted() {
            let weight = cash / price;
            for (i, h) in [0.0001, 0.01, 0.05].into_iter().enumerate() {
                let (d, g) = discount_bump(t, h);
                key_rate_durations[i] += weight * d;
                key_rate_convexities[i] += weight * g;
            }
        }
    }
    if key_rate_durations
        .iter()
        .chain(&key_rate_convexities)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(MbsPathOasError::SolverFailed);
    }
    Ok(MbsPathOasReport {
        price,
        oas,
        cashflows,
        tranche_principal,
        key_rate_durations,
        key_rate_convexities,
        principal_conservation_error,
    })
}
