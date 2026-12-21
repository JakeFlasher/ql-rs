//! Path-dependent agency CMO valuation with smooth Stanton-style burnout.
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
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
    pub key_rate_durations: Vec<T>,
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
            let burnout = (-(s.burnout.max_val(T::zero()) * rate.abs() * t)).exp();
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

fn discounted<T: Real>(cashflows: impl Iterator<Item = T>, dt: T, rate: T) -> T {
    cashflows.enumerate().fold(T::zero(), |pv, (k, cash)| {
        pv + cash * (-rate * (dt * (k as f64 + 1.0))).exp()
    })
}

fn fitted_oas<T: Real>(
    s: &MbsPathOasSpec<T>,
    flows: &[T],
    target: T,
) -> Result<T, MbsPathOasError> {
    use MbsPathOasError::SolverFailed;
    if s.principal.val() == 0.0 {
        return Err(SolverFailed);
    }
    // Positive cash makes PV strictly decreasing in the total discount rate.
    let scale = target.val();
    let residual = |rate| {
        let pv = discounted(flows.iter().map(|cash| cash.val()), s.dt.val(), rate);
        pv.is_finite().then_some((pv - scale) / pv.max(scale))
    };
    let spread = if residual(s.base_rate.val() + s.oas.val()) == Some(0.0) {
        s.oas.val()
    } else {
        let at_zero = residual(0.0).ok_or(SolverFailed)?;
        solve_monotone_spread_brent(at_zero, at_zero.signum(), 200, SolverFailed, |rate| {
            Ok(residual(rate))
        })? - s.base_rate.val()
    };

    // The first derivative retains mixed quote sensitivities. The second needs
    // only the discounted time-squared moment at the calibrated spread.
    let mut pv = T::zero();
    let mut slope = T::zero();
    let mut curvature = 0.0;
    for (k, &cash) in flows.iter().enumerate() {
        let t = s.dt * (k as f64 + 1.0);
        let value = cash * (-(s.base_rate + spread) * t).exp();
        pv += value;
        slope -= (value / scale) * t;
        curvature += (value.val() / scale) * t.val() * t.val();
    }
    try_ift_lift_1d(spread, |_| (pv - target) / scale, slope, curvature).map_err(|_| SolverFailed)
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
        Some(price) => fitted_oas(s, &cashflows, price)?,
        None => s.oas,
    };
    let pv = |rate| discounted(cashflows.iter().copied(), s.dt, rate);
    let rate = s.base_rate + oas;
    let price = pv(rate);
    if !price.all_lanes_finite()
        || (s.principal.val() > 0.0 && price.val() <= 0.0)
        || target.is_some_and(|p| (price.val() - p.val()).abs() / p.val() > 1e-12)
        || !principal_conservation_error.all_lanes_finite()
        || tranche_principal.iter().any(|x| !x.all_lanes_finite())
    {
        return Err(MbsPathOasError::SolverFailed);
    }
    let mut key_rate_durations = Vec::with_capacity(3);
    let mut key_rate_convexities = Vec::with_capacity(3);
    for bump in [0.0001, 0.01, 0.05] {
        let (duration, convexity) = if price.val() == 0.0 {
            (T::zero(), T::zero())
        } else {
            let up = pv(rate + bump);
            let down = pv(rate - bump);
            (
                (down - up) / price / (2.0 * bump),
                ((up - price) + (down - price)) / price / (bump * bump),
            )
        };
        if !duration.all_lanes_finite() || !convexity.all_lanes_finite() {
            return Err(MbsPathOasError::SolverFailed);
        }
        key_rate_durations.push(duration);
        key_rate_convexities.push(convexity);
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
