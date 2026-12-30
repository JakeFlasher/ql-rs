//! Z-spread inversion and yield basis-point-value analytics on dated cashflows
//! (`ql/cashflows/cashflows.cpp`, `ql/pricingengines/bond/bondfunctions.cpp`).

use crate::legs::yield_cashflows::for_each_yield_step;
use crate::{
    DatedBondPrice, DatedFixedBond, DatedFixedBondError, YieldCashflow, YieldCashflowError,
};
use ql_ad::{Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    SwapValuationDates, YieldAdapterError, YieldTermStructure, ZeroSpreadedCurve, curve_time,
    periodic_spread_factor,
};
use ql_math::solve_monotone_spread_with_bracket;
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum CashflowAnalyticsError {
    #[error("invalid valuation, coupon, or payment dates")]
    InvalidDates,
    #[error("non-finite cashflow, curve, or spread value")]
    NonFinite,
    #[error("z-spread inversion requires a positive target PV and non-negative entitled flows")]
    InvalidTarget,
    #[error("no finite unique z-spread or requested accuracy not attained")]
    NoZSpread,
    #[error("zero yield slope in basis-point sensitivity")]
    ZeroSlope,
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    YieldCashflow(#[from] YieldCashflowError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Adapter(#[from] YieldAdapterError),
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
}

pub(crate) struct PrimalCurve<'a, T, C: ?Sized>(pub &'a C, pub std::marker::PhantomData<fn() -> T>);

impl<T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<f64> for PrimalCurve<'_, T, C> {
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> f64 {
        self.0.discount_factor(t).val()
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.0.zero_rate(t).val()
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.0.instantaneous_forward(t).val()
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> f64 {
        self.0.forward_rate(d1, d2, dc).val()
    }
}

fn yield_step_error(error: YieldCashflowError) -> CashflowAnalyticsError {
    match error {
        YieldCashflowError::InvalidDates => CashflowAnalyticsError::InvalidDates,
        YieldCashflowError::NonFinite => CashflowAnalyticsError::NonFinite,
        YieldCashflowError::Rate(e) => CashflowAnalyticsError::Rate(e),
    }
}

fn validate_flows<T: Real>(flows: &[YieldCashflow<T>]) -> Result<(), CashflowAnalyticsError> {
    let mut prior = None;
    for flow in flows {
        flow.validate(prior).map_err(yield_step_error)?;
        prior = Some(flow.payment_date);
    }
    Ok(())
}

#[inline]
fn is_entitled<T: Real>(flow: &YieldCashflow<T>, dates: SwapValuationDates) -> bool {
    dates.entitled(flow.payment_date) && !flow.is_ex_coupon(dates.settlement)
}

/// Present value on `dates.npv_date` under `ZeroSpreadedCurve(base_curve, z_spread, compounding)`.
pub fn cashflows_npv_with_z_spread<T: Real, C: YieldTermStructure<T> + ?Sized>(
    flows: &[YieldCashflow<T>],
    base_curve: &C,
    curve_clock: &DayCounter,
    z_spread: T,
    compounding: Compounding,
    dates: SwapValuationDates,
) -> Result<T, CashflowAnalyticsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let ref_date = base_curve.reference_date();
        if !dates.valid(ref_date, ref_date) {
            return Err(CashflowAnalyticsError::InvalidDates);
        }
        validate_flows(flows)?;
        let spreaded = ZeroSpreadedCurve::try_new(base_curve, z_spread, compounding)?;
        let disc = CashflowDiscount::new(&spreaded, curve_clock, dates.npv_date)?;
        let mut total = T::zero();
        for flow in flows {
            if is_entitled(flow, dates) {
                total += flow.amount * disc.at(flow.payment_date)?;
            }
        }
        total
            .all_lanes_finite()
            .then_some(total)
            .ok_or(CashflowAnalyticsError::NonFinite)
    })
}

#[inline]
fn periodic_factor<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base: &C,
    t: f64,
    s: T,
    m: f64,
) -> T {
    let rate = if t == 0. {
        base.instantaneous_forward(0.)
    } else {
        base.zero_rate(t)
    };
    periodic_spread_factor(rate, s, m)
}

#[inline]
fn log_spread_df_derivs<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base: &C,
    t: f64,
    s: T,
    compounding: Compounding,
) -> Result<(T, f64), CashflowAnalyticsError> {
    if !t.is_finite() || t < 0.0 {
        return Err(CashflowAnalyticsError::InvalidDates);
    }
    if t == 0.0 {
        return Ok((T::zero(), 0.0));
    }
    match compounding {
        Compounding::Continuous => Ok((T::from_f64(-t), 0.0)),
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            let u = periodic_factor(base, t, s, m);
            if !u.all_lanes_finite() || u.val() <= 0.0 {
                return Err(CashflowAnalyticsError::NoZSpread);
            }
            let lz = T::from_f64(-t) / u;
            let lzz = t / (m * u.val() * u.val());
            if !lz.all_lanes_finite() || !lzz.is_finite() {
                return Err(CashflowAnalyticsError::NonFinite);
            }
            Ok((lz, lzz))
        }
        Compounding::Simple => {
            let df_b = base.discount_factor(t);
            let denom = T::one() + s * t * df_b;
            if !denom.all_lanes_finite() || denom.val() <= 0.0 {
                return Err(CashflowAnalyticsError::NoZSpread);
            }
            let lz = -(df_b * t) / denom;
            let lzz = lz.val() * lz.val();
            if !lz.all_lanes_finite() || !lzz.is_finite() {
                return Err(CashflowAnalyticsError::NonFinite);
            }
            Ok((lz, lzz))
        }
        _ => Err(YieldAdapterError::InvalidCompounding.into()),
    }
}

// Cashflow yields, repo rates and spreads share the same initial shift and
// admissible-domain search. The repo solver also polishes inside the bracket.
pub(crate) fn solve_cashflow_rate<E>(
    at_zero: f64,
    decreasing: bool,
    price_tol: Option<f64>,
    no_root: E,
    residual: impl Fn(f64) -> Result<f64, E>,
) -> Result<(f64, (f64, f64)), E> {
    let trial = 0.0625_f64.copysign(if decreasing { at_zero } else { -at_zero });
    let (mut root, (lo, hi)) =
        solve_monotone_spread_with_bracket(at_zero, trial, 160, no_root, |r| {
            let Ok(err) = residual(r) else {
                return Ok(None);
            };
            // A rounded quote can miss a sign change at the very first
            // admissible rate. Require the caller's full repricing accuracy.
            if r < 0.
                && err != 0.
                && err.is_sign_positive() == at_zero.is_sign_positive()
                && price_tol.is_some_and(|tol| err.abs() <= tol)
                && residual(r.next_down()).is_err()
            {
                return Ok(Some(0.));
            }
            Ok(Some(err))
        })?;
    // Near a pole even one ULP can move the price materially. Walk toward
    // the crossing within Brent's final rate tolerance if repricing failed.
    if let Some(tol) = price_tol.filter(|_| root < 0.) {
        let start = root;
        let radius = 4. * f64::EPSILON * start.abs();
        let mut err = residual(root)?;
        while err.abs() > tol {
            let next = if (err > 0.) == decreasing {
                root.next_up()
            } else {
                root.next_down()
            };
            if !(lo..=hi).contains(&next) || (next - start).abs() > radius {
                break;
            }
            let Ok(value) = residual(next) else { break };
            if value.abs() > tol && value.is_sign_positive() != err.is_sign_positive() {
                break;
            }
            root = next;
            err = value;
        }
    }
    Ok((root, (lo, hi)))
}

/// Differentiate a solved yield or spread using the price residual, its
/// active slope and its scalar curvature. Only orders above two need to
/// reprice the cashflows. The replay must use the same residual and units.
/// Center the initial residual to preserve a separately certified root.
pub fn try_lift_cashflow_rate<T: Real, E>(
    root: f64,
    at_root: impl FnOnce() -> T,
    slope: T,
    curvature: f64,
    mut reprice: impl FnMut(T) -> Result<T, E>,
    map_error: impl Fn(ql_ad::AdError) -> E,
) -> Result<T, E> {
    if T::derivative_order() <= 2 {
        return try_ift_lift_1d(root, |_| at_root(), slope, curvature).map_err(map_error);
    }
    let mut initial = Some(at_root);
    ql_ad::try_ift_lift_1d_fallible(
        root,
        slope.val(),
        |r| match initial.take() {
            Some(f) => Ok(f()),
            None => reprice(r),
        },
        map_error,
    )
}

// With x = exp(r_n/m) + z/m, a periodic payment has PV c x^a / (x + d)^b,
// where a = m t_n, b = m t_pay and d is the difference of base factors.
struct PeriodicPayment {
    cash: f64,
    b: f64,
    shift: f64,
}

impl PeriodicPayment {
    fn value(&self, x: f64, a: f64) -> f64 {
        if self.b == a {
            return self.cash;
        }
        let log_ratio = if self.shift == 0. || self.b == 0. || x.is_infinite() {
            (a - self.b) * x.ln()
        } else {
            a * x.ln() - self.b * (x + self.shift).ln()
        };
        (self.cash.ln() + log_ratio).exp()
    }

    // d log(PV) / d log(x) is monotone, even if the payment PV turns.
    fn elasticity(&self, x: f64, a: f64) -> f64 {
        if self.shift == 0. || self.b == 0. || x.is_infinite() {
            a - self.b
        } else {
            a - self.b * (x / (x + self.shift))
        }
    }
}

// Certify the same crossing direction everywhere the total price can equal
// the target. An individual cashflow's maximum need not be the leg's maximum.
fn periodic_spread_decreasing(
    payments: &[PeriodicPayment],
    a: f64,
    lower: f64,
    initial: f64,
    target: f64,
) -> Result<bool, CashflowAnalyticsError> {
    use CashflowAnalyticsError::NoZSpread;
    if payments.iter().all(|p| p.b >= a && p.shift <= 0.) {
        return Ok(true);
    }
    if payments.iter().all(|p| p.b <= a && p.shift >= 0.) {
        return Ok(false);
    }
    let total = |x| payments.iter().map(|p| p.value(x, a)).sum::<f64>();
    let left = total(lower);
    let right = total(f64::INFINITY);
    let decreasing = right < target;
    let sign = if decreasing { -1. } else { 1. };
    if right == target || sign * (left - target) > 0. {
        return Err(NoZSpread);
    }

    let mut pending = vec![(lower, f64::INFINITY)];
    // Stop conservatively if near-tangencies prevent resolving the sign.
    for _ in 0..4096 {
        let Some((lo, hi)) = pending.pop() else {
            return Ok(decreasing);
        };
        let (mut min_pv, mut max_pv) = (0., 0.);
        let (mut min_slope, mut max_slope) = (0., 0.);
        let (mut pv_lo, mut pv_hi) = (0., 0.);
        for p in payments {
            let (v0, v1) = (p.value(lo, a), p.value(hi, a));
            pv_lo += v0;
            pv_hi += v1;
            let (mut min, mut max) = (v0.min(v1), v0.max(v1));
            if p.b != a {
                let turn = a * p.shift / (p.b - a);
                if lo < turn && turn < hi {
                    let v = p.value(turn, a);
                    min = min.min(v);
                    max = max.max(v);
                }
            }
            min_pv += min;
            max_pv += max;
            let h0 = sign * p.elasticity(lo, a);
            let h1 = sign * p.elasticity(hi, a);
            let (low, high) = (h0.min(h1), h0.max(h1));
            min_slope += low * if low < 0. { max } else { min };
            max_slope += high * if high > 0. { max } else { min };
        }
        if min_pv > target || max_pv < target || min_slope >= 0. {
            continue;
        }
        // A monotone interval with the opposite slope can only invalidate a
        // quote between its endpoint prices. The domain excludes the pole.
        if max_slope <= 0. {
            if sign * (pv_lo - target) < 0.
                || sign * (pv_hi - target) > 0.
                || (lo == lower && pv_lo == target)
            {
                continue;
            }
            return Err(NoZSpread);
        }
        let mid = if hi.is_infinite() {
            initial.max(2. * lo)
        } else {
            lo.midpoint(hi)
        };
        if !(lo < mid && mid < hi) {
            return Err(NoZSpread);
        }
        pending.push((mid, hi));
        pending.push((lo, mid));
    }
    Err(NoZSpread)
}

// A shifted discount ratio can turn even for a payment after the reporting
// date. Nonpaying knots also constrain the admissible compounding bases.
fn spread_decreasing(
    flows: &[YieldCashflow],
    base: &impl YieldTermStructure,
    clock: &DayCounter,
    tn: f64,
    compounding: Compounding,
    target: f64,
) -> Result<bool, CashflowAnalyticsError> {
    use CashflowAnalyticsError::NoZSpread;
    let time = |date| curve_time(clock, base.reference_date(), date);
    let times = flows.iter().map(|f| (time(f.payment_date), f.amount));
    let domain = base
        .integration_knots()
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t >= 0.)
        .chain(times.clone().map(|(t, _)| t))
        .chain([0., tn]);
    let payments = times.filter(|&(_, cash)| cash > 0.);
    match compounding {
        Compounding::Simple => {
            // With b(t) = t D(t), PV is convex in z / (1 + z b(tn)).
            let df = |t| if t == 0. { 1. } else { base.discount_factor(t) };
            let dn = df(tn);
            let bn = tn * dn;
            let bound = domain.map(|t| t * df(t)).fold(bn, f64::max);
            if !bound.is_finite() {
                return Err(NoZSpread);
            }
            let (mut left, mut right) = (0., 0.);
            for (t, cash) in payments {
                let d = df(t);
                let b = t * d;
                left += if b == bn {
                    cash * (d / dn)
                } else if b == bound {
                    f64::INFINITY
                } else {
                    cash * (d / dn) * ((bound - bn) / (bound - b))
                };
                right += if t == 0. {
                    f64::INFINITY
                } else {
                    cash * (tn / t)
                };
            }
            if (left > target) == (right > target) {
                return Err(NoZSpread);
            }
            Ok(left > target)
        }
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            let factor = |t| periodic_factor(base, t, 0., m);
            let bound = domain.map(factor).fold(f64::INFINITY, f64::min);
            let initial = factor(tn);
            let terms: Vec<_> = payments
                .map(|(t, cash)| PeriodicPayment {
                    cash,
                    b: m * t,
                    shift: factor(t) - initial,
                })
                .collect();
            periodic_spread_decreasing(&terms, m * tn, initial - bound, initial, target)
        }
        _ => Err(NoZSpread),
    }
}

/// Solve for the constant zero spread `z` over `base_curve` (under `compounding`)
/// matching `target_npv` on `dates.npv_date`, lifting sensitivities to `T` via exact IFT.
/// For continuous spreads, nonzero payments must lie on one side of the
/// reporting time. Other conventions check uniqueness over the admissible
/// spread interval and reject unresolved crossing directions.
pub fn solve_z_spread<T: Real, C: YieldTermStructure<T> + ?Sized>(
    flows: &[YieldCashflow<T>],
    target_npv: T,
    base_curve: &C,
    curve_clock: &DayCounter,
    compounding: Compounding,
    dates: SwapValuationDates,
) -> Result<T, CashflowAnalyticsError> {
    use CashflowAnalyticsError::{InvalidDates, InvalidTarget, NoZSpread, NonFinite};
    let ref_date = base_curve.reference_date();
    if !dates.valid(ref_date, ref_date) {
        return Err(InvalidDates);
    }
    if !target_npv.all_lanes_finite() {
        return Err(NonFinite);
    }
    if target_npv.val() <= 0.0 {
        return Err(InvalidTarget);
    }
    validate_flows(flows)?;
    // Validate compounding convention up front via zero spread check.
    let primal_curve = PrimalCurve::<T, C>(base_curve, std::marker::PhantomData);
    ql_ad::TapeScope::probe(|| ZeroSpreadedCurve::try_new(&primal_curve, 0.0, compounding))?;

    let t_npv = curve_time(curve_clock, ref_date, dates.npv_date);
    if !t_npv.is_finite() || t_npv < 0.0 {
        return Err(InvalidDates);
    }

    let (mut before, mut after) = (false, false);
    let mut primal_flows = Vec::with_capacity(flows.len());
    for flow in flows {
        if is_entitled(flow, dates) {
            if flow.amount.val() < 0.0 {
                return Err(InvalidTarget);
            }
            let t_pay = curve_time(curve_clock, ref_date, flow.payment_date);
            if flow.payment_date < ref_date || !t_pay.is_finite() || t_pay < 0.0 {
                return Err(InvalidDates);
            }
            if flow.amount.val() > 0.0 {
                before |= t_pay < t_npv;
                after |= t_pay > t_npv;
            }
            primal_flows.push(YieldCashflow {
                payment_date: flow.payment_date,
                amount: flow.amount.val(),
                coupon: flow.coupon,
            });
        }
    }
    // With both signs of duration the continuous PV is strictly convex,
    // diverges at both ends, and any single root has zero slope.
    let continuous = matches!(compounding, Compounding::Continuous);
    if (!before && !after) || (continuous && before && after) {
        return Err(NoZSpread);
    }

    ql_ad::TapeScope::rollback_on_err(|| -> Result<T, CashflowAnalyticsError> {
        let scalar_pv = |z: f64| {
            ql_ad::TapeScope::probe(|| {
                cashflows_npv_with_z_spread(
                    &primal_flows,
                    &primal_curve,
                    curve_clock,
                    z,
                    compounding,
                    dates,
                )
            })
        };
        let target = target_npv.val();
        let base_pv = scalar_pv(0.0)?;
        let at_zero = base_pv - target;
        let decreasing = if continuous || t_npv == 0. {
            after
        } else {
            ql_ad::TapeScope::probe(|| {
                spread_decreasing(
                    &primal_flows,
                    &primal_curve,
                    curve_clock,
                    t_npv,
                    compounding,
                    target,
                )
            })?
        };
        let residual = |z| scalar_pv(z).map(|pv| pv - target);
        let repricing_tol = 1e-10 * target;
        let (root, _) = solve_cashflow_rate(
            at_zero,
            decreasing,
            (!continuous).then_some(repricing_tol),
            NoZSpread,
            residual,
        )?;

        let z_t = T::from_f64(root);
        let spreaded = ZeroSpreadedCurve::try_new(base_curve, z_t, compounding)?;
        let disc = CashflowDiscount::new(&spreaded, curve_clock, dates.npv_date)?;
        let (lz_npv, lzz_npv) = log_spread_df_derivs(base_curve, t_npv, z_t, compounding)?;

        let mut pv = T::zero();
        let mut pv_z = T::zero();
        let mut pv_zz = 0.0;
        for flow in flows {
            if is_entitled(flow, dates) {
                let t_pay = curve_time(curve_clock, ref_date, flow.payment_date);
                let rel_df = disc.at(flow.payment_date)?;
                let (lz_pay, lzz_pay) = log_spread_df_derivs(base_curve, t_pay, z_t, compounding)?;
                let g1 = lz_pay - lz_npv;
                let g2 = lzz_pay - lzz_npv;
                let term = flow.amount * rel_df;
                pv += term;
                let relative = term / target;
                pv_z += relative * g1;
                pv_zz += relative.val() * (g1.val() * g1.val() + g2);
            }
        }
        if !pv.all_lanes_finite() || !pv_z.all_lanes_finite() || !pv_zz.is_finite() {
            return Err(NonFinite);
        }
        let slope = pv_z.val().abs();
        if slope == 0.0
            || (pv_z.val() < 0.) != decreasing
            || (pv.val() - target).abs() > repricing_tol
        {
            return Err(NoZSpread);
        }
        // Keep the certified rate when a one-ULP shift would move the
        // quote materially. The market lanes still use the full residual.
        let residual = pv - target_npv;
        try_lift_cashflow_rate(
            root,
            || (residual - residual.val()) / target,
            pv_z,
            pv_zz,
            |z| {
                let price = cashflows_npv_with_z_spread(
                    flows,
                    base_curve,
                    curve_clock,
                    z,
                    compounding,
                    dates,
                )?;
                Ok((price - target_npv) / target)
            },
            |_| NoZSpread,
        )
    })
}

#[inline]
fn step_discount_and_log_derivs<T: Real>(
    rate: &InterestRate<T>,
    dt: f64,
) -> Result<(T, T, T), InterestRateError> {
    let d = rate.discount_factor(T::from_f64(dt))?;
    if !d.all_lanes_finite() || d.val() <= 0.0 {
        return Err(InterestRateError::InvalidFactor);
    }
    if dt == 0.0 {
        return Ok((T::one(), T::zero(), T::zero()));
    }
    let y = rate.rate();
    let (eta1, eta2) = match rate.compounding() {
        Compounding::Continuous => (T::from_f64(-dt), T::from_f64(dt * dt)),
        Compounding::Simple => {
            let base = y.mul_add(T::from_f64(dt), T::one());
            let e1 = T::from_f64(-dt) / base;
            (e1, e1 * e1 * 2.0)
        }
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            let base = periodic_spread_factor(T::zero(), y, m);
            let e1 = T::from_f64(-dt) / base;
            let e2 = T::from_f64(dt * (dt + 1.0 / m)) / (base * base);
            (e1, e2)
        }
        _ => return Err(InterestRateError::MixedCompounding),
    };
    Ok((d, eta1, eta2))
}

fn yield_derivatives<T: Real>(
    flows: &[YieldCashflow<T>],
    yield_rate: &InterestRate<T>,
    settlement: Date,
    npv_date: Date,
    include_settlement_flows: bool,
) -> Result<(f64, T, T), CashflowAnalyticsError> {
    // Scale large payments down without amplifying a unit sensitivity
    // on a subnormal cash amount.
    let scale = flows
        .iter()
        .filter(|f| {
            f.payment_date != npv_date
                && (f.payment_date > settlement
                    || (include_settlement_flows && f.payment_date == settlement))
                && !f.is_ex_coupon(settlement)
        })
        .map(|f| f.amount.val().abs())
        .fold(1., f64::max);
    let mut df = T::one();
    let mut df_y = T::zero();
    let mut df_yy = T::zero();
    let mut npv = T::zero();
    let mut d1 = T::zero();
    let mut d2 = T::zero();

    for_each_yield_step(
        flows,
        yield_rate,
        settlement,
        npv_date,
        include_settlement_flows,
        |step, amount| {
            if let Some((step_rate, dt)) = step {
                let (step_d, eta1, eta2) = step_discount_and_log_derivs(step_rate, dt)?;
                let next_df = df * step_d;
                let next_df_y = (df_y + df * eta1) * step_d;
                let next_df_yy = (df_yy + df_y * eta1 * 2.0 + df * eta2) * step_d;
                if !next_df.all_lanes_finite() || next_df.val() <= 0.0 {
                    return Err(InterestRateError::InvalidFactor);
                }
                df = next_df;
                df_y = next_df_y;
                df_yy = next_df_yy;
            }
            if let Some(amount) = amount {
                npv += amount * df;
                let amount = amount / scale;
                d1 += amount * df_y;
                d2 += amount * df_yy;
            }
            Ok(())
        },
    )
    .map_err(yield_step_error)?;
    if npv.all_lanes_finite() && d1.all_lanes_finite() && d2.all_lanes_finite() {
        Ok((scale, d1, d2))
    } else {
        Err(CashflowAnalyticsError::NonFinite)
    }
}

/// Second-order +1 bp (`1e-4`) price change `dP/dy * 1e-4 + 0.5 * d^2P/dy^2 * 1e-8`,
/// matching `QuantLib::CashFlows::basisPointValue`.
pub fn basis_point_value<T: Real>(
    flows: &[YieldCashflow<T>],
    yield_rate: &InterestRate<T>,
    settlement: Date,
    npv_date: Date,
    include_settlement_flows: bool,
) -> Result<T, CashflowAnalyticsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if flows.is_empty() {
            return Ok(T::zero());
        }
        let (scale, d1, d2) = yield_derivatives(
            flows,
            yield_rate,
            settlement,
            npv_date,
            include_settlement_flows,
        )?;
        let bpv = (d1 * 1e-4 + d2 * (0.5 * 1e-8)) * scale;
        bpv.all_lanes_finite()
            .then_some(bpv)
            .ok_or(CashflowAnalyticsError::NonFinite)
    })
}

/// Yield change for a +0.01 currency NPV change (`0.01 / (dP/dy)`),
/// matching `QuantLib::CashFlows::yieldValueBasisPoint`.
pub fn yield_value_basis_point<T: Real>(
    flows: &[YieldCashflow<T>],
    yield_rate: &InterestRate<T>,
    settlement: Date,
    npv_date: Date,
    include_settlement_flows: bool,
) -> Result<T, CashflowAnalyticsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if flows.is_empty() {
            return Ok(T::zero());
        }
        let (scale, d1, _) = yield_derivatives(
            flows,
            yield_rate,
            settlement,
            npv_date,
            include_settlement_flows,
        )?;
        if d1.val() == 0.0 {
            return Err(CashflowAnalyticsError::ZeroSlope);
        }
        let yvbp = T::from_f64(0.01) / d1 / scale;
        yvbp.all_lanes_finite()
            .then_some(yvbp)
            .ok_or(CashflowAnalyticsError::NonFinite)
    })
}

impl DatedFixedBond {
    /// Dirty price per 100 remaining face on `settlement` under a zero-spreaded curve,
    /// matching `QuantLib::BondFunctions::dirtyPrice(..., zSpread, ...)`.
    pub fn dirty_price_with_z_spread<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement: Date,
        discount: &C,
        discount_clock: &DayCounter,
        z_spread: T,
        compounding: Compounding,
    ) -> Result<T, CashflowAnalyticsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let flows = self.remaining_flows(settlement, Some(face));
            cashflows_npv_with_z_spread(
                &flows,
                discount,
                discount_clock,
                z_spread,
                compounding,
                SwapValuationDates::at(settlement),
            )
        })
    }

    /// Clean price per 100 remaining face on `settlement` under a zero-spreaded curve,
    /// matching `QuantLib::BondFunctions::cleanPrice(..., zSpread, ...)`.
    pub fn clean_price_with_z_spread<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement: Date,
        discount: &C,
        discount_clock: &DayCounter,
        z_spread: T,
        compounding: Compounding,
    ) -> Result<T, CashflowAnalyticsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let dirty = self.dirty_price_with_z_spread(
                settlement,
                discount,
                discount_clock,
                z_spread,
                compounding,
            )?;
            let clean = dirty - self.accrued_per_100(settlement)?;
            clean
                .all_lanes_finite()
                .then_some(clean)
                .ok_or(CashflowAnalyticsError::NonFinite)
        })
    }

    /// Constant zero spread `z` over `discount` reproducing the quoted clean or dirty price
    /// on `settlement`, matching `QuantLib::BondFunctions::zSpread` with exact IFT derivatives.
    pub fn z_spread<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement: Date,
        price: DatedBondPrice<T>,
        discount: &C,
        discount_clock: &DayCounter,
        compounding: Compounding,
    ) -> Result<T, CashflowAnalyticsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let dirty = match price {
                DatedBondPrice::Clean(p) => p + self.accrued_per_100(settlement)?,
                DatedBondPrice::Dirty(p) => p,
            };
            if !dirty.all_lanes_finite() {
                return Err(CashflowAnalyticsError::NonFinite);
            }
            if dirty.val() <= 0.0 || self.entitled_cashflows(settlement)?.any(|p| p.amount < 0.) {
                return Err(CashflowAnalyticsError::InvalidTarget);
            }
            let flows = self.remaining_flows(settlement, Some(face));
            solve_z_spread(
                &flows,
                dirty,
                discount,
                discount_clock,
                compounding,
                SwapValuationDates::at(settlement),
            )
        })
    }

    /// Currency basis-point value at `settlement` for a +1 bp yield shift,
    /// matching `QuantLib::BondFunctions::basisPointValue`.
    pub fn basis_point_value<T: Real>(
        &self,
        settlement: Date,
        rate: &InterestRate<T>,
    ) -> Result<T, CashflowAnalyticsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let _ = self.outstanding_face(settlement)?;
            let flows = self.remaining_flows(settlement, None);
            basis_point_value(&flows, rate, settlement, settlement, false)
        })
    }

    /// Yield change per +0.01 currency NPV shift at `settlement`,
    /// matching `QuantLib::BondFunctions::yieldValueBasisPoint`.
    pub fn yield_value_basis_point<T: Real>(
        &self,
        settlement: Date,
        rate: &InterestRate<T>,
    ) -> Result<T, CashflowAnalyticsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let _ = self.outstanding_face(settlement)?;
            let flows = self.remaining_flows(settlement, None);
            yield_value_basis_point(&flows, rate, settlement, settlement, false)
        })
    }
}
