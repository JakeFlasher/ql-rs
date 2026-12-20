//! Z-spread inversion and yield basis-point-value analytics on dated cashflows
//! (`ql/cashflows/cashflows.cpp`, `ql/pricingengines/bond/bondfunctions.cpp`).

use crate::legs::yield_cashflows::for_each_yield_step;
use crate::{
    DatedBondPrice, DatedFixedBond, DatedFixedBondError, YieldCashflow, YieldCashflowError,
};
use ql_ad::{Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    SwapValuationDates, YieldAdapterError, YieldTermStructure, ZeroSpreadedCurve,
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
fn periodic_factor<T: Real, C: YieldTermStructure<T> + ?Sized>(base: &C, t: f64, m: f64) -> T {
    let rate = if t < 1e-14 {
        base.instantaneous_forward(0.)
    } else {
        base.zero_rate(t)
    };
    (rate / m).exp()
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
            let u = periodic_factor(base, t, m) + s / m;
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
        solve_monotone_spread_with_bracket(at_zero, trial, 160, no_root, |r| Ok(residual(r).ok()))?;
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

// For payments on both sides of the reporting date, use the limiting PV at
// each end of the admissible spread interval. Even a nonpaying knot can
// truncate the interval by imposing a positive compounding base.
fn mixed_spread_decreasing(
    flows: &[YieldCashflow],
    base: &impl YieldTermStructure,
    clock: &DayCounter,
    tn: f64,
    compounding: Compounding,
    target: f64,
    at_zero: f64,
) -> Result<bool, CashflowAnalyticsError> {
    use CashflowAnalyticsError::NoZSpread;
    let time = |date| clock.year_fraction(base.reference_date(), date, None, None);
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
            // Every earlier payment diverges as z increases without bound.
            let m = freq.periods_per_year() as f64;
            let factor = |t| periodic_factor(base, t, m);
            let bound = domain.map(factor).fold(f64::INFINITY, f64::min);
            let initial = factor(tn);
            let num = initial - bound;
            let mut left = 0.;
            for (t, cash) in payments {
                let den = if t == 0. { 1. } else { factor(t) - bound };
                let pv = |x: f64, y: f64| (cash.ln() + m * (tn * x.ln() - t * y.ln())).exp();
                if t == tn {
                    left += cash;
                } else if den == 0. {
                    if num > 0. || t > tn {
                        return Err(NoZSpread);
                    }
                } else if num > 0. {
                    left += pv(num, den);
                }
                // A late payment x^(m tn)/(x + shift)^(m t) can peak at a
                // negative spread. If it alone exceeds the target there,
                // a quote below target at zero implies another crossing.
                if t > tn && at_zero <= 0. {
                    let shift = den - num;
                    let peak = tn * shift / (t - tn);
                    if peak > num && peak < initial && pv(peak, peak + shift) > target {
                        return Err(NoZSpread);
                    }
                }
            }
            (left <= target).then_some(false).ok_or(NoZSpread)
        }
        _ => Err(NoZSpread),
    }
}

/// Solve for the constant zero spread `z` over `base_curve` (under `compounding`)
/// matching `target_npv` on `dates.npv_date`, lifting sensitivities to `T` via exact IFT.
/// For continuous spreads, nonzero payments must lie on one side of the
/// reporting time. Mixed payments under other conventions are checked
/// against the limiting prices of the admissible spread interval.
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

    let t_npv = curve_clock.year_fraction(ref_date, dates.npv_date, None, None);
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
            let t_pay = curve_clock.year_fraction(ref_date, flow.payment_date, None, None);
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
        let decreasing = if before && after {
            ql_ad::TapeScope::probe(|| {
                mixed_spread_decreasing(
                    &primal_flows,
                    &primal_curve,
                    curve_clock,
                    t_npv,
                    compounding,
                    target,
                    at_zero,
                )
            })?
        } else if continuous || at_zero == 0.0 {
            after
        } else {
            // Subtracting a large target can erase the change in the price.
            scalar_pv(1e-6).map_or(true, |v| v < base_pv)
        };
        let residual = |z| scalar_pv(z).map(|pv| pv - target);
        let repricing_tol = 1e-10 * target.max(1.0);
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
                let t_pay = curve_clock.year_fraction(ref_date, flow.payment_date, None, None);
                let rel_df = disc.at(flow.payment_date)?;
                let (lz_pay, lzz_pay) = log_spread_df_derivs(base_curve, t_pay, z_t, compounding)?;
                let g1 = lz_pay - lz_npv;
                let g2 = lzz_pay - lzz_npv;
                let term = flow.amount * rel_df;
                pv += term;
                pv_z += term * g1;
                pv_zz += term.val() * (g1.val() * g1.val() + g2);
            }
        }
        if !pv.all_lanes_finite() || !pv_z.all_lanes_finite() || !pv_zz.is_finite() {
            return Err(NonFinite);
        }
        let slope = pv_z.val().abs();
        if slope == 0.0
            || (before && after && (pv_z.val() < 0.) != decreasing)
            || (pv.val() - target).abs() > repricing_tol
        {
            return Err(NoZSpread);
        }
        let first = if slope < 1e-150 {
            1e150
        } else if slope > 1e150 {
            1e-150
        } else {
            1.0
        };
        let second = 1.0 / (slope * first);
        let fx = (pv_z * first) * second;
        let fxx = (pv_zz * first) * second;
        let res_eval = ((pv - target_npv) * first) * second;
        try_ift_lift_1d(root, |_| res_eval, fx, fxx).map_err(|_| NoZSpread)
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
            let base = T::one() + y / m;
            let e1 = T::from_f64(-dt) / base;
            let e2 = T::from_f64(dt * (dt + 1.0 / m)) / (base * base);
            (e1, e2)
        }
        _ => return Err(InterestRateError::MixedCompounding),
    };
    Ok((d, eta1, eta2))
}

fn yield_npv_and_derivs<T: Real>(
    flows: &[YieldCashflow<T>],
    yield_rate: &InterestRate<T>,
    settlement: Date,
    npv_date: Date,
    include_settlement_flows: bool,
) -> Result<(T, T, T), CashflowAnalyticsError> {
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
                d1 += amount * df_y;
                d2 += amount * df_yy;
            }
            Ok(())
        },
    )
    .map_err(yield_step_error)?;
    if [npv, d1, d2].iter().all(|v| v.all_lanes_finite()) {
        Ok((npv, d1, d2))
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
        let (_, d1, d2) = yield_npv_and_derivs(
            flows,
            yield_rate,
            settlement,
            npv_date,
            include_settlement_flows,
        )?;
        let bpv = d1 * 1e-4 + d2 * (0.5 * 1e-8);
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
        let (_, d1, _) = yield_npv_and_derivs(
            flows,
            yield_rate,
            settlement,
            npv_date,
            include_settlement_flows,
        )?;
        if d1.val() == 0.0 {
            return Err(CashflowAnalyticsError::ZeroSlope);
        }
        let yvbp = T::from_f64(0.01) / d1;
        yvbp.all_lanes_finite()
            .then_some(yvbp)
            .ok_or(CashflowAnalyticsError::NonFinite)
    })
}

impl DatedFixedBond {
    fn flows_as<T: Real>(&self, settlement: Date) -> Vec<YieldCashflow<T>> {
        let start = self
            .cashflows()
            .partition_point(|f| f.payment_date <= settlement);
        self.cashflows()[start..]
            .iter()
            .map(|f| YieldCashflow {
                payment_date: f.payment_date,
                amount: T::from_f64(f.amount),
                coupon: f.coupon,
            })
            .collect()
    }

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
            let flows = self.flows_as::<T>(settlement);
            let pv = cashflows_npv_with_z_spread(
                &flows,
                discount,
                discount_clock,
                z_spread,
                compounding,
                SwapValuationDates::at(settlement),
            )?;
            let dirty = pv * (100.0 / face);
            dirty
                .all_lanes_finite()
                .then_some(dirty)
                .ok_or(CashflowAnalyticsError::NonFinite)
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
            if dirty.val() <= 0.0 {
                return Err(CashflowAnalyticsError::InvalidTarget);
            }
            let target_npv = dirty * (face / 100.0);
            let flows = self.flows_as::<T>(settlement);
            solve_z_spread(
                &flows,
                target_npv,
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
            let flows = self.flows_as::<T>(settlement);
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
            let flows = self.flows_as::<T>(settlement);
            yield_value_basis_point(&flows, rate, settlement, settlement, false)
        })
    }
}
