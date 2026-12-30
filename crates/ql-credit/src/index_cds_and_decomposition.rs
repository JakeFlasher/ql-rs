//! Dated Credit Index Swaps (`DatedIndexCds`), European Credit Index Options
//! (`DatedIndexCdsOption`) with Front-End Protection (`FEP`), intrinsic-to-market
//! homogeneous hazard-multiplier basis calibration ($Q_i^{\text{adj}}(0, t) = Q_i(0, t)^\beta$)
//! with exact 1D IFT AD (`Dual` / `Dual2` / `TapeVar`), and constituent single-name
//! hazard-pillar CS01 / jump-to-default (`JTD`) sensitivity decomposition.

use crate::{ProtectionSide, SurvivalProbabilityCurve, sort_knots};
use ql_ad::{Real, ScaledJetCoeff, TapeScope, TapeVar, sum_products, try_ift_lift_1d_fallible};
use ql_curves::{YieldTermStructure, curve_time};
use ql_math::solve_monotone_spread_with_bracket;
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Schedule};
use std::marker::PhantomData;
use thiserror::Error;

/// Domain and numerical errors for credit index swaps, options, and decomposition.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum IndexCdsError {
    #[error("invalid credit index input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid credit index dates: {0}")]
    InvalidDates(&'static str),
    #[error("surviving index notional is zero")]
    ZeroSurvivingNotional,
    #[error("credit index risky annuity is zero")]
    ZeroRiskyAnnuity,
    #[error("root not bracketed: {0}")]
    Unbracketed(&'static str),
    #[error("option price violates no-arbitrage bounds: {0}")]
    ArbitrageViolation(&'static str),
    #[error("credit index solver failed: {0}")]
    SolverFailed(String),
    #[error("non-finite credit index valuation: {0}")]
    NonFinite(&'static str),
}

use IndexCdsError::{
    ArbitrageViolation as Arb, InvalidDates as BadDate, InvalidInput as Inv, NonFinite as NonFin,
    SolverFailed as Solv, Unbracketed as Unbr, ZeroRiskyAnnuity as ZeroAnn,
    ZeroSurvivingNotional as ZeroSurv,
};

type Res<T> = Result<T, IndexCdsError>;
type Crv<T> = SurvivalProbabilityCurve<T>;

macro_rules! ensure {
    ($c:expr, $e:expr) => {{
        let cond: bool = $c;
        if !cond {
            return Err($e);
        }
    }};
}

// Internal context, root solvers, and exact piecewise-hazard integrator.

struct Ctx<'a, T: Real, D: YieldTermStructure<T> + ?Sized> {
    as_of: Date,
    disc: &'a D,
    dc: &'a DayCounter,
    t0: f64,
    df0: T,
}

impl<'a, T: Real, D: YieldTermStructure<T> + ?Sized> Ctx<'a, T, D> {
    fn new(as_of: Date, disc: &'a D, dc: &'a DayCounter) -> Res<Self> {
        let r = disc.reference_date();
        ensure!(as_of >= r, BadDate("as_of < discount ref"));
        let t0 = yf(dc, r, as_of)?;
        let df0 = disc.discount_factor(t0);
        ensure!(df0.all_lanes_finite() && df0.val() > 0.0, NonFin("df0"));
        Ok(Self {
            as_of,
            disc,
            dc,
            t0,
            df0,
        })
    }
    fn time(&self, date: Date) -> Res<f64> {
        let t = yf(self.dc, self.disc.reference_date(), date)?;
        ensure!(t >= self.t0, BadDate("discount time"));
        Ok(t)
    }
    fn df(&self, date: Date) -> Res<T> {
        self.rel_df(self.time(date)?)
    }
    fn rel_df(&self, t: f64) -> Res<T> {
        if t == self.t0 {
            return Ok(T::one());
        }
        let raw = self.disc.discount_factor(t);
        ensure!(raw.all_lanes_finite() && raw.val() > 0.0, NonFin("df"));
        Ok(raw / self.df0)
    }
}

struct ValDisc<'a, T: Real, D: YieldTermStructure<T> + ?Sized>(&'a D, PhantomData<T>);
impl<T: Real, S: Real, D: YieldTermStructure<T> + ?Sized> YieldTermStructure<S>
    for ValDisc<'_, T, D>
{
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> S {
        S::from_f64(self.0.discount_factor(t).val())
    }
    fn zero_rate(&self, t: f64) -> S {
        S::from_f64(self.0.zero_rate(t).val())
    }
    fn instantaneous_forward(&self, t: f64) -> S {
        S::from_f64(self.0.instantaneous_forward(t).val())
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
}

#[inline]
fn yf(dc: &DayCounter, a: Date, b: Date) -> Res<f64> {
    ensure!(b >= a, BadDate("target precedes reference"));
    let t = curve_time(dc, a, b);
    ensure!(t.is_finite() && t >= 0.0, BadDate("curve time"));
    Ok(t)
}

#[inline]
fn all_fin<T: Real>(xs: &[T]) -> bool {
    xs.iter().all(|v| v.all_lanes_finite())
}

fn check_crv<T: Real>(c: &Crv<T>, as_of: Date) -> Res<()> {
    c.validate_nodes().map_err(|_| Inv("survival curve"))?;
    ensure!(as_of >= c.reference_date, BadDate("as_of < curve ref"));
    Ok(())
}

fn map_curves<T: Real, S: Real>(curves: &[Crv<T>]) -> Vec<Crv<S>> {
    curves
        .iter()
        .map(|c| {
            let h = c
                .hazard_rates
                .iter()
                .map(|x| S::from_f64(x.val()))
                .collect();
            Crv::new(c.reference_date, c.pillar_times.clone(), h)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct ResCpn {
    effective: Date,
    end: Date,
    payment: Date,
    alpha: f64,
    accrued: f64,
    accrued_end: f64,
    reb: f64,
}

// Packed unit legs: [prot, dprot, sched, dsched, aod, daod, reb].
type UnitLegs<T> = [T; 7];

fn add_legs<T: Real>(tot: &mut UnitLegs<T>, l: UnitLegs<T>, w: f64, lgd: T) {
    tot[0] += l[0] * lgd * w;
    tot[1] += l[1] * lgd * w;
    for k in 2..7 {
        tot[k] += l[k] * w;
    }
}

// Use exact dated endpoints on each curve's own clock. Intervening forward
// and hazard knots share the fractional progress through the covered period.
fn map_time(x: f64, (a, b): (f64, f64), (l, r): (f64, f64)) -> f64 {
    if (a, b) == (l, r) {
        return x;
    }
    if x == a {
        return l;
    }
    if x == b {
        return r;
    }
    if x - a <= b - x {
        ((x - a) / (b - a)).mul_add(r - l, l)
    } else {
        ((b - x) / (b - a)).mul_add(l - r, r)
    }
}

fn integrate_curve<T: Real, D: YieldTermStructure<T> + ?Sized>(
    cpns: &[ResCpn],
    (settles_aod, at_def): (bool, bool),
    rebate_date: Date,
    ctx: &Ctx<'_, T, D>,
    crv: &Crv<T>,
    beta: T,
) -> Res<UnitLegs<T>> {
    let tc0 = yf(ctx.dc, crv.reference_date, ctx.as_of)?;
    let credit_time = |date| {
        let t = yf(ctx.dc, crv.reference_date, date)?;
        ensure!(t >= tc0, BadDate("credit time"));
        Ok(t)
    };
    let surv_db = |t: f64| -> [T; 2] {
        if t == tc0 {
            return [T::one(), T::zero()];
        }
        let h = crv.integrated_hazard(tc0, t);
        let q = (-(beta * h)).exp();
        [q, -h * q]
    };
    let mut knots = Vec::with_capacity(ctx.disc.integration_knots().len() + crv.pillar_times.len());
    let mut out = [T::zero(); 7];
    for c in cpns {
        // A delayed premium has already vested at accrual end.
        let p_pay = ctx.df(c.payment)?;
        let qp = surv_db(credit_time(c.payment.min(c.end))?);
        out[2] += p_pay * qp[0] * c.alpha;
        out[3] += p_pay * qp[1] * c.alpha;
        if c.reb > 0.0 {
            out[6] += ctx.df(rebate_date)? * surv_db(credit_time(rebate_date)?)[0] * c.reb;
        }
        if c.effective >= c.end {
            continue;
        }
        let credit = (credit_time(c.effective)?, credit_time(c.end)?);
        ensure!(credit.1 >= credit.0, BadDate("credit interval"));
        if credit.1 == credit.0 {
            continue;
        }
        let [mut q0, mut dq0] = surv_db(credit.0);
        if !at_def {
            let h = crv.integrated_hazard(credit.0, credit.1);
            let log_surv = -(beta * h);
            let loss = -log_surv.exp_m1();
            let dloss = h * log_surv.exp();
            for (k, dp) in [q0 * loss, dq0 * loss + q0 * dloss].into_iter().enumerate() {
                out[k] += p_pay * dp;
                if settles_aod {
                    out[4 + k] += p_pay * dp * c.alpha;
                }
            }
            continue;
        }
        let funding = (ctx.time(c.effective)?, ctx.time(c.end)?);
        ensure!(funding.1 >= funding.0, BadDate("discount interval"));
        knots.clear();
        knots.extend(
            crv.pillar_times
                .iter()
                .copied()
                .filter(|&t| credit.0 < t && t < credit.1),
        );
        for &t in ctx.disc.integration_knots() {
            if funding.0 < t && t < funding.1 {
                let x = map_time(t, funding, credit);
                if credit.0 < x && x < credit.1 {
                    knots.push(x);
                }
            }
        }
        sort_knots(&mut knots);
        let (mut a, mut p0, mut accrued) = (credit.0, ctx.rel_df(funding.0)?, c.accrued);
        for b in knots.iter().copied().chain([credit.1]) {
            let p1 = ctx.rel_df(map_time(b, credit, funding))?;
            let [q1, dq1] = surv_db(b);
            let dhh = crv.integrated_hazard(a, b);
            let fraction = map_time(b, credit, (c.accrued, c.accrued_end));
            let r = crate::default_interval(
                [p0, p1, q0, q1, beta * dhh],
                (accrued, fraction, 0.),
                Some([dq0, dq1, dhh]),
            );
            for k in 0..2 {
                out[k] += r[k];
                if settles_aod {
                    out[4 + k] += r[k + 2];
                }
            }
            (a, p0, q0, dq0, accrued) = (b, p1, q1, dq1, fraction);
        }
    }
    ensure!(all_fin(&out), NonFin("CDS leg"));
    Ok(out)
}

// 1. DatedIndexCds & Intrinsic-to-Market Basis Calibration.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexCdsCoupon {
    pub accrual_start: Date,
    pub accrual_end: Date,
    /// Paying before accrual end leaves protection live but ends premium
    /// accrual on default. This requires settlement at default time.
    pub payment_date: Date,
    pub accrual_fraction: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndexCdsConstituent<T: Real = f64> {
    pub name: String,
    pub weight: f64,
    pub recovery_rate: T,
    pub settled_default: bool,
}

impl<T: Real> IndexCdsConstituent<T> {
    fn validate(&self) -> Res<()> {
        let ok = !self.name.is_empty()
            && self.weight.is_finite()
            && self.weight > 0.0
            && self.recovery_rate.all_lanes_finite()
            && (0.0..1.0).contains(&self.recovery_rate.val());
        ensure!(ok, Inv("invalid constituent terms"));
        Ok(())
    }
    pub fn new(
        name: impl Into<String>,
        weight: f64,
        recovery_rate: T,
        settled_default: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let c = Self {
                name: name.into(),
                weight,
                recovery_rate,
                settled_default,
            };
            c.validate()?;
            Ok(c)
        })
    }
}

/// Dated CDX / iTraxx credit default swap index contract.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedIndexCds<T: Real = f64> {
    pub side: ProtectionSide,
    pub notional: T,
    pub running_coupon: T,
    pub protection_start: Date,
    pub coupons: Vec<IndexCdsCoupon>,
    pub constituents: Vec<IndexCdsConstituent<T>>,
    pub settles_accrual: bool,
    pub pays_at_default_time: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedIndexCdsValuation<T: Real = f64> {
    pub npv: T,
    pub protection_leg_npv: T,
    pub scheduled_premium_npv: T,
    pub accrual_on_default_npv: T,
    pub premium_leg_npv: T,
    pub risky_annuity: T,
    pub surviving_notional_factor: f64,
    pub fair_spread: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IndexBasisTarget<T: Real = f64> {
    MarketNpv(T),
    MarketSpread(T),
}
impl<T: Real> IndexBasisTarget<T> {
    fn map<S: Real>(self) -> IndexBasisTarget<S> {
        match self {
            Self::MarketNpv(v) => IndexBasisTarget::MarketNpv(S::from_f64(v.val())),
            Self::MarketSpread(s) => IndexBasisTarget::MarketSpread(S::from_f64(s.val())),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndexBasisCalibration<T: Real = f64> {
    pub hazard_multiplier: T,
    pub adjusted_curves: Vec<Crv<T>>,
    pub intrinsic_valuation: DatedIndexCdsValuation<T>,
    pub adjusted_valuation: DatedIndexCdsValuation<T>,
    pub market_valuation: Option<DatedIndexCdsValuation<T>>,
    pub basis_spread: T,
    pub calibration_residual: T,
}

impl<T: Real> DatedIndexCds<T> {
    fn validate(&self) -> Res<()> {
        let ok = self.notional.all_lanes_finite()
            && self.notional.val() > 0.0
            && self.running_coupon.all_lanes_finite()
            && self.running_coupon.val() >= 0.0
            && !self.coupons.is_empty()
            && !self.constituents.is_empty();
        ensure!(ok, Inv("invalid index CDS terms"));
        for (i, c) in self.coupons.iter().enumerate() {
            let c_ok = c.accrual_end > c.accrual_start
                && c.payment_date > c.accrual_start
                && (self.pays_at_default_time || c.payment_date >= c.accrual_end)
                && c.accrual_fraction.is_finite()
                && c.accrual_fraction > 0.0;
            ensure!(c_ok, BadDate("invalid coupon"));
            let ord = i == 0
                || (c.accrual_start >= self.coupons[i - 1].accrual_end
                    && c.payment_date >= self.coupons[i - 1].payment_date);
            ensure!(ord, BadDate("coupons not ordered"));
        }
        for c in &self.constituents {
            c.validate()?;
        }
        ensure!(
            self.surviving_notional_factor().is_finite(),
            NonFin("index weight")
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        side: ProtectionSide,
        notional: T,
        running_coupon: T,
        protection_start: Date,
        coupons: Vec<IndexCdsCoupon>,
        constituents: Vec<IndexCdsConstituent<T>>,
        settles_accrual: bool,
        pays_at_default_time: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let cds = Self {
                side,
                notional,
                running_coupon,
                protection_start,
                coupons,
                constituents,
                settles_accrual,
                pays_at_default_time,
            };
            cds.validate()?;
            Ok(cds)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_schedule(
        side: ProtectionSide,
        notional: T,
        running_coupon: T,
        schedule: &Schedule,
        calendar: &BitsetCalendar,
        payment_convention: BusinessDayConvention,
        coupon_day_counter: &DayCounter,
        protection_start: Date,
        constituents: Vec<IndexCdsConstituent<T>>,
        settles_accrual: bool,
        pays_at_default_time: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let dates = schedule.dates();
            ensure!(dates.len() >= 2, BadDate("schedule needs >= 2 dates"));
            let mut coupons = Vec::with_capacity(dates.len() - 1);
            for w in dates.windows(2) {
                let pay = calendar
                    .try_adjust(w[1], payment_convention)
                    .map_err(|_| BadDate("pay"))?;
                let alpha = coupon_day_counter.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
                coupons.push(IndexCdsCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date: pay,
                    accrual_fraction: alpha,
                });
            }
            Self::new(
                side,
                notional,
                running_coupon,
                protection_start,
                coupons,
                constituents,
                settles_accrual,
                pays_at_default_time,
            )
        })
    }

    pub fn surviving_notional_factor(&self) -> f64 {
        self.constituents
            .iter()
            .filter(|c| !c.settled_default)
            .map(|c| c.weight)
            .sum()
    }

    pub fn maturity_date(&self) -> Date {
        self.coupons
            .last()
            .map(|c| c.accrual_end)
            .unwrap_or(self.protection_start)
    }

    fn map_scalar<S: Real>(&self) -> DatedIndexCds<S> {
        let constituents = self
            .constituents
            .iter()
            .map(|c| IndexCdsConstituent {
                name: c.name.clone(),
                weight: c.weight,
                recovery_rate: S::from_f64(c.recovery_rate.val()),
                settled_default: c.settled_default,
            })
            .collect();
        DatedIndexCds {
            side: self.side,
            notional: S::from_f64(self.notional.val()),
            running_coupon: S::from_f64(self.running_coupon.val()),
            protection_start: self.protection_start,
            coupons: self.coupons.clone(),
            constituents,
            settles_accrual: self.settles_accrual,
            pays_at_default_time: self.pays_at_default_time,
        }
    }

    fn resolve_coupons(
        &self,
        as_of: Date,
        forward_start: Option<Date>,
        dc: &DayCounter,
    ) -> Res<Vec<ResCpn>> {
        let floor = forward_start.unwrap_or(as_of);
        let p_floor = self.protection_start.max(floor);
        let mut out = Vec::with_capacity(self.coupons.len());
        for c in &self.coupons {
            if (c.payment_date <= floor && c.accrual_end <= p_floor)
                || forward_start.is_some_and(|s| c.accrual_end <= s)
            {
                continue;
            }
            let t_s = if c.accrual_start >= as_of {
                yf(dc, as_of, c.accrual_start)?
            } else {
                -yf(dc, c.accrual_start, as_of)?
            };
            let end = c.accrual_end.max(as_of);
            let effective = c.accrual_start.max(p_floor);
            let tenor = yf(dc, as_of, end)? - t_s;
            let accrued = |date| -> Res<f64> {
                if date <= c.accrual_start || tenor == 0. {
                    return Ok(0.);
                }
                let w = (yf(dc, as_of, date)? - t_s) / tenor;
                ensure!((0. ..=1.).contains(&w), BadDate("coupon accrual"));
                Ok(c.accrual_fraction * w)
            };
            if c.payment_date > floor {
                let last = end.min(c.payment_date);
                out.push(ResCpn {
                    effective,
                    end: last,
                    payment: c.payment_date,
                    alpha: c.accrual_fraction,
                    accrued: if effective < last {
                        accrued(effective)?
                    } else {
                        0.
                    },
                    accrued_end: if last < end {
                        accrued(last)?
                    } else {
                        c.accrual_fraction
                    },
                    reb: if forward_start.is_some() {
                        accrued(floor)?
                    } else {
                        0.
                    },
                });
            }
            // After an advance payment the remaining interval has only
            // protection. In particular no second premium is due on default.
            if effective.max(c.payment_date) < end {
                out.push(ResCpn {
                    effective: effective.max(c.payment_date),
                    end,
                    payment: end,
                    alpha: 0.,
                    accrued: 0.,
                    accrued_end: 0.,
                    reb: 0.,
                });
            }
        }
        Ok(out)
    }

    // Price and calibrate the same signed currency amounts. Multiplying
    // the notional by the coupon alone can lose a finite payment.
    fn buyer_residual(&self, prot: T, sched: T, aod: T, target: T) -> T {
        let w = ScaledJetCoeff::from_f64(1.);
        let (n, c, one) = (self.notional, self.running_coupon, T::one());
        sum_products(&[
            (w, [n, prot, one]),
            (-w, [n, c, sched]),
            (-w, [n, c, aod]),
            (-w, [target, one, one]),
        ])
    }

    fn finalize(&self, prot: T, sched: T, aod: T, surv: f64) -> Res<DatedIndexCdsValuation<T>> {
        let (ann, prot_npv) = (sched + aod, self.notional * prot);
        let premium = |u| {
            sum_products(&[(
                ScaledJetCoeff::from_f64(1.),
                [self.notional, self.running_coupon, u],
            )])
        };
        let (sch_npv, aod_npv) = (premium(sched), premium(aod));
        let prem_npv = sch_npv + aod_npv;
        let net = self.buyer_residual(prot, sched, aod, T::zero());
        let npv = if self.side == ProtectionSide::Buyer {
            net
        } else {
            -net
        };
        let fair_spread = (ann.val() > 0.0).then(|| prot / ann);
        ensure!(
            all_fin(&[npv, prot_npv, sch_npv, aod_npv, prem_npv, ann])
                && fair_spread.is_none_or(|s| s.all_lanes_finite()),
            NonFin("CDS")
        );
        Ok(DatedIndexCdsValuation {
            npv,
            protection_leg_npv: prot_npv,
            scheduled_premium_npv: sch_npv,
            accrual_on_default_npv: aod_npv,
            premium_leg_npv: prem_npv,
            risky_annuity: ann,
            surviving_notional_factor: surv,
            fair_spread,
        })
    }

    pub fn price_market<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        index_curve: &Crv<T>,
        index_recovery: T,
        curve_clock: &DayCounter,
    ) -> Res<DatedIndexCdsValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let ok =
                index_recovery.all_lanes_finite() && (0.0..1.0).contains(&index_recovery.val());
            ensure!(ok, Inv("index_recovery"));
            check_crv(index_curve, as_of)?;
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let surv = self.surviving_notional_factor();
            if surv == 0.0 {
                return self.finalize(T::zero(), T::zero(), T::zero(), 0.0);
            }
            let cpns = self.resolve_coupons(as_of, None, curve_clock)?;
            let fl = (self.settles_accrual, self.pays_at_default_time);
            let l = integrate_curve(&cpns, fl, as_of, &ctx, index_curve, T::one())?;
            let lgd = T::one() - index_recovery;
            self.finalize(l[0] * lgd * surv, l[2] * surv, l[4] * surv, surv)
        })
    }

    fn eval_intrinsic_db<D: YieldTermStructure<T> + ?Sized>(
        &self,
        ctx: &Ctx<'_, T, D>,
        forward_start: Option<Date>,
        curves: &[Crv<T>],
        beta: T,
    ) -> Res<(UnitLegs<T>, f64)> {
        ensure!(curves.len() == self.constituents.len(), Inv("curve count"));
        let floor = forward_start.unwrap_or(ctx.as_of);
        ensure!(floor >= ctx.as_of, BadDate("floor < as_of"));
        for crv in curves {
            check_crv(crv, ctx.as_of)?;
        }
        let surv = self.surviving_notional_factor();
        let mut tot = [T::zero(); 7];
        if surv == 0.0 {
            return Ok((tot, 0.0));
        }
        let cpns = self.resolve_coupons(ctx.as_of, forward_start, ctx.dc)?;
        let fl = (self.settles_accrual, self.pays_at_default_time);
        for (c, crv) in self.constituents.iter().zip(curves) {
            if !c.settled_default {
                let l = integrate_curve(&cpns, fl, floor, ctx, crv, beta)?;
                add_legs(&mut tot, l, c.weight, T::one() - c.recovery_rate);
            }
        }
        Ok((tot, surv))
    }

    fn basis_res_db<D: YieldTermStructure<T> + ?Sized>(
        &self,
        ctx: &Ctx<'_, T, D>,
        curves: &[Crv<T>],
        target: IndexBasisTarget<T>,
        beta: T,
    ) -> Res<(T, T)> {
        let (l, _) = self.eval_intrinsic_db(ctx, None, curves, beta)?;
        let (ann, dann) = (l[2] + l[4], l[3] + l[5]);
        ensure!(ann.val() > 0.0, ZeroAnn);
        Ok(match target {
            IndexBasisTarget::MarketNpv(v) => {
                let tb = if self.side == ProtectionSide::Buyer {
                    v
                } else {
                    -v
                };
                (
                    self.buyer_residual(l[0], l[2], l[4], tb),
                    self.buyer_residual(l[1], l[3], l[5], T::zero()),
                )
            }
            IndexBasisTarget::MarketSpread(s) => {
                let spread = l[0] / ann;
                (spread - s, (-spread).mul_add(dann, l[1]) / ann)
            }
        })
    }

    pub fn price_intrinsic<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        constituent_curves: &[Crv<T>],
        curve_clock: &DayCounter,
    ) -> Res<DatedIndexCdsValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let (l, surv) = self.eval_intrinsic_db(&ctx, None, constituent_curves, T::one())?;
            self.finalize(l[0], l[2], l[4], surv)
        })
    }

    /// Calibrate $\beta > 0$ so $Q_i^{\text{adj}}(0, t) = Q_i(0, t)^\beta$ matches `target`
    /// to `< 1e-12`, lifted through exact 1D IFT AD (`Dual` / `Dual2` / `TapeVar`).
    pub fn calibrate_basis_to_target<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        constituent_curves: &[Crv<T>],
        curve_clock: &DayCounter,
        target: IndexBasisTarget<T>,
    ) -> Res<IndexBasisCalibration<T>> {
        use IndexBasisTarget as Tgt;
        TapeScope::rollback_on_err(|| {
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let intr = self.price_intrinsic(as_of, discount, constituent_curves, curve_clock)?;
            ensure!(intr.surviving_notional_factor > 0.0, ZeroSurv);
            ensure!(intr.risky_annuity.val() > 0.0, ZeroAnn);
            match target {
                Tgt::MarketNpv(v) => ensure!(v.all_lanes_finite(), Inv("target NPV")),
                Tgt::MarketSpread(s) => {
                    ensure!(s.all_lanes_finite() && s.val() > 0.0, Inv("target spread"))
                }
            }
            // Primal bracket trials and the scalar slope can query an
            // active funding curve. Keep these probes off the caller's tape.
            let (b_star, slope) = TapeScope::probe(|| -> Res<_> {
                let dv = ValDisc(discount, PhantomData);
                let (cf, vf, tf, xf) = (
                    self.map_scalar::<f64>(),
                    map_curves::<T, f64>(constituent_curves),
                    target.map(),
                    Ctx::new(as_of, &dv, curve_clock)?,
                );
                let residual = |b| cf.basis_res_db(&xf, &vf, tf, b).map(|p| p.0);
                let at_zero = residual(0.)?;
                ensure!(at_zero < 0., Unbr("basis"));
                let (b_star, _) =
                    solve_monotone_spread_with_bracket(at_zero, 2., 250, Unbr("basis"), |b| {
                        match residual(b) {
                            Err(ZeroAnn) => Ok(None),
                            value => value.map(Some),
                        }
                    })?;
                let slope = cf.basis_res_db(&xf, &vf, tf, b_star)?.1;
                Ok((b_star, slope))
            })?;
            let beta = try_ift_lift_1d_fallible(
                b_star,
                slope,
                |b| {
                    self.basis_res_db(&ctx, constituent_curves, target, b)
                        .map(|p| p.0)
                },
                |e| Solv(e.to_string()),
            )?;
            ensure!(beta.all_lanes_finite() && beta.val() > 0.0, NonFin("beta"));
            let mut adj_curves = Vec::with_capacity(constituent_curves.len());
            for c in constituent_curves {
                let h = c.hazard_rates.iter().map(|&r| r * beta).collect();
                adj_curves.push(
                    Crv::try_new(c.reference_date, c.pillar_times.clone(), h)
                        .map_err(|_| NonFin("adj"))?,
                );
            }
            let adj = self.price_intrinsic(as_of, discount, &adj_curves, curve_clock)?;
            let (res, sc) = match target {
                Tgt::MarketNpv(v) => (adj.npv - v, v.val().abs().max(self.notional.val()).max(1.0)),
                Tgt::MarketSpread(s) => {
                    (adj.fair_spread.ok_or(ZeroAnn)? - s, s.val().abs().max(1.0))
                }
            };
            ensure!(
                res.val().abs() < 1e-12 * sc,
                Solv("basis residual > 1e-12".into())
            );
            let basis_spread = adj.fair_spread.ok_or(ZeroAnn)? - intr.fair_spread.ok_or(ZeroAnn)?;
            Ok(IndexBasisCalibration {
                hazard_multiplier: beta,
                adjusted_curves: adj_curves,
                intrinsic_valuation: intr,
                adjusted_valuation: adj,
                market_valuation: None,
                basis_spread,
                calibration_residual: res,
            })
        })
    }

    pub fn calibrate_basis_to_market_curve<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        constituent_curves: &[Crv<T>],
        market_index_curve: &Crv<T>,
        index_recovery: T,
        curve_clock: &DayCounter,
    ) -> Res<IndexBasisCalibration<T>> {
        TapeScope::rollback_on_err(|| {
            let mkt = self.price_market(
                as_of,
                discount,
                market_index_curve,
                index_recovery,
                curve_clock,
            )?;
            let tgt = IndexBasisTarget::MarketNpv(mkt.npv);
            let mut cal = self.calibrate_basis_to_target(
                as_of,
                discount,
                constituent_curves,
                curve_clock,
                tgt,
            )?;
            cal.market_valuation = Some(mkt);
            Ok(cal)
        })
    }
}

// 2. DatedIndexCdsOption (FEP + Pedersen/Black Lognormal & Bachelier Normal).

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IndexCdsOptionType {
    Payer,
    Receiver,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IndexCdsOptionVolModel {
    BlackLognormal,
    BachelierNormal,
}

/// European payer or receiver option at expiry $T_e$ on a forward [`DatedIndexCds`] over $[T_e, T_m]$.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedIndexCdsOption<T: Real = f64> {
    pub option_type: IndexCdsOptionType,
    pub expiry_date: Date,
    pub strike_spread: T,
    pub underlying: DatedIndexCds<T>,
    pub include_fep: bool,
    pub realized_fep_unit: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedIndexCdsOptionValuation<T: Real = f64> {
    pub npv: T,
    pub expiry_time: f64,
    pub discount_to_expiry: T,
    pub forward_rpv01: T,
    pub unit_forward_rpv01: T,
    pub unit_forward_protection: T,
    pub forward_spread: T,
    pub unit_fep: T,
    pub fep_pv: T,
    pub fep_adjusted_forward_spread: T,
    pub vega: T,
}

fn eval_spread_opt<T: Real>(
    model: IndexCdsOptionVolModel,
    is_payer: bool,
    (fwd, strike, rpv01, vol): (T, T, T, T),
    t_exp: f64,
    gap: T,
) -> Res<(T, T)> {
    use IndexCdsOptionVolModel as VM;
    use ql_ad::Jet1;
    ensure!(vol.all_lanes_finite() && vol.val() >= 0.0, Inv("vol"));
    let expiry = T::from_f64(t_exp);
    if model == VM::BlackLognormal && t_exp > 0. && vol.val() > 0. {
        ensure!(fwd.val() > 0. && strike.val() > 0., Inv("Black F,K<=0"));
    }
    // Differentiate the same premium from the unrounded exercise cash.
    let c = Jet1::<T>::constant;
    let v = Jet1::variable(vol);
    let mark = match model {
        VM::BlackLognormal => ql_vol::black76_price_with_difference(
            c(fwd),
            c(strike),
            c(gap),
            v,
            c(expiry),
            c(rpv01),
            is_payer,
        ),
        VM::BachelierNormal => {
            ql_vol::bachelier_price(c(gap), c(T::zero()), v, c(expiry), c(rpv01), is_payer)
        }
    };
    // On the zero-volatility tie only the fixed-ATM right vega is identified.
    let price = if (t_exp == 0. || vol.val() == 0.)
        && gap.val() == 0.
        && (t_exp == 0. || gap.has_nonzero_derivative_lanes())
    {
        T::zero()
    } else {
        mark.v
    };
    Ok((price, mark.dv))
}

impl<T: Real> DatedIndexCdsOption<T> {
    fn validate(&self) -> Res<()> {
        self.underlying.validate()?;
        ensure!(self.strike_spread.all_lanes_finite(), Inv("strike"));
        ensure!(
            self.realized_fep_unit.all_lanes_finite() && self.realized_fep_unit.val() >= 0.0,
            Inv("realized_fep_unit")
        );
        ensure!(
            self.underlying.maturity_date() > self.expiry_date,
            BadDate("expiry>=mat")
        );
        Ok(())
    }

    pub fn new(
        option_type: IndexCdsOptionType,
        expiry_date: Date,
        strike_spread: T,
        underlying: DatedIndexCds<T>,
        include_fep: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let opt = Self {
                option_type,
                expiry_date,
                strike_spread,
                underlying,
                include_fep,
                realized_fep_unit: T::zero(),
            };
            opt.validate()?;
            Ok(opt)
        })
    }

    pub fn with_realized_fep(mut self, realized_fep_unit: T) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            self.realized_fep_unit = realized_fep_unit;
            self.validate()?;
            Ok(self)
        })
    }

    fn exercise_gap(&self, annuity: T, protection: T, fep: T) -> Option<T> {
        // Keep the quoted forward tie when no front-end cash is due.
        (fep.val() != 0.).then(|| {
            crate::cds_option::index_exercise_cash(
                protection,
                fep,
                annuity,
                self.strike_spread,
                T::zero(),
            ) / annuity
        })
    }

    fn fwd_parts<D: YieldTermStructure<T> + ?Sized>(
        &self,
        ctx: &Ctx<'_, T, D>,
        curves: &[Crv<T>],
    ) -> Res<(f64, T, T, T, T, T)> {
        self.validate()?;
        ensure!(self.expiry_date >= ctx.as_of, BadDate("option expired"));
        let t_e = yf(ctx.dc, ctx.as_of, self.expiry_date)?;
        let p_te = ctx.df(self.expiry_date)?;
        let (l, _) =
            self.underlying
                .eval_intrinsic_db(ctx, Some(self.expiry_date), curves, T::one())?;
        let u_rpv01 = l[2] + l[4] - l[6];
        ensure!(u_rpv01.all_lanes_finite() && u_rpv01.val() > 0.0, ZeroAnn);
        let u_fep = if self.include_fep {
            let mut loss = self.realized_fep_unit;
            for (c, crv) in self.underlying.constituents.iter().zip(curves) {
                if !c.settled_default && self.expiry_date > ctx.as_of {
                    let tc = yf(ctx.dc, crv.reference_date, ctx.as_of)?;
                    let end = yf(ctx.dc, crv.reference_date, self.expiry_date)?;
                    ensure!(end >= tc, BadDate("credit expiry"));
                    let dp = crv.conditional_default_probability(tc, end);
                    loss += (T::one() - c.recovery_rate) * dp * c.weight;
                }
            }
            p_te * loss
        } else {
            T::zero()
        };
        Ok((t_e, p_te, u_rpv01, l[0], u_fep, (l[0] + u_fep) / u_rpv01))
    }

    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        constituent_curves: &[Crv<T>],
        volatility: T,
        vol_model: IndexCdsOptionVolModel,
        curve_clock: &DayCounter,
    ) -> Res<DatedIndexCdsOptionValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let (t_e, p_te, u_rpv01, u_prot, u_fep, fwd_fep) =
                self.fwd_parts(&ctx, constituent_curves)?;
            let rpv01 = self.underlying.notional * u_rpv01;
            let is_payer = self.option_type == IndexCdsOptionType::Payer;
            let gap = self
                .exercise_gap(u_rpv01, u_prot, u_fep)
                .unwrap_or_else(|| fwd_fep - self.strike_spread);
            let (npv, vega) = eval_spread_opt(
                vol_model,
                is_payer,
                (fwd_fep, self.strike_spread, rpv01, volatility),
                t_e,
                gap,
            )?;
            let (fwd_s, fep_pv) = (u_prot / u_rpv01, self.underlying.notional * u_fep);
            ensure!(
                all_fin(&[npv, rpv01, fwd_s, fep_pv, fwd_fep, vega]),
                NonFin("option")
            );
            Ok(DatedIndexCdsOptionValuation {
                npv,
                expiry_time: t_e,
                discount_to_expiry: p_te,
                forward_rpv01: rpv01,
                unit_forward_rpv01: u_rpv01,
                unit_forward_protection: u_prot,
                forward_spread: fwd_s,
                unit_fep: u_fep,
                fep_pv,
                fep_adjusted_forward_spread: fwd_fep,
                vega,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_market<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        market_index_curve: &Crv<T>,
        index_recovery: T,
        volatility: T,
        vol_model: IndexCdsOptionVolModel,
        curve_clock: &DayCounter,
    ) -> Res<DatedIndexCdsOptionValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            ensure!(
                index_recovery.all_lanes_finite() && (0.0..1.0).contains(&index_recovery.val()),
                Inv("index_recovery")
            );
            let mut proxy = self.clone();
            for c in &mut proxy.underlying.constituents {
                c.recovery_rate = index_recovery;
            }
            let curves = vec![market_index_curve.clone(); proxy.underlying.constituents.len()];
            proxy.price(as_of, discount, &curves, volatility, vol_model, curve_clock)
        })
    }

    pub fn implied_volatility<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount: &D,
        constituent_curves: &[Crv<T>],
        target_npv: T,
        vol_model: IndexCdsOptionVolModel,
        curve_clock: &DayCounter,
    ) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                target_npv.all_lanes_finite() && target_npv.val() >= 0.0,
                Inv("target_npv")
            );
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let (t_e, _, u_rpv01, prot, fep, fwd_fep) = self.fwd_parts(&ctx, constituent_curves)?;
            ensure!(t_e > 0.0, BadDate("T_e <= 0"));
            let (rpv01, is_payer) = (
                self.underlying.notional * u_rpv01,
                self.option_type == IndexCdsOptionType::Payer,
            );
            let (f0, k0, a0, tgt0) = (
                fwd_fep.val(),
                self.strike_spread.val(),
                rpv01.val(),
                target_npv.val(),
            );
            let gap = self.exercise_gap(u_rpv01, prot, fep);
            let d = gap.map_or(f0 - k0, Real::val);
            let intr = a0 * if is_payer { d } else { -d }.max(0.0);
            ensure!(tgt0 > intr, Arb("target <= intrinsic"));
            if vol_model == IndexCdsOptionVolModel::BlackLognormal {
                ensure!(f0 > 0.0 && k0 > 0.0, Inv("Black F,K<=0"));
                ensure!(
                    tgt0 < a0 * if is_payer { f0 } else { k0 },
                    Arb("exceeds Black bound")
                );
            }
            let model = match vol_model {
                IndexCdsOptionVolModel::BlackLognormal => {
                    ql_vol::OptionletModel::ShiftedLognormal { shift: T::zero() }
                }
                IndexCdsOptionVolModel::BachelierNormal => ql_vol::OptionletModel::Normal,
            };
            let sig_ad = model
                .implied_from_discounted_price(
                    fwd_fep,
                    self.strike_spread,
                    gap,
                    t_e,
                    target_npv,
                    rpv01,
                    is_payer,
                )
                .map_err(|e| Solv(e.to_string()))?;
            ensure!(
                sig_ad.all_lanes_finite() && sig_ad.val() > 0.0,
                NonFin("implied vol")
            );
            Ok(sig_ad)
        })
    }
}

// 3. Constituent Credit Index Sensitivity & JTD Decomposition.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditIndexDecompositionMethod {
    ExactConstituentAd,
    NotionalWeighted,
    LossWeighted,
    DeltaWeighted,
}

#[derive(Clone, Copy, Debug)]
pub enum CreditIndexTrade<'a> {
    IndexCds(&'a DatedIndexCds<f64>),
    IndexCdsOption {
        option: &'a DatedIndexCdsOption<f64>,
        volatility: f64,
        vol_model: IndexCdsOptionVolModel,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConstituentCreditSensitivity {
    pub name: String,
    pub weight: f64,
    pub decomposition_weight: f64,
    pub settled_default: bool,
    pub pillar_times: Vec<f64>,
    pub pillar_cs01: Vec<f64>,
    pub total_cs01: f64,
    pub jump_to_default: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreditIndexSensitivityDecomposition {
    pub trade_npv: f64,
    pub total_index_cs01: f64,
    pub decomposed_cs01_sum: f64,
    pub cs01_conservation_error: f64,
    pub total_jump_to_default: f64,
    pub constituents: Vec<ConstituentCreditSensitivity>,
}

fn lift_opt(o: &DatedIndexCdsOption<f64>) -> DatedIndexCdsOption<TapeVar<f64>> {
    DatedIndexCdsOption {
        option_type: o.option_type,
        expiry_date: o.expiry_date,
        strike_spread: TapeVar::from_f64(o.strike_spread),
        underlying: o.underlying.map_scalar(),
        include_fep: o.include_fep,
        realized_fep_unit: TapeVar::from_f64(o.realized_fep_unit),
    }
}

fn compute_jtds<D: YieldTermStructure<f64> + ?Sized>(
    trade: CreditIndexTrade<'_>,
    ctx: &Ctx<'_, f64, D>,
    curves: &[Crv<f64>],
    market: Option<(&Crv<f64>, f64)>,
) -> Res<Vec<f64>> {
    let mut out = Vec::new();
    match trade {
        CreditIndexTrade::IndexCds(cds) => {
            let s = if cds.side == ProtectionSide::Buyer {
                1.0
            } else {
                -1.0
            };
            // Coupons earned before the jump remain payable in either state.
            let cpns = cds.resolve_coupons(ctx.as_of, Some(ctx.as_of), ctx.dc)?;
            let c0 = cpns
                .iter()
                .find(|c| c.effective == ctx.as_of && c.end > ctx.as_of);
            let fl = (cds.settles_accrual, cds.pays_at_default_time);
            for (c, crv) in cds.constituents.iter().zip(curves) {
                if c.settled_default {
                    out.push(0.0);
                    continue;
                }
                let (mark_curve, mark_recovery) = market.unwrap_or((crv, c.recovery_rate));
                let l = integrate_curve(&cpns, fl, ctx.as_of, ctx, mark_curve, 1.0)?;
                let (df, accrued) = match c0 {
                    None => (0., 0.),
                    Some(p) if cds.pays_at_default_time => (1., p.accrued),
                    Some(p) => (ctx.df(p.payment)?, p.alpha),
                };
                let aod = if cds.settles_accrual { accrued } else { 0. };
                let w = ScaledJetCoeff::from_f64(s * cds.notional) * c.weight;
                let coupon = cds.running_coupon;
                out.push(sum_products(&[
                    (w, [df, 1. - c.recovery_rate, 1.]),
                    (-w, [df, coupon, aod]),
                    (-w, [l[0], 1. - mark_recovery, 1.]),
                    (w, [l[2], coupon, 1.]),
                    (w, [l[4], coupon, 1.]),
                ]));
            }
        }
        CreditIndexTrade::IndexCdsOption {
            option: o,
            volatility: v,
            vol_model: m,
        } => {
            let price = |opt: &DatedIndexCdsOption| match market {
                Some((crv, rec)) => opt.price_market(ctx.as_of, ctx.disc, crv, rec, v, m, ctx.dc),
                None => opt.price(ctx.as_of, ctx.disc, curves, v, m, ctx.dc),
            };
            let pre = price(o)?.npv;
            let p_te = ctx.df(o.expiry_date)?;
            let n_surv = o
                .underlying
                .constituents
                .iter()
                .filter(|c| !c.settled_default)
                .count();
            for (i, c) in o.underlying.constituents.iter().enumerate() {
                if c.settled_default {
                    out.push(0.0);
                    continue;
                }
                let lgd = 1. - c.recovery_rate;
                if n_surv == 1 {
                    let jump = if o.include_fep && o.option_type == IndexCdsOptionType::Payer {
                        let w = ScaledJetCoeff::from_f64(o.underlying.notional) * p_te;
                        sum_products(&[
                            (w, [o.realized_fep_unit, 1.]),
                            (w, [c.weight, lgd]),
                            (ScaledJetCoeff::from_f64(-1.), [pre, 1.]),
                        ])
                    } else {
                        -pre
                    };
                    out.push(jump);
                    continue;
                }
                let mut p = o.clone();
                p.underlying.constituents[i].settled_default = true;
                if p.include_fep {
                    p.realized_fep_unit += c.weight * lgd;
                }
                out.push(price(&p)?.npv - pre);
            }
        }
    }
    Ok(out)
}

fn make_tape_crv(crv: &Crv<f64>, active: bool) -> (Crv<TapeVar<f64>>, Vec<TapeVar<f64>>) {
    let vs: Vec<_> = crv
        .hazard_rates
        .iter()
        .map(|&h| {
            if active {
                TapeScope::with_active(|t| t.input(h))
            } else {
                TapeVar::from_f64(h)
            }
        })
        .collect();
    (
        Crv::new(crv.reference_date, crv.pillar_times.clone(), vs.clone()),
        vs,
    )
}

fn eval_tape_trade<D: YieldTermStructure<TapeVar<f64>> + ?Sized>(
    trade: CreditIndexTrade<'_>,
    as_of: Date,
    disc: &D,
    curves: &[Crv<TapeVar<f64>>],
    mkt_rec: Option<TapeVar<f64>>,
    dc: &DayCounter,
) -> Res<TapeVar<f64>> {
    Ok(match trade {
        CreditIndexTrade::IndexCds(c) => match mkt_rec {
            None => c.map_scalar().price_intrinsic(as_of, disc, curves, dc)?.npv,
            Some(r) => {
                c.map_scalar()
                    .price_market(as_of, disc, &curves[0], r, dc)?
                    .npv
            }
        },
        CreditIndexTrade::IndexCdsOption {
            option: o,
            volatility: v,
            vol_model: vm,
        } => {
            let (lo, vt) = (lift_opt(o), TapeVar::from_f64(v));
            match mkt_rec {
                None => lo.price(as_of, disc, curves, vt, vm, dc)?.npv,
                Some(r) => lo.price_market(as_of, disc, &curves[0], r, vt, vm, dc)?.npv,
            }
        }
    })
}

fn tape_cs01(
    cap: usize,
    f: impl FnOnce() -> Res<(TapeVar<f64>, Vec<Vec<TapeVar<f64>>>)>,
) -> Res<(f64, Vec<Vec<f64>>)> {
    let guard = TapeScope::guard_with_capacity(cap);
    let (out, vl) = f()?;
    // Scale before reversing so the unscaled hazard derivative need not fit in f64.
    let adj = TapeScope::gradient_from(out * 1e-4);
    let cs01s = vl
        .iter()
        .map(|vs| vs.iter().map(|&v| adj.gradient(v)).collect())
        .collect();
    let npv = out.val;
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
    Ok((npv, cs01s))
}

/// Decompose credit index swap or option CS01 and Jump-to-Default (`JTD`) exposures down to
/// constituent single-name hazard pillars with exact CS01 sum conservation.
/// Weighted methods mark both sides of each jump on the supplied market curve.
/// The defaulted name settles at its own recovery rate.
#[allow(clippy::too_many_arguments)]
pub fn decompose_credit_index_sensitivities<D: YieldTermStructure<f64> + ?Sized>(
    trade: CreditIndexTrade<'_>,
    as_of: Date,
    discount: &D,
    constituent_curves: &[Crv<f64>],
    market_index_curve: Option<(&Crv<f64>, f64)>,
    method: CreditIndexDecompositionMethod,
    curve_clock: &DayCounter,
) -> Res<CreditIndexSensitivityDecomposition> {
    use CreditIndexDecompositionMethod as M;
    let und = match trade {
        CreditIndexTrade::IndexCds(cds) => cds,
        CreditIndexTrade::IndexCdsOption { option, .. } => &option.underlying,
    };
    und.validate()?;
    ensure!(
        constituent_curves.len() == und.constituents.len(),
        Inv("curve count")
    );
    for c in constituent_curves {
        check_crv(c, as_of)?;
    }
    let (m, ctx, d_t) = (
        und.constituents.len(),
        Ctx::new(as_of, discount, curve_clock)?,
        ValDisc(discount, PhantomData),
    );
    let market = market_index_curve.filter(|_| method != M::ExactConstituentAd);
    if let Some((idx_c, idx_r)) = market {
        check_crv(idx_c, as_of)?;
        ensure!(
            idx_r.is_finite() && (0.0..1.0).contains(&idx_r),
            Inv("index_recovery")
        );
    }
    let jtds = compute_jtds(trade, &ctx, constituent_curves, market)?;

    let (trade_npv, total_index_cs01, pillars, cs01s, dws) = if let Some((idx_c, idx_r)) = market {
        let (npv, idx_v) = tape_cs01(16_384, || {
            let (ic, vs) = make_tape_crv(idx_c, true);
            Ok((
                eval_tape_trade(
                    trade,
                    as_of,
                    &d_t,
                    &[ic],
                    Some(TapeVar::from_f64(idx_r)),
                    curve_clock,
                )?,
                vec![vs],
            ))
        })?;
        let idx_cs01 = &idx_v[0];
        let mut raw_w = Vec::with_capacity(m);
        for (c, crv) in und.constituents.iter().zip(constituent_curves) {
            let w = if c.settled_default {
                0.0
            } else {
                let tc = yf(curve_clock, crv.reference_date, as_of)?;
                let end = yf(
                    curve_clock,
                    crv.reference_date,
                    und.maturity_date().max(as_of),
                )?;
                ensure!(end >= tc, BadDate("credit maturity"));
                match method {
                    M::NotionalWeighted => c.weight,
                    M::LossWeighted => {
                        c.weight
                            * (1.0 - c.recovery_rate)
                            * crv.conditional_default_probability(tc, end)
                    }
                    M::DeltaWeighted => {
                        c.weight * (end - tc) * (-crv.integrated_hazard(tc, end)).exp()
                    }
                    M::ExactConstituentAd => unreachable!(),
                }
            };
            raw_w.push(w);
        }
        let (mut w_sum, surv) = (raw_w.iter().sum::<f64>(), und.surviving_notional_factor());
        if surv > 0.0 && !(w_sum.is_finite() && w_sum > 0.0) {
            for (w, c) in raw_w.iter_mut().zip(&und.constituents) {
                *w = if c.settled_default { 0.0 } else { c.weight };
            }
            w_sum = surv;
        }
        let dws: Vec<f64> = if w_sum > 0.0 {
            raw_w.iter().map(|&w| w / w_sum).collect()
        } else {
            vec![0.0; m]
        };
        let tot: f64 = idx_cs01.iter().sum();
        let cs01s = dws
            .iter()
            .map(|&dw| idx_cs01.iter().map(|&x| dw * x).collect())
            .collect();
        (npv, tot, vec![idx_c.pillar_times.clone(); m], cs01s, dws)
    } else {
        let (npv, mut cs01s) = tape_cs01(32_768, || {
            let (mut vl, mut ct) = (Vec::with_capacity(m), Vec::with_capacity(m));
            for (c, crv) in und.constituents.iter().zip(constituent_curves) {
                let (tc, vs) = make_tape_crv(crv, !c.settled_default);
                ct.push(tc);
                vl.push(vs);
            }
            Ok((
                eval_tape_trade(trade, as_of, &d_t, &ct, None, curve_clock)?,
                vl,
            ))
        })?;
        for (i, c) in und.constituents.iter().enumerate() {
            if c.settled_default {
                cs01s[i].fill(0.0);
            }
        }
        let tot: f64 = cs01s.iter().flatten().sum();
        let dws = cs01s
            .iter()
            .map(|v| {
                if tot != 0.0 {
                    v.iter().sum::<f64>() / tot
                } else {
                    0.0
                }
            })
            .collect();
        (
            npv,
            tot,
            constituent_curves
                .iter()
                .map(|c| c.pillar_times.clone())
                .collect(),
            cs01s,
            dws,
        )
    };

    let mut constituents = Vec::with_capacity(m);
    for (i, (pillar_times, pillar_cs01)) in pillars.into_iter().zip(cs01s).enumerate() {
        let c = &und.constituents[i];
        constituents.push(ConstituentCreditSensitivity {
            name: c.name.clone(),
            weight: c.weight,
            decomposition_weight: dws[i],
            settled_default: c.settled_default,
            pillar_times,
            total_cs01: pillar_cs01.iter().sum(),
            pillar_cs01,
            jump_to_default: jtds[i],
        });
    }
    let decomposed_cs01_sum: f64 = constituents.iter().map(|c| c.total_cs01).sum();
    let total_jump_to_default: f64 = constituents.iter().map(|c| c.jump_to_default).sum();
    let cs01_conservation_error = (decomposed_cs01_sum - total_index_cs01).abs();
    ensure!(
        all_fin(&[
            trade_npv,
            total_index_cs01,
            cs01_conservation_error,
            total_jump_to_default
        ]) && all_fin(&dws),
        NonFin("index sensitivities")
    );
    Ok(CreditIndexSensitivityDecomposition {
        trade_npv,
        total_index_cs01,
        decomposed_cs01_sum,
        cs01_conservation_error,
        total_jump_to_default,
        constituents,
    })
}
