//! Dated Credit Index Swaps (`DatedIndexCds`), European Credit Index Options
//! (`DatedIndexCdsOption`) with Front-End Protection (`FEP`), intrinsic-to-market
//! homogeneous hazard-multiplier basis calibration ($Q_i^{\text{adj}}(0, t) = Q_i(0, t)^\beta$)
//! with exact 1D IFT AD (`Dual` / `Dual2` / `TapeVar`), and constituent single-name
//! hazard-pillar CS01 / jump-to-default (`JTD`) sensitivity decomposition.

use crate::{ProtectionSide, SurvivalProbabilityCurve, merge_knots};
use ql_ad::{Dual2, Real, TapeScope, TapeVar, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Schedule};
use std::marker::PhantomData;
use thiserror::Error;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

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
    fn rel_df(&self, dt: f64) -> Res<T> {
        let t = self.t0 + dt;
        ensure!(t.is_finite() && t >= 0.0, BadDate("discount time"));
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
    let t = dc.year_fraction(a, b, None, None);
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

fn solve_root(
    (mut lo, mut hi): (f64, f64),
    (min_lo, max_hi, tol): (f64, f64, f64),
    msg: &'static str,
    mut f: impl FnMut(f64) -> Res<f64>,
) -> Res<f64> {
    let (mut fl, mut fh) = (f(lo)?, f(hi)?);
    while fl > 0.0 && lo > min_lo {
        lo = (lo * 0.1).max(min_lo);
        fl = f(lo)?;
    }
    while fh < 0.0 && hi < max_hi {
        hi = (hi * 2.0).min(max_hi);
        fh = f(hi)?;
    }
    ensure!(
        fl.is_finite() && fh.is_finite() && fl <= 0.0 && fh >= 0.0,
        Unbr(msg)
    );
    if fl == 0.0 || fh == 0.0 {
        return Ok(if fl == 0.0 { lo } else { hi });
    }
    let mut err = None;
    let eval = |x| match f(x) {
        Ok(v) => v,
        Err(e) => {
            err = Some(e);
            f64::NAN
        }
    };
    let r = brent_solve(eval, lo, hi, tol, 250)
        .map_err(|e| err.clone().unwrap_or_else(|| Solv(e.to_string())))?;
    err.map_or(Ok(r), Err)
}

fn lift_root_1d<T: Real>(x_star: f64, f_x: T, f_xx: f64, f: impl FnOnce(T) -> Res<T>) -> Res<T> {
    let mut err = None;
    let eval = |x| match f(x) {
        Ok(v) => v,
        Err(e) => {
            err = Some(e);
            T::from_f64(f64::NAN)
        }
    };
    let r = try_ift_lift_1d(x_star, eval, f_x, f_xx)
        .map_err(|e| err.clone().unwrap_or_else(|| Solv(e.to_string())))?;
    err.map_or(Ok(r), Err)
}

#[derive(Clone, Copy)]
struct ResCpn {
    t_s: f64,
    t_eff: f64,
    t_e: f64,
    t_p: f64,
    alpha: f64,
    scale: f64,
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

#[inline]
fn interval_prot_aod_db<T: Real>(
    (p0, p1): (T, T),
    (q0, dq0): (T, T),
    (q1, dq1): (T, T),
    (hh, dhh): (T, T),
    (a, b, ts): (f64, f64, f64),
) -> [T; 4] {
    let fh = if (p0.val() - p1.val()).abs() <= 0.5 * p1.val() {
        ((p0 - p1) / p1).ln_1p()
    } else {
        p0.ln() - p1.ln()
    };
    let (x, dx, du, tau0) = (fh + hh, dhh, b - a, a - ts);
    if x.val().abs() < 1e-4 {
        let (x2, x3) = (x * x, x * x * x);
        let (x4, x5) = (x2 * x2, x2 * x3);
        let p1t = T::one() - x * 0.5 + x2 / 6.0 - x3 / 24.0 + x4 / 120.0 - x5 / 720.0;
        let dp1 = (T::from_f64(-0.5) + x / 3.0 - x2 / 8.0 + x3 / 30.0 - x4 / 144.0) * dx;
        let p2t = T::from_f64(0.5) - x / 3.0 + x2 / 8.0 - x3 / 30.0 + x4 / 144.0 - x5 / 840.0;
        let dp2 = (T::from_f64(-1.0 / 3.0) + x * 0.25 - x2 * 0.1 + x3 / 36.0 - x4 / 168.0) * dx;
        let (base, db) = (hh * p0 * q0, p0 * (dhh * q0 + hh * dq0));
        let (c, dc) = (p1t * tau0 + p2t * du, dp1 * tau0 + dp2 * du);
        [
            base * p1t,
            db * p1t + base * dp1,
            base * c,
            db * c + base * dc,
        ]
    } else {
        let (r, dr) = (hh / x, (dhh * x - hh * dx) / (x * x));
        let (p0q0, p1q1, dp0q0, dp1q1) = (p0 * q0, p1 * q1, p0 * dq0, p1 * dq1);
        let (dpq, ddpq) = (p0q0 - p1q1, dp0q0 - dp1q1);
        let (qx, dqx) = (dpq / x, (ddpq * x - dpq * dx) / (x * x));
        let (inn, dinn) = (
            (qx - p1q1) * du + dpq * tau0,
            (dqx - dp1q1) * du + ddpq * tau0,
        );
        [r * dpq, dr * dpq + r * ddpq, r * inn, dr * inn + r * dinn]
    }
}

fn integrate_curve<T: Real, D: YieldTermStructure<T> + ?Sized>(
    cpns: &[ResCpn],
    (settles_aod, at_def): (bool, bool),
    t_reb: f64,
    ctx: &Ctx<'_, T, D>,
    crv: &Crv<T>,
    beta: T,
) -> Res<UnitLegs<T>> {
    let tc0 = yf(ctx.dc, crv.reference_date, ctx.as_of)?;
    let mut knots = Vec::with_capacity(ctx.disc.integration_knots().len() + crv.pillar_times.len());
    for &(sl, off) in &[
        (ctx.disc.integration_knots(), ctx.t0),
        (crv.pillar_times.as_slice(), tc0),
    ] {
        for &k in sl {
            if k.is_finite() && k > off {
                knots.push(k - off);
            }
        }
    }
    knots.sort_by(f64::total_cmp);
    merge_knots(&mut knots);
    let surv_db = |dt: f64| -> [T; 2] {
        if dt <= 0.0 {
            return [T::one(), T::zero()];
        }
        let h = crv.integrated_hazard(tc0, tc0 + dt);
        let q = (-(beta * h)).exp();
        [q, -h * q]
    };
    let mut out = [T::zero(); 7];
    for c in cpns {
        let (p_pay, qp) = (ctx.rel_df(c.t_p)?, surv_db(c.t_p));
        out[2] += p_pay * qp[0] * c.alpha;
        out[3] += p_pay * qp[1] * c.alpha;
        if c.reb > 0.0 {
            out[6] += ctx.rel_df(t_reb)? * surv_db(t_reb)[0] * c.reb;
        }
        if c.t_eff >= c.t_e {
            continue;
        }
        if !at_def {
            let (q0, q1) = (surv_db(c.t_eff), surv_db(c.t_e));
            for k in 0..2 {
                let dp = q0[k] - q1[k];
                out[k] += p_pay * dp;
                if settles_aod {
                    out[4 + k] += p_pay * dp * c.alpha;
                }
            }
            continue;
        }
        let mut a = c.t_eff;
        for b in knots
            .iter()
            .copied()
            .filter(|&x| x > c.t_eff && x < c.t_e)
            .chain([c.t_e])
        {
            if b - a <= 8.0 * f64::EPSILON * b.max(1.0) {
                continue;
            }
            let (p0, p1) = (ctx.rel_df(a)?, ctx.rel_df(b)?);
            let ([q0, dq0], [q1, dq1]) = (surv_db(a), surv_db(b));
            let dhh = crv.hazard_rate(tc0 + 0.5 * (a + b)) * (b - a);
            let r = interval_prot_aod_db(
                (p0, p1),
                (q0, dq0),
                (q1, dq1),
                (beta * dhh, dhh),
                (a, b, c.t_s),
            );
            for k in 0..2 {
                out[k] += r[k];
                if settles_aod {
                    out[4 + k] += r[k + 2] * c.scale;
                }
            }
            a = b;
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
            let ok = notional.all_lanes_finite()
                && notional.val() > 0.0
                && running_coupon.all_lanes_finite()
                && running_coupon.val() >= 0.0
                && !coupons.is_empty()
                && !constituents.is_empty();
            ensure!(ok, Inv("invalid index CDS terms"));
            for (i, c) in coupons.iter().enumerate() {
                let c_ok = c.accrual_end > c.accrual_start
                    && c.payment_date > c.accrual_start
                    && c.accrual_fraction.is_finite()
                    && c.accrual_fraction > 0.0;
                ensure!(c_ok, BadDate("invalid coupon"));
                let ord = i == 0
                    || (c.accrual_start >= coupons[i - 1].accrual_end
                        && c.payment_date >= coupons[i - 1].payment_date);
                ensure!(ord, BadDate("coupons not ordered"));
            }
            for c in &constituents {
                c.validate()?;
            }
            Ok(Self {
                side,
                notional,
                running_coupon,
                protection_start,
                coupons,
                constituents,
                settles_accrual,
                pays_at_default_time,
            })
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

    fn resolve_coupons(&self, as_of: Date, floor: Date, dc: &DayCounter) -> Res<Vec<ResCpn>> {
        let p_floor = self.protection_start.max(floor);
        let mut out = Vec::with_capacity(self.coupons.len());
        for c in &self.coupons {
            if c.payment_date <= floor || c.accrual_end <= floor {
                continue;
            }
            let t_s = if c.accrual_start >= as_of {
                yf(dc, as_of, c.accrual_start)?
            } else {
                -yf(dc, c.accrual_start, as_of)?
            };
            let (t_e, t_p) = (
                yf(dc, as_of, c.accrual_end)?,
                yf(dc, as_of, c.payment_date)?,
            );
            let t_eff = yf(dc, as_of, c.accrual_start.max(p_floor))?;
            let scale = c.accrual_fraction / (t_e - t_s).max(1e-12);
            let reb = if floor > c.accrual_start {
                scale * (yf(dc, as_of, floor)? - t_s).max(0.0)
            } else {
                0.0
            };
            out.push(ResCpn {
                t_s,
                t_eff,
                t_e,
                t_p,
                alpha: c.accrual_fraction,
                scale,
                reb,
            });
        }
        Ok(out)
    }

    fn finalize(&self, prot: T, sched: T, aod: T, surv: f64) -> Res<DatedIndexCdsValuation<T>> {
        let (ann, prot_npv) = (sched + aod, self.notional * prot);
        let (sch_npv, aod_npv) = (
            self.notional * self.running_coupon * sched,
            self.notional * self.running_coupon * aod,
        );
        let prem_npv = sch_npv + aod_npv;
        let net = prot_npv - prem_npv;
        let npv = if self.side == ProtectionSide::Buyer {
            net
        } else {
            -net
        };
        let fair_spread = (ann.val() > 0.0).then(|| prot / ann);
        ensure!(
            all_fin(&[npv, prot_npv, sch_npv, aod_npv, ann])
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
            let ok =
                index_recovery.all_lanes_finite() && (0.0..1.0).contains(&index_recovery.val());
            ensure!(ok, Inv("index_recovery"));
            check_crv(index_curve, as_of)?;
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let surv = self.surviving_notional_factor();
            if surv == 0.0 {
                return self.finalize(T::zero(), T::zero(), T::zero(), 0.0);
            }
            let cpns = self.resolve_coupons(as_of, as_of, curve_clock)?;
            let fl = (self.settles_accrual, self.pays_at_default_time);
            let l = integrate_curve(&cpns, fl, 0.0, &ctx, index_curve, T::one())?;
            let lgd = T::one() - index_recovery;
            self.finalize(l[0] * lgd * surv, l[2] * surv, l[4] * surv, surv)
        })
    }

    fn eval_intrinsic_db<D: YieldTermStructure<T> + ?Sized>(
        &self,
        ctx: &Ctx<'_, T, D>,
        floor: Date,
        curves: &[Crv<T>],
        beta: T,
    ) -> Res<(UnitLegs<T>, f64)> {
        ensure!(curves.len() == self.constituents.len(), Inv("curve count"));
        ensure!(floor >= ctx.as_of, BadDate("floor < as_of"));
        for crv in curves {
            check_crv(crv, ctx.as_of)?;
        }
        let surv = self.surviving_notional_factor();
        let mut tot = [T::zero(); 7];
        if surv == 0.0 {
            return Ok((tot, 0.0));
        }
        let (t_reb, cpns) = (
            yf(ctx.dc, ctx.as_of, floor)?,
            self.resolve_coupons(ctx.as_of, floor, ctx.dc)?,
        );
        let fl = (self.settles_accrual, self.pays_at_default_time);
        for (c, crv) in self.constituents.iter().zip(curves) {
            if !c.settled_default {
                let l = integrate_curve(&cpns, fl, t_reb, ctx, crv, beta)?;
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
        let (l, _) = self.eval_intrinsic_db(ctx, ctx.as_of, curves, beta)?;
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
                    self.notional * (l[0] - self.running_coupon * ann) - tb,
                    self.notional * (l[1] - self.running_coupon * dann),
                )
            }
            IndexBasisTarget::MarketSpread(s) => {
                (l[0] / ann - s, (l[1] * ann - l[0] * dann) / (ann * ann))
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
            let ctx = Ctx::new(as_of, discount, curve_clock)?;
            let (l, surv) = self.eval_intrinsic_db(&ctx, as_of, constituent_curves, T::one())?;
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
            let dv = ValDisc(discount, PhantomData);
            let (cf, vf, tf, xf) = (
                self.map_scalar::<f64>(),
                map_curves::<T, f64>(constituent_curves),
                target.map(),
                Ctx::new(as_of, &dv, curve_clock)?,
            );
            let b_star = solve_root((1e-8, 2.0), (1e-15, 1e4, 1e-15), "basis", |b| {
                Ok(cf.basis_res_db(&xf, &vf, tf, b)?.0)
            })?;
            let (x2, v2) = (
                Ctx::new(as_of, &dv, curve_clock)?,
                map_curves::<T, Dual2<1>>(constituent_curves),
            );
            let f_xx = self
                .map_scalar::<Dual2<1>>()
                .basis_res_db(&x2, &v2, target.map(), Dual2::<1>::variable(b_star, 0))?
                .0
                .d2[0][0];
            let (_, f_x) =
                self.basis_res_db(&ctx, constituent_curves, target, T::from_f64(b_star))?;
            let beta = lift_root_1d(b_star, f_x, f_xx, |b_t| {
                Ok(self.basis_res_db(&ctx, constituent_curves, target, b_t)?.0)
            })?;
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
) -> Res<(T, T, f64)> {
    use IndexCdsOptionVolModel as VM;
    ensure!(vol.all_lanes_finite() && vol.val() >= 0.0, Inv("vol"));
    let (sqrt_t, sgn) = (
        t_exp.max(0.0).sqrt(),
        if is_payer { T::one() } else { -T::one() },
    );
    let (std, diff) = (vol * sqrt_t, fwd - strike);
    if std.val() == 0.0 {
        let is_blk = model == VM::BlackLognormal;
        let atm = t_exp > 0.0
            && diff.val() == 0.0
            && (!is_blk || (fwd.val() > 0.0 && strike.val() > 0.0));
        let atm_v = rpv01 * if is_blk { fwd } else { T::one() } * (sqrt_t * INV_SQRT_2PI);
        let npv = if (sgn * diff).val() > 0.0 {
            rpv01 * sgn * diff
        } else if atm && vol.val() == 0.0 && !diff.has_nonzero_derivative_lanes() {
            vol * atm_v
        } else {
            T::zero()
        };
        return Ok((npv, if atm { atm_v } else { T::zero() }, 0.0));
    }
    match model {
        VM::BlackLognormal => {
            ensure!(fwd.val() > 0.0 && strike.val() > 0.0, Inv("Black F,K<=0"));
            let d1 = ((fwd / strike).ln() + std * std * 0.5) / std;
            let d2 = d1 - std;
            let npv = rpv01 * sgn * (fwd * (sgn * d1).norm_cdf() - strike * (sgn * d2).norm_cdf());
            let vega = rpv01 * fwd * (d1.norm_pdf() * sqrt_t);
            Ok((npv, vega, vega.val() * d1.val() * d2.val() / vol.val()))
        }
        VM::BachelierNormal => {
            let (d, pdf) = (diff / std, (diff / std).norm_pdf());
            let npv = rpv01 * (sgn * diff * (sgn * d).norm_cdf() + std * pdf);
            let vega = rpv01 * (pdf * sqrt_t);
            Ok((npv, vega, vega.val() * d.val() * d.val() / vol.val()))
        }
    }
}

impl<T: Real> DatedIndexCdsOption<T> {
    pub fn new(
        option_type: IndexCdsOptionType,
        expiry_date: Date,
        strike_spread: T,
        underlying: DatedIndexCds<T>,
        include_fep: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(strike_spread.all_lanes_finite(), Inv("strike"));
            ensure!(
                underlying.maturity_date() > expiry_date,
                BadDate("expiry>=mat")
            );
            Ok(Self {
                option_type,
                expiry_date,
                strike_spread,
                underlying,
                include_fep,
                realized_fep_unit: T::zero(),
            })
        })
    }

    pub fn with_realized_fep(mut self, realized_fep_unit: T) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let ok = realized_fep_unit.all_lanes_finite() && realized_fep_unit.val() >= 0.0;
            ensure!(ok, Inv("realized_fep_unit"));
            self.realized_fep_unit = realized_fep_unit;
            Ok(self)
        })
    }

    fn fwd_parts<D: YieldTermStructure<T> + ?Sized>(
        &self,
        ctx: &Ctx<'_, T, D>,
        curves: &[Crv<T>],
    ) -> Res<(f64, T, T, T, T, T)> {
        ensure!(self.expiry_date >= ctx.as_of, BadDate("option expired"));
        let t_e = yf(ctx.dc, ctx.as_of, self.expiry_date)?;
        let p_te = ctx.rel_df(t_e)?;
        let (l, _) = self
            .underlying
            .eval_intrinsic_db(ctx, self.expiry_date, curves, T::one())?;
        let u_rpv01 = l[2] + l[4] - l[6];
        ensure!(u_rpv01.all_lanes_finite() && u_rpv01.val() > 0.0, ZeroAnn);
        let u_fep = if self.include_fep {
            let mut loss = self.realized_fep_unit;
            for (c, crv) in self.underlying.constituents.iter().zip(curves) {
                if !c.settled_default && t_e > 0.0 {
                    let tc = yf(ctx.dc, crv.reference_date, ctx.as_of)?;
                    let q = (-crv.integrated_hazard(tc, tc + t_e)).exp();
                    loss += (T::one() - c.recovery_rate) * (T::one() - q) * c.weight;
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
            let (npv, vega, _) = eval_spread_opt(
                vol_model,
                is_payer,
                (fwd_fep, self.strike_spread, rpv01, volatility),
                t_e,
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
            let (t_e, _, u_rpv01, _, _, fwd_fep) = self.fwd_parts(&ctx, constituent_curves)?;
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
            let intr = a0 * if is_payer { f0 - k0 } else { k0 - f0 }.max(0.0);
            ensure!(tgt0 > intr, Arb("target <= intrinsic"));
            if vol_model == IndexCdsOptionVolModel::BlackLognormal {
                ensure!(f0 > 0.0 && k0 > 0.0, Inv("Black F,K<=0"));
                ensure!(
                    tgt0 < a0 * if is_payer { f0 } else { k0 },
                    Arb("exceeds Black bound")
                );
            }
            let hi0 = if vol_model == IndexCdsOptionVolModel::BlackLognormal {
                0.5
            } else {
                ((tgt0 - intr) / (a0 * t_e.sqrt()) * 4.0).max(1e-3)
            };
            let sig = solve_root((1e-12, hi0), (1e-15, 100.0, 1e-14), "implied vol", |s| {
                Ok(eval_spread_opt(vol_model, is_payer, (f0, k0, a0, s), t_e)?.0 - tgt0)
            })?;
            let k_t = self.strike_spread;
            let (_, vega, volga) = eval_spread_opt(
                vol_model,
                is_payer,
                (fwd_fep, k_t, rpv01, T::from_f64(sig)),
                t_e,
            )?;
            let sig_ad = lift_root_1d(sig, vega, volga, |s_t| {
                Ok(
                    eval_spread_opt(vol_model, is_payer, (fwd_fep, k_t, rpv01, s_t), t_e)?.0
                        - target_npv,
                )
            })?;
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
) -> Res<Vec<f64>> {
    let mut out = Vec::new();
    match trade {
        CreditIndexTrade::IndexCds(cds) => {
            let s = if cds.side == ProtectionSide::Buyer {
                1.0
            } else {
                -1.0
            };
            let cpns = cds.resolve_coupons(ctx.as_of, ctx.as_of, ctx.dc)?;
            let c0 = cpns.iter().find(|c| c.t_eff == 0.0 && c.t_e > 0.0);
            let fl = (cds.settles_accrual, cds.pays_at_default_time);
            for (c, crv) in cds.constituents.iter().zip(curves) {
                if c.settled_default {
                    out.push(0.0);
                    continue;
                }
                let l = integrate_curve(&cpns, fl, 0.0, ctx, crv, 1.0)?;
                let lgd = 1.0 - c.recovery_rate;
                let npv =
                    s * cds.notional * c.weight * (l[0] * lgd - cds.running_coupon * (l[2] + l[4]));
                let post_npv = match c0 {
                    None => 0.0,
                    Some(c0) => {
                        let (df_def, aod_u) = if cds.pays_at_default_time {
                            (
                                1.0,
                                if cds.settles_accrual {
                                    c0.scale * (-c0.t_s).max(0.0)
                                } else {
                                    0.0
                                },
                            )
                        } else {
                            (
                                ctx.rel_df(c0.t_p)?,
                                if cds.settles_accrual { c0.alpha } else { 0.0 },
                            )
                        };
                        s * cds.notional * c.weight * df_def * (lgd - cds.running_coupon * aod_u)
                    }
                };
                out.push(post_npv - npv);
            }
        }
        CreditIndexTrade::IndexCdsOption {
            option: o,
            volatility: v,
            vol_model: m,
        } => {
            let pre = o.price(ctx.as_of, ctx.disc, curves, v, m, ctx.dc)?.npv;
            let p_te = ctx.rel_df(yf(ctx.dc, ctx.as_of, o.expiry_date)?)?;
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
                let loss = c.weight * (1.0 - c.recovery_rate);
                let post = if n_surv == 1 {
                    if o.include_fep && o.option_type == IndexCdsOptionType::Payer {
                        o.underlying.notional * p_te * (o.realized_fep_unit + loss)
                    } else {
                        0.0
                    }
                } else {
                    let mut p = o.clone();
                    p.underlying.constituents[i].settled_default = true;
                    if p.include_fep {
                        p.realized_fep_unit += loss;
                    }
                    p.price(ctx.as_of, ctx.disc, curves, v, m, ctx.dc)?.npv
                };
                out.push(post - pre);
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
    let adj = TapeScope::gradient_from(out);
    let cs01s = vl
        .iter()
        .map(|vs| vs.iter().map(|&v| 1e-4 * adj.gradient(v)).collect())
        .collect();
    let npv = out.val;
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
    Ok((npv, cs01s))
}

/// Decompose credit index swap or option CS01 and Jump-to-Default (`JTD`) exposures down to
/// constituent single-name hazard pillars with exact CS01 sum conservation.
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
    let jtds = compute_jtds(trade, &ctx, constituent_curves)?;

    let (trade_npv, total_index_cs01, pillars, cs01s, dws) = if let Some((idx_c, idx_r)) =
        market_index_curve.filter(|_| method != M::ExactConstituentAd)
    {
        check_crv(idx_c, as_of)?;
        ensure!(
            idx_r.is_finite() && (0.0..1.0).contains(&idx_r),
            Inv("index_recovery")
        );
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
        let (idx_cs01, t_mat) = (&idx_v[0], yf(curve_clock, as_of, und.maturity_date())?);
        let mut raw_w = Vec::with_capacity(m);
        for (c, crv) in und.constituents.iter().zip(constituent_curves) {
            let w = if c.settled_default {
                0.0
            } else {
                let tc = yf(curve_clock, crv.reference_date, as_of)?;
                let q = (-crv.integrated_hazard(tc, tc + t_mat)).exp();
                match method {
                    M::NotionalWeighted => c.weight,
                    M::LossWeighted => c.weight * (1.0 - c.recovery_rate) * (1.0 - q),
                    M::DeltaWeighted => c.weight * t_mat * q,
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
                if tot.abs() > 1e-18 {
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
    for (i, c) in und.constituents.iter().enumerate() {
        constituents.push(ConstituentCreditSensitivity {
            name: c.name.clone(),
            weight: c.weight,
            decomposition_weight: dws[i],
            settled_default: c.settled_default,
            pillar_times: pillars[i].clone(),
            total_cs01: cs01s[i].iter().sum(),
            pillar_cs01: cs01s[i].clone(),
            jump_to_default: jtds[i],
        });
    }
    let decomposed_cs01_sum: f64 = constituents.iter().map(|c| c.total_cs01).sum();
    let total_jump_to_default: f64 = constituents.iter().map(|c| c.jump_to_default).sum();
    Ok(CreditIndexSensitivityDecomposition {
        trade_npv,
        total_index_cs01,
        decomposed_cs01_sum,
        cs01_conservation_error: (decomposed_cs01_sum - total_index_cs01).abs(),
        total_jump_to_default,
        constituents,
    })
}
