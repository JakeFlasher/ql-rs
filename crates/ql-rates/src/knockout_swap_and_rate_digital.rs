//! Bermudan Knock-Out Interest Rate Swaps (`OREData::KnockOutSwap` under 1F LGM backward Gaussian
//! convolution with exact boundary-split quadrature) and European Rate Digital Options
//! (`QuantExt::RateDigitalCallSpreadEngine` for cash/asset-or-nothing Ibor optionlet and
//! cash/physical-annuity swaption digitals under shifted-lognormal and Bachelier smiles).
//!
//! Generic over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`) with `TapeScope::rollback_on_err`.

use crate::quadrature::gauss_legendre;
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_instruments::SwapType;
use ql_math::{brent_solve, solve_tridiagonal};
use ql_models::{CrossAssetError, IrLgm1fParametrization};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder, TimeError,
};
use ql_vol::{bachelier_price, black76_with_difference};
use std::ops::{Add, Div, Mul, Sub};
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by [`DatedKnockOutSwap`], [`DatedRateDigitalOption`], and
/// [`RateDigitalCallSpreadEngine`].
#[derive(Debug, Error)]
pub enum KnockOutAndDigitalError {
    #[error("invalid swap, barrier, digital option, or smile terms: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid schedule, observation, expiry, payment, or curve dates: {0}")]
    InvalidDates(&'static str),
    #[error("non-finite or out-of-domain numerical value: {0}")]
    Numerical(&'static str),
    #[error("failed to locate knock-out barrier boundary: {0}")]
    BarrierSolveFailed(&'static str),
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Model(#[from] CrossAssetError),
    #[error(transparent)]
    Math(#[from] ql_math::MathError),
}

use KnockOutAndDigitalError::{
    BarrierSolveFailed as BarrierErr, InvalidDates as BadDate, InvalidTerms as BadTerm,
    Numerical as Num,
};
use RateDigitalKind as DK;
use RateDigitalSmile as Sm;
use RateDigitalSmileModel as SM;
use RateDigitalSwaptionSettlement as SS;
type Res<T> = Result<T, KnockOutAndDigitalError>;

macro_rules! ensure {
    ($c:expr, $e:expr) => {
        let ok: bool = $c;
        if !ok {
            return Err($e);
        }
    };
}

fn pos_f64(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
fn fin_pos<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}
fn fin_nonneg<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}
fn d1<T: Real>(x: T) -> Dual<1> {
    Dual::from_value(x.val())
}
fn time_from(origin: Date, target: Date, clock: &DayCounter) -> Res<f64> {
    let t = clock.year_fraction(origin, target, None, None);
    ensure!(t.is_finite(), BadDate("non-finite year fraction"));
    Ok(t)
}
fn build_fwd_sched(
    start: Date,
    end: Date,
    period: Period,
    cal: Arc<BitsetCalendar>,
    conv: BusinessDayConvention,
) -> Res<Schedule> {
    Ok(ScheduleBuilder::new(start, end, period, cal)
        .convention(conv)
        .termination_convention(conv)
        .rule(DateGenerationRule::Forward)
        .try_build()?)
}
fn checked_rel_df<T: Real, C: YieldTermStructure<T> + ?Sized>(
    c: &C,
    df0: T,
    target: Date,
    clk: &DayCounter,
    lbl: &'static str,
) -> Res<T> {
    let t = time_from(c.reference_date(), target, clk)?;
    ensure!(t >= 0.0, BadDate(lbl));
    let df = if t == 0.0 {
        T::one()
    } else {
        c.discount_factor(t)
    };
    let rel = df / df0;
    ensure!(fin_pos(df) && fin_pos(rel), Num(lbl));
    Ok(rel)
}
fn resolve_asof_dfs<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    as_of: Date,
    d: &D,
    f: &F,
    clk: &DayCounter,
) -> Res<(T, T)> {
    ensure!(
        as_of >= d.reference_date() && as_of >= f.reference_date(),
        BadDate("as_of precedes curve")
    );
    Ok((
        checked_rel_df(d, T::one(), as_of, clk, "as_of df")?,
        checked_rel_df(f, T::one(), as_of, clk, "as_of df")?,
    ))
}

// --- Part 1: DatedKnockOutSwap (1F LGM Backward Gaussian Convolution) ---

/// Knock-out barrier direction for [`KnockOutSwapBarrierSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnockOutDirection {
    UpAndOut,
    DownAndOut,
}

/// Rate observable tested against the barrier on a knock-out observation date.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KnockOutSwapObservable {
    RemainingSwapRate,
    IborFixing {
        fixing_start: Date,
        fixing_end: Date,
        index_accrual_fraction: f64,
    },
}

/// Single Bermudan knock-out observation specification for [`DatedKnockOutSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnockOutSwapBarrierSpec<T: Real = f64> {
    pub observation_date: Date,
    pub barrier: T,
    pub direction: KnockOutDirection,
    pub observable: KnockOutSwapObservable,
    pub rebate: Option<T>,
}

/// Fixed-leg coupon of a [`DatedKnockOutSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnockOutSwapFixedCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub fixed_rate: T,
    pub accrual_fraction: f64,
}

/// Floating Ibor-leg coupon of a [`DatedKnockOutSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnockOutSwapFloatCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub fixing_date: Date,
    pub fixing_start: Date,
    pub fixing_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub accrual_fraction: f64,
    pub index_accrual_fraction: f64,
    pub gearing: T,
    pub spread: T,
    pub historical_fixing: Option<T>,
}

/// Spatial and quadrature grid configuration for [`DatedKnockOutSwap`] LGM backward convolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnockOutSwapGridConfig {
    pub sx: f64,
    pub nx: usize,
    pub sy: f64,
    pub gl_order: usize,
}

impl Default for KnockOutSwapGridConfig {
    fn default() -> Self {
        Self {
            sx: 7.5,
            nx: 12,
            sy: 7.0,
            gl_order: 24,
        }
    }
}

impl KnockOutSwapGridConfig {
    fn validate(&self) -> Res<()> {
        ensure!(
            pos_f64(self.sx) && self.nx >= 2 && pos_f64(self.sy) && self.gl_order >= 8,
            BadTerm("invalid KnockOutSwapGridConfig")
        );
        Ok(())
    }
    fn mx(&self) -> usize {
        ((self.sx * self.nx as f64) + 0.5).floor().max(2.0) as usize
    }
}

/// Valuation output returned by [`DatedKnockOutSwap::price_lgm1f`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnockOutSwapValuation<T: Real = f64> {
    pub npv: T,
    pub vanilla_swap_npv: T,
    pub knockout_option_value: T,
    pub survival_probability: T,
}

#[derive(Clone, Copy)]
struct KoFixCf<T: Real>(Date, T, T, T, T);
impl<T: Real> KoFixCf<T> {
    fn freeze_d1(&self) -> KoFixCf<Dual<1>> {
        KoFixCf(self.0, d1(self.1), d1(self.2), d1(self.3), d1(self.4))
    }
    fn annuity(&self, zeta_t: T, z: T) -> T {
        self.3 * self.2 * (-self.1 * z - self.1 * self.1 * zeta_t * 0.5).exp()
    }
    fn annuity_jet(&self, zeta_t: T, z: StrikeJet<T>) -> StrikeJet<T> {
        StrikeJet::c(self.3 * self.2)
            * (StrikeJet::c(-self.1) * z - StrikeJet::c(self.1 * self.1 * zeta_t * 0.5)).exp()
    }
    fn pv(&self, zeta_t: T, z: T) -> T {
        self.annuity(zeta_t, z) * self.4
    }
}

#[derive(Clone, Copy)]
enum KoFltRate<T: Real> {
    Known(T),
    Unfixed(f64, T, T, T, T, f64, T, T),
}

#[derive(Clone, Copy)]
struct KoFltCf<T: Real>(Date, T, T, T, KoFltRate<T>);
impl<T: Real> KoFltCf<T> {
    fn freeze_d1(&self) -> KoFltCf<Dual<1>> {
        let rate = match self.4 {
            KoFltRate::Known(r) => KoFltRate::Known(d1(r)),
            KoFltRate::Unfixed(tf, zf, hs, he, fr, it, g, sp) => {
                KoFltRate::Unfixed(tf, d1(zf), d1(hs), d1(he), d1(fr), it, d1(g), d1(sp))
            }
        };
        KoFltCf(self.0, d1(self.1), d1(self.2), d1(self.3), rate)
    }
    #[inline]
    fn pv(&self, t: f64, zeta_t: T, z: T) -> T {
        let red = self.2 * (-self.1 * z - self.1 * self.1 * zeta_t * 0.5).exp();
        let r = match self.4 {
            KoFltRate::Known(r) => r,
            KoFltRate::Unfixed(tf, zf, hs, he, fr, it, g, sp) => {
                let dh = he - hs;
                let ratio = if tf < t && zeta_t.val() > 0.0 {
                    let beta = zf / zeta_t;
                    let bridge_var = zf * (T::one() - beta);
                    fr * (dh * beta * z
                        + (he * he - hs * hs) * zf * 0.5
                        + dh * dh * bridge_var * 0.5)
                        .exp()
                } else {
                    let dz = if tf > t { zf - zeta_t } else { T::zero() };
                    fr * (dh * (he - self.1) * dz).exp()
                        * (dh * z + (he * he - hs * hs) * zeta_t * 0.5).exp()
                };
                g * ((ratio - T::one()) / it) + sp
            }
        };
        self.3 * r * red
    }
    #[inline]
    fn pv_jet(&self, t: f64, zeta_t: T, z: StrikeJet<T>) -> StrikeJet<T> {
        let red = StrikeJet::c(self.2)
            * (StrikeJet::c(-self.1) * z - StrikeJet::c(self.1 * self.1 * zeta_t * 0.5)).exp();
        let r = match self.4 {
            KoFltRate::Known(r) => StrikeJet::c(r),
            KoFltRate::Unfixed(tf, zf, hs, he, fr, it, g, sp) => {
                let dh = he - hs;
                let ratio = if tf < t && zeta_t.val() > 0.0 {
                    let beta = zf / zeta_t;
                    let bridge_var = zf * (T::one() - beta);
                    StrikeJet::c(fr)
                        * (StrikeJet::c(dh * beta) * z
                            + StrikeJet::c(
                                (he * he - hs * hs) * zf * 0.5 + dh * dh * bridge_var * 0.5,
                            ))
                        .exp()
                } else {
                    let dz = if tf > t { zf - zeta_t } else { T::zero() };
                    StrikeJet::c(fr * (dh * (he - self.1) * dz).exp())
                        * (StrikeJet::c(dh) * z + StrikeJet::c((he * he - hs * hs) * zeta_t * 0.5))
                            .exp()
                };
                StrikeJet::c(g) * ((ratio - StrikeJet::cf(1.0)) / StrikeJet::cf(it))
                    + StrikeJet::c(sp)
            }
        };
        StrikeJet::c(self.3) * r * red
    }
}

#[derive(Clone)]
enum KoResolvedObs<T: Real> {
    Swap(Vec<usize>, Vec<usize>),
    Ibor(T, T, T, f64),
}

#[derive(Clone)]
struct KoBar<T: Real>(
    Date,
    f64,
    T,
    T,
    T,
    KnockOutDirection,
    KoResolvedObs<T>,
    Option<T>,
);
impl<T: Real> KoBar<T> {
    fn eval_obs(&self, fix: &[KoFixCf<T>], flt: &[KoFltCf<T>], z: T) -> T {
        match &self.6 {
            KoResolvedObs::Swap(fi, fli) => {
                let ann = fi
                    .iter()
                    .fold(T::zero(), |a, &i| a + fix[i].annuity(self.3, z));
                let fv = fli
                    .iter()
                    .fold(T::zero(), |a, &i| a + flt[i].pv(self.1, self.3, z));
                fv / ann
            }
            KoResolvedObs::Ibor(hs, he, fr, it) => {
                let r = *fr * ((*he - *hs) * z + (*he * *he - *hs * *hs) * self.3 * 0.5).exp();
                (r - T::one()) / *it
            }
        }
    }
    fn eval_obs_jet(&self, fix: &[KoFixCf<T>], flt: &[KoFltCf<T>], z0: T) -> (T, T) {
        let z = StrikeJet::var(z0);
        match &self.6 {
            KoResolvedObs::Swap(fi, fli) => {
                let zero = StrikeJet::cf(0.0);
                let ann = fi
                    .iter()
                    .fold(zero, |a, &i| a + fix[i].annuity_jet(self.3, z));
                let fv = fli
                    .iter()
                    .fold(zero, |a, &i| a + flt[i].pv_jet(self.1, self.3, z));
                let r = fv / ann;
                (r.0, r.1)
            }
            KoResolvedObs::Ibor(hs, he, fr, it) => {
                let dh = *he - *hs;
                let ratio = StrikeJet::c(*fr)
                    * (StrikeJet::c(dh) * z + StrikeJet::c((*he * *he - *hs * *hs) * self.3 * 0.5))
                        .exp();
                let r = (ratio - StrikeJet::cf(1.0)) / StrikeJet::cf(*it);
                (r.0, r.1)
            }
        }
    }
    fn freeze_d1(&self) -> KoBar<Dual<1>> {
        let obs = match &self.6 {
            KoResolvedObs::Swap(fi, fli) => KoResolvedObs::Swap(fi.clone(), fli.clone()),
            KoResolvedObs::Ibor(hs, he, fr, it) => {
                KoResolvedObs::Ibor(d1(*hs), d1(*he), d1(*fr), *it)
            }
        };
        KoBar(
            self.0,
            self.1,
            d1(self.2),
            d1(self.3),
            d1(self.4),
            self.5,
            obs,
            self.7.map(d1),
        )
    }
}

fn integrate_gauss_interval<T: Real, const N: usize>(
    gl_x: &[f64],
    gl_w: &[f64],
    a: T,
    b: T,
    mut f: impl FnMut(T) -> [T; N],
) -> [T; N] {
    if b.val() <= a.val() + 1e-15 {
        return [T::zero(); N];
    }
    let inv_s2pi = (2.0 * std::f64::consts::PI).sqrt().recip();
    let mut panel = |lo: T, hi: T| {
        let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let mut sum = [T::zero(); N];
        for (&xi, &wi) in gl_x.iter().zip(gl_w) {
            let y = mid + half * xi;
            let density = (-y * y * 0.5).exp() * inv_s2pi;
            let values = f(y);
            for i in 0..N {
                sum[i] += values[i] * density * wi;
            }
        }
        sum.map(|v| v * half)
    };
    if a.val() < 0.0 && b.val() > 0.0 {
        let left = panel(a, T::zero());
        let right = panel(T::zero(), b);
        std::array::from_fn(|i| left[i] + right[i])
    } else {
        panel(a, b)
    }
}

fn cubic_spline_m<T: Real>(vals: &[T]) -> Vec<T> {
    let n = vals.len();
    let mut m = vec![T::zero(); n];
    if n <= 2 {
        return m;
    }
    let inner = n - 2;
    let lo = vec![T::one(); inner.saturating_sub(1)];
    let di = vec![T::from_f64(4.0); inner];
    let rhs: Vec<T> = (0..inner)
        .map(|j| (vals[j + 2] - vals[j + 1] * 2.0 + vals[j]) * 6.0)
        .collect();
    let mut scratch = vec![T::zero(); inner];
    solve_tridiagonal(&lo, &di, &lo, &rhs, &mut m[1..n - 1], &mut scratch);
    m
}

#[inline]
fn interp_cubic_z<T: Real>(curves: [(&[T], &[T]); 2], z: T, dx: T, mx: usize) -> [T; 2] {
    let last = curves[0].0.len() - 1;
    let kp = z / dx + (mx as f64);
    let kv = kp.val();
    if kv <= 0.0 {
        return curves.map(|(v, _)| v[0]);
    }
    if kv >= last as f64 {
        return curves.map(|(v, _)| v[last]);
    }
    let kk = (kv.floor() as usize).min(last - 1);
    let b = kp - T::from_f64(kk as f64);
    let a = T::one() - b;
    let (ca, cb) = (a * a * a - a, b * b * b - b);
    curves.map(|(v, m)| a * v[kk] + b * v[kk + 1] + (ca * m[kk] + cb * m[kk + 1]) * (1.0 / 6.0))
}

type OptInterval<T> = Option<(T, T)>;

fn split_barrier_intervals<T: Real>(
    dir: KnockOutDirection,
    y_cut: T,
    sy: f64,
    increasing: bool,
) -> (OptInterval<T>, OptInterval<T>) {
    let (sy_t, yv) = (T::from_f64(sy), y_cut.val());
    let left = (yv > -sy).then(|| (-sy_t, if yv >= sy { sy_t } else { y_cut }));
    let right = (yv < sy).then(|| (if yv <= -sy { -sy_t } else { y_cut }, sy_t));
    if (dir == KnockOutDirection::UpAndOut) == increasing {
        (left, right)
    } else {
        (right, left)
    }
}

fn filter_from(dates: &[Date], obs: Date) -> Vec<usize> {
    dates
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d >= obs)
        .map(|(i, _)| i)
        .collect()
}

fn partition_by_obs(dates: &[Date], obs: &[Date]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let (mut pre, mut buckets) = (Vec::new(), vec![Vec::new(); obs.len()]);
    for (i, &d) in dates.iter().enumerate() {
        match obs.partition_point(|&od| d >= od) {
            0 => pre.push(i),
            k => buckets[k - 1].push(i),
        }
    }
    (pre, buckets)
}

enum BarrierCut<T: Real> {
    AlwaysSurvives,
    AlwaysKnocksOut,
    Interior(T, bool),
}

fn solve_barrier_cut<T: Real>(
    b: &KoBar<T>,
    res_fix: &[KoFixCf<T>],
    res_flt: &[KoFltCf<T>],
    fix_d1: &[KoFixCf<Dual<1>>],
    flt_d1: &[KoFltCf<Dual<1>>],
    sigma_k: f64,
) -> Res<BarrierCut<T>> {
    let (z_lo, z_hi) = (-14.0 * sigma_k, 14.0 * sigma_k);
    let b_d1 = b.freeze_d1();
    let r_lo = b_d1.eval_obs(fix_d1, flt_d1, Dual::from_value(z_lo)).val;
    let r_hi = b_d1.eval_obs(fix_d1, flt_d1, Dual::from_value(z_hi)).val;
    ensure!(
        r_lo.is_finite() && r_hi.is_finite(),
        BarrierErr("non-finite observable bounds")
    );
    let bv = b.4.val();
    let up = b.5 == KnockOutDirection::UpAndOut;
    let (r_min, r_max) = (r_lo.min(r_hi), r_lo.max(r_hi));
    if (r_max - r_min) <= 8.0 * f64::EPSILON * (1.0 + r_max.abs()) {
        let r_mid = 0.5 * (r_lo + r_hi);
        let tol = 8.0 * f64::EPSILON * (1.0 + bv.abs());
        let ko = if up {
            r_mid >= bv - tol
        } else {
            r_mid <= bv + tol
        };
        return Ok(if ko {
            BarrierCut::AlwaysKnocksOut
        } else {
            BarrierCut::AlwaysSurvives
        });
    }
    if bv >= r_max {
        return Ok(if up {
            BarrierCut::AlwaysSurvives
        } else {
            BarrierCut::AlwaysKnocksOut
        });
    }
    if bv <= r_min {
        return Ok(if up {
            BarrierCut::AlwaysKnocksOut
        } else {
            BarrierCut::AlwaysSurvives
        });
    }
    let mut z0 = brent_solve(
        |z| b_d1.eval_obs(fix_d1, flt_d1, Dual::from_value(z)).val - bv,
        z_lo,
        z_hi,
        4.0 * f64::EPSILON,
        128,
    )?;
    let mut dr_dz = 0.0;
    for iter in 0..4 {
        let d = b_d1.eval_obs(fix_d1, flt_d1, Dual::variable(z0, 0));
        dr_dz = d.d[0];
        ensure!(
            dr_dz.is_finite() && dr_dz.abs() > 1e-18,
            BarrierErr("flat dR/dz")
        );
        let resid = d.val - bv;
        if iter == 3 || resid.abs() <= 4.0 * f64::EPSILON * (1.0 + bv.abs()) {
            break;
        }
        let cand = z0 - resid / dr_dz;
        if cand >= z_lo && cand <= z_hi && cand.is_finite() {
            z0 = cand;
        } else {
            break;
        }
    }
    let (r_t, dr_dz_t, f_zz) = if T::needs_second_order() {
        let (r_t, dr_dz_t) = b.eval_obs_jet(res_fix, res_flt, T::from_f64(z0));
        let f_zz = b_d1.eval_obs_jet(fix_d1, flt_d1, Dual::variable(z0, 0)).1.d[0];
        (r_t, dr_dz_t, f_zz)
    } else {
        (
            b.eval_obs(res_fix, res_flt, T::from_f64(z0)),
            T::from_f64(dr_dz),
            0.0,
        )
    };
    let z_star = ql_ad::try_ift_lift_1d(z0, |_| r_t - b.4, dr_dz_t, f_zz).map_err(|e| match e {
        ql_ad::AdError::SingularJacobian => BarrierErr("flat dR/dz"),
        ql_ad::AdError::NonFiniteJacobian => Num("non-finite barrier boundary"),
    })?;
    ensure!(
        z_star.all_lanes_finite(),
        Num("non-finite barrier boundary")
    );
    Ok(BarrierCut::Interior(z_star, dr_dz > 0.0))
}

/// Dated Bermudan Knock-Out Interest Rate Swap valued under 1F LGM backward Gaussian convolution.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedKnockOutSwap<T: Real = f64> {
    pub swap_type: SwapType,
    pub fixed_coupons: Vec<KnockOutSwapFixedCoupon<T>>,
    pub float_coupons: Vec<KnockOutSwapFloatCoupon<T>>,
    pub barriers: Vec<KnockOutSwapBarrierSpec<T>>,
}

fn validate_ko_swap<T: Real>(
    fix: &[KnockOutSwapFixedCoupon<T>],
    flt: &[KnockOutSwapFloatCoupon<T>],
    bars: &[KnockOutSwapBarrierSpec<T>],
) -> Res<()> {
    ensure!(!fix.is_empty() && !flt.is_empty(), BadTerm("empty leg"));
    for c in fix {
        ensure!(
            c.accrual_start < c.accrual_end && c.payment_date > c.accrual_start,
            BadDate("fixed dates")
        );
        ensure!(
            pos_f64(c.accrual_fraction) && fin_pos(c.notional) && c.fixed_rate.all_lanes_finite(),
            BadTerm("fixed terms")
        );
    }
    for c in flt {
        ensure!(
            c.accrual_start < c.accrual_end
                && c.fixing_start < c.fixing_end
                && c.payment_date > c.accrual_start
                && c.fixing_date <= c.payment_date,
            BadDate("float dates")
        );
        ensure!(
            pos_f64(c.accrual_fraction)
                && pos_f64(c.index_accrual_fraction)
                && fin_pos(c.notional)
                && c.gearing.all_lanes_finite()
                && c.spread.all_lanes_finite()
                && c.historical_fixing.is_none_or(|h| h.all_lanes_finite()),
            BadTerm("float terms")
        );
    }
    ensure!(
        bars.windows(2)
            .all(|w| w[1].observation_date > w[0].observation_date),
        BadDate("barrier dates")
    );
    for b in bars {
        ensure!(
            b.barrier.all_lanes_finite() && b.rebate.is_none_or(|r| r.all_lanes_finite()),
            BadTerm("barrier/rebate")
        );
        if let KnockOutSwapObservable::IborFixing {
            fixing_start: s,
            fixing_end: e,
            index_accrual_fraction: tau,
        } = b.observable
        {
            ensure!(s < e, BadDate("barrier Ibor dates"));
            ensure!(pos_f64(tau), BadTerm("barrier Ibor accrual"));
        }
    }
    Ok(())
}

impl<T: Real> DatedKnockOutSwap<T> {
    pub fn new(
        swap_type: SwapType,
        fixed_coupons: Vec<KnockOutSwapFixedCoupon<T>>,
        float_coupons: Vec<KnockOutSwapFloatCoupon<T>>,
        barriers: Vec<KnockOutSwapBarrierSpec<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            validate_ko_swap(&fixed_coupons, &float_coupons, &barriers)?;
            Ok(Self {
                swap_type,
                fixed_coupons,
                float_coupons,
                barriers,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vanilla(
        swap_type: SwapType,
        notional: T,
        swap_start: Date,
        swap_maturity: Date,
        fixed_rate: T,
        fixed_period: Period,
        float_period: Period,
        fixed_dc: &DayCounter,
        float_dc: &DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        float_spread: T,
        fixing_days: i32,
        barriers: Vec<KnockOutSwapBarrierSpec<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                swap_start < swap_maturity && fixing_days >= 0,
                BadDate("invalid KO swap dates")
            );
            let cal = Arc::new(calendar.clone());
            let f_sched = build_fwd_sched(
                swap_start,
                swap_maturity,
                fixed_period,
                Arc::clone(&cal),
                convention,
            )?;
            let fl_sched =
                build_fwd_sched(swap_start, swap_maturity, float_period, cal, convention)?;
            let fixed_coupons = f_sched
                .dates()
                .windows(2)
                .map(|w| KnockOutSwapFixedCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date: w[1],
                    notional,
                    fixed_rate,
                    accrual_fraction: fixed_dc.year_fraction(w[0], w[1], None, None),
                })
                .collect();
            let mut float_coupons = Vec::with_capacity(fl_sched.dates().len().saturating_sub(1));
            for w in fl_sched.dates().windows(2) {
                let fixing_date = if fixing_days == 0 {
                    w[0]
                } else {
                    calendar.try_advance(
                        w[0],
                        Period::Days(-fixing_days),
                        BusinessDayConvention::Preceding,
                        false,
                    )?
                };
                let tau = float_dc.year_fraction(w[0], w[1], None, None);
                float_coupons.push(KnockOutSwapFloatCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    fixing_date,
                    fixing_start: w[0],
                    fixing_end: w[1],
                    payment_date: w[1],
                    notional,
                    accrual_fraction: tau,
                    index_accrual_fraction: tau,
                    gearing: T::one(),
                    spread: float_spread,
                    historical_fixing: None,
                });
            }
            Self::new(swap_type, fixed_coupons, float_coupons, barriers)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_lgm1f<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        lgm: &IrLgm1fParametrization<T>,
        discount_curve: &D,
        forward_curve: &F,
        clock: &DayCounter,
        config: &KnockOutSwapGridConfig,
    ) -> Res<KnockOutSwapValuation<T>> {
        TapeScope::rollback_on_err(|| {
            price_ko_lgm1f(
                self,
                as_of,
                lgm,
                discount_curve,
                forward_curve,
                clock,
                config,
            )
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn price_ko_lgm1f<T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
    swap: &DatedKnockOutSwap<T>,
    as_of: Date,
    lgm: &IrLgm1fParametrization<T>,
    discount_curve: &D,
    forward_curve: &F,
    clock: &DayCounter,
    config: &KnockOutSwapGridConfig,
) -> Res<KnockOutSwapValuation<T>> {
    config.validate()?;
    validate_ko_swap(&swap.fixed_coupons, &swap.float_coupons, &swap.barriers)?;
    let (df_d0, df_f0) = resolve_asof_dfs(as_of, discount_curve, forward_curve, clock)?;
    let df_d = |d: Date| checked_rel_df(discount_curve, df_d0, d, clock, "discount df");
    let df_f = |d: Date| checked_rel_df(forward_curve, df_f0, d, clock, "forward df");
    let t_rel = |d: Date| time_from(as_of, d, clock);
    let (fix_s, flt_s) = match swap.swap_type {
        SwapType::Payer => (-T::one(), T::one()),
        SwapType::Receiver => (T::one(), -T::one()),
    };

    let mut res_fix = Vec::with_capacity(swap.fixed_coupons.len());
    for c in &swap.fixed_coupons {
        if c.payment_date > as_of {
            res_fix.push(KoFixCf(
                c.accrual_start,
                lgm.h(t_rel(c.payment_date)?.max(0.0)),
                df_d(c.payment_date)?,
                c.notional * c.accrual_fraction,
                c.fixed_rate,
            ));
        }
    }
    let mut res_flt = Vec::with_capacity(swap.float_coupons.len());
    for c in &swap.float_coupons {
        if c.payment_date <= as_of {
            continue;
        }
        let (t_pay, t_fix) = (t_rel(c.payment_date)?.max(0.0), t_rel(c.fixing_date)?);
        let rate = if let Some(h) = c.historical_fixing {
            KoFltRate::Known(c.gearing * h + c.spread)
        } else if t_fix <= 0.0 {
            let ps = if c.fixing_start <= as_of {
                T::one()
            } else {
                df_f(c.fixing_start)?
            };
            KoFltRate::Known(
                c.gearing * ((ps / df_f(c.fixing_end)? - T::one()) / c.index_accrual_fraction)
                    + c.spread,
            )
        } else {
            KoFltRate::Unfixed(
                t_fix,
                lgm.zeta(t_fix),
                lgm.h(t_rel(c.fixing_start)?.max(0.0)),
                lgm.h(t_rel(c.fixing_end)?.max(0.0)),
                df_f(c.fixing_start)? / df_f(c.fixing_end)?,
                c.index_accrual_fraction,
                c.gearing,
                c.spread,
            )
        };
        res_flt.push(KoFltCf(
            c.accrual_start,
            lgm.h(t_pay),
            df_d(c.payment_date)?,
            c.notional * c.accrual_fraction,
            rate,
        ));
    }

    let vanilla_npv = res_fix
        .iter()
        .fold(T::zero(), |a, c| a + fix_s * c.pv(T::zero(), T::zero()))
        + res_flt.iter().fold(T::zero(), |a, c| {
            a + flt_s * c.pv(0.0, T::zero(), T::zero())
        });

    let fix_dates: Vec<Date> = res_fix.iter().map(|c| c.0).collect();
    let flt_dates: Vec<Date> = res_flt.iter().map(|c| c.0).collect();
    let mut active = Vec::new();
    for b in &swap.barriers {
        if b.observation_date < as_of {
            continue;
        }
        let t_obs = t_rel(b.observation_date)?.max(0.0);
        let obs = match b.observable {
            KnockOutSwapObservable::RemainingSwapRate => {
                let (fi, fli) = (
                    filter_from(&fix_dates, b.observation_date),
                    filter_from(&flt_dates, b.observation_date),
                );
                ensure!(
                    !fi.is_empty() && !fli.is_empty(),
                    BadTerm("no remaining coupons")
                );
                KoResolvedObs::Swap(fi, fli)
            }
            KnockOutSwapObservable::IborFixing {
                fixing_start: s,
                fixing_end: e,
                index_accrual_fraction: tau,
            } => {
                ensure!(s >= as_of && e > s, BadDate("barrier Ibor window"));
                KoResolvedObs::Ibor(
                    lgm.h(t_rel(s)?.max(0.0)),
                    lgm.h(t_rel(e)?.max(0.0)),
                    df_f(s)? / df_f(e)?,
                    tau,
                )
            }
        };
        let rebate_pv0 = b
            .rebate
            .map(|r| df_d(b.observation_date).map(|d| r * d))
            .transpose()?;
        active.push(KoBar(
            b.observation_date,
            t_obs,
            lgm.h(t_obs),
            lgm.zeta(t_obs),
            b.barrier,
            b.direction,
            obs,
            rebate_pv0,
        ));
    }
    ensure!(
        vanilla_npv.all_lanes_finite(),
        Num("non-finite vanilla swap valuation")
    );
    if active.is_empty() {
        return Ok(KnockOutSwapValuation {
            npv: vanilla_npv,
            vanilla_swap_npv: vanilla_npv,
            knockout_option_value: T::zero(),
            survival_probability: T::one(),
        });
    }

    let obs_dates: Vec<Date> = active.iter().map(|b| b.0).collect();
    let (pre_fix, bucket_fix) = partition_by_obs(&fix_dates, &obs_dates);
    let (pre_flt, bucket_flt) = partition_by_obs(&flt_dates, &obs_dates);
    let fix_d1: Vec<KoFixCf<Dual<1>>> = res_fix.iter().map(KoFixCf::freeze_d1).collect();
    let flt_d1: Vec<KoFltCf<Dual<1>>> = res_flt.iter().map(KoFltCf::freeze_d1).collect();
    let mx = config.mx();
    let n_grid = mx
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(BadTerm("grid size overflow"))?;
    ensure!(
        std::alloc::Layout::array::<T>(n_grid).is_ok()
            && std::alloc::Layout::array::<f64>(config.gl_order).is_ok(),
        BadTerm("grid size overflow")
    );
    let gl = gauss_legendre(config.gl_order);
    let (gl_x, gl_w) = (gl.nodes(), gl.weights());
    let state_grid = |t: f64| -> Vec<T> {
        if t <= 0.0 {
            return vec![T::zero()];
        }
        let dx = lgm.sqrt_zeta(t) / (config.nx as f64);
        (0..n_grid)
            .map(|j| dx * ((j as isize - mx as isize) as f64))
            .collect()
    };

    let (mut u_alive, mut u_surv): (Vec<T>, Vec<T>) = (Vec::new(), Vec::new());
    for k in (0..active.len()).rev() {
        let b = &active[k];
        let (t_k, h_k, zeta_k) = (b.1, b.2, b.3);
        let (t_prev, zeta_prev) = if k == 0 {
            (0.0, T::zero())
        } else {
            (active[k - 1].1, active[k - 1].3)
        };
        let z_k = state_grid(t_k);
        if u_alive.is_empty() {
            (u_alive, u_surv) = (vec![T::zero(); z_k.len()], vec![T::one(); z_k.len()]);
        }
        for (j, &zj) in z_k.iter().enumerate() {
            for &fi in &bucket_fix[k] {
                u_alive[j] += fix_s * res_fix[fi].pv(zeta_k, zj);
            }
            for &fli in &bucket_flt[k] {
                u_alive[j] += flt_s * res_flt[fli].pv(t_k, zeta_k, zj);
            }
        }
        let (dzeta, drift_k) = (zeta_k - zeta_prev, -h_k * h_k * zeta_k * 0.5);
        if t_k <= 1e-14 || zeta_k.val() <= 1e-28 || dzeta.val() <= 1e-28 {
            let is_ko = |z: T| {
                let r = b.eval_obs(&res_fix, &res_flt, z).val();
                if b.5 == KnockOutDirection::UpAndOut {
                    r >= b.4.val()
                } else {
                    r <= b.4.val()
                }
            };
            if t_prev <= 1e-14 || zeta_k.val() <= 1e-28 {
                let c = z_k.len() / 2;
                let (v0, s0) = if is_ko(T::zero()) {
                    (b.7.unwrap_or_else(T::zero), T::zero())
                } else {
                    (u_alive[c], u_surv[c])
                };
                let n = if t_prev <= 1e-14 { 1 } else { n_grid };
                (u_alive, u_surv) = (vec![v0; n], vec![s0; n]);
            } else {
                for (j, &zj) in z_k.iter().enumerate() {
                    if is_ko(zj) {
                        u_alive[j] =
                            b.7.map_or_else(T::zero, |rb| rb * (-h_k * zj + drift_k).exp());
                        u_surv[j] = T::zero();
                    }
                }
            }
            continue;
        }
        let sigma_k = zeta_k.sqrt();
        let cut = solve_barrier_cut(b, &res_fix, &res_flt, &fix_d1, &flt_d1, sigma_k.val())?;
        let (z_prev, std_step, dx_k) = (
            state_grid(t_prev),
            dzeta.sqrt(),
            sigma_k / (config.nx as f64),
        );
        let (m_alive, m_surv, sy_t) = (
            cubic_spline_m(&u_alive),
            cubic_spline_m(&u_surv),
            T::from_f64(config.sy),
        );
        let (mut na, mut ns) = (vec![T::zero(); z_prev.len()], vec![T::zero(); z_prev.len()]);
        for (j, &zj) in z_prev.iter().enumerate() {
            let (s_iv, ko_iv) = match cut {
                BarrierCut::AlwaysSurvives => (Some((-sy_t, sy_t)), None),
                BarrierCut::AlwaysKnocksOut => (None, Some((-sy_t, sy_t))),
                BarrierCut::Interior(z_s, increasing) => {
                    split_barrier_intervals(b.5, (z_s - zj) / std_step, config.sy, increasing)
                }
            };
            if let Some((a, b_hi)) = s_iv {
                // Both continuation functions share the quadrature nodes and spline weights.
                [na[j], ns[j]] = integrate_gauss_interval(gl_x, gl_w, a, b_hi, |y| {
                    interp_cubic_z(
                        [(&u_alive, &m_alive), (&u_surv, &m_surv)],
                        zj + std_step * y,
                        dx_k,
                        mx,
                    )
                });
            }
            if let (Some(reb), Some((ak, bk))) = (b.7, ko_iv) {
                let [rebate] = integrate_gauss_interval(gl_x, gl_w, ak, bk, |y| {
                    [reb * (-h_k * (zj + std_step * y) + drift_k).exp()]
                });
                na[j] += rebate;
            }
        }
        (u_alive, u_surv) = (na, ns);
    }

    let pre_pv = pre_fix.iter().fold(T::zero(), |a, &i| {
        a + fix_s * res_fix[i].pv(T::zero(), T::zero())
    }) + pre_flt.iter().fold(T::zero(), |a, &i| {
        a + flt_s * res_flt[i].pv(0.0, T::zero(), T::zero())
    });
    let npv = u_alive[0] + pre_pv;
    let survival_probability = u_surv[0].max_val(T::zero()).min_val(T::one());
    ensure!(
        npv.all_lanes_finite() && survival_probability.all_lanes_finite(),
        Num("non-finite KO valuation")
    );
    Ok(KnockOutSwapValuation {
        npv,
        vanilla_swap_npv: vanilla_npv,
        knockout_option_value: npv - vanilla_npv,
        survival_probability,
    })
}

// --- Part 2: DatedRateDigitalOption & RateDigitalCallSpreadEngine ---

/// Payoff type for [`DatedRateDigitalOption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateDigitalKind {
    CashOrNothingCall,
    CashOrNothingPut,
    AssetOrNothingCall,
    AssetOrNothingPut,
}

impl RateDigitalKind {
    #[inline]
    pub fn is_call(self) -> bool {
        matches!(self, Self::CashOrNothingCall | Self::AssetOrNothingCall)
    }
    #[inline]
    pub fn is_asset_or_nothing(self) -> bool {
        matches!(self, Self::AssetOrNothingCall | Self::AssetOrNothingPut)
    }
}

/// Settlement / annuity numeraire convention for European swaption digitals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateDigitalSwaptionSettlement {
    CashLumpSum,
    CashIrrAnnuity,
    PhysicalAnnuity,
}

/// Underlying interest rate definition for [`DatedRateDigitalOption`].
#[derive(Clone, Debug, PartialEq)]
pub enum RateDigitalUnderlying<T: Real = f64> {
    IborOptionlet {
        fixing_date: Date,
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        index_accrual_fraction: f64,
        historical_fixing: Option<T>,
    },
    Swaption {
        expiry_date: Date,
        payment_date: Date,
        fixed_payment_dates: Vec<Date>,
        fixed_accrual_fractions: Vec<f64>,
        float_periods: Vec<(Date, Date, Date, f64, f64)>,
        settlement: RateDigitalSwaptionSettlement,
    },
}

/// Dated European interest-rate digital option (Ibor optionlet or European swaption digital).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedRateDigitalOption<T: Real = f64> {
    pub kind: RateDigitalKind,
    pub strike: T,
    pub payoff_amount: T,
    pub is_long: bool,
    pub underlying: RateDigitalUnderlying<T>,
}

impl<T: Real> DatedRateDigitalOption<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn ibor_digital(
        kind: RateDigitalKind,
        strike: T,
        payoff_amount: T,
        is_long: bool,
        fixing_date: Date,
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        index_accrual_fraction: f64,
        historical_fixing: Option<T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                accrual_start < accrual_end && fixing_date <= payment_date,
                BadDate("Ibor digital dates")
            );
            let ok = strike.all_lanes_finite()
                && fin_pos(payoff_amount)
                && index_accrual_fraction.is_finite()
                && index_accrual_fraction > 0.0
                && historical_fixing.is_none_or(|h| h.all_lanes_finite());
            ensure!(ok, BadTerm("Ibor digital terms"));
            Ok(Self {
                kind,
                strike,
                payoff_amount,
                is_long,
                underlying: RateDigitalUnderlying::IborOptionlet {
                    fixing_date,
                    accrual_start,
                    accrual_end,
                    payment_date,
                    index_accrual_fraction,
                    historical_fixing,
                },
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swaption_digital(
        kind: RateDigitalKind,
        strike: T,
        payoff_amount: T,
        is_long: bool,
        expiry_date: Date,
        payment_date: Date,
        swap_start: Date,
        swap_maturity: Date,
        fixed_period: Period,
        float_period: Period,
        fixed_dc: &DayCounter,
        float_dc: &DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        settlement: RateDigitalSwaptionSettlement,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                expiry_date <= swap_start
                    && swap_start < swap_maturity
                    && payment_date >= expiry_date,
                BadDate("swaption dates")
            );
            ensure!(
                strike.all_lanes_finite() && fin_pos(payoff_amount),
                BadTerm("swaption terms")
            );
            let cal = Arc::new(calendar.clone());
            let f_sched = build_fwd_sched(
                swap_start,
                swap_maturity,
                fixed_period,
                Arc::clone(&cal),
                convention,
            )?;
            let fl_sched =
                build_fwd_sched(swap_start, swap_maturity, float_period, cal, convention)?;
            let (mut fixed_payment_dates, mut fixed_accrual_fractions, mut float_periods) =
                (Vec::new(), Vec::new(), Vec::new());
            for w in f_sched.dates().windows(2) {
                let tau = fixed_dc.year_fraction(w[0], w[1], None, None);
                ensure!(tau.is_finite() && tau > 0.0, BadDate("fixed accrual"));
                fixed_payment_dates.push(w[1]);
                fixed_accrual_fractions.push(tau);
            }
            for w in fl_sched.dates().windows(2) {
                let tau = float_dc.year_fraction(w[0], w[1], None, None);
                ensure!(tau.is_finite() && tau > 0.0, BadDate("float accrual"));
                float_periods.push((w[0], w[1], w[1], tau, tau));
            }
            ensure!(
                !fixed_payment_dates.is_empty() && !float_periods.is_empty(),
                BadDate("empty swaption schedule")
            );
            Ok(Self {
                kind,
                strike,
                payoff_amount,
                is_long,
                underlying: RateDigitalUnderlying::Swaption {
                    expiry_date,
                    payment_date,
                    fixed_payment_dates,
                    fixed_accrual_fractions,
                    float_periods,
                    settlement,
                },
            })
        })
    }
}

/// Option volatility model convention for [`RateDigitalCallSpreadEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateDigitalSmileModel<T: Real = f64> {
    ShiftedLognormal { shift: T },
    Normal,
}

/// Parametric volatility smile $\sigma(K)$ with exact AD-differentiable strike slope
/// $\frac{\partial\sigma}{\partial K}(K)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateDigitalSmile<T: Real = f64> {
    Flat {
        vol: T,
    },
    LinearSkew {
        atm_vol: T,
        anchor_strike: T,
        skew: T,
    },
    QuadraticSmile {
        atm_vol: T,
        anchor_strike: T,
        skew: T,
        convexity: T,
    },
    ShiftedSabr {
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
    },
    NormalSabr {
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
    },
}

/// Valuation output returned by [`RateDigitalCallSpreadEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RateDigitalValuation<T: Real = f64> {
    pub npv: T,
    pub flat_vol_npv: T,
    pub skew_adjustment_npv: T,
    pub forward_rate: T,
    pub implied_vol: T,
    pub vol_skew_dk: T,
    pub vanilla_vega: T,
    pub annuity_or_discount_factor: T,
}

// --- Strike-Jet Dual Arithmetic over <T: Real> for Exact AD-Safe SABR d(sigma)/dK ---

#[derive(Clone, Copy)]
struct StrikeJet<T: Real>(T, T);
macro_rules! impl_jet_op {
    ($tr:ident, $fn:ident, |$a:ident, $b:ident| ($v:expr, $dk:expr)) => {
        impl<T: Real> $tr for StrikeJet<T> {
            type Output = Self;
            fn $fn(self, $b: Self) -> Self {
                let $a = self;
                Self($v, $dk)
            }
        }
    };
}
impl_jet_op!(Add, add, |a, b| (a.0 + b.0, a.1 + b.1));
impl_jet_op!(Sub, sub, |a, b| (a.0 - b.0, a.1 - b.1));
impl_jet_op!(Mul, mul, |a, b| (a.0 * b.0, a.1 * b.0 + a.0 * b.1));
impl_jet_op!(Div, div, |a, b| (
    a.0 / b.0,
    (a.1 * b.0 - a.0 * b.1) / (b.0 * b.0)
));

impl<T: Real> StrikeJet<T> {
    fn c(v: T) -> Self {
        Self(v, T::zero())
    }
    fn cf(v: f64) -> Self {
        Self(T::from_f64(v), T::zero())
    }
    fn var(v: T) -> Self {
        Self(v, T::one())
    }
    fn exp(self) -> Self {
        let e = self.0.exp();
        Self(e, e * self.1)
    }
    fn sqrt(self) -> Self {
        let r = self.0.sqrt();
        Self(r, self.1 / (r * 2.0))
    }
    fn ln_1p(self) -> Self {
        Self(self.0.ln_1p(), self.1 / (T::one() + self.0))
    }
    fn pow_const(self, p: T) -> Self {
        let v = self.0.pow(p);
        Self(v, p * v / self.0 * self.1)
    }
}

fn horner_jet<T: Real>(c: &[T; 17], x: StrikeJet<T>) -> StrikeJet<T> {
    c[..16]
        .iter()
        .rev()
        .fold(StrikeJet::c(c[16]), |acc, &ci| acc * x + StrikeJet::c(ci))
}

fn jet_z_over_chi<T: Real>(z: StrikeJet<T>, rho: T) -> StrikeJet<T> {
    if z.0.val().abs() <= 0.05 {
        let (mut c, mut prev, mut curr) = ([T::one(); 17], T::one(), rho);
        c[1] = rho * 0.5;
        for (n, cn) in c.iter_mut().enumerate().skip(2) {
            let next = (rho * curr * (2 * n - 1) as f64 - prev * (n - 1) as f64) / (n as f64);
            *cn = next / ((n + 1) as f64);
            (prev, curr) = (curr, next);
        }
        StrikeJet::cf(1.0) / horner_jet(&c, z)
    } else {
        let num = z * (z - StrikeJet::c(rho * 2.0));
        let dm1 = num / ((num + StrikeJet::cf(1.0)).sqrt() + StrikeJet::cf(1.0));
        let chi = if z.0.val() >= rho.val() {
            ((dm1 + z) / StrikeJet::c(T::one() - rho)).ln_1p()
        } else {
            let neg = ((dm1 - z) / StrikeJet::c(T::one() + rho)).ln_1p();
            StrikeJet(-neg.0, -neg.1)
        };
        z / chi
    }
}

fn jet_inverse_cev_chord<T: Real>(f: StrikeJet<T>, k: StrikeJet<T>, beta: T) -> StrikeJet<T> {
    let h = (f - k) / k;
    if h.0.val().abs() <= 0.05 {
        let (mut c, mut binom) = ([T::one(); 17], T::one());
        for (n, cn) in c.iter_mut().enumerate().skip(1) {
            binom = binom * (-beta - (n - 1) as f64) / (n as f64);
            *cn = binom / ((n + 1) as f64);
        }
        k.pow_const(-beta) * horner_jet(&c, h)
    } else {
        let log_fk = h.ln_1p();
        let x = log_fk * StrikeJet::c(T::one() - beta);
        let exprel = if x.0.val().abs() <= 0.05 {
            (2..=17).rev().fold(StrikeJet::cf(1.0), |p, n| {
                StrikeJet::cf(1.0) + x * p * StrikeJet::cf(1.0 / (n as f64))
            })
        } else {
            StrikeJet(x.0.exp_m1(), x.0.exp() * x.1) / x
        };
        k.pow_const(T::one() - beta) * log_fk * exprel / (f - k)
    }
}

fn eval_shifted_sabr_jet<T: Real>(
    f_s: T,
    k_s: T,
    expiry: f64,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
) -> (T, T) {
    let (f, k, omb) = (StrikeJet::c(f_s), StrikeJet::var(k_s), T::one() - beta);
    let r_fk = f / k;
    let (x, m, omb2) = (
        StrikeJet(r_fk.0.ln(), r_fk.1 / r_fk.0),
        (f * k).pow_const(omb * 0.5),
        StrikeJet::c(omb * omb),
    );
    let x2 = x * x;
    let d_log = StrikeJet::cf(1.0)
        + omb2 * x2 * StrikeJet::cf(1.0 / 24.0)
        + omb2 * omb2 * x2 * x2 * StrikeJet::cf(1.0 / 1920.0);
    let zc = jet_z_over_chi(StrikeJet::c(nu / alpha) * m * x, rho);
    let c1 = omb2 * StrikeJet::c(alpha * alpha / 24.0) / (m * m)
        + StrikeJet::c(rho * beta * nu * alpha * 0.25) / m
        + StrikeJet::c((T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0);
    let vol =
        StrikeJet::c(alpha) / (m * d_log) * zc * (StrikeJet::cf(1.0) + c1 * StrikeJet::cf(expiry));
    (vol.0, vol.1)
}

fn eval_normal_sabr_jet<T: Real>(
    fwd: T,
    strike: T,
    expiry: f64,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
) -> (T, T) {
    let (f, k) = (StrikeJet::c(fwd), StrikeJet::var(strike));
    let n_bnd = beta.val() == 0.0
        && !beta.has_nonzero_derivative_lanes()
        && (fwd.val() <= 0.0 || strike.val() <= 0.0);
    let inv_c = if n_bnd {
        StrikeJet::cf(1.0)
    } else {
        jet_inverse_cev_chord(f, k, beta)
    };
    let zc = jet_z_over_chi(StrikeJet::c(nu / alpha) * (f - k) * inv_c, rho);
    let vov = StrikeJet::c((T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0);
    let corr = if n_bnd {
        vov
    } else {
        let mid = (f * k).pow_const((T::one() - beta) * 0.5);
        StrikeJet::c(-beta * (T::from_f64(2.0) - beta) * alpha * alpha / 24.0) / (mid * mid)
            + StrikeJet::c(rho * beta * nu * alpha * 0.25) / mid
            + vov
    };
    let vol =
        StrikeJet::c(alpha) / inv_c * zc * (StrikeJet::cf(1.0) + corr * StrikeJet::cf(expiry));
    (vol.0, vol.1)
}

/// Pricing engine for [`DatedRateDigitalOption`] combining exact flat-vol analytical pricing with
/// smile-slope skew replication ($\mp\mathrm{Vega}_{\mathrm{van}}(K)\frac{\partial\sigma}{\partial K}(K)$)
/// and explicit symmetric call-spread replication [`Self::price_via_call_spread`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RateDigitalCallSpreadEngine<T: Real = f64> {
    pub model: RateDigitalSmileModel<T>,
    pub smile: RateDigitalSmile<T>,
    pub default_call_spread_eps: f64,
}

fn build_digital_engine<T: Real>(
    model: SM<T>,
    smile: Sm<T>,
    eps: f64,
) -> Res<RateDigitalCallSpreadEngine<T>> {
    ensure!(pos_f64(eps), BadTerm("eps > 0"));
    if let SM::ShiftedLognormal { shift } = model {
        ensure!(fin_nonneg(shift), BadTerm("shift >= 0"));
    }
    let sabr = |a: T, b: T, r: T, n: T| {
        fin_pos(a)
            && fin_nonneg(b)
            && b.val() <= 1.0
            && r.all_lanes_finite()
            && r.val().abs() < 1.0
            && fin_nonneg(n)
    };
    let ok = match smile {
        Sm::Flat { vol } => fin_nonneg(vol),
        Sm::LinearSkew {
            atm_vol: v,
            anchor_strike: k,
            skew: s,
        } => fin_nonneg(v) && k.all_lanes_finite() && s.all_lanes_finite(),
        Sm::QuadraticSmile {
            atm_vol: v,
            anchor_strike: k,
            skew: s,
            convexity: c,
        } => fin_nonneg(v) && k.all_lanes_finite() && s.all_lanes_finite() && c.all_lanes_finite(),
        Sm::ShiftedSabr {
            alpha: a,
            beta: b,
            rho: r,
            nu: n,
        } => matches!(model, SM::ShiftedLognormal { .. }) && sabr(a, b, r, n),
        Sm::NormalSabr {
            alpha: a,
            beta: b,
            rho: r,
            nu: n,
        } => matches!(model, SM::Normal) && sabr(a, b, r, n),
    };
    ensure!(ok, BadTerm("invalid smile or model combination"));
    Ok(RateDigitalCallSpreadEngine {
        model,
        smile,
        default_call_spread_eps: eps,
    })
}

fn displaced_rates<T: Real>(f: T, k: T, shift: T) -> Res<(T, T)> {
    let (fs, ks) = (f + shift, k + shift);
    ensure!(fin_pos(fs) && fin_pos(ks), BadTerm("invalid displaced F,K"));
    Ok((fs, ks))
}

fn eval_smile_vol_and_skew<T: Real>(
    model: SM<T>,
    smile: Sm<T>,
    fwd: T,
    k: T,
    exp: f64,
) -> Res<(T, T)> {
    ensure!(
        exp.is_finite() && exp >= 0.0 && fwd.all_lanes_finite() && k.all_lanes_finite(),
        BadTerm("invalid smile inputs")
    );
    let (vol, dk) = match smile {
        Sm::Flat { vol } => (vol, T::zero()),
        Sm::LinearSkew {
            atm_vol: v,
            anchor_strike: k0,
            skew: s,
        } => (v + s * (k - k0), s),
        Sm::QuadraticSmile {
            atm_vol: v,
            anchor_strike: k0,
            skew: s,
            convexity: c,
        } => {
            let d = k - k0;
            (v + s * d + c * d * d * 0.5, s + c * d)
        }
        Sm::ShiftedSabr {
            alpha: a,
            beta: b,
            rho: r,
            nu: n,
        } => {
            let SM::ShiftedLognormal { shift } = model else {
                return Err(BadTerm("ShiftedSabr requires ShiftedLognormal"));
            };
            let (fs, ks) = displaced_rates(fwd, k, shift)?;
            eval_shifted_sabr_jet(fs, ks, exp, a, b, r, n)
        }
        Sm::NormalSabr {
            alpha: a,
            beta: b,
            rho: r,
            nu: n,
        } => {
            ensure!(
                b.val() == 0.0 || (fwd.val() > 0.0 && k.val() > 0.0),
                BadTerm("NormalSabr F,K>0")
            );
            eval_normal_sabr_jet(fwd, k, exp, a, b, r, n)
        }
    };
    ensure!(
        fin_nonneg(vol) && dk.all_lanes_finite(),
        Num("invalid smile vol")
    );
    Ok((vol, dk))
}

impl<T: Real> RateDigitalCallSpreadEngine<T> {
    pub fn new(model: SM<T>, smile: Sm<T>, default_call_spread_eps: f64) -> Res<Self> {
        TapeScope::rollback_on_err(|| build_digital_engine(model, smile, default_call_spread_eps))
    }

    /// Evaluate $(\sigma(K), \frac{\partial\sigma}{\partial K}(K))$ at strike `k`.
    pub fn smile_vol_and_skew(&self, forward: T, k: T, expiry: f64) -> Res<(T, T)> {
        TapeScope::rollback_on_err(|| {
            eval_smile_vol_and_skew(self.model, self.smile, forward, k, expiry)
        })
    }

    fn resolve_underlying<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        opt: &DatedRateDigitalOption<T>,
        as_of: Date,
        d_c: &D,
        f_c: &F,
        clk: &DayCounter,
    ) -> Res<(T, f64, T, bool)> {
        let (df_d0, df_f0) = resolve_asof_dfs(as_of, d_c, f_c, clk)?;
        let df_d = |d| checked_rel_df(d_c, df_d0, d, clk, "discount df");
        let df_f = |d| checked_rel_df(f_c, df_f0, d, clk, "forward df");
        match &opt.underlying {
            RateDigitalUnderlying::IborOptionlet {
                fixing_date: fd,
                accrual_start: s,
                accrual_end: e,
                payment_date: pd,
                index_accrual_fraction: tau,
                historical_fixing: hist,
            } => {
                if *pd <= as_of {
                    return Ok((T::zero(), 0.0, T::zero(), true));
                }
                let fwd = match hist {
                    Some(h) => *h,
                    None => {
                        (if *s <= as_of { T::one() } else { df_f(*s)? } / df_f(*e)? - T::one())
                            / *tau
                    }
                };
                ensure!(fwd.all_lanes_finite(), Num("forward Ibor rate"));
                Ok((fwd, time_from(as_of, *fd, clk)?.max(0.0), df_d(*pd)?, false))
            }
            RateDigitalUnderlying::Swaption {
                expiry_date: ed,
                payment_date: pd,
                fixed_payment_dates: f_pds,
                fixed_accrual_fractions: f_taus,
                float_periods: flts,
                settlement,
            } => {
                if *pd <= as_of {
                    return Ok((T::zero(), 0.0, T::zero(), true));
                }
                let mut phys = T::zero();
                for (&p, &tau) in f_pds.iter().zip(f_taus) {
                    phys += df_d(p)? * tau;
                }
                let mut flt = T::zero();
                for &(fs, fe, p, tau, itau) in flts {
                    let ps = if fs <= as_of { T::one() } else { df_f(fs)? };
                    flt += ((ps / df_f(fe)? - T::one()) / itau) * tau * df_d(p)?;
                }
                ensure!(fin_pos(phys) && flt.all_lanes_finite(), Num("swaption PV"));
                let fwd = flt / phys;
                let scale = match settlement {
                    SS::PhysicalAnnuity => phys,
                    SS::CashLumpSum => df_d(*pd)?,
                    SS::CashIrrAnnuity => {
                        let (mut irr, mut g) = (T::zero(), T::one());
                        for &tau in f_taus {
                            let step = T::one() + fwd * tau;
                            ensure!(fin_pos(step), Num("IRR annuity step"));
                            g *= step;
                            irr += T::from_f64(tau) / g;
                        }
                        df_d(*pd)? * irr
                    }
                };
                ensure!(
                    fwd.all_lanes_finite() && fin_pos(scale),
                    Num("swaption scale")
                );
                Ok((fwd, time_from(as_of, *ed, clk)?.max(0.0), scale, false))
            }
        }
    }

    fn flat_digital_and_vega(&self, kind: DK, f: T, k: T, vol: T, exp: f64) -> Res<(T, T)> {
        let (call, aon) = (kind.is_call(), kind.is_asset_or_nothing());
        if exp <= 0.0 || vol.val() <= 0.0 {
            if let SM::ShiftedLognormal { shift } = self.model {
                displaced_rates(f, k, shift)?;
            }
            let itm = if call {
                f.val() > k.val()
            } else {
                f.val() < k.val()
            };
            return Ok((
                if !itm {
                    T::zero()
                } else if aon {
                    f
                } else {
                    T::one()
                },
                T::zero(),
            ));
        }
        let (sq, std, sgn) = (
            exp.sqrt(),
            vol * exp.sqrt(),
            if call { T::one() } else { -T::one() },
        );
        match self.model {
            SM::ShiftedLognormal { shift } => {
                let (fs, ks) = displaced_rates(f, k, shift)?;
                let diff = f - k;
                let near = (diff.val() / ks.val()).abs() <= 1e-4;
                let log_fk = if near {
                    (diff / ks).ln_1p()
                } else {
                    (fs / ks).ln()
                };
                let d1 = log_fk / std + std * 0.5;
                let n2 = (sgn * (d1 - std)).norm_cdf();
                let value = if !aon {
                    n2
                } else if near && std.val() <= 1e-4 {
                    // Avoid subtracting two almost equal displaced asset values.
                    let vanilla =
                        black76_with_difference(fs, ks, diff, vol, T::from_f64(exp), call);
                    k * n2 + sgn * vanilla
                } else {
                    fs * (sgn * d1).norm_cdf() - shift * n2
                };
                Ok((value, fs * sq * d1.norm_pdf()))
            }
            SM::Normal => {
                let d = (f - k) / std;
                let (nd, pdf) = ((sgn * d).norm_cdf(), d.norm_pdf());
                Ok((
                    if aon { f * nd + sgn * std * pdf } else { nd },
                    T::from_f64(sq) * pdf,
                ))
            }
        }
    }

    fn undiscounted_vanilla(&self, f: T, k: T, vol: T, exp: f64, call: bool) -> Res<T> {
        let t = T::from_f64(exp);
        let p = match self.model {
            SM::ShiftedLognormal { shift } => {
                let (fs, ks) = displaced_rates(f, k, shift)?;
                black76_with_difference(fs, ks, f - k, vol, t, call)
            }
            SM::Normal => bachelier_price(f, k, vol, t, T::one(), call),
        };
        ensure!(p.all_lanes_finite(), Num("vanilla option price"));
        Ok(p)
    }

    #[allow(clippy::too_many_arguments)]
    fn price_fwd_core(
        &self,
        kind: DK,
        f: T,
        k: T,
        exp: f64,
        amt: T,
        scale: T,
        long: bool,
        eps: Option<f64>,
    ) -> Res<RateDigitalValuation<T>> {
        let ok = exp.is_finite()
            && exp >= 0.0
            && f.all_lanes_finite()
            && k.all_lanes_finite()
            && fin_pos(amt)
            && fin_nonneg(scale)
            && eps.is_none_or(|e| e.is_finite() && e > 0.0);
        ensure!(ok, BadTerm("invalid digital forward inputs"));
        let (vol, dk) = self.smile_vol_and_skew(f, k, exp)?;
        let (flat_u, vega) = self.flat_digital_and_vega(kind, f, k, vol, exp)?;
        let total_u = match eps {
            None => {
                let s = if kind.is_call() { -T::one() } else { T::one() };
                let kw = if kind.is_asset_or_nothing() {
                    k
                } else {
                    T::one()
                };
                flat_u + s * kw * vega * dk
            }
            Some(e) => {
                let (kl, kh, call) = (k - e, k + e, kind.is_call());
                // Rounding can move the two strikes by different amounts.
                let width = kh.val() - kl.val();
                ensure!(
                    kl.val() < k.val() && kh.val() > k.val() && width.is_finite(),
                    BadTerm("unrepresentable digital spread")
                );
                let (vl, vh) = (
                    self.smile_vol_and_skew(f, kl, exp)?.0,
                    self.smile_vol_and_skew(f, kh, exp)?.0,
                );
                let (pl, ph) = (
                    self.undiscounted_vanilla(f, kl, vl, exp, call)?,
                    self.undiscounted_vanilla(f, kh, vh, exp, call)?,
                );
                let con = (if call { pl - ph } else { ph - pl }) / width;
                if !kind.is_asset_or_nothing() {
                    con
                } else {
                    let v = self.undiscounted_vanilla(f, k, vol, exp, call)?;
                    if call { v + k * con } else { k * con - v }
                }
            }
        };
        let mult = (if long { T::one() } else { -T::one() }) * amt * scale;
        let (npv, flat_vol_npv) = (mult * total_u, mult * flat_u);
        ensure!(
            npv.all_lanes_finite() && flat_vol_npv.all_lanes_finite(),
            Num("digital valuation")
        );
        Ok(RateDigitalValuation {
            npv,
            flat_vol_npv,
            skew_adjustment_npv: npv - flat_vol_npv,
            forward_rate: f,
            implied_vol: vol,
            vol_skew_dk: dk,
            vanilla_vega: vega,
            annuity_or_discount_factor: scale,
        })
    }

    /// Price directly from forward rate using analytical flat-vol + smile-slope skew replication.
    #[allow(clippy::too_many_arguments)]
    pub fn price_from_forward(
        &self,
        kind: DK,
        f: T,
        k: T,
        exp: f64,
        amt: T,
        scale: T,
        long: bool,
    ) -> Res<RateDigitalValuation<T>> {
        TapeScope::rollback_on_err(|| self.price_fwd_core(kind, f, k, exp, amt, scale, long, None))
    }

    /// Price directly from forward rate via symmetric call/put-spread replication.
    #[allow(clippy::too_many_arguments)]
    pub fn price_via_call_spread_from_forward(
        &self,
        kind: DK,
        f: T,
        k: T,
        exp: f64,
        amt: T,
        scale: T,
        long: bool,
        eps: f64,
    ) -> Res<RateDigitalValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.price_fwd_core(kind, f, k, exp, amt, scale, long, Some(eps))
        })
    }

    fn price_opt<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        opt: &DatedRateDigitalOption<T>,
        as_of: Date,
        d_c: &D,
        f_c: &F,
        clk: &DayCounter,
        eps: Option<f64>,
    ) -> Res<RateDigitalValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let (fwd, exp, scale, paid) = Self::resolve_underlying(opt, as_of, d_c, f_c, clk)?;
            if paid {
                return Ok(RateDigitalValuation {
                    npv: T::zero(),
                    flat_vol_npv: T::zero(),
                    skew_adjustment_npv: T::zero(),
                    forward_rate: T::zero(),
                    implied_vol: T::zero(),
                    vol_skew_dk: T::zero(),
                    vanilla_vega: T::zero(),
                    annuity_or_discount_factor: T::zero(),
                });
            }
            self.price_fwd_core(
                opt.kind,
                fwd,
                opt.strike,
                exp,
                opt.payoff_amount,
                scale,
                opt.is_long,
                eps,
            )
        })
    }

    /// Price using exact flat-vol analytical digital valuation plus analytical smile-slope skew.
    pub fn price<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedRateDigitalOption<T>,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        clock: &DayCounter,
    ) -> Res<RateDigitalValuation<T>> {
        self.price_opt(option, as_of, discount_curve, forward_curve, clock, None)
    }

    /// Price via explicit symmetric call/put-spread replication `(V(K-eps) - V(K+eps)) / (2*eps)`.
    pub fn price_via_call_spread<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        option: &DatedRateDigitalOption<T>,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        clock: &DayCounter,
        eps: f64,
    ) -> Res<RateDigitalValuation<T>> {
        self.price_opt(
            option,
            as_of,
            discount_curve,
            forward_curve,
            clock,
            Some(eps),
        )
    }
}
