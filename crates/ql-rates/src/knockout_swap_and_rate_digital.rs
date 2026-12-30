//! Bermudan Knock-Out Interest Rate Swaps (`OREData::KnockOutSwap` under 1F LGM backward Gaussian
//! convolution with exact boundary-split quadrature) and European Rate Digital Options
//! (`QuantExt::RateDigitalCallSpreadEngine` for cash/asset-or-nothing Ibor optionlet and
//! cash/physical-annuity swaption digitals under shifted-lognormal and Bachelier smiles).
//!
//! Generic over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`) with `TapeScope::rollback_on_err`.

use crate::quadrature::gauss_legendre;
use ql_ad::{Dual, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure, forecast_log_growth};
use ql_instruments::SwapType;
use ql_math::{brent_solve, solve_tridiagonal};
use ql_models::{CrossAssetError, IrLgm1fParametrization};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder, TimeError,
};
use ql_vol::{
    AdSabrSmile, black76_digital_with_difference, black76_price_with_difference,
    try_normal_sabr_vol,
};
type Tangent<T> = ql_ad::Jet1<T>;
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
    let t = ql_curves::curve_time(clock, origin, target);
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
fn discount_error(e: DatedCashflowError) -> KnockOutAndDigitalError {
    match e {
        DatedCashflowError::Terms => BadDate("invalid discount date"),
        DatedCashflowError::Value => Num("invalid discount factor"),
        DatedCashflowError::Calendar(e) => e.into(),
    }
}

fn asof_discount<
    'a,
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    as_of: Date,
    discount: &'a D,
    forward: &F,
    clock: &'a DayCounter,
) -> Res<CashflowDiscount<'a, T, D>> {
    ensure!(
        as_of >= discount.reference_date() && as_of >= forward.reference_date(),
        BadDate("as_of precedes curve")
    );
    let disc = CashflowDiscount::new(discount, clock, as_of).map_err(discount_error)?;
    TapeScope::probe(|| CashflowDiscount::new(forward, clock, as_of).map(|_| ()))
        .map_err(discount_error)?;
    Ok(disc)
}

fn log_growth<T: Real>(
    forward: &(impl YieldTermStructure<T> + ?Sized),
    clock: &DayCounter,
    start: Date,
    end: Date,
) -> Res<T> {
    ensure!(
        start >= forward.reference_date() && start <= end,
        BadDate("invalid forward dates")
    );
    forecast_log_growth(start, end, forward, clock).map_err(|_| Num("invalid forward growth"))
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
    /// Required for an unpaid coupon fixed before as_of. Ignored for a future fixing.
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
struct KoFixCf<T: Real> {
    start: Date,
    h: T,
    annuity: T,
    accrual: f64,
    rate: T,
}

impl<T: Real> KoFixCf<T> {
    fn cash(&self, weight: T, rate: T) -> T {
        if self.accrual == 1. {
            weight * rate
        } else {
            T::sum_products(&[(Wide::from_f64(self.accrual), [weight, rate])])
        }
    }
    fn weight<U: Real>(&self, width: U, z: U, lift: fn(T) -> U) -> U {
        let h = lift(self.h) * width;
        lift(self.annuity) * (-h * (z + h * 0.5)).exp()
    }
}

// Split today's index from the change at the observation. The latter
// remains visible even when the index or the spread dwarfs it.
#[derive(Clone, Copy)]
struct KoIndex<T: Real> {
    forward: T,
    gross: T,
    gearing: T,
    accrual: f64,
    drift: T,
    loading: T,
}
impl<T: Real> KoIndex<T> {
    fn change<U: Real>(&self, z: U, lift: fn(T) -> U) -> U {
        let d = (lift(self.loading) * z + lift(self.drift)).exp_m1();
        lift(self.gearing) * (lift(self.gross) * d / self.accrual)
    }
}

#[derive(Clone, Copy)]
struct KoTiming<T: Real> {
    fix: f64,
    dh: T,
    average: T,
    payment: f64,
    end: f64,
}

struct KoReset<T: Real> {
    spread: KoFixCf<T>,
    index: KoIndex<T>,
    pending: Option<KoTiming<T>>,
}
type KoFloat<T> = (KoFixCf<T>, KoIndex<T>);

fn interval_width<T: Real>(
    model: &IrLgm1fParametrization<T>,
    lo: f64,
    hi: f64,
    end: f64,
    width: T,
) -> Res<T> {
    crate::multileg_lgm_solvers::relative_width(model, lo, hi, end, width)
        .map_err(|_| Num("invalid LGM interval standard deviation"))
}

impl<T: Real> KoReset<T> {
    fn at(&self, model: &IrLgm1fParametrization<T>, time: f64, width: T) -> Res<KoFloat<T>> {
        let mut index = self.index;
        if let Some(KoTiming {
            fix,
            dh,
            average,
            payment,
            end,
        }) = self.pending
        {
            let covariance = crate::multileg_lgm_solvers::lgm_coupon_covariance;
            index.drift = covariance(model, 0., time.min(fix), dh, average);
            index.loading = dh * width;
            if fix < time && width.val() > 0. {
                // Conditional Brownian bridge, including the independent
                // increment after fixing even for nearly equal variances.
                let before = interval_width(model, 0., fix, time, width)?;
                let after = interval_width(model, fix, time, time, width)?;
                index.loading = index.loading * before * before;
                index.drift += covariance(model, 0., fix, dh, dh * 0.5) * after * after;
            } else {
                index.drift += crate::multileg_lgm_solvers::lgm_payment_delay(
                    model, time, fix, dh, payment, end,
                );
            }
        }
        Ok((self.spread, index))
    }
}

// TwoSum on the scalar and all active lanes, including opposing risks
// with zero cash. Keep ordinary grid arithmetic on the short reverse path.
struct KoSum<T: Real> {
    rounded: T,
    residual: T,
}
impl<T: Real> KoSum<T> {
    fn new() -> Self {
        Self {
            rounded: T::zero(),
            residual: T::zero(),
        }
    }
    fn add(&mut self, term: T) {
        let sum = self.rounded + term;
        let increment = sum - self.rounded;
        self.residual += (self.rounded - (sum - increment)) + (term - increment);
        self.rounded = sum;
    }
    fn value(self) -> T {
        self.rounded + self.residual
    }
}

// A fixed binary unit avoids introducing an extra sensitivity or
// division roundoff into the normalized observable.
fn binary_unit(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

fn net_cash<'a, T: Real + 'a>(
    fixed: impl IntoIterator<Item = &'a KoFixCf<T>>,
    floating: impl IntoIterator<Item = &'a KoFloat<T>>,
    sign: T,
    width: T,
    z: T,
    continuation: T,
) -> T {
    let mut total = KoSum::new();
    total.add(continuation);
    for c in fixed {
        let w = sign * c.weight(width, z, std::convert::identity);
        total.add(c.cash(w, c.rate));
    }
    for (c, index) in floating {
        let weight = -sign * c.weight(width, z, std::convert::identity);
        total.add(c.cash(weight, c.rate));
        total.add(c.cash(weight, index.forward));
        total.add(c.cash(weight, index.change(z, std::convert::identity)));
    }
    total.value()
}

enum KoResolvedObs<T: Real> {
    Swap(Vec<usize>, Vec<usize>),
    Ibor(KoIndex<T>),
}

struct KoBar<T: Real> {
    date: Date,
    time: f64,
    h: T,
    width: T,
    barrier: T,
    direction: KnockOutDirection,
    observable: KoResolvedObs<T>,
    rebate: Option<T>,
}
impl<T: Real> KoBar<T> {
    fn knocks_out(&self, gap: f64) -> bool {
        match self.direction {
            KnockOutDirection::UpAndOut => gap >= 0.,
            KnockOutDirection::DownAndOut => gap <= 0.,
        }
    }

    // All state coordinates are in standard deviations. Return the signed
    // distance to the barrier so a common spread cancels before rounding.
    fn residual<U: Real>(
        &self,
        fix: &[KoFixCf<T>],
        flt: &[KoFloat<T>],
        z: U,
        lift: fn(T) -> U,
    ) -> U {
        let barrier = lift(self.barrier);
        match &self.observable {
            KoResolvedObs::Swap(fi, fli) => {
                // The fixed annuity is positive. Its common scale cancels from
                // both the sign and the implicit boundary sensitivities.
                let width = lift(self.width);
                let scale = binary_unit(fix[fi[0]].annuity.val());
                let mut terms = KoSum::new();
                let mut live = false;
                for &i in fi {
                    let w = fix[i].weight(width, z, lift) / scale * fix[i].accrual;
                    live |= w.val() > 0.;
                    terms.add(-w * barrier);
                }
                if !live {
                    return U::from_f64(f64::NAN);
                }
                for &i in fli {
                    let (c, index) = &flt[i];
                    let w = c.weight(width, z, lift) / scale * c.accrual;
                    terms.add(w * lift(c.rate));
                    terms.add(w * lift(index.forward));
                    terms.add(w * index.change(z, lift));
                }
                terms.value()
            }
            KoResolvedObs::Ibor(index) => lift(index.forward) - barrier + index.change(z, lift),
        }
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
fn interp_cubic_z<T: Real>(curves: [(&[T], &[T]); 2], z: T, nx: T, mx: usize) -> [T; 2] {
    let last = curves[0].0.len() - 1;
    let kp = z * nx + (mx as f64);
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
    fixed: &[KoFixCf<T>],
    floating: &[KoFloat<T>],
) -> Res<BarrierCut<T>> {
    let probe = |z| b.residual(fixed, floating, z, d1);
    let at = |x| b.residual(fixed, floating, x, Real::val);
    let (lo, hi) = (at(-14.), at(14.));
    ensure!(
        lo.is_finite() && hi.is_finite(),
        BarrierErr("non-finite observable bounds")
    );
    let up = b.direction == KnockOutDirection::UpAndOut;
    let constant = |knock| {
        if knock {
            BarrierCut::AlwaysKnocksOut
        } else {
            BarrierCut::AlwaysSurvives
        }
    };
    if lo == hi {
        return Ok(constant(b.knocks_out(lo)));
    }
    if lo.max(hi) <= 0. {
        return Ok(constant(!up));
    }
    if lo.min(hi) >= 0. {
        return Ok(constant(up));
    }
    let scale = binary_unit(lo.abs().max(hi.abs()));
    let root = brent_solve(|x| at(x) / scale, -14., 14., 4. * f64::EPSILON, 128)?;
    let slope = probe(Dual::variable(root, 0)).d[0];
    ensure!(slope.is_finite() && slope != 0., BarrierErr("flat dR/dz"));
    let (value, derivative, second) = if T::needs_second_order() {
        let jet = b.residual(
            fixed,
            floating,
            Tangent::variable(T::from_f64(root)),
            Tangent::constant,
        );
        let second = b
            .residual(
                fixed,
                floating,
                Tangent::variable(Dual::variable(root, 0)),
                |v| Tangent::constant(d1(v)),
            )
            .dv
            .d[0];
        (jet.v, jet.dv, second)
    } else {
        (
            b.residual(fixed, floating, T::from_f64(root), std::convert::identity),
            T::from_f64(slope),
            0.,
        )
    };
    let lifted =
        ql_ad::try_ift_lift_1d(root, |_| value / scale, derivative / scale, second / scale);
    let cut = lifted.map_err(|e| match e {
        ql_ad::AdError::SingularJacobian => BarrierErr("flat dR/dz"),
        ql_ad::AdError::NonFiniteJacobian => Num("non-finite barrier boundary"),
    })?;
    Ok(BarrierCut::Interior(cut, slope > 0.))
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

    /// Price with one state boundary per observation. Remaining swap-rate
    /// observations assume a monotone state dependence. A constant
    /// observable at the barrier knocks out in either direction.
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
    let discount = asof_discount(as_of, discount_curve, forward_curve, clock)?;
    let df_d = |d| discount.at(d).map_err(discount_error);
    let forward = |a, b| log_growth(forward_curve, clock, a, b);
    let t_rel = |d: Date| time_from(as_of, d, clock);
    let sign = if swap.swap_type == SwapType::Receiver {
        T::one()
    } else {
        -T::one()
    };
    let payment = |start, pay, notional: T, accrual: f64, rate: T| -> Res<_> {
        let df = df_d(pay)?;
        // Keep a large accrual outside the discount factor when the
        // annuity would overflow before multiplying by the coupon rate.
        let (annuity, accrual) = if (notional.val() * accrual * df.val()).is_normal() {
            (notional * accrual * df, 1.)
        } else {
            (notional * df, accrual)
        };
        ensure!(
            annuity.all_lanes_finite(),
            Num("invalid knockout coupon annuity")
        );
        Ok(KoFixCf {
            start,
            h: lgm.h(t_rel(pay)?.max(0.)),
            annuity,
            accrual,
            rate,
        })
    };
    let mut res_fix = Vec::new();
    for c in &swap.fixed_coupons {
        if c.payment_date > as_of {
            res_fix.push(payment(
                c.accrual_start,
                c.payment_date,
                c.notional,
                c.accrual_fraction,
                c.fixed_rate,
            )?);
        }
    }
    let mut resets = Vec::new();
    for c in &swap.float_coupons {
        if c.payment_date <= as_of {
            continue;
        }
        let fixed = c.gearing.val() == 0. && !c.gearing.has_nonzero_derivative_lanes();
        let observed = if fixed {
            Some(T::zero())
        } else {
            crate::observed_fixing(
                c.fixing_date,
                as_of,
                c.historical_fixing,
                BadDate("missing historical IBOR fixing"),
            )?
        };
        let tf = t_rel(c.fixing_date.max(as_of))?;
        let mut index = KoIndex {
            forward: T::zero(),
            gross: T::zero(),
            gearing: c.gearing,
            accrual: c.index_accrual_fraction,
            drift: T::zero(),
            loading: T::zero(),
        };
        let mut pending = None;
        if let Some(h) = observed {
            index.forward = c.gearing * h;
        } else {
            let start = if tf > 0. {
                c.fixing_start
            } else {
                c.fixing_start.max(as_of)
            };
            let log = forward(start, c.fixing_end)?;
            index.forward = c.gearing * (log.exp_m1() / c.index_accrual_fraction);
            if tf > 0. {
                let ts = t_rel(start)?.max(0.);
                let te = t_rel(c.fixing_end)?.max(0.);
                let tp = t_rel(c.payment_date)?.max(0.);
                index.gross = log.exp();
                pending = Some(KoTiming {
                    fix: tf,
                    dh: lgm.h_increment(ts, te),
                    average: (lgm.h(te) + lgm.h(ts)) * 0.5,
                    payment: tp,
                    end: te,
                });
            }
        }
        resets.push(KoReset {
            spread: payment(
                c.accrual_start,
                c.payment_date,
                c.notional,
                c.accrual_fraction,
                c.spread,
            )?,
            index,
            pending,
        });
    }
    let project = |time, width| {
        resets
            .iter()
            .map(|reset| reset.at(lgm, time, width))
            .collect::<Res<Vec<_>>>()
    };
    let zero = T::zero();
    let initial = project(0., zero)?;
    let vanilla_npv = net_cash(&res_fix, &initial, sign, zero, zero, zero);
    let fix_dates: Vec<_> = res_fix.iter().map(|c| c.start).collect();
    let flt_dates: Vec<_> = initial.iter().map(|(c, _)| c.start).collect();
    let mut active = Vec::new();
    for b in &swap.barriers {
        if b.observation_date < as_of {
            continue;
        }
        let t_obs = t_rel(b.observation_date)?.max(0.0);
        let width = lgm.sqrt_zeta(t_obs);
        ensure!(fin_nonneg(width), Num("invalid barrier state width"));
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
                let (ts, te) = (t_rel(s)?.max(0.), t_rel(e)?.max(0.));
                let log = forward(s, e)?;
                let loading = lgm.h_increment(ts, te) * width;
                KoResolvedObs::Ibor(KoIndex {
                    forward: log.exp_m1() / tau,
                    gross: log.exp(),
                    gearing: T::one(),
                    accrual: tau,
                    loading,
                    drift: loading * ((lgm.h(te) + lgm.h(ts)) * 0.5 * width),
                })
            }
        };
        let rebate_pv0 = b
            .rebate
            .map(|r| df_d(b.observation_date).map(|d| r * d))
            .transpose()?;
        active.push(KoBar {
            date: b.observation_date,
            time: t_obs,
            h: lgm.h(t_obs),
            width,
            barrier: b.barrier,
            direction: b.direction,
            observable: obs,
            rebate: rebate_pv0,
        });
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

    let obs_dates: Vec<Date> = active.iter().map(|b| b.date).collect();
    let (pre_fix, bucket_fix) = partition_by_obs(&fix_dates, &obs_dates);
    let (pre_flt, bucket_flt) = partition_by_obs(&flt_dates, &obs_dates);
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
    // Work entirely in standardized coordinates so positive volatility
    // remains distinct from deterministic observations at every scale.
    let nx = config.nx as f64;
    let inv_dx = T::from_f64(nx);
    let node = |j: usize, width: T| {
        if width.val() == 0. {
            T::zero()
        } else {
            T::from_f64((j as f64 - mx as f64) / nx)
        }
    };
    let count = |width: T| if width.val() == 0. { 1 } else { n_grid };
    let (mut u_alive, mut u_surv): (Vec<T>, Vec<T>) = (Vec::new(), Vec::new());
    for k in (0..active.len()).rev() {
        let b = &active[k];
        let (time, width) = (b.time, b.width);
        let (prev, sd_prev) = if k == 0 {
            (0., zero)
        } else {
            (active[k - 1].time, active[k - 1].width)
        };
        let floating = project(time, width)?;
        if u_alive.is_empty() {
            u_alive = vec![zero; count(width)];
            u_surv = vec![T::one(); count(width)];
        }
        for (j, v) in u_alive.iter_mut().enumerate() {
            *v = net_cash(
                bucket_fix[k].iter().map(|&i| &res_fix[i]),
                bucket_flt[k].iter().map(|&i| &floating[i]),
                sign,
                width,
                node(j, width),
                *v,
            );
        }
        let h = b.h * width;
        let rebate = |rb: T, z: T| rb * (-h * (z + h * 0.5)).exp();
        let step = if width.val() == 0. || time == prev {
            zero
        } else {
            interval_width(lgm, prev, time, time, width)?
        };
        if step.val() == 0. {
            for j in 0..u_alive.len() {
                let z = node(j, width);
                let gap = b.residual(&res_fix, &floating, z.val(), Real::val);
                ensure!(gap.is_finite(), BarrierErr("non-finite observable"));
                if b.knocks_out(gap) {
                    u_alive[j] = b.rebate.map_or_else(T::zero, |rb| rebate(rb, z));
                    u_surv[j] = zero;
                }
            }
            continue;
        }
        let cut = solve_barrier_cut(b, &res_fix, &floating)?;
        let carry = if sd_prev.val() == 0. {
            zero
        } else {
            interval_width(lgm, 0., prev, time, width)?
        };
        let m_alive = cubic_spline_m(&u_alive);
        let m_surv = cubic_spline_m(&u_surv);
        let sy = T::from_f64(config.sy);
        let mut na = vec![zero; count(sd_prev)];
        let mut ns = vec![zero; count(sd_prev)];
        for j in 0..na.len() {
            let mean = node(j, sd_prev) * carry;
            let (survive, ko) = match cut {
                BarrierCut::AlwaysSurvives => (Some((-sy, sy)), None),
                BarrierCut::AlwaysKnocksOut => (None, Some((-sy, sy))),
                BarrierCut::Interior(x, increasing) => {
                    split_barrier_intervals(b.direction, (x - mean) / step, config.sy, increasing)
                }
            };
            if let Some((lo, hi)) = survive {
                [na[j], ns[j]] = integrate_gauss_interval(gl_x, gl_w, lo, hi, |y| {
                    interp_cubic_z(
                        [(&u_alive, &m_alive), (&u_surv, &m_surv)],
                        mean + step * y,
                        inv_dx,
                        mx,
                    )
                });
            }
            if let (Some(rb), Some((lo, hi))) = (b.rebate, ko) {
                let [value] =
                    integrate_gauss_interval(gl_x, gl_w, lo, hi, |y| [rebate(rb, mean + step * y)]);
                na[j] += value;
            }
        }
        (u_alive, u_surv) = (na, ns);
    }
    let npv = net_cash(
        pre_fix.iter().map(|&i| &res_fix[i]),
        pre_flt.iter().map(|&i| &initial[i]),
        sign,
        zero,
        zero,
        u_alive[0],
    );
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
        /// Required before as_of and optional on that date.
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
    fn validate_terms(&self) -> Res<()> {
        ensure!(
            self.strike.all_lanes_finite() && fin_pos(self.payoff_amount),
            BadTerm("digital terms")
        );
        match &self.underlying {
            RateDigitalUnderlying::IborOptionlet {
                fixing_date,
                accrual_start,
                accrual_end,
                payment_date,
                index_accrual_fraction,
                historical_fixing,
            } => {
                ensure!(
                    accrual_start < accrual_end && fixing_date <= payment_date,
                    BadDate("Ibor digital dates")
                );
                ensure!(
                    pos_f64(*index_accrual_fraction)
                        && historical_fixing.is_none_or(|h| h.all_lanes_finite()),
                    BadTerm("Ibor digital terms")
                );
            }
            RateDigitalUnderlying::Swaption {
                expiry_date,
                payment_date,
                fixed_payment_dates,
                fixed_accrual_fractions,
                float_periods,
                ..
            } => {
                ensure!(
                    expiry_date <= payment_date
                        && !fixed_payment_dates.is_empty()
                        && fixed_payment_dates.len() == fixed_accrual_fractions.len()
                        && !float_periods.is_empty(),
                    BadDate("swaption dates")
                );
                ensure!(
                    fixed_accrual_fractions.iter().copied().all(pos_f64)
                        && float_periods.iter().all(|&(s, e, p, tau, itau)| s < e
                            && s < p
                            && pos_f64(tau)
                            && pos_f64(itau)),
                    BadDate("swaption accruals")
                );
            }
        }
        Ok(())
    }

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
            let option = Self {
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
            };
            option.validate_terms()?;
            Ok(option)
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
            let c = Tangent::constant;
            let surface = AdSabrSmile {
                forward: c(fs),
                expiry: Tangent::from_f64(exp),
                alpha: c(a),
                beta: c(b),
                rho: c(r),
                nu: c(n),
            };
            let sigma =
                surface.vol_with_difference(Tangent::variable(ks), c(fwd) - Tangent::variable(k));
            (sigma.v, sigma.dv)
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
            let c = Tangent::constant;
            let sigma = try_normal_sabr_vol(
                c(fwd),
                Tangent::variable(k),
                Tangent::from_f64(exp),
                c(a),
                c(b),
                c(r),
                c(n),
            )
            .map_err(|_| Num("invalid normal SABR volatility"))?;
            (sigma.v, sigma.dv)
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
            build_digital_engine(self.model, self.smile, self.default_call_spread_eps)?;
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
        let payment_date = match &opt.underlying {
            RateDigitalUnderlying::IborOptionlet { payment_date, .. }
            | RateDigitalUnderlying::Swaption { payment_date, .. } => *payment_date,
        };
        if payment_date <= as_of {
            ensure!(
                as_of >= d_c.reference_date() && as_of >= f_c.reference_date(),
                BadDate("as_of precedes curve")
            );
            return Ok((T::zero(), 0., T::zero(), true));
        }
        let discount = asof_discount(as_of, d_c, f_c, clk)?;
        let df_d = |d| discount.at(d).map_err(discount_error);
        let forward =
            |start: Date, end| log_growth(f_c, clk, start.max(as_of), end).map(Real::exp_m1);
        match &opt.underlying {
            RateDigitalUnderlying::IborOptionlet {
                fixing_date: fd,
                accrual_start: s,
                accrual_end: e,
                payment_date: pd,
                index_accrual_fraction: tau,
                historical_fixing: hist,
            } => {
                let fwd = match crate::observed_fixing(
                    *fd,
                    as_of,
                    *hist,
                    BadDate("missing historical IBOR fixing"),
                )? {
                    Some(h) => h,
                    None => forward(*s, *e)? / *tau,
                };
                ensure!(fwd.all_lanes_finite(), Num("forward Ibor rate"));
                Ok((
                    fwd,
                    time_from(as_of, (*fd).max(as_of), clk)?.max(0.0),
                    df_d(*pd)?,
                    false,
                ))
            }
            RateDigitalUnderlying::Swaption {
                expiry_date: ed,
                payment_date: pd,
                fixed_payment_dates: f_pds,
                fixed_accrual_fractions: f_taus,
                float_periods: flts,
                settlement,
            } => {
                ensure!(
                    *ed >= as_of,
                    BadDate("expired unpaid swaption lacks an exercise fixing")
                );
                let mut phys = T::zero();
                for (&p, &tau) in f_pds.iter().zip(f_taus) {
                    phys += df_d(p)? * tau;
                }
                let mut flt = T::zero();
                for &(fs, fe, p, tau, itau) in flts {
                    flt += (forward(fs, fe)? / itau) * tau * df_d(p)?;
                }
                ensure!(fin_pos(phys) && flt.all_lanes_finite(), Num("swaption PV"));
                let fwd = flt / phys;
                let scale = match settlement {
                    SS::PhysicalAnnuity => phys,
                    SS::CashLumpSum => df_d(*pd)?,
                    SS::CashIrrAnnuity => {
                        let (mut irr, mut g) = (T::zero(), T::one());
                        for &tau in f_taus {
                            let step = crate::market_model::accrual_factor(fwd, tau);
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

    // Keep cash inside the tail calculation when the probability
    // alone underflows. The public vega diagnostic is still per unit.
    pub(super) fn flat_digital_and_vega(
        model: SM<T>,
        kind: DK,
        f: T,
        k: T,
        vol: T,
        exp: f64,
        cash: T,
    ) -> Res<(T, T, T)> {
        let (call, aon) = (kind.is_call(), kind.is_asset_or_nothing());
        let sign = if call { 1. } else { -1. };
        if exp == 0. || vol.val() == 0. {
            if let SM::ShiftedLognormal { shift } = model {
                displaced_rates(f, k, shift)?;
            }
            let itm = if call {
                f.val() > k.val()
            } else {
                f.val() < k.val()
            };
            let value = if !itm {
                T::zero()
            } else if aon {
                f * cash
            } else {
                cash
            };
            return Ok((value, T::zero(), T::zero()));
        }
        let sq = exp.sqrt();
        let std = vol * sq;
        let diff = f - k;
        match model {
            SM::ShiftedLognormal { shift } => {
                let (fs, ks) = displaced_rates(f, k, shift)?;
                let near = diff.val().abs() <= 0.5 * ks.val();
                let log = if near {
                    (diff / ks).ln_1p()
                } else {
                    fs.ln() - ks.ln()
                };
                let d1 = log / std + std * 0.5;
                let n2 = black76_digital_with_difference(fs, ks, diff, std, cash, call);
                let value = if !aon {
                    n2
                } else if near && std.val() <= 1e-4 {
                    let vanilla = black76_price_with_difference(
                        fs,
                        ks,
                        diff,
                        vol,
                        T::from_f64(exp),
                        cash,
                        call,
                    );
                    k.mul_add(n2, vanilla * sign)
                } else {
                    let n1 = black76_digital_with_difference(ks, fs, -diff, std, cash, !call);
                    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
                    T::sum_products(&[(one, [fs, n1]), (-one, [shift, n2])])
                };
                let vega = fs * sq * d1.norm_pdf();
                let paid_vega = if d1.val().abs() >= 8. {
                    fs * sq
                        * ql_vol::bachelier_greeks(d1, T::zero(), T::one(), T::one(), cash, true).3
                } else {
                    cash * vega
                };
                Ok((value, vega, paid_vega))
            }
            SM::Normal => {
                let d = diff / std;
                let vega = d.norm_pdf() * sq;
                let (nd, paid_vega) = if d.val().abs() >= 8. {
                    let (_, delta, _, paid_vega, ..) =
                        ql_vol::bachelier_greeks(f, k, vol, T::from_f64(exp), cash, call);
                    (delta * sign, paid_vega)
                } else {
                    (cash * (d * sign).norm_cdf(), cash * vega)
                };
                let value = if aon {
                    f * nd + vol * paid_vega * sign
                } else {
                    nd
                };
                Ok((value, vega, paid_vega))
            }
        }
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
        let sign = if long { 1. } else { -1. };
        let money = |unit: T| {
            T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(sign), [amt, scale, unit])])
        };
        let cash = (amt.val() * scale.val())
            .is_normal()
            .then(|| amt * scale)
            .filter(Real::all_lanes_finite);
        let signed = |p: T| if cash.is_some() { p * sign } else { money(p) };
        let (flat, vega, paid_vega) = Self::flat_digital_and_vega(
            self.model,
            kind,
            f,
            k,
            vol,
            exp,
            cash.unwrap_or_else(T::one),
        )?;
        let flat_vol_npv = signed(flat);
        let (npv, skew_adjustment_npv) = match eps {
            None => {
                let direction = if kind.is_call() { -1. } else { 1. };
                let kw = if kind.is_asset_or_nothing() {
                    k
                } else {
                    T::one()
                };
                let adj = signed(T::sum_products(&[(
                    ql_ad::ScaledJetCoeff::from_f64(direction),
                    [kw, paid_vega, dk],
                )]));
                (flat_vol_npv + adj, adj)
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
                let model = match self.model {
                    SM::Normal => ql_vol::OptionletModel::Normal,
                    SM::ShiftedLognormal { shift } => {
                        displaced_rates(f, kl, shift)?;
                        displaced_rates(f, kh, shift)?;
                        ql_vol::OptionletModel::ShiftedLognormal { shift }
                    }
                };
                // A quadratic smile's secant slope is its skew at the actual midpoint.
                let skew = match self.smile {
                    Sm::QuadraticSmile { convexity, .. } => {
                        dk + convexity * (0.5 * ((kl.val() - k.val()) + (kh.val() - k.val())))
                    }
                    _ => dk,
                };
                let amount = crate::dated_structured_coupons::RateOptionlet::simple(f, exp)
                    .digital(
                        [kl, k, kh],
                        call,
                        cash.unwrap_or_else(T::one),
                        kind.is_asset_or_nothing(),
                        Some(skew),
                        call,
                        |strike| {
                            let sigma = if strike.val() < k.val() {
                                vl
                            } else if strike.val() > k.val() {
                                vh
                            } else {
                                vol
                            };
                            Ok((model, sigma))
                        },
                    )
                    .map_err(|_| Num("vanilla option price"))?;
                let npv = signed(amount);
                (npv, npv - flat_vol_npv)
            }
        };
        ensure!(
            [npv, flat_vol_npv, skew_adjustment_npv, vega]
                .iter()
                .all(Real::all_lanes_finite),
            Num("digital valuation")
        );
        Ok(RateDigitalValuation {
            npv,
            flat_vol_npv,
            skew_adjustment_npv,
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

    /// Price from the two symmetric call/put-spread endpoints. For narrow
    /// spreads the same price difference is integrated along the line
    /// between the two strike and volatility quotes.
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
            opt.validate_terms()?;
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
