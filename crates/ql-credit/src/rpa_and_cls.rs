//! QuantExt-aligned Structured Credit instruments and pricing engines:
//!
//! 1. **Risk Participation Agreements (`RiskParticipationAgreement` & `TreasuryLockRpa`)**:
//!    Analytic Hull-White 1F (`a`, `sigma`) Jamshidian and Bachelier normal-vol engines over
//!    monitoring intervals `[t_{m-1}, t_m]`, supporting multi-curve fixed/floating (Ibor/OIS)
//!    swaps, callable swaps, ORE `nakedOption` swaptions, Treasury-lock yield-DV01 payoffs,
//!    accrual settlement, and par `fair_fee_rate`.
//! 2. **Credit-Linked Swaps (`CreditLinkedSwap`)**:
//!    Multi-leg engine matching `QuantExt::DiscountingCreditLinkedSwapEngine` across all four
//!    `ClsLegType` variants and three `ProtectionPaymentTime` conventions, with exact vanilla
//!    CDS parity and `<T: Real>` IR + hazard AD.
//! 3. **Collateralized Bond Obligations (`DatedCboSpec` & `try_price_cbo_waterfall_mc`)**:
//!    Deterministic Philox 1-factor Gaussian copula Monte Carlo waterfall with Senior /
//!    Mezzanine / Equity tranches, Senior & Mezzanine OC/IC diversion triggers, senior /
//!    subordinated / kicker fees, expected losses, fair spreads, and exact cashflow conservation.

use crate::{DefaultProbabilityTermStructure, SurvivalProbabilityCurve};
use ql_ad::{
    Dual, Jet2Term, Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d_fallible,
    try_ift_lift_1d_iterated,
};
use ql_curves::{YieldTermStructure, curve_time};
use ql_instruments::try_lift_cashflow_rate;
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::{AntitheticMean, AntitheticStats, OrderedSum};
use ql_math::{
    PhiloxRng, brent_solve, inv_norm_cdf_f64, normal_log_cdf, normal_mills_ratio,
    probabilist_gauss_hermite, solve_monotone_spread_brent, try_brent_solve,
};
use ql_time::{Date, DayCounter, MAX_SCHEDULE_PERIODS};
use ql_vol::gaussian_exposure::{GaussianTerm, gaussian_exposure_pair, net_value};
use thiserror::Error;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

type HwTerm<T> = (f64, T, T);
type Res<T> = Result<T, StructuredCreditError>;

/// Domain and numerical errors for RPA, CLS, and CBO valuation.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum StructuredCreditError {
    #[error("invalid structured credit input: {0}")]
    InvalidInput(&'static str),
    #[error("structured credit solver failed: {0}")]
    SolverFailed(String),
    #[error("risky fee annuity is zero")]
    ZeroRiskyAnnuity,
    #[error("non-finite structured credit valuation: {0}")]
    NonFiniteValuation(&'static str),
}

use StructuredCreditError::{
    InvalidInput as Inv, NonFiniteValuation as NonFin, SolverFailed as Solv,
};

macro_rules! ensure {
    ($c:expr, $e:expr) => {
        if !($c) {
            return Err($e);
        }
    };
}

fn ok_nonneg<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}
fn ok_pos<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}
fn ok_unit<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && (0.0..=1.0).contains(&x.val())
}
fn yf(dc: &DayCounter, a: Date, b: Date) -> f64 {
    dc.year_fraction(a, b, None, None)
}
fn mid_date(a: Date, b: Date) -> Date {
    Date::from_days(a.days() + (a.days().abs_diff(b.days()) / 2) as i32)
}
fn is_inc(d: &[Date]) -> bool {
    d.windows(2).all(|w| w[1] > w[0])
}
fn all_ok<T: Real>(xs: &[T]) -> bool {
    xs.iter().all(|v| v.all_lanes_finite())
}

/// Smooth `(1 - exp(-u)) / u` preserving all AD lanes at `u == 0`.
#[inline]
fn phi1_hw<T: Real>(u: T) -> T {
    if u.val().abs() < 1e-4 {
        let (u2, u4) = (u * u, u * u * u * u);
        T::one() - u * 0.5 + u2 * (1.0 / 6.0) - (u2 * u) * (1.0 / 24.0) + u4 * (1.0 / 120.0)
            - (u4 * u) * (1.0 / 720.0)
    } else {
        -(-u).exp_m1() / u
    }
}

fn hw_b<T: Real>(a: T, dt: f64) -> T {
    if dt == 0.0 {
        T::zero()
    } else {
        phi1_hw(a * dt) * dt
    }
}

/// `sigma * sqrt((1 - e^{-2at}) / (2a))` with `sigma` outside `sqrt` for exact AD at `sigma == 0`.
fn hw_sigma_x<T: Real>(a: T, sigma: T, t: f64) -> T {
    if t <= 0.0 {
        T::zero()
    } else {
        sigma * (phi1_hw(a * (2.0 * t)) * t).sqrt()
    }
}

fn bachelier_call_zero_strike<T: Real>(mean: T, std_dev: T) -> T {
    ql_vol::bachelier_price(mean, T::zero(), std_dev, T::one(), T::one(), true)
}

// Keep the first date and its metadata when coincident cashflows are
// netted. A zero CLS bucket still identifies the end of a protection period.
fn coalesce<T: Real, U>(mut rows: Vec<(f64, T, U)>) -> Vec<(f64, T, U)> {
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::with_capacity(rows.len());
    let mut rows = rows.into_iter().peekable();
    while let Some((t, c, meta)) = rows.next() {
        let mut sum = OrderedSum::default();
        sum.add(c);
        while let Some((_, v, _)) = rows.next_if(|x| (x.0 - t).abs() <= 1e-12 * t.abs().max(1.)) {
            sum.add(v);
        }
        out.push((t, sum.value(), meta));
    }
    out
}

fn coalesce_hw_terms<T: Real>(raw: Vec<HwTerm<T>>) -> Vec<HwTerm<T>> {
    let mut out = coalesce(raw);
    out.retain(|(_, c, _)| {
        c.val() != 0. || c.has_nonzero_derivative_lanes() || !c.all_lanes_finite()
    });
    out
}

/// Positive exposure of discounted Gaussian bond cashflows.
fn eval_jamshidian_positive_part<T: Real>(terms: &[HwTerm<T>]) -> Res<T> {
    let cash: Vec<_> = terms
        .iter()
        .map(|&(_, pv, vol)| GaussianTerm { pv, vol })
        .collect();
    ensure!(
        cash.iter()
            .all(|t| t.pv.all_lanes_finite() && t.vol.all_lanes_finite()),
        NonFin("non-finite Jamshidian term")
    );
    if cash.iter().all(|t| t.pv.val() >= 0.) {
        return Ok(net_value(&cash));
    }
    if cash.iter().all(|t| t.pv.val() <= 0.) {
        return Ok(T::zero());
    }
    if cash.iter().all(|t| t.vol.val() == 0.) {
        // At the deterministic ATM tie retain the RPA right-hand vega.
        let linear = cash.iter().fold(T::zero(), |v, t| v + t.pv * t.vol);
        return Ok(bachelier_call_zero_strike(net_value(&cash), linear.abs()));
    }
    gaussian_exposure_pair(&cash)
        .map(|p| p.0)
        .map_err(|e| Solv(e.to_string()))
}

/// Solve fixed-rate bond yield `y` compounded `freq` times per year.
fn solve_bond_yield_and_dv01<T: Real>(
    taus: &[f64],
    unit_cfs: &[T],
    dirty_price: T,
    accrued_per_unit: f64,
    freq: u32,
) -> Res<(T, T)> {
    ensure!(
        !taus.is_empty() && taus.len() == unit_cfs.len() && freq > 0,
        Inv("invalid bond cashflows")
    );
    ensure!(ok_pos(dirty_price), NonFin("non-positive bond dirty price"));
    let f = f64::from(freq);
    let pv_f64 = |y: f64| {
        let growth = (y / f).ln_1p();
        taus.iter().zip(unit_cfs).fold(0.0, |s, (&tau, &cf)| {
            s + cf.val() * (growth * (-f * tau)).exp()
        }) - dirty_price.val()
    };
    // Expand from par. Trial prices near the pole at -f overflow for long bonds.
    let at_zero = pv_f64(0.);
    let y_star = solve_monotone_spread_brent(
        at_zero,
        at_zero.signum(),
        200,
        Solv("bond yield root not bracketed".into()),
        |y| Ok((y > -f).then(|| pv_f64(y))),
    )?;

    let eval_pv = |y: T| {
        let base = T::one() + y / f;
        let growth = (y / f).ln_1p();
        let (mut pv, mut dp, mut d2p) = (T::zero(), T::zero(), 0.0_f64);
        for (&tau, &cf) in taus.iter().zip(unit_cfs) {
            let tm = cf * (growth * (-f * tau)).exp();
            pv += tm;
            dp -= tm * (T::from_f64(tau) / base);
            d2p += tm.val() * tau * (tau + 1.0 / f) / (base.val() * base.val());
        }
        (pv - dirty_price, dp, d2p)
    };
    let (residual, sl, cv) = eval_pv(T::from_f64(y_star));
    let y_t = try_lift_cashflow_rate(
        y_star,
        || residual,
        sl,
        cv,
        |y| Ok(eval_pv(y).0),
        |e| Solv(e.to_string()),
    )?;
    let dv01 = (dirty_price - T::from_f64(accrued_per_unit)) * (-eval_pv(y_t).1 / dirty_price);
    Ok((y_t, dv01))
}

fn checked_df<T: Real, Y: YieldTermStructure<T> + ?Sized>(curve: &Y, t: f64) -> Res<T> {
    let df = curve.discount_factor(t);
    ok_pos(df)
        .then_some(df)
        .ok_or(NonFin("invalid discount factor"))
}
fn checked_surv<T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized>(c: &C, t: f64) -> Res<T> {
    let s = c.survival_probability(t);
    (s.all_lanes_finite() && (0.0..=1.0 + 1e-12).contains(&s.val()))
        .then_some(s)
        .ok_or(NonFin("invalid survival probability"))
}
fn checked_dp<T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized>(
    c: &C,
    t0: f64,
    t1: f64,
) -> Res<T> {
    let p = c.default_probability(t0, t1);
    (p.all_lanes_finite() && p.val() >= -1e-14)
        .then_some(p)
        .ok_or(NonFin("invalid default prob"))
}

// ============================================================================
// 1A. Risk Participation Agreement (Swap / Callable Swap / Naked Swaption)
// ============================================================================

/// Option expiry placement inside each monitoring interval `[t_{m-1}, t_m]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum RpaOptionExpiryPosition {
    #[default]
    Mid,
    Left,
}

/// Interest-rate dynamics model used to value RPA option exposures `V_opt(0; t_m*)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RpaModel<T: Real = f64> {
    HullWhite1F { mean_reversion: T, volatility: T },
    BachelierNormal { normal_vol: T },
}

fn validate_rpa_common<T: Real>(
    (part, rec): (T, T),
    (ps, pe): (Date, Date),
    model: &RpaModel<T>,
) -> Res<()> {
    ensure!(
        ok_pos(part) && part.val() <= 1.0 && ok_unit(rec) && pe > ps,
        Inv("invalid RPA protection parameters")
    );
    match *model {
        RpaModel::HullWhite1F {
            mean_reversion: a,
            volatility: v,
        } if a.all_lanes_finite() && ok_nonneg(v) => Ok(()),
        RpaModel::BachelierNormal { normal_vol: v } if ok_nonneg(v) => Ok(()),
        _ => Err(Inv("invalid RPA rate model parameters")),
    }
}

/// Configuration for RPA monitoring-grid discretization and curve day-count clock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RpaEngineConfig {
    /// Refine long gaps by inserting at most one million extra monitoring dates.
    pub max_gap_days: Option<u32>,
    pub expiry_position: RpaOptionExpiryPosition,
    pub day_counter: DayCounter,
}

impl Default for RpaEngineConfig {
    fn default() -> Self {
        Self {
            max_gap_days: None,
            expiry_position: RpaOptionExpiryPosition::Mid,
            day_counter: DayCounter::Act365Fixed,
        }
    }
}

/// Individual cashflow on an RPA underlying swap leg (Fixed, Floating Ibor/OIS, or Simple).
#[derive(Clone, Debug, PartialEq)]
pub enum RpaUnderlyingCashflow<T: Real = f64> {
    FixedCoupon {
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        notional: T,
        rate: T,
        accrual_fraction: f64,
    },
    FloatingCoupon {
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        notional: T,
        gearing: T,
        spread: T,
        accrual_fraction: f64,
        /// Required for live index exposure once the accrual period ended before valuation.
        known_fixing: Option<T>,
    },
    Simple {
        payment_date: Date,
        amount: T,
    },
}

impl<T: Real> RpaUnderlyingCashflow<T> {
    fn dates(&self) -> (Date, Date) {
        match *self {
            Self::FloatingCoupon {
                payment_date: p,
                accrual_end: e,
                ..
            } => (p, e),
            Self::FixedCoupon {
                payment_date: p, ..
            }
            | Self::Simple {
                payment_date: p, ..
            } => (p, p),
        }
    }
}

/// One leg of an RPA underlying swap (`is_payer == true` pays `-1`, `false` receives `+1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RpaUnderlyingLeg<T: Real = f64> {
    pub is_payer: bool,
    pub cashflows: Vec<RpaUnderlyingCashflow<T>>,
}

/// Periodic running protection fee coupon paid while the reference entity survives.
#[derive(Clone, Debug, PartialEq)]
pub struct RpaFeeCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub fee_rate: T,
    pub day_counter: DayCounter,
}

fn make_fee_coupons<T: Real>(
    dates: &[Date],
    notional: T,
    rate: T,
    dc: &DayCounter,
) -> Vec<RpaFeeCoupon<T>> {
    dates
        .windows(2)
        .map(|w| RpaFeeCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            payment_date: w[1],
            notional,
            fee_rate: rate,
            day_counter: dc.clone(),
        })
        .collect()
}

/// Optional European exercise clause on the RPA underlying (callable swap or naked swaption).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RpaEuropeanExercise<T: Real = f64> {
    pub exercise_date: Date,
    pub is_long: bool,
    pub rebate: T,
}

/// QuantExt-aligned Risk Participation Agreement over a swap, callable swap, or naked swaption.
#[derive(Clone, Debug, PartialEq)]
pub struct RiskParticipationAgreement<T: Real = f64> {
    pub underlying_legs: Vec<RpaUnderlyingLeg<T>>,
    pub protection_fee_coupons: Vec<RpaFeeCoupon<T>>,
    pub upfront_fee: Option<(Date, T)>,
    pub protection_fee_payer: bool,
    pub participation_rate: T,
    pub recovery_rate: T,
    pub protection_start: Date,
    pub protection_end: Date,
    pub settles_accrual: bool,
    pub exercise: Option<RpaEuropeanExercise<T>>,
    /// Exact ORE `nakedOption`: standalone option exposure without adding the swap;
    /// contingent protection weighting `omega * (1 - R) * (S(t_{m-1}) - S(t_m))` is preserved.
    pub naked_option: bool,
}

impl<T: Real> RiskParticipationAgreement<T> {
    /// Construct a standard vanilla fixed-vs-floating swap RPA.
    #[allow(clippy::too_many_arguments)]
    pub fn vanilla_swap(
        fixed_dates: &[Date],
        float_dates: &[Date],
        fee_dates: &[Date],
        notional: T,
        fixed_rate: T,
        float_spread: T,
        underlying_is_payer: bool,
        running_fee_rate: T,
        protection_fee_payer: bool,
        participation_rate: T,
        recovery_rate: T,
        protection_start: Date,
        protection_end: Date,
        settles_accrual: bool,
        day_counter: DayCounter,
    ) -> Res<Self> {
        use RpaUnderlyingCashflow::*;
        ensure!(
            fixed_dates.len() >= 2 && float_dates.len() >= 2 && fee_dates.len() >= 2,
            Inv("vanilla swap RPA schedules require at least two dates")
        );
        let mk_fix = |w: &[Date]| FixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            payment_date: w[1],
            notional,
            rate: fixed_rate,
            accrual_fraction: yf(&day_counter, w[0], w[1]),
        };
        let mk_flt = |w: &[Date]| FloatingCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            payment_date: w[1],
            notional,
            gearing: T::one(),
            spread: float_spread,
            accrual_fraction: yf(&day_counter, w[0], w[1]),
            known_fixing: None,
        };
        Ok(Self {
            underlying_legs: vec![
                RpaUnderlyingLeg {
                    is_payer: underlying_is_payer,
                    cashflows: fixed_dates.windows(2).map(mk_fix).collect(),
                },
                RpaUnderlyingLeg {
                    is_payer: !underlying_is_payer,
                    cashflows: float_dates.windows(2).map(mk_flt).collect(),
                },
            ],
            protection_fee_coupons: make_fee_coupons(
                fee_dates,
                notional,
                running_fee_rate,
                &day_counter,
            ),
            upfront_fee: None,
            protection_fee_payer,
            participation_rate,
            recovery_rate,
            protection_start,
            protection_end,
            settles_accrual,
            exercise: None,
            naked_option: false,
        })
    }
}

/// Complete valuation breakdown for a Swap RPA or Treasury-Lock RPA.
#[derive(Clone, Debug, PartialEq)]
pub struct RpaValuation<T: Real = f64> {
    pub npv: T,
    pub protection_leg_npv: T,
    pub fee_leg_npv: T,
    pub scheduled_fee_npv: T,
    pub accrual_on_default_npv: T,
    pub upfront_fee_npv: T,
    pub risky_fee_annuity: T,
    pub fair_fee_rate: Option<T>,
    pub monitoring_grid_times: Vec<f64>,
    pub option_pvs: Vec<T>,
    pub interval_default_probs: Vec<T>,
}

fn finalize_rpa<T: Real>(
    fee_payer: bool,
    prot: T,
    [sched, acc, upf, ann]: [T; 4],
    (grid, opts, dps): (Vec<f64>, Vec<T>, Vec<T>),
) -> Res<RpaValuation<T>> {
    let fee = sched + acc + upf;
    let npv = if fee_payer { prot - fee } else { fee - prot };
    let fair = (ann.val() > 0.0).then(|| (prot - upf) / ann);
    ensure!(
        all_ok(&[npv, prot, fee, sched, acc, upf, ann])
            && fair.is_none_or(|r| r.all_lanes_finite()),
        NonFin("non-finite RPA valuation result")
    );
    Ok(RpaValuation {
        npv,
        protection_leg_npv: prot,
        fee_leg_npv: fee,
        scheduled_fee_npv: sched,
        accrual_on_default_npv: acc,
        upfront_fee_npv: upf,
        risky_fee_annuity: ann,
        fair_fee_rate: fair,
        monitoring_grid_times: grid,
        option_pvs: opts,
        interval_default_probs: dps,
    })
}

type RpaFeeInputs<'a, T> = (Date, &'a [RpaFeeCoupon<T>], Option<(Date, T)>, bool);

fn price_rpa_fees<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    C: DefaultProbabilityTermStructure<T> + ?Sized,
>(
    (as_of, coupons, upfront, settles_accrual): RpaFeeInputs<'_, T>,
    (disc, cred, dc): (&D, &C, &DayCounter),
) -> Res<[T; 4]> {
    let (mut sched, mut acc, mut ann) = (T::zero(), T::zero(), T::zero());
    for c in coupons {
        ensure!(
            ok_nonneg(c.notional)
                && c.fee_rate.all_lanes_finite()
                && c.accrual_end > c.accrual_start,
            Inv("invalid RPA fee coupon")
        );
        if c.payment_date <= as_of {
            continue;
        }
        let tp = curve_time(dc, as_of, c.payment_date);
        let us = c.notional
            * yf(&c.day_counter, c.accrual_start, c.accrual_end)
            * checked_df(disc, tp)?
            * checked_surv(cred, tp)?;
        sched += us * c.fee_rate;
        ann += us;
        if settles_accrual && c.accrual_start.max(as_of) < c.accrual_end {
            let es = c.accrual_start.max(as_of);
            let m = mid_date(es, c.accrual_end);
            let ua = c.notional
                * yf(&c.day_counter, c.accrual_start, m)
                * checked_df(disc, curve_time(dc, as_of, m))?
                * checked_dp(
                    cred,
                    curve_time(dc, as_of, es),
                    curve_time(dc, as_of, c.accrual_end),
                )?;
            acc += ua * c.fee_rate;
            ann += ua;
        }
    }
    let mut upf = T::zero();
    if let Some((ud, ua)) = upfront {
        ensure!(ua.all_lanes_finite(), Inv("non-finite upfront fee"));
        if ud >= as_of {
            let tu = curve_time(dc, as_of, ud);
            let su = if tu > 0.0 {
                checked_surv(cred, tu)?
            } else {
                T::one()
            };
            upf = ua * checked_df(disc, tu)? * su;
        }
    }
    Ok([sched, acc, upf, ann])
}

fn build_rpa_grid<T: Real>(
    as_of: Date,
    rpa: &RiskParticipationAgreement<T>,
    max_gap: Option<u32>,
) -> Res<Vec<Date>> {
    let (s, pe) = (rpa.protection_start.max(as_of), rpa.protection_end);
    if pe <= s {
        return Ok(Vec::new());
    }
    let mut dates = vec![s, pe];
    for cf in rpa.underlying_legs.iter().flat_map(|l| &l.cashflows) {
        let (payment, end) = cf.dates();
        dates.extend([payment, end].into_iter().filter(|&d| d > s && d < pe));
    }
    if let Some(ex) = rpa.exercise
        && ex.exercise_date > s
        && ex.exercise_date < pe
    {
        dates.push(ex.exercise_date);
    }
    dates.sort();
    dates.dedup();
    if let Some(gap) = max_gap {
        ensure!(gap > 0, Inv("max_gap_days must be >= 1"));
        ensure!(i32::try_from(gap).is_ok(), Inv("max_gap_days overflow"));
        let mut budget = MAX_SCHEDULE_PERIODS;
        while dates
            .windows(2)
            .any(|w| w[1].days().abs_diff(w[0].days()) > gap)
        {
            let mut refined = Vec::with_capacity(dates.len() + dates.len().min(budget));
            for w in dates.windows(2) {
                refined.push(w[0]);
                if w[1].days().abs_diff(w[0].days()) > gap {
                    budget = budget
                        .checked_sub(1)
                        .ok_or(Inv("too many RPA monitoring dates"))?;
                    refined.push(mid_date(w[0], w[1]));
                }
            }
            refined.push(pe);
            dates = refined;
        }
    }
    Ok(dates)
}

struct SwapEnv<'a, T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized> {
    as_of: Date,
    legs: &'a [RpaUnderlyingLeg<T>],
    disc: &'a D,
    fwd: &'a F,
    dc: &'a DayCounter,
}

impl<T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>
    SwapEnv<'_, T, D, F>
{
    fn terms(&self, t_exp: f64, hw: Option<(T, T)>) -> Res<(Vec<HwTerm<T>>, T, T)> {
        use RpaUnderlyingCashflow::*;
        let sx = hw.map_or(T::zero(), |(a, s)| hw_sigma_x(a, s, t_exp));
        let sig = |tk: f64| hw.map_or(T::zero(), |(a, _)| hw_b(a, tk - t_exp) * sx);
        let (mut terms, mut ann_terms) = (Vec::new(), Vec::new());
        for leg in self.legs {
            let sgn = if leg.is_payer { -T::one() } else { T::one() };
            for cf in &leg.cashflows {
                let tp = curve_time(self.dc, self.as_of, cf.dates().0);
                if tp <= t_exp + 1e-12 {
                    continue;
                }
                let dfp = checked_df(self.disc, tp)?;
                match *cf {
                    FixedCoupon {
                        accrual_start: s,
                        accrual_end: e,
                        notional: n,
                        rate: r,
                        accrual_fraction: af,
                        ..
                    } => {
                        ensure!(
                            e > s && n.all_lanes_finite() && r.all_lanes_finite() && af.is_finite(),
                            Inv("invalid fixed swap coupon")
                        );
                        let c = sgn * n * r * af * dfp;
                        let a_cf = n * af * dfp;
                        terms.push((tp, c, sig(tp)));
                        ann_terms.push((tp, -sgn * a_cf, ()));
                    }
                    FloatingCoupon {
                        accrual_start: s,
                        accrual_end: e,
                        notional: n,
                        gearing: g,
                        spread: sp,
                        accrual_fraction: af,
                        known_fixing: kf,
                        ..
                    } => {
                        ensure!(
                            e > s
                                && n.all_lanes_finite()
                                && g.all_lanes_finite()
                                && sp.all_lanes_finite()
                                && af.is_finite(),
                            Inv("invalid floating swap coupon")
                        );
                        if let Some(fix) = kf {
                            ensure!(fix.all_lanes_finite(), Inv("non-finite floating fixing"));
                            let c = sgn * n * (g * fix + sp) * af * dfp;
                            terms.push((tp, c, sig(tp)));
                        } else if g.val() == 0. && !g.has_nonzero_derivative_lanes() {
                            terms.push((tp, sgn * n * sp * af * dfp, sig(tp)));
                        } else {
                            ensure!(
                                e >= self.as_of,
                                Inv("missing realized floating coupon fixing")
                            );
                            let (ts, te) = (
                                curve_time(self.dc, self.as_of, s),
                                curve_time(self.dc, self.as_of, e),
                            );
                            let r = checked_df(self.fwd, ts.max(0.0))?
                                / checked_df(self.fwd, te.max(0.0))?;
                            let (cs, ce) = (sgn * n * g * r * dfp, sgn * n * (sp * af - g) * dfp);
                            let tse = ts.max(t_exp);
                            terms.push((tse, cs, sig(tse)));
                            terms.push((tp, ce, sig(tp)));
                        }
                    }
                    Simple { amount: a, .. } => {
                        ensure!(a.all_lanes_finite(), Inv("non-finite simple cashflow"));
                        let c = sgn * a * dfp;
                        terms.push((tp, c, sig(tp)));
                    }
                }
            }
        }
        let terms = coalesce_hw_terms(terms);
        let sum = |rows: &[(f64, T, T)]| {
            let mut s = OrderedSum::default();
            for &(_, v, _) in rows {
                s.add(v);
            }
            s.value()
        };
        let fpv = sum(&terms);
        let mut ann = OrderedSum::default();
        for (_, v, _) in coalesce(ann_terms) {
            ann.add(v);
        }
        let ann_s = ann.value();
        Ok((terms, fpv, ann_s))
    }

    fn exercise_hw(&self, t_exp: f64, ex: RpaEuropeanExercise<T>, a: T, sig: T) -> Res<T> {
        let t_ex = curve_time(self.dc, self.as_of, ex.exercise_date);
        if t_exp >= t_ex - 1e-12 {
            let (t, _, _) = self.terms(t_exp, Some((a, sig)))?;
            return eval_jamshidian_positive_part(&t);
        }
        let ls = if ex.is_long { T::one() } else { -T::one() };
        let reb_zero = ex.rebate.val() == 0.0 && !ex.rebate.has_nonzero_derivative_lanes();
        let (swap_t, _, _) = self.terms(t_exp, Some((a, sig)))?;
        let (ex_t0, _, _) = self.terms(t_ex, Some((a, sig)))?;
        let df_ex = checked_df(self.disc, t_ex)?;
        let (sxe, sxr) = (
            hw_sigma_x(a, sig, t_exp),
            hw_sigma_x(a, sig, (t_ex - t_exp).max(0.0)),
        );
        let eval_z1 = |z1: f64| -> Res<T> {
            let sv = swap_t.iter().fold(T::zero(), |acc, &(_, c, s)| {
                acc + c * (-s * z1 - s * s * 0.5).exp()
            });
            let mut cond = Vec::with_capacity(ex_t0.len() + 1);
            for &(tk, c0, _) in &ex_t0 {
                let sk = hw_b(a, tk - t_exp) * sxe;
                cond.push((
                    tk,
                    -ls * c0 * (-sk * z1 - sk * sk * 0.5).exp(),
                    hw_b(a, tk - t_ex) * sxr,
                ));
            }
            if !reb_zero {
                let sex = hw_b(a, t_ex - t_exp) * sxe;
                cond.push((
                    t_ex,
                    ex.rebate * df_ex * (-sex * z1 - sex * sex * 0.5).exp(),
                    T::zero(),
                ));
            }
            Ok(sv + ls * eval_jamshidian_positive_part(&coalesce_hw_terms(cond))?)
        };
        if sig.val() == 0.0 || t_exp <= 0.0 {
            return Ok(eval_z1(0.0)?.max_val(T::zero()));
        }
        let gh = probabilist_gauss_hermite(24).map_err(|e| Solv(e.to_string()))?;
        gh.nodes()
            .iter()
            .zip(gh.weights())
            .try_fold(T::zero(), |acc, (&z, &w)| {
                Ok(acc + eval_z1(z)?.max_val(T::zero()) * w)
            })
    }

    fn exercise_bachelier(&self, t_exp: f64, ex: RpaEuropeanExercise<T>, normal_vol: T) -> Res<T> {
        let t_ex = curve_time(self.dc, self.as_of, ex.exercise_date);
        let te = t_exp.max(0.0);
        if t_exp >= t_ex - 1e-12 {
            let (_, fpv, ann_s) = self.terms(te, None)?;
            return Ok(bachelier_call_zero_strike(
                fpv,
                ann_s.abs() * normal_vol * te.sqrt(),
            ));
        }

        let (_, fpv_exp, a1) = self.terms(te, None)?;
        let (_, fpv_ex, a2) = self.terms(t_ex, None)?;
        let reb_pv = ex.rebate * checked_df(self.disc, t_ex)?;
        let ls = if ex.is_long { T::one() } else { -T::one() };
        let ls_f = if ex.is_long { 1.0 } else { -1.0 };

        let s1 = normal_vol * te.sqrt();
        let s2 = normal_vol * (t_ex - te).max(0.0).sqrt();
        let (a1_s1, a2_s1, std2) = (a1 * s1, a2 * s1, a2.abs() * s2);

        if normal_vol.val() == 0.0 || te <= 0.0 || (a1_s1.val() == 0.0 && a2_s1.val() == 0.0) {
            let opt = bachelier_call_zero_strike(-ls * fpv_ex + reb_pv, std2);
            return Ok((fpv_exp + ls * opt).max_val(T::zero()));
        }
        if std2.val() <= 0.0 || a2_s1.val() == 0.0 {
            let opt = bachelier_call_zero_strike(-ls * fpv_ex + reb_pv, std2);
            return Ok(bachelier_call_zero_strike(fpv_exp + ls * opt, a1_s1.abs()));
        }

        let eval_h = |z: T| -> T {
            let sv = fpv_exp + a1_s1 * z;
            let cm = -ls * (fpv_ex + a2_s1 * z) + reb_pv;
            sv + ls * bachelier_call_zero_strike(cm, std2)
        };
        let (fpv1_v, fpv2_v, reb_v) = (fpv_exp.val(), fpv_ex.val(), reb_pv.val());
        let (a1s1_v, a2s1_v, std2_v) = (a1_s1.val(), a2_s1.val(), std2.val());
        let h_f64 = |z: f64| -> f64 {
            let sv = fpv1_v + a1s1_v * z;
            let cm = -ls_f * (fpv2_v + a2s1_v * z) + reb_v;
            sv + ls_f * bachelier_call_zero_strike(cm, std2_v)
        };
        let hp_f64 = |z: f64| -> f64 {
            let d = (-ls_f * (fpv2_v + a2s1_v * z) + reb_v) / std2_v;
            let cdf = if d > 38.0 {
                1.0
            } else if d < -38.0 {
                0.0
            } else {
                d.norm_cdf()
            };
            a1s1_v - a2s1_v * cdf
        };

        let z_max = 9.0_f64;
        let mut brackets: Vec<(f64, f64)> = Vec::with_capacity(2);
        if hp_f64(-z_max) * hp_f64(z_max) < 0.0 {
            let z_ext =
                brent_solve(hp_f64, -z_max, z_max, 1e-13, 200).map_err(|e| Solv(e.to_string()))?;
            brackets.push((-z_max, z_ext));
            brackets.push((z_ext, z_max));
        } else {
            brackets.push((-z_max, z_max));
        }

        let mut knots: Vec<(f64, T)> = Vec::with_capacity(4);
        knots.push((-z_max, T::from_f64(-z_max)));
        for &(l, r) in &brackets {
            let (hl, hr) = (h_f64(l), h_f64(r));
            if (hl > 0.0 && hr < 0.0) || (hl < 0.0 && hr > 0.0) {
                let zs = brent_solve(h_f64, l, r, 1e-14, 200).map_err(|e| Solv(e.to_string()))?;
                let zt = try_ift_lift_1d_iterated(zs, hp_f64(zs), eval_h)
                    .map_err(|e| Solv(e.to_string()))?;
                knots.push((zs, zt));
            }
        }
        knots.push((z_max, T::from_f64(z_max)));

        let gl = gauss_legendre(32);
        let z_opt = (ls_f * reb_v - fpv2_v) / a2s1_v;
        let w_opt = (std2_v / a2s1_v.abs()).abs();
        let mut opt_splits = [z_opt - 4.0 * w_opt, z_opt, z_opt + 4.0 * w_opt];
        opt_splits.sort_by(f64::total_cmp);

        let mut total = T::zero();
        for seg in knots.windows(2) {
            let ((a_f, a_t), (b_f, b_t)) = (seg[0], seg[1]);
            let span = b_f - a_f;
            if span <= 1e-14 {
                continue;
            }
            if h_f64(a_f + 0.5 * span) <= 0.0 && h_f64(a_f + 0.25 * span) <= 0.0 {
                continue;
            }
            let mut panels: Vec<T> = Vec::with_capacity(5);
            panels.push(a_t);
            let mut prev_f = a_f;
            for m in opt_splits {
                if m.is_finite() && m > prev_f + 1e-9 && m < b_f - 1e-9 {
                    panels.push(T::from_f64(m));
                    prev_f = m;
                }
            }
            panels.push(b_t);

            for p in panels.windows(2) {
                let (half, mid) = ((p[1] - p[0]) * 0.5, (p[0] + p[1]) * 0.5);
                for (&xi, &wi) in gl.nodes().iter().zip(gl.weights()) {
                    let z = mid + half * xi;
                    let phi = (-z * z * 0.5).exp() * INV_SQRT_2PI;
                    total += eval_h(z) * phi * half * wi;
                }
            }
        }
        Ok(total)
    }
}

/// Price a [`RiskParticipationAgreement`] under Hull-White 1F (exact Jamshidian) or
/// Bachelier normal-vol option representation with full `<T: Real>` AD and tape rollback safety.
pub fn try_price_rpa<T, D, F, C>(
    rpa: &RiskParticipationAgreement<T>,
    discount: &D,
    forward: &F,
    credit: &C,
    model: &RpaModel<T>,
    config: &RpaEngineConfig,
) -> Res<RpaValuation<T>>
where
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
    C: DefaultProbabilityTermStructure<T> + ?Sized,
{
    TapeScope::rollback_on_err(|| {
        let as_of = discount.reference_date();
        ensure!(
            credit.reference_date() == as_of && forward.reference_date() == as_of,
            Inv("discount, forward, and credit reference dates must match")
        );
        ensure!(
            !rpa.underlying_legs.is_empty()
                && rpa.exercise.is_none_or(|ex| ex.rebate.all_lanes_finite()),
            Inv("invalid RPA contract parameters")
        );
        validate_rpa_common(
            (rpa.participation_rate, rpa.recovery_rate),
            (rpa.protection_start, rpa.protection_end),
            model,
        )?;
        let dc = &config.day_counter;
        let fees = price_rpa_fees(
            (
                as_of,
                &rpa.protection_fee_coupons,
                rpa.upfront_fee,
                rpa.settles_accrual,
            ),
            (discount, credit, dc),
        )?;
        let gdates = build_rpa_grid(as_of, rpa, config.max_gap_days)?;
        let gtimes: Vec<f64> = gdates.iter().map(|&d| curve_time(dc, as_of, d)).collect();
        let env = SwapEnv {
            as_of,
            legs: &rpa.underlying_legs,
            disc: discount,
            fwd: forward,
            dc,
        };

        // Before exercise the time-zero value of a standalone long option is
        // constant. A default in an interval starting at exercise sees no option.
        let mut naked = (0., T::zero());
        if rpa.naked_option
            && let Some(ex) = rpa.exercise.filter(|ex| ex.is_long)
        {
            let t = curve_time(dc, as_of, ex.exercise_date);
            if gtimes.first().is_some_and(|&start| start < t) {
                let rebate = ex.rebate * checked_df(discount, t)?;
                let value = match *model {
                    RpaModel::HullWhite1F {
                        mean_reversion,
                        volatility,
                    } => {
                        let (mut terms, _, _) = env.terms(t, Some((mean_reversion, volatility)))?;
                        terms.push((t, rebate, T::zero()));
                        eval_jamshidian_positive_part(&coalesce_hw_terms(terms))?
                    }
                    RpaModel::BachelierNormal { normal_vol } => {
                        let (_, fpv, ann_s) = env.terms(t, None)?;
                        bachelier_call_zero_strike(
                            fpv + rebate,
                            ann_s.abs() * normal_vol * t.sqrt(),
                        )
                    }
                };
                naked = (t, value);
            }
        }
        let (mut opt_pvs, mut int_dps, mut ee_sum) = (Vec::new(), Vec::new(), T::zero());
        for w in gtimes.windows(2) {
            let t_exp = match config.expiry_position {
                RpaOptionExpiryPosition::Mid => 0.5 * (w[0] + w[1]),
                RpaOptionExpiryPosition::Left => w[0],
            };
            let dp = checked_dp(credit, w[0], w[1])?;
            let v_opt = if rpa.naked_option {
                if w[0] < naked.0 { naked.1 } else { T::zero() }
            } else {
                match *model {
                    RpaModel::HullWhite1F {
                        mean_reversion: a,
                        volatility: v,
                    } => match rpa.exercise {
                        Some(ex) => env.exercise_hw(t_exp, ex, a, v)?,
                        None => eval_jamshidian_positive_part(&env.terms(t_exp, Some((a, v)))?.0)?,
                    },
                    RpaModel::BachelierNormal { normal_vol } => match rpa.exercise {
                        Some(ex) => env.exercise_bachelier(t_exp, ex, normal_vol)?,
                        None => {
                            let te = t_exp.max(0.);
                            let (_, fpv, ann_s) = env.terms(te, None)?;
                            bachelier_call_zero_strike(fpv, ann_s.abs() * normal_vol * te.sqrt())
                        }
                    },
                }
            };
            ensure!(
                v_opt.all_lanes_finite(),
                NonFin("non-finite RPA option exposure")
            );
            ee_sum += dp * v_opt;
            opt_pvs.push(v_opt);
            int_dps.push(dp);
        }
        let prot = rpa.participation_rate * (T::one() - rpa.recovery_rate) * ee_sum;
        finalize_rpa(
            rpa.protection_fee_payer,
            prot,
            fees,
            (gtimes, opt_pvs, int_dps),
        )
    })
}

/// Convenience single-curve wrapper for [`try_price_rpa`].
pub fn try_price_rpa_single_curve<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    C: DefaultProbabilityTermStructure<T> + ?Sized,
>(
    rpa: &RiskParticipationAgreement<T>,
    discount: &D,
    credit: &C,
    model: &RpaModel<T>,
    config: &RpaEngineConfig,
) -> Res<RpaValuation<T>> {
    try_price_rpa(rpa, discount, discount, credit, model, config)
}

// --- 1B. Treasury-Lock Risk Participation Agreement (`TreasuryLockRpa`) ---

/// QuantExt-aligned Risk Participation Agreement on a Treasury Lock (`RiskParticipationAgreementTLock`).
#[derive(Clone, Debug, PartialEq)]
pub struct TreasuryLockRpa<T: Real = f64> {
    pub bond_notional: T,
    pub bond_coupon_rate: T,
    pub bond_coupon_dates: Vec<Date>,
    pub bond_accrual_fractions: Vec<f64>,
    pub bond_compounding_frequency: u32,
    pub bond_accrued_at_termination: f64,
    pub payer: bool,
    pub reference_rate: T,
    pub termination_date: Date,
    pub payment_date: Date,
    pub protection_fee_coupons: Vec<RpaFeeCoupon<T>>,
    pub upfront_fee: Option<(Date, T)>,
    pub protection_fee_payer: bool,
    pub participation_rate: T,
    pub recovery_rate: T,
    pub protection_start: Date,
    pub protection_end: Date,
    pub settles_accrual: bool,
}

impl<T: Real> TreasuryLockRpa<T> {
    /// Construct a Treasury-Lock RPA with up to one million semiannual bond coupons.
    #[allow(clippy::too_many_arguments)]
    pub fn from_semiannual_treasury(
        bond_notional: T,
        bond_coupon_rate: T,
        bond_tenor_years: u32,
        payer: bool,
        reference_rate: T,
        termination_date: Date,
        payment_date: Date,
        fee_dates: &[Date],
        running_fee_rate: T,
        protection_fee_payer: bool,
        participation_rate: T,
        recovery_rate: T,
        protection_start: Date,
        protection_end: Date,
        settles_accrual: bool,
        day_counter: DayCounter,
    ) -> Res<Self> {
        ensure!(
            bond_tenor_years > 0
                && bond_tenor_years as usize <= MAX_SCHEDULE_PERIODS / 2
                && fee_dates.len() >= 2
                && is_inc(fee_dates),
            Inv("invalid Treasury-Lock bond tenor or fee schedule")
        );
        let (mut dates, mut alphas, mut prev) = (Vec::new(), Vec::new(), termination_date);
        let cal = ql_time::BitsetCalendar::null_calendar();
        for k in 1..=bond_tenor_years * 2 {
            let d = cal
                .try_advance(
                    termination_date,
                    ql_time::Period::Months((k * 6) as i32),
                    ql_time::BusinessDayConvention::Unadjusted,
                    false,
                )
                .map_err(|_| Inv("Treasury-Lock coupon date out of range"))?;
            alphas.push(yf(&day_counter, prev, d));
            dates.push(d);
            prev = d;
        }
        Ok(Self {
            bond_notional,
            bond_coupon_rate,
            bond_coupon_dates: dates,
            bond_accrual_fractions: alphas,
            bond_compounding_frequency: 2,
            bond_accrued_at_termination: 0.0,
            payer,
            reference_rate,
            termination_date,
            payment_date,
            protection_fee_coupons: make_fee_coupons(
                fee_dates,
                bond_notional,
                running_fee_rate,
                &day_counter,
            ),
            upfront_fee: None,
            protection_fee_payer,
            participation_rate,
            recovery_rate,
            protection_start,
            protection_end,
            settles_accrual,
        })
    }
}

struct TLockCtx<'a, T: Real> {
    taus: &'a [f64],
    cfs: Vec<T>,
    tsy_dfs: Vec<T>,
    b_ks: Vec<T>,
    s: [T; 5], // [b_pay, var_term, fwd_pay_ratio, dir_notional, reference_rate]
    accrued: f64,
    freq: u32,
}

impl<T: Real> TLockCtx<'_, T> {
    fn detached<U: Real>(&self) -> TLockCtx<'_, U> {
        let c = |x: T| U::from_f64(x.val());
        TLockCtx {
            taus: self.taus,
            cfs: self.cfs.iter().copied().map(c).collect(),
            tsy_dfs: self.tsy_dfs.iter().copied().map(c).collect(),
            b_ks: self.b_ks.iter().copied().map(c).collect(),
            s: self.s.map(c),
            accrued: self.accrued,
            freq: self.freq,
        }
    }

    fn payoff(&self, y: T) -> Res<T> {
        let [b_pay, var_t, pay_r, dir_n, ref_r] = self.s;
        let dirty = self
            .cfs
            .iter()
            .zip(&self.tsy_dfs)
            .zip(&self.b_ks)
            .fold(T::zero(), |a, ((&c, &d), &bk)| {
                a + c * d * (-bk * y - bk * bk * var_t * 0.5).exp()
            });
        let (y_b, dv01) =
            solve_bond_yield_and_dv01(self.taus, &self.cfs, dirty, self.accrued, self.freq)?;
        Ok(dir_n * (ref_r - y_b) * dv01 * pay_r * (-b_pay * y - b_pay * b_pay * var_t * 0.5).exp())
    }

    fn expected_z1(&self, z1: T, sig1: T, sig2: T, gh_n: &[f64], gh_w: &[f64]) -> Res<T> {
        if sig2.val() <= 1e-14 {
            return self.payoff(sig1 * z1);
        }
        gh_n.iter()
            .zip(gh_w)
            .try_fold(T::zero(), |acc, (&z2, &w2)| {
                Ok(acc + self.payoff(sig1 * z1 + sig2 * z2)? * w2)
            })
    }
}

fn integrate_pos_monotone<T: Real>(
    mut f_t: impl FnMut(T) -> Res<T>,
    f_scalar: impl Fn(f64) -> Res<f64>,
    slope: impl FnOnce(f64) -> Res<f64>,
    gl_x: &[f64],
    gl_w: &[f64],
) -> Res<T> {
    let z_max = 8.5_f64;
    let (h_lo, h_hi) = (f_scalar(-z_max)?, f_scalar(z_max)?);
    if h_lo <= 0.0 && h_hi <= 0.0 {
        return Ok(T::zero());
    }
    let (a_z, b_z) = if h_lo >= 0.0 && h_hi >= 0.0 {
        (T::from_f64(-z_max), T::from_f64(z_max))
    } else {
        let z_star = try_brent_solve(f_scalar, -z_max, z_max, 1e-12, 100, |e| Solv(e.to_string()))?;
        let z_t = if T::derivative_order() == 0 {
            T::from_f64(z_star)
        } else {
            try_ift_lift_1d_fallible(
                z_star,
                slope(z_star)?,
                |z| {
                    let f = f_t(z)?;
                    Ok(f - f.val())
                },
                |e| Solv(e.to_string()),
            )?
        };
        if h_hi > h_lo {
            (z_t, T::from_f64(z_max))
        } else {
            (T::from_f64(-z_max), z_t)
        }
    };
    if b_z.val() <= a_z.val() {
        return Ok(T::zero());
    }
    let (half, mid) = ((b_z - a_z) * 0.5, (a_z + b_z) * 0.5);
    gl_x.iter()
        .zip(gl_w)
        .try_fold(T::zero(), |acc, (&xi, &wi)| {
            let z = mid + half * xi;
            let hz = f_t(z)?;
            let phi = (-z * z * 0.5).exp() * INV_SQRT_2PI;
            Ok(acc + hz * phi * half * wi)
        })
}

/// Price a [`TreasuryLockRpa`] under Hull-White 1F (exact `Q^{T_term}` conditional expectation
/// with root-split Gauss-Legendre + inner Gauss-Hermite) or Bachelier normal yield volatility.
/// At most one million uniform monitoring intervals may be generated.
pub fn try_price_treasury_lock_rpa<T, D, Y, C>(
    tlock: &TreasuryLockRpa<T>,
    discount: &D,
    treasury: &Y,
    credit: &C,
    model: &RpaModel<T>,
    time_steps_per_year: usize,
    day_counter: DayCounter,
) -> Res<RpaValuation<T>>
where
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    Y: YieldTermStructure<T> + ?Sized,
    C: DefaultProbabilityTermStructure<T> + ?Sized,
{
    TapeScope::rollback_on_err(|| {
        let as_of = discount.reference_date();
        ensure!(
            credit.reference_date() == as_of && treasury.reference_date() == as_of,
            Inv("discount, treasury, and credit reference dates must match")
        );
        ensure!(
            ok_pos(tlock.bond_notional)
                && all_ok(&[tlock.bond_coupon_rate, tlock.reference_rate])
                && tlock.payment_date >= tlock.termination_date
                && !tlock.bond_coupon_dates.is_empty()
                && tlock.bond_coupon_dates.len() == tlock.bond_accrual_fractions.len()
                && tlock.bond_compounding_frequency > 0
                && tlock.bond_accrued_at_termination.is_finite()
                && tlock.bond_accrued_at_termination >= 0.0
                && tlock.bond_coupon_dates[0] > tlock.termination_date
                && is_inc(&tlock.bond_coupon_dates)
                && tlock
                    .bond_accrual_fractions
                    .iter()
                    .all(|a| a.is_finite() && *a > 0.0),
            Inv("invalid Treasury-Lock RPA parameters")
        );
        validate_rpa_common(
            (tlock.participation_rate, tlock.recovery_rate),
            (tlock.protection_start, tlock.protection_end),
            model,
        )?;
        let dc = &day_counter;
        let fees = price_rpa_fees(
            (
                as_of,
                &tlock.protection_fee_coupons,
                tlock.upfront_fee,
                tlock.settles_accrual,
            ),
            (discount, credit, dc),
        )?;
        let t_ps = curve_time(dc, as_of, tlock.protection_start.max(as_of)).max(0.0);
        let (t_term, t_pay) = (
            curve_time(dc, as_of, tlock.termination_date),
            curve_time(dc, as_of, tlock.payment_date),
        );
        let t_hor = curve_time(dc, as_of, tlock.protection_end).min(t_pay);
        if t_hor <= t_ps || t_term < 0.0 {
            return finalize_rpa(
                tlock.protection_fee_payer,
                T::zero(),
                fees,
                (vec![], vec![], vec![]),
            );
        }

        let n_cpns = tlock.bond_coupon_dates.len();
        let (df_tsy_t, df_dsc_t, df_dsc_p) = (
            checked_df(treasury, t_term)?,
            checked_df(discount, t_term)?,
            checked_df(discount, t_pay)?,
        );
        let dir_not = if tlock.payer {
            -tlock.bond_notional
        } else {
            tlock.bond_notional
        };
        let (mut taus, mut cfs, mut fwd_tsy) = (Vec::new(), Vec::new(), Vec::new());
        for (i, (&d, &a)) in tlock
            .bond_coupon_dates
            .iter()
            .zip(&tlock.bond_accrual_fractions)
            .enumerate()
        {
            let tk = curve_time(dc, as_of, d);
            taus.push(tk - t_term);
            cfs.push(
                tlock.bond_coupon_rate * a + if i + 1 == n_cpns { T::one() } else { T::zero() },
            );
            fwd_tsy.push(checked_df(treasury, tk)? / df_tsy_t);
        }

        let n_st = ((time_steps_per_year.max(1) as f64) * (t_hor - t_ps))
            .round()
            .max(1.0) as usize;
        ensure!(
            n_st <= MAX_SCHEDULE_PERIODS,
            Inv("too many Treasury-Lock monitoring intervals")
        );
        let mut grid: Vec<f64> = (0..=n_st)
            .map(|k| t_ps + (k as f64 / n_st as f64) * (t_hor - t_ps))
            .collect();
        if t_term > t_ps + 1e-12 && t_term < t_hor - 1e-12 {
            grid.push(t_term);
            grid.sort_by(f64::total_cmp);
            grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        }

        let (mut opts, mut dps, mut ee) = (Vec::new(), Vec::new(), T::zero());
        match *model {
            RpaModel::BachelierNormal { normal_vol } => {
                let fwd_dirty = cfs
                    .iter()
                    .zip(&fwd_tsy)
                    .fold(T::zero(), |a, (&c, &r)| a + c * r);
                let (fy, fdv) = solve_bond_yield_and_dv01(
                    &taus,
                    &cfs,
                    fwd_dirty,
                    tlock.bond_accrued_at_termination,
                    tlock.bond_compounding_frequency,
                )?;
                let fwd_pv = dir_not * (tlock.reference_rate - fy) * fdv * df_dsc_p;
                let ddv = (tlock.bond_notional * fdv * df_dsc_p).abs();
                for w in grid.windows(2) {
                    let dp = checked_dp(credit, w[0], w[1])?;
                    let v = bachelier_call_zero_strike(
                        fwd_pv,
                        ddv * normal_vol * (0.5 * (w[0] + w[1])).min(t_term).max(0.0).sqrt(),
                    );
                    ee += dp * v;
                    opts.push(v);
                    dps.push(dp);
                }
            }
            RpaModel::HullWhite1F {
                mean_reversion: a,
                volatility: vol,
            } => {
                let b_ks: Vec<T> = taus.iter().map(|&tau| hw_b(a, tau)).collect();
                let sx_t = hw_sigma_x(a, vol, t_term);
                let s_vec = [
                    hw_b(a, t_pay - t_term),
                    sx_t * sx_t,
                    df_dsc_p / df_dsc_t,
                    dir_not,
                    tlock.reference_rate,
                ];
                let ctx = TLockCtx {
                    taus: &taus,
                    cfs,
                    tsy_dfs: fwd_tsy,
                    b_ks,
                    s: s_vec,
                    accrued: tlock.bond_accrued_at_termination,
                    freq: tlock.bond_compounding_frequency,
                };
                // Trial prices and the exercise slope must stay off the active tape.
                let ctx_f = ctx.detached::<f64>();
                let ctx_d = std::cell::LazyCell::new(|| ctx.detached::<Dual<1>>());
                let gh = probabilist_gauss_hermite(15).map_err(|e| Solv(e.to_string()))?;
                let gl = gauss_legendre(24);
                let (gh_n, gh_w, gl_x, gl_w) = (gh.nodes(), gh.weights(), gl.nodes(), gl.weights());
                for w in grid.windows(2) {
                    let t_eff = (0.5 * (w[0] + w[1])).min(t_term).max(0.0);
                    let dp = checked_dp(credit, w[0], w[1])?;
                    let v = if vol.val() == 0.0 || t_term == 0.0 {
                        (df_dsc_t * ctx.payoff(T::zero())?).max_val(T::zero())
                    } else {
                        let s1 = (-a * (t_term - t_eff)).exp() * hw_sigma_x(a, vol, t_eff);
                        let s2 = hw_sigma_x(a, vol, (t_term - t_eff).max(0.0));
                        if s1.val() <= 1e-14 {
                            (df_dsc_t * ctx.expected_z1(T::zero(), s1, s2, gh_n, gh_w)?)
                                .max_val(T::zero())
                        } else {
                            df_dsc_t
                                * integrate_pos_monotone(
                                    |z| ctx.expected_z1(z, s1, s2, gh_n, gh_w),
                                    |z| ctx_f.expected_z1(z, s1.val(), s2.val(), gh_n, gh_w),
                                    |z| {
                                        let d = ctx_d.expected_z1(
                                            Dual::variable(z, 0),
                                            Dual::from_value(s1.val()),
                                            Dual::from_value(s2.val()),
                                            gh_n,
                                            gh_w,
                                        )?;
                                        Ok(d.d[0])
                                    },
                                    gl_x,
                                    gl_w,
                                )?
                        }
                    };
                    ee += dp * v;
                    opts.push(v);
                    dps.push(dp);
                }
            }
        }
        let prot = tlock.participation_rate * (T::one() - tlock.recovery_rate) * ee;
        finalize_rpa(tlock.protection_fee_payer, prot, fees, (grid, opts, dps))
    })
}

// --- 2. Credit-Linked Swap (`CreditLinkedSwap`) ---

/// Leg payment behavior matching `QuantExt::CreditLinkedSwap::LegType`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClsLegType {
    IndependentPayments,
    ContingentPayments,
    DefaultPayments,
    RecoveryPayments,
}

/// Settlement timing of default/recovery payments (`QuantExt::CreditDefaultSwap::ProtectionPaymentTime`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProtectionPaymentTime {
    AtDefault,
    AtPeriodEnd,
    AtMaturity,
}

/// Single cashflow on a [`ClsLeg`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClsCashflow<T: Real = f64> {
    pub payment_date: Date,
    pub amount: T,
    pub accrual_period: Option<(Date, Date, DayCounter)>,
}

/// One leg of a [`CreditLinkedSwap`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClsLeg<T: Real = f64> {
    pub leg_type: ClsLegType,
    pub is_payer: bool,
    pub cashflows: Vec<ClsCashflow<T>>,
}

/// Multi-leg Credit-Linked Swap (`QuantExt::CreditLinkedSwap`).
#[derive(Clone, Debug, PartialEq)]
pub struct CreditLinkedSwap<T: Real = f64> {
    pub legs: Vec<ClsLeg<T>>,
    pub settles_accrual: bool,
    pub fixed_recovery_rate: Option<T>,
    pub default_payment_time: ProtectionPaymentTime,
}

impl<T: Real> CreditLinkedSwap<T> {
    /// Construct a CDS-equivalent two-leg CLS (`ContingentPayments` premium + `DefaultPayments` protection).
    #[allow(clippy::too_many_arguments)]
    pub fn from_vanilla_cds_schedule(
        schedule_dates: &[Date],
        notional: T,
        running_spread: T,
        recovery_rate: T,
        buyer_of_protection: bool,
        settles_accrual: bool,
        default_payment_time: ProtectionPaymentTime,
        coupon_day_counter: DayCounter,
    ) -> Res<Self> {
        if schedule_dates.len() < 2 || schedule_dates.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Inv(
                "CLS schedule requires at least two strictly increasing dates",
            ));
        }
        let mk = |w: &[Date], amt: T, ap: Option<(Date, Date, DayCounter)>| ClsCashflow {
            payment_date: w[1],
            amount: amt,
            accrual_period: ap,
        };
        Ok(Self {
            legs: vec![
                ClsLeg {
                    leg_type: ClsLegType::ContingentPayments,
                    is_payer: buyer_of_protection,
                    cashflows: schedule_dates
                        .windows(2)
                        .map(|w| {
                            mk(
                                w,
                                notional * running_spread * yf(&coupon_day_counter, w[0], w[1]),
                                Some((w[0], w[1], coupon_day_counter.clone())),
                            )
                        })
                        .collect(),
                },
                ClsLeg {
                    leg_type: ClsLegType::DefaultPayments,
                    is_payer: !buyer_of_protection,
                    cashflows: schedule_dates
                        .windows(2)
                        .map(|w| mk(w, notional, None))
                        .collect(),
                },
            ],
            settles_accrual,
            fixed_recovery_rate: Some(recovery_rate),
            default_payment_time,
        })
    }
}

/// Valuation breakdown matching `QuantExt::DiscountingCreditLinkedSwapEngine`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClsValuation<T: Real = f64> {
    pub npv: T,
    pub npv_independent: T,
    pub npv_contingent: T,
    pub npv_contingent_accruals: T,
    pub npv_default_payments: T,
    pub npv_recovery_payments: T,
    pub effective_recovery_rate: T,
}

fn build_cls_grid(mandatory: &[f64], steps_per_year: usize) -> Res<Vec<f64>> {
    if mandatory.is_empty() || steps_per_year == 0 {
        return Ok(std::iter::once(0.0)
            .chain(mandatory.iter().copied())
            .collect());
    }
    let mut budget = MAX_SCHEDULE_PERIODS;
    let last = *mandatory.last().unwrap();
    let dt_max = last / ((0.5 + steps_per_year as f64 * last) as usize).max(1) as f64;
    let (mut grid, mut begin) = (vec![0.0], 0.0);
    for &end in mandatory {
        if end > begin {
            let n = (((end - begin) / dt_max).round() as usize).max(1);
            budget = budget
                .checked_sub(n - 1)
                .ok_or(Inv("too many CLS monitoring intervals"))?;
            let dt = (end - begin) / n as f64;
            grid.extend((1..=n).map(|k| if k == n { end } else { begin + k as f64 * dt }));
            begin = end;
        }
    }
    Ok(grid)
}

/// Price a [`CreditLinkedSwap`] using `QuantExt::DiscountingCreditLinkedSwapEngine` conventions
/// with full `<T: Real>` IR + hazard AD and `TapeScope::rollback_on_err` safety.
/// Grid refinement may add up to one million points between mandatory dates.
pub fn try_price_credit_linked_swap<T, D, C>(
    cls: &CreditLinkedSwap<T>,
    discount: &D,
    credit: &C,
    market_recovery: T,
    time_steps_per_year: usize,
    day_counter: DayCounter,
) -> Res<ClsValuation<T>>
where
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    C: DefaultProbabilityTermStructure<T> + ?Sized,
{
    TapeScope::rollback_on_err(|| {
        let as_of = discount.reference_date();
        ensure!(
            credit.reference_date() == as_of,
            Inv("discount and credit reference dates must match")
        );
        let rr = cls.fixed_recovery_rate.unwrap_or(market_recovery);
        ensure!(
            ok_unit(rr),
            Inv("CLS recovery rate must be finite and in [0, 1]")
        );

        let dc = &day_counter;
        let [
            mut npv_ind,
            mut npv_cont,
            mut npv_acc,
            mut npv_def,
            mut npv_rec,
        ] = [OrderedSum::default(); 5];
        let (mut mat_d, mut raw_def, mut raw_rec) = (Date::MIN, Vec::new(), Vec::new());

        for leg in &cls.legs {
            let mult = if leg.is_payer { -T::one() } else { T::one() };
            for cf in &leg.cashflows {
                ensure!(
                    cf.amount.all_lanes_finite()
                        && cf.accrual_period.as_ref().is_none_or(|(s, e, _)| e > s),
                    Inv("invalid CLS cashflow")
                );
                mat_d = mat_d.max(cf.payment_date);
                if cf.payment_date <= as_of {
                    continue;
                }
                let tp = curve_time(dc, as_of, cf.payment_date);
                match leg.leg_type {
                    ClsLegType::IndependentPayments => {
                        npv_ind.add(mult * cf.amount * checked_df(discount, tp)?)
                    }
                    ClsLegType::ContingentPayments => {
                        npv_cont.add(
                            mult * cf.amount
                                * checked_df(discount, tp)?
                                * checked_surv(credit, tp)?,
                        );
                        if cls.settles_accrual
                            && let Some((s, e, ref adc)) = cf.accrual_period
                            && e > as_of
                        {
                            let (es, fa) = (s.max(as_of), yf(adc, s, e));
                            if es < e && fa > 0.0 {
                                let m = mid_date(es, e);
                                let pd = checked_dp(
                                    credit,
                                    curve_time(dc, as_of, es),
                                    curve_time(dc, as_of, e),
                                )?;
                                npv_acc.add(
                                    mult * cf.amount
                                        * (yf(adc, s, m) / fa)
                                        * pd
                                        * checked_df(discount, curve_time(dc, as_of, m))?,
                                );
                            }
                        }
                    }
                    ClsLegType::DefaultPayments => raw_def.push((tp, mult * cf.amount, ())),
                    ClsLegType::RecoveryPayments => raw_rec.push((tp, mult * cf.amount, ())),
                }
            }
        }

        let (def, rec) = (coalesce(raw_def), coalesce(raw_rec));
        let mut all_ts: Vec<_> = def.iter().chain(&rec).map(|p| p.0).collect();
        all_ts.sort_by(f64::total_cmp);
        all_ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(1.0));

        if !all_ts.is_empty() {
            let grid = build_cls_grid(&all_ts, time_steps_per_year)?;
            let lgd = T::one() - rr;
            let df_mat =
                if cls.default_payment_time == ProtectionPaymentTime::AtMaturity && mat_d > as_of {
                    checked_df(discount, curve_time(dc, as_of, mat_d))?
                } else {
                    T::one()
                };
            for w in grid.windows(2) {
                let pd = checked_dp(credit, w[0], w[1])?;
                let id = def.partition_point(|&(t, _, _)| t + 1e-12 < w[1]);
                let ir = rec.partition_point(|&(t, _, _)| t + 1e-12 < w[1]);
                let (df_d, df_r) = match cls.default_payment_time {
                    ProtectionPaymentTime::AtDefault => {
                        let df = checked_df(discount, 0.5 * (w[0] + w[1]))?;
                        (df, df)
                    }
                    ProtectionPaymentTime::AtPeriodEnd => (
                        def.get(id)
                            .map_or(Ok(T::zero()), |&(t, _, _)| checked_df(discount, t))?,
                        rec.get(ir)
                            .map_or(Ok(T::zero()), |&(t, _, _)| checked_df(discount, t))?,
                    ),
                    ProtectionPaymentTime::AtMaturity => (df_mat, df_mat),
                };
                if let Some(&(_, amount, _)) = def.get(id) {
                    npv_def.add(amount * pd * lgd * df_d);
                }
                if let Some(&(_, amount, _)) = rec.get(ir) {
                    npv_rec.add(amount * pd * rr * df_r);
                }
            }
        }

        let mut net = OrderedSum::default();
        let [npv_ind, npv_cont, npv_acc, npv_def, npv_rec] =
            [npv_ind, npv_cont, npv_acc, npv_def, npv_rec].map(|s| {
                let v = s.value();
                net.add(v);
                v
            });
        let npv = net.value();
        ensure!(
            all_ok(&[npv, npv_ind, npv_cont, npv_acc, npv_def, npv_rec, rr]),
            NonFin("non-finite CLS valuation")
        );
        Ok(ClsValuation {
            npv,
            npv_independent: npv_ind,
            npv_contingent: npv_cont,
            npv_contingent_accruals: npv_acc,
            npv_default_payments: npv_def,
            npv_recovery_payments: npv_rec,
            effective_recovery_rate: rr,
        })
    })
}

// --- 3. Collateralized Bond Obligation (`DatedCboSpec` & Waterfall MC Engine) ---

/// Fixed-rate risky bond constituent inside a CBO collateral pool.
#[derive(Clone, Debug, PartialEq)]
pub struct CboCollateralBond<T: Real = f64> {
    pub notional: T,
    pub coupon_rate: T,
    pub hazard_rate: T,
    pub survival_curve: Option<SurvivalProbabilityCurve<T>>,
    pub recovery_rate: T,
    pub factor_loading: T,
    pub payment_dates: Vec<Date>,
    pub accrual_fractions: Vec<f64>,
}

impl<T: Real> CboCollateralBond<T> {
    /// Construct a constant-hazard collateral bond aligned with a coupon schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn from_schedule(
        notional: T,
        coupon_rate: T,
        hazard_rate: T,
        recovery_rate: T,
        factor_loading: T,
        as_of: Date,
        payment_dates: Vec<Date>,
        day_counter: DayCounter,
    ) -> Res<Self> {
        ensure!(
            !payment_dates.is_empty() && payment_dates[0] > as_of && is_inc(&payment_dates),
            Inv("collateral bond payment dates must be strictly increasing after as_of")
        );
        let accrual_fractions = payment_dates
            .iter()
            .scan(as_of, |p, &d| {
                let a = yf(&day_counter, *p, d);
                *p = d;
                Some(a)
            })
            .collect();
        Ok(Self {
            notional,
            coupon_rate,
            hazard_rate,
            survival_curve: None,
            recovery_rate,
            factor_loading,
            payment_dates,
            accrual_fractions,
        })
    }
}

/// Tranche specification ordered from most Senior (`0`) down to Equity (`last`).
#[derive(Clone, Debug, PartialEq)]
pub struct CboTrancheSpec<T: Real = f64> {
    pub name: String,
    pub face_amount: T,
    pub coupon_rate: T,
    pub oc_ratio: Option<T>,
    pub ic_ratio: Option<T>,
}

/// Deterministic Philox Monte Carlo configuration for [`try_price_cbo_waterfall_mc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CboMcConfig {
    pub num_paths: usize,
    pub seed: u64,
    pub antithetic: bool,
}

impl Default for CboMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 4_096,
            seed: 0xC80C_A5AF_1000_0001,
            antithetic: true,
        }
    }
}

/// Dated Cashflow CBO specification matching `QuantExt::CBO` and `MonteCarloCBOEngine`.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCboSpec<T: Real = f64> {
    pub as_of: Date,
    /// Distribution dates through at least the last collateral maturity.
    pub payment_dates: Vec<Date>,
    pub day_counter: DayCounter,
    pub collateral_bonds: Vec<CboCollateralBond<T>>,
    pub tranches: Vec<CboTrancheSpec<T>>,
    pub senior_fee_rate: T,
    pub subordinated_fee_rate: T,
    pub equity_kicker: T,
}

/// Per-tranche valuation and loss analytics returned by [`try_price_cbo_waterfall_mc`].
#[derive(Clone, Debug, PartialEq)]
pub struct CboTrancheValuation<T: Real = f64> {
    pub name: String,
    pub face_amount: T,
    pub pv: T,
    pub interest_pv: T,
    pub principal_pv: T,
    pub expected_principal_loss: T,
    pub expected_loss_rate: T,
    pub risky_pv01: T,
    pub par_coupon_rate: Option<T>,
    pub fair_spread: Option<T>,
    pub pv_std_error: f64,
    pub oc_ic_diversion_received_pv: T,
}

/// Complete CBO waterfall valuation report including algebraic cashflow conservation.
#[derive(Clone, Debug, PartialEq)]
pub struct CboWaterfallReport<T: Real = f64> {
    pub collateral_pool_pv: T,
    pub collateral_pool_std_error: f64,
    pub tranches: Vec<CboTrancheValuation<T>>,
    pub senior_fee_pv: T,
    pub subordinated_fee_pv: T,
    pub total_fee_pv: T,
    pub conservation_error: T,
    pub expected_pool_loss: T,
    pub oc_breach_frequency: f64,
    pub ic_breach_frequency: f64,
}

fn sample_bond_default_time_f64<T: Real>(
    bond: &CboCollateralBond<T>,
    target_cum_h: f64,
) -> Option<f64> {
    if let Some(curve) = &bond.survival_curve {
        let (mut rem, mut left) = (target_cum_h, 0.0_f64);
        for (&right, &h) in curve.pillar_times.iter().zip(&curve.hazard_rates) {
            let hv = h.val();
            let seg = hv * (right - left);
            if hv > 0.0 && rem <= seg {
                return Some(left + rem / hv);
            }
            rem -= seg;
            left = right;
        }
        curve
            .hazard_rates
            .last()
            .map(|h| h.val())
            .filter(|&hv| hv > 0.0)
            .map(|hv| left + rem / hv)
    } else if bond.hazard_rate.val() > 0.0 {
        Some(target_cum_h / bond.hazard_rate.val())
    } else {
        None
    }
}

fn draw_cash<T: Real>(bkt: &mut T, claim: T) -> T {
    if bkt.val() <= 0.0 || claim.val() <= 0.0 {
        return T::zero();
    }
    if claim.val() >= bkt.val() {
        std::mem::replace(bkt, T::zero())
    } else {
        *bkt -= claim;
        claim
    }
}

fn validate_cbo_spec<T: Real>(spec: &DatedCboSpec<T>, ref_d: Date, cfg: &CboMcConfig) -> Res<()> {
    ensure!(
        ref_d == spec.as_of
            && !spec.payment_dates.is_empty()
            && spec.payment_dates[0] > spec.as_of
            && is_inc(&spec.payment_dates)
            && !spec.collateral_bonds.is_empty()
            && !spec.tranches.is_empty()
            && cfg.num_paths > 0
            && cfg
                .num_paths
                .checked_mul(spec.payment_dates.len())
                .is_some()
            && ok_nonneg(spec.senior_fee_rate)
            && ok_nonneg(spec.subordinated_fee_rate)
            && ok_unit(spec.equity_kicker),
        Inv("invalid CBO specification or MC configuration")
    );
    let final_date = spec.payment_dates.last().unwrap();
    for b in &spec.collateral_bonds {
        ensure!(
            ok_pos(b.notional)
                && b.coupon_rate.all_lanes_finite()
                && ok_nonneg(b.hazard_rate)
                && ok_unit(b.recovery_rate)
                && b.factor_loading.all_lanes_finite()
                && b.factor_loading.val().abs() < 1.0
                && b.payment_dates.last().is_some_and(|d| d <= final_date)
                && b.payment_dates.len() == b.accrual_fractions.len()
                && b.payment_dates[0] > spec.as_of
                && is_inc(&b.payment_dates)
                && b.accrual_fractions
                    .iter()
                    .all(|a| a.is_finite() && *a >= 0.0)
                && b.survival_curve
                    .as_ref()
                    .is_none_or(|c| c.reference_date == spec.as_of && c.validate_nodes().is_ok()),
            Inv("invalid CBO collateral bond")
        );
    }
    for tr in &spec.tranches {
        ensure!(
            ok_pos(tr.face_amount)
                && ok_nonneg(tr.coupon_rate)
                && tr.oc_ratio.is_none_or(ok_pos)
                && tr.ic_ratio.is_none_or(ok_pos),
            Inv("invalid CBO tranche specification")
        );
    }
    Ok(())
}

/// Per-tranche totals in order `[pv, int_pv, prin_pv, loss, pv01, div_pv]`.
type TrancheSums<T> = [T; 6];

fn run_cbo_waterfall_period<T: Real>(
    spec: &DatedCboSpec<T>,
    (dt, df_j, b_not): (f64, T, T),
    (mut i_cash, mut p_cash): (T, T),
    (bals, p_rates, p_tr): (&mut [T], &mut [T], &mut [TrancheSums<T>]),
) -> (T, T, bool, bool) {
    let n_tr = spec.tranches.len();
    let mut sr_fee = draw_cash(&mut i_cash, b_not * spec.senior_fee_rate * dt) * df_j;
    let net_int = i_cash;
    for k in 0..n_tr {
        p_rates[k] = spec.tranches[k].coupon_rate * dt;
        p_tr[k][4] += bals[k] * dt * df_j;
    }

    let (mut oc_hit, mut ic_hit) = (false, false);
    for k in 0..n_tr {
        p_tr[k][1] += draw_cash(&mut i_cash, bals[k] * p_rates[k]) * df_j;
        let tr = &spec.tranches[k];
        if tr.oc_ratio.is_none() && tr.ic_ratio.is_none() {
            continue;
        }
        let (mut cum_b, mut sr_int) = (bals[k], T::zero());
        for l in 0..k {
            cum_b += bals[l];
            sr_int += bals[l] * p_rates[l];
        }
        let mut cure = T::zero();
        if let Some(oc) = tr.oc_ratio {
            let ex = cum_b - b_not / oc;
            if ex.val() > 8. * f64::EPSILON * cum_b.val() {
                oc_hit = true;
                cure = cure.max_val(ex);
            }
        }
        if let Some(ic) = tr.ic_ratio {
            let allow = net_int / ic;
            let ex = if p_rates[k].val() > 0.0 {
                bals[k] - ((allow - sr_int) / p_rates[k]).max_val(T::zero())
            } else if sr_int.val() - allow.val() > 8. * f64::EPSILON * sr_int.val() {
                cum_b
            } else {
                T::zero()
            };
            if ex.val() > 8. * f64::EPSILON * cum_b.val() {
                ic_hit = true;
                cure = cure.max_val(ex);
            }
        }
        let mut rem = cure.min_val(i_cash);
        for l in 0..=k {
            if rem.val() <= 0.0 || i_cash.val() <= 0.0 {
                break;
            }
            let pf = draw_cash(&mut i_cash, bals[l].min_val(rem));
            let pp = pf * df_j;
            bals[l] -= pf;
            rem -= pf;
            p_tr[l][2] += pp;
            p_tr[l][5] += pp;
        }
    }

    for k in 0..n_tr {
        let pf = draw_cash(&mut p_cash, bals[k]);
        bals[k] -= pf;
        p_tr[k][2] += pf * df_j;
    }
    let sub_fee = draw_cash(&mut i_cash, b_not * spec.subordinated_fee_rate * dt) * df_j;
    let (x, omx) = (spec.equity_kicker, T::one() - spec.equity_kicker);
    let (i_rem_pv, p_rem_pv) = (i_cash * df_j, p_cash * df_j);
    p_tr[n_tr - 1][1] += i_rem_pv * omx;
    p_tr[n_tr - 1][2] += p_rem_pv * omx;
    sr_fee += (i_rem_pv + p_rem_pv) * x;
    (sr_fee, sub_fee, oc_hit, ic_hit)
}

/// Laplace continued-fraction tail `a(u) = 1 / (u + 2 / (u + 3 / ...))` for `u >= 4.0`.
/// Gives Mills ratio `M(u) = 1 / (u + a(u))`, inverse Mills ratio `phi(-u)/Phi(-u) = u + a(u)`,
/// and cancellation-free second derivatives `u * M(u) - 1 = -a(u) * M(u)` and
/// `(ln Phi)''(-u) = -(u + a(u)) * a(u)`.
fn mills_cf_tail(u: f64) -> f64 {
    let mut b = 0.0_f64;
    let n_terms = if u >= 8.0 { 24 } else { 48 };
    for k in (2..=n_terms).rev() {
        b = k as f64 / (u + b);
    }
    1.0 / (u + b)
}

/// Log standard-normal CDF $\ln \Phi(z)$, including both tails.
pub(crate) fn ln_norm_cdf<T: Real>(z: T) -> T {
    let z0 = z.val();
    let val = normal_log_cdf(z0);
    if !z.has_nonzero_derivative_lanes() {
        return T::from_f64(val);
    }
    if T::derivative_order() > 2 {
        let live = if z0 <= -2. {
            ql_math::normal_mills_ratio_ad(-z).ln() - z * 0.5 * z
        } else if z0 > 0. {
            (-(-z).norm_cdf()).ln_1p()
        } else {
            z.norm_cdf().ln()
        };
        return (live - live.val()) + val;
    }
    let (g, h) = if z0 <= -4.0 {
        let u = -z0;
        let a = mills_cf_tail(u);
        let r = u + a;
        (
            ScaledJetCoeff::from_f64(r),
            ScaledJetCoeff::from_f64(-r * a),
        )
    } else if z0 <= 0.0 {
        let r = 1.0 / normal_mills_ratio(-z0);
        (
            ScaledJetCoeff::from_f64(r),
            ScaledJetCoeff::from_f64(-r * (r + z0)),
        )
    } else {
        let log_phi = -0.5 * z0 * z0 - 0.5 * std::f64::consts::TAU.ln();
        let g = ScaledJetCoeff::from_log_product(1.0 / z0.norm_cdf(), log_phi);
        let h = -g * (g + ScaledJetCoeff::from_f64(z0));
        (g, h)
    };
    T::lift_jet2(
        &[z],
        val,
        &Jet2Term {
            grad: [g],
            hess: [[h]],
        },
    )
}

// Differentiate log Φ(−x) = −H at the engine's scalar threshold. Keep
// the log equation when exp(−H) would lose the entire survival tail.
pub(crate) fn nested_hazard_threshold<T: Real>(h: T, x: f64) -> T {
    if h.val() <= 0.5 {
        return ql_math::inv_norm_cdf(-(-h).exp_m1());
    }
    try_ift_lift_1d_iterated(x, -1. / normal_mills_ratio(x), |z: T| {
        let log_s = ln_norm_cdf(-z);
        (log_s - log_s.val()) + (h - h.val())
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Normal default threshold $x(H) = \Phi^{-1}(1 - e^{-H})$ for $H > 0$.
pub(crate) fn cum_h_to_normal_quantile<T: Real>(h: T) -> T {
    let h0 = h.val();
    let x0 = if h0 <= 0.5 {
        inv_norm_cdf_f64(-(-h0).exp_m1())
    } else if h0 < 35.0 {
        -inv_norm_cdf_f64((-h0).exp())
    } else {
        let mut y = -(2.0 * h0 - (2.0 * std::f64::consts::TAU * h0).ln())
            .max(1.0)
            .sqrt();
        for _ in 0..4 {
            let u = -y;
            y -= (normal_log_cdf(y) + h0) / (u + mills_cf_tail(u));
        }
        -y
    };
    if !h.has_nonzero_derivative_lanes() {
        return T::from_f64(x0);
    }
    if T::derivative_order() > 2 {
        return nested_hazard_threshold(h, x0);
    }
    let (g, h2) = if x0 >= 4.0 {
        let a = mills_cf_tail(x0);
        let m = 1.0 / (x0 + a);
        (
            ScaledJetCoeff::from_f64(m),
            ScaledJetCoeff::from_f64(-a * m * m),
        )
    } else if x0 >= 0.0 {
        let m = normal_mills_ratio(x0);
        (
            ScaledJetCoeff::from_f64(m),
            ScaledJetCoeff::from_f64(m * (x0 * m - 1.0)),
        )
    } else {
        let log_dx = -h0 + 0.5 * x0 * x0 + 0.5 * std::f64::consts::TAU.ln();
        let g = ScaledJetCoeff::from_log_product(1.0, log_dx);
        let h2 = g * (g * x0 - ScaledJetCoeff::from_f64(1.0));
        (g, h2)
    };
    T::lift_jet2(
        &[h],
        x0,
        &Jet2Term {
            grad: [g],
            hess: [[h2]],
        },
    )
}

/// Stable log Gaussian interval probability $\ln(\Phi(z_{\text{hi}}) - \Phi(z_{\text{lo}}))$
/// for finite `z_lo < z_hi`, flipping upper-tail intervals via $\Phi(b) - \Phi(a) = \Phi(-a) - \Phi(-b)$.
pub(crate) fn ln_phi_interval<T: Real>(z_lo: T, z_hi: T) -> T {
    let (u, v) = if z_lo.val() + z_hi.val() > 0.0 {
        (-z_hi, -z_lo)
    } else {
        (z_lo, z_hi)
    };
    let w = v - u;
    if w.val() * (1.0 + u.val().abs()) < 1e-5 {
        let m = (u + v) * 0.5;
        let m2 = m * m;
        return w.ln() - m2 * 0.5 - 0.5 * std::f64::consts::TAU.ln()
            + (m2 - 1.0) * (w * w) * (1.0 / 24.0);
    }
    let lu = ln_norm_cdf(u);
    let lv = ln_norm_cdf(v);
    let d = lu - lv;
    if d.val() < -std::f64::consts::LN_2 {
        lv + (-d.exp()).ln_1p()
    } else {
        lv + (-d.exp_m1()).ln()
    }
}

fn bond_cum_hazard<T: Real>(bond: &CboCollateralBond<T>, t: f64) -> T {
    if let Some(curve) = &bond.survival_curve {
        curve.integrated_hazard(0.0, t)
    } else {
        bond.hazard_rate * t
    }
}

/// Precomputed per-bond discrete-bucket LRM thresholds (built only for bonds with active AD lanes
/// on `hazard_rate`, `survival_curve`, or `factor_loading`).
struct BondLrmPrecomp<T: Real> {
    crit_times: Vec<f64>,
    cum_h: Vec<T>,
    x_over_idio: Vec<Option<T>>,
    beta_val: f64,
    beta_over_idio: T,
}

impl<T: Real> BondLrmPrecomp<T> {
    fn build(
        bond: &CboCollateralBond<T>,
        mat_t: f64,
        cpns: &[(f64, usize, T)],
        grid: &[f64],
    ) -> Option<Self> {
        let hazard_active = if let Some(curve) = &bond.survival_curve {
            curve
                .hazard_rates
                .iter()
                .any(Real::has_nonzero_derivative_lanes)
        } else {
            bond.hazard_rate.has_nonzero_derivative_lanes()
        };
        if !hazard_active && !bond.factor_loading.has_nonzero_derivative_lanes() {
            return None;
        }
        let mut crit_times = Vec::with_capacity(cpns.len() + grid.len());
        for &(tc, _, _) in cpns {
            if tc > 0.0 {
                crit_times.push(tc);
            }
        }
        for &gt in grid.iter().skip(1) {
            if gt > 0.0 && gt <= mat_t {
                crit_times.push(gt);
            }
        }
        crit_times.sort_by(f64::total_cmp);
        crit_times.dedup();
        if crit_times.is_empty() {
            return None;
        }
        let beta = bond.factor_loading;
        let inv_idio = T::one() / ((T::one() - beta) * (T::one() + beta)).sqrt();
        let beta_over_idio = beta * inv_idio;
        let mut cum_h = Vec::with_capacity(crit_times.len());
        let mut x_over_idio = Vec::with_capacity(crit_times.len());
        for &t in &crit_times {
            let h = bond_cum_hazard(bond, t);
            let x_scaled = if h.val() > 0.0 && (!T::needs_second_order() || h.val() >= 1e-140) {
                let x = cum_h_to_normal_quantile(h) * inv_idio;
                x.all_lanes_finite().then_some(x)
            } else {
                None
            };
            cum_h.push(h);
            x_over_idio.push(x_scaled);
        }
        Some(Self {
            crit_times,
            cum_h,
            x_over_idio,
            beta_val: beta.val(),
            beta_over_idio,
        })
    }

    fn bucket_log_prob(&self, tau_v: f64, m_sys: f64) -> Option<T> {
        let k_len = self.crit_times.len();
        let idx = self.crit_times.partition_point(|&c| c < tau_v);
        let shift = self.beta_over_idio * m_sys;
        if idx == 0 {
            let x_hi = self.x_over_idio[0]?;
            Some(ln_norm_cdf(x_hi - shift))
        } else if idx == k_len {
            // With a passive zero loading log survival is exactly −H. A
            // round trip through the probit can magnify rare-event risk.
            if T::derivative_order() > 2
                && self.beta_val == 0.
                && !self.beta_over_idio.has_nonzero_derivative_lanes()
            {
                return Some(-self.cum_h[k_len - 1]);
            }
            if let Some(x_lo) = self.x_over_idio[k_len - 1] {
                Some(ln_norm_cdf(-(x_lo - shift)))
            } else if self.beta_val == 0.0 {
                Some(-self.cum_h[k_len - 1])
            } else {
                Some(T::zero())
            }
        } else {
            let (lo, hi) = (idx - 1, idx);
            match (self.x_over_idio[lo], self.x_over_idio[hi]) {
                (Some(x_lo), Some(x_hi)) => {
                    let (z_lo, z_hi) = (x_lo - shift, x_hi - shift);
                    if z_hi.val() <= z_lo.val() {
                        return None;
                    }
                    Some(ln_phi_interval(z_lo, z_hi))
                }
                (None, Some(x_hi)) => {
                    let z_hi = x_hi - shift;
                    let h_lo = self.cum_h[lo];
                    if self.beta_val == 0.0 && h_lo.has_nonzero_derivative_lanes() {
                        let lv = ln_norm_cdf(z_hi);
                        let pv = lv.exp();
                        if pv.val() > 0.0 {
                            Some(lv + ((-h_lo).exp_m1() / pv).ln_1p())
                        } else {
                            None
                        }
                    } else {
                        Some(ln_norm_cdf(z_hi))
                    }
                }
                _ => None,
            }
        }
    }
}

/// Price a Cashflow CBO via deterministic 1-factor Gaussian copula Monte Carlo with
/// Senior / Mezzanine / Equity interest, OC/IC diversion, principal, and fee waterfalls.
///
/// Cash collected during each period `(grid[j], grid[j+1]]` (coupons, maturing principal,
/// and default recoveries) is held without intra-period reinvestment and distributed at
/// waterfall date `grid[j+1]`, so all period-`j` cashflows are discounted at `dfs[j] = P(0, grid[j+1])`.
/// Default on a coupon or maturity date replaces that day's contractual cash with recovery.
/// Standard errors account for antithetic pairs and a final unpaired draw.
///
/// Sensitivities with respect to rates, coupons, recoveries, fees, and notionals propagate
/// pathwise; sensitivities with respect to `hazard_rate`, `survival_curve`, and `factor_loading`
/// use exact discrete-bucket conditional 1-factor Gaussian-copula likelihood-ratio (Hajek)
/// weights with zero overhead on `f64` and exact algebraic cashflow conservation in all AD lanes.
pub fn try_price_cbo_waterfall_mc<T, D>(
    spec: &DatedCboSpec<T>,
    discount: &D,
    config: &CboMcConfig,
) -> Res<CboWaterfallReport<T>>
where
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
{
    TapeScope::rollback_on_err(|| {
        validate_cbo_spec(spec, discount.reference_date(), config)?;
        let (n_dates, n_bonds, n_tr) = (
            spec.payment_dates.len(),
            spec.collateral_bonds.len(),
            spec.tranches.len(),
        );
        let dc = &spec.day_counter;

        let (mut grid, mut dts, mut dfs, mut prev_d) =
            (vec![0.0], Vec::new(), Vec::new(), spec.as_of);
        for &d in &spec.payment_dates {
            let t = curve_time(dc, spec.as_of, d);
            let dt = yf(dc, prev_d, d);
            ensure!(
                t.is_finite() && t >= *grid.last().unwrap() && dt.is_finite() && dt >= 0.0,
                Inv("invalid CBO distribution times")
            );
            grid.push(t);
            dts.push(dt);
            dfs.push(checked_df(discount, t)?);
            prev_d = d;
        }

        let mut pre = Vec::with_capacity(n_bonds);
        let mut bond_lrm = Vec::with_capacity(n_bonds);
        let mut use_lrm = false;
        for b in &spec.collateral_bonds {
            let mut cpns = Vec::with_capacity(b.payment_dates.len());
            let mut prev_t = 0.0;
            for (&d, &a) in b.payment_dates.iter().zip(&b.accrual_fractions) {
                let t = curve_time(dc, spec.as_of, d);
                let bucket = spec.payment_dates.partition_point(|&wd| wd < d);
                ensure!(
                    t >= prev_t && t <= grid[bucket + 1],
                    Inv("invalid CBO collateral payment times")
                );
                cpns.push((t, bucket, b.notional * b.coupon_rate * a));
                prev_t = t;
            }
            let &(mt, mat_b, _) = cpns.last().unwrap();
            let beta = b.factor_loading.val();
            let lrm = BondLrmPrecomp::build(b, mt, &cpns, &grid);
            use_lrm |= lrm.is_some();
            bond_lrm.push(lrm);
            pre.push((mt, mat_b, cpns, (1.0 - beta * beta).sqrt()));
        }

        let (rng, n_paths) = (PhiloxRng::new(config.seed), config.num_paths);
        // Preserve the original single-path ordering of cash means. Only
        // standard errors group adjacent antithetic paths into pairs.
        let mut totals: [AntitheticMean<T>; 4] =
            std::array::from_fn(|_| AntitheticMean::new(false));
        let mut sum_w = T::zero();
        let (mut oc_n, mut ic_n) = (0usize, 0usize);
        let sample_error = |_| NonFin("invalid CBO Monte Carlo statistic");
        let mut pool_stats = AntitheticStats::new(config.antithetic);
        let z_acc = [T::zero(); 6];
        let mut tr_acc: Vec<_> = (0..n_tr)
            .map(|_| {
                (
                    std::array::from_fn::<_, 6, _>(|_| AntitheticMean::new(false)),
                    AntitheticStats::new(config.antithetic),
                )
            })
            .collect();
        let mut p_tr = vec![z_acc; n_tr];
        let (mut i_cash, mut p_cash) = (vec![T::zero(); n_dates], vec![T::zero(); n_dates]);
        let (mut perf, mut bals, mut p_rates) = (
            vec![T::zero(); n_dates],
            vec![T::zero(); n_tr],
            vec![T::zero(); n_tr],
        );

        for path_idx in 0..n_paths {
            let (did, sgn) = if config.antithetic {
                (
                    (path_idx / 2) as u64,
                    if path_idx % 2 == 0 { 1.0 } else { -1.0 },
                )
            } else {
                (path_idx as u64, 1.0)
            };
            let m_sys = sgn * rng.normal4(did, 0)[0];
            let mut path_loss = T::zero();
            let (mut log_w_delta, mut w_ok) = (T::zero(), true);
            i_cash.fill(T::zero());
            p_cash.fill(T::zero());
            perf.fill(T::zero());

            let mut z4 = [0.0_f64; 4];
            for i in 0..n_bonds {
                if i % 4 == 0 {
                    z4 = rng.normal4(did, 1 + (i / 4) as u32);
                }
                let b = &spec.collateral_bonds[i];
                let (mat_t, mat_b, ref cpns, idio) = pre[i];
                let x_i = b.factor_loading.val() * m_sys + idio * (sgn * z4[i % 4]);
                let tau_v =
                    sample_bond_default_time_f64(b, -normal_log_cdf(-x_i)).unwrap_or(f64::INFINITY);
                if let Some(ref lrm) = bond_lrm[i] {
                    if let Some(ln_p) = lrm.bucket_log_prob(tau_v, m_sys)
                        && ln_p.all_lanes_finite()
                    {
                        log_w_delta += ln_p - T::from_f64(ln_p.val());
                    } else {
                        w_ok = false;
                    }
                }

                for &(tc, bkt, amt) in cpns {
                    if tc >= tau_v {
                        break;
                    }
                    i_cash[bkt] += amt;
                }
                // Recovery belongs to the first distribution the bond did not survive.
                let performing = grid[1..].partition_point(|&end| end <= mat_t && end < tau_v);
                if mat_t < tau_v {
                    p_cash[mat_b] += b.notional;
                } else if tau_v.is_finite() {
                    path_loss += b.notional * (T::one() - b.recovery_rate);
                    p_cash[performing] += b.notional * b.recovery_rate;
                }
                for outstanding in &mut perf[..performing] {
                    *outstanding += b.notional;
                }
            }

            for k in 0..n_tr {
                bals[k] = spec.tranches[k].face_amount;
                p_tr[k] = z_acc;
            }
            let (mut path_pv, mut p_sr, mut p_sub) = (T::zero(), T::zero(), T::zero());
            for j in 0..n_dates {
                path_pv += (i_cash[j] + p_cash[j]) * dfs[j];
                let (sf, subf, oh, ih) = run_cbo_waterfall_period(
                    spec,
                    (dts[j], dfs[j], perf[j]),
                    (i_cash[j], p_cash[j]),
                    (&mut bals, &mut p_rates, &mut p_tr),
                );
                p_sr += sf;
                p_sub += subf;
                oc_n += usize::from(oh);
                ic_n += usize::from(ih);
            }
            let w = if use_lrm && w_ok {
                let w_cand = log_w_delta.exp();
                if w_cand.all_lanes_finite() && w_cand.val() > 0.0 {
                    w_cand
                } else {
                    T::one()
                }
            } else {
                T::one()
            };
            if use_lrm {
                sum_w += w;
            }
            for (s, v) in totals.iter_mut().zip([path_pv, path_loss, p_sr, p_sub]) {
                s.push(if use_lrm { v * w } else { v });
            }
            pool_stats.push(path_pv.val()).map_err(sample_error)?;
            for k in 0..n_tr {
                let [_, ip, pp, _, pv01, div_pv] = p_tr[k];
                let pvk = ip + pp;
                let (sums, stats) = &mut tr_acc[k];
                for (a, v) in sums.iter_mut().zip([pvk, ip, pp, bals[k], pv01, div_pv]) {
                    a.push(if use_lrm { v * w } else { v });
                }
                stats.push(pvk.val()).map_err(sample_error)?;
            }
        }

        let norm = |s: AntitheticMean<T>| {
            if use_lrm {
                s.finish_by(|sum, n| sum * (T::one() / (sum_w * (n / n_paths as f64))))
            } else {
                s.finish_with_reciprocal()
            }
            .map_err(sample_error)
        };
        let [pool, loss, sr, sub] = totals.map(norm);
        let (pool_pv, exp_loss, sr_pv, sub_pv) = (pool?, loss?, sr?, sub?);
        let fee_pv = sr_pv + sub_pv;
        let rf_ann = dts
            .iter()
            .zip(&dfs)
            .fold(T::zero(), |a, (&dt, &df)| a + df * dt);
        let rf_par = (rf_ann.val() > 0.0).then(|| (T::one() - *dfs.last().unwrap()) / rf_ann);

        let (mut tranches, mut tot_tr) = (Vec::with_capacity(n_tr), T::zero());
        for (k, (sums, stats)) in tr_acc.into_iter().enumerate() {
            let face = spec.tranches[k].face_amount;
            let [pv, int_pv, prin, loss, pv01, div_pv] = sums.map(norm);
            let (pv, int_pv, prin, loss, pv01, div_pv) =
                (pv?, int_pv?, prin?, loss?, pv01?, div_pv?);
            let par = (pv01.val() > 0.0).then(|| (face - prin) / pv01);
            tot_tr += pv;
            tranches.push(CboTrancheValuation {
                name: spec.tranches[k].name.clone(),
                face_amount: face,
                pv,
                interest_pv: int_pv,
                principal_pv: prin,
                expected_principal_loss: loss,
                expected_loss_rate: loss / face,
                risky_pv01: pv01,
                par_coupon_rate: par,
                fair_spread: par.zip(rf_par).map(|(p, r)| p - r),
                pv_std_error: stats.finish().map_err(sample_error)?.1,
                oc_ic_diversion_received_pv: div_pv,
            });
        }

        let cons_err = (tot_tr + fee_pv - pool_pv).abs();
        ensure!(
            all_ok(&[pool_pv, sr_pv, sub_pv, fee_pv, cons_err, exp_loss])
                && tranches
                    .iter()
                    .all(|t| t.par_coupon_rate.is_none_or(|x| x.all_lanes_finite())
                        && t.fair_spread.is_none_or(|x| x.all_lanes_finite())
                        && all_ok(&[
                            t.pv,
                            t.interest_pv,
                            t.principal_pv,
                            t.expected_principal_loss,
                            t.expected_loss_rate,
                            t.risky_pv01,
                            t.oc_ic_diversion_received_pv,
                        ])),
            NonFin("non-finite CBO waterfall valuation")
        );
        Ok(CboWaterfallReport {
            collateral_pool_pv: pool_pv,
            collateral_pool_std_error: pool_stats.finish().map_err(sample_error)?.1,
            tranches,
            senior_fee_pv: sr_pv,
            subordinated_fee_pv: sub_pv,
            total_fee_pv: fee_pv,
            conservation_error: cons_err,
            expected_pool_loss: exp_loss,
            oc_breach_frequency: oc_n as f64 / (n_paths * n_dates) as f64,
            ic_breach_frequency: ic_n as f64 / (n_paths * n_dates) as f64,
        })
    })
}
