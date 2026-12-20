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
use ql_ad::{Jet2Term, Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::AntitheticStats;
use ql_math::{
    PhiloxRng, brent_solve, inv_norm_cdf_f64, normal_log_cdf, normal_mills_ratio,
    probabilist_gauss_hermite,
};
use ql_time::{Date, DayCounter};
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
    Date::from_days(a.days() + (b.days() - a.days()) / 2)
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

/// Exact Bachelier call `E[max(mean + std_dev * Z, 0)]`, AD-safe at `std_dev == 0`.
fn bachelier_call_zero_strike<T: Real>(mean: T, std_dev: T) -> T {
    let (m, s) = (mean.val(), std_dev.val());
    if s <= 0.0 {
        return if m > 0.0 {
            mean
        } else if m < 0.0 {
            T::zero()
        } else {
            std_dev * INV_SQRT_2PI
        };
    }
    let d = mean / std_dev;
    if d.val() > 38.0 {
        mean
    } else if d.val() < -38.0 {
        T::zero()
    } else {
        mean * d.norm_cdf() + std_dev * d.norm_pdf()
    }
}

fn coalesce_hw_terms<T: Real>(mut raw: Vec<HwTerm<T>>) -> Vec<HwTerm<T>> {
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<HwTerm<T>> = Vec::with_capacity(raw.len());
    for (t, c, sig) in raw {
        if let Some(last) = out.last_mut()
            && (t - last.0).abs() <= 1e-12 * last.0.abs().max(1.0)
        {
            last.1 += c;
        } else {
            out.push((t, c, sig));
        }
    }
    out.retain(|(_, c, _)| {
        c.val() != 0.0 || c.has_nonzero_derivative_lanes() || !c.all_lanes_finite()
    });
    out
}

/// Exact Jamshidian (and multi-root piecewise Jamshidian) evaluator for
/// `E[max(sum_k c_k * exp(-sigma_k * Z - 0.5 * sigma_k^2), 0)]`, smoothly reducing to
/// exact Bachelier as `max(sigma_k) -> 0`.
fn eval_jamshidian_positive_part<T: Real>(terms: &[HwTerm<T>]) -> Res<T> {
    if terms.is_empty() {
        return Ok(T::zero());
    }
    let (mut fwd_val, mut lin_vol) = (T::zero(), T::zero());
    let (mut max_sig, mut min_sig, mut all_ge, mut all_le) = (0.0_f64, f64::INFINITY, true, true);
    let mut first_nz: Option<usize> = None;
    for (i, &(_, c, s)) in terms.iter().enumerate() {
        ensure!(
            c.all_lanes_finite() && s.all_lanes_finite(),
            NonFin("non-finite Jamshidian term")
        );
        fwd_val += c;
        lin_vol += c * s;
        let cv = c.val();
        if cv != 0.0 {
            first_nz.get_or_insert(i);
            max_sig = max_sig.max(s.val());
            min_sig = min_sig.min(s.val());
        }
        all_ge &= cv >= 0.0;
        all_le &= cv <= 0.0;
    }
    if all_ge {
        return Ok(fwd_val);
    }
    if all_le {
        return Ok(T::zero());
    }
    let span = (max_sig - min_sig).max(0.0);
    if max_sig < 1e-8 || span < 1e-12 {
        return Ok(bachelier_call_zero_strike(fwd_val, lin_vol.abs()));
    }

    let i0 = first_nz.unwrap();
    let (s0, s0_v) = (terms[i0].2, terms[i0].2.val());
    let z_bound = 38.0_f64.min(300.0 / span.max(1e-6));
    let eval_f64 = |z: f64| {
        terms.iter().fold(0.0, |acc, &(_, c, s)| {
            let cv = c.val();
            if cv == 0.0 {
                return acc;
            }
            let sv = s.val();
            acc + cv * (-(sv - s0_v) * z - 0.5 * (sv * sv - s0_v * s0_v)).exp()
        })
    };
    let eval_ad = |z: T| {
        terms
            .iter()
            .fold((T::zero(), T::zero(), 0.0), |(v, d1, d2), &(_, c, s)| {
                let ds = s - s0;
                let tm = c * (-ds * z - (s * s - s0 * s0) * 0.5).exp();
                (v + tm, d1 - tm * ds, d2 + tm.val() * ds.val() * ds.val())
            })
    };
    let lift = |zs: f64| {
        let zc = T::from_f64(zs);
        let (_, sl, cv) = eval_ad(zc);
        try_ift_lift_1d(zs, |zt| eval_ad(zt).0, sl, cv).unwrap_or(zc)
    };

    let c0_v = terms[i0].1.val();
    let mono = (c0_v > 0.0 && terms[i0 + 1..].iter().all(|(_, c, _)| c.val() <= 0.0))
        || (c0_v < 0.0 && terms[i0 + 1..].iter().all(|(_, c, _)| c.val() >= 0.0));
    let mut roots: Vec<(f64, T)> = Vec::new();
    if mono {
        let (rl, rh) = (eval_f64(-z_bound), eval_f64(z_bound));
        if rl >= 0.0 && rh >= 0.0 {
            return Ok(fwd_val);
        }
        if rl <= 0.0 && rh <= 0.0 {
            return Ok(T::zero());
        }
        let zs = brent_solve(eval_f64, -z_bound, z_bound, 1e-14, 200)
            .map_err(|e| Solv(e.to_string()))?;
        roots.push((zs, lift(zs)));
    } else {
        const N_SCAN: usize = 160;
        let dz = (2.0 * z_bound) / N_SCAN as f64;
        let (mut pz, mut pv) = (-z_bound, eval_f64(-z_bound));
        for i in 1..=N_SCAN {
            let (cz, cv) = (-z_bound + i as f64 * dz, eval_f64(-z_bound + i as f64 * dz));
            if pv == 0.0 {
                roots.push((pz, lift(pz)));
            } else if (pv > 0.0) != (cv > 0.0) {
                let zs =
                    brent_solve(eval_f64, pz, cz, 1e-14, 200).map_err(|e| Solv(e.to_string()))?;
                roots.push((zs, lift(zs)));
            }
            (pz, pv) = (cz, cv);
        }
        if roots.is_empty() {
            return Ok(if eval_f64(0.0) > 0.0 {
                fwd_val
            } else {
                T::zero()
            });
        }
    }

    let mut total = T::zero();
    for seg in 0..=roots.len() {
        let probe = match seg {
            0 => roots[0].0 - 0.5,
            s if s == roots.len() => roots[s - 1].0 + 0.5,
            s => 0.5 * (roots[s - 1].0 + roots[s].0),
        };
        if eval_f64(probe) <= 0.0 {
            continue;
        }
        for &(_, c, s) in terms {
            let hi = roots.get(seg).map_or(T::one(), |r| (r.1 + s).norm_cdf());
            let lo = seg
                .checked_sub(1)
                .map_or(T::zero(), |i| (roots[i].1 + s).norm_cdf());
            total += c * (hi - lo);
        }
    }
    Ok(total)
}

/// Solve fixed-rate bond yield `y` (compounded `freq`/yr) via Brent + `try_ift_lift_1d`.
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
        let base = 1.0 + y / f;
        taus.iter()
            .zip(unit_cfs)
            .fold(0.0, |s, (&tau, &cf)| s + cf.val() * base.powf(-f * tau))
            - dirty_price.val()
    };
    let (lo, mut hi) = (-f + 1e-4, 1.0_f64);
    while hi < 100.0 && pv_f64(hi) > 0.0 {
        hi *= 2.0;
    }
    ensure!(
        pv_f64(lo) >= 0.0 && pv_f64(hi) <= 0.0,
        Solv("bond yield root not bracketed".into())
    );
    let y_star = brent_solve(pv_f64, lo, hi, 1e-14, 200).map_err(|e| Solv(e.to_string()))?;

    let eval_pv = |y: T| {
        let base = T::one() + y / f;
        let (mut pv, mut dp, mut d2p) = (T::zero(), T::zero(), 0.0_f64);
        for (&tau, &cf) in taus.iter().zip(unit_cfs) {
            let tm = cf * base.powf(-f * tau);
            pv += tm;
            dp -= tm * (T::from_f64(tau) / base);
            d2p += tm.val() * tau * (tau + 1.0 / f) / (base.val() * base.val());
        }
        (pv - dirty_price, dp, d2p)
    };
    let (_, sl, cv) = eval_pv(T::from_f64(y_star));
    let y_t = try_ift_lift_1d(y_star, |y| eval_pv(y).0, sl, cv).map_err(|e| Solv(e.to_string()))?;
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
        let tp = yf(dc, as_of, c.payment_date);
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
                * checked_df(disc, yf(dc, as_of, m))?
                * checked_dp(cred, yf(dc, as_of, es), yf(dc, as_of, c.accrual_end))?;
            acc += ua * c.fee_rate;
            ann += ua;
        }
    }
    let mut upf = T::zero();
    if let Some((ud, ua)) = upfront {
        ensure!(ua.all_lanes_finite(), Inv("non-finite upfront fee"));
        if ud >= as_of {
            let tu = yf(dc, as_of, ud);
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
    dates.extend(
        rpa.underlying_legs
            .iter()
            .flat_map(|l| &l.cashflows)
            .filter_map(|cf| {
                let d = cf.dates().1;
                (d > s && d < pe).then_some(d)
            }),
    );
    dates.sort();
    dates.dedup();
    if let Some(gap) = max_gap {
        ensure!(gap > 0, Inv("max_gap_days must be >= 1"));
        let mg = i32::try_from(gap).map_err(|_| Inv("max_gap_days overflow"))?;
        for _ in 0..100 {
            let (mut refd, mut ins) = (Vec::with_capacity(dates.len() * 2), false);
            for w in dates.windows(2) {
                refd.push(w[0]);
                if w[1].days() - w[0].days() > mg {
                    refd.push(mid_date(w[0], w[1]));
                    ins = true;
                }
            }
            refd.extend(dates.last().copied());
            dates = refd;
            if !ins {
                break;
            }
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
                let tp = yf(self.dc, self.as_of, cf.dates().0);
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
                        ann_terms.push((tp, -sgn * a_cf));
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
                        } else {
                            let (ts, te) = (yf(self.dc, self.as_of, s), yf(self.dc, self.as_of, e));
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
        let fpv = terms.iter().fold(T::zero(), |acc, &(_, c, _)| acc + c);
        ann_terms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ann_s = T::zero();
        let mut i = 0;
        while i < ann_terms.len() {
            let t0 = ann_terms[i].0;
            let mut sum_t = ann_terms[i].1;
            i += 1;
            while i < ann_terms.len() && (ann_terms[i].0 - t0).abs() <= 1e-12 * t0.abs().max(1.0) {
                sum_t += ann_terms[i].1;
                i += 1;
            }
            ann_s += sum_t;
        }
        Ok((terms, fpv, ann_s))
    }

    fn exercise_hw(
        &self,
        t_exp: f64,
        ex: RpaEuropeanExercise<T>,
        naked: bool,
        a: T,
        sig: T,
    ) -> Res<T> {
        let t_ex = yf(self.dc, self.as_of, ex.exercise_date);
        if naked {
            if t_exp > t_ex + 1e-12 || t_ex <= 0.0 || !ex.is_long {
                return Ok(T::zero());
            }
            let (mut t, _, _) = self.terms(t_ex, Some((a, sig)))?;
            let df_ex = checked_df(self.disc, t_ex)?;
            t.push((t_ex, ex.rebate * df_ex, T::zero()));
            return eval_jamshidian_positive_part(&coalesce_hw_terms(t));
        }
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
        let t_ex = yf(self.dc, self.as_of, ex.exercise_date);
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
        let eval_h_derivs = |z: T| -> (T, f64) {
            let d = (-ls * (fpv_ex + a2_s1 * z) + reb_pv) / std2;
            let dv = d.val();
            let (cdf, pdf_f) = if dv > 38.0 {
                (T::one(), 0.0)
            } else if dv < -38.0 {
                (T::zero(), 0.0)
            } else {
                (d.norm_cdf(), d.norm_pdf().val())
            };
            let hp = a1_s1 - a2_s1 * cdf;
            let hpp = ls_f * (a2_s1.val() * a2_s1.val() / std2.val()) * pdf_f;
            (hp, hpp)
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
                let zc = T::from_f64(zs);
                let (hp, hpp) = eval_h_derivs(zc);
                let zt = try_ift_lift_1d(zs, eval_h, hp, hpp).unwrap_or(zc);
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
        let gtimes: Vec<f64> = gdates.iter().map(|&d| yf(dc, as_of, d)).collect();
        let env = SwapEnv {
            as_of,
            legs: &rpa.underlying_legs,
            disc: discount,
            fwd: forward,
            dc,
        };

        let (mut opt_pvs, mut int_dps, mut ee_sum) = (Vec::new(), Vec::new(), T::zero());
        for w in gtimes.windows(2) {
            let t_exp = match config.expiry_position {
                RpaOptionExpiryPosition::Mid => 0.5 * (w[0] + w[1]),
                RpaOptionExpiryPosition::Left => w[0],
            };
            let dp = checked_dp(credit, w[0], w[1])?;
            let v_opt = if rpa.naked_option && rpa.exercise.is_none() {
                T::zero()
            } else {
                match *model {
                    RpaModel::HullWhite1F {
                        mean_reversion: a,
                        volatility: v,
                    } => match rpa.exercise {
                        Some(ex) => env.exercise_hw(t_exp, ex, rpa.naked_option, a, v)?,
                        None => eval_jamshidian_positive_part(&env.terms(t_exp, Some((a, v)))?.0)?,
                    },
                    RpaModel::BachelierNormal { normal_vol } => {
                        match (rpa.naked_option, rpa.exercise) {
                            (false, Some(ex)) => env.exercise_bachelier(t_exp, ex, normal_vol)?,
                            (true, Some(ex)) => {
                                let t = yf(dc, as_of, ex.exercise_date);
                                if t_exp > t + 1e-12 || t <= 0.0 || !ex.is_long {
                                    T::zero()
                                } else {
                                    let reb_pv = ex.rebate * checked_df(discount, t)?;
                                    let (_, fpv, ann_s) = env.terms(t, None)?;
                                    bachelier_call_zero_strike(
                                        fpv + reb_pv,
                                        ann_s.abs() * normal_vol * t.sqrt(),
                                    )
                                }
                            }
                            _ => {
                                let te = t_exp.max(0.0);
                                let (_, fpv, ann_s) = env.terms(te, None)?;
                                bachelier_call_zero_strike(
                                    fpv,
                                    ann_s.abs() * normal_vol * te.sqrt(),
                                )
                            }
                        }
                    }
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
    /// Construct a Treasury-Lock RPA referencing a semiannual fixed-rate Treasury bond.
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
            bond_tenor_years > 0 && fee_dates.len() >= 2,
            Inv("invalid Treasury-Lock bond tenor or fee schedule")
        );
        let (mut dates, mut alphas, mut prev) = (Vec::new(), Vec::new(), termination_date);
        for k in 1..=(bond_tenor_years * 2) as usize {
            let d = termination_date.add_months((k * 6) as i32, false);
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
    cfs: &'a [T],
    tsy_dfs: &'a [T],
    b_ks: &'a [T],
    s: [T; 5], // [b_pay, var_term, fwd_pay_ratio, dir_notional, reference_rate]
    accrued: f64,
    freq: u32,
}

impl<T: Real> TLockCtx<'_, T> {
    fn payoff(&self, y: T) -> Res<T> {
        let [b_pay, var_t, pay_r, dir_n, ref_r] = self.s;
        let dirty = self
            .cfs
            .iter()
            .zip(self.tsy_dfs)
            .zip(self.b_ks)
            .fold(T::zero(), |a, ((&c, &d), &bk)| {
                a + c * d * (-bk * y - bk * bk * var_t * 0.5).exp()
            });
        let (y_b, dv01) =
            solve_bond_yield_and_dv01(self.taus, self.cfs, dirty, self.accrued, self.freq)?;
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
    f_scalar: impl Fn(f64) -> f64,
    gl_x: &[f64],
    gl_w: &[f64],
) -> Res<T> {
    let z_max = 8.5_f64;
    let (h_lo, h_hi) = (f_scalar(-z_max), f_scalar(z_max));
    if h_lo <= 0.0 && h_hi <= 0.0 {
        return Ok(T::zero());
    }
    let (a_z, b_z) = if h_lo >= 0.0 && h_hi >= 0.0 {
        (T::from_f64(-z_max), T::from_f64(z_max))
    } else {
        let z_star =
            brent_solve(&f_scalar, -z_max, z_max, 1e-12, 100).map_err(|e| Solv(e.to_string()))?;
        let eps = 1e-6_f64;
        let f_c = f_t(T::from_f64(z_star))?;
        let f_p = f_t(T::from_f64(z_star + eps))?;
        let f_m = f_t(T::from_f64(z_star - eps))?;
        let f_z = (f_p - f_m) / (2.0 * eps);
        let f_zz = (f_p.val() - 2.0 * f_c.val() + f_m.val()) / (eps * eps);
        let z_t =
            try_ift_lift_1d(z_star, |_| f_c, f_z, f_zz).unwrap_or_else(|_| T::from_f64(z_star));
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
        let t_ps = yf(dc, as_of, tlock.protection_start.max(as_of)).max(0.0);
        let (t_term, t_pay) = (
            yf(dc, as_of, tlock.termination_date),
            yf(dc, as_of, tlock.payment_date),
        );
        let t_hor = yf(dc, as_of, tlock.protection_end).min(t_pay);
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
            let tk = yf(dc, as_of, d);
            taus.push(tk - t_term);
            cfs.push(
                tlock.bond_coupon_rate * a + if i + 1 == n_cpns { T::one() } else { T::zero() },
            );
            fwd_tsy.push(checked_df(treasury, tk)? / df_tsy_t);
        }

        let n_st = ((time_steps_per_year.max(1) as f64) * (t_hor - t_ps))
            .round()
            .max(1.0) as usize;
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
                let (accr, freq) = (
                    tlock.bond_accrued_at_termination,
                    tlock.bond_compounding_frequency,
                );
                let ctx = TLockCtx {
                    taus: &taus,
                    cfs: &cfs,
                    tsy_dfs: &fwd_tsy,
                    b_ks: &b_ks,
                    s: s_vec,
                    accrued: accr,
                    freq,
                };
                let (cfs_f, tsy_f, bks_f): (Vec<f64>, Vec<f64>, Vec<f64>) = (
                    cfs.iter().map(|v| v.val()).collect(),
                    fwd_tsy.iter().map(|v| v.val()).collect(),
                    b_ks.iter().map(|v| v.val()).collect(),
                );
                let ctx_f = TLockCtx {
                    taus: &taus,
                    cfs: &cfs_f,
                    tsy_dfs: &tsy_f,
                    b_ks: &bks_f,
                    s: s_vec.map(|v| v.val()),
                    accrued: accr,
                    freq,
                };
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
                                    |z| {
                                        ctx_f
                                            .expected_z1(z, s1.val(), s2.val(), gh_n, gh_w)
                                            .unwrap_or(f64::NAN)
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

fn build_cls_grid(mandatory: &[f64], steps_per_year: usize) -> Vec<f64> {
    if mandatory.is_empty() {
        return Vec::new();
    }
    if steps_per_year == 0 {
        return std::iter::once(0.0)
            .chain(mandatory.iter().copied())
            .collect();
    }
    let last = *mandatory.last().unwrap();
    let dt_max = last / ((0.5 + steps_per_year as f64 * last) as usize).max(1) as f64;
    let (mut grid, mut begin) = (vec![0.0], 0.0);
    for &end in mandatory {
        if end > begin {
            let n = (((end - begin) / dt_max).round() as usize).max(1);
            let dt = (end - begin) / n as f64;
            grid.extend((1..=n).map(|k| if k == n { end } else { begin + k as f64 * dt }));
            begin = end;
        }
    }
    grid
}

fn coalesce_buckets<T: Real>(mut items: Vec<(f64, T)>) -> (Vec<f64>, Vec<T>) {
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut ts, mut amts) = (Vec::<f64>::new(), Vec::<T>::new());
    for (t, a) in items {
        if let Some(&lt) = ts.last()
            && (t - lt).abs() <= 1e-12 * lt.abs().max(1.0)
        {
            *amts.last_mut().unwrap() += a;
        } else {
            ts.push(t);
            amts.push(a);
        }
    }
    (ts, amts)
}

/// Price a [`CreditLinkedSwap`] using `QuantExt::DiscountingCreditLinkedSwapEngine` conventions
/// with full `<T: Real>` IR + hazard AD and `TapeScope::rollback_on_err` safety.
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
        let (mut npv_ind, mut npv_cont, mut npv_acc) = (T::zero(), T::zero(), T::zero());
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
                let tp = yf(dc, as_of, cf.payment_date);
                match leg.leg_type {
                    ClsLegType::IndependentPayments => {
                        npv_ind += mult * cf.amount * checked_df(discount, tp)?
                    }
                    ClsLegType::ContingentPayments => {
                        npv_cont += mult
                            * cf.amount
                            * checked_df(discount, tp)?
                            * checked_surv(credit, tp)?;
                        if cls.settles_accrual
                            && let Some((s, e, ref adc)) = cf.accrual_period
                            && e > as_of
                        {
                            let (es, fa) = (s.max(as_of), yf(adc, s, e));
                            if es < e && fa > 0.0 {
                                let m = mid_date(es, e);
                                let pd = checked_dp(credit, yf(dc, as_of, es), yf(dc, as_of, e))?;
                                npv_acc += mult
                                    * cf.amount
                                    * (yf(adc, s, m) / fa)
                                    * pd
                                    * checked_df(discount, yf(dc, as_of, m))?;
                            }
                        }
                    }
                    ClsLegType::DefaultPayments => raw_def.push((tp, mult * cf.amount)),
                    ClsLegType::RecoveryPayments => raw_rec.push((tp, mult * cf.amount)),
                }
            }
        }

        let ((def_ts, def_amts), (rec_ts, rec_amts)) =
            (coalesce_buckets(raw_def), coalesce_buckets(raw_rec));
        let mut all_ts = [def_ts.as_slice(), rec_ts.as_slice()].concat();
        all_ts.sort_by(f64::total_cmp);
        all_ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(1.0));

        let (mut npv_def, mut npv_rec) = (T::zero(), T::zero());
        if !all_ts.is_empty() {
            let grid = build_cls_grid(&all_ts, time_steps_per_year);
            let lgd = T::one() - rr;
            let df_mat =
                if cls.default_payment_time == ProtectionPaymentTime::AtMaturity && mat_d > as_of {
                    checked_df(discount, yf(dc, as_of, mat_d))?
                } else {
                    T::one()
                };
            for w in grid.windows(2) {
                let pd = checked_dp(credit, w[0], w[1])?;
                let id = def_ts.partition_point(|&t| t + 1e-12 < w[1]);
                let ir = rec_ts.partition_point(|&t| t + 1e-12 < w[1]);
                let (df_d, df_r) = match cls.default_payment_time {
                    ProtectionPaymentTime::AtDefault => {
                        let df = checked_df(discount, 0.5 * (w[0] + w[1]))?;
                        (df, df)
                    }
                    ProtectionPaymentTime::AtPeriodEnd => (
                        def_ts
                            .get(id)
                            .map_or(Ok(T::zero()), |&t| checked_df(discount, t))?,
                        rec_ts
                            .get(ir)
                            .map_or(Ok(T::zero()), |&t| checked_df(discount, t))?,
                    ),
                    ProtectionPaymentTime::AtMaturity => (df_mat, df_mat),
                };
                if id < def_amts.len() {
                    npv_def += def_amts[id] * pd * lgd * df_d;
                }
                if ir < rec_amts.len() {
                    npv_rec += rec_amts[ir] * pd * rr * df_r;
                }
            }
        }

        let npv = npv_ind + npv_cont + npv_acc + npv_def + npv_rec;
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
            if ex.val() > 1e-12 {
                oc_hit = true;
                cure = cure.max_val(ex);
            }
        }
        if let Some(ic) = tr.ic_ratio {
            let allow = net_int / ic;
            let ex = if p_rates[k].val() > 0.0 {
                bals[k] - ((allow - sr_int) / p_rates[k]).max_val(T::zero())
            } else if sr_int.val() > allow.val() + 1e-12 {
                cum_b
            } else {
                T::zero()
            };
            if ex.val() > 1e-12 {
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

/// Exact `<T: Real>` log standard-normal CDF $\ln \Phi(z)$ with analytic 1st & 2nd jets.
fn ln_norm_cdf<T: Real>(z: T) -> T {
    let z0 = z.val();
    let val = normal_log_cdf(z0);
    if !z.has_nonzero_derivative_lanes() {
        return T::from_f64(val);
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

/// Exact `<T: Real>` normal default threshold $x(H) = \Phi^{-1}(1 - e^{-H})$ for $H > 0$,
/// using $\Phi(-x) = e^{-H}$ in the upper tail and exact 1st & 2nd jets via `lift_jet2`.
fn cum_h_to_normal_quantile<T: Real>(h: T) -> T {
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
fn ln_phi_interval<T: Real>(z_lo: T, z_hi: T) -> T {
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
            let t = yf(dc, spec.as_of, d);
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
                let t = yf(dc, spec.as_of, d);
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
        let (mut sum_pool, mut sum_loss) = (T::zero(), T::zero());
        let (mut sum_sr, mut sum_sub, mut sum_w) = (T::zero(), T::zero(), T::zero());
        let (mut oc_n, mut ic_n) = (0usize, 0usize);
        let sample_error = |_| NonFin("invalid CBO Monte Carlo statistic");
        let mut pool_stats = AntitheticStats::new(config.antithetic);
        let z_acc = [T::zero(); 6];
        let mut tr_acc: Vec<_> = (0..n_tr)
            .map(|_| (z_acc, AntitheticStats::new(config.antithetic)))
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
                sum_pool += path_pv * w;
                sum_loss += path_loss * w;
                sum_sr += p_sr * w;
                sum_sub += p_sub * w;
            } else {
                sum_pool += path_pv;
                sum_loss += path_loss;
                sum_sr += p_sr;
                sum_sub += p_sub;
            }
            pool_stats.push(path_pv.val()).map_err(sample_error)?;
            for k in 0..n_tr {
                let [_, ip, pp, _, pv01, div_pv] = p_tr[k];
                let pvk = ip + pp;
                let (sums, stats) = &mut tr_acc[k];
                for (a, v) in sums.iter_mut().zip([pvk, ip, pp, bals[k], pv01, div_pv]) {
                    *a += if use_lrm { v * w } else { v };
                }
                stats.push(pvk.val()).map_err(sample_error)?;
            }
        }

        let inv_n = 1.0 / n_paths as f64;
        let inv_w = if use_lrm {
            T::one() / sum_w
        } else {
            T::from_f64(inv_n)
        };
        let norm = |x: T| if use_lrm { x * inv_w } else { x * inv_n };
        let (pool_pv, sr_pv, sub_pv) = (norm(sum_pool), norm(sum_sr), norm(sum_sub));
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

        let (cons_err, exp_loss) = ((tot_tr + fee_pv - pool_pv).abs(), norm(sum_loss));
        ensure!(
            all_ok(&[pool_pv, sr_pv, sub_pv, fee_pv, cons_err, exp_loss])
                && tranches.iter().all(|t| all_ok(&[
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

#[cfg(test)]
mod lrm_kernel_tests {
    use super::*;
    use ql_ad::Dual2;

    #[test]
    fn lrm_normal_kernels_dual2_match_central_fd_across_tails() {
        for &z in &[-40.0, -10.0, -4.0, -1.5, 0.0, 1.5, 4.0, 10.0] {
            let eps = 1e-5;
            let v = ln_norm_cdf(Dual2::<1>::variable(z, 0));
            let vp = ln_norm_cdf(Dual2::<1>::variable(z + eps, 0));
            let vm = ln_norm_cdf(Dual2::<1>::variable(z - eps, 0));
            let fd1 = (vp.val() - vm.val()) / (2.0 * eps);
            let fd2 = (vp.d1[0] - vm.d1[0]) / (2.0 * eps);
            assert!(
                (v.d1[0] - fd1).abs() <= 1e-7 * fd1.abs().max(1.0),
                "ln_norm_cdf d1 at z={z}: ad={} vs fd={fd1}",
                v.d1[0]
            );
            assert!(
                (v.d2[0][0] - fd2).abs() <= 1e-7 * fd2.abs().max(1.0),
                "ln_norm_cdf d2 at z={z}: ad={} vs fd={fd2}",
                v.d2[0][0]
            );
        }

        for &h in &[1e-6, 0.05, 0.5, 3.0, 20.0, 35.0, 80.0] {
            let eps = h * 1e-5;
            let v = cum_h_to_normal_quantile(Dual2::<1>::variable(h, 0));
            let vp = cum_h_to_normal_quantile(Dual2::<1>::variable(h + eps, 0));
            let vm = cum_h_to_normal_quantile(Dual2::<1>::variable(h - eps, 0));
            let fd1 = (vp.val() - vm.val()) / (2.0 * eps);
            let fd2 = (vp.d1[0] - vm.d1[0]) / (2.0 * eps);
            assert!(
                (v.d1[0] - fd1).abs() <= 1e-6 * fd1.abs().max(1.0),
                "cum_h_to_normal_quantile d1 at h={h}: ad={} vs fd={fd1}",
                v.d1[0]
            );
            assert!(
                (v.d2[0][0] - fd2).abs() <= 1e-6 * fd2.abs().max(1.0),
                "cum_h_to_normal_quantile d2 at h={h}: ad={} vs fd={fd2}",
                v.d2[0][0]
            );
        }

        for &(a, b) in &[
            (-12.5_f64, -12.0),
            (-2.0, -0.5),
            (-0.5, 0.5),
            (12.0, 12.5),
            (-1.0, -1.0 + 1e-6),
        ] {
            let eps = (b - a).min(1.0) * 1e-4;
            let v = ln_phi_interval(Dual2::<2>::variable(a, 0), Dual2::<2>::variable(b, 1));
            let f = |x: f64, y: f64| ln_phi_interval(x, y);
            let fd_a = (f(a + eps, b) - f(a - eps, b)) / (2.0 * eps);
            let fd_b = (f(a, b + eps) - f(a, b - eps)) / (2.0 * eps);
            let fd_ab = (f(a + eps, b + eps) - f(a + eps, b - eps) - f(a - eps, b + eps)
                + f(a - eps, b - eps))
                / (4.0 * eps * eps);
            assert!(
                (v.d1[0] - fd_a).abs() <= 1e-5 * fd_a.abs().max(1.0),
                "ln_phi_interval d/da at ({a},{b}): ad={} vs fd={fd_a}",
                v.d1[0]
            );
            assert!(
                (v.d1[1] - fd_b).abs() <= 1e-5 * fd_b.abs().max(1.0),
                "ln_phi_interval d/db at ({a},{b}): ad={} vs fd={fd_b}",
                v.d1[1]
            );
            assert!(
                (v.d2[0][1] - fd_ab).abs() <= 1e-3 * fd_ab.abs().max(1.0),
                "ln_phi_interval d2/(da db) at ({a},{b}): ad={} vs fd={fd_ab}",
                v.d2[0][1]
            );
        }
    }
}
