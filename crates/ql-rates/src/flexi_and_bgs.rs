//! ORE-style Flexi-Swaps (`DatedFlexiSwap`, `LgmFlexiSwapConvolutionEngine`,
//! `FlexiSwapSwaptionReplicationEngine`) and Mortgage/Pool Balance-Guaranteed Swaps
//! (`DatedBalanceGuaranteedSwap`, `BgsPrepaymentModel`, `LgmBgsEngine`) under 1-factor Gaussian
//! short-rate dynamics ([`DatedGsrModel`]).

use crate::dated_nonstandard_swaption::grid::{UniformLagrangeSpline, rollback_expectation_at};
use crate::{DatedGsrError, DatedGsrModel, GsrGridIntegration, GsrSwaptionGrid};
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, SwapPayment,
    SwapValuationDates, YieldTermStructure, forecast_log_growth,
};
use ql_instruments::{IborCoupon, IborCouponConvention, IborCouponError, IndexMarket, SwapType};
use ql_math::{brent_solve, probabilist_gauss_hermite, solve_tridiagonal};
use ql_time::{Date, DayCounter, Schedule, TimeError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FlexiBgsError {
    #[error("invalid flexi-swap or balance-guaranteed swap schedule, notionals, or parameters")]
    InvalidTerms,
    #[error("invalid valuation, settlement, or model reference dates")]
    InvalidClock,
    #[error("invalid 1F Gaussian state or balance grid configuration")]
    InvalidGrid,
    #[error("fixing {0} is unresolved before prepayment decision date {1}")]
    UnresolvedFixing(Date, Date),
    #[error("non-finite swap, swaption slice, or BGS valuation")]
    InvalidValue,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
}

/// Holder vs writer position on the notional prepayment right of a [`DatedFlexiSwap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlexiOptionPosition {
    /// Rational holder chooses notional reductions to maximize swap NPV.
    #[default]
    Long,
    /// Counterparty chooses notional reductions to minimize our swap NPV.
    Short,
}

/// Single decision period $i \in \{0, \dots, n-1\}$ of a [`DatedFlexiSwap`] or [`DatedBalanceGuaranteedSwap`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlexiSwapPeriod<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub fixed_payment_date: Date,
    pub fixed_accrual_fraction: f64,
    pub fixed_rate: T,
    /// One or more floating IBOR sub-coupons belonging to period $i$.
    pub floating_coupons: Vec<IborCoupon>,
    pub gearing: T,
    pub spread: T,
    pub min_notional: T,
    pub max_notional: T,
    pub can_prepay: bool,
}

impl<T: Real> FlexiSwapPeriod<T> {
    pub fn decision_date(&self) -> Date {
        self.floating_coupons[0].fixing_date()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FlexiSwapScheduleTerms<'a, T: Real = f64> {
    pub side: SwapType,
    pub option_position: FlexiOptionPosition,
    pub fixed_rates: &'a [T],
    pub fixed_clock: &'a DayCounter,
    pub fixed_payment: SwapPayment<'a>,
    pub gearings: &'a [T],
    pub spreads: &'a [T],
    pub float_clock: &'a DayCounter,
    pub float_payment: SwapPayment<'a>,
    pub coupon_convention: IborCouponConvention,
    pub min_notionals: &'a [T],
    pub max_notionals: &'a [T],
    pub can_prepay: Option<&'a [bool]>,
}

/// Dated fixed-vs-IBOR Flexi-Swap (`QuantExt::FlexiSwap`) with period-by-period non-increasing
/// notional bounds $0 \le N_i^{\min} \le N_i^{\max}$.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFlexiSwap<T: Real = f64> {
    side: SwapType,
    option_position: FlexiOptionPosition,
    index: Arc<RateIndex>,
    periods: Vec<FlexiSwapPeriod<T>>,
}

fn build_periods_from_schedules<T: Real>(
    fixed_schedule: &Schedule,
    floating_schedule: &Schedule,
    index: Arc<RateIndex>,
    terms: FlexiSwapScheduleTerms<'_, T>,
    require_monotone_notionals: bool,
) -> Result<Vec<FlexiSwapPeriod<T>>, FlexiBgsError> {
    let fd = fixed_schedule.dates();
    let ld = floating_schedule.dates();
    if index.is_overnight() || fd.len() < 2 || ld.len() < 2 {
        return Err(FlexiBgsError::InvalidTerms);
    }
    let n_fix = fd.len() - 1;
    let n_flt = ld.len() - 1;
    if n_flt < n_fix || !n_flt.is_multiple_of(n_fix) {
        return Err(FlexiBgsError::InvalidTerms);
    }
    let ratio = n_flt / n_fix;

    if (terms.fixed_rates.len() != 1 && terms.fixed_rates.len() != n_fix)
        || (terms.gearings.len() != 1 && terms.gearings.len() != n_fix)
        || (terms.spreads.len() != 1 && terms.spreads.len() != n_fix)
        || terms.min_notionals.len() != n_fix
        || terms.max_notionals.len() != n_fix
        || terms.can_prepay.is_some_and(|cp| cp.len() != n_fix)
    {
        return Err(FlexiBgsError::InvalidTerms);
    }

    let mut periods = Vec::with_capacity(n_fix);
    for i in 0..n_fix {
        let s = fd[i];
        let e = fd[i + 1];
        if s >= e || ld[i * ratio] != s || ld[(i + 1) * ratio] != e {
            return Err(FlexiBgsError::InvalidTerms);
        }
        let fix_tau = terms.fixed_clock.year_fraction(s, e, Some(s), Some(e));
        if !fix_tau.is_finite() || fix_tau <= 0.0 {
            return Err(FlexiBgsError::InvalidTerms);
        }
        let fix_pay = terms.fixed_payment.pay(e)?;
        let n_min = terms.min_notionals[i];
        let n_max = terms.max_notionals[i];
        if !n_min.all_lanes_finite()
            || !n_max.all_lanes_finite()
            || n_min.val() < 0.0
            || n_min.val() > n_max.val() + 1e-14
        {
            return Err(FlexiBgsError::InvalidTerms);
        }
        if require_monotone_notionals
            && i > 0
            && (n_max.val() > terms.max_notionals[i - 1].val() + 1e-14
                || n_min.val() > terms.min_notionals[i - 1].val() + 1e-14)
        {
            return Err(FlexiBgsError::InvalidTerms);
        }
        let k_rate = if terms.fixed_rates.len() == 1 {
            terms.fixed_rates[0]
        } else {
            terms.fixed_rates[i]
        };
        let g = if terms.gearings.len() == 1 {
            terms.gearings[0]
        } else {
            terms.gearings[i]
        };
        let sp = if terms.spreads.len() == 1 {
            terms.spreads[0]
        } else {
            terms.spreads[i]
        };
        if ![k_rate, g, sp].iter().all(Real::all_lanes_finite) {
            return Err(FlexiBgsError::InvalidTerms);
        }

        let mut flt_coupons = Vec::with_capacity(ratio);
        for r in 0..ratio {
            let fs = ld[i * ratio + r];
            let fe = ld[i * ratio + r + 1];
            let fpay = terms.float_payment.pay(fe)?;
            flt_coupons.push(IborCoupon::resolve(
                Arc::clone(&index),
                fs,
                fe,
                fpay,
                terms.float_clock.clone(),
                Some((fs, fe)),
                terms.coupon_convention,
            )?);
        }

        periods.push(FlexiSwapPeriod {
            accrual_start: s,
            accrual_end: e,
            fixed_payment_date: fix_pay,
            fixed_accrual_fraction: fix_tau,
            fixed_rate: k_rate,
            floating_coupons: flt_coupons,
            gearing: g,
            spread: sp,
            min_notional: n_min,
            max_notional: n_max,
            can_prepay: terms.can_prepay.is_none_or(|cp| cp[i]),
        });
    }
    Ok(periods)
}

impl<T: Real> DatedFlexiSwap<T> {
    pub fn new(
        side: SwapType,
        option_position: FlexiOptionPosition,
        index: Arc<RateIndex>,
        periods: Vec<FlexiSwapPeriod<T>>,
    ) -> Result<Self, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            if index.is_overnight() || periods.is_empty() {
                return Err(FlexiBgsError::InvalidTerms);
            }
            for (i, p) in periods.iter().enumerate() {
                if p.accrual_start >= p.accrual_end
                    || p.fixed_payment_date < p.accrual_start
                    || !p.fixed_accrual_fraction.is_finite()
                    || p.fixed_accrual_fraction <= 0.0
                    || p.floating_coupons.is_empty()
                    || p.floating_coupons
                        .iter()
                        .any(|c| c.index() != index.as_ref())
                    || ![
                        p.fixed_rate,
                        p.gearing,
                        p.spread,
                        p.min_notional,
                        p.max_notional,
                    ]
                    .iter()
                    .all(Real::all_lanes_finite)
                    || p.min_notional.val() < 0.0
                    || p.min_notional.val() > p.max_notional.val() + 1e-14
                {
                    return Err(FlexiBgsError::InvalidTerms);
                }
                if i > 0
                    && (p.accrual_start < periods[i - 1].accrual_end
                        || p.decision_date() <= periods[i - 1].decision_date()
                        || p.max_notional.val() > periods[i - 1].max_notional.val() + 1e-14
                        || p.min_notional.val() > periods[i - 1].min_notional.val() + 1e-14)
                {
                    return Err(FlexiBgsError::InvalidTerms);
                }
            }
            Ok(Self {
                side,
                option_position,
                index,
                periods,
            })
        })
    }

    /// Construct a `DatedFlexiSwap` on matched fixed and floating schedules (where floating
    /// frequency is an integer multiple of fixed frequency).
    pub fn from_schedules(
        fixed_schedule: &Schedule,
        floating_schedule: &Schedule,
        index: Arc<RateIndex>,
        terms: FlexiSwapScheduleTerms<'_, T>,
    ) -> Result<Self, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            let periods = build_periods_from_schedules(
                fixed_schedule,
                floating_schedule,
                Arc::clone(&index),
                terms,
                true,
            )?;
            Self::new(terms.side, terms.option_position, index, periods)
        })
    }

    /// Convenience constructor when fixed and floating legs share a common period `schedule`
    /// with uniform `fixed_rate`, unit gearing, and zero spread.
    #[allow(clippy::too_many_arguments)]
    pub fn from_schedule(
        schedule: &Schedule,
        side: SwapType,
        index: Arc<RateIndex>,
        fixed_rate: T,
        fixed_clock: &DayCounter,
        min_notionals: &[T],
        max_notionals: &[T],
    ) -> Result<Self, FlexiBgsError> {
        let one = T::one();
        let zero = T::zero();
        let pay = SwapPayment {
            calendar: &schedule.calendar,
            convention: schedule.convention,
            lag_business_days: 0,
        };
        Self::from_schedules(
            schedule,
            schedule,
            index,
            FlexiSwapScheduleTerms {
                side,
                option_position: FlexiOptionPosition::Long,
                fixed_rates: std::slice::from_ref(&fixed_rate),
                fixed_clock,
                fixed_payment: pay,
                gearings: std::slice::from_ref(&one),
                spreads: std::slice::from_ref(&zero),
                float_clock: fixed_clock,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
                min_notionals,
                max_notionals,
                can_prepay: None,
            },
        )
    }

    pub fn with_option_position(mut self, position: FlexiOptionPosition) -> Self {
        self.option_position = position;
        self
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn option_position(&self) -> FlexiOptionPosition {
        self.option_position
    }
    pub fn index(&self) -> &Arc<RateIndex> {
        &self.index
    }
    pub fn periods(&self) -> &[FlexiSwapPeriod<T>] {
        &self.periods
    }

    /// Deterministic curve-discounted NPV for an explicit notional schedule `notionals` ($i = 0..n-1$).
    pub fn price_with_deterministic_notionals<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        notionals: &[T],
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<T, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            deterministic_periods_npv(
                self.side,
                &self.periods,
                notionals,
                market,
                discount,
                discount_clock,
                dates,
            )
        })
    }

    /// Vanilla amortizing swap NPV using `max_notional` on every period.
    pub fn upper_bound_vanilla_npv<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<T, FlexiBgsError> {
        let max_n: Vec<T> = self.periods.iter().map(|p| p.max_notional).collect();
        self.price_with_deterministic_notionals(&max_n, market, discount, discount_clock, dates)
    }

    /// Vanilla amortizing swap NPV using `min_notional` on future periods (and `max_notional` on
    /// already-fixed past periods).
    pub fn lower_bound_vanilla_npv<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<T, FlexiBgsError> {
        let min_n: Vec<T> = self
            .periods
            .iter()
            .map(|p| {
                if p.decision_date() <= market.as_of {
                    p.max_notional
                } else {
                    p.min_notional
                }
            })
            .collect();
        self.price_with_deterministic_notionals(&min_n, market, discount, discount_clock, dates)
    }
}

fn unit_ibor_amount<T: Real, F: YieldTermStructure<T> + ?Sized>(
    coupon: &IborCoupon,
    gearing: T,
    spread: T,
    market: &IndexMarket<'_, F>,
) -> Result<T, FlexiBgsError> {
    if coupon.index() != market.history.index() {
        return Err(RateIndexError::WrongHistory.into());
    }
    let r = if let Some(hist) = coupon.index().historical_fixing(
        coupon.fixing_date(),
        market.as_of,
        market.policy,
        market.history,
    )? {
        T::from_f64(hist)
    } else {
        let s = coupon.fixing_value_date();
        let e = coupon.fixing_end_date();
        let tau = coupon.index().day_counter().year_fraction(s, e, None, None);
        forecast_log_growth(s, e, market.forward, market.curve_clock)?.exp_m1() / tau
    };
    Ok((gearing * r + spread) * coupon.accrual_fraction())
}

fn deterministic_periods_npv<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    side: SwapType,
    periods: &[FlexiSwapPeriod<T>],
    notionals: &[T],
    market: &IndexMarket<'_, F>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
) -> Result<T, FlexiBgsError> {
    if notionals.len() != periods.len() || !dates.valid(market.as_of, discount.reference_date()) {
        return Err(FlexiBgsError::InvalidClock);
    }
    let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
    let mut fxd = T::zero();
    let mut flt = T::zero();

    for (p, &nom) in periods.iter().zip(notionals) {
        if !nom.all_lanes_finite() {
            return Err(FlexiBgsError::InvalidTerms);
        }
        if dates.entitled(p.fixed_payment_date) {
            fxd += nom * p.fixed_rate * p.fixed_accrual_fraction * disc.at(p.fixed_payment_date)?;
        }
        for c in &p.floating_coupons {
            if dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|ex| ex > dates.settlement)
            {
                let unit_amt = unit_ibor_amount(c, p.gearing, p.spread, market)?;
                flt += nom * unit_amt * disc.at(c.payment_date())?;
            }
        }
    }

    let net = if side == SwapType::Payer {
        flt - fxd
    } else {
        fxd - flt
    };
    net.all_lanes_finite()
        .then_some(net)
        .ok_or(FlexiBgsError::InvalidValue)
}

/// Conditional unit-notional period-$i$ swaplet value at `obs_date` and standardized state `z`
/// (in currency units at `obs_date`, NOT divided by numeraire).
#[allow(clippy::too_many_arguments)]
fn period_unit_npv_at<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    side: SwapType,
    period: &FlexiSwapPeriod<T>,
    obs_date: Date,
    z: T,
    model: &DatedGsrModel<T>,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
) -> Result<T, FlexiBgsError> {
    let t_obs = model.time_from_reference(obs_date)?;
    let p0_obs = disc_d.at(obs_date)?;
    let y_obs = model.state_variance(t_obs);

    let t_fix_pay = model.time_from_reference(period.fixed_payment_date)?;
    let zb_fix = model.zerobond_standardized(
        p0_obs,
        disc_d.at(period.fixed_payment_date)?,
        t_obs,
        t_fix_pay,
        z,
    );
    let fxd = period.fixed_rate * period.fixed_accrual_fraction * zb_fix;

    let mut flt = T::zero();
    for c in &period.floating_coupons {
        let pay = c.payment_date();
        let t_pay = model.time_from_reference(pay)?;
        let zb_pay = model.zerobond_standardized(p0_obs, disc_d.at(pay)?, t_obs, t_pay, z);
        let acc = c.accrual_fraction();
        let mut amt = period.spread * acc;

        if period.gearing.val() != 0.0 || period.gearing.has_nonzero_derivative_lanes() {
            let fix = c.fixing_date();
            if let Some(hist) =
                c.index()
                    .historical_fixing(fix, market.as_of, market.policy, market.history)?
            {
                amt += (period.gearing * hist) * acc;
            } else {
                if fix < obs_date && (!model.is_deterministic() || fix < market.as_of) {
                    return Err(FlexiBgsError::UnresolvedFixing(fix, obs_date));
                }
                let s = c.fixing_value_date();
                let e = c.fixing_end_date();
                let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
                if !tau_idx.is_finite() || tau_idx <= 0.0 {
                    return Err(FlexiBgsError::InvalidTerms);
                }
                let mut log_g = forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                if pay != e && !model.is_deterministic() {
                    let t_fix = model.time_from_reference(fix)?;
                    if t_fix > t_obs {
                        let ts = model.time_from_reference(s)?;
                        let te = model.time_from_reference(e)?;
                        let gf_e = model.g_factor(t_fix, te);
                        let v_step = model.conditional_variance(t_obs, t_fix);
                        log_g += v_step
                            * (model.g_factor(t_fix, ts) - gf_e)
                            * (model.g_factor(t_fix, t_pay) - gf_e);
                    }
                }
                let scale = period.gearing * (acc / tau_idx);
                if t_obs <= 0.0 || y_obs.val() <= 0.0 {
                    amt += scale * log_g.exp_m1();
                } else {
                    let ts = model.time_from_reference(s)?;
                    let te = model.time_from_reference(e)?;
                    let gs = model.g_factor(t_obs, ts);
                    let ge = model.g_factor(t_obs, te);
                    let g_star = model.g_factor(t_obs, model.forward_measure_time());
                    let dg = ge - gs;
                    let exp_arg = log_g
                        + dg * y_obs.sqrt() * z
                        + (-dg * g_star + (ge * ge - gs * gs) * 0.5) * y_obs;
                    amt += scale * exp_arg.exp_m1();
                }
            }
        }
        flt += amt * zb_pay;
    }

    Ok(if side == SwapType::Payer {
        flt - fxd
    } else {
        fxd - flt
    })
}

/// Ensure `model.forward_measure_time()` strictly exceeds every alive decision, payment, and
/// fixing maturity time so `numeraire(t, z)` never truncates `big_t <= t`.
fn rebind_gsr_for_periods<T: Real>(
    model: &DatedGsrModel<T>,
    alive_periods: &[FlexiSwapPeriod<T>],
) -> Result<DatedGsrModel<T>, FlexiBgsError> {
    let mut max_t = 0.0_f64;
    for p in alive_periods {
        max_t = max_t.max(model.time_from_reference(p.decision_date())?);
        max_t = max_t.max(model.time_from_reference(p.fixed_payment_date)?);
        for c in &p.floating_coupons {
            max_t = max_t.max(model.time_from_reference(c.payment_date())?);
            max_t = max_t.max(model.time_from_reference(c.fixing_end_date())?);
        }
    }
    if model.forward_measure_time() <= max_t {
        Ok(model.with_forward_measure_time(max_t + 1.0)?)
    } else {
        Ok(model.clone())
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_flexi_period_choice<T: Real>(
    i: usize,
    p: &FlexiSwapPeriod<T>,
    next_max_v: Option<f64>,
    levels: &[T],
    level_origin: &[usize],
    min_i: usize,
    max_i: usize,
    l: usize,
    u_i: T,
    pos: FlexiOptionPosition,
    v_rolled_at: impl Fn(usize) -> T,
) -> T {
    let cap_idx = if levels[l].val() < p.max_notional.val() - 1e-13 {
        l
    } else {
        max_i
    };
    if !p.can_prepay {
        return levels[cap_idx] * u_i + v_rolled_at(cap_idx);
    }
    let cap_v = levels[cap_idx].val();
    let min_v = p.min_notional.val();

    let marginal_slope_at = |ref_idx: usize| -> f64 {
        let target_v = levels[ref_idx].val();
        if next_max_v.is_none_or(|nm| target_v >= nm - 1e-13) {
            return u_i.val();
        }
        // Prefer nearest knot strictly above `target_v` (right-hand continuation slope along
        // `[N_later, N_earlier]`), falling back to nearest knot strictly below `target_v`.
        let mut above: Option<(usize, f64)> = None;
        let mut below: Option<(usize, f64)> = None;
        for (j, lv) in levels.iter().enumerate() {
            let d = lv.val() - target_v;
            if d > 1e-13 && above.is_none_or(|(_, bd)| d < bd) {
                above = Some((j, d));
            } else if d < -1e-13 && below.is_none_or(|(_, bd)| -d < bd) {
                below = Some((j, -d));
            }
        }
        let cont_slope = match above.or(below) {
            Some((j, _)) => {
                (v_rolled_at(ref_idx).val() - v_rolled_at(j).val()) / (target_v - levels[j].val())
            }
            None => 0.0,
        };
        u_i.val() + cont_slope
    };

    let mut best: Option<(usize, T)> = None;
    let mut consider = |m: usize| {
        let cand = levels[m] * u_i + v_rolled_at(m);
        best = Some(match best {
            None => (m, cand),
            Some((bm, bv)) => {
                let diff = cand.val() - bv.val();
                if diff.abs() <= 1e-13 && (levels[m].val() - levels[bm].val()).abs() <= 1e-13 {
                    let m_is_smaller = if m == min_i && bm != min_i {
                        true
                    } else if bm == min_i && m != min_i {
                        false
                    } else {
                        level_origin[m] > level_origin[bm]
                    };
                    let slope = marginal_slope_at(m);
                    let want_smaller = match pos {
                        FlexiOptionPosition::Long => slope < 0.0,
                        FlexiOptionPosition::Short => slope > 0.0,
                    };
                    if m_is_smaller == want_smaller {
                        (m, cand)
                    } else {
                        (bm, bv)
                    }
                } else {
                    let better = match pos {
                        FlexiOptionPosition::Long => cand.val() > bv.val(),
                        FlexiOptionPosition::Short => cand.val() < bv.val(),
                    };
                    if better { (m, cand) } else { (bm, bv) }
                }
            }
        });
    };

    consider(cap_idx);
    if min_v <= cap_v + 1e-13 && min_i != cap_idx {
        consider(min_i);
    }
    for (m, lv) in levels.iter().enumerate() {
        if m == cap_idx || m == min_i {
            continue;
        }
        let mv = lv.val();
        if mv > min_v + 1e-13
            && (mv < cap_v - 1e-13 || ((mv - cap_v).abs() <= 1e-13 && level_origin[m] > i))
        {
            consider(m);
        }
    }
    best.unwrap().1
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexiSwapValuation<T: Real = f64> {
    pub npv: T,
    pub upper_swap_npv: T,
    pub prepayment_option_value: T,
}

// =============================================================================
// Engine 1: LgmFlexiSwapConvolutionEngine
// =============================================================================

/// 1-factor Gaussian (`DatedGsrModel`) state-grid backward dynamic programming engine for
/// [`DatedFlexiSwap`] (`QuantExt::NumericLgmFlexiSwapEngine`).
///
/// Tracks the exact piecewise-linear value function across all critical notional levels
/// $\{N_i^{\min}, N_i^{\max}\}$, optimizing $\Delta N_i \in [0, \min(N_{i-1}, N_i^{\max}) - N_i^{\min}]$
/// at each prepayment decision boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LgmFlexiSwapConvolutionEngine {
    pub grid: GsrSwaptionGrid,
}

impl Default for LgmFlexiSwapConvolutionEngine {
    fn default() -> Self {
        Self {
            grid: GsrSwaptionGrid::new(64, 7.0),
        }
    }
}

impl LgmFlexiSwapConvolutionEngine {
    pub fn new(grid: GsrSwaptionGrid) -> Self {
        Self { grid }
    }

    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedFlexiSwap<T>,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<FlexiSwapValuation<T>, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            if !self.grid.valid() || model.has_zero_vol_with_nonzero_derivatives() {
                return Err(FlexiBgsError::InvalidGrid);
            }
            let origin = model.reference_date();
            if origin != market.as_of
                || discount.reference_date() != origin
                || !dates.valid(origin, origin)
            {
                return Err(FlexiBgsError::InvalidClock);
            }

            let upper_swap_npv =
                swap.upper_bound_vanilla_npv(market, discount, discount_clock, dates)?;
            let periods = swap.periods();
            let first_alive = periods.partition_point(|p| p.decision_date() <= origin);
            if first_alive >= periods.len() {
                return Ok(FlexiSwapValuation {
                    npv: upper_swap_npv,
                    upper_swap_npv,
                    prepayment_option_value: T::zero(),
                });
            }

            // Collect critical notional knots on alive periods, preserving AD-distinct knots
            // and tracking exact `(min_idx, max_idx)` and origin period per knot.
            let n_alive = periods.len() - first_alive;
            let mut raw_knots: Vec<(T, usize, bool, usize)> = Vec::with_capacity(2 * n_alive);
            for (rel_i, p) in periods[first_alive..].iter().enumerate() {
                raw_knots.push((p.min_notional, first_alive + rel_i, false, rel_i));
                raw_knots.push((p.max_notional, first_alive + rel_i, true, rel_i));
            }
            raw_knots.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));

            let mut levels: Vec<T> = Vec::with_capacity(raw_knots.len());
            let mut level_origin: Vec<usize> = Vec::with_capacity(raw_knots.len());
            let mut min_idx = vec![0usize; n_alive];
            let mut max_idx = vec![0usize; n_alive];
            for (k, period_idx, is_max, rel_i) in raw_knots {
                let idx = if !k.has_nonzero_derivative_lanes() {
                    if let Some(existing) = levels.iter().position(|prev| {
                        !prev.has_nonzero_derivative_lanes()
                            && (k.val() - prev.val()).abs() <= 1e-13
                    }) {
                        existing
                    } else {
                        let new_idx = levels.len();
                        levels.push(k);
                        level_origin.push(period_idx);
                        new_idx
                    }
                } else {
                    let new_idx = levels.len();
                    levels.push(k);
                    level_origin.push(period_idx);
                    new_idx
                };
                if is_max {
                    max_idx[rel_i] = idx;
                } else {
                    min_idx[rel_i] = idx;
                }
            }

            let n_levels = levels.len();
            if n_levels == 1
                && !periods[first_alive..]
                    .iter()
                    .any(|p| (p.max_notional - p.min_notional).has_nonzero_derivative_lanes())
            {
                return Ok(FlexiSwapValuation {
                    npv: upper_swap_npv,
                    upper_swap_npv,
                    prepayment_option_value: T::zero(),
                });
            }

            let gsr = rebind_gsr_for_periods(model, &periods[first_alive..])?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let raw_p0_star = discount.discount_factor(gsr.forward_measure_time());
            let p0_t_star = if raw_p0_star.all_lanes_finite() && raw_p0_star.val() > 0.0 {
                raw_p0_star
            } else {
                T::one()
            };

            if gsr.is_deterministic() {
                let mut v_next = vec![T::zero(); n_levels];
                let mut u_upper_det = T::zero();
                for i in (first_alive..periods.len()).rev() {
                    let rel_i = i - first_alive;
                    let p = &periods[i];
                    let dec = p.decision_date();
                    let t_dec = gsr.time_from_reference(dec)?;
                    let num = gsr.numeraire(disc_origin.at(dec)?, p0_t_star, t_dec, T::zero());
                    let u_i = period_unit_npv_at(
                        swap.side(),
                        p,
                        dec,
                        T::zero(),
                        &gsr,
                        market,
                        &disc_origin,
                    )? / num;
                    u_upper_det += p.max_notional * u_i;

                    let next_max_v = periods.get(i + 1).map(|pn| pn.max_notional.val());
                    let mut v_curr = vec![T::zero(); n_levels];
                    for (l, vc) in v_curr.iter_mut().enumerate() {
                        *vc = eval_flexi_period_choice(
                            i,
                            p,
                            next_max_v,
                            &levels,
                            &level_origin,
                            min_idx[rel_i],
                            max_idx[rel_i],
                            l,
                            u_i,
                            swap.option_position(),
                            |m| v_next[m],
                        );
                    }
                    v_next = v_curr;
                }
                let init_idx = max_idx[0];
                let opt_val = (v_next[init_idx] - u_upper_det) * p0_t_star * npv_scale;
                let npv = upper_swap_npv + opt_val;
                return npv
                    .all_lanes_finite()
                    .then_some(FlexiSwapValuation {
                        npv,
                        upper_swap_npv,
                        prepayment_option_value: opt_val,
                    })
                    .ok_or(FlexiBgsError::InvalidValue);
            }

            let is_call = (swap.side() == SwapType::Payer)
                ^ (swap.option_position() == FlexiOptionPosition::Long);
            let n_pts = self.grid.total_points();
            let step = 2.0 * self.grid.std_devs / (n_pts - 1) as f64;
            let z_nodes = self.grid.z_nodes();
            let need_spline = !matches!(self.grid.integration, GsrGridIntegration::PiecewiseLinear);
            let gh_storage = match self.grid.integration {
                GsrGridIntegration::GaussHermite { order } => {
                    Some(probabilist_gauss_hermite(order).map_err(|_| FlexiBgsError::InvalidGrid)?)
                }
                _ => None,
            };
            let gh_ref = gh_storage.as_ref().map(|r| (r.nodes(), r.weights()));

            let mut v_next = vec![vec![T::zero(); n_pts]; n_levels];
            let mut u_upper_next = vec![T::zero(); n_pts];
            let mut next_time: Option<f64> = None;

            for i in (first_alive..periods.len()).rev() {
                let rel_i = i - first_alive;
                let p = &periods[i];
                let dec = p.decision_date();
                let t_dec = gsr.time_from_reference(dec)?;
                let p0_dec = disc_origin.at(dec)?;

                let v_splines: Vec<UniformLagrangeSpline<T>> = if next_time.is_some() && need_spline
                {
                    v_next
                        .iter()
                        .map(|slice| UniformLagrangeSpline::fit(-self.grid.std_devs, step, slice))
                        .collect()
                } else {
                    Vec::new()
                };
                let u_spline = if next_time.is_some() && need_spline {
                    Some(UniformLagrangeSpline::fit(
                        -self.grid.std_devs,
                        step,
                        &u_upper_next,
                    ))
                } else {
                    None
                };
                let trans = next_time.and_then(|t1| gsr.standardized_transition(t_dec, t1));

                let mut v_rolled = vec![vec![T::zero(); n_pts]; n_levels];
                let mut u_rolled = vec![T::zero(); n_pts];
                if let Some((rho, sd)) = trans {
                    for (k, &zk) in z_nodes.iter().enumerate() {
                        u_rolled[k] = rollback_expectation_at(
                            &u_upper_next,
                            u_spline.as_ref(),
                            gh_ref,
                            self.grid,
                            &z_nodes,
                            rho,
                            sd,
                            zk,
                            is_call,
                        );
                        for l in 0..n_levels {
                            v_rolled[l][k] = rollback_expectation_at(
                                &v_next[l],
                                v_splines.get(l),
                                gh_ref,
                                self.grid,
                                &z_nodes,
                                rho,
                                sd,
                                zk,
                                is_call,
                            );
                        }
                    }
                }

                let mut v_curr = vec![vec![T::zero(); n_pts]; n_levels];
                let mut u_upper_curr = vec![T::zero(); n_pts];
                let next_max_v = periods.get(i + 1).map(|pn| pn.max_notional.val());

                for (k, &zk) in z_nodes.iter().enumerate() {
                    let zt = T::from_f64(zk);
                    let num = gsr.numeraire(p0_dec, p0_t_star, t_dec, zt);
                    let u_i =
                        period_unit_npv_at(swap.side(), p, dec, zt, &gsr, market, &disc_origin)?
                            / num;
                    u_upper_curr[k] = u_rolled[k] + p.max_notional * u_i;

                    for (l, vc_row) in v_curr.iter_mut().enumerate() {
                        vc_row[k] = eval_flexi_period_choice(
                            i,
                            p,
                            next_max_v,
                            &levels,
                            &level_origin,
                            min_idx[rel_i],
                            max_idx[rel_i],
                            l,
                            u_i,
                            swap.option_position(),
                            |m| v_rolled[m][k],
                        );
                    }
                }

                v_next = v_curr;
                u_upper_next = u_upper_curr;
                next_time = Some(t_dec);
            }

            // Roll back from t_first_alive to t = 0 (z = 0).
            let init_idx = max_idx[0];
            let t_first = next_time.unwrap();
            let (v0, u0) = if t_first <= 0.0 {
                let mid = n_pts / 2;
                (v_next[init_idx][mid], u_upper_next[mid])
            } else {
                let (rho0, sd0) = gsr
                    .standardized_transition(0.0, t_first)
                    .ok_or(FlexiBgsError::InvalidClock)?;
                let v_sp = need_spline.then(|| {
                    UniformLagrangeSpline::fit(-self.grid.std_devs, step, &v_next[init_idx])
                });
                let u_sp = need_spline
                    .then(|| UniformLagrangeSpline::fit(-self.grid.std_devs, step, &u_upper_next));
                (
                    rollback_expectation_at(
                        &v_next[init_idx],
                        v_sp.as_ref(),
                        gh_ref,
                        self.grid,
                        &z_nodes,
                        rho0,
                        sd0,
                        0.0,
                        is_call,
                    ),
                    rollback_expectation_at(
                        &u_upper_next,
                        u_sp.as_ref(),
                        gh_ref,
                        self.grid,
                        &z_nodes,
                        rho0,
                        sd0,
                        0.0,
                        is_call,
                    ),
                )
            };

            let opt_val = (v0 - u0) * p0_t_star * npv_scale;
            let npv = upper_swap_npv + opt_val;
            if ![npv, upper_swap_npv, opt_val]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(FlexiBgsError::InvalidValue);
            }

            Ok(FlexiSwapValuation {
                npv,
                upper_swap_npv,
                prepayment_option_value: opt_val,
            })
        })
    }
}

// =============================================================================
// Engine 2: FlexiSwapSwaptionReplicationEngine
// =============================================================================

/// Decomposed horizontal notional slice in [`FlexiSwapSwaptionReplicationEngine`]
/// (Jamshidian 2005, *"Replication of Flexi-Swaps"*).
#[derive(Clone, Debug, PartialEq)]
pub struct FlexiSwapReplicationSlice<T: Real = f64> {
    pub start_period: usize,
    pub end_period: usize,
    pub notional: T,
    pub exercise_periods: Vec<usize>,
    pub is_european_vanilla: bool,
    pub unit_swaption_npv: T,
    pub slice_npv: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FlexiSwapReplicationResult<T: Real = f64> {
    pub npv: T,
    pub upper_swap_npv: T,
    pub prepayment_option_value: T,
    pub slices: Vec<FlexiSwapReplicationSlice<T>>,
}

/// Jamshidian (2005) / ORE horizontal tranche decomposition engine for [`DatedFlexiSwap`].
///
/// Decomposes optional notional reductions $[N_i^{\min}, N_i^{\max}]$ into independent horizontal
/// tranches, pricing 1-exercise tranches via exact analytical Jamshidian 1F Gaussian bond/swaplet
/// decomposition (or grid rollback) and multi-exercise tranches via Bermudan `DatedGsrModel`
/// state-grid swaptions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexiSwapSwaptionReplicationEngine {
    pub grid: GsrSwaptionGrid,
    /// When `true` (default), single-exercise slices are priced in exact analytical closed form
    /// under `DatedGsrModel` via single-crossing root + `try_ift_lift_1d` + `norm_cdf`.
    pub analytic_european_slices: bool,
}

impl Default for FlexiSwapSwaptionReplicationEngine {
    fn default() -> Self {
        Self {
            grid: GsrSwaptionGrid::new(64, 7.0),
            analytic_european_slices: true,
        }
    }
}

impl FlexiSwapSwaptionReplicationEngine {
    pub fn new(grid: GsrSwaptionGrid) -> Self {
        Self {
            grid,
            analytic_european_slices: true,
        }
    }

    pub fn with_analytic_european_slices(mut self, enabled: bool) -> Self {
        self.analytic_european_slices = enabled;
        self
    }

    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedFlexiSwap<T>,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<FlexiSwapReplicationResult<T>, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            if !self.grid.valid() || model.has_zero_vol_with_nonzero_derivatives() {
                return Err(FlexiBgsError::InvalidGrid);
            }
            let origin = model.reference_date();
            if origin != market.as_of
                || discount.reference_date() != origin
                || !dates.valid(origin, origin)
            {
                return Err(FlexiBgsError::InvalidClock);
            }

            let upper_swap_npv =
                swap.upper_bound_vanilla_npv(market, discount, discount_clock, dates)?;
            let periods = swap.periods();
            let first_alive = periods.partition_point(|p| p.decision_date() <= origin);
            if first_alive >= periods.len() {
                return Ok(FlexiSwapReplicationResult {
                    npv: upper_swap_npv,
                    upper_swap_npv,
                    prepayment_option_value: T::zero(),
                    slices: Vec::new(),
                });
            }

            // Build effective non-increasing lower notional bound accounting for `can_prepay`.
            let n = periods.len();
            let mut eff_lower = Vec::with_capacity(n);
            for i in 0..n {
                if i < first_alive {
                    eff_lower.push(periods[i].max_notional);
                } else if periods[i].can_prepay {
                    eff_lower.push(periods[i].min_notional);
                } else if i == 0 {
                    eff_lower.push(periods[i].max_notional);
                } else {
                    let prev = eff_lower[i - 1];
                    let mx = periods[i].max_notional;
                    eff_lower.push(if prev.val() <= mx.val() { prev } else { mx });
                }
            }

            // Decompose `[eff_lower, max_notional]` into horizontal tranches `(start_idx, end_idx, notional)`.
            let mut raw_slices: Vec<(usize, usize, T, Vec<usize>)> = Vec::new();
            for i in first_alive..n {
                let mut curr_upper = if i == first_alive {
                    periods[i].max_notional
                } else {
                    let prev_lo = eff_lower[i - 1];
                    let mx = periods[i].max_notional;
                    if prev_lo.val() <= mx.val() {
                        prev_lo
                    } else {
                        mx
                    }
                };
                let curr_lower = eff_lower[i];
                if (curr_upper.val() - curr_lower.val()) > 1e-13
                    || (curr_upper - curr_lower).has_nonzero_derivative_lanes()
                {
                    for j in i..n {
                        let next_upper = if j + 1 < n {
                            periods[j + 1].max_notional
                        } else {
                            T::zero()
                        };
                        let step_down = next_upper.val() < curr_upper.val() - 1e-14
                            || ((curr_upper.val() - next_upper.val()).abs() <= 1e-14
                                && curr_upper.val() > curr_lower.val() + 1e-14
                                && (curr_upper.has_nonzero_derivative_lanes()
                                    || next_upper.has_nonzero_derivative_lanes())
                                && (curr_upper - next_upper).has_nonzero_derivative_lanes());
                        if step_down
                            && ((curr_upper.val() - curr_lower.val()) > 1e-14
                                || (curr_upper - curr_lower).has_nonzero_derivative_lanes())
                        {
                            let d1 = curr_upper - next_upper;
                            let d2 = curr_upper - curr_lower;
                            let vol = if d1.val() <= d2.val() { d1 } else { d2 };
                            if vol.val() > 1e-14 || vol.has_nonzero_derivative_lanes() {
                                let ex_periods: Vec<usize> =
                                    (i..=j).filter(|&p_idx| periods[p_idx].can_prepay).collect();
                                if !ex_periods.is_empty() {
                                    raw_slices.push((i, j + 1, vol, ex_periods));
                                }
                                curr_upper = if next_upper.val() >= curr_lower.val() {
                                    next_upper
                                } else {
                                    curr_lower
                                };
                            }
                        }
                    }
                }
            }

            let gsr = rebind_gsr_for_periods(model, &periods[first_alive..])?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let raw_p0_star = discount.discount_factor(gsr.forward_measure_time());
            let p0_t_star = if raw_p0_star.all_lanes_finite() && raw_p0_star.val() > 0.0 {
                raw_p0_star
            } else {
                T::one()
            };
            // Long holder cancels when underlying < 0 (opposite swaption); Short party faces
            // counterparty cancellation when underlying > 0 (same-side swaption, subtracted).
            let (cancel_side, pos_sign) = match (swap.side(), swap.option_position()) {
                (SwapType::Payer, FlexiOptionPosition::Long) => (SwapType::Receiver, 1.0),
                (SwapType::Receiver, FlexiOptionPosition::Long) => (SwapType::Payer, 1.0),
                (SwapType::Payer, FlexiOptionPosition::Short) => (SwapType::Payer, -1.0),
                (SwapType::Receiver, FlexiOptionPosition::Short) => (SwapType::Receiver, -1.0),
            };

            // Partition horizontal slices into connected components under the vertical-monotonicity
            // coupling graph: slices `a` and `b` with `a.end < b.end` and overlapping exercise
            // sets are separable iff `a.end` is itself a prepayment date (`a.end in b.ex`).
            let m_slices = raw_slices.len();
            let mut visited = vec![false; m_slices];
            let mut components: Vec<Vec<usize>> = Vec::new();
            for start_k in 0..m_slices {
                if visited[start_k] {
                    continue;
                }
                let mut stack = vec![start_k];
                visited[start_k] = true;
                let mut comp = Vec::new();
                while let Some(u) = stack.pop() {
                    comp.push(u);
                    let (_, eu, _, exu) = &raw_slices[u];
                    for (v, vis) in visited.iter_mut().enumerate() {
                        if *vis {
                            continue;
                        }
                        let (_, ev, _, exv) = &raw_slices[v];
                        let coupled = if *eu < *ev {
                            exercises_intersect(exu, exv) && exv.binary_search(eu).is_err()
                        } else if *ev < *eu {
                            exercises_intersect(exu, exv) && exu.binary_search(ev).is_err()
                        } else {
                            false
                        };
                        if coupled {
                            *vis = true;
                            stack.push(v);
                        }
                    }
                }
                comp.sort_unstable();
                components.push(comp);
            }

            let mut slices = Vec::with_capacity(m_slices);
            let mut total_opt = T::zero();

            for comp in components {
                if comp.len() == 1 {
                    let (s_idx, e_idx, slice_nom, ref ex_periods) = raw_slices[comp[0]];
                    let is_euro = ex_periods.len() == 1;
                    let unit_swaption = if is_euro && self.analytic_european_slices {
                        price_analytic_european_slice_swaption(
                            cancel_side,
                            &periods[s_idx..e_idx],
                            periods[ex_periods[0]].decision_date(),
                            &gsr,
                            market,
                            &disc_origin,
                            npv_scale,
                        )?
                    } else {
                        price_bermudan_slice_swaption(
                            cancel_side,
                            &periods[s_idx..e_idx],
                            s_idx,
                            ex_periods,
                            &gsr,
                            market,
                            &disc_origin,
                            p0_t_star,
                            npv_scale,
                            self.grid,
                        )?
                    };
                    let slice_npv = slice_nom * unit_swaption * pos_sign;
                    total_opt += slice_npv;
                    slices.push(FlexiSwapReplicationSlice {
                        start_period: s_idx,
                        end_period: e_idx,
                        notional: slice_nom,
                        exercise_periods: ex_periods.clone(),
                        is_european_vanilla: is_euro,
                        unit_swaption_npv: unit_swaption,
                        slice_npv,
                    });
                } else {
                    // Coupled non-separable component: price slices jointly in bottom-to-top order
                    // via exact 1D GSR backward DP enforcing vertical notional monotonicity.
                    let bottom_to_top: Vec<(usize, usize, T)> = comp
                        .iter()
                        .rev()
                        .map(|&idx| {
                            let (s_idx, e_idx, nom, _) = raw_slices[idx];
                            (s_idx, e_idx, nom)
                        })
                        .collect();
                    let comp_val = price_coupled_slice_group(
                        cancel_side,
                        periods,
                        &bottom_to_top,
                        &gsr,
                        market,
                        &disc_origin,
                        p0_t_star,
                        npv_scale,
                        self.grid,
                    )?;
                    let comp_opt = comp_val * pos_sign;
                    total_opt += comp_opt;

                    let comp_nom = comp
                        .iter()
                        .fold(T::zero(), |acc, &idx| acc + raw_slices[idx].2);
                    let avg_unit = if comp_nom.val() > 1e-15 {
                        comp_val / comp_nom
                    } else {
                        T::zero()
                    };
                    for &idx in &comp {
                        let (s_idx, e_idx, slice_nom, ref ex_periods) = raw_slices[idx];
                        slices.push(FlexiSwapReplicationSlice {
                            start_period: s_idx,
                            end_period: e_idx,
                            notional: slice_nom,
                            exercise_periods: ex_periods.clone(),
                            is_european_vanilla: false,
                            unit_swaption_npv: avg_unit,
                            slice_npv: slice_nom * avg_unit * pos_sign,
                        });
                    }
                }
            }

            let npv = upper_swap_npv + total_opt;
            if ![npv, upper_swap_npv, total_opt]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(FlexiBgsError::InvalidValue);
            }

            Ok(FlexiSwapReplicationResult {
                npv,
                upper_swap_npv,
                prepayment_option_value: total_opt,
                slices,
            })
        })
    }
}

/// Exact analytical 1-factor Gaussian Jamshidian / exponential-sum pricing for a single-exercise
/// European slice swaption (supporting both single-curve and multi-curve projection/discounting).
fn price_analytic_european_slice_swaption<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    cancel_side: SwapType,
    slice_periods: &[FlexiSwapPeriod<T>],
    expiry: Date,
    model: &DatedGsrModel<T>,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
    npv_scale: T,
) -> Result<T, FlexiBgsError> {
    let t_exp = model.time_from_reference(expiry)?;
    let p0_exp = disc_d.at(expiry)?;
    let y_exp = model.state_variance(t_exp);

    if t_exp <= 0.0 || y_exp.val() <= 0.0 || model.is_deterministic() {
        let u0 =
            slice_periods
                .iter()
                .try_fold(T::zero(), |acc, p| -> Result<T, FlexiBgsError> {
                    Ok(acc
                        + period_unit_npv_at(
                            cancel_side,
                            p,
                            expiry,
                            T::zero(),
                            model,
                            market,
                            disc_d,
                        )?)
                })?;
        return Ok((u0 * p0_exp).max_val(T::zero()) * npv_scale);
    }

    // Build exact exponential terms under the `expiry`-forward measure Q^{expiry}:
    // At expiry, let x_{t_exp} = sqrt(y_exp) * w, w ~ N(0, 1) under Q^{expiry}.
    // For any date T >= expiry, P_d(expiry, T; w) = (P_d(0,T)/P_d(0,expiry)) * exp(-g_T*sqrt(y)*w - 0.5*g_T^2*y).
    // Thus E_0[Payoff^+ / B(expiry)] = P_d(0, expiry) * E^{Q^{expiry}}[U(w)^+] where
    // P_d(0, expiry) * U(w) = sum_k c_k * exp(beta_k * w - 0.5 * beta_k^2)!
    // Notice E[c_k * exp(beta_k * w - 0.5 * beta_k^2) * 1_{w > w*}] = c_k * Phi(beta_k - w*),
    // and for 1_{w < w*} it is c_k * Phi(w* - beta_k)!
    let sqrt_y = y_exp.sqrt();
    let flt_sign = if cancel_side == SwapType::Payer {
        1.0
    } else {
        -1.0
    };
    let fxd_sign = -flt_sign;

    // Each term `(c_k, beta_k)` contributes `c_k * exp(beta_k * w - 0.5 * beta_k^2)` to `P_d(0, expiry) * U(w)`.
    let mut terms: Vec<(T, T)> = Vec::new();
    for p in slice_periods {
        let t_fix_pay = model.time_from_reference(p.fixed_payment_date)?;
        let g_fix = model.g_factor(t_exp, t_fix_pay);
        let c_fix = p.fixed_rate
            * (p.fixed_accrual_fraction * fxd_sign)
            * disc_d.at(p.fixed_payment_date)?;
        terms.push((c_fix, -g_fix * sqrt_y));

        for c in &p.floating_coupons {
            let pay = c.payment_date();
            let t_pay = model.time_from_reference(pay)?;
            let g_pay = model.g_factor(t_exp, t_pay);
            let p0_pay = disc_d.at(pay)?;
            let acc = c.accrual_fraction();

            if p.spread.val() != 0.0 || p.spread.has_nonzero_derivative_lanes() {
                terms.push((p.spread * (acc * flt_sign) * p0_pay, -g_pay * sqrt_y));
            }
            if p.gearing.val() != 0.0 || p.gearing.has_nonzero_derivative_lanes() {
                let fix = c.fixing_date();
                if let Some(hist) =
                    c.index()
                        .historical_fixing(fix, market.as_of, market.policy, market.history)?
                {
                    terms.push((
                        (p.gearing * hist) * (acc * flt_sign) * p0_pay,
                        -g_pay * sqrt_y,
                    ));
                } else {
                    if fix < expiry {
                        return Err(FlexiBgsError::UnresolvedFixing(fix, expiry));
                    }
                    let s = c.fixing_value_date();
                    let e = c.fixing_end_date();
                    let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
                    let mut log_g = forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                    if pay != e {
                        let t_fix = model.time_from_reference(fix)?;
                        if t_fix > t_exp {
                            let ts = model.time_from_reference(s)?;
                            let te = model.time_from_reference(e)?;
                            let gf_e = model.g_factor(t_fix, te);
                            let v_step = model.conditional_variance(t_exp, t_fix);
                            log_g += v_step
                                * (model.g_factor(t_fix, ts) - gf_e)
                                * (model.g_factor(t_fix, t_pay) - gf_e);
                        }
                    }
                    let ts = model.time_from_reference(s)?;
                    let te = model.time_from_reference(e)?;
                    let gs = model.g_factor(t_exp, ts);
                    let ge = model.g_factor(t_exp, te);
                    let dg = ge - gs;
                    let mult = p.gearing * ((acc / tau_idx) * flt_sign) * p0_pay;
                    // P_f(t_exp, s; w)/P_f(t_exp, e; w) * P_d(t_exp, pay; w)
                    // has w-coefficient (dg - g_pay)*sqrt_y and deterministic mean:
                    // exp(log_g + 0.5*(ge^2 - gs^2)*y - g_pay*0.5*?):
                    // Check carefully:
                    // At x = sqrt_y * w:
                    // P_f(s)/P_f(e) = exp(log_g + (ge - gs)*sqrt_y*w + 0.5*(ge^2 - gs^2)*y_exp)
                    // P_d(pay) = (p0_pay / p0_exp) * exp(-g_pay*sqrt_y*w - 0.5*g_pay^2*y_exp)
                    // Multiply by p0_exp:
                    // p0_pay * exp(log_g + (dg - g_pay)*sqrt_y*w + 0.5*(ge^2 - gs^2 - g_pay^2)*y_exp)
                    // Write beta_1 = (dg - g_pay)*sqrt_y:
                    // 0.5*(ge^2 - gs^2 - g_pay^2)*y_exp = -0.5*beta_1^2 + (dg*ge - ?):
                    // Wait: 0.5*(ge^2 - gs^2 - g_pay^2) + 0.5*(ge - gs - g_pay)^2
                    //     = 0.5*(ge^2 - gs^2 - g_pay^2 + ge^2 + gs^2 + g_pay^2 - 2*ge*gs - 2*(ge-gs)*g_pay)
                    //     = ge*(ge - gs) - (ge - gs)*g_pay = dg * (ge - g_pay)!
                    // When pay == e (standard), ge == g_pay so dg * (ge - g_pay) == 0!
                    let beta_1 = (dg - g_pay) * sqrt_y;
                    let conv_shift = dg * (ge - g_pay) * y_exp;
                    let c_1 = mult * (log_g + conv_shift).exp();
                    terms.push((c_1, beta_1));
                    terms.push((-mult, -g_pay * sqrt_y));
                }
            }
        }
    }

    let eval_f64 = |w: f64| -> f64 {
        let mut acc = 0.0;
        for (c, b) in &terms {
            let bv = b.val();
            acc += c.val() * (bv * w - 0.5 * bv * bv).exp();
        }
        acc
    };

    // Payer swaption increases with w; Receiver swaption decreases with w.
    let f_lo = eval_f64(-16.0);
    let f_hi = eval_f64(16.0);
    if f_lo <= 0.0 && f_hi <= 0.0 {
        return Ok(T::zero());
    }
    if f_lo >= 0.0 && f_hi >= 0.0 {
        let sum_all = terms.iter().fold(T::zero(), |a, (c, _)| a + *c);
        return Ok(sum_all * npv_scale);
    }

    let w_star_0 =
        brent_solve(eval_f64, -16.0, 16.0, 1e-14, 200).map_err(|_| FlexiBgsError::InvalidValue)?;
    let w_t0 = T::from_f64(w_star_0);
    let mut r_val = T::zero();
    let mut r_dw = T::zero();
    let mut r_dww = 0.0;
    for &(c, b) in &terms {
        let term = c * (b * w_t0 - b * b * 0.5).exp();
        r_val += term;
        r_dw += term * b;
        r_dww += term.val() * b.val() * b.val();
    }
    let w_star = if r_dw.val().abs() > 1e-15 {
        let inv = 1.0 / r_dw.val().abs();
        try_ift_lift_1d(w_star_0, |_| r_val * inv, r_dw * inv, r_dww * inv).unwrap_or(w_t0)
    } else {
        w_t0
    };

    let exerc_upper = cancel_side == SwapType::Payer;
    let mut pv0 = T::zero();
    for &(c, b) in &terms {
        let prob = if exerc_upper {
            (b - w_star).norm_cdf()
        } else {
            (w_star - b).norm_cdf()
        };
        pv0 += c * prob;
    }
    Ok(pv0 * npv_scale)
}

#[allow(clippy::too_many_arguments)]
fn price_bermudan_slice_swaption<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    cancel_side: SwapType,
    slice_periods: &[FlexiSwapPeriod<T>],
    slice_start_idx: usize,
    ex_periods: &[usize],
    model: &DatedGsrModel<T>,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
    p0_t_star: T,
    npv_scale: T,
    grid: GsrSwaptionGrid,
) -> Result<T, FlexiBgsError> {
    if model.is_deterministic() {
        let mut best = T::zero();
        for &ex_idx in ex_periods {
            let dec = slice_periods[ex_idx - slice_start_idx].decision_date();
            let t_dec = model.time_from_reference(dec)?;
            let mut u_sum = T::zero();
            for p in &slice_periods[(ex_idx - slice_start_idx)..] {
                u_sum += period_unit_npv_at(cancel_side, p, dec, T::zero(), model, market, disc_d)?;
            }
            let num = model.numeraire(disc_d.at(dec)?, p0_t_star, t_dec, T::zero());
            best = best.max_val((u_sum / num).max_val(T::zero()));
        }
        return Ok(best * p0_t_star * npv_scale);
    }

    let is_call = cancel_side == SwapType::Payer;
    let n_pts = grid.total_points();
    let step = 2.0 * grid.std_devs / (n_pts - 1) as f64;
    let z_nodes = grid.z_nodes();
    let need_spline = !matches!(grid.integration, GsrGridIntegration::PiecewiseLinear);
    let gh_storage = match grid.integration {
        GsrGridIntegration::GaussHermite { order } => {
            Some(probabilist_gauss_hermite(order).map_err(|_| FlexiBgsError::InvalidGrid)?)
        }
        _ => None,
    };
    let gh_ref = gh_storage.as_ref().map(|r| (r.nodes(), r.weights()));

    let mut v_next = vec![T::zero(); n_pts];
    let mut u_next = vec![T::zero(); n_pts];
    let mut next_time: Option<f64> = None;

    let first_ex_rel = ex_periods[0] - slice_start_idx;
    for rel_i in (first_ex_rel..slice_periods.len()).rev() {
        let p = &slice_periods[rel_i];
        let dec = p.decision_date();
        let t_dec = model.time_from_reference(dec)?;
        let p0_dec = disc_d.at(dec)?;
        let is_ex = ex_periods.binary_search(&(slice_start_idx + rel_i)).is_ok();

        let v_sp = (next_time.is_some() && need_spline)
            .then(|| UniformLagrangeSpline::fit(-grid.std_devs, step, &v_next));
        let u_sp = (next_time.is_some() && need_spline)
            .then(|| UniformLagrangeSpline::fit(-grid.std_devs, step, &u_next));
        let trans = next_time.and_then(|t1| model.standardized_transition(t_dec, t1));

        let mut v_curr = vec![T::zero(); n_pts];
        let mut u_curr = vec![T::zero(); n_pts];

        for (k, &zk) in z_nodes.iter().enumerate() {
            let (vr, ur) = if let Some((rho, sd)) = trans {
                (
                    rollback_expectation_at(
                        &v_next,
                        v_sp.as_ref(),
                        gh_ref,
                        grid,
                        &z_nodes,
                        rho,
                        sd,
                        zk,
                        is_call,
                    ),
                    rollback_expectation_at(
                        &u_next,
                        u_sp.as_ref(),
                        gh_ref,
                        grid,
                        &z_nodes,
                        rho,
                        sd,
                        zk,
                        is_call,
                    ),
                )
            } else {
                (T::zero(), T::zero())
            };
            let zt = T::from_f64(zk);
            let num = model.numeraire(p0_dec, p0_t_star, t_dec, zt);
            let u_i = period_unit_npv_at(cancel_side, p, dec, zt, model, market, disc_d)? / num;
            let u_tot = ur + u_i;
            u_curr[k] = u_tot;
            v_curr[k] = if is_ex { vr.max_val(u_tot) } else { vr };
        }
        v_next = v_curr;
        u_next = u_curr;
        next_time = Some(t_dec);
    }

    let t_first = next_time.unwrap();
    let v0 = if t_first <= 0.0 {
        v_next[n_pts / 2]
    } else {
        let (rho0, sd0) = model
            .standardized_transition(0.0, t_first)
            .ok_or(FlexiBgsError::InvalidClock)?;
        let v_sp = need_spline.then(|| UniformLagrangeSpline::fit(-grid.std_devs, step, &v_next));
        rollback_expectation_at(
            &v_next,
            v_sp.as_ref(),
            gh_ref,
            grid,
            &z_nodes,
            rho0,
            sd0,
            0.0,
            is_call,
        )
    };
    Ok(v0 * p0_t_star * npv_scale)
}

fn exercises_intersect(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

/// Exact 1D GSR backward DP for a coupled (non-separable) connected component of horizontal
/// slices ordered bottom-to-top `(start_period, end_period, notional)`, enforcing vertical
/// notional monotonicity across shared prepayment decision dates.
#[allow(clippy::too_many_arguments)]
fn price_coupled_slice_group<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    cancel_side: SwapType,
    periods: &[FlexiSwapPeriod<T>],
    bottom_to_top: &[(usize, usize, T)],
    model: &DatedGsrModel<T>,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
    p0_t_star: T,
    npv_scale: T,
    grid: GsrSwaptionGrid,
) -> Result<T, FlexiBgsError> {
    let r = bottom_to_top.len();
    let p_start = bottom_to_top.iter().map(|s| s.0).min().unwrap();
    let p_end = bottom_to_top.iter().map(|s| s.1).max().unwrap();

    let active_bounds = |i: usize| -> (usize, usize) {
        let alive_start = bottom_to_top.iter().position(|s| s.0 <= i).unwrap_or(r);
        let alive_end = bottom_to_top.iter().position(|s| s.1 <= i).unwrap_or(r);
        (alive_start, alive_end)
    };

    if model.is_deterministic() {
        let mut v_next = vec![T::zero(); r + 1];
        for i in (p_start..p_end).rev() {
            let p = &periods[i];
            let dec = p.decision_date();
            let t_dec = model.time_from_reference(dec)?;
            let num = model.numeraire(disc_d.at(dec)?, p0_t_star, t_dec, T::zero());
            let u_i =
                period_unit_npv_at(cancel_side, p, dec, T::zero(), model, market, disc_d)? / num;
            let (alive_start, alive_end) = active_bounds(i);

            let mut v_curr = vec![T::zero(); r + 1];
            if alive_start >= alive_end {
                for (q, vc) in v_curr.iter_mut().enumerate().skip(alive_start) {
                    *vc = v_next[q.min(alive_end)];
                }
            } else {
                let mut cancelled_nom = vec![T::zero(); alive_end + 1];
                for q in (alive_start..alive_end).rev() {
                    cancelled_nom[q] = cancelled_nom[q + 1] + bottom_to_top[q].2;
                }
                for q in alive_start..=alive_end {
                    if !p.can_prepay {
                        v_curr[q] = cancelled_nom[q] * u_i + v_next[q];
                    } else {
                        let mut best = cancelled_nom[q] * u_i + v_next[q];
                        for qp in alive_start..q {
                            best = best.max_val(cancelled_nom[qp] * u_i + v_next[qp]);
                        }
                        v_curr[q] = best;
                    }
                }
                let top_val = v_curr[alive_end];
                for vc in &mut v_curr[(alive_end + 1)..=r] {
                    *vc = top_val;
                }
            }
            v_next = v_curr;
        }
        return Ok(v_next[r] * p0_t_star * npv_scale);
    }

    let is_call = cancel_side == SwapType::Payer;
    let n_pts = grid.total_points();
    let step = 2.0 * grid.std_devs / (n_pts - 1) as f64;
    let z_nodes = grid.z_nodes();
    let need_spline = !matches!(grid.integration, GsrGridIntegration::PiecewiseLinear);
    let gh_storage = match grid.integration {
        GsrGridIntegration::GaussHermite { order } => {
            Some(probabilist_gauss_hermite(order).map_err(|_| FlexiBgsError::InvalidGrid)?)
        }
        _ => None,
    };
    let gh_ref = gh_storage
        .as_ref()
        .map(|rule| (rule.nodes(), rule.weights()));

    let mut v_next = vec![vec![T::zero(); n_pts]; r + 1];
    let mut next_time: Option<f64> = None;

    for i in (p_start..p_end).rev() {
        let p = &periods[i];
        let dec = p.decision_date();
        let t_dec = model.time_from_reference(dec)?;
        let p0_dec = disc_d.at(dec)?;
        let (alive_start, alive_end) = active_bounds(i);

        let trans = next_time.and_then(|t1| model.standardized_transition(t_dec, t1));
        let mut v_rolled = vec![vec![T::zero(); n_pts]; r + 1];
        if let Some((rho, sd)) = trans {
            let roll_lo = alive_start.min(alive_end);
            for q in roll_lo..=alive_end {
                let sp = need_spline
                    .then(|| UniformLagrangeSpline::fit(-grid.std_devs, step, &v_next[q]));
                for (k, &zk) in z_nodes.iter().enumerate() {
                    v_rolled[q][k] = rollback_expectation_at(
                        &v_next[q],
                        sp.as_ref(),
                        gh_ref,
                        grid,
                        &z_nodes,
                        rho,
                        sd,
                        zk,
                        is_call,
                    );
                }
            }
        }

        let mut v_curr = vec![vec![T::zero(); n_pts]; r + 1];
        if alive_start >= alive_end {
            for q in alive_start..=r {
                v_curr[q] = v_rolled[q.min(alive_end)].clone();
            }
        } else {
            let mut cancelled_nom = vec![T::zero(); alive_end + 1];
            for q in (alive_start..alive_end).rev() {
                cancelled_nom[q] = cancelled_nom[q + 1] + bottom_to_top[q].2;
            }
            for (k, &zk) in z_nodes.iter().enumerate() {
                let zt = T::from_f64(zk);
                let num = model.numeraire(p0_dec, p0_t_star, t_dec, zt);
                let u_i = period_unit_npv_at(cancel_side, p, dec, zt, model, market, disc_d)? / num;
                for q in alive_start..=alive_end {
                    if !p.can_prepay {
                        v_curr[q][k] = cancelled_nom[q] * u_i + v_rolled[q][k];
                    } else {
                        let mut best = cancelled_nom[q] * u_i + v_rolled[q][k];
                        for qp in alive_start..q {
                            best = best.max_val(cancelled_nom[qp] * u_i + v_rolled[qp][k]);
                        }
                        v_curr[q][k] = best;
                    }
                }
                let top_val = v_curr[alive_end][k];
                for vc in &mut v_curr[(alive_end + 1)..=r] {
                    vc[k] = top_val;
                }
            }
        }
        v_next = v_curr;
        next_time = Some(t_dec);
    }

    let t_first = next_time.unwrap();
    let v0 = if t_first <= 0.0 {
        v_next[r][n_pts / 2]
    } else {
        let (rho0, sd0) = model
            .standardized_transition(0.0, t_first)
            .ok_or(FlexiBgsError::InvalidClock)?;
        let v_sp =
            need_spline.then(|| UniformLagrangeSpline::fit(-grid.std_devs, step, &v_next[r]));
        rollback_expectation_at(
            &v_next[r],
            v_sp.as_ref(),
            gh_ref,
            grid,
            &z_nodes,
            rho0,
            sd0,
            0.0,
            is_call,
        )
    };
    Ok(v0 * p0_t_star * npv_scale)
}

// =============================================================================
// 2. DatedBalanceGuaranteedSwap & BgsPrepaymentModel
// =============================================================================

/// Smooth $C^\infty$ logistic / hyperbolic-tangent prepayment model for [`DatedBalanceGuaranteedSwap`]:
/// $$\text{CPR}(\Delta r) = \text{base\_cpr} + (\text{max\_cpr} - \text{base\_cpr}) \frac{1}{1 + \exp(\text{incentive\_slope} \cdot \Delta r)},$$
/// $$\text{SMM}(\Delta r; \tau_i) = 1 - (1 - \text{CPR}(\Delta r))^{\tau_i}, \quad \Delta r = r_{\text{mtg}}(t_i, x_{t_i}) - c_{\text{pool}}.$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BgsPrepaymentModel<T: Real = f64> {
    pub pool_coupon: T,
    pub base_cpr: T,
    pub max_cpr: T,
    pub incentive_slope: T,
    pub mortgage_spread: T,
}

impl<T: Real> BgsPrepaymentModel<T> {
    pub fn new(
        pool_coupon: T,
        base_cpr: T,
        max_cpr: T,
        incentive_slope: T,
    ) -> Result<Self, FlexiBgsError> {
        Self::with_mortgage_spread(pool_coupon, base_cpr, max_cpr, incentive_slope, T::zero())
    }

    pub fn with_mortgage_spread(
        pool_coupon: T,
        base_cpr: T,
        max_cpr: T,
        incentive_slope: T,
        mortgage_spread: T,
    ) -> Result<Self, FlexiBgsError> {
        if ![
            pool_coupon,
            base_cpr,
            max_cpr,
            incentive_slope,
            mortgage_spread,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || base_cpr.val() < 0.0
            || max_cpr.val() < base_cpr.val() - 1e-14
            || max_cpr.val() >= 1.0
            || incentive_slope.val() < 0.0
        {
            return Err(FlexiBgsError::InvalidTerms);
        }
        Ok(Self {
            pool_coupon,
            base_cpr,
            max_cpr,
            incentive_slope,
            mortgage_spread,
        })
    }

    /// Annualized $\text{CPR}(r_{\text{mtg}} - c_{\text{pool}}) \in [\text{base\_cpr}, \text{max\_cpr}]$,
    /// overflow-safe and $C^\infty$ across all real `rate_diff`.
    #[inline]
    pub fn cpr(&self, rate_diff: T) -> T {
        let u = self.incentive_slope * rate_diff;
        let sig = if u.val() >= 0.0 {
            let e = (-u).exp();
            e / (T::one() + e)
        } else {
            T::one() / (T::one() + u.exp())
        };
        self.base_cpr + (self.max_cpr - self.base_cpr) * sig
    }

    /// Period survival factor $1 - \text{SMM}(\Delta r; \tau) = (1 - \text{CPR}(\Delta r))^\tau$.
    #[inline]
    pub fn survival_factor(&self, rate_diff: T, period_tau: f64) -> T {
        let cpr = self.cpr(rate_diff);
        ((-cpr).ln_1p() * period_tau).exp()
    }

    /// Single-period mortality $\text{SMM}(\Delta r; \tau) = 1 - (1 - \text{CPR}(\Delta r))^\tau$.
    #[inline]
    pub fn smm(&self, rate_diff: T, period_tau: f64) -> T {
        T::one() - self.survival_factor(rate_diff, period_tau)
    }
}

/// Dated Mortgage/Pool Balance-Guaranteed Swap (`QuantExt::BalanceGuaranteedSwap`) where pool
/// balance evolves as $B_{i+1}(x_{t_i}) = B_i (1 - \text{sched\_amort}_i)(1 - \text{SMM}(r_{\text{mtg}}(t_i, x_{t_i}) - c_{\text{pool}}))$
/// bounded by contractual notional band $[N_i^{\min}, N_i^{\max}]$.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBalanceGuaranteedSwap<T: Real = f64> {
    side: SwapType,
    index: Arc<RateIndex>,
    initial_balance: T,
    sched_amort: Vec<T>,
    prepayment: BgsPrepaymentModel<T>,
    periods: Vec<FlexiSwapPeriod<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BgsValuation<T: Real = f64> {
    pub npv: T,
    pub upper_swap_npv: T,
    pub expected_initial_notional: T,
}

/// Configuration for [`LgmBgsEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LgmBgsEngine {
    pub state_points: usize,
    pub std_devs: f64,
    pub gh_order: usize,
    pub balance_points: usize,
    /// Relative smoothing radius on `[N_min, N_max]` band corners (`0.0` uses exact clamp).
    pub band_smoothing: f64,
}

impl Default for LgmBgsEngine {
    fn default() -> Self {
        Self {
            state_points: 41,
            std_devs: 6.5,
            gh_order: 24,
            balance_points: 33,
            band_smoothing: 1e-4,
        }
    }
}

impl LgmBgsEngine {
    pub fn valid(&self) -> bool {
        self.state_points >= 5
            && self.std_devs.is_finite()
            && self.std_devs > 0.0
            && (4..=128).contains(&self.gh_order)
            && self.balance_points >= 5
            && self.band_smoothing.is_finite()
            && self.band_smoothing >= 0.0
    }
}

/// Unclamped natural cubic spline ($C^2$ smooth everywhere, exact linear operator on `y` with
/// zero slope-limiter kinks, preserving smooth `Dual2` Hessians).
struct SmoothNaturalCubicSpline<T: Real> {
    x0: f64,
    h: f64,
    n: usize,
    y: Vec<T>,
    m2: Vec<T>,
    left_slope: T,
    right_slope: T,
}

impl<T: Real> SmoothNaturalCubicSpline<T> {
    fn fit_uniform(x0: f64, h: f64, y: &[T]) -> Self {
        let n = y.len();
        debug_assert!(n >= 2 && h > 0.0);
        let mut m2 = vec![T::zero(); n];
        if n > 2 {
            let m = n - 2;
            let lo = vec![T::from_f64(h); m.saturating_sub(1)];
            let di = vec![T::from_f64(4.0 * h); m];
            let up = vec![T::from_f64(h); m.saturating_sub(1)];
            let inv_h = 6.0 / h;
            let mut rhs = Vec::with_capacity(m);
            for i in 1..n - 1 {
                rhs.push((y[i + 1] - y[i] * 2.0 + y[i - 1]) * inv_h);
            }
            let mut scratch = vec![T::zero(); m];
            solve_tridiagonal(&lo, &di, &up, &rhs, &mut m2[1..n - 1], &mut scratch);
        }
        let left_slope = (y[1] - y[0]) / h - m2[1] * (h / 6.0);
        let right_slope = (y[n - 1] - y[n - 2]) / h + m2[n - 2] * (h / 6.0);
        Self {
            x0,
            h,
            n,
            y: y.to_vec(),
            m2,
            left_slope,
            right_slope,
        }
    }

    #[inline]
    fn eval(&self, x: T) -> T {
        let xmax = self.x0 + (self.n - 1) as f64 * self.h;
        let xv = x.val();
        if xv <= self.x0 {
            return self.y[0] + self.left_slope * (x - self.x0);
        }
        if xv >= xmax {
            return self.y[self.n - 1] + self.right_slope * (x - xmax);
        }
        let idx = (((xv - self.x0) / self.h).floor() as usize).min(self.n - 2);
        let xi = self.x0 + idx as f64 * self.h;
        let xip1 = xi + self.h;
        let a = (T::from_f64(xip1) - x) / self.h;
        let b = (x - xi) / self.h;
        let h2_6 = self.h * self.h / 6.0;
        a * self.y[idx]
            + b * self.y[idx + 1]
            + ((a * a * a - a) * self.m2[idx] + (b * b * b - b) * self.m2[idx + 1]) * h2_6
    }
}

#[inline]
fn smooth_band_clamp<T: Real>(b: T, lo: T, hi: T, b0_ref: T, eps_rel: f64) -> T {
    let diff_bounds = hi - lo;
    if diff_bounds.val().abs() <= 1e-14 && !diff_bounds.has_nonzero_derivative_lanes() {
        return hi;
    }
    let need_lo = lo.val() > 0.0 || lo.has_nonzero_derivative_lanes();
    let need_hi = hi.val() < b0_ref.val() || hi.has_nonzero_derivative_lanes();
    if !need_lo && !need_hi {
        return b;
    }
    if eps_rel <= 0.0 {
        return b.max_val(lo).min_val(hi);
    }
    let eps = diff_bounds * eps_rel + 1e-12;
    let eps2 = eps * eps;
    let v = if need_lo {
        let d = b - lo;
        (b + lo + (d * d + eps2).sqrt()) * 0.5
    } else {
        b
    };
    if need_hi {
        let d = v - hi;
        (v + hi - (d * d + eps2).sqrt()) * 0.5
    } else {
        v
    }
}

/// Conditional remaining co-terminal swap rate $r_{\text{mtg}}(t_i, z)$ on `periods[i..]`
/// at `obs_date` and standardized state `z`.
fn coterminal_refinancing_rate<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    rem_periods: &[FlexiSwapPeriod<T>],
    obs_date: Date,
    z: T,
    mortgage_spread: T,
    model: &DatedGsrModel<T>,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
) -> Result<T, FlexiBgsError> {
    let t_obs = model.time_from_reference(obs_date)?;
    let p0_obs = disc_d.at(obs_date)?;
    let y_obs = model.state_variance(t_obs);

    let mut annuity = T::zero();
    let mut flt_pv = T::zero();

    for p in rem_periods {
        if p.fixed_payment_date > obs_date {
            let t_fix_pay = model.time_from_reference(p.fixed_payment_date)?;
            let zb_fix = model.zerobond_standardized(
                p0_obs,
                disc_d.at(p.fixed_payment_date)?,
                t_obs,
                t_fix_pay,
                z,
            );
            annuity += zb_fix * p.fixed_accrual_fraction;
        }

        for c in &p.floating_coupons {
            let pay = c.payment_date();
            if pay <= obs_date {
                continue;
            }
            let t_pay = model.time_from_reference(pay)?;
            let zb_pay = model.zerobond_standardized(p0_obs, disc_d.at(pay)?, t_obs, t_pay, z);
            let acc = c.accrual_fraction();
            let fix = c.fixing_date();
            let rate = if let Some(hist) =
                c.index()
                    .historical_fixing(fix, market.as_of, market.policy, market.history)?
            {
                T::from_f64(hist)
            } else {
                let s = c.fixing_value_date();
                let e = c.fixing_end_date();
                let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
                let log_g = forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                if t_obs <= 0.0 || y_obs.val() <= 0.0 {
                    log_g.exp_m1() / tau_idx
                } else {
                    let ts = model.time_from_reference(s)?;
                    let te = model.time_from_reference(e)?;
                    let gs = model.g_factor(t_obs, ts);
                    let ge = model.g_factor(t_obs, te);
                    let g_star = model.g_factor(t_obs, model.forward_measure_time());
                    let dg = ge - gs;
                    let exp_arg = log_g
                        + dg * y_obs.sqrt() * z
                        + (-dg * g_star + (ge * ge - gs * gs) * 0.5) * y_obs;
                    exp_arg.exp_m1() / tau_idx
                }
            };
            flt_pv += rate * acc * zb_pay;
        }
    }

    if annuity.val() <= 0.0 || !annuity.all_lanes_finite() {
        return Err(FlexiBgsError::InvalidValue);
    }
    Ok(flt_pv / annuity + mortgage_spread)
}

impl<T: Real> DatedBalanceGuaranteedSwap<T> {
    pub fn new(
        side: SwapType,
        index: Arc<RateIndex>,
        initial_balance: T,
        sched_amort: Vec<T>,
        prepayment: BgsPrepaymentModel<T>,
        periods: Vec<FlexiSwapPeriod<T>>,
    ) -> Result<Self, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            if index.is_overnight()
                || periods.is_empty()
                || sched_amort.len() != periods.len()
                || !initial_balance.all_lanes_finite()
                || initial_balance.val() <= 0.0
                || sched_amort
                    .iter()
                    .any(|a| !a.all_lanes_finite() || a.val() < 0.0 || a.val() >= 1.0)
            {
                return Err(FlexiBgsError::InvalidTerms);
            }
            for (i, p) in periods.iter().enumerate() {
                if p.accrual_start >= p.accrual_end
                    || p.floating_coupons.is_empty()
                    || p.floating_coupons
                        .iter()
                        .any(|c| c.index() != index.as_ref())
                    || ![
                        p.fixed_rate,
                        p.gearing,
                        p.spread,
                        p.min_notional,
                        p.max_notional,
                    ]
                    .iter()
                    .all(Real::all_lanes_finite)
                    || p.min_notional.val() < 0.0
                    || p.min_notional.val() > p.max_notional.val() + 1e-14
                {
                    return Err(FlexiBgsError::InvalidTerms);
                }
                if i > 0
                    && (p.accrual_start < periods[i - 1].accrual_end
                        || p.decision_date() <= periods[i - 1].decision_date())
                {
                    return Err(FlexiBgsError::InvalidTerms);
                }
            }
            Ok(Self {
                side,
                index,
                initial_balance,
                sched_amort,
                prepayment,
                periods,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_schedules(
        fixed_schedule: &Schedule,
        floating_schedule: &Schedule,
        index: Arc<RateIndex>,
        initial_balance: T,
        sched_amort: Vec<T>,
        prepayment: BgsPrepaymentModel<T>,
        terms: FlexiSwapScheduleTerms<'_, T>,
    ) -> Result<Self, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            let periods = build_periods_from_schedules(
                fixed_schedule,
                floating_schedule,
                Arc::clone(&index),
                terms,
                false,
            )?;
            Self::new(
                terms.side,
                index,
                initial_balance,
                sched_amort,
                prepayment,
                periods,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_schedule(
        schedule: &Schedule,
        side: SwapType,
        index: Arc<RateIndex>,
        fixed_rate: T,
        fixed_clock: &DayCounter,
        initial_balance: T,
        sched_amort: Vec<T>,
        min_notionals: &[T],
        max_notionals: &[T],
        prepayment: BgsPrepaymentModel<T>,
    ) -> Result<Self, FlexiBgsError> {
        let one = T::one();
        let zero = T::zero();
        let pay = SwapPayment {
            calendar: &schedule.calendar,
            convention: schedule.convention,
            lag_business_days: 0,
        };
        Self::from_schedules(
            schedule,
            schedule,
            index,
            initial_balance,
            sched_amort,
            prepayment,
            FlexiSwapScheduleTerms {
                side,
                option_position: FlexiOptionPosition::Long,
                fixed_rates: std::slice::from_ref(&fixed_rate),
                fixed_clock,
                fixed_payment: pay,
                gearings: std::slice::from_ref(&one),
                spreads: std::slice::from_ref(&zero),
                float_clock: fixed_clock,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
                min_notionals,
                max_notionals,
                can_prepay: None,
            },
        )
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn initial_balance(&self) -> T {
        self.initial_balance
    }
    pub fn prepayment(&self) -> &BgsPrepaymentModel<T> {
        &self.prepayment
    }
    pub fn periods(&self) -> &[FlexiSwapPeriod<T>] {
        &self.periods
    }

    /// Price the BGS under [`DatedGsrModel`] via smooth 2D `(state, pool_balance)` dynamic
    /// expectation with an exact upper-notional control variate.
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        engine: &LgmBgsEngine,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<BgsValuation<T>, FlexiBgsError> {
        TapeScope::rollback_on_err(|| {
            if !engine.valid() || model.has_zero_vol_with_nonzero_derivatives() {
                return Err(FlexiBgsError::InvalidGrid);
            }
            let origin = model.reference_date();
            if origin != market.as_of
                || discount.reference_date() != origin
                || !dates.valid(origin, origin)
            {
                return Err(FlexiBgsError::InvalidClock);
            }

            let max_n: Vec<T> = self.periods.iter().map(|p| p.max_notional).collect();
            let upper_swap_npv = deterministic_periods_npv(
                self.side,
                &self.periods,
                &max_n,
                market,
                discount,
                discount_clock,
                dates,
            )?;

            // Fast exact path when every contractual band is locked (`N_i^{min} == N_i^{max}`).
            let all_locked = self.periods.iter().all(|p| {
                let d = p.max_notional - p.min_notional;
                d.val().abs() <= 1e-14 && !d.has_nonzero_derivative_lanes()
            });
            if all_locked {
                return Ok(BgsValuation {
                    npv: upper_swap_npv,
                    upper_swap_npv,
                    expected_initial_notional: self.periods[0].max_notional,
                });
            }

            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;

            let n = self.periods.len();
            // Advance deterministic initial balance across any already-seasoned periods (`decision_date <= origin`).
            // For strictly past periods (`decision_date < origin`), `initial_balance` represents the
            // current pool balance as of `origin`; when `decision_date == origin` and further
            // periods remain, evolve deterministically across today's decision boundary.
            let first_stoch = self
                .periods
                .partition_point(|p| p.decision_date() <= origin);
            let mut b_curr_det = self.initial_balance;
            let mut det_diff_pv = T::zero();
            let init_notional = smooth_band_clamp(
                self.initial_balance,
                self.periods[0].min_notional,
                self.periods[0].max_notional,
                self.initial_balance,
                engine.band_smoothing,
            );

            for i in 0..first_stoch {
                let p = &self.periods[i];
                let nom_i = smooth_band_clamp(
                    b_curr_det,
                    p.min_notional,
                    p.max_notional,
                    self.initial_balance,
                    engine.band_smoothing,
                );
                let diff_nom = nom_i - p.max_notional;
                // Deterministic entitled cashflows for period `i`:
                let mut u_pv0 = T::zero();
                if dates.entitled(p.fixed_payment_date) {
                    let sgn = if self.side == SwapType::Payer {
                        -1.0
                    } else {
                        1.0
                    };
                    u_pv0 += p.fixed_rate
                        * (p.fixed_accrual_fraction * sgn)
                        * disc_origin.at(p.fixed_payment_date)?;
                }
                for c in &p.floating_coupons {
                    if dates.entitled(c.payment_date())
                        && c.ex_coupon_date().is_none_or(|ex| ex > dates.settlement)
                    {
                        let sgn = if self.side == SwapType::Payer {
                            1.0
                        } else {
                            -1.0
                        };
                        let u_amt = unit_ibor_amount(c, p.gearing, p.spread, market)?;
                        u_pv0 += u_amt * sgn * disc_origin.at(c.payment_date())?;
                    }
                }
                det_diff_pv += diff_nom * u_pv0 * npv_scale;

                if p.decision_date() == origin && i + 1 < n {
                    let r_mtg = coterminal_refinancing_rate(
                        &self.periods[i..],
                        origin,
                        T::zero(),
                        self.prepayment.mortgage_spread,
                        model,
                        market,
                        &disc_origin,
                    )?;
                    let surv = self.prepayment.survival_factor(
                        r_mtg - self.prepayment.pool_coupon,
                        p.fixed_accrual_fraction,
                    );
                    b_curr_det = b_curr_det * (T::one() - self.sched_amort[i]) * surv;
                }
            }

            if first_stoch >= n {
                let npv = upper_swap_npv + det_diff_pv;
                return Ok(BgsValuation {
                    npv,
                    upper_swap_npv,
                    expected_initial_notional: init_notional,
                });
            }

            let gsr = rebind_gsr_for_periods(model, &self.periods[first_stoch..])?;
            let raw_p0_star = discount.discount_factor(gsr.forward_measure_time());
            let p0_t_star = if raw_p0_star.all_lanes_finite() && raw_p0_star.val() > 0.0 {
                raw_p0_star
            } else {
                T::one()
            };

            let gh = probabilist_gauss_hermite(engine.gh_order)
                .map_err(|_| FlexiBgsError::InvalidGrid)?;
            let gh_nodes = gh.nodes();
            let gh_weights = gh.weights();

            let n_z = engine.state_points;
            let z_step = 2.0 * engine.std_devs / (n_z - 1) as f64;
            let z_nodes: Vec<f64> = (0..n_z)
                .map(|k| z_step.mul_add(k as f64, -engine.std_devs))
                .collect();

            let n_b = engine.balance_points;
            let u_step = 1.0 / (n_b - 1) as f64;
            let u_nodes: Vec<f64> = (0..n_b).map(|m| m as f64 * u_step).collect();

            // `w_next[m][k]` stores `E_{t_{i+1}}[(BGS - UpperSwap) / N(t_{i+1})]` at `(z_k, b = b_curr_det * u_m)`.
            let mut w_next = vec![vec![T::zero(); n_z]; n_b];
            let mut next_time: Option<f64> = None;

            for i in (first_stoch..n).rev() {
                let p = &self.periods[i];
                let dec = p.decision_date();
                let t_dec = gsr.time_from_reference(dec)?;
                let p0_dec = disc_origin.at(dec)?;

                // Step 1: Roll back each `b_m` slice over `z` from `next_time` to `t_dec` via smooth cubic spline + GH.
                let mut w_rolled = vec![vec![T::zero(); n_z]; n_b];
                if let Some(t1) = next_time {
                    let (rho, sd) = gsr
                        .standardized_transition(t_dec, t1)
                        .ok_or(FlexiBgsError::InvalidClock)?;
                    for m in 0..n_b {
                        let z_spline = SmoothNaturalCubicSpline::fit_uniform(
                            -engine.std_devs,
                            z_step,
                            &w_next[m],
                        );
                        for (k, &zk) in z_nodes.iter().enumerate() {
                            let mean = rho * zk;
                            if sd.val() == 0.0 && !sd.has_nonzero_derivative_lanes() {
                                w_rolled[m][k] = z_spline.eval(mean);
                            } else {
                                let mut acc = T::zero();
                                for (&xi, &wt) in gh_nodes.iter().zip(gh_weights) {
                                    acc += z_spline.eval(sd.mul_add(T::from_f64(xi), mean)) * wt;
                                }
                                w_rolled[m][k] = acc;
                            }
                        }
                    }
                }

                // Step 2: At each `z_k`, fit a smooth natural cubic spline over normalized balance `u in [0, 1]`
                // and evaluate period `i` differential payoff + evolved balance `u_next(z_k, u_m)`.
                let on_entry_step = i == first_stoch;
                let mut w_curr = if on_entry_step {
                    vec![vec![T::zero(); n_z]; 1]
                } else {
                    vec![vec![T::zero(); n_z]; n_b]
                };

                for (k, &zk) in z_nodes.iter().enumerate() {
                    let zt = T::from_f64(zk);
                    let num = gsr.numeraire(p0_dec, p0_t_star, t_dec, zt);
                    let u_i =
                        period_unit_npv_at(self.side, p, dec, zt, &gsr, market, &disc_origin)?
                            / num;

                    let r_mtg = coterminal_refinancing_rate(
                        &self.periods[i..],
                        dec,
                        zt,
                        self.prepayment.mortgage_spread,
                        &gsr,
                        market,
                        &disc_origin,
                    )?;
                    let factor_i = (T::one() - self.sched_amort[i])
                        * self.prepayment.survival_factor(
                            r_mtg - self.prepayment.pool_coupon,
                            p.fixed_accrual_fraction,
                        );

                    let b_spline_opt = next_time.is_some().then(|| {
                        let col: Vec<T> = (0..n_b).map(|m| w_rolled[m][k]).collect();
                        SmoothNaturalCubicSpline::fit_uniform(0.0, u_step, &col)
                    });

                    if on_entry_step {
                        let nom = smooth_band_clamp(
                            b_curr_det,
                            p.min_notional,
                            p.max_notional,
                            self.initial_balance,
                            engine.band_smoothing,
                        );
                        let cont = match &b_spline_opt {
                            Some(sp) => sp.eval(factor_i),
                            None => T::zero(),
                        };
                        w_curr[0][k] = (nom - p.max_notional) * u_i + cont;
                    } else {
                        for (m, &um) in u_nodes.iter().enumerate() {
                            let b_val = b_curr_det * um;
                            let nom = smooth_band_clamp(
                                b_val,
                                p.min_notional,
                                p.max_notional,
                                self.initial_balance,
                                engine.band_smoothing,
                            );
                            let cont = match &b_spline_opt {
                                Some(sp) => sp.eval(factor_i * um),
                                None => T::zero(),
                            };
                            w_curr[m][k] = (nom - p.max_notional) * u_i + cont;
                        }
                    }
                }

                w_next = w_curr;
                next_time = Some(t_dec);
            }

            let t_first = next_time.unwrap();
            let w0 = if t_first <= 0.0 {
                let z_sp =
                    SmoothNaturalCubicSpline::fit_uniform(-engine.std_devs, z_step, &w_next[0]);
                z_sp.eval(T::zero())
            } else {
                let (rho0, sd0) = gsr
                    .standardized_transition(0.0, t_first)
                    .ok_or(FlexiBgsError::InvalidClock)?;
                let z_sp =
                    SmoothNaturalCubicSpline::fit_uniform(-engine.std_devs, z_step, &w_next[0]);
                let mean0 = rho0 * 0.0;
                if sd0.val() == 0.0 && !sd0.has_nonzero_derivative_lanes() {
                    z_sp.eval(mean0)
                } else {
                    let mut acc = T::zero();
                    for (&xi, &wt) in gh_nodes.iter().zip(gh_weights) {
                        acc += z_sp.eval(sd0.mul_add(T::from_f64(xi), mean0)) * wt;
                    }
                    acc
                }
            };

            let stoch_diff_pv = w0 * p0_t_star * npv_scale;
            let npv = upper_swap_npv + det_diff_pv + stoch_diff_pv;
            if ![npv, upper_swap_npv, init_notional]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(FlexiBgsError::InvalidValue);
            }

            Ok(BgsValuation {
                npv,
                upper_swap_npv,
                expected_initial_notional: init_notional,
            })
        })
    }
}
