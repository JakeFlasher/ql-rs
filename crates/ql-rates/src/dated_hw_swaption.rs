//! Physical whole-period exercise under one-factor Hull–White, with constant
//! parameters and deterministic multiplicative forward/discount basis by deposit.
pub(crate) mod events;
mod memory;
use events::{ExerciseEvents, ResolvedExerciseSet};
pub use memory::HwFixingMemoryGrid;
use ql_ad::Real;
use ql_curves::{DatedCashflowError, RateIndexError, YieldTermStructure};
use ql_instruments::{DatedIborSwap, IndexMarket};
use ql_models::HullWhite1F;
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwExerciseRight {
    /// Decision after observing this date's fixing under the supplied market policy.
    pub notice: Date,
    /// Acquire only whole leg periods starting on/after this date.
    pub effective: Date,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwSwaptionGrid {
    pub points: usize,
    /// Each exercise grid spans ±std_devs Gaussian standard deviations.
    /// Values are linearly interpolated inside and constant outside. Increase
    /// both width and resolution to test convergence, especially in the tails.
    pub std_devs: f64,
}
impl Default for HwSwaptionGrid {
    fn default() -> Self {
        Self {
            points: 401,
            std_devs: 8.,
        }
    }
}
#[derive(Debug, Error, PartialEq)]
pub enum DatedHwSwaptionError {
    #[error("invalid physical exercise schedule, terms or Hull–White parameters")]
    InvalidTerms,
    #[error("invalid or nonmonotone model clock")]
    InvalidClock,
    #[error(
        "fixing {0} is unknown at valuation but precedes notice {1}; a stored path fixing is required"
    )]
    UnresolvedBeforeNotice(Date, Date),
    #[error("invalid state grid or unsupported volatility derivative at zero")]
    InvalidGrid,
    #[error("more than one unresolved fixing, or overlapping fixing-to-notice intervals")]
    OverlappingMemory,
    #[error("a remembered print must refer to its actual index deposit")]
    NonIndexMemory,
    #[error("fixing-memory integration exceeds the requested work limit")]
    WorkLimit,
    #[error("unrepresentable Hull–White swaption value")]
    InvalidValue,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedHwSwaption<T: Real = f64> {
    swap: DatedIborSwap,
    rights: Vec<HwExerciseRight>,
    fixed_rate: T,
    gearing: T,
    spread: T,
}
/// Physical Bermudan contract shared by dated Gaussian-model engines.
pub type DatedBermudanSwaption<T = f64> = DatedHwSwaption<T>;

impl<T: Real> DatedHwSwaption<T> {
    pub fn new(
        swap: DatedIborSwap,
        rights: Vec<HwExerciseRight>,
        fixed_rate: T,
        gearing: T,
        spread: T,
    ) -> Result<Self, DatedHwSwaptionError> {
        if rights.is_empty()
            || rights.iter().any(|r| r.notice > r.effective)
            || rights
                .windows(2)
                .any(|w| w[0].notice >= w[1].notice || w[0].effective > w[1].effective)
            || ![fixed_rate, gearing, spread]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            return Err(DatedHwSwaptionError::InvalidTerms);
        }
        Ok(Self {
            swap,
            rights,
            fixed_rate,
            gearing,
            spread,
        })
    }

    pub fn underlying_swap(&self) -> &DatedIborSwap {
        &self.swap
    }

    pub fn exercise_rights(&self) -> &[HwExerciseRight] {
        &self.rights
    }

    pub fn fixed_rate(&self) -> T {
        self.fixed_rate
    }

    pub fn gearing(&self) -> T {
        self.gearing
    }

    pub fn spread(&self) -> T {
        self.spread
    }
    /// PV at market.as_of. Past rights have lapsed; today's right is included.
    /// Unresolved path fixings before a later decision require stochastic
    /// memory, except for a fixing still in the future in a deterministic model.
    /// At each future fixing the projected deposit growth equals its discount
    /// bond ratio times the initial deterministic basis. Payments away from
    /// the deposit end use the resulting Gaussian payment-measure expectation.
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
        grid: HwSwaptionGrid,
    ) -> Result<T, DatedHwSwaptionError> {
        validate(model, grid)?;
        let Some(events) = self.events_for_model(
            market,
            discount,
            discount_clock,
            model_clock,
            if model.sigma.val() == 0. {
                events::Fixings::Deterministic
            } else {
                events::Fixings::Markov
            },
        )?
        else {
            return Ok(T::zero());
        };
        rollback(&events, model, grid)
    }
}
fn validate<T: Real>(
    model: &HullWhite1F<T>,
    grid: HwSwaptionGrid,
) -> Result<(), DatedHwSwaptionError> {
    if ![model.a, model.sigma]
        .iter()
        .all(|v| v.all_lanes_finite() && v.val() >= 0.)
    {
        return Err(DatedHwSwaptionError::InvalidTerms);
    }
    if grid.points < 3
        || !grid.std_devs.is_finite()
        || grid.std_devs <= 0.
        || (model.sigma.val() == 0. && model.sigma.has_nonzero_derivative_lanes())
    {
        return Err(DatedHwSwaptionError::InvalidGrid);
    }
    Ok(())
}
struct Bond<T> {
    amount: T,
    scale: T,
    load: T,
    growth: Option<(T, T, T)>,
}
// A deposit ratio at fixing under the payment (rather than index-end) numeraire.
fn payment_adjustment<T: Real>(
    m: &HullWhite1F<T>,
    now: f64,
    fixing: f64,
    value: f64,
    end: f64,
    pay: f64,
) -> T {
    let b = m.b_factor(fixing, end);
    m.sigma
        * m.sigma
        * unit_var(m, fixing - now)
        * (m.b_factor(fixing, value) - b)
        * (m.b_factor(fixing, pay) - b)
}
fn ratio_coefficients<T: Real>(growth: T, ls: T, le: T) -> (T, T) {
    let load = ls - le;
    (growth - load * (ls + le) * 0.5, load)
}
fn bonds<T: Real>(
    ex: &ExerciseEvents<T>,
    terminal: f64,
    terminal_df: T,
    m: &HullWhite1F<T>,
) -> Vec<Bond<T>> {
    let t = ex.time;
    let dev = if t == 0. {
        T::zero()
    } else {
        m.sigma * unit_var(m, t).sqrt()
    };
    let bh = m.b_factor(t, terminal);
    let loading = |date| (bh - m.b_factor(t, date)) * dev;
    ex.flows
        .iter()
        .map(|f| {
            let l = loading(f.payment);
            let growth = f.forecast.as_ref().filter(|c| c.fixing >= t).map(|c| {
                let lv = loading(c.value);
                let le = loading(c.end);
                let (log, load) = ratio_coefficients(c.log_growth, lv, le);
                (
                    c.multiplier,
                    log + payment_adjustment(m, t, c.fixing, c.value, c.end, f.payment),
                    load,
                )
            });
            Bond {
                amount: f.amount,
                scale: f.discount / terminal_df * (-l * l * 0.5).exp(),
                load: l,
                growth,
            }
        })
        .collect()
}
pub(crate) fn unit_var<T: Real>(m: &HullWhite1F<T>, dt: f64) -> T {
    T::from_f64(dt) * crate::g2::decay_ratio(m.a * (2. * dt))
}
fn signed_value<T: Real>(bonds: &[Bond<T>], z: f64) -> Result<T, DatedHwSwaptionError> {
    let value = bonds.iter().fold(T::zero(), |v, b| {
        let cash = if let Some((mult, log, l)) = b.growth {
            (log + l * z).exp_m1().mul_add(mult, b.amount)
        } else {
            b.amount
        };
        v + cash * b.scale * (b.load * z).exp()
    });
    if !value.all_lanes_finite() {
        return Err(DatedHwSwaptionError::InvalidValue);
    }
    Ok(value)
}
fn intrinsic<T: Real>(bonds: &[Bond<T>], z: f64) -> Result<T, DatedHwSwaptionError> {
    Ok(signed_value(bonds, z)?.max_val(T::zero()))
}
/// Integrate a piecewise-linear grid against N(mean,sd²), flat beyond the two endpoints.
pub(crate) fn expectation<T: Real>(
    values: &[T],
    grid: HwSwaptionGrid,
    step: f64,
    mean: T,
    sd: T,
) -> T {
    let mut a = (T::from_f64(-grid.std_devs) - mean) / sd;
    let mut pa = a.norm_cdf();
    let mut qa = (-a).norm_cdf();
    let mut phi = a.norm_pdf();
    let mut total = values[0] * pa;
    for (i, w) in values.windows(2).enumerate() {
        let left = step.mul_add(i as f64, -grid.std_devs);
        let b = (T::from_f64(left + step) - mean) / sd;
        let pb = b.norm_cdf();
        let qb = (-b).norm_cdf();
        let phib = b.norm_pdf();
        let prob = if a.val() >= 0. { qa - qb } else { pb - pa };
        // Gaussian integrals of the two linear basis functions are each in
        // [0,prob]. Cancellation in the extreme tail can otherwise give a
        // negative component to an everywhere nonnegative payoff.
        let m = (((mean - left) * prob + sd * (phi - phib)) / step)
            .max_val(T::zero())
            .min_val(prob);
        total += w[0] * (prob - m) + w[1] * m;
        (a, pa, qa, phi) = (b, pb, qb, phib);
    }
    total + *values.last().unwrap() * qa
}
pub(crate) fn transition<T: Real>(m: &HullWhite1F<T>, from: f64, to: f64) -> Option<(T, T)> {
    if to <= from {
        return None;
    }
    let dt = to - from;
    let v = unit_var(m, to);
    let sd = (unit_var(m, dt) / v).sqrt();
    let rho = if from == 0. {
        T::zero()
    } else {
        (-m.a * dt).exp() * (unit_var(m, from) / v).sqrt()
    };
    Some((rho, sd))
}
fn rollback<T: Real>(
    events: &ResolvedExerciseSet<T>,
    m: &HullWhite1F<T>,
    grid: HwSwaptionGrid,
) -> Result<T, DatedHwSwaptionError> {
    if m.sigma.val() == 0. {
        let mut best = T::zero();
        for e in &events.rights {
            best = best.max_val(intrinsic(
                &bonds(e, events.terminal_time, events.terminal_df, m),
                0.,
            )?);
        }
        return finite(best * events.terminal_df);
    }
    let step = 2. * grid.std_devs / (grid.points - 1) as f64;
    if !step.is_finite() || step <= 0. {
        return Err(DatedHwSwaptionError::InvalidGrid);
    }
    let mut values: Vec<T> = vec![];
    let mut later = None;
    for e in events.rights.iter().rev() {
        let basis = bonds(e, events.terminal_time, events.terminal_df, m);
        let trans = later.and_then(|next| transition(m, e.time, next));
        let memory = e.memory_time.filter(|&u| u < e.time);
        // A zero-time decision has one state, regardless of how many rights fall on that model time.
        let n = if e.time == 0. { 1 } else { grid.points };
        let mut current = Vec::new();
        current
            .try_reserve_exact(n)
            .map_err(|_| DatedHwSwaptionError::InvalidGrid)?;
        for i in 0..n {
            let z = if n == 1 {
                0.
            } else {
                step.mul_add(i as f64, -grid.std_devs)
            };
            let cont = if let Some((rho, sd)) = trans {
                expectation(&values, grid, step, rho * z, sd)
            } else if values.is_empty() {
                T::zero()
            } else {
                values[i]
            };
            if !cont.all_lanes_finite() {
                return Err(DatedHwSwaptionError::InvalidValue);
            }
            // With memory we must decide *after* inserting the fixing. Carry
            // the notice continuation untouched into the bridge integration.
            current.push(if memory.is_some() {
                cont
            } else {
                intrinsic(&basis, z)?.max_val(cont)
            });
        }
        values = if let Some(u) = memory {
            memory::back_to_fixing(e, &basis, u, events.terminal_time, m, grid, &current)?
        } else {
            current
        };
        later = Some(memory.unwrap_or(e.time));
    }
    let reduced = if values.len() == 1 {
        values[0]
    } else {
        expectation(&values, grid, step, T::zero(), T::one())
    };
    finite(events.terminal_df * reduced)
}
fn finite<T: Real>(p: T) -> Result<T, DatedHwSwaptionError> {
    (p.all_lanes_finite() && p.val() >= 0.)
        .then_some(p)
        .ok_or(DatedHwSwaptionError::InvalidValue)
}
