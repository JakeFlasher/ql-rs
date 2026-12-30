//! At a fixing grid node the mark is known. Integrate the exercise decision
//! over the subsequent notice state *before* rolling back past that fixing.
use super::{
    events::{ExerciseEvents, Fixings, ResolvedExerciseSet},
    *,
};
use ql_vol::OptionletModel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwFixingMemoryGrid {
    pub grid: HwSwaptionGrid,
    /// Bound the number of Gaussian grid-node pairs plus exercise nodes visited.
    /// Analytic single-period and deterministic cases need no pairs.
    pub max_node_pairs: usize,
}
impl Default for HwFixingMemoryGrid {
    fn default() -> Self {
        Self {
            grid: HwSwaptionGrid::default(),
            max_node_pairs: 20_000_000,
        }
    }
}
impl<T: Real> DatedHwSwaption<T> {
    /// Price whole-period exercise with at most one future pre-notice fixing per
    /// right. Its fixing cannot precede the previous live notice; repeated uses
    /// must be of the same published tenor. Other stochastic memory is rejected.
    /// Current history policy applies as of valuation; a remembered fixing must
    /// also be observable by notice under that policy. The width, discretization
    /// and flat extrapolation are those of the ordinary HW grid.
    pub fn price_with_fixing_memory<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
        control: HwFixingMemoryGrid,
    ) -> Result<T, DatedHwSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let grid = control.grid;
            validate(model, grid)?;
            if model.sigma.val() == 0. {
                return self.price(model, market, discount, discount_clock, model_clock, grid);
            }
            let Some(set) = self.events_for_model(
                market,
                discount,
                discount_clock,
                model_clock,
                Fixings::SingleMemory,
            )?
            else {
                return Ok(T::zero());
            };
            if let [right] = set.rights.as_slice()
                && let Some(pv) = single_deposit(right, model)?
            {
                return Ok(pv);
            }
            check_work(&set, control)?;
            rollback(&set, model, grid)
        })
    }
}

// When every amount is paid on the same bond, its value does not change the
// exercise sign. The option on one deposit stops accumulating variance at
// min(fixing, notice), including a notice after fixing. The expected fixing
// under the payment measure includes the same lag covariance as the swap PV.
fn single_deposit<T: Real>(
    e: &ExerciseEvents<T>,
    m: &HullWhite1F<T>,
) -> Result<Option<T>, DatedHwSwaptionError> {
    let first = &e.flows[0];
    let mut cpn = None;
    let (mut cash, mut mult) = (T::zero(), T::zero());
    for f in &e.flows {
        if f.payment != first.payment {
            return Ok(None);
        }
        let ratio = f.discount / first.discount;
        cash += f.amount * ratio;
        if let Some(fwd) = &f.forecast {
            if cpn.is_some() {
                return Ok(None);
            }
            cpn = Some(fwd);
            mult = fwd.multiplier * ratio;
        }
    }
    if !cash.all_lanes_finite() || !mult.all_lanes_finite() {
        return Err(DatedHwSwaptionError::InvalidValue);
    }
    let Some(c) = cpn else {
        return Ok(Some(finite(cash.max_val(T::zero()) * first.discount)?));
    };
    if mult.val() == 0. {
        return Ok(None);
    }
    let log = c.log_growth + payment_adjustment(m, 0., c.fixing, c.value, c.end, first.payment);
    if !log.all_lanes_finite() {
        return Err(DatedHwSwaptionError::InvalidValue);
    }
    let offset = cash / mult;
    let k = T::one() - offset;
    let t = e.time.min(c.fixing);
    let value = if t == 0. {
        (cash + mult * log.exp_m1()).max_val(T::zero())
    } else if k.val() <= 0. {
        if mult.val() > 0. {
            cash + mult * log.exp_m1()
        } else {
            T::zero()
        }
    } else {
        let vol = m.sigma * unit_var(m, t).sqrt() * (m.b_factor(t, c.end) - m.b_factor(t, c.value));
        mult.abs()
            * OptionletModel::ShiftedLognormal { shift: T::zero() }
                .unit_price_with_difference(
                    log.exp(),
                    k,
                    log.exp_m1() + offset,
                    1.,
                    vol,
                    mult.val() > 0.,
                )
                .map_err(|_| DatedHwSwaptionError::InvalidValue)?
    };
    Ok(Some(finite(value * first.discount)?))
}
fn size(t: f64, grid: HwSwaptionGrid) -> usize {
    if t == 0. { 1 } else { grid.points }
}
fn check_work<T>(
    set: &ResolvedExerciseSet<T>,
    control: HwFixingMemoryGrid,
) -> Result<(), DatedHwSwaptionError> {
    let mut left = control.max_node_pairs;
    let mut charge = |a: usize, b: usize| {
        left = left
            .checked_sub(a.checked_mul(b).ok_or(DatedHwSwaptionError::WorkLimit)?)
            .ok_or(DatedHwSwaptionError::WorkLimit)?;
        Ok::<_, DatedHwSwaptionError>(())
    };
    let g = control.grid;
    let mut later = None;
    for e in set.rights.iter().rev() {
        let n = size(e.time, g);
        charge(n, 1)?;
        if let Some(t) = later
            && t > e.time
        {
            charge(n, size(t, g))?;
        }
        let start = e.memory_time.unwrap_or(e.time);
        if start < e.time {
            charge(size(start, g), n)?;
        }
        later = Some(start);
    }
    charge(1, size(later.unwrap(), g))
}
pub(super) fn back_to_fixing<T: Real>(
    e: &ExerciseEvents<T>,
    basis: &[Bond<T>],
    u: f64,
    terminal_time: f64,
    m: &HullWhite1F<T>,
    grid: HwSwaptionGrid,
    continuum: &[T],
) -> Result<Vec<T>, DatedHwSwaptionError> {
    let step = 2. * grid.std_devs / (grid.points - 1) as f64;
    let z = |i: usize, t: f64| {
        if t == 0. {
            0.
        } else {
            step.mul_add(i as f64, -grid.std_devs)
        }
    };
    let n = continuum.len();
    // At notice all remembered cash shares one observed ratio. Keep its
    // signed discounted multiplier separate from all other delivered cash.
    let mut intercept = Vec::with_capacity(n);
    let mut slopes = vec![T::zero(); n];
    let mut law = None;
    for (i, slope) in slopes.iter_mut().enumerate() {
        let zi = z(i, e.time);
        intercept.push(signed_value(basis, zi)?);
        for (f, b) in e.flows.iter().zip(basis) {
            if let Some(c) = f.forecast.as_ref().filter(|c| c.fixing < e.time) {
                *slope += b.scale * (b.load * zi).exp() * c.multiplier;
                law = Some(c);
            }
        }
    }
    let c = law.ok_or(DatedHwSwaptionError::InvalidTerms)?;
    let dev = if u == 0. {
        T::zero()
    } else {
        m.sigma * unit_var(m, u).sqrt()
    };
    let bh = m.b_factor(u, terminal_time);
    let ls = (bh - m.b_factor(u, c.value)) * dev;
    let le = (bh - m.b_factor(u, c.end)) * dev;
    let (log, load) = ratio_coefficients(c.log_growth, ls, le);
    let (rho, sd) = transition(m, u, e.time).ok_or(DatedHwSwaptionError::InvalidClock)?;
    let mut y = vec![T::zero(); n];
    let mut values = Vec::with_capacity(size(u, grid));
    for i in 0..size(u, grid) {
        let zu = z(i, u);
        let mark = (log + load * zu).exp_m1();
        for j in 0..n {
            let exercise = mark.mul_add(slopes[j], intercept[j]);
            if !exercise.all_lanes_finite() {
                return Err(DatedHwSwaptionError::InvalidValue);
            }
            y[j] = exercise.max_val(continuum[j]);
        }
        values.push(finite(expectation(&y, grid, step, rho * zu, sd))?);
    }
    Ok(values)
}
