//! Immediate-settlement exercise and fixed-cash spot jumps in backward order.
use super::{CashGrid, HhwFdValue, SolveResult, passive_zero};
use crate::PdeError;
use ql_ad::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HhwExercise<'a> {
    European,
    /// Additional exercise times; expiry settlement is always included.
    Bermudan(&'a [f64]),
    /// Project onto intrinsic at each time-grid point from this time onward.
    American {
        from: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwCashDividend<T: Real = f64> {
    pub time: f64,
    pub amount: T,
}

/// At a simultaneous dividend and exercise time the holder may exercise on
/// the pre-dividend spot or continue on the ex-dividend spot. This includes
/// time zero. Without an exercise right at expiry, settlement uses ex-dividend spot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwOption<'a, T: Real = f64> {
    pub strike: T,
    pub expiry: f64,
    pub is_call: bool,
    pub exercise: HhwExercise<'a>,
    pub dividends: &'a [HhwCashDividend<T>],
}

impl<T: Real> HhwOption<'_, T> {
    pub(super) fn validate(&self) -> Result<(), PdeError> {
        if !self.strike.all_lanes_finite()
            || self.strike.val() <= 0.0
            || !self.expiry.is_finite()
            || self.expiry < 0.0
        {
            return Err(PdeError::InvalidParameters("strike or expiry"));
        }
        let in_term = |t: f64| (0.0..=self.expiry).contains(&t);
        if self
            .dividends
            .iter()
            .any(|d| !in_term(d.time) || !d.amount.all_lanes_finite() || d.amount.val() < 0.0)
            || self.dividends.windows(2).any(|w| w[0].time >= w[1].time)
        {
            return Err(PdeError::InvalidParameters("cash dividend schedule"));
        }
        match self.exercise {
            HhwExercise::Bermudan(ts)
                if ts.iter().any(|&t| !in_term(t)) || ts.windows(2).any(|w| w[0] >= w[1]) =>
            {
                Err(PdeError::InvalidParameters("Bermudan exercise times"))
            }
            HhwExercise::American { from } if !in_term(from) => {
                Err(PdeError::InvalidParameters("American exercise start"))
            }
            _ => Ok(()),
        }
    }

    pub(super) fn can_exercise(&self, t: f64) -> bool {
        match self.exercise {
            HhwExercise::European => false,
            HhwExercise::Bermudan(ts) => ts.get(ts.partition_point(|&v| v < t)) == Some(&t),
            HhwExercise::American { from } => (from..=self.expiry).contains(&t),
        }
    }

    // A Bermudan holder chooses on the cum-dividend side. An American
    // window starting today also covers the ex-dividend state.
    pub(super) fn after_valuation_cash(&self) -> Self {
        let exercise = match self.exercise {
            HhwExercise::Bermudan([0., later @ ..]) => HhwExercise::Bermudan(later),
            other => other,
        };
        Self {
            exercise,
            dividends: match self.dividends {
                [d, later @ ..] if d.time == 0. => later,
                ds => ds,
            },
            ..*self
        }
    }

    // A nonnegative dividend favors the cum side for a call and the ex
    // side for a put when both states are exercisable.
    pub(super) fn intrinsic_now(&self, spot: T, strike: T, reserve: T) -> Option<(T, T)> {
        if !self.can_exercise(0.) {
            return None;
        }
        let cp = if self.is_call { 1. } else { -1. };
        let cash = if !self.is_call && matches!(self.exercise, HhwExercise::American { .. }) {
            self.cash_at(0.)
        } else {
            T::zero()
        };
        let gap = ((spot - cash).max_val(T::zero()) - strike + reserve) * cp;
        let slope = if gap.val() <= 0. || cash.val() > spot.val() {
            0.
        } else if cash.val() == spot.val() {
            0.5 * cp
        } else {
            cp
        };
        Some((gap.max_val(T::zero()), T::from_f64(slope)))
    }

    pub(super) fn cash_at(&self, t: f64) -> T {
        let i = self.dividends.partition_point(|d| d.time < t);
        self.dividends
            .get(i)
            .filter(|d| d.time == t)
            .map_or_else(T::zero, |d| d.amount)
    }
}

// Below the spatial discretization scale a mesh change can cost more
// than the jump. Price the cash increment on identical dated meshes and
// add it to the valuation with those jumps removed.
pub(super) struct SmallCash<T: Real>(Vec<(f64, T)>);

pub(super) fn small_cash<T: Real>(option: &HhwOption<'_, T>, scale: f64) -> Option<SmallCash<T>> {
    let payments = option
        .dividends
        .iter()
        .filter(|d| d.time > 0. && d.time < option.expiry && !passive_zero(d.amount))
        .map(|d| d.amount);
    if !payments.clone().any(|d| d.val() <= scale) {
        return None;
    }
    let mut amounts = payments.collect::<Vec<_>>();
    amounts.sort_unstable_by(|a, b| a.val().total_cmp(&b.val()));
    let mut cuts = Vec::new();
    // Split groups across a factor-of-four gap and keep marks within
    // a factor of two together. Smooth both the gap and the mesh cutoff
    // so an infinitesimal quote leaves existing increments unchanged.
    for i in 1..=amounts.len() {
        let (small, large) = amounts.split_at(i);
        let cut = small[i - 1].val();
        if cut > scale {
            break;
        }
        if large.first().is_some_and(|x| cut >= 0.5 * x.val()) {
            continue;
        }
        let mut weight = T::one();
        for &x in small.iter().rev() {
            if x.val() > 0.5 * scale {
                weight *= T::one() - (x / scale).smooth_heaviside_c2(T::from_f64(0.75), 0.25);
            } else if large.first().is_none_or(|y| x.val() <= 0.25 * y.val()) {
                break;
            }
            for &y in large {
                if x.val() <= 0.25 * y.val() {
                    break;
                }
                weight *= T::one() - (x / y).smooth_heaviside_c2(T::from_f64(0.375), 0.125);
                if passive_zero(weight) {
                    break;
                }
            }
            if passive_zero(weight) {
                break;
            }
        }
        if !passive_zero(weight) {
            cuts.push((cut, weight));
        }
    }
    (!cuts.is_empty()).then_some(SmallCash(cuts))
}

impl<T: Real> SmallCash<T> {
    pub(super) fn price(
        &self,
        option: &HhwOption<'_, T>,
        strikes: &[T],
        quoted: T,
        reserve: T,
        eval: impl Fn(&HhwOption<'_, T>, CashGrid) -> SolveResult<T>,
    ) -> SolveResult<T> {
        let (mut current, bond) = eval(option, CashGrid::Full)?;
        let reduced = |cut: f64, mode| {
            let dates = option
                .dividends
                .iter()
                .copied()
                .filter(|d| d.time == 0. || d.time == option.expiry || d.amount.val() > cut)
                .collect::<Vec<_>>();
            eval(
                &HhwOption {
                    dividends: &dates,
                    ..*option
                },
                mode,
            )
        };
        // Weight a group (lo, cut] by both boundary weights and the
        // product of (1 - weight) for each skipped internal boundary.
        // This sums the possible groupings without enumerating partitions.
        for (i, &(cut, mut mass)) in self.0.iter().enumerate() {
            let (plain, _) = reduced(cut, CashGrid::Full)?;
            for j in (0..=i).rev() {
                let mode = CashGrid::Neutral(cut);
                let (p, shadow) = if j == 0 {
                    (T::one(), eval(option, mode)?.0)
                } else {
                    let (lo, p) = self.0[j - 1];
                    (p, reduced(lo, mode)?.0)
                };
                let weight = mass * p;
                for (((v, dv), (z, zd)), &(b, bd)) in current.iter_mut().zip(shadow).zip(&plain) {
                    *dv = dv
                        .zip(zd)
                        .zip(bd)
                        .map(|((x, y), a)| x + weight.val() * (a - y));
                    Self::adjust(v, z, b, weight);
                }
                mass *= T::one() - p;
                if passive_zero(mass) {
                    break;
                }
            }
        }
        for ((v, dv), &k) in current.iter_mut().zip(strikes) {
            if let Some((floor, slope)) = option.intrinsic_now(quoted, k, reserve)
                && v.price.val() < floor.val()
            {
                v.price = floor;
                v.delta = slope;
                v.gamma = T::zero();
                *dv = Some(0.);
            }
            if v.price.val() < 0.
                || ![v.price, v.delta, v.gamma]
                    .iter()
                    .all(Real::all_lanes_finite)
                || v.theta.is_some_and(|x| !x.all_lanes_finite())
            {
                return Err(PdeError::SolverFailed("invalid HHW cash increment"));
            }
        }
        Ok((current, bond))
    }

    fn adjust(v: &mut HhwFdValue<T>, z: HhwFdValue<T>, base: HhwFdValue<T>, weight: T) {
        let combine = |x: T, y: T, b: T| {
            if passive_zero(T::one() - weight) {
                b + (x - y)
            } else {
                x + weight * (b - y)
            }
        };
        v.price = combine(v.price, z.price, base.price);
        v.delta = combine(v.delta, z.delta, base.delta);
        v.gamma = combine(v.gamma, z.gamma, base.gamma);
        v.theta = v
            .theta
            .zip(z.theta)
            .zip(base.theta)
            .map(|((x, y), b)| combine(x, y, b));
    }
}

pub(super) fn terminal_payoffs<T: Real>(
    option: &HhwOption<'_, T>,
    nodes: &[f64],
    terminal_cash: T,
    res: T,
) -> Result<Vec<T>, PdeError> {
    let HhwOption {
        strike, is_call, ..
    } = *option;
    let cp = if is_call { 1. } else { -1. };
    // A terminal call with an additional exercise right takes cum
    // spot. A put always prefers ex spot. Average both liquidation
    // kinks over the same symmetric stock cell.
    let payoffs: Vec<T> = nodes
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let h = if i == 0 || i + 1 == nodes.len() {
                T::zero()
            } else {
                strike
                    * (0.5
                        * x.exp()
                        * (-(nodes[i - 1] - x).exp_m1()).min((nodes[i + 1] - x).exp_m1()))
            };
            let positive = |gap: T| {
                if gap.val().abs() < h.val() {
                    (h + gap) * ((T::one() + gap / h) * 0.25)
                } else {
                    gap.max_val(T::zero())
                }
            };
            let gap = if res.val() >= strike.val() {
                strike * x.exp() + (res - strike)
            } else {
                strike * x.exp_m1() + res
            };
            if passive_zero(terminal_cash) {
                return positive(gap * cp);
            }
            let lost = terminal_cash - strike * x.exp();
            if lost.val() >= h.val() {
                if is_call { T::zero() } else { strike }
            } else if is_call {
                positive(gap - terminal_cash)
            } else {
                positive(terminal_cash - gap) - positive(lost)
            }
        })
        .collect();
    if !payoffs.iter().all(|v| v.all_lanes_finite()) {
        return Err(PdeError::InvalidGrid);
    }
    Ok(payoffs)
}

// Each pre-dividend spot pulls from itself or smaller spots. Walking the
// line backwards reads only original continuation values, even on exercise.
pub(super) fn apply<T: Real>(
    option: &HhwOption<'_, T>,
    t: f64,
    spots: &[T],
    u: &mut [T],
    zero: &[T],
    nv: usize,
    (reserve, post_reserve, cash): (T, Option<T>, T),
) -> Result<(), PdeError> {
    let has_cash = cash.val() > 0.0 || cash.has_nonzero_derivative_lanes();
    let exercise = option.can_exercise(t);
    if !has_cash && !exercise {
        return Ok(());
    }
    let nx = spots.len();
    if nx == 0
        || nv == 0
        || !u.len().is_multiple_of(nx)
        || !(u.len() / nx).is_multiple_of(nv)
        || (has_cash && zero.len() != (u.len() / nx) / nv)
    {
        return Err(PdeError::InvalidGrid);
    }
    let cp = if option.is_call { 1.0 } else { -1.0 };
    for (row, line) in u.chunks_exact_mut(nx).enumerate() {
        let mut hi = nx - 1;
        for i in (0..nx).rev() {
            let s = spots[i];
            let cont = if has_cash {
                let target = (s - cash).max_val(T::zero());
                while hi > 0 && spots[hi - 1].val() >= target.val() {
                    hi -= 1;
                }
                if target.val() == spots[hi].val()
                    && !target.has_nonzero_derivative_lanes()
                    && !spots[hi].has_nonzero_derivative_lanes()
                {
                    line[hi]
                } else if target.val() == 0.0 {
                    zero[row / nv]
                } else {
                    let (lo_s, lo_v) = if hi == 0 {
                        (T::zero(), zero[row / nv])
                    } else {
                        (spots[hi - 1], line[hi - 1])
                    };
                    // Preserve the node exactly for an active zero jump.
                    let w = (target - spots[hi]) / (spots[hi] - lo_s);
                    (line[hi] - lo_v).mul_add(w, line[hi])
                }
            } else {
                line[i]
            };
            if !cont.all_lanes_finite() {
                return Err(PdeError::SolverFailed("nonfinite HHW event continuation"));
            }
            let cont = if let Some(after) = post_reserve {
                let post_payoff = (((s - cash).max_val(T::zero()) - option.strike) + after) * cp;
                cont.max_val(post_payoff)
            } else {
                cont
            };
            line[i] = if exercise {
                let intrinsic = (((s - option.strike) + reserve) * cp).max_val(T::zero());
                cont.max_val(intrinsic)
            } else {
                cont
            };
        }
    }
    Ok(())
}
