//! Immediate-settlement exercise and fixed-cash spot jumps in backward order.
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

    pub(super) fn cash_at(&self, t: f64) -> T {
        let i = self.dividends.partition_point(|d| d.time < t);
        self.dividends
            .get(i)
            .filter(|d| d.time == t)
            .map_or_else(T::zero, |d| d.amount)
    }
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
    (reserve, post_reserve): (T, Option<T>),
) -> Result<(), PdeError> {
    let cash = option.cash_at(t);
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
                    let w = (target - lo_s) / (spots[hi] - lo_s);
                    (line[hi] - lo_v).mul_add(w, lo_v)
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
