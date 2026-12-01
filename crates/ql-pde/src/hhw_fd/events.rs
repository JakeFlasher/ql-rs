//! Immediate-settlement exercise and fixed-cash spot jumps in backward order.
use crate::PdeError;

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
pub struct HhwCashDividend {
    pub time: f64,
    pub amount: f64,
}

/// At a simultaneous dividend and exercise time the holder may exercise on
/// the pre-dividend spot or continue on the ex-dividend spot. This includes
/// time zero. Without an exercise right at expiry, settlement uses ex-dividend spot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwOption<'a> {
    pub strike: f64,
    pub expiry: f64,
    pub is_call: bool,
    pub exercise: HhwExercise<'a>,
    pub dividends: &'a [HhwCashDividend],
}

impl HhwOption<'_> {
    pub(super) fn validate(&self) -> Result<(), PdeError> {
        if !self.strike.is_finite()
            || self.strike <= 0.0
            || !self.expiry.is_finite()
            || self.expiry < 0.0
        {
            return Err(PdeError::InvalidParameters("strike or expiry"));
        }
        let in_term = |t: f64| (0.0..=self.expiry).contains(&t);
        if self
            .dividends
            .iter()
            .any(|d| !in_term(d.time) || !d.amount.is_finite() || d.amount < 0.0)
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

    pub(super) fn cash_at(&self, t: f64) -> f64 {
        let i = self.dividends.partition_point(|d| d.time < t);
        self.dividends
            .get(i)
            .filter(|d| d.time == t)
            .map_or(0.0, |d| d.amount)
    }
}

// Each pre-dividend spot pulls from itself or smaller spots. Walking the
// line backwards reads only original continuation values, even on exercise.
pub(super) fn apply(
    option: &HhwOption<'_>,
    t: f64,
    spots: &[f64],
    u: &mut [f64],
    zero: &[f64],
    nv: usize,
    (reserve, post_reserve): (f64, Option<f64>),
) -> Result<(), PdeError> {
    let cash = option.cash_at(t);
    let exercise = option.can_exercise(t);
    if cash == 0.0 && !exercise {
        return Ok(());
    }
    let nx = spots.len();
    if nx == 0
        || nv == 0
        || !u.len().is_multiple_of(nx)
        || !(u.len() / nx).is_multiple_of(nv)
        || (cash > 0.0 && zero.len() != (u.len() / nx) / nv)
    {
        return Err(PdeError::InvalidGrid);
    }
    let cp = if option.is_call { 1.0 } else { -1.0 };
    for (row, line) in u.chunks_exact_mut(nx).enumerate() {
        let mut hi = nx - 1;
        for i in (0..nx).rev() {
            let s = spots[i];
            let cont = if cash > 0.0 {
                let target = (s - cash).max(0.0);
                while hi > 0 && spots[hi - 1] >= target {
                    hi -= 1;
                }
                if target == spots[hi] {
                    line[hi]
                } else if target == 0.0 {
                    zero[row / nv]
                } else {
                    let (lo_s, lo_v) = if hi == 0 {
                        (0.0, zero[row / nv])
                    } else {
                        (spots[hi - 1], line[hi - 1])
                    };
                    let w = (target - lo_s) / (spots[hi] - lo_s);
                    (line[hi] - lo_v).mul_add(w, lo_v)
                }
            } else {
                line[i]
            };
            if !cont.is_finite() {
                return Err(PdeError::SolverFailed("nonfinite HHW event continuation"));
            }
            let cont = if let Some(after) = post_reserve {
                cont.max(cp * (((s - cash).max(0.) - option.strike) + after))
            } else {
                cont
            };
            line[i] = if exercise {
                cont.max((cp * ((s - option.strike) + reserve)).max(0.0))
            } else {
                cont
            };
        }
    }
    Ok(())
}
