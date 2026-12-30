//! Calendar and interpolation axes shared by ATM quotes and strike-spread layers.
use crate::SwaptionMatrixError;
use ql_ad::Real;
use ql_time::{Date, DayCounter, Period};

pub(crate) fn tenor_length(p: Period) -> Result<f64, SwaptionMatrixError> {
    let months = match p {
        Period::Months(n) => i64::from(n),
        Period::Years(n) => i64::from(n) * 12,
        Period::Frequency(n, f) if f.months() > 0 => i64::from(n) * i64::from(f.months()),
        _ => 0,
    };
    if months <= 0 {
        return Err(SwaptionMatrixError::InvalidGrid);
    }
    Ok(months as f64 / 12.)
}

#[derive(Clone, Debug)]
pub(crate) struct SwaptionGrid {
    pub expiries: Vec<Date>,
    pub times: Vec<f64>,
    pub tenors: Vec<Period>,
    pub lengths: Vec<f64>,
}
impl SwaptionGrid {
    pub fn new(
        reference: Date,
        clock: &DayCounter,
        expiries: Vec<Date>,
        tenors: Vec<Period>,
    ) -> Result<Self, SwaptionMatrixError> {
        if expiries.len() < 2
            || tenors.len() < 2
            || expiries[0] <= reference
            || expiries.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(SwaptionMatrixError::InvalidGrid);
        }
        let times = expiries
            .iter()
            .map(|&d| clock.year_fraction(reference, d, None, None))
            .collect::<Vec<_>>();
        let lengths = tenors
            .iter()
            .copied()
            .map(tenor_length)
            .collect::<Result<Vec<_>, _>>()?;
        if times[0] <= 0.
            || times.iter().any(|x| !x.is_finite())
            || times.windows(2).any(|w| w[0] >= w[1])
            || lengths.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(SwaptionMatrixError::InvalidGrid);
        }
        Ok(Self {
            expiries,
            times,
            tenors,
            lengths,
        })
    }
    pub fn check_domain(
        &self,
        t: f64,
        length: f64,
        allow: bool,
    ) -> Result<(), SwaptionMatrixError> {
        let maxt = self.times[self.times.len() - 1];
        if !t.is_finite()
            || t < 0.
            || !length.is_finite()
            || length <= 0.
            || !allow
                && (t - maxt > 42. * f64::EPSILON * t.max(maxt)
                    || length > self.lengths[self.lengths.len() - 1])
        {
            return Err(SwaptionMatrixError::OutOfRange);
        }
        Ok(())
    }
    pub fn accepts<T>(&self, rows: &[Vec<T>]) -> bool {
        rows.len() == self.times.len() && rows.iter().all(|r| r.len() == self.lengths.len())
    }
    pub fn cell(&self, t: f64, length: f64, flat: bool) -> GridCell {
        fn bracket(xs: &[f64], x: f64, flat: bool) -> (usize, f64) {
            let i = xs
                .partition_point(|&v| v <= x)
                .saturating_sub(1)
                .min(xs.len() - 2);
            let x = if flat {
                x.clamp(xs[0], xs[xs.len() - 1])
            } else {
                x
            };
            (i, (x - xs[i]) / (xs[i + 1] - xs[i]))
        }
        let (i, u) = bracket(&self.times, t, flat);
        let (j, v) = bracket(&self.lengths, length, flat);
        // Reuse the same four interior weights for every strike or parameter layer.
        let weights = if u > 0. && u < 1. && v > 0. && v < 1. {
            Weights::Bilinear(corner_weights(u, v))
        } else {
            Weights::Axes(u, v)
        };
        GridCell { i, j, weights }
    }
}
#[derive(Clone, Copy)]
enum Weights {
    Bilinear([f64; 4]),
    Axes(f64, f64),
}
fn corner_weights(u: f64, v: f64) -> [f64; 4] {
    [(1. - u) * (1. - v), v * (1. - u), (1. - v) * u, u * v]
}
#[derive(Clone, Copy)]
pub(crate) struct GridCell {
    i: usize,
    j: usize,
    weights: Weights,
}
impl GridCell {
    pub(crate) fn corners(self) -> [(usize, usize, f64); 4] {
        let Self { i, j, weights } = self;
        let [a, b, c, d] = match weights {
            Weights::Bilinear(w) => w,
            Weights::Axes(u, v) => corner_weights(u, v),
        };
        [(i, j, a), (i, j + 1, b), (i + 1, j, c), (i + 1, j + 1, d)]
    }
    #[inline]
    pub fn interpolate<T: Real>(self, z: &[Vec<T>]) -> T {
        let Self { i, j, weights } = self;
        let (u, v) = match weights {
            Weights::Bilinear([a, b, c, d]) => {
                return z[i][j] * a + z[i][j + 1] * b + z[i + 1][j] * c + z[i + 1][j + 1] * d;
            }
            Weights::Axes(u, v) => (u, v),
        };
        let linear = |a: T, b: T, w: f64| {
            if w == 0. {
                a
            } else if w == 1. {
                b
            } else if (0. ..=1.).contains(&w) {
                a * (1. - w) + b * w
            } else {
                (b - a).mul_add(T::from_f64(w), a)
            }
        };
        let row = |r: usize| linear(z[r][j], z[r][j + 1], v);
        if u == 0. {
            return row(i);
        }
        if u == 1. {
            return row(i + 1);
        }
        // Extrapolate slopes. Large opposite corner weights can cancel
        // even the level of a constant surface.
        linear(row(i), row(i + 1), u)
    }
}
