//! Interpolated annual volatility spreads about the market swap-index ATM strike.
//! An index's fixing family, not the option's own floating leg, anchors its smile.
use crate::swaption_grid::{SwaptionGrid, tenor_length};
use crate::{
    DatedSwapIndexMarket, DatedSwaptionVolMatrix, SwapIndexError, SwaptionMatrixError,
    SwaptionVolQuery, SwaptionVolQuote,
};
use ql_ad::{Real, TapeScope};
use ql_math::scaled_math::mul_ratio;
use ql_time::{BusinessDayConvention, Date, Period, TimeError};
use ql_vol::OptionletModel;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SwaptionCubeError {
    #[error("invalid strike offsets, spread planes or swap-index families")]
    InvalidGrid,
    #[error("invalid interpolated annual volatility")]
    InvalidVolatility,
    #[error(transparent)]
    Matrix(#[from] SwaptionMatrixError),
    #[error(transparent)]
    Index(#[from] SwapIndexError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Debug)]
pub struct DatedSwaptionSmileCube<T: Real = f64> {
    atm: DatedSwaptionVolMatrix<T>,
    grid: SwaptionGrid,
    offsets: Vec<f64>,
    spreads: Vec<Vec<Vec<T>>>,
}
#[derive(Debug)]
pub struct DatedSwaptionSmile<'a, T: Real = f64> {
    pub atm_forward: T,
    pub model: OptionletModel<T>,
    offsets: &'a [f64],
    vols: Vec<T>,
}

// Anchor each segment at the nearer mark, so an exact tiny upper mark
// survives the subtraction of a much larger lower one. Keep the live slope.
fn interpolate_offset<T: Real>(offsets: &[f64], m: T, value: impl Fn(usize) -> T) -> T {
    let i = offsets
        .partition_point(|k| *k <= m.val())
        .saturating_sub(1)
        .min(offsets.len() - 2);
    let (a, b) = (offsets[i], offsets[i + 1]);
    let j = if (m.val() - a).abs() <= (m.val() - b).abs() {
        i
    } else {
        i + 1
    };
    let (gap, width) = if (b - a).is_finite() && (m.val() - offsets[j]).is_finite() {
        (m - offsets[j], b - a)
    } else {
        (m * 0.5 - offsets[j] * 0.5, b * 0.5 - a * 0.5)
    };
    let change = value(i + 1) - value(i);
    if (1e-60..=1e60).contains(&width) && (gap.val() == 0. || (gap.val() / width).is_normal()) {
        change.mul_add(gap / width, value(j))
    } else {
        value(j) + mul_ratio(change, gap, T::from_f64(width))
    }
}

impl<T: Real> DatedSwaptionSmile<'_, T> {
    pub fn annual_vols(&self) -> &[T] {
        &self.vols
    }
    /// Linear interpolation in strike (including linear wing extrapolation).
    /// Reject a negative result rather than returning zero volatility.
    pub fn quote(&self, strike: T) -> Result<SwaptionVolQuote<T>, SwaptionCubeError> {
        TapeScope::rollback_on_err(|| {
            if let OptionletModel::ShiftedLognormal { shift } = self.model
                && (!shift.all_lanes_finite() || shift.val() < 0.)
            {
                return Err(SwaptionCubeError::InvalidVolatility);
            }
            let m = strike - self.atm_forward;
            let volatility = interpolate_offset(self.offsets, m, |i| self.vols[i]);
            if !m.all_lanes_finite() || !volatility.all_lanes_finite() || volatility.val() < 0. {
                return Err(SwaptionCubeError::InvalidVolatility);
            }
            Ok(SwaptionVolQuote {
                model: self.model,
                volatility,
            })
        })
    }
}

impl<T: Real> DatedSwaptionSmileCube<T> {
    /// Spread planes are indexed `[strike offset][expiry][swap tenor]`.
    /// Their axes need not coincide with those of the ATM matrix.
    pub fn new(
        atm: DatedSwaptionVolMatrix<T>,
        expiries: Vec<Date>,
        tenors: Vec<Period>,
        offsets: Vec<f64>,
        spreads: Vec<Vec<Vec<T>>>,
    ) -> Result<Self, SwaptionCubeError> {
        let grid = SwaptionGrid::new(atm.reference_date(), atm.clock(), expiries, tenors)?;
        if offsets.len() < 2
            || offsets.len() != spreads.len()
            || offsets.iter().any(|x| !x.is_finite())
            || offsets.windows(2).any(|w| w[0] >= w[1])
            || spreads
                .iter()
                .any(|z| !grid.accepts(z) || z.iter().flatten().any(|v| !v.all_lanes_finite()))
        {
            return Err(SwaptionCubeError::InvalidGrid);
        }
        Ok(Self {
            atm,
            grid,
            offsets,
            spreads,
        })
    }
    pub(crate) fn calibration_grid(&self) -> &SwaptionGrid {
        &self.grid
    }
    pub fn strike_offsets(&self) -> &[f64] {
        &self.offsets
    }
    pub(crate) fn node_spread(&self, i: usize, j: usize, offset: T) -> T {
        interpolate_offset(&self.offsets, offset, |k| self.spreads[k][i][j])
    }
    pub fn atm_surface(&self) -> &DatedSwaptionVolMatrix<T> {
        &self.atm
    }
    fn family<'a, 'm>(
        &self,
        tenor: Period,
        short: &'a DatedSwapIndexMarket<'m, T>,
        long: &'a DatedSwapIndexMarket<'m, T>,
    ) -> Result<&'a DatedSwapIndexMarket<'m, T>, SwaptionCubeError> {
        let cutoff = tenor_length(short.index.tenor())?;
        if cutoff >= tenor_length(long.index.tenor())? {
            return Err(SwaptionCubeError::InvalidGrid);
        }
        Ok(if tenor_length(tenor)? > cutoff {
            long
        } else {
            short
        })
    }
    pub(crate) fn market_forward(
        &self,
        exercise: Date,
        tenor: Period,
        short: &DatedSwapIndexMarket<'_, T>,
        long: &DatedSwapIndexMarket<'_, T>,
    ) -> Result<T, SwaptionCubeError> {
        Ok(self.family(tenor, short, long)?.rate(exercise, tenor)?)
    }
    /// Explicit date/tenor path: exercise must be a valid fixing date for the
    /// chosen market index. Its own quote/curve risk remains live through ATM.
    pub fn smile(
        &self,
        exercise: Date,
        tenor: Period,
        short: &DatedSwapIndexMarket<'_, T>,
        long: &DatedSwapIndexMarket<'_, T>,
        allow_extrapolation: bool,
    ) -> Result<DatedSwaptionSmile<'_, T>, SwaptionCubeError> {
        TapeScope::rollback_on_err(|| {
            let length = tenor_length(tenor)?;
            let t = self.atm.exercise_time(exercise, allow_extrapolation)?;
            let atm = self
                .atm
                .quote_at_time(t, length, T::zero(), allow_extrapolation)?;
            let forward = self.market_forward(exercise, tenor, short, long)?;
            let cell = self.grid.cell(t, length, false);
            let vols = self
                .spreads
                .iter()
                .map(|z| atm.volatility + cell.interpolate(z))
                .collect::<Vec<_>>();
            if vols.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.) {
                return Err(SwaptionCubeError::InvalidVolatility);
            }
            Ok(DatedSwaptionSmile {
                atm_forward: forward,
                model: atm.model,
                offsets: &self.offsets,
                vols,
            })
        })
    }
    /// QuantLib's time/length path reconstructs an option date by interpolating
    /// serial dates, then applies Following on the selected index and rounds the
    /// tenor to months. The public shift is still queried at the original coordinates.
    pub fn quote_at_time(
        &self,
        t: f64,
        length: f64,
        strike: T,
        short: &DatedSwapIndexMarket<'_, T>,
        long: &DatedSwapIndexMarket<'_, T>,
        allow: bool,
    ) -> Result<SwaptionVolQuote<T>, SwaptionCubeError> {
        TapeScope::rollback_on_err(|| {
            let model = self.atm.quote_at_time(t, length, strike, allow)?.model;
            let m = (12. * length).round();
            if m < 1. || m > f64::from(i32::MAX) {
                return Err(SwaptionCubeError::InvalidGrid);
            }
            let tenor = Period::Months(m as i32);
            let i = self
                .grid
                .times
                .partition_point(|v| *v < t)
                .min(self.grid.times.len() - 1);
            let (low, d0) = if i == 0 {
                (0., self.atm.reference_date())
            } else {
                (self.grid.times[i - 1], self.grid.expiries[i - 1])
            };
            let d1 = self.grid.expiries[i];
            let span = (i64::from(d1.days()) - i64::from(d0.days())) as f64;
            let days = if t == self.grid.times[i] {
                f64::from(d1.days())
            } else {
                (span / (self.grid.times[i] - low))
                    .mul_add(t - low, f64::from(d0.days()))
                    .floor()
            };
            if days < f64::from(i32::MIN) || days > f64::from(i32::MAX) {
                return Err(TimeError::OutOfRange.into());
            }
            let date = self
                .family(tenor, short, long)?
                .index
                .fixing_calendar()
                .try_adjust(
                    Date::from_days(days as i32),
                    BusinessDayConvention::Following,
                )?;
            let vol = self
                .smile(date, tenor, short, long, true)?
                .quote(strike)?
                .volatility;
            Ok(SwaptionVolQuote {
                model,
                volatility: vol,
            })
        })
    }
    pub fn quote_for_swaption(
        &self,
        q: SwaptionVolQuery<T>,
        short: &DatedSwapIndexMarket<'_, T>,
        long: &DatedSwapIndexMarket<'_, T>,
        allow: bool,
    ) -> Result<SwaptionVolQuote<T>, SwaptionCubeError> {
        let t = self.atm.exercise_time(q.exercise, allow)?;
        self.quote_at_time(t, q.swap_length, q.strike, short, long, allow)
    }
}
