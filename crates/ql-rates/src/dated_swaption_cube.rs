//! Interpolated annual volatility spreads about the market swap-index ATM strike.
//! An index's fixing family, not the option's own floating leg, anchors its smile.
use crate::swaption_grid::{SwaptionGrid, tenor_length};
use crate::{
    DatedSwapIndexMarket, DatedSwaptionVolMatrix, SwapIndexError, SwaptionMatrixError,
    SwaptionVolQuery, SwaptionVolQuote,
};
use ql_ad::Real;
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
impl<T: Real> DatedSwaptionSmile<'_, T> {
    pub fn annual_vols(&self) -> &[T] {
        &self.vols
    }
    /// Linear interpolation in strike (including linear wing extrapolation).
    /// Reject a negative result rather than returning zero volatility.
    pub fn quote(&self, strike: T) -> Result<SwaptionVolQuote<T>, SwaptionCubeError> {
        let m = strike - self.atm_forward;
        let i = self
            .offsets
            .partition_point(|k| *k <= m.val())
            .saturating_sub(1)
            .min(self.offsets.len() - 2);
        let w = (m - self.offsets[i]) / (self.offsets[i + 1] - self.offsets[i]);
        let volatility = (self.vols[i + 1] - self.vols[i]).mul_add(w, self.vols[i]);
        if !m.all_lanes_finite() || !volatility.all_lanes_finite() || volatility.val() < 0. {
            return Err(SwaptionCubeError::InvalidVolatility);
        }
        Ok(SwaptionVolQuote {
            model: self.model,
            volatility,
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
        let length = tenor_length(tenor)?;
        let atm = self
            .atm
            .quote(exercise, length, T::zero(), allow_extrapolation)?;
        let forward = self.market_forward(exercise, tenor, short, long)?;
        let t = self
            .atm
            .clock()
            .year_fraction(self.atm.reference_date(), exercise, None, None);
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
        let days = (span / (self.grid.times[i] - low))
            .mul_add(t - low, f64::from(d0.days()))
            .floor();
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
    }
    pub fn quote_for_swaption(
        &self,
        q: SwaptionVolQuery<T>,
        short: &DatedSwapIndexMarket<'_, T>,
        long: &DatedSwapIndexMarket<'_, T>,
        allow: bool,
    ) -> Result<SwaptionVolQuote<T>, SwaptionCubeError> {
        if q.exercise < self.atm.reference_date()
            || !allow && q.exercise > *self.atm.expiries().last().unwrap()
        {
            return Err(SwaptionMatrixError::OutOfRange.into());
        }
        let t = self
            .atm
            .clock()
            .year_fraction(self.atm.reference_date(), q.exercise, None, None);
        self.quote_at_time(t, q.swap_length, q.strike, short, long, allow)
    }
}
