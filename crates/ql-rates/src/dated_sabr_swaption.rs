//! Fixed-beta SABR fitted at observed swaption tenors. The sparse parameter
//! and **market forward** layers are interpolated, not the spread quotes.
//! Supports displaced lognormal Hagan and the positive-rate, zero-displacement
//! Hagan normal convention, with optional ATM-grid smile filling. No arbitrage repair.
mod dense;
mod fit;
use crate::swaption_grid::{SwaptionGrid, tenor_length};
use crate::{
    DatedSwapIndexMarket, DatedSwaptionSmileCube, DatedSwaptionVolMatrix, SwaptionCubeError,
    SwaptionMatrixError, SwaptionVolQuery, SwaptionVolQuote,
};
pub use dense::SabrDenseFill;
use ql_ad::Real;
use ql_time::{Date, Period};
use ql_vol::{AdSabrSmile, OptionletModel, sabr_z_over_chi};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SabrCubeGuess {
    pub alpha: f64,
    pub nu: f64,
    pub rho: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SabrCubeFit {
    pub beta: f64,
    pub guesses: Vec<SabrCubeGuess>,
    pub max_iterations: usize,
    pub optimizer_tolerance: f64,
    /// Maximum absolute annual volatility error over the retained strikes.
    pub max_quote_error: f64,
    /// Exclude strikes below this displaced level before checking identification.
    pub cutoff_shifted_strike: f64,
}
impl Default for SabrCubeFit {
    fn default() -> Self {
        Self {
            beta: 0.5,
            guesses: vec![SabrCubeGuess {
                alpha: 0.04,
                nu: 0.4,
                rho: 0.,
            }],
            max_iterations: 250,
            optimizer_tolerance: 1e-12,
            max_quote_error: 1e-4,
            cutoff_shifted_strike: 1e-4,
        }
    }
}
#[derive(Debug, Error)]
pub enum SabrCubeError {
    #[error("invalid SABR input or displaced strike/forward")]
    InvalidInput,
    #[error("the retained annual quotes do not identify alpha, rho and nu")]
    Unidentified,
    #[error("no valid SABR fit within the configured quote tolerance")]
    Calibration,
    #[error(transparent)]
    Market(#[from] SwaptionCubeError),
    #[error(transparent)]
    Matrix(#[from] SwaptionMatrixError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSabrSection {
    pub expiry_time: f64,
    pub forward: f64,
    pub alpha: f64,
    pub beta: f64,
    pub nu: f64,
    pub rho: f64,
    pub model: OptionletModel<f64>,
}

// Black uses the existing Hagan kernel. QL's normal formula uses log-moneyness
// and two log-chord correction factors (not the exact-CEV-chord normal approximation).
#[allow(clippy::too_many_arguments)]
fn annual<T: Real>(normal: bool, f: T, k: T, t: f64, a: T, b: f64, n: T, r: T) -> T {
    let beta = T::from_f64(b);
    if !normal {
        return AdSabrSmile {
            forward: f,
            expiry: T::from_f64(t),
            alpha: a,
            beta,
            rho: r,
            nu: n,
        }
        .vol(k);
    }
    let l = (f / k).ln();
    let prod = f * k;
    let m = prod.powf((1. - b) / 2.);
    let z = n / a * m * l;
    let l2 = l * l;
    let c = l2 * ((1. - b) * (1. - b));
    let chord = (T::one() + l2 / 24. + l2 * l2 / 1920.) / (T::one() + c / 24. + c * c / 1920.);
    let corr = -(a / m) * (a / m) * (b * (2. - b) / 24.)
        + r * n * a / m * (b / 4.)
        + (T::from_f64(2.) - r * r * 3.) * n * n / 24.;
    a * prod.powf(b / 2.) * chord * sabr_z_over_chi(z, r) * corr.mul_add(T::from_f64(t), T::one())
}
impl DatedSabrSection {
    /// Strike derivatives hold the fitted parameters, shift and forward fixed.
    /// Reject strikes outside the displaced positive domain rather than pricing
    /// them at an artificial strike; positive strikes are not silently clamped.
    pub fn quote<T: Real>(&self, strike: T) -> Result<SwaptionVolQuote<T>, SabrCubeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (model, shift, normal) = match self.model {
                OptionletModel::Normal => (OptionletModel::Normal, 0., true),
                OptionletModel::ShiftedLognormal { shift } => (
                    OptionletModel::ShiftedLognormal {
                        shift: T::from_f64(shift),
                    },
                    shift,
                    false,
                ),
            };
            if !self.expiry_time.is_finite()
                || self.expiry_time <= 0.
                || !self.alpha.is_finite()
                || self.alpha <= 0.
                || !(0.0..=1.).contains(&self.beta)
                || !self.nu.is_finite()
                || self.nu < 0.
                || self.rho.abs() >= 1.
                || !self.rho.is_finite()
                || !shift.is_finite()
                || shift < 0.
            {
                return Err(SabrCubeError::InvalidInput);
            }
            let f = self.forward + shift;
            let k = strike + shift;
            if !(f.is_finite() && f > 0. && k.all_lanes_finite() && k.val() > 0.) {
                return Err(SabrCubeError::InvalidInput);
            }
            let vol = annual(
                normal,
                T::from_f64(f),
                k,
                self.expiry_time,
                T::from_f64(self.alpha),
                self.beta,
                T::from_f64(self.nu),
                T::from_f64(self.rho),
            );
            if !vol.all_lanes_finite() || vol.val() <= 0. {
                return Err(SabrCubeError::InvalidInput);
            }
            Ok(SwaptionVolQuote {
                model,
                volatility: vol,
            })
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SabrFitQuality {
    pub quotes_used: usize,
    pub max_error: f64,
    /// QuantLib's equal-weight fit diagnostic: sqrt(sum of squared errors / (n - 1)).
    pub rms_error: f64,
}
#[derive(Clone, Debug)]
pub struct DatedSabrSwaptionCube {
    atm: DatedSwaptionVolMatrix<f64>,
    grid: SwaptionGrid,
    beta: f64,
    // [alpha, nu, rho, market swap-index forward][expiry][tenor].
    layers: [Vec<Vec<f64>>; 4],
    quality: Vec<Vec<SabrFitQuality>>,
}
impl DatedSabrSwaptionCube {
    /// Unweighted annual-vol least squares at each observed smile, with the
    /// same beta fixed across the grid. Refit after market or curve shocks.
    pub fn fit(
        market: &DatedSwaptionSmileCube,
        short: &DatedSwapIndexMarket<'_>,
        long: &DatedSwapIndexMarket<'_>,
        cfg: &SabrCubeFit,
    ) -> Result<Self, SabrCubeError> {
        fit::validate(cfg)?;
        let g = market.calibration_grid();
        Self::build(market.atm_surface(), g, cfg.beta, |i, j| {
            let smile = market.smile(g.expiries[i], g.tenors[j], short, long, true)?;
            let (p, q) = fit::section(
                cfg,
                smile.model,
                smile.atm_forward,
                g.times[i],
                market.strike_offsets(),
                smile.annual_vols(),
                None,
            )?;
            Ok((p, smile.atm_forward, q))
        })
    }
    fn build(
        atm: &DatedSwaptionVolMatrix,
        grid: &SwaptionGrid,
        beta: f64,
        mut fit_node: impl FnMut(
            usize,
            usize,
        ) -> Result<(SabrCubeGuess, f64, SabrFitQuality), SabrCubeError>,
    ) -> Result<Self, SabrCubeError> {
        let mut layers: [Vec<Vec<f64>>; 4] =
            std::array::from_fn(|_| vec![vec![0.; grid.tenors.len()]; grid.expiries.len()]);
        let mut quality = Vec::with_capacity(grid.expiries.len());
        for i in 0..grid.expiries.len() {
            let mut row = Vec::with_capacity(grid.tenors.len());
            for j in 0..grid.tenors.len() {
                let (p, f, q) = fit_node(i, j)?;
                for (layer, val) in layers.iter_mut().zip([p.alpha, p.nu, p.rho, f]) {
                    layer[i][j] = val;
                }
                row.push(q);
            }
            quality.push(row);
        }
        Ok(Self {
            atm: atm.clone(),
            grid: grid.clone(),
            beta,
            layers,
            quality,
        })
    }
    pub fn fit_quality(&self) -> &[Vec<SabrFitQuality>] {
        &self.quality
    }
    pub fn expiries(&self) -> &[Date] {
        &self.grid.expiries
    }
    pub fn tenors(&self) -> &[Period] {
        &self.grid.tenors
    }
    fn exercise_time(&self, date: Date, allow: bool) -> Result<f64, SabrCubeError> {
        if date <= self.atm.reference_date()
            || !allow && date > *self.atm.expiries().last().unwrap()
        {
            return Err(SwaptionMatrixError::OutOfRange.into());
        }
        Ok(self
            .atm
            .clock()
            .year_fraction(self.atm.reference_date(), date, None, None))
    }
    pub fn smile(
        &self,
        exercise: Date,
        tenor: Period,
        allow: bool,
    ) -> Result<DatedSabrSection, SabrCubeError> {
        let t = self.exercise_time(exercise, allow)?;
        self.smile_at_time(t, tenor_length(tenor)?, allow)
    }
    pub fn smile_at_time(
        &self,
        t: f64,
        length: f64,
        allow: bool,
    ) -> Result<DatedSabrSection, SabrCubeError> {
        let model = self.atm.quote_at_time(t, length, 0., allow)?.model;
        if t <= 0. {
            return Err(SabrCubeError::InvalidInput);
        }
        let cell = self.grid.cell(t, length, true);
        let [alpha, nu, rho, forward] = self.layers.each_ref().map(|m| cell.interpolate(m));
        let shift = match model {
            OptionletModel::Normal => 0.,
            OptionletModel::ShiftedLognormal { shift } => shift,
        };
        if !(forward + shift).is_finite() || forward + shift <= 0. {
            return Err(SabrCubeError::InvalidInput);
        }
        Ok(DatedSabrSection {
            expiry_time: t,
            forward,
            alpha,
            beta: self.beta,
            nu,
            rho,
            model,
        })
    }
    pub fn quote_for_swaption<T: Real>(
        &self,
        q: SwaptionVolQuery<T>,
        allow: bool,
    ) -> Result<SwaptionVolQuote<T>, SabrCubeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = self.exercise_time(q.exercise, allow)?;
            self.smile_at_time(t, q.swap_length, allow)?.quote(q.strike)
        })
    }
}
