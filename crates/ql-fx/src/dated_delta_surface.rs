//! FX smiles quoted in signed delta buckets. Interpolate bucket total variance
//! first; then resolve new strikes using the market *at the query maturity*.
use crate::{
    FxAtmConvention, FxDeltaCalculator, FxDeltaConvention, FxDeltaError, FxOptionSide,
    FxSmileError, FxSmileInterpolation, FxSmileSection,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure, curve_time};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FxDeltaBucket {
    Put(f64),
    Atm,
    Call(f64),
}
#[derive(Debug, Clone, Copy)]
pub struct FxSmileConvention {
    pub delta: FxDeltaConvention,
    pub atm: FxAtmConvention,
    /// If absent, the ATM strike uses the same delta convention as the wings.
    pub atm_delta: Option<FxDeltaConvention>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FxSmileDate {
    pub expiry: Date,
    pub delivery: Date,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FxSmileTimeTail {
    FlatVolatility,
    LinearVariance,
}
#[derive(Debug, Clone)]
pub struct FxSurfaceTerms {
    pub reference: Date,
    pub clock: DayCounter,
    pub short: FxSmileConvention,
    /// First date on which the long-tenor convention applies.
    pub switch: Option<(Date, FxSmileConvention)>,
    pub strike_interpolation: FxSmileInterpolation,
    pub flat_wings: bool,
    pub time_tail: FxSmileTimeTail,
}
pub struct FxSmileMarket<'a, T: Real = f64> {
    /// Domestic per unit foreign currency, delivered at spot_date.
    pub spot: T,
    pub spot_date: Date,
    pub domestic: &'a dyn YieldTermStructure<T>,
    pub domestic_clock: &'a DayCounter,
    pub foreign: &'a dyn YieldTermStructure<T>,
    pub foreign_clock: &'a DayCounter,
}
#[derive(Debug, Error)]
pub enum FxSurfaceError {
    #[error("invalid dated delta/volatility grid or nonidentifying quote bucket")]
    InvalidGrid,
    #[error("invalid time, strike, or disallowed extrapolation")]
    OutOfRange,
    #[error("invalid bucket variance, forward or smile value")]
    InvalidValue,
    #[error(transparent)]
    Delta(#[from] FxDeltaError),
    #[error(transparent)]
    Smile(#[from] FxSmileError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}
#[derive(Debug, Clone)]
pub struct DatedFxDeltaSurface<T: Real = f64> {
    terms: FxSurfaceTerms,
    dates: Vec<FxSmileDate>,
    times: Vec<f64>,
    switch: f64,
    buckets: Vec<FxDeltaBucket>,
    vols: Vec<Vec<T>>,
    atm: Option<usize>,
}
impl<T: Real> DatedFxDeltaSurface<T> {
    /// Quotes are annual vols indexed `[expiry][bucket]`. Duplicate delta quotes
    /// or coincident resolved strikes are not silently discarded.
    pub fn new(
        terms: FxSurfaceTerms,
        dates: Vec<FxSmileDate>,
        buckets: Vec<FxDeltaBucket>,
        vols: Vec<Vec<T>>,
    ) -> Result<Self, FxSurfaceError> {
        use FxSurfaceError::*;
        if dates.len() < 2
            || dates.len() != vols.len()
            || buckets.is_empty()
            || dates[0].expiry <= terms.reference
            || dates.iter().any(|d| d.delivery < d.expiry)
            || dates
                .windows(2)
                .any(|w| w[0].expiry >= w[1].expiry || w[0].delivery > w[1].delivery)
            || vols.iter().any(|r| {
                r.len() != buckets.len() || r.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.)
            })
        {
            return Err(InvalidGrid);
        }
        for (i, b) in buckets.iter().enumerate() {
            if buckets[..i].contains(b)
                || match b {
                    FxDeltaBucket::Put(d) => !d.is_finite() || *d >= 0.,
                    FxDeltaBucket::Call(d) => !d.is_finite() || *d <= 0.,
                    FxDeltaBucket::Atm => false,
                }
            {
                return Err(InvalidGrid);
            }
        }
        let time = |d| curve_time(&terms.clock, terms.reference, d);
        let times = dates.iter().map(|d| time(d.expiry)).collect::<Vec<_>>();
        if times[0] <= 0.
            || times.iter().any(|t| !t.is_finite())
            || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(InvalidGrid);
        }
        let switch = if let Some((date, _)) = terms.switch {
            let t = time(date);
            if date <= terms.reference || !t.is_finite() || t <= 0. {
                return Err(InvalidGrid);
            }
            t
        } else {
            f64::INFINITY
        };
        let atm = buckets.iter().position(|b| matches!(b, FxDeltaBucket::Atm));
        Ok(Self {
            terms,
            dates,
            times,
            buckets,
            vols,
            atm,
            switch,
        })
    }
    pub fn expiries(&self) -> &[FxSmileDate] {
        &self.dates
    }
    pub fn buckets(&self) -> &[FxDeltaBucket] {
        &self.buckets
    }
    fn time(&self, t: f64, allow: bool) -> Result<f64, FxSurfaceError> {
        let last = self.times[self.times.len() - 1];
        if !t.is_finite() || t < 0. || t > last && !allow {
            return Err(FxSurfaceError::OutOfRange);
        }
        Ok(if self.terms.time_tail == FxSmileTimeTail::FlatVolatility {
            t.min(last)
        } else {
            t
        })
    }
    fn bucket_vol(&self, t: f64, j: usize) -> Result<T, FxSurfaceError> {
        if t <= self.times[0] {
            return Ok(self.vols[0][j]);
        }
        let i = self
            .times
            .partition_point(|&s| s < t)
            .min(self.times.len() - 1);
        if t == self.times[i] {
            return Ok(self.vols[i][j]);
        }
        let (t0, t1) = (self.times[i - 1], self.times[i]);
        let (a, b) = (self.vols[i - 1][j], self.vols[i][j]);
        let v = if a.val() == 0. && b.val() == 0. {
            if a.has_nonzero_derivative_lanes() || b.has_nonzero_derivative_lanes() {
                return Err(FxSurfaceError::InvalidValue);
            }
            T::zero()
        } else if t < t1 {
            // Annualize the interpolation weights before taking the norm.
            let wa = (t1 - t) / (t1 - t0) * (t0 / t);
            let wb = (t - t0) / (t1 - t0) * (t1 / t);
            ql_math::scaled_math::hypot(a * wa.sqrt(), b * wb.sqrt())
        } else {
            // Keep the last total variance separate from its extrapolated
            // increment, including the zero-slope limit at very long times.
            let scale = a.val().max(b.val()).max(f64::MIN_POSITIVE);
            let inv_sq = Wide::from_f64(1.) / scale / scale;
            let increment = T::sum_products(&[(inv_sq * t1, [b, b]), (-inv_sq * t0, [a, a])]);
            if increment.val() < 0. {
                return Err(FxSurfaceError::InvalidValue);
            }
            let level = T::sum_products(&[(inv_sq * t1 / t, [b, b])]);
            (level + increment * ((t - t1) / t / (t1 - t0))).sqrt() * scale
        };
        v.all_lanes_finite()
            .then_some(v)
            .ok_or(FxSurfaceError::InvalidValue)
    }
    fn convention(&self, t: f64) -> FxSmileConvention {
        if t >= self.switch
            || self.switch.is_finite()
                && (t - self.switch).abs() <= 42. * f64::EPSILON * self.switch.abs().min(t.abs())
        {
            self.terms.switch.map_or(self.terms.short, |p| p.1)
        } else {
            self.terms.short
        }
    }
    fn dated_convention(&self, expiry: Date) -> FxSmileConvention {
        self.terms
            .switch
            .filter(|(first, _)| expiry >= *first)
            .map_or(self.terms.short, |(_, long)| long)
    }
    fn section(
        &self,
        t: f64,
        reg: FxSmileConvention,
        spot: T,
        dd: T,
        df: T,
    ) -> Result<FxSmileSection<T>, FxSurfaceError> {
        let mut knots = Vec::with_capacity(self.buckets.len());
        for (j, b) in self.buckets.iter().enumerate() {
            let v = self.bucket_vol(t, j)?;
            let sd = v * t.sqrt();
            let (side, dc) = match b {
                FxDeltaBucket::Put(_) => (FxOptionSide::Put, reg.delta),
                FxDeltaBucket::Call(_) => (FxOptionSide::Call, reg.delta),
                FxDeltaBucket::Atm => (FxOptionSide::Call, reg.atm_delta.unwrap_or(reg.delta)),
            };
            let c = FxDeltaCalculator::new(side, dc, spot, dd, df, sd)?;
            let k = match b {
                FxDeltaBucket::Put(d) | FxDeltaBucket::Call(d) => {
                    c.strike_from_delta(T::from_f64(*d))?
                }
                FxDeltaBucket::Atm => c.atm_strike(reg.atm)?,
            };
            knots.push((k, v))
        }
        knots.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
        Ok(FxSmileSection::new(
            knots,
            self.terms.strike_interpolation,
            self.terms.flat_wings,
        )?)
    }
    fn date_time(&self, d: FxSmileDate, allow: bool) -> Result<(f64, FxSmileDate), FxSurfaceError> {
        let last = *self.dates.last().unwrap();
        if d.expiry < self.terms.reference
            || d.delivery < d.expiry
            || d.expiry > last.expiry && !allow
        {
            return Err(FxSurfaceError::OutOfRange);
        }
        let frozen =
            d.expiry > last.expiry && self.terms.time_tail == FxSmileTimeTail::FlatVolatility;
        let eff = if frozen { last } else { d };
        let t = self.time(
            curve_time(&self.terms.clock, self.terms.reference, eff.expiry),
            allow,
        )?;
        Ok((t, eff))
    }
    fn discounts(
        &self,
        delivery: Date,
        m: &FxSmileMarket<'_, T>,
    ) -> Result<(T, T), FxSurfaceError> {
        if m.spot_date < self.terms.reference {
            return Err(FxSurfaceError::OutOfRange);
        }
        Ok((
            CashflowDiscount::new(m.domestic, m.domestic_clock, m.spot_date)?.at(delivery)?,
            CashflowDiscount::new(m.foreign, m.foreign_clock, m.spot_date)?.at(delivery)?,
        ))
    }
    /// Resolve the market pillars with each funding curve's clock and the
    /// explicit FX delivery date; expiry controls only the volatility buckets.
    pub fn smile(
        &self,
        d: FxSmileDate,
        m: &FxSmileMarket<'_, T>,
        allow: bool,
    ) -> Result<FxSmileSection<T>, FxSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let (t, effective) = self.date_time(d, allow)?;
            let (dd, df) = self.discounts(effective.delivery, m)?;
            self.section(t, self.dated_convention(effective.expiry), m.spot, dd, df)
        })
    }
    /// None requests the quoted ATM bucket directly, or the ATMF smile if
    /// there is no such quote. The latter requires the funding curves.
    pub fn volatility(
        &self,
        d: FxSmileDate,
        strike: Option<T>,
        m: &FxSmileMarket<'_, T>,
        allow: bool,
    ) -> Result<T, FxSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let (t, effective) = self.date_time(d, allow)?;
            if let (None, Some(j)) = (strike, self.atm) {
                return self.bucket_vol(t, j);
            }
            let (dd, df) = self.discounts(effective.delivery, m)?;
            self.value(
                t,
                self.dated_convention(effective.expiry),
                strike,
                m.spot,
                dd,
                df,
            )
        })
    }
    /// Roll the quoted 25P/ATM/25C *bucket vols* to the requested expiry,
    /// then rebuild market pillars with that expiry's conventions and actual
    /// delivery discounts. Unlike freezing a terminal absolute-strike smile,
    /// these are fresh delta strikes even beyond the last quoted date.
    pub fn vv_anchors(
        &self,
        d: FxSmileDate,
        m: &FxSmileMarket<'_, T>,
        allow: bool,
    ) -> Result<crate::FxVvAnchors<T>, FxSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let (u, _) = self.date_time(d, allow)?;
            let t = curve_time(&self.terms.clock, self.terms.reference, d.expiry);
            let (dd, df) = self.discounts(d.delivery, m)?;
            let vol = |b: FxDeltaBucket| {
                self.buckets
                    .iter()
                    .position(|p| *p == b)
                    .ok_or(FxSurfaceError::InvalidGrid)
                    .and_then(|j| self.bucket_vol(u, j))
            };
            let vols = [
                vol(FxDeltaBucket::Put(-0.25))?,
                vol(FxDeltaBucket::Atm)?,
                vol(FxDeltaBucket::Call(0.25))?,
            ];
            let c = self.dated_convention(d.expiry);
            Ok(crate::FxVvAnchors::new(
                m.spot,
                dd,
                df,
                t,
                vols,
                [c.delta, c.atm_delta.unwrap_or(c.delta), c.delta],
                c.atm,
            )?)
        })
    }
    /// QuantLib's scalar-time route (cash spot; the same scalar time is read
    /// from both funding curves). Use dated volatility for other clocks or delivery.
    pub fn volatility_at_time<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        t: f64,
        strike: Option<T>,
        spot: T,
        domestic: &D,
        foreign: &F,
        allow: bool,
    ) -> Result<T, FxSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let u = self.time(t, allow)?;
            if let (None, Some(j)) = (strike, self.atm) {
                return self.bucket_vol(u, j);
            }
            self.value(
                u,
                self.convention(u),
                strike,
                spot,
                domestic.discount_factor(u),
                foreign.discount_factor(u),
            )
        })
    }
    fn value(
        &self,
        t: f64,
        reg: FxSmileConvention,
        k: Option<T>,
        spot: T,
        dd: T,
        df: T,
    ) -> Result<T, FxSurfaceError> {
        if k.is_some_and(|v| !v.all_lanes_finite() || v.val() <= 0.) {
            return Err(FxSurfaceError::OutOfRange);
        }
        self.section(t, reg, spot, dd, df)?
            .volatility(k.unwrap_or_else(|| crate::fx_forward_rate(spot, dd, df)))
            .map_err(Into::into)
    }
}
