//! Dated year-on-year inflation caps, floors, collars, and capped/floored YoY coupons.
//!
//! Matches QuantLib `YoYInflationCapFloor`, `YoYInflationCapFloorEngine` (Black,
//! displaced/unit-displaced Black, Bachelier), and `CappedFlooredYoYInflationCoupon`,
//! while preserving exact put-call-swap parity against [`crate::DatedYoySwap`].
use crate::{
    CpiInterpolation, DatedCpiError, DatedYoyError, DatedYoySwapError, MonthlyYoyCurveError,
    MonthlyZeroError, YoyHistory, YoyObservation, YoySwapIndex, cpi_month_offset,
};
use ql_ad::{Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, SwapPayment, SwapValuationDates, YieldTermStructure,
};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

/// Optionlet volatility model on annual YoY inflation rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum YoyVolModel<T: Real = f64> {
    Black,
    ShiftedBlack { shift: T },
    Bachelier,
}

impl<T: Real> YoyVolModel<T> {
    /// QuantLib `YoYInflationUnitDisplacedBlackCapFloorEngine` (`1 + r` lognormal).
    pub fn unit_displaced_black() -> Self {
        Self::ShiftedBlack { shift: T::one() }
    }

    pub fn to_optionlet_model(self) -> OptionletModel<T> {
        match self {
            Self::Black => OptionletModel::ShiftedLognormal { shift: T::zero() },
            Self::ShiftedBlack { shift } => OptionletModel::ShiftedLognormal { shift },
            Self::Bachelier => OptionletModel::Normal,
        }
    }

    pub fn unit_price(
        self,
        forward: T,
        strike: T,
        expiry: f64,
        vol: T,
        is_call: bool,
    ) -> Result<T, OptionletError> {
        self.to_optionlet_model()
            .unit_price(forward, strike, expiry, vol, is_call)
    }
}

impl YoyVolModel<f64> {
    pub fn implied_vol(
        self,
        forward: f64,
        strike: f64,
        expiry: f64,
        undiscounted_price: f64,
        is_call: bool,
    ) -> Result<f64, OptionletError> {
        self.to_optionlet_model()
            .implied_vol(forward, strike, expiry, undiscounted_price, is_call)
    }
}

/// Volatility surface base date matching QuantLib `YoYOptionletVolatilitySurface::baseDate()`.
pub fn yoy_vol_base_date(
    reference_date: Date,
    lag_months: u32,
    interpolation: CpiInterpolation,
) -> Result<Date, DatedCpiError> {
    let back = -i32::try_from(lag_months).map_err(|_| DatedCpiError::InvalidConvention)?;
    match interpolation {
        CpiInterpolation::Flat => cpi_month_offset(reference_date, back),
        CpiInterpolation::Linear => Ok(reference_date.add_months(back, false)),
    }
}

/// Effective volatility observation date of a coupon contract date matching
/// QuantLib `YoYOptionletVolatilitySurface::timeFromBase`.
pub fn yoy_vol_observation_date(
    contract_date: Date,
    lag_months: u32,
    interpolation: CpiInterpolation,
) -> Result<Date, DatedCpiError> {
    yoy_vol_base_date(contract_date, lag_months, interpolation)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedYoyStrike<T: Real = f64> {
    Cap(T),
    Floor(T),
    /// Long the cap at `cap` and short the floor at `floor` (`cap_npv - floor_npv`).
    Collar {
        cap: T,
        floor: T,
    },
}

#[derive(Debug, Error)]
pub enum DatedYoyCapFloorError {
    #[error("invalid YoY cap/floor or capped/floored coupon terms")]
    InvalidTerms,
    #[error("invalid valuation, settlement, or volatility base dates")]
    InvalidDates,
    #[error("unrepresentable YoY cap/floor valuation")]
    InvalidValue,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Observation(#[from] DatedYoyError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Swap(#[from] DatedYoySwapError),
    #[error(transparent)]
    YoyCurve(#[from] MonthlyYoyCurveError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedYoyOptionlet<T: Real = f64> {
    pub payment_date: Date,
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub accrual_fraction: f64,
    pub observation: YoyObservation,
    pub vol_observation_date: Date,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    /// Strikes on the geared coupon rate `gearing * yoy_rate + spread`.
    pub strikes: DatedYoyStrike<T>,
}

pub struct DatedYoyCapFloorTerms<'a, T: Real = f64> {
    pub index: YoySwapIndex,
    pub notional: f64,
    pub yoy_tenor: Period,
    pub yoy_clock: DayCounter,
    pub yoy_payment: SwapPayment<'a>,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub gearing: T,
    pub spread: T,
    pub strikes: DatedYoyStrike<T>,
}

#[derive(Clone, Debug)]
pub struct DatedYoyCapFloor<T: Real = f64> {
    index: YoySwapIndex,
    interpolation: CpiInterpolation,
    lets: Vec<DatedYoyOptionlet<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedYoyOptionletValue<T: Real = f64> {
    /// Ungeared YoY fixing/projection, or `None` when the payment is not entitled.
    pub forward: Option<T>,
    pub is_fixed: bool,
    pub expiry: f64,
    pub npv: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedYoyCapFloorValue<T: Real = f64> {
    pub npv: T,
    pub yoy_annuity: T,
    /// Ungeared par YoY swap rate over entitled coupons (`sum(df * tau * N * fwd) / yoy_annuity`).
    pub atm_yoy_swap_rate: Option<T>,
    pub optionlets: Vec<DatedYoyOptionletValue<T>>,
}

fn valid_strikes<T: Real>(s: DatedYoyStrike<T>) -> bool {
    match s {
        DatedYoyStrike::Cap(k) | DatedYoyStrike::Floor(k) => k.all_lanes_finite(),
        DatedYoyStrike::Collar { cap, floor } => cap.all_lanes_finite() && floor.all_lanes_finite(),
    }
}

fn valid_optionlet<T: Real>(row: &DatedYoyOptionlet<T>) -> bool {
    row.accrual_start < row.accrual_end
        && row.payment_date > row.accrual_start
        && row.accrual_fraction.is_finite()
        && row.accrual_fraction > 0.
        && row.notional.is_finite()
        && row.notional > 0.
        && row.gearing.all_lanes_finite()
        && row.gearing.val() != 0.
        && row.spread.all_lanes_finite()
        && valid_strikes(row.strikes)
}

fn resolve_coupon_rate<T: Real>(
    observation: YoyObservation,
    as_of: Date,
    history: YoyHistory<'_>,
    mut forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
    forecast_cpi: &mut Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
) -> Result<(T, bool), DatedYoyCapFloorError> {
    let used_forecast = std::cell::Cell::new(false);
    let rate = match forecast_cpi {
        None => observation.rate(as_of, history, |d| {
            used_forecast.set(true);
            forecast_yoy(d)
        })?,
        Some(fc) => observation.rate_with_cpi_forecast(
            as_of,
            history,
            |d| {
                used_forecast.set(true);
                forecast_yoy(d)
            },
            |d| {
                used_forecast.set(true);
                (**fc)(d)
            },
        )?,
    };
    Ok((rate, !used_forecast.get()))
}

#[allow(clippy::too_many_arguments)]
fn price_single_leg<T: Real>(
    forward: T,
    is_fixed: bool,
    vol_obs_date: Date,
    vol_base_date: Date,
    vol_clock: &DayCounter,
    gearing: T,
    spread: T,
    strike: T,
    is_cap: bool,
    model: YoyVolModel<T>,
    mut vol: impl FnMut(Date, T) -> Result<T, OptionletError>,
) -> Result<(T, f64), DatedYoyCapFloorError> {
    let expiry = if !is_fixed && vol_obs_date > vol_base_date {
        let t = vol_clock.year_fraction(vol_base_date, vol_obs_date, None, None);
        if !t.is_finite() || t < 0. {
            return Err(DatedYoyCapFloorError::InvalidDates);
        }
        t
    } else {
        0.
    };
    if expiry == 0. {
        let coupon_rate = gearing.mul_add(forward, spread);
        let intrinsic = (if is_cap {
            coupon_rate - strike
        } else {
            strike - coupon_rate
        })
        .max_val(T::zero());
        return Ok((intrinsic, 0.));
    }
    let k_eff = (strike - spread) / gearing;
    if !k_eff.all_lanes_finite() {
        return Err(DatedYoyCapFloorError::InvalidTerms);
    }
    let sigma = vol(vol_obs_date, k_eff)?;
    let is_call = is_cap == (gearing.val() > 0.);
    let unit = gearing.abs() * model.unit_price(forward, k_eff, expiry, sigma, is_call)?;
    Ok((unit, expiry))
}

impl<T: Real> DatedYoyCapFloor<T> {
    pub fn from_optionlets(
        index: YoySwapIndex,
        interpolation: CpiInterpolation,
        optionlets: Vec<DatedYoyOptionlet<T>>,
    ) -> Result<Self, DatedYoyCapFloorError> {
        if optionlets.is_empty() || !optionlets.iter().all(valid_optionlet) {
            return Err(DatedYoyCapFloorError::InvalidTerms);
        }
        Ok(Self {
            index,
            interpolation,
            lets: optionlets,
        })
    }

    pub fn from_schedule(
        yoy: &Schedule,
        t: DatedYoyCapFloorTerms<'_, T>,
    ) -> Result<Self, DatedYoyCapFloorError> {
        if !t.notional.is_finite()
            || t.notional <= 0.
            || !t.gearing.all_lanes_finite()
            || t.gearing.val() == 0.
            || !t.spread.all_lanes_finite()
            || !valid_strikes(t.strikes)
        {
            return Err(DatedYoyCapFloorError::InvalidTerms);
        }
        let refs = yoy.floating_coupon_reference_periods(t.yoy_tenor, yoy.convention)?;
        let mut lets = Vec::with_capacity(refs.len());
        for (w, (a, b)) in yoy.dates().windows(2).zip(refs) {
            let pay = t.yoy_payment.pay(w[1])?;
            let tau = t.yoy_clock.year_fraction(w[0], w[1], Some(a), Some(b));
            if pay <= w[0] || !tau.is_finite() || tau <= 0. {
                return Err(DatedYoyCapFloorError::InvalidTerms);
            }
            let obs = YoyObservation::resolve(w[1], t.observation_lag_months, t.interpolation)?;
            if obs.latest_month() > t.index.cpi_index().availability_month(pay)? {
                return Err(DatedYoyCapFloorError::InvalidTerms);
            }
            let vol_obs =
                yoy_vol_observation_date(w[1], t.observation_lag_months, t.interpolation)?;
            lets.push(DatedYoyOptionlet {
                payment_date: pay,
                accrual_start: w[0],
                accrual_end: w[1],
                accrual_fraction: tau,
                observation: obs,
                vol_observation_date: vol_obs,
                notional: t.notional,
                gearing: t.gearing,
                spread: t.spread,
                strikes: t.strikes,
            });
        }
        Self::from_optionlets(t.index, t.interpolation, lets)
    }

    pub fn index(&self) -> &YoySwapIndex {
        &self.index
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn optionlets(&self) -> &[DatedYoyOptionlet<T>] {
        &self.lets
    }
    pub fn optionlet(&self, index: usize) -> Option<Self> {
        self.lets.get(index).copied().map(|let_i| Self {
            index: self.index.clone(),
            interpolation: self.interpolation,
            lets: vec![let_i],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: YoyVolModel<T>,
        vol_base_date: Date,
        vol_clock: &DayCounter,
        mut forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
        mut forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
        mut vol: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedYoyCapFloorValue<T>, DatedYoyCapFloorError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedYoyCapFloorError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut npv = T::zero();
            let mut ya = T::zero();
            let mut projected = T::zero();
            let mut out = Vec::with_capacity(self.lets.len());
            for row in &self.lets {
                if !dates.entitled(row.payment_date) {
                    out.push(DatedYoyOptionletValue {
                        forward: None,
                        is_fixed: false,
                        expiry: 0.,
                        npv: T::zero(),
                    });
                    continue;
                }
                if !self.index.accepts(history) {
                    return Err(DatedYoyCapFloorError::InvalidTerms);
                }
                let df = disc.at(row.payment_date)?;
                let scale = df * (row.accrual_fraction * row.notional);
                let (fwd, is_fixed) = resolve_coupon_rate(
                    row.observation,
                    as_of,
                    history,
                    &mut forecast_yoy,
                    &mut forecast_cpi,
                )?;
                ya += scale;
                projected = fwd.mul_add(scale, projected);
                let (unit, expiry) = match row.strikes {
                    DatedYoyStrike::Cap(k) => price_single_leg(
                        fwd,
                        is_fixed,
                        row.vol_observation_date,
                        vol_base_date,
                        vol_clock,
                        row.gearing,
                        row.spread,
                        k,
                        true,
                        model,
                        &mut vol,
                    )?,
                    DatedYoyStrike::Floor(k) => price_single_leg(
                        fwd,
                        is_fixed,
                        row.vol_observation_date,
                        vol_base_date,
                        vol_clock,
                        row.gearing,
                        row.spread,
                        k,
                        false,
                        model,
                        &mut vol,
                    )?,
                    DatedYoyStrike::Collar { cap, floor } => {
                        let (c_unit, exp_c) = price_single_leg(
                            fwd,
                            is_fixed,
                            row.vol_observation_date,
                            vol_base_date,
                            vol_clock,
                            row.gearing,
                            row.spread,
                            cap,
                            true,
                            model,
                            &mut vol,
                        )?;
                        let (f_unit, _) = price_single_leg(
                            fwd,
                            is_fixed,
                            row.vol_observation_date,
                            vol_base_date,
                            vol_clock,
                            row.gearing,
                            row.spread,
                            floor,
                            false,
                            model,
                            &mut vol,
                        )?;
                        (c_unit - f_unit, exp_c)
                    }
                };
                let pv = unit * scale;
                npv += pv;
                if !pv.all_lanes_finite() || !npv.all_lanes_finite() {
                    return Err(DatedYoyCapFloorError::InvalidValue);
                }
                out.push(DatedYoyOptionletValue {
                    forward: Some(fwd),
                    is_fixed,
                    expiry,
                    npv: pv,
                });
            }
            let atm = (ya.val() > 0.).then(|| projected / ya);
            if !ya.all_lanes_finite() || atm.is_some_and(|v| !v.all_lanes_finite()) {
                return Err(DatedYoyCapFloorError::InvalidValue);
            }
            Ok(DatedYoyCapFloorValue {
                npv,
                yoy_annuity: ya,
                atm_yoy_swap_rate: atm,
                optionlets: out,
            })
        })
    }
}

/// Dated capped and/or floored year-on-year inflation coupon paying
/// `notional * tau * clamp(gearing * yoy_rate + spread, floor, cap)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CappedFlooredYoyCoupon<T: Real = f64> {
    pub payment_date: Date,
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub accrual_fraction: f64,
    pub observation: YoyObservation,
    pub vol_observation_date: Date,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    pub cap: Option<T>,
    pub floor: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CappedFlooredYoyCouponValue<T: Real = f64> {
    pub index_fixing: Option<T>,
    pub vanilla_rate: Option<T>,
    pub effective_rate: Option<T>,
    pub is_fixed: bool,
    pub npv: T,
}

impl<T: Real> CappedFlooredYoyCoupon<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        payment_date: Date,
        accrual_start: Date,
        accrual_end: Date,
        accrual_fraction: f64,
        observation: YoyObservation,
        vol_observation_date: Date,
        notional: f64,
        gearing: T,
        spread: T,
        cap: Option<T>,
        floor: Option<T>,
    ) -> Result<Self, DatedYoyCapFloorError> {
        if accrual_start >= accrual_end
            || payment_date <= accrual_start
            || !accrual_fraction.is_finite()
            || accrual_fraction <= 0.
            || !notional.is_finite()
            || notional <= 0.
            || !gearing.all_lanes_finite()
            || gearing.val() == 0.
            || !spread.all_lanes_finite()
            || cap.is_some_and(|c| !c.all_lanes_finite())
            || floor.is_some_and(|f| !f.all_lanes_finite())
            || cap.zip(floor).is_some_and(|(c, f)| c.val() < f.val())
        {
            return Err(DatedYoyCapFloorError::InvalidTerms);
        }
        Ok(Self {
            payment_date,
            accrual_start,
            accrual_end,
            accrual_fraction,
            observation,
            vol_observation_date,
            notional,
            gearing,
            spread,
            cap,
            floor,
        })
    }

    pub fn effective_cap(&self) -> Option<T> {
        self.cap.map(|c| (c - self.spread) / self.gearing)
    }

    pub fn effective_floor(&self) -> Option<T> {
        self.floor.map(|f| (f - self.spread) / self.gearing)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &YoySwapIndex,
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: YoyVolModel<T>,
        vol_base_date: Date,
        vol_clock: &DayCounter,
        forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
        mut forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
        mut vol: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<CappedFlooredYoyCouponValue<T>, DatedYoyCapFloorError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedYoyCapFloorError::InvalidDates);
            }
            if !dates.entitled(self.payment_date) {
                return Ok(CappedFlooredYoyCouponValue {
                    index_fixing: None,
                    vanilla_rate: None,
                    effective_rate: None,
                    is_fixed: false,
                    npv: T::zero(),
                });
            }
            if !index.accepts(history) {
                return Err(DatedYoyCapFloorError::InvalidTerms);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let df = disc.at(self.payment_date)?;
            let (fwd, is_fixed) = resolve_coupon_rate(
                self.observation,
                as_of,
                history,
                forecast_yoy,
                &mut forecast_cpi,
            )?;
            let vanilla = self.gearing.mul_add(fwd, self.spread);
            let floor_opt = match self.floor {
                None => T::zero(),
                Some(f) => {
                    price_single_leg(
                        fwd,
                        is_fixed,
                        self.vol_observation_date,
                        vol_base_date,
                        vol_clock,
                        self.gearing,
                        self.spread,
                        f,
                        false,
                        model,
                        &mut vol,
                    )?
                    .0
                }
            };
            let cap_opt = match self.cap {
                None => T::zero(),
                Some(c) => {
                    price_single_leg(
                        fwd,
                        is_fixed,
                        self.vol_observation_date,
                        vol_base_date,
                        vol_clock,
                        self.gearing,
                        self.spread,
                        c,
                        true,
                        model,
                        &mut vol,
                    )?
                    .0
                }
            };
            let eff_rate = vanilla + floor_opt - cap_opt;
            let npv = eff_rate * (df * (self.accrual_fraction * self.notional));
            if ![vanilla, eff_rate, npv]
                .iter()
                .all(|v| v.all_lanes_finite())
            {
                return Err(DatedYoyCapFloorError::InvalidValue);
            }
            Ok(CappedFlooredYoyCouponValue {
                index_fixing: Some(fwd),
                vanilla_rate: Some(vanilla),
                effective_rate: Some(eff_rate),
                is_fixed,
                npv,
            })
        })
    }
}

pub struct DatedCappedFlooredYoyLegTerms<'a, T: Real = f64> {
    pub index: YoySwapIndex,
    pub notional: f64,
    pub yoy_tenor: Period,
    pub yoy_clock: DayCounter,
    pub yoy_payment: SwapPayment<'a>,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub gearing: T,
    pub spread: T,
    pub cap: Option<T>,
    pub floor: Option<T>,
}

#[derive(Clone, Debug)]
pub struct DatedCappedFlooredYoyLeg<T: Real = f64> {
    index: YoySwapIndex,
    interpolation: CpiInterpolation,
    coupons: Vec<CappedFlooredYoyCoupon<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCappedFlooredYoyLegValue<T: Real = f64> {
    pub npv: T,
    pub vanilla_npv: T,
    pub coupons: Vec<CappedFlooredYoyCouponValue<T>>,
}

impl<T: Real> DatedCappedFlooredYoyLeg<T> {
    pub fn new(
        index: YoySwapIndex,
        interpolation: CpiInterpolation,
        coupons: Vec<CappedFlooredYoyCoupon<T>>,
    ) -> Result<Self, DatedYoyCapFloorError> {
        if coupons.is_empty() {
            return Err(DatedYoyCapFloorError::InvalidTerms);
        }
        Ok(Self {
            index,
            interpolation,
            coupons,
        })
    }

    pub fn from_schedule(
        yoy: &Schedule,
        t: DatedCappedFlooredYoyLegTerms<'_, T>,
    ) -> Result<Self, DatedYoyCapFloorError> {
        let refs = yoy.floating_coupon_reference_periods(t.yoy_tenor, yoy.convention)?;
        let mut coupons = Vec::with_capacity(refs.len());
        for (w, (a, b)) in yoy.dates().windows(2).zip(refs) {
            let pay = t.yoy_payment.pay(w[1])?;
            let tau = t.yoy_clock.year_fraction(w[0], w[1], Some(a), Some(b));
            if pay <= w[0] || !tau.is_finite() || tau <= 0. {
                return Err(DatedYoyCapFloorError::InvalidTerms);
            }
            let obs = YoyObservation::resolve(w[1], t.observation_lag_months, t.interpolation)?;
            if obs.latest_month() > t.index.cpi_index().availability_month(pay)? {
                return Err(DatedYoyCapFloorError::InvalidTerms);
            }
            let vol_obs =
                yoy_vol_observation_date(w[1], t.observation_lag_months, t.interpolation)?;
            coupons.push(CappedFlooredYoyCoupon::new(
                pay, w[0], w[1], tau, obs, vol_obs, t.notional, t.gearing, t.spread, t.cap, t.floor,
            )?);
        }
        Self::new(t.index, t.interpolation, coupons)
    }

    pub fn index(&self) -> &YoySwapIndex {
        &self.index
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn coupons(&self) -> &[CappedFlooredYoyCoupon<T>] {
        &self.coupons
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: YoyVolModel<T>,
        vol_base_date: Date,
        vol_clock: &DayCounter,
        mut forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
        mut forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
        mut vol: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<DatedCappedFlooredYoyLegValue<T>, DatedYoyCapFloorError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedYoyCapFloorError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let mut npv = T::zero();
            let mut vanilla_npv = T::zero();
            let mut out = Vec::with_capacity(self.coupons.len());
            let has_cpi = forecast_cpi.is_some();
            for c in &self.coupons {
                let mut cpi_cb = |d| -> Result<T, DatedYoyCapFloorError> {
                    match &mut forecast_cpi {
                        Some(fc) => (**fc)(d),
                        None => Err(DatedYoyError::MissingCpiProjection(d).into()),
                    }
                };
                let v = c.price(
                    &self.index,
                    as_of,
                    history,
                    discount,
                    discount_clock,
                    dates,
                    model,
                    vol_base_date,
                    vol_clock,
                    &mut forecast_yoy,
                    if has_cpi { Some(&mut cpi_cb) } else { None },
                    &mut vol,
                )?;
                if let Some(van) = v.vanilla_rate {
                    let df = disc.at(c.payment_date)?;
                    vanilla_npv += van * (df * (c.accrual_fraction * c.notional));
                }
                npv += v.npv;
                if !npv.all_lanes_finite() || !vanilla_npv.all_lanes_finite() {
                    return Err(DatedYoyCapFloorError::InvalidValue);
                }
                out.push(v);
            }
            Ok(DatedCappedFlooredYoyLegValue {
                npv,
                vanilla_npv,
                coupons: out,
            })
        })
    }
}
