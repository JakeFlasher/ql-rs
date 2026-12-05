//! Forward-starting and spot-base zero-coupon CPI ratio caps and floors,
//! plus bilinear market-price surface interpolation (`InterpolatingCPICapFloorEngine`).
//!
//! Prices $\max(\pm [I(T_{\text{end}}) / I(T_{\text{start}}) - K_{\text{ratio}}], 0)$ across:
//! 1. Historical ($T_{\text{start}}$ and $T_{\text{end}}$ both published) -> deterministic payoff;
//! 2. Spot-base ($T_{\text{start}}$ published, $T_{\text{end}}$ future) -> spot-base CPI option law;
//! 3. Forward-starting ($T_{\text{start}}$ and $T_{\text{end}}$ both future) -> forward-ratio Black,
//!    displaced-Black, or Bachelier law under explicit forward vol or correlated term variances.

use crate::{
    CpiInterpolation, CpiMonthQuote, CpiObservation, CpiOptionBase, DatedCpiError, DatedCpiOption,
    DatedCpiOptionError, DatedCpiOptionTerms, DatedCpiOptionValue, MonthlyCpiHistory,
    MonthlyCpiIndex, MonthlyZeroError, cpi_month_offset, cpi_month_start, yoy_vol_base_date,
    yoy_vol_observation_date,
};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, TimeError};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

#[inline]
fn locate_cell(xs: &[f64], z: f64) -> usize {
    if xs.len() < 2 || z <= xs[0] {
        0
    } else if z >= xs[xs.len() - 1] {
        xs.len() - 2
    } else {
        xs.partition_point(|&v| v <= z)
            .saturating_sub(1)
            .min(xs.len() - 2)
    }
}

/// Volatility surface base date matching QuantLib `CPIVolatilitySurface::baseDate()`.
pub fn cpi_vol_base_date(
    reference_date: Date,
    lag_months: u32,
    interpolation: CpiInterpolation,
) -> Result<Date, DatedCpiError> {
    yoy_vol_base_date(reference_date, lag_months, interpolation)
}

/// Effective volatility observation date of a contractual CPI date matching
/// QuantLib `CPIVolatilitySurface::timeFromBase`.
pub fn cpi_vol_observation_date(
    contract_date: Date,
    lag_months: u32,
    interpolation: CpiInterpolation,
) -> Result<Date, DatedCpiError> {
    yoy_vol_observation_date(contract_date, lag_months, interpolation)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiForwardBase<T> {
    /// Observe $I(T_{\text{start}})$ at `start` with the contract's lag and interpolation.
    ObservedStart,
    /// Fixed contractual base CPI level $I_{\text{base}} > 0$.
    ExplicitBase(T),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiRatioStrike<T> {
    /// Annual inflation strike $K > -1$, mapped to $K_{\text{ratio}} = (1 + K)^\tau$.
    AnnualRate(T),
    /// Direct gross index-ratio strike $K_{\text{ratio}} > 0$.
    DirectRatio(T),
}

/// Volatility law for a gross CPI index ratio $R = I(T_{\text{end}}) / I(T_{\text{start}})$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiRatioVolModel<T: Real = f64> {
    /// Lognormal ratio $R$ (`OptionletModel::ShiftedLognormal { shift: 0 }`).
    Black,
    /// Displaced-lognormal ratio $R + \text{shift}$ (`shift >= 0`).
    ShiftedBlack { shift: T },
    /// Normal (Bachelier) ratio $R$.
    Bachelier,
}

impl<T: Real> CpiRatioVolModel<T> {
    pub fn to_optionlet_model(self) -> OptionletModel<T> {
        match self {
            Self::Black => OptionletModel::ShiftedLognormal { shift: T::zero() },
            Self::ShiftedBlack { shift } => OptionletModel::ShiftedLognormal { shift },
            Self::Bachelier => OptionletModel::Normal,
        }
    }

    /// Undiscounted unit-notional price given annualized `vol` over `expiry`.
    pub fn unit_price(
        self,
        forward_ratio: T,
        ratio_strike: T,
        expiry: f64,
        vol: T,
        is_cap: bool,
    ) -> Result<T, OptionletError> {
        TapeScope::rollback_on_err(|| {
            self.to_optionlet_model()
                .unit_price(forward_ratio, ratio_strike, expiry, vol, is_cap)
        })
    }

    pub(crate) fn unit_price_with_std_dev(
        self,
        forward_ratio: T,
        ratio_strike: T,
        diff: T,
        total_std_dev: T,
        is_cap: bool,
    ) -> Result<T, OptionletError> {
        if !total_std_dev.all_lanes_finite() || total_std_dev.val() < 0. {
            return Err(OptionletError::InvalidInput);
        }
        if total_std_dev.val() == 0. && !total_std_dev.has_nonzero_derivative_lanes() {
            // Still validate displaced domain coordinates before returning intrinsic.
            let _ = self.to_optionlet_model().unit_price(
                forward_ratio,
                ratio_strike,
                0.,
                T::zero(),
                is_cap,
            )?;
            let intrinsic = (if is_cap { diff } else { -diff }).max_val(T::zero());
            return (intrinsic.all_lanes_finite() && intrinsic.val() >= 0.)
                .then_some(intrinsic)
                .ok_or(OptionletError::Numerical);
        }
        self.to_optionlet_model()
            .unit_price(forward_ratio, ratio_strike, 1., total_std_dev, is_cap)
    }
}

impl CpiRatioVolModel<f64> {
    pub fn implied_vol(
        self,
        forward_ratio: f64,
        ratio_strike: f64,
        expiry: f64,
        undiscounted_price: f64,
        is_cap: bool,
    ) -> Result<f64, OptionletError> {
        self.to_optionlet_model().implied_vol(
            forward_ratio,
            ratio_strike,
            expiry,
            undiscounted_price,
            is_cap,
        )
    }
}

/// Inter-maturity CPI correlation rule mapping spot-base term volatilities
/// $(\sigma(T_1), \sigma(T_2))$ into forward-ratio variance $V_{\text{fwd}}(T_1, T_2)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ForwardCpiCorrelation<T: Real = f64> {
    /// Independent increments: $\text{Cov}(X_{T_1}, X_{T_2}) = V(T_1)$
    /// ($\rho = \sqrt{V_1/V_2}$, equal to $\sqrt{T_1/T_2}$ for flat term vol),
    /// yielding $V_{\text{fwd}} = \sigma^2(T_2) T_2 - \sigma^2(T_1) T_1$ when $V_2 \ge V_1$.
    IndependentIncrements,
    /// Explicit correlation $\rho \in [-1, 1]$:
    /// $V_{\text{fwd}} = \sigma^2(T_2) T_2 - 2\rho\sigma(T_1)\sigma(T_2)\sqrt{T_1 T_2} + \sigma^2(T_1) T_1$.
    /// If `jensen_convexity` is `true`, lognormal/displaced forward ratios also include
    /// the ratio convexity factor $\exp(V_1 - \rho\sqrt{V_1 V_2})$.
    Correlated { rho: T, jensen_convexity: bool },
}

/// Strike coordinates supplied to a CPI term-volatility callback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardCpiStrikeQuery<T> {
    pub annual_strike: T,
    pub ratio_strike: T,
}

/// Volatility specification for pricing [`DatedForwardCpiCapFloor`].
pub enum ForwardCpiVolSource<'a, T: Real = f64> {
    /// Annualized forward-ratio volatility over the remaining option horizon.
    ExplicitForwardVol(T),
    /// Direct total forward-ratio variance $V_{\text{fwd}} \ge 0$.
    ExplicitTotalVariance(T),
    /// Spot-base CPI term-volatility surface $\sigma(T, K)$ anchored at `vol_base_date`.
    TermVol {
        vol_base_date: Date,
        vol_clock: &'a DayCounter,
        correlation: ForwardCpiCorrelation<T>,
        term_vol: &'a dyn Fn(Date, ForwardCpiStrikeQuery<T>) -> Result<T, OptionletError>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardCpiLifecycleRegime {
    /// Both $T_{\text{start}}$ and $T_{\text{end}}$ are historically published as of `as_of`.
    Historical,
    /// $T_{\text{start}}$ is known (published or explicit), while $T_{\text{end}}$ is future.
    SpotBase,
    /// Both $T_{\text{start}}$ and $T_{\text{end}}$ have unresolved future observations.
    ForwardStarting,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardCpiProjection<T> {
    pub start_cpi: T,
    pub end_cpi: T,
    pub forward_ratio: T,
    pub gross_strike: T,
    pub total_variance: T,
    pub option_rate: T,
    pub cash: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedForwardCpiCapFloorValue<T> {
    pub regime: ForwardCpiLifecycleRegime,
    pub projection: Option<ForwardCpiProjection<T>>,
    pub npv: T,
}

#[derive(Clone, Debug)]
pub struct DatedForwardCpiCapFloorTerms<T> {
    pub start: Date,
    pub maturity: Date,
    pub payment: Date,
    pub accrual_clock: DayCounter,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub base: CpiForwardBase<T>,
    pub strike: CpiRatioStrike<T>,
    pub notional: T,
    pub is_cap: bool,
}

#[derive(Debug, Error)]
pub enum ForwardCpiCapFloorError {
    #[error("invalid forward CPI cap/floor dates, strike, base, or notional")]
    InvalidTerms,
    #[error("invalid valuation, settlement, or volatility base dates")]
    InvalidDates,
    #[error("forward CPI ratio variance is negative (calendar arbitrage)")]
    NegativeForwardVariance,
    #[error("spot-base CPI month-quote law requires a known historical or explicit base")]
    SpotLawRequiresKnownBase,
    #[error("trade observation lag is shorter than the CPI price surface lag")]
    LagShorterThanSurface,
    #[error("invalid CPI cap/floor term-price surface grid or monotonicity")]
    InvalidSurface,
    #[error("unrepresentable forward CPI cap/floor valuation")]
    InvalidValue,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    SpotOption(#[from] DatedCpiOptionError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

pub(crate) fn observation_is_fixed(
    obs: CpiObservation,
    index: &MonthlyCpiIndex,
    as_of: Date,
    history: &MonthlyCpiHistory,
) -> Result<bool, DatedCpiError> {
    let first_ok = index
        .historical_level(obs.first_month(), as_of, history)?
        .is_some();
    let second_ok = match obs.second_month() {
        None => true,
        Some((m2, _)) => index.historical_level(m2, as_of, history)?.is_some(),
    };
    Ok(first_ok && second_ok)
}

/// Compute forward-ratio total standard deviation, total variance, and optional
/// lognormal Jensen convexity factor from spot-base term volatilities.
pub(crate) fn compute_term_forward_std_dev<T: Real>(
    sigma_start: T,
    t_start: f64,
    sigma_end: T,
    t_end: f64,
    correlation: ForwardCpiCorrelation<T>,
    model: CpiRatioVolModel<T>,
) -> Result<(T, T, Option<T>), ForwardCpiCapFloorError> {
    use ForwardCpiCapFloorError as E;
    if !t_start.is_finite()
        || !t_end.is_finite()
        || t_start < 0.
        || t_end < t_start
        || !sigma_start.all_lanes_finite()
        || sigma_start.val() < 0.
        || !sigma_end.all_lanes_finite()
        || sigma_end.val() < 0.
    {
        return Err(E::InvalidDates);
    }
    if t_end == 0. {
        return Ok((T::zero(), T::zero(), None));
    }
    if t_start == 0. {
        let std_dev = sigma_end * t_end.sqrt();
        let var = std_dev * std_dev;
        return Ok((std_dev, var, None));
    }
    let a = sigma_start * t_start.sqrt();
    let b = sigma_end * t_end.sqrt();
    let v1 = a * a;
    let v2 = b * b;
    match correlation {
        ForwardCpiCorrelation::IndependentIncrements => {
            let tol = 64. * f64::EPSILON * (1. + v1.val().max(v2.val()));
            if v2.val() + tol < v1.val() {
                return Err(E::NegativeForwardVariance);
            }
            let diff = v2 - v1;
            if diff.val() <= 0. {
                if !diff.has_nonzero_derivative_lanes() {
                    return Ok((T::zero(), T::zero(), None));
                }
                return Err(E::NegativeForwardVariance);
            }
            let std_dev = diff.sqrt();
            if !std_dev.all_lanes_finite() {
                return Err(E::InvalidValue);
            }
            Ok((std_dev, diff, None))
        }
        ForwardCpiCorrelation::Correlated {
            rho,
            jensen_convexity,
        } => {
            if !rho.all_lanes_finite() || rho.val().abs() > 1. {
                return Err(E::InvalidTerms);
            }
            let diff_ab = b - a;
            // (b - a)^2 + 2(1 - rho)ab == b^2 - 2*rho*a*b + a^2 without cancellation near rho = 1.
            let var = diff_ab * diff_ab + (T::one() - rho) * a * b * 2.;
            let std_dev = if var.val() <= 0. {
                if !var.has_nonzero_derivative_lanes() {
                    T::zero()
                } else {
                    return Err(E::InvalidValue);
                }
            } else {
                var.sqrt()
            };
            let jensen = if jensen_convexity && !matches!(model, CpiRatioVolModel::Bachelier) {
                Some((v1 - rho * a * b).exp())
            } else {
                None
            };
            if !std_dev.all_lanes_finite() || !var.all_lanes_finite() {
                return Err(E::InvalidValue);
            }
            Ok((std_dev, var, jensen))
        }
    }
}

#[derive(Clone, Debug)]
pub struct DatedForwardCpiCapFloor<T> {
    index: MonthlyCpiIndex,
    start_date: Date,
    maturity_date: Date,
    start_obs: Option<CpiObservation>,
    end_obs: CpiObservation,
    vol_start_date: Option<Date>,
    vol_end_date: Date,
    payment: Date,
    years: f64,
    lag_months: u32,
    interpolation: CpiInterpolation,
    accrual_clock: DayCounter,
    base: CpiForwardBase<T>,
    strike: CpiRatioStrike<T>,
    notional: T,
    is_cap: bool,
}

impl<T: Real> DatedForwardCpiCapFloor<T> {
    pub fn new(
        index: MonthlyCpiIndex,
        terms: DatedForwardCpiCapFloorTerms<T>,
    ) -> Result<Self, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let t = terms;
            if t.start >= t.maturity
                || t.payment <= t.start
                || !t.notional.all_lanes_finite()
                || t.notional.val() <= 0.
            {
                return Err(ForwardCpiCapFloorError::InvalidTerms);
            }
            match t.base {
                CpiForwardBase::ObservedStart => {}
                CpiForwardBase::ExplicitBase(b) => {
                    if !b.all_lanes_finite() || b.val() <= 0. {
                        return Err(ForwardCpiCapFloorError::InvalidTerms);
                    }
                }
            }
            match t.strike {
                CpiRatioStrike::AnnualRate(k) => {
                    if !k.all_lanes_finite() || k.val() <= -1. {
                        return Err(ForwardCpiCapFloorError::InvalidTerms);
                    }
                }
                CpiRatioStrike::DirectRatio(k) => {
                    if !k.all_lanes_finite() || k.val() <= 0. {
                        return Err(ForwardCpiCapFloorError::InvalidTerms);
                    }
                }
            }
            let years = t
                .accrual_clock
                .year_fraction(t.start, t.maturity, None, None);
            if !years.is_finite() || years <= 0. {
                return Err(ForwardCpiCapFloorError::InvalidTerms);
            }
            let avail_pay = index.availability_month(t.payment)?;
            let end_obs = CpiObservation::resolve(t.maturity, t.lag_months, t.interpolation)?;
            if end_obs.latest_month() > avail_pay {
                return Err(ForwardCpiCapFloorError::InvalidTerms);
            }
            let vol_end_date = cpi_vol_observation_date(t.maturity, t.lag_months, t.interpolation)?;
            let (start_obs, vol_start_date) = match t.base {
                CpiForwardBase::ExplicitBase(_) => (None, None),
                CpiForwardBase::ObservedStart => {
                    let s_obs = CpiObservation::resolve(t.start, t.lag_months, t.interpolation)?;
                    if s_obs.latest_month() > avail_pay
                        || s_obs.first_month() > end_obs.first_month()
                        || s_obs.latest_month() > end_obs.latest_month()
                    {
                        return Err(ForwardCpiCapFloorError::InvalidTerms);
                    }
                    let v_start = cpi_vol_observation_date(t.start, t.lag_months, t.interpolation)?;
                    (Some(s_obs), Some(v_start))
                }
            };
            Ok(Self {
                index,
                start_date: t.start,
                maturity_date: t.maturity,
                start_obs,
                end_obs,
                vol_start_date,
                vol_end_date,
                payment: t.payment,
                years,
                lag_months: t.lag_months,
                interpolation: t.interpolation,
                accrual_clock: t.accrual_clock,
                base: t.base,
                strike: t.strike,
                notional: t.notional,
                is_cap: t.is_cap,
            })
        })
    }

    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn start(&self) -> Date {
        self.start_date
    }
    pub fn maturity(&self) -> Date {
        self.maturity_date
    }
    pub fn payment(&self) -> Date {
        self.payment
    }
    pub fn years(&self) -> f64 {
        self.years
    }
    pub fn lag_months(&self) -> u32 {
        self.lag_months
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn accrual_clock(&self) -> &DayCounter {
        &self.accrual_clock
    }
    pub fn start_observation(&self) -> Option<CpiObservation> {
        self.start_obs
    }
    pub fn end_observation(&self) -> CpiObservation {
        self.end_obs
    }
    pub fn vol_start_date(&self) -> Option<Date> {
        self.vol_start_date
    }
    pub fn vol_end_date(&self) -> Date {
        self.vol_end_date
    }
    pub fn base(&self) -> CpiForwardBase<T> {
        self.base
    }
    pub fn strike(&self) -> CpiRatioStrike<T> {
        self.strike
    }
    pub fn notional(&self) -> T {
        self.notional
    }
    pub fn is_cap(&self) -> bool {
        self.is_cap
    }

    pub fn gross_strike(&self) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let k = match self.strike {
                CpiRatioStrike::AnnualRate(r) => (r.ln_1p() * self.years).exp(),
                CpiRatioStrike::DirectRatio(g) => g,
            };
            (k.all_lanes_finite() && k.val() > 0.)
                .then_some(k)
                .ok_or(ForwardCpiCapFloorError::InvalidTerms)
        })
    }

    pub fn equivalent_annual_strike(&self) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let r = match self.strike {
                CpiRatioStrike::AnnualRate(r) => r,
                CpiRatioStrike::DirectRatio(g) => (g.ln() / self.years).exp_m1(),
            };
            (r.all_lanes_finite() && r.val() > -1.)
                .then_some(r)
                .ok_or(ForwardCpiCapFloorError::InvalidTerms)
        })
    }

    fn strike_coordinates(&self) -> Result<(T, T, T), ForwardCpiCapFloorError> {
        match self.strike {
            CpiRatioStrike::AnnualRate(r) => {
                let log_k = r.ln_1p() * self.years;
                let gross = log_k.exp();
                let net = log_k.exp_m1();
                if !gross.all_lanes_finite() || gross.val() <= 0. || !net.all_lanes_finite() {
                    return Err(ForwardCpiCapFloorError::InvalidTerms);
                }
                Ok((r, gross, net))
            }
            CpiRatioStrike::DirectRatio(gross) => {
                let ann = (gross.ln() / self.years).exp_m1();
                let net = gross - T::one();
                if !gross.all_lanes_finite() || gross.val() <= 0. || !ann.all_lanes_finite() {
                    return Err(ForwardCpiCapFloorError::InvalidTerms);
                }
                Ok((ann, gross, net))
            }
        }
    }

    pub fn regime(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<ForwardCpiLifecycleRegime, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let start_fixed = match self.start_obs {
                None => true,
                Some(obs) => observation_is_fixed(obs, &self.index, as_of, history)?,
            };
            let end_fixed = observation_is_fixed(self.end_obs, &self.index, as_of, history)?;
            Ok(if start_fixed && end_fixed {
                ForwardCpiLifecycleRegime::Historical
            } else if start_fixed {
                ForwardCpiLifecycleRegime::SpotBase
            } else {
                ForwardCpiLifecycleRegime::ForwardStarting
            })
        })
    }

    /// Convert to an exact spot-base [`DatedCpiOption`] once $T_{\text{start}}$ is known.
    pub fn to_spot_cpi_option(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<DatedCpiOption<T>, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let base_val = match (self.base, self.start_obs) {
                (CpiForwardBase::ExplicitBase(b), _) => b,
                (CpiForwardBase::ObservedStart, Some(obs)) => {
                    if !observation_is_fixed(obs, &self.index, as_of, history)? {
                        return Err(ForwardCpiCapFloorError::SpotLawRequiresKnownBase);
                    }
                    obs.level(&self.index, as_of, history, |_| {
                        Err(ForwardCpiCapFloorError::SpotLawRequiresKnownBase)
                    })?
                }
                _ => unreachable!(),
            };
            let (annual_strike, _, _) = self.strike_coordinates()?;
            Ok(DatedCpiOption::new(
                self.index.clone(),
                DatedCpiOptionTerms {
                    start: self.start_date,
                    maturity: self.maturity_date,
                    payment: self.payment,
                    accrual_clock: self.accrual_clock.clone(),
                    lag_months: self.lag_months,
                    interpolation: self.interpolation,
                    base: CpiOptionBase::Explicit(base_val),
                    annual_strike,
                    notional: self.notional,
                    is_cap: self.is_cap,
                },
            )?)
        })
    }

    /// Price in the `SpotBase` or `Historical` lifecycle regime via the exact two-month
    /// [`DatedCpiOption`] law.
    #[allow(clippy::too_many_arguments)]
    pub fn price_spot_month_quotes<D: YieldTermStructure<T> + ?Sized>(
        &self,
        history: &MonthlyCpiHistory,
        as_of: Date,
        dates: SwapValuationDates,
        discount: &D,
        discount_clock: &DayCounter,
        correlation: T,
        quote: impl FnMut(Date) -> Result<CpiMonthQuote<T>, DatedCpiOptionError>,
    ) -> Result<DatedCpiOptionValue<T>, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let spot = self.to_spot_cpi_option(as_of, history)?;
            Ok(spot.price(
                history,
                as_of,
                dates,
                discount,
                discount_clock,
                correlation,
                quote,
            )?)
        })
    }

    /// Price across all three lifecycle regimes (`Historical`, `SpotBase`, `ForwardStarting`).
    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        dates: SwapValuationDates,
        discount: &D,
        discount_clock: &DayCounter,
        model: CpiRatioVolModel<T>,
        vol_source: ForwardCpiVolSource<'_, T>,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, ForwardCpiCapFloorError>,
    ) -> Result<DatedForwardCpiCapFloorValue<T>, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            use ForwardCpiCapFloorError as E;
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(E::InvalidDates);
            }
            let regime = self.regime(as_of, history)?;
            if !dates.entitled(self.payment) {
                return Ok(DatedForwardCpiCapFloorValue {
                    regime,
                    projection: None,
                    npv: T::zero(),
                });
            }

            let (annual_strike, gross_strike, net_strike) = self.strike_coordinates()?;
            let df =
                CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(self.payment)?;

            let start_cpi = match (self.base, self.start_obs) {
                (CpiForwardBase::ExplicitBase(b), _) => b,
                (CpiForwardBase::ObservedStart, Some(obs)) => match regime {
                    ForwardCpiLifecycleRegime::Historical | ForwardCpiLifecycleRegime::SpotBase => {
                        obs.level(&self.index, as_of, history, |_| Err(E::InvalidTerms))?
                    }
                    ForwardCpiLifecycleRegime::ForwardStarting => {
                        obs.level(&self.index, as_of, history, &mut forecast_cpi)?
                    }
                },
                _ => unreachable!(),
            };

            let end_cpi = match regime {
                ForwardCpiLifecycleRegime::Historical => {
                    self.end_obs
                        .level(&self.index, as_of, history, |_| Err(E::InvalidTerms))?
                }
                ForwardCpiLifecycleRegime::SpotBase
                | ForwardCpiLifecycleRegime::ForwardStarting => {
                    self.end_obs
                        .level(&self.index, as_of, history, &mut forecast_cpi)?
                }
            };

            let raw_ratio = end_cpi / start_cpi;
            let near_unit = (end_cpi.val() - start_cpi.val()).abs() <= 0.5 * start_cpi.val()
                && net_strike.val().abs() <= 0.5;
            let exact_diff = |r: T, jensen_applied: bool| {
                if near_unit && !jensen_applied {
                    (end_cpi - start_cpi) / start_cpi - net_strike
                } else {
                    r - gross_strike
                }
            };

            let (forward_ratio, total_var, option_rate) = match regime {
                ForwardCpiLifecycleRegime::Historical => {
                    let diff = exact_diff(raw_ratio, false);
                    let opt = (if self.is_cap { diff } else { -diff }).max_val(T::zero());
                    (raw_ratio, T::zero(), opt)
                }
                ForwardCpiLifecycleRegime::SpotBase
                | ForwardCpiLifecycleRegime::ForwardStarting => {
                    if self.start_obs.is_some() && self.start_obs == Some(self.end_obs) {
                        let diff = -net_strike;
                        let opt = (if self.is_cap { diff } else { -diff }).max_val(T::zero());
                        (T::one(), T::zero(), opt)
                    } else {
                        let query = ForwardCpiStrikeQuery {
                            annual_strike,
                            ratio_strike: gross_strike,
                        };
                        let (std_dev, var, jensen) = match vol_source {
                            ForwardCpiVolSource::ExplicitForwardVol(sigma) => {
                                if !sigma.all_lanes_finite() || sigma.val() < 0. {
                                    return Err(E::InvalidTerms);
                                }
                                let tau = match regime {
                                    ForwardCpiLifecycleRegime::ForwardStarting => self.years,
                                    ForwardCpiLifecycleRegime::SpotBase => discount_clock
                                        .year_fraction(as_of, self.maturity_date, None, None)
                                        .max(0.),
                                    ForwardCpiLifecycleRegime::Historical => 0.,
                                };
                                if !tau.is_finite() {
                                    return Err(E::InvalidDates);
                                }
                                let s = sigma * tau.sqrt();
                                (s, s * s, None)
                            }
                            ForwardCpiVolSource::ExplicitTotalVariance(v) => {
                                if !v.all_lanes_finite() || v.val() < 0. {
                                    return Err(E::InvalidTerms);
                                }
                                let s = if v.val() == 0. && !v.has_nonzero_derivative_lanes() {
                                    T::zero()
                                } else if v.val() == 0. {
                                    return Err(E::InvalidValue);
                                } else {
                                    v.sqrt()
                                };
                                (s, v, None)
                            }
                            ForwardCpiVolSource::TermVol {
                                vol_base_date,
                                vol_clock,
                                correlation,
                                term_vol,
                            } => {
                                let t_end = vol_clock
                                    .year_fraction(vol_base_date, self.vol_end_date, None, None)
                                    .max(0.);
                                let t_start = match (regime, self.vol_start_date) {
                                    (ForwardCpiLifecycleRegime::ForwardStarting, Some(vs)) => {
                                        vol_clock
                                            .year_fraction(vol_base_date, vs, None, None)
                                            .max(0.)
                                    }
                                    _ => 0.,
                                };
                                let s_start = if t_start > 0. {
                                    term_vol(self.vol_start_date.unwrap(), query)?
                                } else {
                                    T::zero()
                                };
                                let s_end = if t_end > 0. {
                                    term_vol(self.vol_end_date, query)?
                                } else {
                                    T::zero()
                                };
                                compute_term_forward_std_dev(
                                    s_start,
                                    t_start,
                                    s_end,
                                    t_end,
                                    correlation,
                                    model,
                                )?
                            }
                        };
                        let (fwd, jensen_applied) = match (jensen, model) {
                            (Some(jf), CpiRatioVolModel::Black) => (raw_ratio * jf, true),
                            (Some(jf), CpiRatioVolModel::ShiftedBlack { shift }) => {
                                ((raw_ratio + shift) * jf - shift, true)
                            }
                            _ => (raw_ratio, false),
                        };
                        let diff = exact_diff(fwd, jensen_applied);
                        let opt = model.unit_price_with_std_dev(
                            fwd,
                            gross_strike,
                            diff,
                            std_dev,
                            self.is_cap,
                        )?;
                        (fwd, var, opt)
                    }
                }
            };

            let cash = self.notional * option_rate;
            let npv = df * cash;
            if ![
                start_cpi,
                end_cpi,
                forward_ratio,
                gross_strike,
                total_var,
                option_rate,
                cash,
                npv,
            ]
            .iter()
            .all(|x| x.all_lanes_finite())
            {
                return Err(E::InvalidValue);
            }
            Ok(DatedForwardCpiCapFloorValue {
                regime,
                projection: Some(ForwardCpiProjection {
                    start_cpi,
                    end_cpi,
                    forward_ratio,
                    gross_strike,
                    total_variance: total_var,
                    option_rate,
                    cash,
                }),
                npv,
            })
        })
    }
}

/// Basis conventions for [`InterpolatingCpiCapFloorPriceSurface`], matching QuantLib
/// `InterpolatedCPICapFloorTermPriceSurface<Bilinear>`.
#[derive(Clone, Debug)]
pub struct InterpolatingCpiCapFloorPriceBasis {
    pub nominal: f64,
    pub observation_lag_months: u32,
    pub calendar: BitsetCalendar,
    pub convention: BusinessDayConvention,
    pub clock: DayCounter,
    pub index: MonthlyCpiIndex,
    pub interpolation: CpiInterpolation,
}

fn period_years(p: Period) -> Result<f64, ForwardCpiCapFloorError> {
    match p {
        Period::Years(y) if y > 0 => Ok(f64::from(y)),
        Period::Months(m) if m > 0 => Ok(f64::from(m) / 12.),
        _ => Err(ForwardCpiCapFloorError::InvalidSurface),
    }
}

fn eval_bilinear_grid<T: Real>(xs: &[f64], ys: &[f64], grid: &[Vec<T>], x: f64, y: T) -> T {
    let j = locate_cell(xs, x);
    let i = locate_cell(ys, y.val());
    let tx = (x - xs[j]) / (xs[j + 1] - xs[j]);
    let ty = (y - T::from_f64(ys[i])) / (ys[i + 1] - ys[i]);
    let z00 = grid[i][j];
    let z01 = grid[i][j + 1];
    let z10 = grid[i + 1][j];
    let z11 = grid[i + 1][j + 1];
    let r0 = z00 + (z01 - z00) * tx;
    let r1 = z10 + (z11 - z10) * tx;
    r0 + (r1 - r0) * ty
}

/// Bilinear `(maturity, strike)` CPI cap/floor term-price surface with ZCIIS parity extension,
/// matching QuantLib `InterpolatedCPICapFloorTermPriceSurface<Bilinear>`.
#[derive(Clone, Debug)]
pub struct InterpolatingCpiCapFloorPriceSurface<T: Real = f64> {
    basis: InterpolatingCpiCapFloorPriceBasis,
    reference_date: Date,
    base_rate: T,
    start_cpi: T,
    strikes: Vec<f64>,
    cap_strikes: Vec<f64>,
    floor_strikes: Vec<f64>,
    maturities: Vec<Period>,
    maturity_dates: Vec<Date>,
    maturity_times: Vec<f64>,
    cap_grid: Vec<Vec<T>>,
    floor_grid: Vec<Vec<T>>,
}

impl<T: Real> InterpolatingCpiCapFloorPriceSurface<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn from_cap_floor_grids<D: YieldTermStructure<T> + ?Sized>(
        basis: InterpolatingCpiCapFloorPriceBasis,
        reference_date: Date,
        base_rate: T,
        history: &MonthlyCpiHistory,
        discount: &D,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, ForwardCpiCapFloorError>,
        cap_strikes: &[f64],
        floor_strikes: &[f64],
        maturities: &[Period],
        cap_prices: &[Vec<T>],
        floor_prices: &[Vec<T>],
    ) -> Result<Self, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            use ForwardCpiCapFloorError as E;
            if !basis.nominal.is_finite()
                || basis.nominal <= 0.
                || discount.reference_date() != reference_date
                || !base_rate.all_lanes_finite()
                || base_rate.val() <= -1.
                || floor_strikes.len() < 2
                || cap_strikes.len() < 2
                || maturities.len() < 2
                || floor_prices.len() != floor_strikes.len()
                || cap_prices.len() != cap_strikes.len()
                || floor_prices.iter().any(|r| r.len() != maturities.len())
                || cap_prices.iter().any(|r| r.len() != maturities.len())
                || floor_strikes
                    .iter()
                    .chain(cap_strikes)
                    .any(|&k| !k.is_finite() || k <= -1.)
                || floor_strikes.windows(2).any(|w| w[1] <= w[0])
                || cap_strikes.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(E::InvalidSurface);
            }

            let m = maturities.len();
            let mut maturity_dates = Vec::with_capacity(m);
            let mut maturity_times = Vec::with_capacity(m);
            let mut tenor_lengths = Vec::with_capacity(m);
            for j in 0..m {
                let len = period_years(maturities[j])?;
                if j > 0 && len <= tenor_lengths[j - 1] {
                    return Err(E::InvalidSurface);
                }
                let d_opt = basis.calendar.try_adjust(
                    reference_date.add_period(maturities[j], false),
                    basis.convention,
                )?;
                let t_opt = basis.clock.year_fraction(reference_date, d_opt, None, None);
                if !t_opt.is_finite() || t_opt <= 0. || (j > 0 && t_opt <= maturity_times[j - 1]) {
                    return Err(E::InvalidSurface);
                }
                for i in 0..floor_strikes.len() {
                    let fp = floor_prices[i][j];
                    if !fp.all_lanes_finite()
                        || fp.val() <= 0.
                        || (i > 0 && fp.val() < floor_prices[i - 1][j].val())
                    {
                        return Err(E::InvalidSurface);
                    }
                }
                for i in 0..cap_strikes.len() {
                    let cp = cap_prices[i][j];
                    if !cp.all_lanes_finite()
                        || cp.val() <= 0.
                        || (i > 0 && cp.val() > cap_prices[i - 1][j].val())
                    {
                        return Err(E::InvalidSurface);
                    }
                }
                tenor_lengths.push(len);
                maturity_dates.push(d_opt);
                maturity_times.push(t_opt);
            }

            // Build sorted strike union matching QuantLib's 1e-7 dedup threshold.
            let mut strikes = floor_strikes.to_vec();
            for &ck in cap_strikes {
                if strikes.iter().all(|&fk| (ck - fk).abs() > 1e-7) {
                    strikes.push(ck);
                }
            }
            strikes.sort_by(f64::total_cmp);
            if strikes.len() < 3 || strikes.windows(2).any(|w| w[1] <= w[0]) {
                return Err(E::InvalidSurface);
            }

            let start_obs = CpiObservation::resolve(
                reference_date,
                basis.observation_lag_months,
                basis.interpolation,
            )?;
            let start_cpi =
                start_obs.level(&basis.index, reference_date, history, &mut forecast_cpi)?;
            let disc = CashflowDiscount::new(discount, &basis.clock, reference_date)?;
            let back = -i32::try_from(basis.observation_lag_months)
                .map_err(|_| DatedCpiError::InvalidConvention)?;

            let ns = strikes.len();
            let mut cap_grid = vec![vec![T::zero(); m]; ns];
            let mut floor_grid = vec![vec![T::zero(); m]; ns];

            for j in 0..m {
                let d_opt = maturity_dates[j];
                let df = disc.at(d_opt)?;
                let end_obs = CpiObservation::resolve(
                    d_opt,
                    basis.observation_lag_months,
                    basis.interpolation,
                )?;
                let f1 = end_obs.level(&basis.index, reference_date, history, &mut forecast_cpi)?;
                let t_inf = match basis.interpolation {
                    CpiInterpolation::Flat => basis.clock.year_fraction(
                        cpi_month_offset(reference_date, back)?,
                        cpi_month_offset(d_opt, back)?,
                        None,
                        None,
                    ),
                    CpiInterpolation::Linear => basis.clock.year_fraction(
                        reference_date.add_months(back, false),
                        d_opt.add_months(back, false),
                        None,
                        None,
                    ),
                };
                let atm_quote = if t_inf > 0. {
                    ((f1 / start_cpi).ln() / t_inf).exp_m1()
                } else {
                    base_rate
                };
                let len = tenor_lengths[j];
                let atm = (T::one() + atm_quote).powf(len);
                let s_pv = atm * df * basis.nominal;

                for (i, &k_quote) in strikes.iter().enumerate() {
                    let k_gross = (1. + k_quote).powf(len);
                    let k_pv = df * (k_gross * basis.nominal);
                    let ind_f = floor_strikes
                        .iter()
                        .position(|&fk| (fk - k_quote).abs() <= 1e-7);
                    let ind_c = cap_strikes
                        .iter()
                        .position(|&ck| (ck - k_quote).abs() <= 1e-7);
                    match (ind_f, ind_c) {
                        (Some(fi), Some(ci)) => {
                            floor_grid[i][j] = floor_prices[fi][j];
                            cap_grid[i][j] = cap_prices[ci][j];
                        }
                        (Some(fi), None) => {
                            let fp = floor_prices[fi][j];
                            floor_grid[i][j] = fp;
                            cap_grid[i][j] = fp + s_pv - k_pv;
                        }
                        (None, Some(ci)) => {
                            let cp = cap_prices[ci][j];
                            cap_grid[i][j] = cp;
                            floor_grid[i][j] = cp + k_pv - s_pv;
                        }
                        (None, None) => return Err(E::InvalidSurface),
                    }
                    if !cap_grid[i][j].all_lanes_finite() || !floor_grid[i][j].all_lanes_finite() {
                        return Err(E::InvalidValue);
                    }
                }
            }

            Ok(Self {
                basis,
                reference_date,
                base_rate,
                start_cpi,
                strikes,
                cap_strikes: cap_strikes.to_vec(),
                floor_strikes: floor_strikes.to_vec(),
                maturities: maturities.to_vec(),
                maturity_dates,
                maturity_times,
                cap_grid,
                floor_grid,
            })
        })
    }

    pub fn basis(&self) -> &InterpolatingCpiCapFloorPriceBasis {
        &self.basis
    }
    pub fn reference_date(&self) -> Date {
        self.reference_date
    }
    pub fn nominal(&self) -> f64 {
        self.basis.nominal
    }
    pub fn observation_lag_months(&self) -> u32 {
        self.basis.observation_lag_months
    }
    pub fn start_cpi(&self) -> T {
        self.start_cpi
    }
    pub fn strikes(&self) -> &[f64] {
        &self.strikes
    }
    pub fn cap_strikes(&self) -> &[f64] {
        &self.cap_strikes
    }
    pub fn floor_strikes(&self) -> &[f64] {
        &self.floor_strikes
    }
    pub fn maturities(&self) -> &[Period] {
        &self.maturities
    }
    pub fn maturity_dates(&self) -> &[Date] {
        &self.maturity_dates
    }

    pub fn option_date_from_tenor(&self, tenor: Period) -> Result<Date, ForwardCpiCapFloorError> {
        Ok(self.basis.calendar.try_adjust(
            self.reference_date.add_period(tenor, false),
            self.basis.convention,
        )?)
    }

    pub fn atm_rate(
        &self,
        maturity: Date,
        history: &MonthlyCpiHistory,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, ForwardCpiCapFloorError>,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let end_obs = CpiObservation::resolve(
                maturity,
                self.basis.observation_lag_months,
                self.basis.interpolation,
            )?;
            let f1 = end_obs.level(
                &self.basis.index,
                self.reference_date,
                history,
                &mut forecast_cpi,
            )?;
            let back = -i32::try_from(self.basis.observation_lag_months)
                .map_err(|_| DatedCpiError::InvalidConvention)?;
            let t_inf = match self.basis.interpolation {
                CpiInterpolation::Flat => self.basis.clock.year_fraction(
                    cpi_month_offset(self.reference_date, back)?,
                    cpi_month_offset(maturity, back)?,
                    None,
                    None,
                ),
                CpiInterpolation::Linear => self.basis.clock.year_fraction(
                    self.reference_date.add_months(back, false),
                    maturity.add_months(back, false),
                    None,
                    None,
                ),
            };
            let r = if t_inf > 0. {
                ((f1 / self.start_cpi).ln() / t_inf).exp_m1()
            } else {
                self.base_rate
            };
            r.all_lanes_finite()
                .then_some(r)
                .ok_or(ForwardCpiCapFloorError::InvalidValue)
        })
    }

    pub fn cap_price(
        &self,
        maturity: Date,
        annual_strike: T,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            if !annual_strike.all_lanes_finite() {
                return Err(ForwardCpiCapFloorError::InvalidTerms);
            }
            let t = self
                .basis
                .clock
                .year_fraction(self.reference_date, maturity, None, None);
            if !t.is_finite() {
                return Err(ForwardCpiCapFloorError::InvalidDates);
            }
            let v = eval_bilinear_grid(
                &self.maturity_times,
                &self.strikes,
                &self.cap_grid,
                t,
                annual_strike,
            );
            v.all_lanes_finite()
                .then_some(v)
                .ok_or(ForwardCpiCapFloorError::InvalidValue)
        })
    }

    pub fn floor_price(
        &self,
        maturity: Date,
        annual_strike: T,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            if !annual_strike.all_lanes_finite() {
                return Err(ForwardCpiCapFloorError::InvalidTerms);
            }
            let t = self
                .basis
                .clock
                .year_fraction(self.reference_date, maturity, None, None);
            if !t.is_finite() {
                return Err(ForwardCpiCapFloorError::InvalidDates);
            }
            let v = eval_bilinear_grid(
                &self.maturity_times,
                &self.strikes,
                &self.floor_grid,
                t,
                annual_strike,
            );
            v.all_lanes_finite()
                .then_some(v)
                .ok_or(ForwardCpiCapFloorError::InvalidValue)
        })
    }

    pub fn cap_price_for_tenor(
        &self,
        tenor: Period,
        annual_strike: T,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let d = self.option_date_from_tenor(tenor)?;
            self.cap_price(d, annual_strike)
        })
    }

    pub fn floor_price_for_tenor(
        &self,
        tenor: Period,
        annual_strike: T,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let d = self.option_date_from_tenor(tenor)?;
            self.floor_price(d, annual_strike)
        })
    }

    /// Out-of-the-money market premium matching QuantLib `CPICapFloorTermPriceSurface::price`.
    pub fn otm_price(
        &self,
        maturity: Date,
        annual_strike: T,
        history: &MonthlyCpiHistory,
        forecast_cpi: impl FnMut(Date) -> Result<T, ForwardCpiCapFloorError>,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            let atm = self.atm_rate(maturity, history, forecast_cpi)?;
            if annual_strike.val() > atm.val() {
                self.cap_price(maturity, annual_strike)
            } else {
                self.floor_price(maturity, annual_strike)
            }
        })
    }
}

/// CPI cap/floor pricing engine interpolating on [`InterpolatingCpiCapFloorPriceSurface`],
/// matching QuantLib `InterpolatingCPICapFloorEngine`.
pub struct InterpolatingCpiCapFloorEngine<'a, T: Real = f64> {
    surface: &'a InterpolatingCpiCapFloorPriceSurface<T>,
}

impl<'a, T: Real> InterpolatingCpiCapFloorEngine<'a, T> {
    pub fn new(surface: &'a InterpolatingCpiCapFloorPriceSurface<T>) -> Self {
        Self { surface }
    }

    pub fn surface(&self) -> &'a InterpolatingCpiCapFloorPriceSurface<T> {
        self.surface
    }

    fn query_surface(
        &self,
        date: Date,
        strike: T,
        is_cap: bool,
    ) -> Result<T, ForwardCpiCapFloorError> {
        if is_cap {
            self.surface.cap_price(date, strike)
        } else {
            self.surface.floor_price(date, strike)
        }
    }

    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        trade: &DatedForwardCpiCapFloor<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<T, ForwardCpiCapFloorError> {
        TapeScope::rollback_on_err(|| {
            use ForwardCpiCapFloorError as E;
            if as_of != self.surface.reference_date()
                || !dates.valid(as_of, discount.reference_date())
                || trade.index() != &self.surface.basis().index
            {
                return Err(E::InvalidDates);
            }
            if !dates.entitled(trade.payment()) {
                return Ok(T::zero());
            }
            let regime = trade.regime(as_of, history)?;
            if regime == ForwardCpiLifecycleRegime::Historical {
                return Ok(trade
                    .price(
                        as_of,
                        history,
                        dates,
                        discount,
                        discount_clock,
                        CpiRatioVolModel::Black,
                        ForwardCpiVolSource::ExplicitForwardVol(T::zero()),
                        |_| Err(E::InvalidTerms),
                    )?
                    .npv);
            }
            if regime == ForwardCpiLifecycleRegime::ForwardStarting {
                return Err(E::SpotLawRequiresKnownBase);
            }

            let lag_diff = trade
                .lag_months()
                .checked_sub(self.surface.observation_lag_months())
                .ok_or(E::LagShorterThanSurface)?;
            let eff_mat = trade.payment().add_months(
                -i32::try_from(lag_diff).map_err(|_| E::InvalidTerms)?,
                false,
            );

            let trade_base = match (trade.base(), trade.start_observation()) {
                (CpiForwardBase::ExplicitBase(b), _) => b,
                (CpiForwardBase::ObservedStart, Some(obs)) => {
                    obs.level(trade.index(), as_of, history, |_| {
                        Err(E::SpotLawRequiresKnownBase)
                    })?
                }
                _ => unreachable!(),
            };
            let surf_base = self.surface.start_cpi();
            let base_diff = trade_base - surf_base;
            let same_base = trade.start() == self.surface.reference_date()
                && base_diff.val().abs() <= 32. * f64::EPSILON * surf_base.val()
                && !base_diff.has_nonzero_derivative_lanes();

            let (strike, scale) = if same_base {
                (
                    trade.equivalent_annual_strike()?,
                    trade.notional() / self.surface.nominal(),
                )
            } else {
                let surf_years = self.surface.basis().clock.year_fraction(
                    self.surface.reference_date(),
                    eff_mat,
                    None,
                    None,
                );
                if !surf_years.is_finite() || surf_years <= 0. {
                    return Err(E::InvalidDates);
                }
                let k_ratio = trade.gross_strike()? * (trade_base / surf_base);
                let k_eff = (k_ratio.ln() / surf_years).exp_m1();
                let sc = (trade.notional() / self.surface.nominal()) * (surf_base / trade_base);
                (k_eff, sc)
            };

            let first = cpi_month_start(eff_mat)?;
            let p_start = self.query_surface(first, strike, trade.is_cap())?;
            let raw_pv = match trade.interpolation() {
                CpiInterpolation::Flat => p_start,
                CpiInterpolation::Linear => {
                    let next = cpi_month_offset(first, 1)?;
                    let p_end = self.query_surface(next, strike, trade.is_cap())?;
                    let w = f64::from(eff_mat - first) / f64::from(next - first);
                    p_start + (p_end - p_start) * w
                }
            };
            let report_df =
                CashflowDiscount::new(discount, discount_clock, as_of)?.at(dates.npv_date)?;
            let npv = (raw_pv * scale) / report_df;
            npv.all_lanes_finite().then_some(npv).ok_or(E::InvalidValue)
        })
    }
}
