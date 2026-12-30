//! Dated FX outright forwards, two-leg FX swaps with spot-settlement entitlement,
//! and piecewise log-linear FX swap curve bootstrap helpers with exact 1st- and
//! 2nd-order (`Dual` / `Dual2`) sensitivities.

use crate::dated_xccy::net_principal;
use crate::{Currency, CurrencyError, Money, XccyLeg, fx_forward_rate, fx_swap_points};
use ql_ad::{Real, TapeScope};
use ql_curves::{
    BootstrapError, CashflowDiscount, CurveError, DatedCashflowError, DiscountCurve,
    DiscountCurveSlice, FrozenDiscount, SingleCurveHelper, SwapValuationDates, YieldTermStructure,
    bootstrap_piecewise_curve_helpers, curve_time,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, TimeError};
use std::sync::Arc;
use thiserror::Error;

/// Errors produced by [`DatedFxForward`], [`DatedFxSwapHelper`], and [`bootstrap_dated_fx_swap_curve`].
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DatedFxForwardError {
    #[error("invalid FX forward or FX swap contractual terms: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid FX forward market, dates, or quotes: {0}")]
    InvalidMarket(&'static str),
    #[error("reporting currency {requested} does not match contract pair {base}/{quote}")]
    InvalidReportingCurrency {
        requested: String,
        base: String,
        quote: String,
    },
    #[error("non-finite or non-positive FX forward valuation quantity")]
    InvalidValue,
    #[error("FX swap bootstrap solver error: {0}")]
    Bootstrap(String),
    #[error(transparent)]
    Date(#[from] TimeError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Curve(#[from] CurveError),
    #[error(transparent)]
    Currency(#[from] CurrencyError),
}

impl From<BootstrapError> for DatedFxForwardError {
    fn from(err: BootstrapError) -> Self {
        Self::Bootstrap(err.to_string())
    }
}

/// Near (spot / start) exchange leg of a two-leg FX swap.
///
/// Cashflow direction is opposite to the far leg on `maturity_date`: when the far leg pays
/// `source_currency` and receives `target_currency`, the near leg receives `source_nominal`
/// in `source_currency` and pays `target_nominal` in `target_currency` on `settlement_date`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedFxSwapNearLeg<T: Real = f64> {
    pub settlement_date: Date,
    pub source_nominal: T,
    pub target_nominal: T,
}

/// Dated FX outright forward or two-leg FX swap (matching and extending C++ QuantLib `FxForward`
/// and `DiscountingFxForwardEngine`).
///
/// Convention:
/// - `source_currency` is the base currency (`1 source = F target`).
/// - `target_currency` is the quote currency.
/// - If `pay_source_currency` is `true`, on `maturity_date` the holder pays `source_nominal` in
///   `source_currency` and receives `target_nominal` in `target_currency` (and vice-versa on any
///   unsettled [`DatedFxSwapNearLeg`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedFxForward<T: Real = f64> {
    source_nominal: T,
    source_currency: Currency,
    target_nominal: T,
    target_currency: Currency,
    maturity_date: Date,
    pay_source_currency: bool,
    near_leg: Option<DatedFxSwapNearLeg<T>>,
    // The nominal ratio can round away both the spread and its quote risk.
    quoted_points: Option<T>,
}

impl<T: Real> DatedFxForward<T> {
    /// Construct an outright FX forward from contractual base (`source_nominal`) and quote
    /// (`target_nominal`) amounts exchanged on `maturity_date`.
    pub fn new(
        source_nominal: T,
        source_currency: Currency,
        target_nominal: T,
        target_currency: Currency,
        maturity_date: Date,
        pay_source_currency: bool,
    ) -> Result<Self, DatedFxForwardError> {
        if source_currency == target_currency {
            return Err(DatedFxForwardError::InvalidTerms(
                "source and target currencies must be distinct",
            ));
        }
        if !source_nominal.all_lanes_finite() || source_nominal.val() <= 0.0 {
            return Err(DatedFxForwardError::InvalidTerms(
                "source_nominal must be finite and strictly positive",
            ));
        }
        if !target_nominal.all_lanes_finite() || target_nominal.val() <= 0.0 {
            return Err(DatedFxForwardError::InvalidTerms(
                "target_nominal must be finite and strictly positive",
            ));
        }
        Ok(Self {
            source_nominal,
            source_currency,
            target_nominal,
            target_currency,
            maturity_date,
            pay_source_currency,
            near_leg: None,
            quoted_points: None,
        })
    }

    /// Construct an outright FX forward from `source_nominal` and contracted `forward_rate`
    /// (`target_currency` per unit of `source_currency`).
    pub fn from_rate(
        source_nominal: T,
        source_currency: Currency,
        target_currency: Currency,
        forward_rate: T,
        maturity_date: Date,
        pay_source_currency: bool,
    ) -> Result<Self, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| {
            if !forward_rate.all_lanes_finite() || forward_rate.val() <= 0.0 {
                return Err(DatedFxForwardError::InvalidTerms(
                    "forward_rate must be finite and strictly positive",
                ));
            }
            Self::new(
                source_nominal,
                source_currency,
                source_nominal * forward_rate,
                target_currency,
                maturity_date,
                pay_source_currency,
            )
        })
    }

    /// Construct a two-leg FX swap exchanging `source_nominal` at `near_rate` on `near_date` and
    /// reversing `source_nominal` at `near_rate + fwd_points` on `maturity_date`.
    #[allow(clippy::too_many_arguments)]
    pub fn fx_swap(
        source_nominal: T,
        source_currency: Currency,
        target_currency: Currency,
        near_date: Date,
        near_rate: T,
        maturity_date: Date,
        fwd_points: T,
        pay_source_currency_at_maturity: bool,
    ) -> Result<Self, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| {
            if near_date >= maturity_date {
                return Err(DatedFxForwardError::InvalidTerms(
                    "FX swap near_date must strictly precede maturity_date",
                ));
            }
            if !near_rate.all_lanes_finite()
                || near_rate.val() <= 0.0
                || !fwd_points.all_lanes_finite()
            {
                return Err(DatedFxForwardError::InvalidTerms(
                    "FX swap near_rate must be positive and fwd_points must be finite",
                ));
            }
            let far_rate = near_rate + fwd_points;
            if !far_rate.all_lanes_finite() || far_rate.val() <= 0.0 {
                return Err(DatedFxForwardError::InvalidTerms(
                    "FX swap outright forward rate (near_rate + fwd_points) must be strictly positive",
                ));
            }
            let near = DatedFxSwapNearLeg {
                settlement_date: near_date,
                source_nominal,
                target_nominal: source_nominal * near_rate,
            };
            let mut out = Self::fx_swap_from_nominals(
                near,
                source_nominal,
                source_currency,
                source_nominal * far_rate,
                target_currency,
                maturity_date,
                pay_source_currency_at_maturity,
            )?;
            let n = source_nominal.val();
            let recovered = out.target_nominal.val() / n - near.target_nominal.val() / n;
            if recovered != fwd_points.val()
                || [source_nominal, near_rate, fwd_points]
                    .iter()
                    .any(Real::has_nonzero_derivative_lanes)
            {
                out.quoted_points = Some(fwd_points);
            }
            Ok(out)
        })
    }

    /// Construct a two-leg FX swap from explicit near-leg and far-leg nominals.
    pub fn fx_swap_from_nominals(
        near_leg: DatedFxSwapNearLeg<T>,
        source_nominal: T,
        source_currency: Currency,
        target_nominal: T,
        target_currency: Currency,
        maturity_date: Date,
        pay_source_currency_at_maturity: bool,
    ) -> Result<Self, DatedFxForwardError> {
        if near_leg.settlement_date >= maturity_date {
            return Err(DatedFxForwardError::InvalidTerms(
                "FX swap near_leg settlement_date must strictly precede maturity_date",
            ));
        }
        if !near_leg.source_nominal.all_lanes_finite()
            || near_leg.source_nominal.val() <= 0.0
            || !near_leg.target_nominal.all_lanes_finite()
            || near_leg.target_nominal.val() <= 0.0
        {
            return Err(DatedFxForwardError::InvalidTerms(
                "FX swap near_leg nominals must be finite and strictly positive",
            ));
        }
        let mut out = Self::new(
            source_nominal,
            source_currency,
            target_nominal,
            target_currency,
            maturity_date,
            pay_source_currency_at_maturity,
        )?;
        out.near_leg = Some(near_leg);
        Ok(out)
    }

    #[inline]
    pub const fn source_nominal(&self) -> T {
        self.source_nominal
    }

    #[inline]
    pub const fn source_currency(&self) -> Currency {
        self.source_currency
    }

    #[inline]
    pub const fn target_nominal(&self) -> T {
        self.target_nominal
    }

    #[inline]
    pub const fn target_currency(&self) -> Currency {
        self.target_currency
    }

    #[inline]
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    #[inline]
    pub const fn pay_source_currency(&self) -> bool {
        self.pay_source_currency
    }

    #[inline]
    pub const fn near_leg(&self) -> Option<&DatedFxSwapNearLeg<T>> {
        self.near_leg.as_ref()
    }

    /// Contracted outright forward rate (`target_nominal / source_nominal`).
    #[inline]
    pub fn contracted_forward_rate(&self) -> T {
        self.target_nominal / self.source_nominal
    }

    /// Contracted swap points, taken directly from the quote for [`Self::fx_swap`].
    /// For explicit nominals these equal the far rate less the near rate.
    #[inline]
    pub fn contracted_forward_points(&self) -> Option<T> {
        self.quoted_points.or_else(|| {
            self.near_leg.map(|near| {
                self.contracted_forward_rate() - near.target_nominal / near.source_nominal
            })
        })
    }

    /// Whether the far maturity leg is no longer entitled under `dates`.
    #[inline]
    pub fn is_expired(&self, dates: SwapValuationDates) -> bool {
        !dates.entitled(self.maturity_date)
    }

    /// Value this FX forward or two-leg FX swap as-of `dates.npv_date`, reporting `npv` in
    /// `reporting_currency` (either `source_currency` or `target_currency`).
    pub fn price(
        &self,
        market: &DatedFxForwardMarket<'_, T>,
        dates: SwapValuationDates,
        reporting_currency: Currency,
    ) -> Result<DatedFxForwardValuation<T>, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| {
            if reporting_currency != self.source_currency
                && reporting_currency != self.target_currency
            {
                return Err(DatedFxForwardError::InvalidReportingCurrency {
                    requested: reporting_currency.code().to_owned(),
                    base: self.source_currency.code().to_owned(),
                    quote: self.target_currency.code().to_owned(),
                });
            }
            let origin = market.origin_date()?;
            if !dates.valid(origin, origin) {
                return Err(DatedFxForwardError::InvalidMarket(
                    "valuation settlement and npv_date must not precede curve reference dates",
                ));
            }
            if self.maturity_date < origin {
                return Err(DatedFxForwardError::InvalidMarket(
                    "maturity_date precedes discount curve reference date",
                ));
            }

            let base_disc = CashflowDiscount::new(
                market.base_discount,
                market.base_discount_clock,
                dates.npv_date,
            )?;
            let quote_disc = CashflowDiscount::new(
                market.quote_discount,
                market.quote_discount_clock,
                dates.npv_date,
            )?;

            let fx_npv = market.forward_fx(dates.npv_date)?;
            let (fair_forward_rate, fair_forward_points) =
                market.forward_and_points(self.maturity_date)?;

            let near_leg_entitled = self
                .near_leg
                .as_ref()
                .is_some_and(|near| dates.entitled(near.settlement_date));
            let far_leg_entitled = dates.entitled(self.maturity_date);

            let fair_swap_points = match (&self.near_leg, near_leg_entitled) {
                (Some(near), true) => {
                    market.swap_points(near.settlement_date, self.maturity_date)?
                }
                _ => fair_forward_points,
            };

            let pay_sign = if self.pay_source_currency { 1. } else { -1. };
            let (near_source, near_target) =
                if let Some(near) = self.near_leg.filter(|_| near_leg_entitled) {
                    let t = near.settlement_date;
                    (
                        Some((t, near.source_nominal, base_disc.at(t)?)),
                        Some((t, near.target_nominal, quote_disc.at(t)?)),
                    )
                } else {
                    (None, None)
                };
            let (far_source, far_target) = if far_leg_entitled {
                let t = self.maturity_date;
                (
                    Some((t, self.source_nominal, base_disc.at(t)?)),
                    Some((t, self.target_nominal, quote_disc.at(t)?)),
                )
            } else {
                (None, None)
            };
            let source_leg_pv = net_principal(
                market.base_discount,
                market.base_discount_clock,
                near_source,
                far_source,
            ) * (-pay_sign);
            let quote_net =
                |a, b| net_principal(market.quote_discount, market.quote_discount_clock, a, b);
            // Net the two principals at the same rate and add the quoted
            // points as their own cashflow when the outright loses precision.
            let (far_target, held_points) = match (self.near_leg, self.quoted_points, far_target) {
                (Some(near), Some(points), Some((t, _, p)))
                    if points.val().abs() * self.source_nominal.val()
                        <= 0.5 * near.target_nominal.val() =>
                {
                    (Some((t, near.target_nominal, p)), points)
                }
                _ => (far_target, T::zero()),
            };
            let target_leg_pv = (quote_net(near_target, far_target)
                + far_target
                    .map_or_else(T::zero, |(_, _, p)| self.source_nominal * held_points * p))
                * pay_sign;
            // Discount each excess over spot before including its forward
            // points. This preserves a PV smaller than an ulp of principal.
            let (npv_target_currency, npv_source_currency) = if let Some((t, amount, p)) =
                far_target
                && fair_forward_points.val().abs() <= 0.5 * market.spot_fx.val()
                && fair_swap_points.val().abs() <= 0.5 * market.spot_fx.val()
                && (self.source_nominal.val() * market.spot_fx.val()).is_finite()
                && near_source.is_none_or(|(_, b, _)| (b.val() * market.spot_fx.val()).is_finite())
            {
                let near_margin = near_target
                    .zip(near_source)
                    .map(|((date, q, d), (_, b, _))| (date, q - b * market.spot_fx, d));
                let margin = quote_net(
                    near_margin,
                    Some((t, amount - self.source_nominal * market.spot_fx, p)),
                );
                // F(far) / F(near) = 1 + fair_swap_points / spot.
                let near_carry = near_target.zip(near_source).map_or_else(
                    T::zero,
                    |((date, _, d), (_, b, _))| {
                        if date == market.spot_date {
                            return T::zero();
                        }
                        let pts = (fair_forward_points - fair_swap_points)
                            / (T::one() + fair_swap_points / market.spot_fx);
                        b * pts * d
                    },
                );
                let marked = (margin
                    + near_carry
                    + self.source_nominal * (held_points - fair_forward_points) * p)
                    * pay_sign;
                (marked, marked / fx_npv)
            } else {
                (
                    source_leg_pv * fx_npv + target_leg_pv,
                    source_leg_pv + target_leg_pv / fx_npv,
                )
            };
            let npv = if reporting_currency == self.source_currency {
                npv_source_currency
            } else {
                npv_target_currency
            };

            if ![
                npv,
                npv_source_currency,
                npv_target_currency,
                source_leg_pv,
                target_leg_pv,
                fair_forward_rate,
                fair_forward_points,
                fair_swap_points,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(DatedFxForwardError::InvalidValue);
            }

            Ok(DatedFxForwardValuation {
                npv,
                npv_source_currency,
                npv_target_currency,
                source_leg_pv,
                target_leg_pv,
                fair_forward_rate,
                fair_forward_points,
                fair_swap_points,
                near_leg_entitled,
                far_leg_entitled,
            })
        })
    }

    /// Return the NPV wrapped in [`Money<T>`] for `reporting_currency`.
    pub fn npv_money(
        &self,
        market: &DatedFxForwardMarket<'_, T>,
        dates: SwapValuationDates,
        reporting_currency: Currency,
    ) -> Result<Money<T>, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| {
            let v = self.price(market, dates, reporting_currency)?;
            Ok(Money::try_new(reporting_currency, v.npv)?)
        })
    }
}

/// Collateralized two-curve FX discounting market anchored on `(spot_fx, spot_date)`.
///
/// `spot_fx` is quoted as `target_currency` (quote) per 1 unit of `source_currency` (base),
/// for settlement on `spot_date`.
pub struct DatedFxForwardMarket<'a, T: Real = f64> {
    pub base_discount: &'a dyn YieldTermStructure<T>,
    pub base_discount_clock: &'a DayCounter,
    pub quote_discount: &'a dyn YieldTermStructure<T>,
    pub quote_discount_clock: &'a DayCounter,
    pub spot_fx: T,
    pub spot_date: Date,
}

// Keep the quoted rates separate until the common funding carry has
// cancelled. Distinct curve nodes retain their observed discount levels.
pub(crate) fn flat_span<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    clock: &DayCounter,
    start: Date,
    end: Date,
) -> Option<(T, f64)> {
    let rate = curve.flat_zero_rate()?;
    let span = if clock.is_linear_in_days() {
        clock.year_fraction(start, end, None, None)
    } else {
        let time = |d| curve_time(clock, curve.reference_date(), d);
        time(end) - time(start)
    };
    Some((rate, span))
}

pub(crate) fn flat_carry<T: Real>(
    quote_span: Option<(T, f64)>,
    base_span: Option<(T, f64)>,
) -> Option<T> {
    let (rq, tq) = quote_span?;
    let (rb, tb) = base_span?;
    Some((rq - rb) * tb + rq * (tq - tb))
}

fn dated_points<T: Real>(
    spot: T,
    quote: T,
    base: T,
    quote_span: Option<(T, f64)>,
    base_span: Option<(T, f64)>,
) -> T {
    if (quote.val() - base.val()).abs() <= 0.5 * quote.val()
        && let Some(carry) = flat_carry(quote_span, base_span)
    {
        spot * carry.exp_m1()
    } else {
        fx_swap_points(spot, quote, base)
    }
}

impl<T: Real> DatedFxForwardMarket<'_, T> {
    fn origin_date(&self) -> Result<Date, DatedFxForwardError> {
        if !self.spot_fx.all_lanes_finite() || self.spot_fx.val() <= 0.0 {
            return Err(DatedFxForwardError::InvalidMarket(
                "spot_fx must be finite and strictly positive",
            ));
        }
        let origin = self
            .base_discount
            .reference_date()
            .max(self.quote_discount.reference_date());
        if self.spot_date < origin {
            return Err(DatedFxForwardError::InvalidMarket(
                "spot_date must not precede discount curve reference dates",
            ));
        }
        // Validate positive finite discount factors at spot_date on both curves.
        let _ =
            CashflowDiscount::new(self.base_discount, self.base_discount_clock, self.spot_date)?;
        let _ = CashflowDiscount::new(
            self.quote_discount,
            self.quote_discount_clock,
            self.spot_date,
        )?;
        Ok(origin)
    }

    fn discounts(&self, start: Date, end: Date) -> Result<(T, T), DatedFxForwardError> {
        let d_base =
            CashflowDiscount::new(self.base_discount, self.base_discount_clock, start)?.at(end)?;
        let d_quote = CashflowDiscount::new(self.quote_discount, self.quote_discount_clock, start)?
            .at(end)?;
        Ok((d_quote, d_base))
    }

    fn forward_discounts(&self, date: Date) -> Result<(T, T), DatedFxForwardError> {
        if date < self.origin_date()? {
            return Err(DatedFxForwardError::InvalidMarket(
                "forward_fx date must not precede discount curve reference dates",
            ));
        }
        if date == self.spot_date {
            Ok((T::one(), T::one()))
        } else {
            self.discounts(self.spot_date, date)
        }
    }

    fn points(&self, start: Date, end: Date, q: T, b: T) -> Result<T, DatedFxForwardError> {
        ensure_finite(dated_points(
            self.spot_fx,
            q,
            b,
            flat_span(self.quote_discount, self.quote_discount_clock, start, end),
            flat_span(self.base_discount, self.base_discount_clock, start, end),
        ))
    }

    fn forward_and_points(&self, date: Date) -> Result<(T, T), DatedFxForwardError> {
        let (q, b) = self.forward_discounts(date)?;
        let forward = positive_real(fx_forward_rate(self.spot_fx, q, b))?;
        let points = self.points(self.spot_date, date, q, b)?;
        Ok((forward, points))
    }

    /// Covered-interest-parity outright forward FX rate for delivery on `date`:
    /// `F(d) = S(t_spot) * (D_base(d) / D_base(t_spot)) / (D_quote(d) / D_quote(t_spot))`.
    pub fn forward_fx(&self, date: Date) -> Result<T, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| {
            let (q, b) = self.forward_discounts(date)?;
            positive_real(fx_forward_rate(self.spot_fx, q, b))
        })
    }

    /// Fair FX forward points relative to `spot_date` (`F(maturity_date) - S(spot_date)`).
    pub fn forward_points(&self, maturity_date: Date) -> Result<T, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| Ok(self.forward_and_points(maturity_date)?.1))
    }

    /// Fair FX swap points across `[start_date, maturity_date]` (matching C++ QuantLib
    /// `FxSwapRateHelper::impliedQuote()`):
    /// `S(t_spot) * ((D_base(maturity) / D_base(start)) / (D_quote(maturity) / D_quote(start)) - 1)`.
    pub fn swap_points(
        &self,
        start_date: Date,
        maturity_date: Date,
    ) -> Result<T, DatedFxForwardError> {
        TapeScope::rollback_on_err(|| {
            let origin = self.origin_date()?;
            if start_date < origin || maturity_date <= start_date {
                return Err(DatedFxForwardError::InvalidMarket(
                    "swap_points requires origin <= start_date < maturity_date",
                ));
            }
            let (q, b) = self.discounts(start_date, maturity_date)?;
            self.points(start_date, maturity_date, q, b)
        })
    }
}

/// Valuation output for [`DatedFxForward::price`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedFxForwardValuation<T: Real = f64> {
    /// Net present value in the requested `reporting_currency`, as-of `dates.npv_date`.
    pub npv: T,
    /// Net present value in `source_currency` (base currency), as-of `dates.npv_date`.
    pub npv_source_currency: T,
    /// Net present value in `target_currency` (quote currency), as-of `dates.npv_date`.
    pub npv_target_currency: T,
    /// Signed native PV of entitled `source_currency` cashflows as-of `dates.npv_date`.
    pub source_leg_pv: T,
    /// Signed native PV of entitled `target_currency` cashflows as-of `dates.npv_date`.
    pub target_leg_pv: T,
    /// Fair outright forward rate `F(maturity_date)` (quote per unit base).
    pub fair_forward_rate: T,
    /// Fair forward points `F(maturity_date) - spot_fx` anchored on `spot_date`.
    pub fair_forward_points: T,
    /// Fair swap points across `[near_date, maturity_date]` when a near leg is entitled
    /// (otherwise equal to `fair_forward_points`).
    pub fair_swap_points: T,
    /// Whether the near (spot) leg was entitled under `dates`.
    pub near_leg_entitled: bool,
    /// Whether the far (`maturity_date`) leg was entitled under `dates`.
    pub far_leg_entitled: bool,
}

/// Spot-lag and joint-calendar roll convention for FX spot and FX swap tenors
/// (matching C++ QuantLib `FxSwapRateHelper::initializeDates()`).
///
/// Supports `T+0` (`spot_lag_days = 0`), `T+1` (e.g. `USD/CAD`, `spot_lag_days = 1`),
/// `T+2` (standard G10 spot, `spot_lag_days = 2`), and optional `trading_calendar`
/// (e.g. US settlement calendar for cross pairs or joint holiday rolls on spot/maturity).
#[derive(Clone, Debug)]
pub struct FxSpotSchedule {
    pub spot_lag_days: u32,
    pub calendar: Arc<BitsetCalendar>,
    pub trading_calendar: Option<Arc<BitsetCalendar>>,
    pub convention: BusinessDayConvention,
    pub end_of_month: bool,
}

impl FxSpotSchedule {
    pub fn new(
        spot_lag_days: u32,
        calendar: Arc<BitsetCalendar>,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        Self {
            spot_lag_days,
            calendar,
            trading_calendar: None,
            convention,
            end_of_month,
        }
    }

    /// Attach a secondary settlement/trading calendar (e.g. USD settlement calendar) joined via
    /// `join_holidays` when rolling the spot value date and forward maturity dates.
    pub fn with_trading_calendar(mut self, trading_calendar: Arc<BitsetCalendar>) -> Self {
        self.trading_calendar = Some(trading_calendar);
        self
    }

    /// Build a schedule whose primary calendar is the joint-holidays calendar of two local calendars.
    pub fn joint_pair(
        spot_lag_days: u32,
        base_calendar: &BitsetCalendar,
        quote_calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        Self::new(
            spot_lag_days,
            Arc::new(base_calendar.join_holidays(quote_calendar, "FX-JointPair")),
            convention,
            end_of_month,
        )
    }

    /// Calendar used to adjust spot (when `trading_calendar` is set) and roll forward tenors.
    pub fn adjustment_calendar(&self) -> Arc<BitsetCalendar> {
        match &self.trading_calendar {
            Some(tc) => Arc::new(tc.join_holidays(&self.calendar, "FX-Adjustment")),
            None => self.calendar.clone(),
        }
    }

    fn resolve_start_and_cal(
        &self,
        as_of: Date,
        fixing_days: u32,
    ) -> Result<(Date, Arc<BitsetCalendar>), TimeError> {
        let ref_date = self
            .calendar
            .try_adjust(as_of, BusinessDayConvention::Following)?;
        let lag = i32::try_from(fixing_days).map_err(|_| TimeError::OutOfRange)?;
        let mut earliest = self.calendar.try_advance(
            ref_date,
            Period::Days(lag),
            BusinessDayConvention::Following,
            false,
        )?;
        let cal = self.adjustment_calendar();
        if self.trading_calendar.is_some() {
            earliest = cal.try_adjust(earliest, BusinessDayConvention::Following)?;
        }
        Ok((earliest, cal))
    }

    /// Resolve `(start_date, maturity_date)` for an arbitrary `fixing_days` lag and `tenor`
    /// (matching `FxSwapRateHelper::initializeDates()`).
    pub fn dates_with_fixing_days(
        &self,
        as_of: Date,
        fixing_days: u32,
        tenor: Period,
    ) -> Result<(Date, Date), TimeError> {
        let (earliest, cal) = self.resolve_start_and_cal(as_of, fixing_days)?;
        let latest = cal.try_advance(earliest, tenor, self.convention, self.end_of_month)?;
        Ok((earliest, latest))
    }

    /// Compute the FX spot value date from `as_of` using `self.spot_lag_days` and any `trading_calendar`.
    pub fn spot_date(&self, as_of: Date) -> Result<Date, TimeError> {
        Ok(self.resolve_start_and_cal(as_of, self.spot_lag_days)?.0)
    }

    /// Advance a resolved `start_date` (typically `spot_date`) by `tenor` on [`Self::adjustment_calendar`].
    pub fn maturity_date(&self, start_date: Date, tenor: Period) -> Result<Date, TimeError> {
        self.adjustment_calendar().try_advance(
            start_date,
            tenor,
            self.convention,
            self.end_of_month,
        )
    }

    /// Resolve `(spot_date, maturity_date)` for a spot-starting FX swap of `tenor`.
    pub fn dates_for_tenor(&self, as_of: Date, tenor: Period) -> Result<(Date, Date), TimeError> {
        self.dates_with_fixing_days(as_of, self.spot_lag_days, tenor)
    }

    /// Build a spot-starting [`DatedFxSwapQuote`] for `tenor`.
    pub fn spot_quote<T: Real>(
        &self,
        as_of: Date,
        tenor: Period,
        fwd_points: T,
    ) -> Result<DatedFxSwapQuote<T>, DatedFxForwardError> {
        let (start, end) = self.dates_for_tenor(as_of, tenor)?;
        Ok(DatedFxSwapQuote::between(start, end, fwd_points))
    }

    /// Build an overnight (`O/N`, `fixing_days = 0`, `tenor = 1D`) [`DatedFxSwapQuote`].
    pub fn overnight_quote<T: Real>(
        &self,
        as_of: Date,
        fwd_points: T,
    ) -> Result<DatedFxSwapQuote<T>, DatedFxForwardError> {
        let (start, end) = self.dates_with_fixing_days(as_of, 0, Period::Days(1))?;
        Ok(DatedFxSwapQuote::between(start, end, fwd_points))
    }

    /// Build a tom-next (`T/N`, `fixing_days = 1`, `tenor = 1D`) [`DatedFxSwapQuote`].
    pub fn tom_next_quote<T: Real>(
        &self,
        as_of: Date,
        fwd_points: T,
    ) -> Result<DatedFxSwapQuote<T>, DatedFxForwardError> {
        let (start, end) = self.dates_with_fixing_days(as_of, 1, Period::Days(1))?;
        Ok(DatedFxSwapQuote::between(start, end, fwd_points))
    }
}

/// Dated FX swap calibration quote (`F = S + fwd_points` across `[start_date, maturity_date]`).
///
/// When `start_date` is `None`, the quote is spot-starting (`start_date = spec.spot_date`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedFxSwapQuote<T: Real = f64> {
    pub start_date: Option<Date>,
    pub maturity_date: Date,
    pub fwd_points: T,
}

impl<T: Real> DatedFxSwapQuote<T> {
    /// Spot-starting quote `(maturity_date, fwd_points)` anchored on `spot_date`.
    #[inline]
    pub const fn spot_starting(maturity_date: Date, fwd_points: T) -> Self {
        Self {
            start_date: None,
            maturity_date,
            fwd_points,
        }
    }

    /// Explicit two-date FX swap quote across `[start_date, maturity_date]`.
    #[inline]
    pub const fn between(start_date: Date, maturity_date: Date, fwd_points: T) -> Self {
        Self {
            start_date: Some(start_date),
            maturity_date,
            fwd_points,
        }
    }
}

impl<T: Real> From<(Date, T)> for DatedFxSwapQuote<T> {
    #[inline]
    fn from((maturity_date, fwd_points): (Date, T)) -> Self {
        Self::spot_starting(maturity_date, fwd_points)
    }
}

impl<T: Real> From<(Date, Date, T)> for DatedFxSwapQuote<T> {
    #[inline]
    fn from((start_date, maturity_date, fwd_points): (Date, Date, T)) -> Self {
        Self::between(start_date, maturity_date, fwd_points)
    }
}

/// Single-curve bootstrap helper matching C++ QuantLib `FxSwapRateHelper` (`ql/termstructures/yield/ratehelpers.cpp`).
///
/// Implements [`SingleCurveHelper`] for integration with [`bootstrap_piecewise_curve_helpers`]
/// and `CalibratedCurveSystem`.
#[derive(Clone)]
pub struct DatedFxSwapHelper {
    start_date: Date,
    maturity_date: Date,
    spot_fx: f64,
    fwd_points: f64,
    collateral_leg: XccyLeg,
    collateral_curve: Arc<dyn YieldTermStructure<f64>>,
    collateral_clock: DayCounter,
    trial_clock: DayCounter,
}

impl DatedFxSwapHelper {
    /// Construct a dated FX swap helper from explicit `start_date` (`earliestDate`) and
    /// `maturity_date` (`latestDate`), matching QuantLib's dated `FxSwapRateHelper` constructor.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        start_date: Date,
        maturity_date: Date,
        fwd_points: f64,
        spot_fx: f64,
        collateral_leg: XccyLeg,
        collateral_curve: Arc<dyn YieldTermStructure<f64>>,
        collateral_clock: DayCounter,
        trial_clock: DayCounter,
    ) -> Result<Self, DatedFxForwardError> {
        if start_date >= maturity_date {
            return Err(DatedFxForwardError::InvalidTerms(
                "DatedFxSwapHelper requires start_date < maturity_date",
            ));
        }
        if start_date < collateral_curve.reference_date() {
            return Err(DatedFxForwardError::InvalidMarket(
                "start_date precedes collateral_curve reference_date",
            ));
        }
        let outright = spot_fx + fwd_points;
        if !spot_fx.is_finite() || spot_fx <= 0.0 || !outright.is_finite() || outright <= 0.0 {
            return Err(DatedFxForwardError::InvalidMarket(
                "spot_fx and outright forward (spot_fx + fwd_points) must be finite and strictly positive",
            ));
        }
        let _ = CashflowDiscount::new(collateral_curve.as_ref(), &collateral_clock, start_date)?
            .at(maturity_date)?;
        Ok(Self {
            start_date,
            maturity_date,
            spot_fx,
            fwd_points,
            collateral_leg,
            collateral_curve,
            collateral_clock,
            trial_clock,
        })
    }

    /// Construct a tenor-based FX swap helper using [`FxSpotSchedule`] (handling `T+0`/`T+1`/`T+2`
    /// spot lags and joint calendar rolls, matching QuantLib's tenor `FxSwapRateHelper` constructor).
    #[allow(clippy::too_many_arguments)]
    pub fn from_tenor(
        as_of: Date,
        tenor: Period,
        schedule: &FxSpotSchedule,
        fwd_points: f64,
        spot_fx: f64,
        collateral_leg: XccyLeg,
        collateral_curve: Arc<dyn YieldTermStructure<f64>>,
        collateral_clock: DayCounter,
        trial_clock: DayCounter,
    ) -> Result<Self, DatedFxForwardError> {
        let (start_date, maturity_date) = schedule.dates_for_tenor(as_of, tenor)?;
        Self::new(
            start_date,
            maturity_date,
            fwd_points,
            spot_fx,
            collateral_leg,
            collateral_curve,
            collateral_clock,
            trial_clock,
        )
    }

    /// Construct a pre-spot or custom-lag FX swap helper (e.g. `fixing_days = 0, tenor = 1D` for `O/N`
    /// or `fixing_days = 1, tenor = 1D` for `T/N`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_fixing_days_and_tenor(
        as_of: Date,
        fixing_days: u32,
        tenor: Period,
        schedule: &FxSpotSchedule,
        fwd_points: f64,
        spot_fx: f64,
        collateral_leg: XccyLeg,
        collateral_curve: Arc<dyn YieldTermStructure<f64>>,
        collateral_clock: DayCounter,
        trial_clock: DayCounter,
    ) -> Result<Self, DatedFxForwardError> {
        let (start_date, maturity_date) =
            schedule.dates_with_fixing_days(as_of, fixing_days, tenor)?;
        Self::new(
            start_date,
            maturity_date,
            fwd_points,
            spot_fx,
            collateral_leg,
            collateral_curve,
            collateral_clock,
            trial_clock,
        )
    }

    #[inline]
    pub const fn start_date(&self) -> Date {
        self.start_date
    }

    #[inline]
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    #[inline]
    pub const fn latest_relevant_date(&self) -> Date {
        self.maturity_date
    }

    #[inline]
    pub const fn spot_fx(&self) -> f64 {
        self.spot_fx
    }

    #[inline]
    pub const fn fwd_points(&self) -> f64 {
        self.fwd_points
    }

    #[inline]
    pub fn outright_forward(&self) -> f64 {
        self.spot_fx + self.fwd_points
    }

    #[inline]
    pub const fn collateral_leg(&self) -> XccyLeg {
        self.collateral_leg
    }

    /// Implied FX swap points on `trial` matching C++ QuantLib `FxSwapRateHelper::impliedQuote()`.
    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFxForwardError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if trial.reference_date() > self.start_date {
                return Err(DatedFxForwardError::InvalidMarket(
                    "trial curve reference_date exceeds helper start_date",
                ));
            }
            let frozen_coll = FrozenDiscount(self.collateral_curve.as_ref());
            let coll_inv: T =
                CashflowDiscount::new(&frozen_coll, &self.collateral_clock, self.start_date)?
                    .at(self.maturity_date)?;
            let trial_inv: T = CashflowDiscount::new(trial, &self.trial_clock, self.start_date)?
                .at(self.maturity_date)?;
            let collateral = flat_span(
                self.collateral_curve.as_ref(),
                &self.collateral_clock,
                self.start_date,
                self.maturity_date,
            )
            .map(|(r, t)| (T::from_f64(r), t));
            let projection = flat_span(
                trial,
                &self.trial_clock,
                self.start_date,
                self.maturity_date,
            );
            let (quote, base, q_span, b_span) = match self.collateral_leg {
                XccyLeg::Base => (trial_inv, coll_inv, projection, collateral),
                XccyLeg::Quote => (coll_inv, trial_inv, collateral, projection),
            };
            ensure_finite(dated_points(
                T::from_f64(self.spot_fx),
                quote,
                base,
                q_span,
                b_span,
            ))
        })
    }

    pub fn residual<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFxForwardError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            ensure_finite(self.implied_quote(trial)? - self.fwd_points)
        })
    }
}

ql_curves::impl_single_curve_helper!(DatedFxSwapHelper, |h| (
    &h.trial_clock,
    h.maturity_date,
    h.fwd_points
));

/// Bootstrap a slice of [`DatedFxSwapHelper`]s via `ql_curves::bootstrap_piecewise_curve_helpers`.
pub fn bootstrap_dated_fx_swap_helpers(
    reference_date: Date,
    helpers: &[DatedFxSwapHelper],
) -> Result<DiscountCurve<f64>, DatedFxForwardError> {
    let refs: Vec<&dyn SingleCurveHelper> = helpers
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect();
    Ok(bootstrap_piecewise_curve_helpers(reference_date, &refs)?)
}

/// Market specification for [`bootstrap_dated_fx_swap_curve`], generic over `T: Real`
/// (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar<f64>`).
pub struct FxSwapBootstrapSpec<'a, T: Real = f64> {
    /// Reference date (`t = 0`, `D(0) = 1`) of the bootstrapped target funding curve.
    pub reference_date: Date,
    /// FX spot value date (`T+0`, `T+1`, `T+2`, etc., including joint-calendar holiday rolls).
    pub spot_date: Date,
    /// Spot FX rate (`quote_currency` per 1 unit of `base_currency`) for delivery on `spot_date`.
    pub spot_fx: T,
    /// Which currency leg's collateral curve is supplied in `collateral_curve`:
    /// - `XccyLeg::Base`: `collateral_curve` is the base currency discount curve; bootstraps the quote currency curve.
    /// - `XccyLeg::Quote`: `collateral_curve` is the quote currency discount curve; bootstraps the base currency curve.
    pub collateral_leg: XccyLeg,
    /// Known collateral/base currency discount curve (`YieldTermStructure<T>`).
    pub collateral_curve: &'a dyn YieldTermStructure<T>,
    /// Day-count clock used to map dates onto `collateral_curve`.
    pub collateral_clock: &'a DayCounter,
    /// Day-count clock used to map dates onto the bootstrapped target `DiscountCurve<T>`.
    pub target_clock: &'a DayCounter,
}

/// Bootstrap piecewise log-linear discount factors of the unknown currency funding curve from
/// a known collateral/base curve, `spot_fx` on `spot_date`, and [`DatedFxSwapQuote`]s
/// (`F = S + fwd_points`), propagating exact 1st- and 2nd-order (`Dual` / `Dual2`) sensitivities
/// with respect to `spot_fx`, `fwd_points`, and `collateral_curve` discount rates.
pub fn bootstrap_dated_fx_swap_curve<T: Real>(
    spec: &FxSwapBootstrapSpec<'_, T>,
    quotes: &[DatedFxSwapQuote<T>],
) -> Result<DiscountCurve<T>, DatedFxForwardError> {
    TapeScope::rollback_on_err(|| {
        if quotes.is_empty() {
            return Err(DatedFxForwardError::InvalidTerms(
                "bootstrap_dated_fx_swap_curve requires at least one FX swap quote",
            ));
        }
        if !spec.spot_fx.all_lanes_finite() || spec.spot_fx.val() <= 0.0 {
            return Err(DatedFxForwardError::InvalidMarket(
                "spot_fx must be finite and strictly positive",
            ));
        }
        if spec.spot_date < spec.reference_date
            || spec.spot_date < spec.collateral_curve.reference_date()
        {
            return Err(DatedFxForwardError::InvalidMarket(
                "spot_date must not precede reference_date or collateral_curve reference_date",
            ));
        }
        let collateral_df = |d| curve_df(spec.collateral_curve, spec.collateral_clock, d);
        let spot_df = collateral_df(spec.spot_date)?;
        let mut times = Vec::with_capacity(quotes.len());
        let mut pillars: Vec<T> = Vec::with_capacity(quotes.len());

        for (idx, q) in quotes.iter().enumerate() {
            let start_date = q.start_date.unwrap_or(spec.spot_date);
            let end_date = q.maturity_date;
            if start_date < spec.reference_date
                || start_date < spec.collateral_curve.reference_date()
            {
                return Err(DatedFxForwardError::InvalidMarket(
                    "quote start_date must not precede reference_date or collateral_curve reference_date",
                ));
            }
            if end_date <= start_date {
                return Err(DatedFxForwardError::InvalidTerms(
                    "quote maturity_date must be strictly after start_date",
                ));
            }
            if idx > 0 && end_date <= quotes[idx - 1].maturity_date {
                return Err(DatedFxForwardError::InvalidTerms(
                    "FX swap quote maturities must be strictly increasing",
                ));
            }
            if !q.fwd_points.all_lanes_finite() {
                return Err(DatedFxForwardError::InvalidMarket(
                    "fwd_points must have finite AD lanes",
                ));
            }
            let outright = spec.spot_fx + q.fwd_points;
            if !outright.all_lanes_finite() || outright.val() <= 0.0 {
                return Err(DatedFxForwardError::InvalidMarket(
                    "implied outright forward rate (spot_fx + fwd_points) must be strictly positive",
                ));
            }
            let t_start = curve_time(spec.target_clock, spec.reference_date, start_date);
            let t_end = curve_time(spec.target_clock, spec.reference_date, end_date);
            if !t_start.is_finite()
                || !t_end.is_finite()
                || t_start < 0.0
                || t_end <= 0.0
                || t_end <= t_start
            {
                return Err(DatedFxForwardError::InvalidTerms(
                    "invalid target_clock year fractions for FX swap quote dates",
                ));
            }
            if idx > 0 && t_end <= times[idx - 1] {
                return Err(DatedFxForwardError::InvalidTerms(
                    "FX swap pillar times must be strictly increasing",
                ));
            }

            let c_start = if start_date == spec.spot_date {
                spot_df
            } else {
                collateral_df(start_date)?
            };
            let c_end = collateral_df(end_date)?;
            // Covered interest parity fixes log(D_end / D_start) directly.
            // Use the points even when adding them to spot rounds back to spot.
            let log_forward = if q.fwd_points.val().abs() <= 0.5 * spec.spot_fx.val() {
                (q.fwd_points / spec.spot_fx).ln_1p()
            } else {
                outright.ln() - spec.spot_fx.ln()
            };
            let coll_time = |date| {
                curve_time(
                    spec.collateral_clock,
                    spec.collateral_curve.reference_date(),
                    date,
                )
            };
            let log_collateral = -ql_curves::log_discount_ratio(
                spec.collateral_curve,
                coll_time(start_date),
                c_start,
                coll_time(end_date),
                c_end,
            );
            let log_ratio = match spec.collateral_leg {
                XccyLeg::Base => log_collateral - log_forward,
                XccyLeg::Quote => log_collateral + log_forward,
            };

            // If start is beyond the last pillar, the forward interval covers
            // only a fraction of the new log-linear segment.
            let previous = times.last().copied().unwrap_or(0.);
            let (anchor, scale) = if t_start >= previous {
                let left = pillars.last().copied().unwrap_or_else(T::one);
                (left, (t_end - previous) / (t_end - t_start))
            } else {
                let known = DiscountCurveSlice::new(spec.reference_date, &times, &pillars);
                (known.discount_factor(t_start), 1.)
            };
            let discount = (anchor.ln() + log_ratio * scale).exp();
            if !discount.val().is_finite() || discount.val() <= 0. {
                return Err(DatedFxForwardError::Bootstrap(
                    "calibrated pillar discount factor out of representable positive range".into(),
                ));
            }
            times.push(t_end);
            pillars.push(positive_real(discount)?);
        }
        Ok(DiscountCurve::try_new(spec.reference_date, times, pillars)?)
    })
}

fn curve_df<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    clock: &DayCounter,
    date: Date,
) -> Result<T, DatedFxForwardError> {
    if date < curve.reference_date() {
        return Err(DatedFxForwardError::InvalidMarket(
            "date precedes curve reference_date",
        ));
    }
    let t = curve_time(clock, curve.reference_date(), date);
    if !t.is_finite() || t < 0.0 {
        return Err(DatedFxForwardError::InvalidMarket(
            "invalid curve year fraction",
        ));
    }
    positive_real(curve.discount_factor(t))
}

#[inline]
fn ensure_finite<T: Real>(v: T) -> Result<T, DatedFxForwardError> {
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(DatedFxForwardError::InvalidValue)
}

#[inline]
fn positive_real<T: Real>(v: T) -> Result<T, DatedFxForwardError> {
    if v.all_lanes_finite() && v.val() > 0.0 {
        Ok(v)
    } else {
        Err(DatedFxForwardError::InvalidValue)
    }
}
