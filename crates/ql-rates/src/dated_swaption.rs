//! European option on a dated, unit-gearing IBOR swap with a uniform floating spread.
use crate::SwaptionMatrixError;
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    DatedIborError, DatedIborSwap, IndexMarket, SwapType, YieldCashflow, YieldCashflowError,
    try_cashflows_npv_at_yield,
};
use ql_time::{Date, DayCounter, Frequency, Period};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CashAnnuityModel {
    /// Discount the flat-yield fixed leg from swap start, then collateral-discount to valuation.
    DiscountCurve,
    /// Flat-yield fixed-leg discounting starts at the discount curve's reference date.
    SwapRate,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatedSwaptionSettlement {
    Physical,
    CollateralizedCashPrice,
    ParYield(CashAnnuityModel),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaptionVolQuery<T: Real = f64> {
    pub exercise: Date,
    /// Floating schedule length rounded to months, in years, with a one-month minimum.
    pub swap_length: f64,
    /// Both rates are on the zero-floating-spread convention.
    pub strike: T,
    pub forward: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaptionVolQuote<T: Real = f64> {
    pub model: OptionletModel<T>,
    pub volatility: T,
}

impl<T: Real> SwaptionVolQuote<T> {
    fn premium(
        self,
        forward: T,
        strike: T,
        gap: Option<T>,
        time: f64,
        annuity: T,
        payer: bool,
    ) -> Result<T, DatedSwaptionError> {
        let price = |cash| {
            self.model
                .discounted_price(forward, strike, gap, time, self.volatility, cash, payer)
        };
        match price(annuity) {
            // Distinguish cash overflow from an invalid unit price only on failure.
            Err(OptionletError::Numerical) if TapeScope::probe(|| price(T::one()).is_ok()) => {
                Err(DatedSwaptionError::InvalidValue)
            }
            result => Ok(result?),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedEuropeanSwaption<T: Real = f64> {
    swap: DatedIborSwap,
    exercise: Date,
    fixed_rate: T,
    spread: T,
    settlement: DatedSwaptionSettlement,
    fixed_start: Date,
    swap_length: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSwaptionDetails<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub spread_correction: T,
    pub annuity: T,
    pub expiry_time: f64,
    pub swap_length: f64,
    pub std_dev: T,
    /// Annual model quote; unidentified if no payoff time remains.
    pub implied_volatility: Option<T>,
    /// PV derivative per unit forward rate, keeping annuity, strike and quote fixed.
    /// Undefined at an at-the-money deterministic kink.
    pub delta: Option<f64>,
    /// PV derivative per unit annual volatility (not per basis point or volatility point).
    pub vega: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSwaptionValue<T: Real = f64> {
    /// Long option PV at the collateral curve reference; payer/receiver is the underlying direction.
    pub npv: T,
    /// PV divided by the exercise-date collateral discount factor.
    pub forward_price: T,
    /// Absent for an expired option.
    pub details: Option<DatedSwaptionDetails<T>>,
}
#[derive(Debug, Error)]
pub enum DatedSwaptionError {
    #[error("invalid swaption, underlying or annual coupon frequency")]
    InvalidTerms,
    #[error("invalid discount or volatility date")]
    InvalidDates,
    #[error("nonfinite swaption value or nonpositive annuity")]
    InvalidValue,
    #[error("forward/strike risk is undefined at a deterministic at-the-money kink")]
    UndefinedRisk,
    #[error(transparent)]
    Underlying(#[from] DatedIborError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    YieldCash(#[from] YieldCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    Surface(#[from] SwaptionMatrixError),
    #[error(transparent)]
    Cube(#[from] crate::SwaptionCubeError),
}

fn frequency(t: Period) -> Result<Frequency, DatedSwaptionError> {
    Ok(match t {
        Period::Days(1) | Period::Frequency(1, Frequency::Daily) => Frequency::Daily,
        Period::Weeks(1) | Period::Frequency(1, Frequency::Weekly) => Frequency::Weekly,
        t => match t.months() {
            1 => Frequency::Monthly,
            2 => Frequency::Bimonthly,
            3 => Frequency::Quarterly,
            4 => Frequency::EveryFourthMonth,
            6 => Frequency::Semiannual,
            12 => Frequency::Annual,
            _ => return Err(DatedSwaptionError::InvalidTerms),
        },
    })
}

pub(crate) fn swaption_premium<T: Real>(
    model: OptionletModel<T>,
    forward: T,
    strike: T,
    time: f64,
    volatility: T,
    payer: bool,
    annuity: T,
) -> Result<T, OptionletError> {
    model.discounted_price(forward, strike, None, time, volatility, annuity, payer)
}

impl<T: Real> DatedEuropeanSwaption<T> {
    pub fn new(
        swap: DatedIborSwap,
        exercise: Date,
        strike: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
    ) -> Result<Self, DatedSwaptionError> {
        let fixed_start = swap
            .fixed_unit_leg()
            .next()
            .and_then(|c| c.coupon)
            .ok_or(DatedSwaptionError::InvalidTerms)?
            .accrual_start;
        let floating = swap.floating_leg();
        let start = floating
            .first()
            .ok_or(DatedSwaptionError::InvalidTerms)?
            .accrual_start();
        let end = floating
            .last()
            .ok_or(DatedSwaptionError::InvalidTerms)?
            .accrual_end();
        if fixed_start < exercise
            || start < exercise
            || start >= end
            || !strike.all_lanes_finite()
            || !spread.all_lanes_finite()
        {
            return Err(DatedSwaptionError::InvalidTerms);
        }
        let swap_length = crate::rounded_swap_length(start, end)?.max(1. / 12.);
        Ok(Self {
            swap,
            exercise,
            fixed_rate: strike,
            spread,
            settlement,
            fixed_start,
            swap_length,
        })
    }

    pub fn underlying_swap(&self) -> &DatedIborSwap {
        &self.swap
    }

    pub fn exercise_date(&self) -> Date {
        self.exercise
    }

    pub fn fixed_rate(&self) -> T {
        self.fixed_rate
    }

    pub fn spread(&self) -> T {
        self.spread
    }

    pub fn settlement(&self) -> DatedSwaptionSettlement {
        self.settlement
    }
    /// Expiry is an event on the market as-of date. Including a same-day
    /// exercise requests its intrinsic cash, not a smile. Underlying payments
    /// on collateral settlement are excluded. The flat cash annuity is a market
    /// pricing convention, not a stochastic settlement-annuity model.
    #[allow(clippy::too_many_arguments)]
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        vol_reference: Date,
        vol_clock: &DayCounter,
        include_exercise_today: bool,
        lookup: impl FnOnce(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, DatedSwaptionError>,
    ) -> Result<DatedSwaptionValue<T>, DatedSwaptionError> {
        TapeScope::rollback_on_err(|| {
            self.price_inner(
                market,
                discount,
                discount_clock,
                vol_reference,
                vol_clock,
                include_exercise_today,
                lookup,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_inner<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        vol_reference: Date,
        vol_clock: &DayCounter,
        include_exercise_today: bool,
        lookup: impl FnOnce(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, DatedSwaptionError>,
    ) -> Result<DatedSwaptionValue<T>, DatedSwaptionError> {
        use DatedSwaptionError::{InvalidDates, InvalidValue, UndefinedRisk};
        if self.exercise < market.as_of || self.exercise == market.as_of && !include_exercise_today
        {
            return Ok(DatedSwaptionValue {
                npv: T::zero(),
                forward_price: T::zero(),
                details: None,
            });
        }
        let origin = discount.reference_date();
        if origin > self.exercise {
            return Err(InvalidDates);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, origin)?;
        let u = self.swap.price(
            market,
            discount,
            discount_clock,
            SwapValuationDates {
                settlement: origin.max(market.as_of),
                npv_date: origin,
                include_settlement_payments: false,
            },
            T::zero(),
            T::one(),
            T::zero(),
        )?;
        let forward = u.fair_fixed_rate.ok_or(InvalidValue)?;
        let correction = self.spread * (u.floating_annuity / u.fixed_annuity);
        let strike = self.fixed_rate - correction;
        if !correction.all_lanes_finite() || !strike.all_lanes_finite() {
            return Err(InvalidValue);
        }
        let annuity = match self.settlement {
            DatedSwaptionSettlement::Physical
            | DatedSwaptionSettlement::CollateralizedCashPrice => u.fixed_annuity,
            DatedSwaptionSettlement::ParYield(cm) => {
                let d = match cm {
                    CashAnnuityModel::DiscountCurve => self.fixed_start,
                    CashAnnuityModel::SwapRate => origin,
                };
                let y = InterestRate::try_new(
                    forward,
                    self.swap.fixed_clock().clone(),
                    Compounding::Compounded(frequency(self.swap.fixed_tenor())?),
                )?;
                let flows = self
                    .swap
                    .fixed_unit_leg()
                    .map(|f| YieldCashflow {
                        amount: T::from_f64(f.amount),
                        payment_date: f.payment_date,
                        coupon: f.coupon,
                    })
                    .collect::<Vec<_>>();
                try_cashflows_npv_at_yield(&flows, &y, d, d, false)? * disc.at(d)?
            }
        };
        if !annuity.all_lanes_finite() || annuity.val() <= 0. {
            return Err(InvalidValue);
        }
        let t = if self.exercise == market.as_of {
            0.
        } else {
            if vol_reference > self.exercise {
                return Err(InvalidDates);
            }
            let t = ql_curves::curve_time(vol_clock, vol_reference, self.exercise);
            if !t.is_finite() || t < 0. {
                return Err(InvalidDates);
            }
            t
        };
        let call = self.swap.side() == SwapType::Payer;
        let sign = if call { 1. } else { -1. };
        // A spread-bearing swap can still have outstanding cash when its
        // equivalent strike rounds to the forward. Net the original legs
        // before conversion to rate units. Keep the zero-spread ATM tie.
        let scale = forward
            .val()
            .abs()
            .max(self.fixed_rate.val().abs())
            .max(correction.val().abs());
        let gap = (self.spread.val() != 0. && (forward.val() - strike.val()).abs() <= 1e-6 * scale)
            .then(|| {
                let one = ql_ad::ScaledJetCoeff::from_f64(1.);
                T::sum_products(&[
                    (one, [u.floating_leg_npv, T::from_f64(sign)]),
                    (one, [self.spread, u.floating_annuity]),
                    (-one, [self.fixed_rate, u.fixed_annuity]),
                ]) / u.fixed_annuity
            });
        let diff = gap.unwrap_or_else(|| forward - strike) * sign;
        let (npv, std_dev, implied_volatility, delta, vega) = if t == 0. {
            if diff.val() == 0. && diff.has_nonzero_derivative_lanes() {
                return Err(UndefinedRisk);
            }
            (
                diff.max_val(T::zero()) * annuity,
                T::zero(),
                None,
                if diff.val() == 0. {
                    None
                } else {
                    Some(if diff.val() > 0. {
                        sign * annuity.val()
                    } else {
                        0.
                    })
                },
                0.,
            )
        } else {
            let q = lookup(SwaptionVolQuery {
                exercise: self.exercise,
                swap_length: self.swap_length,
                strike,
                forward,
            })?;
            let kink = q.volatility.val() == 0. && diff.val() == 0.;
            if kink && diff.has_nonzero_derivative_lanes() {
                return Err(UndefinedRisk);
            }
            let value = q.premium(forward, strike, gap, t, annuity, call)?;
            let model = match q.model {
                OptionletModel::Normal => OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                    shift: Dual::from_value(shift.val()),
                },
            };
            let seed = |x: T| {
                if kink {
                    Dual::from_value(x.val())
                } else {
                    Dual::<2>::variable(x.val(), 0)
                }
            };
            let jet = SwaptionVolQuote {
                model,
                volatility: Dual::variable(q.volatility.val(), 1),
            }
            .premium(
                seed(forward),
                Dual::from_value(strike.val()),
                gap.map(seed),
                t,
                Dual::from_value(annuity.val()),
                call,
            )?;
            (
                value,
                q.volatility * t.sqrt(),
                Some(q.volatility),
                (!kink).then_some(jet.d[0]),
                jet.d[1],
            )
        };
        let forward_price = npv / disc.at(self.exercise)?;
        if !npv.all_lanes_finite()
            || !forward_price.all_lanes_finite()
            || !std_dev.all_lanes_finite()
            || delta.is_some_and(|x| !x.is_finite())
            || !vega.is_finite()
        {
            return Err(InvalidValue);
        }
        Ok(DatedSwaptionValue {
            npv,
            forward_price,
            details: Some(DatedSwaptionDetails {
                forward,
                strike,
                spread_correction: correction,
                annuity,
                expiry_time: t,
                swap_length: self.swap_length,
                std_dev,
                implied_volatility,
                delta,
                vega,
            }),
        })
    }
}
