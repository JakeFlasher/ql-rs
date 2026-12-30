//! A single cumulative cap/floor on the contractual reference CPI, payable
//! in nominal currency. Monthly forwards and optionality are in the payment measure.
use crate::dated_zciis::{CpiGrowth, CpiProjection};
use crate::{CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiHistory, MonthlyCpiIndex};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use ql_vol::{TwoAssetError, TwoAssetIntegration, TwoAssetLaw, TwoAssetModel};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiOptionBase<T> {
    Explicit(T),
    KnownStart,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiMonthDeviation<T> {
    /// Total absolute standard deviation in CPI index points (not annualized).
    Normal(T),
    /// Total log-level standard deviation (not annualized).
    Black(T),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiMonthQuote<T> {
    pub forward: T,
    pub deviation: CpiMonthDeviation<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiOptionProjection<T> {
    pub base: T,
    pub forward_cpi: T,
    pub gross_strike: T,
    /// Present value divided by notional and nominal discount.
    pub option_rate: T,
    pub cash: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCpiOptionValue<T> {
    pub projection: Option<CpiOptionProjection<T>>,
    pub npv: T,
}
#[derive(Clone, Debug)]
pub struct DatedCpiOptionTerms<T> {
    pub start: Date,
    pub maturity: Date,
    pub payment: Date,
    pub accrual_clock: DayCounter,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub base: CpiOptionBase<T>,
    pub annual_strike: T,
    pub notional: T,
    pub is_cap: bool,
}
#[derive(Clone, Debug)]
pub struct DatedCpiOption<T> {
    index: MonthlyCpiIndex,
    start: CpiObservation,
    end: CpiObservation,
    maturity: Date,
    payment: Date,
    years: f64,
    base: CpiOptionBase<T>,
    annual_strike: T,
    notional: T,
    is_cap: bool,
}
#[derive(Debug, Error)]
pub enum DatedCpiOptionError {
    #[error("invalid CPI option dates, cash terms or projection")]
    InvalidTerms,
    #[error("a forward-start CPI denominator requires its own joint model")]
    UnknownBase,
    #[error("unresolved CPI months have different volatility conventions")]
    MixedVolatility,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Joint(#[from] TwoAssetError),
}
impl<T: Real> CpiGrowth<T> {
    pub(crate) fn strike_gap(self, gross: T, net: T) -> T {
        // Keep exact ATM ties on a quoted non-unit gross strike.
        if self.gross.val() == gross.val() && gross.val() != 1. {
            return self.gross - gross;
        }
        if self.net.val().abs() <= 0.5 && net.val().abs() <= 0.5 {
            self.net - net
        } else {
            self.gross - gross
        }
    }
}

impl<T: Real> DatedCpiOption<T> {
    pub fn new(
        index: MonthlyCpiIndex,
        terms: DatedCpiOptionTerms<T>,
    ) -> Result<Self, DatedCpiOptionError> {
        let t = terms;
        if t.start >= t.maturity
            || t.payment <= t.start
            || !t.annual_strike.all_lanes_finite()
            || t.annual_strike.val() <= -1.
            || !t.notional.all_lanes_finite()
            || t.notional.val() <= 0.
            || matches!(t.base,CpiOptionBase::Explicit(b) if !(b.val()>0.&&b.all_lanes_finite()))
        {
            return Err(DatedCpiOptionError::InvalidTerms);
        }
        let years = t
            .accrual_clock
            .year_fraction(t.start, t.maturity, None, None);
        let start = CpiObservation::resolve(t.start, t.lag_months, t.interpolation)?;
        let end = CpiObservation::resolve(t.maturity, t.lag_months, t.interpolation)?;
        if !years.is_finite()
            || years <= 0.
            || end.latest_month() > index.availability_month(t.payment)?
        {
            return Err(DatedCpiOptionError::InvalidTerms);
        }
        Ok(Self {
            index,
            start,
            end,
            maturity: t.maturity,
            payment: t.payment,
            years,
            base: t.base,
            annual_strike: t.annual_strike,
            notional: t.notional,
            is_cap: t.is_cap,
        })
    }
    /// Detach or reseed the same validated terms for quote inversion.
    pub(crate) fn map_values<U: Real>(&self, mut f: impl FnMut(T) -> U) -> DatedCpiOption<U> {
        DatedCpiOption {
            index: self.index.clone(),
            start: self.start,
            end: self.end,
            maturity: self.maturity,
            payment: self.payment,
            years: self.years,
            base: match self.base {
                CpiOptionBase::Explicit(x) => CpiOptionBase::Explicit(f(x)),
                CpiOptionBase::KnownStart => CpiOptionBase::KnownStart,
            },
            annual_strike: f(self.annual_strike),
            notional: f(self.notional),
            is_cap: self.is_cap,
        }
    }
    pub fn observation(&self) -> CpiObservation {
        self.end
    }
    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn start_observation(&self) -> CpiObservation {
        self.start
    }
    pub fn maturity(&self) -> Date {
        self.maturity
    }
    pub fn payment(&self) -> Date {
        self.payment
    }
    pub fn years(&self) -> f64 {
        self.years
    }
    pub fn annual_strike(&self) -> T {
        self.annual_strike
    }
    pub fn notional(&self) -> T {
        self.notional
    }
    pub fn is_cap(&self) -> bool {
        self.is_cap
    }
    /// The original contractual base or its published observation; a
    /// projected denominator would require a separate joint law.
    pub fn known_base(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<T, DatedCpiOptionError> {
        TapeScope::rollback_on_err(|| self.base_projection(as_of, history).map(|p| p.level))
    }
    pub(crate) fn base_projection(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<CpiProjection<T>, DatedCpiOptionError> {
        match self.base {
            CpiOptionBase::Explicit(v) => Ok(CpiProjection::exact(v)),
            CpiOptionBase::KnownStart => {
                CpiProjection::observe(self.start, &self.index, as_of, history, |_| {
                    Err(DatedCpiOptionError::UnknownBase)
                })
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        history: &MonthlyCpiHistory,
        as_of: Date,
        dates: SwapValuationDates,
        discount: &D,
        clock: &DayCounter,
        correlation: T,
        mut quote: impl FnMut(Date) -> Result<CpiMonthQuote<T>, DatedCpiOptionError>,
    ) -> Result<DatedCpiOptionValue<T>, DatedCpiOptionError> {
        TapeScope::rollback_on_err(|| {
            use DatedCpiOptionError as E;
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(E::InvalidTerms);
            }
            if !dates.entitled(self.payment) {
                return Ok(DatedCpiOptionValue {
                    projection: None,
                    npv: T::zero(),
                });
            }
            let start = self.base_projection(as_of, history)?;
            let base = start.level;
            let log_strike = self.annual_strike.ln_1p() * self.years;
            let gross_strike = log_strike.exp();
            if !gross_strike.all_lanes_finite() || gross_strike.val() <= 0. {
                return Err(E::InvalidTerms);
            }

            let second = self.end.second_month();
            let w = second.map_or(0., |x| x.1);
            let mut levels = [T::zero(); 2];
            let mut dev = [T::zero(); 2];
            let mut regime = None;
            let mut stochastic = 0;
            for (i, month) in std::iter::once(self.end.first_month())
                .chain(second.map(|x| x.0))
                .enumerate()
            {
                if let Some(v) = self.index.historical_level(month, as_of, history)? {
                    levels[i] = T::from_f64(v);
                } else {
                    let q = quote(month)?;
                    if !(q.forward.all_lanes_finite() && q.forward.val() > 0.) {
                        return Err(E::InvalidTerms);
                    }
                    let (is_black, s) = match q.deviation {
                        CpiMonthDeviation::Normal(x) => (false, x),
                        CpiMonthDeviation::Black(x) => (true, x),
                    };
                    if !s.all_lanes_finite() || s.val() < 0. {
                        return Err(E::InvalidTerms);
                    }
                    if s.val() != 0. || s.has_nonzero_derivative_lanes() {
                        if regime.is_some_and(|b| b != is_black) {
                            return Err(E::MixedVolatility);
                        }
                        regime = Some(is_black);
                        stochastic += 1;
                    }
                    levels[i] = q.forward;
                    dev[i] = if is_black { s } else { s / base };
                }
            }
            let weights = [T::from_f64(1. - w), T::from_f64(w)];
            // Near unit gross growth, price net growth against expm1(log-strike)
            // so a small but representable inflation payment is not rounded away.
            let net = log_strike.val().abs() < 0.5
                && (0..2).all(|i| {
                    weights[i].val() == 0.
                        || (levels[i].val() - base.val()).abs() < 0.5 * base.val()
                });
            let law = TwoAssetLaw {
                means: levels.map(|v| {
                    if net {
                        start.growth_to(CpiProjection::exact(v)).net
                    } else {
                        v / base
                    }
                }),
                annual_vols: dev,
                weights,
                spread: T::zero(),
                expiry: 1.,
                correlation: if stochastic == 2 {
                    correlation
                } else {
                    T::zero()
                },
                model: if regime == Some(true) {
                    TwoAssetModel::ShiftedLognormal {
                        shifts: [if net { T::one() } else { T::zero() }; 2],
                    }
                } else {
                    TwoAssetModel::Normal
                },
            };
            let p = law.price(
                if net {
                    log_strike.exp_m1()
                } else {
                    gross_strike
                },
                self.is_cap,
                false,
                TwoAssetIntegration::default(),
            )?;
            let cash = self.notional * p.option_rate;
            let npv =
                CashflowDiscount::new(discount, clock, dates.npv_date)?.at(self.payment)? * cash;
            if !npv.all_lanes_finite() {
                return Err(E::InvalidTerms);
            }
            Ok(DatedCpiOptionValue {
                projection: Some(CpiOptionProjection {
                    base,
                    forward_cpi: levels[0] * weights[0] + levels[1] * weights[1],
                    gross_strike,
                    option_rate: p.option_rate,
                    cash,
                }),
                npv,
            })
        })
    }
}
