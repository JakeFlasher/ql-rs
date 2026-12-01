//! Maturity protection on full CPI redemption, not a floor on coupons.
use super::{
    CpiBondDates, CpiBondPrincipal, CpiBondQuote, DatedCpiBond, DatedCpiBondError,
    DatedCpiBondValue,
};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure};
use ql_inflation::{DatedCpiError, MonthlyCpiHistory};
use ql_time::{Date, DayCounter};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

/// Let the terminal ratio be known_ratio_part + remaining_weight * X.
/// X is the normalized basket of the unresolved monthly CPI levels / base CPI.
/// The weights in first and second sum to one; the contract weights can be
/// recovered by multiplying by remaining_weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiFloorExposure {
    pub as_of: Date,
    pub payment_date: Date,
    pub base_cpi: f64,
    pub known_ratio_part: f64,
    pub remaining_weight: f64,
    pub first: (Date, f64),
    pub second: Option<(Date, f64)>,
    /// Put strike on X, not a CPI level or an annual inflation rate.
    pub strike: f64,
}

/// Conditional law of X under the nominal *payment-date* forward measure.
/// Total std dev is absolute ratio volatility for normal, or log volatility
/// of displaced X for shifted lognormal; it is not an annual volatility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiFloorLaw<T: Real = f64> {
    pub mean_ratio: T,
    pub total_std_dev: T,
    pub model: OptionletModel<T>,
}

#[derive(Debug, Error, PartialEq)]
pub enum CpiPrincipalFloorError {
    #[error("maturity protection requires a full indexed principal")]
    GrowthOnly,
    #[error("no payment-measure CPI basket law available")]
    MissingLaw,
    #[error("invalid CPI principal floor exposure or payment-measure law")]
    InvalidValue,
    #[error(transparent)]
    Bond(#[from] DatedCpiBondError),
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

impl DatedCpiBond {
    /// Incremental PV of (face − real redemption × terminal index ratio)+.
    /// Add this to the ordinary bond, with consistent payment-measure forward
    /// means. Coupons, accrued interest and the frozen nominal yield do not change.
    /// Normal/displaced quotes are positive-strike approximations; puts exceeding
    /// the payoff bound implied by positive CPI are rejected. No volatility applies
    /// to a payoff already determined by published levels.
    pub fn principal_floor<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: CpiBondDates,
        law: impl FnOnce(CpiFloorExposure) -> Result<CpiFloorLaw<T>, CpiPrincipalFloorError>,
    ) -> Result<DatedCpiBondValue<T>, CpiPrincipalFloorError> {
        if self.terms.principal != CpiBondPrincipal::Full {
            return Err(CpiPrincipalFloorError::GrowthOnly);
        }
        if dates.book < as_of
            || dates.book < discount.reference_date()
            || dates.settlement < dates.book
            || dates.settlement < self.terms.issue_date
        {
            return Err(DatedCpiBondError::InvalidTerms.into());
        }
        let redemption = self
            .real
            .cashflows()
            .last()
            .ok_or(DatedCpiBondError::InvalidTerms)?;
        let pay = redemption.payment_date;
        let book = pay > dates.book || pay == dates.book && dates.include_book_date_cash;
        let settle = pay > dates.settlement;
        let cash = if !book && !settle {
            T::zero()
        } else if redemption.amount == 0. {
            T::from_f64(self.terms.face)
        } else {
            self.expected_topup(as_of, history, pay, redemption.amount, law)?
        };
        // A zero primal with active volatility/mean sensitivity must still be discounted.
        let pv = |owned, date| -> Result<T, CpiPrincipalFloorError> {
            if !owned || (cash.val() == 0. && !cash.has_nonzero_derivative_lanes()) {
                return Ok(T::zero());
            }
            let v = cash * CashflowDiscount::new(discount, discount_clock, date)?.at(pay)?;
            if !v.all_lanes_finite() {
                return Err(CpiPrincipalFloorError::InvalidValue);
            }
            Ok(v)
        };
        let book_npv = pv(book, dates.book)?;
        let settlement_value = pv(settle, dates.settlement)?;
        let nominal_quote = if settle {
            Some(CpiBondQuote::new(
                settlement_value / self.terms.face * 100.,
                T::zero(),
            )?)
        } else {
            None
        };
        Ok(DatedCpiBondValue {
            book_npv,
            settlement_value,
            nominal_quote,
        })
    }

    fn expected_topup<T: Real>(
        &self,
        as_of: Date,
        h: &MonthlyCpiHistory,
        payment_date: Date,
        real: f64,
        law: impl FnOnce(CpiFloorExposure) -> Result<CpiFloorLaw<T>, CpiPrincipalFloorError>,
    ) -> Result<T, CpiPrincipalFloorError> {
        use CpiPrincipalFloorError::InvalidValue;
        let face = self.terms.face;
        let base = self.terms.base_cpi;
        let obs = self.observations.last().ok_or(InvalidValue)?;
        let first = obs.first_month();
        let second = obs.second_month();
        let w = second.map_or(0., |(_, w)| w);
        let index = &self.terms.index;
        let a = index.historical_level(first, as_of, h)?;
        let b = if let Some((d, _)) = second {
            index.historical_level(d, as_of, h)?
        } else {
            None
        };
        if let Some(x) = a
            && (second.is_none() || b.is_some())
        {
            let level = x + (b.unwrap_or(x) - x) * w;
            let ratio = level / base;
            if !ratio.is_finite() || ratio <= 0. {
                return Err(InvalidValue);
            }
            return Ok(T::from_f64((-real).mul_add(ratio, face).max(0.)));
        }
        // Only unresolved contributions enter the conditional basket.
        let (known_part, weight, fst, snd) = match (a, b, second) {
            (Some(x), None, Some((d, _))) => ((1. - w) * (x / base), w, (d, 1.), None),
            (None, Some(y), _) => (w * (y / base), 1. - w, (first, 1.), None),
            (None, None, _) => (0., 1., (first, 1. - w), second),
            _ => return Err(InvalidValue),
        };
        if !known_part.is_finite() {
            return Err(InvalidValue);
        }
        let shortfall = (-real).mul_add(known_part, face);
        // Unobserved CPI levels are positive: known cash alone can eliminate the put.
        if shortfall <= 0. {
            return Ok(T::zero());
        }
        let scale = real * weight;
        let strike = shortfall / scale;
        if !strike.is_finite() || strike <= 0. {
            return Err(InvalidValue);
        }
        let v = law(CpiFloorExposure {
            as_of,
            payment_date,
            base_cpi: base,
            known_ratio_part: known_part,
            remaining_weight: weight,
            first: fst,
            second: snd,
            strike,
        })?;
        if !v.mean_ratio.all_lanes_finite() || v.mean_ratio.val() <= 0. {
            return Err(InvalidValue);
        }
        let unit = v.model.unit_price(
            v.mean_ratio,
            T::from_f64(strike),
            1.,
            v.total_std_dev,
            false,
        )?;
        if unit.val() > strike {
            return Err(InvalidValue);
        } // inconsistent with positive CPI
        let amount = unit * scale;
        if !amount.all_lanes_finite() {
            return Err(InvalidValue);
        }
        Ok(amount)
    }
}
