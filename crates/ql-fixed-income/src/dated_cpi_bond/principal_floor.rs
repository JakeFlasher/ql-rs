//! Maturity protection on full CPI redemption, not a floor on coupons.
use super::{
    CpiBondDates, CpiBondPrincipal, CpiBondQuote, DatedCpiBond, DatedCpiBondError,
    DatedCpiBondValue,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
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
        TapeScope::rollback_on_err(|| {
            if self.terms.principal != CpiBondPrincipal::Full {
                return Err(CpiPrincipalFloorError::GrowthOnly);
            }
            self.validate_dates(as_of, discount.reference_date(), dates)?;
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
        let index = &self.terms.index;
        let a = index.historical_level(first, as_of, h)?;
        let b = if let Some((d, _)) = second {
            index.historical_level(d, as_of, h)?
        } else {
            None
        };
        let (left, right) = self.terminal_weights();
        let n = left + right;
        let w = Wide::from_f64;
        let denominator = w(base) * n;
        let observed = w(a.unwrap_or(0.)) * left + w(b.unwrap_or(0.)) * right;
        let shortfall = denominator * face - observed * real;
        // A known print alone can exhaust the protection. Remaining monthly
        // observations are positive, so no additional law is needed then.
        if shortfall.hi <= 0. {
            return Ok(T::zero());
        }
        let (remaining, fst, snd) = match (a, b, second) {
            (Some(_), None, Some((month, _))) => (right, (month, 1.), None),
            (None, Some(_), _) => (left, (first, 1.), None),
            (None, None, _) => (n, (first, left / n), second),
            _ => return Ok(T::from_f64((shortfall / denominator).to_f64())),
        };
        let known_part = (observed / denominator).to_f64();
        let weight = remaining / n;
        let scale = w(real) * remaining / n;
        let basket_strike = shortfall / (w(real) * base * remaining);
        let strike = basket_strike.to_f64();
        if !known_part.is_finite() || !strike.is_finite() || strike <= 0. {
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
        // The basket strike can round to the mean despite a nonzero cash
        // shortfall. Subtract the unrounded strike for both option models.
        let gap = T::sum_products(&[(w(1.), [v.mean_ratio]), (-basket_strike, [T::one()])]);
        let unit = v.model.unit_price_with_difference(
            v.mean_ratio,
            T::from_f64(strike),
            gap,
            1.,
            v.total_std_dev,
            false,
        )?;
        if unit.val() > strike {
            return Err(InvalidValue);
        } // inconsistent with positive CPI
        let amount = T::sum_products(&[(scale, [unit])]);
        if !amount.all_lanes_finite() {
            return Err(InvalidValue);
        }
        Ok(amount)
    }
}
