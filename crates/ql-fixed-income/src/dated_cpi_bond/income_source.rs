use super::{DatedCpiBond, DatedCpiBondError};
use ql_ad::{Real, TapeScope};
use ql_inflation::{DatedCpiError, MonthlyCpiHistory};
use ql_instruments::{BondIncomeDate, BondIncomeMark, BondIncomeSource};
use ql_time::Date;

struct CpiIncome<'a, F> {
    bond: &'a DatedCpiBond,
    as_of: Date,
    history: &'a MonthlyCpiHistory,
    forecast: F,
}

impl DatedCpiBond {
    /// A nominal cash source at this information date. Row selection does not
    /// request CPI; the forecast is used only when a chosen mark needs it.
    pub fn income_source<
        'a,
        T: Real + 'a,
        E: From<DatedCpiBondError> + From<DatedCpiError> + 'a,
    >(
        &'a self,
        as_of: Date,
        history: &'a MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E> + 'a,
    ) -> impl BondIncomeSource<T, Error = E> + 'a {
        CpiIncome {
            bond: self,
            as_of,
            history,
            forecast,
        }
    }
}
impl<T: Real, E: From<DatedCpiBondError> + From<DatedCpiError>, F: FnMut(Date) -> Result<T, E>>
    BondIncomeSource<T> for CpiIncome<'_, F>
{
    type Error = E;
    fn cash_dates(&self) -> Vec<BondIncomeDate> {
        BondIncomeSource::<f64>::cash_dates(&&self.bond.real)
    }
    fn outstanding_face(&self, date: Date) -> Result<f64, E> {
        Ok(self
            .bond
            .real
            .outstanding_face(date)
            .map_err(DatedCpiBondError::from)?)
    }
    fn accrued_per_100(&mut self, date: Date) -> Result<T, E> {
        TapeScope::rollback_on_err(|| {
            self.bond
                .accrued(date, self.as_of, self.history, &mut self.forecast)
        })
    }
    fn amount_at(&mut self, i: usize) -> Result<T, E> {
        self.bond
            .cashflow(i, self.as_of, self.history, &mut self.forecast)
            .map(|f| f.amount)
    }
    fn cash_at(&mut self, i: usize) -> Result<BondIncomeMark<T>, E> {
        TapeScope::rollback_on_err(|| {
            let real: BondIncomeMark<f64> = (&self.bond.real)
                .cash_at(i)
                .map_err(DatedCpiBondError::from)?;
            if real.amount == 0. && real.coupon_bps == 0. {
                return Ok(BondIncomeMark {
                    amount: T::zero(),
                    coupon_bps: T::zero(),
                });
            }
            let factor =
                self.bond
                    .cashflow_factor(i, self.as_of, self.history, &mut self.forecast)?;
            let amount = factor * real.amount;
            let coupon_bps = if real.coupon_bps == 0. {
                T::zero()
            } else {
                factor * real.coupon_bps
            };
            if !amount.all_lanes_finite() || !coupon_bps.all_lanes_finite() {
                return Err(DatedCpiBondError::InvalidValue.into());
            }
            Ok(BondIncomeMark { amount, coupon_bps })
        })
    }
    fn nominal_per_real(&mut self, date: Date) -> Result<Option<T>, E> {
        self.bond
            .index_ratio(date, self.as_of, self.history, &mut self.forecast)
            .map(Some)
    }
    fn valuation_date(&self) -> Option<Date> {
        Some(self.as_of)
    }
}
