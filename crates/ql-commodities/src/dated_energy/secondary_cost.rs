//! Separately payable costs on a dated energy swap. Fees apply to the original
//! contracted physical volume, never to the sum of the two delivery legs.
use super::{
    DatedEnergySwap, EnergyError, EnergyFxQuery, EnergyFxUse, EnergyMarket, EnergySwapValue,
    StandardCommodityUnit, exchange_rate, market::label,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, sum_products};
use ql_curves::{CashflowDiscount, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};

type Result<T> = std::result::Result<T, EnergyError>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnergySwapFeeBasis<T: Real = f64> {
    Flat(T),
    /// Price per the named physical unit. None includes all original periods,
    /// even if earlier delivery-leg payments have settled.
    PerUnit {
        rate: T,
        unit: StandardCommodityUnit,
        period: Option<usize>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnergyFeeFx {
    /// Actual, frozen invoice/quote conversion, known from this date.
    Booked { date: Date, rate: f64 },
    /// Contractual FX fixing. Supply the published fixing for a past date, or
    /// the as-of projection for a future date; never substitute undated spot.
    Fixing(Date),
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnergyFeeConversion {
    pub currency: String,
    pub fx: EnergyFeeFx,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnergySwapFee<T: Real = f64> {
    pub label: String,
    pub payment_date: Date,
    pub quote_currency: String,
    /// Positive charge, negative rebate to the swap holder.
    pub basis: EnergySwapFeeBasis<T>,
    /// None means payment in quote currency. An explicit conversion must change currency.
    pub invoice: Option<EnergyFeeConversion>,
}

#[derive(Debug, Clone)]
pub struct EnergyFeePayment<T: Real = f64> {
    pub fee_index: usize,
    pub label: String,
    pub payment_date: Date,
    pub quote_currency: String,
    pub invoice_currency: String,
    /// All amounts are signed from the holder's point of view.
    pub quoted_cash: T,
    pub invoice_cash: T,
    pub local_pv: T,
    pub reporting_pv: T,
}

#[derive(Debug, Clone)]
pub struct CostedEnergySwapValue<T: Real = f64> {
    pub swap: EnergySwapValue<T>,
    /// Entitled fee payments in input order. Labels need not be unique.
    pub fees: Vec<EnergyFeePayment<T>>,
    /// Signed fee PV in the reporting currency.
    pub fee_pv: T,
    /// Jointly reduced original delivery components and costs, before rounding
    /// the displayed stand-alone legs and individual fees.
    pub npv: T,
}

#[derive(Default)]
struct Sum {
    main: Wide,
    residual: Wide,
}
impl Sum {
    fn add(&mut self, x: Wide) {
        let y = self.main + x;
        self.residual = self.residual
            + if self.main.exp2 >= x.exp2 {
                (self.main - y) + x
            } else {
                (x - y) + self.main
            };
        self.main = y;
    }
    fn value(self) -> Wide {
        self.main + self.residual
    }
}

fn total<T: Real, const N: usize>(terms: &[(Wide, [T; N])]) -> Result<T> {
    let v = sum_products(terms);
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(EnergyError::InvalidValue)
}

impl<T: Real> DatedEnergySwap<T> {
    /// Discount every entitled fee on its own invoice-currency curve, then
    /// translate its PV at the NPV date. The discount callback selects the
    /// curve/clock for the supplied invoice currency; unused markets need not exist.
    pub fn price_with_fees<'a>(
        &self,
        m: &EnergyMarket<'_, T>,
        dates: SwapValuationDates,
        fees: &[EnergySwapFee<T>],
        mut discount: impl FnMut(&str) -> Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
        mut fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T>,
    ) -> Result<CostedEnergySwapValue<T>>
    where
        T: 'a,
    {
        TapeScope::rollback_on_err(|| {
            let mut terms = Vec::new();
            let swap = self.price_with_pv_terms(m, dates, &mut fx, &mut terms)?;
            let first_fee = terms.len();
            let mut reports = Vec::new();
            for (fee_index, fee) in fees.iter().enumerate() {
                if !label(&fee.label) || !label(&fee.quote_currency) {
                    return Err(EnergyError::InvalidTerms);
                }
                let invoice = fee
                    .invoice
                    .as_ref()
                    .map_or(fee.quote_currency.as_str(), |v| v.currency.as_str());
                if let Some(conv) = &fee.invoice {
                    if !label(invoice) || invoice == fee.quote_currency {
                        return Err(EnergyError::InvalidFx);
                    }
                    let date = match conv.fx {
                        EnergyFeeFx::Fixing(date) => date,
                        EnergyFeeFx::Booked { date, rate } => {
                            if !rate.is_finite() || rate <= 0. {
                                return Err(EnergyError::InvalidFx);
                            }
                            date
                        }
                    };
                    if date > fee.payment_date {
                        return Err(EnergyError::InvalidTerms);
                    }
                }
                let (q, scale) = match fee.basis {
                    EnergySwapFeeBasis::Flat(amount) => (amount, Wide::from_f64(1.)),
                    EnergySwapFeeBasis::PerUnit { rate, unit, period } => {
                        let periods = self.periods();
                        let selected = match period {
                            None => periods,
                            Some(i) => std::slice::from_ref(
                                periods.get(i).ok_or(EnergyError::InvalidTerms)?,
                            ),
                        };
                        let mut sum = Sum::default();
                        for p in selected {
                            sum.add(
                                Wide::from_f64(p.quantity)
                                    * StandardCommodityUnit::from(p.unit).units_in(unit)?,
                            );
                        }
                        (rate, sum.value())
                    }
                };
                if !q.all_lanes_finite() {
                    return Err(EnergyError::InvalidValue);
                }
                if !dates.entitled(fee.payment_date) {
                    continue;
                }
                if matches!(fee.invoice.as_ref().map(|c|c.fx),Some(EnergyFeeFx::Booked{date,..}) if date>m.as_of)
                {
                    return Err(EnergyError::InvalidTerms);
                }
                let (mut x, mut df, mut report) = (T::one(), T::one(), T::one());
                if q.val() != 0. || q.has_nonzero_derivative_lanes() {
                    if let Some(conv) = &fee.invoice {
                        x = match conv.fx {
                            EnergyFeeFx::Booked { rate, .. } => T::from_f64(rate),
                            EnergyFeeFx::Fixing(date) => exchange_rate(
                                &mut fx,
                                &fee.quote_currency,
                                invoice,
                                date,
                                EnergyFxUse::Fixing,
                            )?,
                        };
                    }
                    let (curve, clock) = discount(invoice).ok_or(EnergyError::MissingMarket)?;
                    if !dates.valid(m.as_of, curve.reference_date()) {
                        return Err(EnergyError::InvalidTerms);
                    }
                    df =
                        CashflowDiscount::new(curve, clock, dates.npv_date)?.at(fee.payment_date)?;
                    report = exchange_rate(
                        &mut fx,
                        invoice,
                        m.report_currency,
                        dates.npv_date,
                        EnergyFxUse::Reporting,
                    )?;
                }
                let row = (-scale, [q, x, df, report]);
                reports.push(EnergyFeePayment {
                    fee_index,
                    label: fee.label.clone(),
                    payment_date: fee.payment_date,
                    quote_currency: fee.quote_currency.clone(),
                    invoice_currency: invoice.to_owned(),
                    quoted_cash: total(&[(-scale, [q])])?,
                    invoice_cash: total(&[(-scale, [q, x])])?,
                    local_pv: total(&[(-scale, [q, x, df])])?,
                    reporting_pv: total(std::slice::from_ref(&row))?,
                });
                terms.push(row);
            }
            let npv = if first_fee == terms.len() {
                swap.npv
            } else {
                total(&terms)?
            };
            Ok(CostedEnergySwapValue {
                swap,
                fees: reports,
                fee_pv: total(&terms[first_fee..])?,
                npv,
            })
        })
    }
}
