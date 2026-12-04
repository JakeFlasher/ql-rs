//! Single-payment valuation of hard mountain contracts on joint equity paths.
use crate::{
    DatedMountain, HimalayaReference, MountainError, MountainPayoff, MountainState, MountainToday,
};
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{
    DatedEquityMarketError, EquityDiscountCurve, EquityFixings, SwapValuationDates,
};
use ql_mc::{
    DatedLognormalPath, EquityPathError, EquityPathEstimate, EquityPathScenario, EquitySamplingPlan,
};
use ql_time::Date;

#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MountainPricingError {
    #[error("inconsistent valuation dates")]
    Dates,
    #[error("missing payment discount curve")]
    Discount,
    #[error("missing or mismatched equity path market")]
    Market,
    #[error(transparent)]
    Contract(#[from] MountainError),
    #[error(transparent)]
    Curve(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Path(#[from] EquityPathError),
}
type Result<T> = std::result::Result<T, MountainPricingError>;

#[derive(Clone, Copy, Debug)]
pub struct MountainValuation<'a> {
    pub as_of: Date,
    pub dates: SwapValuationDates,
    /// Required for nonzero cash reported on a date other than payment.
    pub discount: Option<&'a EquityDiscountCurve>,
    /// Not consulted for cash already fixed or outside settlement entitlement.
    pub paths: Option<&'a DatedLognormalPath>,
}
impl MountainValuation<'_> {
    fn entitled(&self, pay: Date) -> Result<bool> {
        if self.dates.settlement < self.as_of {
            return Err(MountainPricingError::Dates);
        }
        Ok(self.dates.entitled(pay))
    }
    fn discount(&self, pay: Date) -> Result<Wide> {
        let report = self.dates.npv_date;
        if pay == report {
            return Ok(Wide::from_f64(1.));
        }
        let curve = self.discount.ok_or(MountainPricingError::Discount)?;
        if !self.dates.valid(self.as_of, curve.reference_date()) {
            return Err(MountainPricingError::Dates);
        }
        let log = if report < pay {
            curve.log_discount_change(report, pay)?
        } else {
            -curve.log_discount_change(pay, report)?
        };
        Ok(Wide::from_log_product(1., log))
    }
}

impl DatedMountain {
    /// Resolve already published marks, then value only the remaining payment.
    pub fn price<'s>(
        &self,
        valuation: MountainValuation<'_>,
        today: MountainToday,
        histories: &[EquityFixings],
        sampling: impl Into<EquitySamplingPlan<'s>>,
    ) -> Result<EquityPathEstimate> {
        if !valuation.entitled(self.payment_date())? {
            return Ok(EquityPathEstimate::exact(0.)?);
        }
        self.resolve(valuation.as_of, true, today, histories)?
            .price(valuation, sampling)
    }
}

/// A seasoned payoff bound to ordered equity identities, units and fixing
/// slots in a market grid. Extra market rows are not contractual observations.
#[derive(Clone, Debug)]
pub struct MountainProjection<'trade, 'market> {
    market: &'market DatedLognormalPath,
    start: MountainState<'trade>,
    fixing_ends: Vec<(Date, usize)>,
    assets: usize,
    entries: usize,
}
impl<'trade> MountainState<'trade> {
    pub fn projection<'m>(
        &self,
        paths: &'m DatedLognormalPath,
    ) -> Result<MountainProjection<'trade, 'm>> {
        let book = self.contract().assets();
        if self.as_of() != paths.as_of()
            || paths.assets().len() != book.len()
            || !book
                .iter()
                .zip(paths.assets())
                .all(|(a, (id, unit))| a.index == *id && a.quote_unit == *unit)
        {
            return Err(MountainPricingError::Market);
        }
        let mut start = self.clone();
        start.start_projection(paths.spots())?;
        let mut fixing_ends = Vec::with_capacity(start.remaining_dates().len());
        for &date in start.remaining_dates() {
            let end = match paths.dates().binary_search(&date) {
                Ok(i) => i + 1,
                Err(0) if date == self.as_of() => 0,
                Err(_) => return Err(MountainPricingError::Market),
            };
            fixing_ends.push((date, end));
        }
        let entries = paths
            .dates()
            .len()
            .checked_mul(book.len())
            .ok_or(MountainPricingError::Market)?;
        Ok(MountainProjection {
            market: paths,
            start,
            fixing_ends,
            assets: book.len(),
            entries,
        })
    }

    pub fn price<'s>(
        &self,
        v: MountainValuation<'_>,
        sampling: impl Into<EquitySamplingPlan<'s>>,
    ) -> Result<EquityPathEstimate> {
        if v.as_of != self.as_of() {
            return Err(MountainPricingError::Dates);
        }
        let pay = self.contract().payment_date();
        if !v.entitled(pay)? || self.fixed_cash() == Some(0.) {
            return Ok(EquityPathEstimate::exact(0.)?);
        }
        let df = v.discount(pay)?;
        let pv = |x: f64| if x == 0. { 0. } else { (df * x).to_f64() };
        if let Some(cash) = self.fixed_cash() {
            return Ok(EquityPathEstimate::exact(pv(cash))?);
        }
        let paths = v.paths.ok_or(MountainPricingError::Market)?;
        let payoff = self.projection(paths)?;
        paths.estimate_scenarios(sampling, |s| Ok(pv(payoff.scenario_cash(s)?)))
    }
}
impl MountainProjection<'_, '_> {
    /// Undiscounted cash on the bound market's time-major log-increment rows.
    pub fn cash(&self, increments: &[f64]) -> Result<f64> {
        self.replay(increments, None)
    }
    /// Cash on a joint process, using its unrounded pairwise drift/shock
    /// contrasts rather than breaking artificial ties between rounded marks.
    pub fn scenario_cash(&self, s: EquityPathScenario<'_>) -> Result<f64> {
        if !std::ptr::eq(self.market, s.market()) {
            return Err(MountainPricingError::Market);
        }
        self.replay(s.increments(), Some(s))
    }
    fn replay(&self, increments: &[f64], scenario: Option<EquityPathScenario<'_>>) -> Result<f64> {
        if increments.len() != self.entries {
            return Err(MountainError::Path.into());
        }
        let mut st = self.start.clone();
        let mut from = 0;
        let mut anchor = 0;
        let prev = matches!(
            st.contract().payoff(),
            MountainPayoff::HimalayaReturn {
                reference: HimalayaReference::Previous,
                ..
            }
        );
        let mut combined = Vec::new();
        for &(date, end) in &self.fixing_ends {
            let rows = &increments[self.assets * from..self.assets * end];
            let step = if end - from == 1 {
                rows
            } else {
                combined.resize(self.assets, 0.);
                for (i, s) in combined.iter_mut().enumerate() {
                    *s = rows
                        .chunks_exact(self.assets)
                        .fold(Wide::ZERO, |a, row| a + Wide::from_f64(row[i]))
                        .to_f64();
                }
                &combined
            };
            if let Some(s) = scenario {
                let base = if prev { from } else { anchor };
                let contrast = |i, j| {
                    s.log_contrast(base..end, i, j)
                        .expect("bound observation slots and asset indices")
                };
                st.observe_step(date, step, Some(&contrast))?;
            } else {
                st.observe_log_step(date, step)?;
            }
            if date == st.contract().anchor_date() {
                anchor = end;
            }
            from = end;
        }
        st.fixed_cash().ok_or(MountainError::Path.into())
    }
}
