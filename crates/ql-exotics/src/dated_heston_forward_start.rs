//! Forward-start price-index options with dated fixings and delayed settlement.
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{
    DatedEquityIndex, DatedEquityMarketError, EquityDiscountCurve, EquityFixings, EquityReturnType,
    OptionType,
};
use ql_models::{
    ForwardStartError, ForwardStartIntegration, ForwardStartPrice, ForwardStartUnits,
    HestonForwardStart, HestonParams,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct DatedHestonForwardStart {
    index: DatedEquityIndex,
    reset: Date,
    expiry: Date,
    payment: Date,
    k: f64,
    notional: f64,
    side: OptionType,
    units: ForwardStartUnits,
}

pub struct HestonEquityMarket<'a> {
    pub spot: f64,
    /// As-of variance and future risk-neutral dynamics.
    pub params: HestonParams<f64>,
    pub model_clock: &'a DayCounter,
    pub funding: &'a EquityDiscountCurve,
    pub dividends: &'a EquityDiscountCurve,
}

#[derive(Debug, Error)]
pub enum DatedForwardStartError {
    #[error("invalid index, dates, terms or market clock")]
    InvalidTerms,
    #[error("missing observed equity level at {0}")]
    MissingFixing(Date),
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Engine(#[from] ForwardStartError),
}
type Result<T> = std::result::Result<T, DatedForwardStartError>;

impl HestonEquityMarket<'_> {
    pub(super) fn carry(&self, start: Date, end: Date) -> Result<(f64, f64, f64)> {
        Ok(crate::discount_carry(
            self.funding,
            self.dividends,
            start,
            end,
        )?)
    }

    pub(super) fn observation(
        &self,
        as_of: Date,
        date: Date,
        history: &EquityFixings,
    ) -> Result<f64> {
        history
            .get(date)
            .or_else(|| {
                (date == as_of && self.spot.is_finite() && self.spot > 0.).then_some(self.spot)
            })
            .ok_or(DatedForwardStartError::MissingFixing(date))
    }

    pub(super) fn live_interval(
        &self,
        as_of: Date,
        reset: Date,
        expiry: Date,
        k: f64,
    ) -> Result<(HestonForwardStart, f64)> {
        let start = reset.max(as_of);
        let t = self.model_clock.year_fraction(as_of, start, None, None);
        let horizon = self.model_clock.year_fraction(as_of, expiry, None, None);
        if (start == as_of && t != 0.)
            || (start > as_of && t <= 0.)
            || (expiry > start && horizon <= t)
        {
            return Err(DatedForwardStartError::InvalidTerms);
        }
        let terms = HestonForwardStart {
            spot: self.spot,
            moneyness: k,
            reset_time: t,
            expiry_time: horizon,
            discount_reset: self.funding.relative_discount(as_of, start)?,
            discount_expiry: self.funding.relative_discount(as_of, expiry)?,
            dividend_discount_reset: self.dividends.relative_discount(as_of, start)?,
            dividend_discount_expiry: self.dividends.relative_discount(as_of, expiry)?,
        };
        let growth = self.dividends.log_discount_change(start, expiry)?
            - self.funding.log_discount_change(start, expiry)?;
        Ok((terms, growth))
    }
}

pub(super) fn per_unit(
    mut integration: ForwardStartIntegration,
    scale: Wide,
) -> Result<ForwardStartIntegration> {
    if !scale.hi.is_finite() || scale.hi <= 0. {
        return Err(ForwardStartError::Numerical.into());
    }
    if !integration.abs_tolerance.is_finite() || integration.abs_tolerance <= 0. {
        return Err(ForwardStartError::InvalidInput.into());
    }
    integration.abs_tolerance = (Wide::from_f64(integration.abs_tolerance) / scale)
        .to_f64()
        .clamp(f64::from_bits(1), f64::MAX);
    Ok(integration)
}

impl DatedHestonForwardStart {
    pub fn new(
        index: DatedEquityIndex,
        dates: (Date, Date, Date),
        moneyness: f64,
        notional: f64,
        side: OptionType,
        units: ForwardStartUnits,
    ) -> Result<Self> {
        let (reset, expiry, payment) = dates;
        if index.return_type() != EquityReturnType::Price
            || reset > expiry
            || expiry > payment
            || !index.is_valid_fixing_date(reset)
            || !index.is_valid_fixing_date(expiry)
            || !(moneyness.is_finite() && moneyness > 0. && notional.is_finite() && notional > 0.)
        {
            return Err(DatedForwardStartError::InvalidTerms);
        }
        Ok(Self {
            index,
            reset,
            expiry,
            payment,
            k: moneyness,
            notional,
            side,
            units,
        })
    }

    /// Use a published fixing on today's observation date if available,
    /// otherwise use today's spot. Never replace a past fixing with a spot.
    /// The absolute tolerance and returned estimate are in total contract units.
    pub fn price(
        &self,
        as_of: Date,
        market: &HestonEquityMarket<'_>,
        history: &EquityFixings,
        include_payment_today: bool,
        integration: ForwardStartIntegration,
    ) -> Result<ForwardStartPrice> {
        let cash = |price: f64| {
            if price.is_finite() {
                Ok(ForwardStartPrice {
                    price,
                    estimated_error: 0.,
                    evaluations: 0,
                })
            } else {
                Err(ForwardStartError::Numerical.into())
            }
        };
        if self.payment < as_of || (self.payment == as_of && !include_payment_today) {
            return cash(0.);
        }
        if history.index() != &self.index {
            return Err(DatedForwardStartError::InvalidTerms);
        }
        let observed = |date| market.observation(as_of, date, history);
        let call = self.side.is_call();
        if self.expiry <= as_of {
            let reset = observed(self.reset)?;
            let expiry = observed(self.expiry)?;
            let delta = Wide::from_f64(expiry) - Wide::from_f64(self.k) * reset;
            let payoff = match self.units {
                ForwardStartUnits::Currency => delta,
                ForwardStartUnits::Ratio => delta / reset,
            };
            let df = if as_of == self.payment {
                1.
            } else {
                market.funding.relative_discount(as_of, self.payment)?
            };
            let value = (payoff * df * self.notional).to_f64();
            return cash((if call { value } else { -value }).max(0.));
        }
        let anchor = if self.reset <= as_of {
            Some(observed(self.reset)?)
        } else {
            None
        };
        let scale = Wide::from_f64(self.notional)
            * market
                .funding
                .relative_discount(self.expiry, self.payment)?;
        let (leg, growth) = market.live_interval(as_of, self.reset, self.expiry, self.k)?;
        let mut v = leg.price_with_reset_and_log_carry(
            &market.params,
            self.units,
            call,
            anchor,
            Some(growth),
            per_unit(integration, scale)?,
        )?;
        v.price = (scale * v.price).to_f64();
        v.estimated_error = (scale * v.estimated_error).to_f64();
        if !(v.price.is_finite() && v.estimated_error.is_finite()) {
            return Err(ForwardStartError::Numerical.into());
        }
        if v.estimated_error
            > integration
                .rel_tolerance
                .mul_add(v.price.abs(), integration.abs_tolerance)
        {
            return Err(ForwardStartError::NoConvergence.into());
        }
        Ok(v)
    }
}
