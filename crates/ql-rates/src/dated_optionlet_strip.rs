//! Dense, fixed-strike optionlet stripping on nested cap/floor legs.
use crate::{OptionletError, OptionletModel};
use ql_ad::ScaledJetCoeff as Wide;
use ql_time::Date;
use ql_vol::gaussian_exposure::CashSum;
use thiserror::Error;

/// A live, unit-notional fixing. Expiry is on the option volatility clock;
/// accrual belongs to the coupon and discount is the payment-date factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedStripPeriod {
    pub fixing: Date,
    pub payment: Date,
    pub expiry: f64,
    pub accrual: f64,
    pub forward: f64,
    pub discount: f64,
}

impl DatedStripPeriod {
    pub(crate) fn valid_after(&self, previous: Option<&Self>) -> bool {
        self.payment >= self.fixing
            && self.forward.is_finite()
            && [
                self.expiry,
                self.accrual,
                self.discount,
                self.accrual * self.discount,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
            && previous.is_none_or(|p| {
                p.fixing < self.fixing && p.expiry < self.expiry && p.payment <= self.payment
            })
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrippedOptionlet {
    pub period: DatedStripPeriod,
    pub volatility: f64,
    /// Discounted price of this marginal optionlet, on the requested side.
    pub optionlet_pv: f64,
    /// Unit-notional cap/floor price for the prefix ending at this optionlet.
    pub market_pv: f64,
}

#[derive(Debug, PartialEq, Error)]
pub enum OptionletStripError {
    #[error("expected one term volatility per prefix of a nonempty optionlet ladder")]
    InvalidLadder,
    #[error("invalid dated optionlet at period {0}")]
    InvalidPeriod(usize),
    #[error("invalid term volatility at period {0}")]
    InvalidQuote(usize),
    #[error("negative marginal time value at period {0}")]
    NegativeTimeValue(usize),
    #[error("optionlet price is insensitive to a positive volatility at period {0}")]
    Unidentifiable(usize),
    #[error("unrepresentable cap/floor price at period {0}")]
    InvalidPrice(usize),
    #[error(transparent)]
    Model(#[from] OptionletError),
}

#[derive(Clone, Copy)]
pub(crate) struct StripLeg {
    forward: f64,
    strike: f64,
    expiry: f64,
    weight: Wide,
    value: Wide,
    vega: Wide,
}

impl StripLeg {
    pub fn new(
        model: OptionletModel,
        forward: f64,
        strike: f64,
        expiry: f64,
        weight: Wide,
        vol: f64,
    ) -> Result<Self, OptionletError> {
        let (value, vega) = model.time_value_and_vega(forward, strike, expiry, vol)?;
        Ok(Self {
            forward,
            strike,
            expiry,
            weight,
            value,
            vega,
        })
    }

    pub fn time_value(self) -> Wide {
        self.weight * self.value
    }

    pub fn pv(self, call: bool) -> Wide {
        let gap = Wide::from_f64(self.forward) - Wide::from_f64(self.strike);
        let intrinsic = if call { gap } else { -gap };
        let value = if intrinsic.hi > 0. {
            intrinsic + self.value
        } else {
            self.value
        };
        self.weight * value
    }

    pub fn revalue(
        &mut self,
        model: OptionletModel,
        previous: f64,
        flat: f64,
    ) -> Result<Wide, OptionletError> {
        Ok(self.weight * self.revalue_unit(model, previous, flat)?)
    }

    fn revalue_unit(
        &mut self,
        model: OptionletModel,
        previous: f64,
        flat: f64,
    ) -> Result<Wide, OptionletError> {
        if flat == previous {
            return Ok(Wide::ZERO);
        }
        let mark = |v| model.time_value_and_vega(self.forward, self.strike, self.expiry, v);
        let (price, slope) = mark(flat)?;
        let dv = flat - previous;
        // Nearby prices share most of their significant digits. Integrate the
        // annual vega with Simpson's rule only while the slope also varies
        // slowly. Far in the tail a small quote change can move it rapidly.
        let change = if dv.abs() <= 2e-4 * flat.max(previous)
            && !slope.is_zero()
            && ((slope - self.vega) / (slope + self.vega)).to_f64().abs() < 0.002
        {
            let (_, mid) = mark(previous.midpoint(flat))?;
            (self.vega + mid * 4. + slope) * dv / 6.
        } else {
            price - self.value
        };
        (self.value, self.vega) = (price, slope);
        Ok(change)
    }
}

// All increments of a rising quote and all vegas have one sign. Keep
// central products in a compensated sum. Negative changes may cancel
// the whole new pillar, so retain their extra precision.
enum PrefixSum {
    Ordinary(CashSum<f64>),
    Extended(Wide),
}
impl PrefixSum {
    fn new() -> Self {
        Self::Ordinary(CashSum::new(0.))
    }

    fn add(&mut self, w: Wide, x: Wide) {
        // Products below 2^960 leave room for a 64-bit count of terms.
        if let Self::Ordinary(total) = self
            && x.hi >= 0.
            && (-500..=480).contains(&w.exp2)
            && (-500..=480).contains(&x.exp2)
        {
            total.add(w.to_f64() * x.to_f64());
        } else {
            *self = Self::Extended(self.value() + w * x);
        }
    }

    fn value(&self) -> Wide {
        match *self {
            Self::Ordinary(s) => Wide::from_f64(s.value()),
            Self::Extended(w) => w,
        }
    }
}

pub(crate) struct StripPillar {
    pub volatility: f64,
    pub optionlet_pv: f64,
    pub market_pv: f64,
    pub quote_vega: Wide,
    pub pillar_vega: Wide,
}

// A new caplet's time value is its flat-vol premium plus the change in
// each preceding OTM premium. Intrinsic value cancels by put-call parity.
pub(crate) struct NestedStrip {
    model: OptionletModel,
    legs: Vec<StripLeg>,
    previous: f64,
    market: Wide,
    quote_vega: Wide,
}

impl NestedStrip {
    pub fn new(model: OptionletModel, n: usize) -> Self {
        Self {
            model,
            legs: Vec::with_capacity(n),
            previous: 0.,
            market: Wide::ZERO,
            quote_vega: Wide::ZERO,
        }
    }

    pub fn push<const QUOTE_RISK: bool>(
        &mut self,
        forward: f64,
        strike: f64,
        expiry: f64,
        weight: Wide,
        call: bool,
        flat: f64,
    ) -> Result<StripPillar, OptionletStripError> {
        use OptionletStripError::*;
        let i = self.legs.len();
        let mut change = PrefixSum::new();
        if flat != self.previous {
            let mut vega = PrefixSum::new();
            for leg in &mut self.legs {
                change.add(
                    leg.weight,
                    leg.revalue_unit(self.model, self.previous, flat)?,
                );
                if QUOTE_RISK {
                    vega.add(leg.weight, leg.vega);
                }
            }
            self.quote_vega = vega.value();
        }
        let change = change.value();
        let leg = StripLeg::new(self.model, forward, strike, expiry, weight, flat)?;
        self.legs.push(leg);
        self.previous = flat;
        if QUOTE_RISK {
            self.quote_vega = self.quote_vega + weight * leg.vega;
        }
        let marginal = leg.value + change / weight;
        if !marginal.hi.is_finite() {
            return Err(InvalidPrice(i));
        }
        if marginal.hi < 0. {
            return Err(NegativeTimeValue(i));
        }
        // A rounded zero in both unit and cash coordinates cannot identify
        // a positive input quote. A genuine zero marginal volatility is valid.
        if expiry > 0.
            && flat > 0.
            && leg.value.to_f64() == 0.
            && marginal.to_f64() == 0.
            && (marginal * weight).to_f64() == 0.
        {
            return Err(Unidentifiable(i));
        }
        // The first quote and a flat prefix already solve the equation.
        // In Black, keep the same checks for a saturated or zero strike.
        let interior = match self.model {
            OptionletModel::Normal => true,
            OptionletModel::ShiftedLognormal { shift } => {
                leg.value.to_f64() < forward.min(strike) + shift
            }
        };
        let volatility = if expiry == 0. || (change.is_zero() && interior) {
            flat
        } else {
            self.model
                .implied_from_time_value(forward, strike, expiry, marginal)?
        };
        let pillar_vega = if !QUOTE_RISK {
            Wide::ZERO
        } else if volatility == flat {
            weight * leg.vega
        } else {
            weight
                * self
                    .model
                    .time_value_and_vega(forward, strike, expiry, volatility)?
                    .1
        };
        let pv = StripLeg {
            value: marginal,
            ..leg
        }
        .pv(call);
        self.market = self.market + pv;
        let (optionlet_pv, market_pv) = (pv.to_f64(), self.market.to_f64());
        if !optionlet_pv.is_finite() || !market_pv.is_finite() {
            return Err(InvalidPrice(i));
        }
        Ok(StripPillar {
            volatility,
            optionlet_pv,
            market_pv,
            quote_vega: self.quote_vega,
            pillar_vega,
        })
    }
}

/// Quote i applies its flat annual volatility to exactly periods 0..=i. The
/// caller must verify that its market legs have these identical prefixes and
/// remove any excluded first reset *before* passing the periods. A gap in a
/// sparse maturity grid requires an interpolation assumption, not a second
/// volatility assigned to the same marginal price.
pub fn strip_dated_optionlets(
    model: OptionletModel<f64>,
    periods: &[DatedStripPeriod],
    term_vols: &[f64],
    strike: f64,
    call: bool,
) -> Result<Vec<StrippedOptionlet>, OptionletStripError> {
    use OptionletStripError::*;
    if periods.is_empty() || periods.len() != term_vols.len() {
        return Err(InvalidLadder);
    }
    let mut rows = Vec::with_capacity(periods.len());
    let mut strip = NestedStrip::new(model, periods.len());
    for (i, (&p, &vol)) in periods.iter().zip(term_vols).enumerate() {
        if !p.valid_after(periods[..i].last()) {
            return Err(InvalidPeriod(i));
        }
        if !vol.is_finite() || vol < 0. {
            return Err(InvalidQuote(i));
        }

        let pillar = strip.push::<false>(
            p.forward,
            strike,
            p.expiry,
            Wide::from_f64(p.accrual) * p.discount,
            call,
            vol,
        )?;
        rows.push(StrippedOptionlet {
            period: p,
            volatility: pillar.volatility,
            optionlet_pv: pillar.optionlet_pv,
            market_pv: pillar.market_pv,
        });
    }
    Ok(rows)
}
