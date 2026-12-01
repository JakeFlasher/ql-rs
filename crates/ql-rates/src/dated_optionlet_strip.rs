//! Dense, fixed-strike optionlet stripping on nested cap/floor legs.
use crate::{OptionletError, OptionletModel};
use ql_time::Date;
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
    let mut previous_units = vec![0.; periods.len()];
    let mut intrinsic_pv = 0.;
    for (i, (&p, &vol)) in periods.iter().zip(term_vols).enumerate() {
        let a = p.accrual * p.discount;
        if p.payment < p.fixing
            || !p.forward.is_finite()
            || ![p.expiry, p.accrual, p.discount, a]
                .iter()
                .all(|&v| v.is_finite() && v > 0.)
            || i > 0
                && (periods[i - 1].fixing >= p.fixing
                    || periods[i - 1].expiry >= p.expiry
                    || periods[i - 1].payment > p.payment)
        {
            return Err(InvalidPeriod(i));
        }
        if !vol.is_finite() || vol < 0. {
            return Err(InvalidQuote(i));
        }

        // By put-call parity, extrinsic value is the OTM option price. Difference
        // paired prices before summing; subtracting total cap PVs would erase
        // small but identifiable time values and their quote dependence.
        let mut prefix_time_pv = 0.;
        let mut earlier_change = 0.;
        for (j, q) in periods[..=i].iter().enumerate() {
            let unit = model.unit_price(q.forward, strike, q.expiry, vol, q.forward <= strike)?;
            let annuity = q.accrual * q.discount;
            prefix_time_pv = unit.mul_add(annuity, prefix_time_pv);
            if j < i {
                earlier_change = (unit - previous_units[j]).mul_add(annuity, earlier_change);
            }
            previous_units[j] = unit;
        }
        let marginal_time = previous_units[i] + earlier_change / a;
        if !marginal_time.is_finite() {
            return Err(InvalidPrice(i));
        }
        if marginal_time < 0. {
            return Err(NegativeTimeValue(i));
        }
        if marginal_time == 0. && previous_units[i] == 0. && vol > 0. {
            return Err(Unidentifiable(i));
        }
        let volatility = model.implied_vol(
            p.forward,
            strike,
            p.expiry,
            marginal_time,
            p.forward <= strike,
        )?;
        let intrinsic = if call {
            p.forward - strike
        } else {
            strike - p.forward
        }
        .max(0.);
        intrinsic_pv = intrinsic.mul_add(a, intrinsic_pv);
        let optionlet_pv = (intrinsic + marginal_time) * a;
        let market_pv = intrinsic_pv + prefix_time_pv;
        if !optionlet_pv.is_finite() || !market_pv.is_finite() {
            return Err(InvalidPrice(i));
        }
        rows.push(StrippedOptionlet {
            period: p,
            volatility,
            optionlet_pv,
            market_pv,
        });
    }
    Ok(rows)
}
