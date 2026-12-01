//! European single-name option on a running-spread CDS. Exercise precedes the first coupon.
use crate::{
    CreditError, DatedCds, IsdaDiscount, ProtectionSide, SurvivalProbabilityCurve,
    black_cds_option_price, price_dated_isda_cds,
};
use ql_ad::Real;
use ql_time::Date;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedCdsOption<T: Real = f64> {
    pub exercise: Date,
    pub side: ProtectionSide,
    pub notional: f64,
    /// Fractional annual running spread of the underlying, not basis points.
    pub strike: T,
    pub volatility: T,
    pub recovery: T,
    pub knocks_out: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedCdsOptionValue<T: Real = f64> {
    pub npv: T,
    /// Underlying fair spread before adding front-end protection; absent after expiry.
    pub forward_spread: Option<T>,
    /// Scheduled and default-accrual fee PV per unit spread and unit notional.
    pub risky_annuity: T,
    /// Cash PV, not a spread or PV per unit notional. Zero for a receiver.
    pub front_end_protection_npv: T,
}

pub fn price_dated_cds_option<T: Real>(
    cds: &DatedCds,
    opt: &DatedCdsOption<T>,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> Result<DatedCdsOptionValue<T>, CreditError> {
    let eval = discount.reference_date();
    if (opt.side == ProtectionSide::Seller && !opt.knocks_out)
        || !opt.notional.is_finite()
        || opt.notional <= 0.
        || !opt.recovery.all_lanes_finite()
        || !(0.0..=1.0).contains(&opt.recovery.val())
        || credit.reference_date != eval
        || opt.exercise >= cds.first_payment_date()
        || !opt.strike.all_lanes_finite()
        || opt.strike.val() < 0.
        || !opt.volatility.all_lanes_finite()
        || opt.volatility.val() < 0.
    {
        return Err(CreditError::InvalidInput);
    }
    // Standalone option NPV excludes exercise-date flows on the evaluation
    // date, like QuantLib's default CdsOption entitlement policy.
    if opt.exercise <= eval {
        return Ok(DatedCdsOptionValue {
            npv: T::zero(),
            forward_spread: None,
            risky_annuity: T::zero(),
            front_end_protection_npv: T::zero(),
        });
    }
    let v = price_dated_isda_cds(
        cds,
        ProtectionSide::Buyer,
        opt.notional,
        opt.strike,
        T::zero(),
        opt.recovery,
        discount,
        credit,
    )?;
    let forward = v.fair_spread.ok_or(CreditError::ZeroRiskyAnnuity)?;
    let t = (i64::from(opt.exercise.days()) - i64::from(eval.days())) as f64 / 365.;
    let df = discount.discount_factor(t);
    let pd = credit.default_probability(0., t);
    if !pd.all_lanes_finite()
        || !(0.0..=1.0).contains(&pd.val())
        || !df.all_lanes_finite()
        || df.val() <= 0.
        || forward.val() < 0.
    {
        return Err(CreditError::InvalidInput);
    }
    let payer = opt.side == ProtectionSide::Buyer;
    let notional = T::from_f64(opt.notional);
    let spread_leg = black_cds_option_price(
        forward,
        opt.strike,
        v.risky_annuity,
        opt.volatility,
        T::from_f64(t),
        pd,
        df,
        opt.recovery,
        notional,
        payer,
        true,
    );
    // For a single name the non-knockout payer also receives the default claim
    // to exercise. It is not a shift of the strike or the Black forward.
    let fep = if payer && !opt.knocks_out {
        notional * (T::one() - opt.recovery) * pd * df
    } else {
        T::zero()
    };
    let npv = spread_leg + fep;
    if !npv.all_lanes_finite() || npv.val() < 0. {
        return Err(CreditError::InvalidInput);
    }
    Ok(DatedCdsOptionValue {
        npv,
        forward_spread: Some(forward),
        risky_annuity: v.risky_annuity,
        front_end_protection_npv: fep,
    })
}
