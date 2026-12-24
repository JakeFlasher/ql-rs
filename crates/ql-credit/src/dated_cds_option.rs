//! European single-name options on running-spread and post-Big-Bang fixed-coupon
//! CDS contracts. Exercise precedes the first coupon.
use crate::{
    CreditError, DatedCds, DatedCdsValue, IsdaDiscount, ProtectionSide, SurvivalProbabilityCurve,
    black_cds_option_price, price_dated_isda_cds,
};
use ql_ad::{Dual, Real, TapeScope};
use ql_math::brent_solve;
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
    /// Clean risky annuity PV per unit spread and unit notional (consistent with `forward_spread`).
    pub risky_annuity: T,
    /// Cash PV, not a spread or PV per unit notional. Zero for a receiver.
    pub front_end_protection_npv: T,
}

/// Post-Big-Bang European single-name swaption on a fixed-coupon CDS (e.g. `100` or
/// `500` bps running coupon) with strike-spread upfront exercise matching ORE's
/// `QuantExt::BlackCdsOptionEngine` (`forwardRiskyAnnuityStrike`) convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedFixedCouponCdsOption<T: Real = f64> {
    pub exercise: Date,
    pub side: ProtectionSide,
    pub notional: f64,
    /// Contractual fixed running coupon of the underlying CDS (fractional annual, e.g. `0.01` or `0.05`).
    pub fixed_coupon: T,
    /// Quoted par spread strike (fractional annual, e.g. `0.015`).
    pub strike_spread: T,
    pub volatility: T,
    pub recovery: T,
    pub knocks_out: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedFixedCouponCdsOptionReport<T: Real = f64> {
    pub npv: T,
    /// Knock-out Black-76 option PV (excluding front-end protection).
    pub knockout_npv: T,
    /// Cash front-end protection PV (`0` for knock-out options or receivers).
    pub front_end_protection_npv: T,
    /// Underlying forward par CDS spread `S_0`; absent on or after expiry.
    pub forward_spread: Option<T>,
    /// Time-`t_0` clean forward risky annuity `A_0` per unit notional and unit spread.
    pub forward_risky_annuity: T,
    /// Forward risky annuity at expiry evaluated on the strike-implied flat hazard curve
    /// (`ORE` `forwardRiskyAnnuityStrike`).
    pub forward_risky_annuity_strike: T,
    /// Effective Black-76 strike spread `K' = C + (P(0, T_e) Q(0, T_e) / A_0) (K - C) A_K^{fwd}`.
    pub adjusted_strike_spread: T,
    /// Exercise upfront cash fraction `(K - C) * A_K^{fwd}` per unit notional at expiry.
    pub strike_upfront_fraction: T,
    /// Strike-implied flat ACT/365F hazard rate `lambda_K`.
    pub strike_implied_hazard: T,
}

#[allow(clippy::too_many_arguments)]
fn price_forward_option_cds<T: Real>(
    cds: &DatedCds,
    exercise: Date,
    notional: f64,
    spread: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> Result<DatedCdsValue<T>, CreditError> {
    if cds.start < exercise {
        // When the underlying CDS starts before option expiry, forward protection
        // entered upon exercise runs strictly from `exercise` onward so pre-expiry
        // default risk is never double-counted with front-end protection.
        let step = Date::from_days(
            exercise
                .days()
                .checked_add(1)
                .ok_or(CreditError::InvalidInput)?,
        );
        let forward_cds = DatedCds {
            start: step,
            cash: cds.cash.max(exercise),
            ..cds.clone()
        };
        crate::dated_isda::price_dated_isda_cds_flags(
            &forward_cds,
            ProtectionSide::Buyer,
            notional,
            spread,
            T::zero(),
            recovery,
            discount,
            credit,
            true,
            false,
        )
    } else {
        price_dated_isda_cds(
            cds,
            ProtectionSide::Buyer,
            notional,
            spread,
            T::zero(),
            recovery,
            discount,
            credit,
        )
    }
}

pub fn price_dated_cds_option<T: Real>(
    cds: &DatedCds,
    opt: &DatedCdsOption<T>,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> Result<DatedCdsOptionValue<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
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
        let v = price_forward_option_cds(
            cds,
            opt.exercise,
            opt.notional,
            opt.strike,
            opt.recovery,
            discount,
            credit,
        )?;
        let forward = v.fair_spread.ok_or(CreditError::ZeroRiskyAnnuity)?;
        let clean_annuity = v.clean_annuity;
        if !clean_annuity.all_lanes_finite() || clean_annuity.val() <= 0.0 {
            return Err(CreditError::ZeroRiskyAnnuity);
        }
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
            clean_annuity,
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
            risky_annuity: clean_annuity,
            front_end_protection_npv: fep,
        })
    })
}

fn solve_strike_flat_hazard<T: Real>(
    cds: &DatedCds,
    exercise: Date,
    strike_spread: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    t_pillar: f64,
) -> Result<T, CreditError> {
    let eval = discount.reference_date();
    let k0 = strike_spread.val();
    let r0 = recovery.val();
    if k0 > 0.0 && r0 >= 1.0 {
        return Err(CreditError::InvalidInput);
    }
    let disc_f64 = discount.map(|x| x.val());
    let eval_fair_f64 = |lam: f64| -> Result<f64, CreditError> {
        let c = SurvivalProbabilityCurve::try_new(eval, vec![t_pillar], vec![lam])?;
        price_forward_option_cds(cds, exercise, 1.0, 0.0, r0, &disc_f64, &c)?
            .fair_spread
            .ok_or(CreditError::ZeroRiskyAnnuity)
    };
    let lam_star = if k0 == 0.0 {
        0.0
    } else {
        let mut hi = (2.0 * k0 / (1.0 - r0).max(1e-6)).max(0.25);
        while eval_fair_f64(hi)? < k0 {
            hi *= 2.0;
            if hi > 1e4 || !hi.is_finite() {
                return Err(CreditError::Solver(
                    "could not bracket flat hazard for CDS swaption strike".into(),
                ));
            }
        }
        let mut f = |lam: f64| eval_fair_f64(lam.max(0.0)).unwrap_or(f64::NAN) - k0;
        brent_solve(&mut f, 0.0, hi, 1e-15, 200).map_err(|e| CreditError::Solver(e.to_string()))?
    };

    if r0 >= 1.0 {
        return Ok(T::zero());
    }
    let disc_d1 = discount.map(|x| Dual::<1>::from_value(x.val()));
    let c_d1 = SurvivalProbabilityCurve::try_new(
        eval,
        vec![t_pillar],
        vec![Dual::<1>::variable(lam_star, 0)],
    )?;
    let slope = price_forward_option_cds(
        cds,
        exercise,
        1.0,
        Dual::<1>::zero(),
        Dual::<1>::from_value(r0),
        &disc_d1,
        &c_d1,
    )?
    .fair_spread
    .ok_or(CreditError::ZeroRiskyAnnuity)?
    .d[0];
    if !slope.is_finite() || slope <= 0.0 {
        return Err(CreditError::Solver(
            "non-positive spread sensitivity at strike-implied hazard".into(),
        ));
    }

    let mut lam = T::from_f64(lam_star);
    let n_ift = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..n_ift {
        let c_t = SurvivalProbabilityCurve::try_new(eval, vec![t_pillar], vec![lam])?;
        let fs = price_forward_option_cds(cds, exercise, 1.0, T::zero(), recovery, discount, &c_t)?
            .fair_spread
            .ok_or(CreditError::ZeroRiskyAnnuity)?;
        let err = fs - strike_spread;
        lam -= err / slope;
        if lam.val() < 0.0 && lam_star == 0.0 {
            lam -= T::from_f64(lam.val());
        }
    }
    if !lam.all_lanes_finite() || lam.val() < 0.0 {
        return Err(CreditError::InvalidInput);
    }
    Ok(lam)
}

/// Price a post-Big-Bang fixed-coupon (`100`/`500` bps) European single-name CDS swaption
/// with upfront strike exercise matching ORE's `QuantExt::BlackCdsOptionEngine`
/// (`forwardRiskyAnnuityStrike`) and exact knock-out vs non-knock-out (`+ FEP`) Black-76
/// valuation in `<T: Real>`.
pub fn try_price_dated_fixed_coupon_cds_option<T: Real>(
    cds: &DatedCds,
    opt: &DatedFixedCouponCdsOption<T>,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> Result<DatedFixedCouponCdsOptionReport<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
        let eval = discount.reference_date();
        if (opt.side == ProtectionSide::Seller && !opt.knocks_out)
            || !opt.notional.is_finite()
            || opt.notional <= 0.0
            || !opt.fixed_coupon.all_lanes_finite()
            || opt.fixed_coupon.val() < 0.0
            || !opt.strike_spread.all_lanes_finite()
            || opt.strike_spread.val() < 0.0
            || !opt.volatility.all_lanes_finite()
            || opt.volatility.val() < 0.0
            || !opt.recovery.all_lanes_finite()
            || !(0.0..=1.0).contains(&opt.recovery.val())
            || credit.reference_date != eval
            || !discount.valid()
            || credit.validate_nodes().is_err()
            || opt.exercise >= cds.first_payment_date()
        {
            return Err(CreditError::InvalidInput);
        }
        if opt.exercise <= eval {
            return Ok(DatedFixedCouponCdsOptionReport {
                npv: T::zero(),
                knockout_npv: T::zero(),
                front_end_protection_npv: T::zero(),
                forward_spread: None,
                forward_risky_annuity: T::zero(),
                forward_risky_annuity_strike: T::zero(),
                adjusted_strike_spread: opt.strike_spread,
                strike_upfront_fraction: T::zero(),
                strike_implied_hazard: T::zero(),
            });
        }

        let v = price_forward_option_cds(
            cds,
            opt.exercise,
            1.0,
            opt.fixed_coupon,
            opt.recovery,
            discount,
            credit,
        )?;
        let forward = v.fair_spread.ok_or(CreditError::ZeroRiskyAnnuity)?;
        let forward_risky_annuity = v.clean_annuity;
        if !forward_risky_annuity.all_lanes_finite() || forward_risky_annuity.val() <= 0.0 {
            return Err(CreditError::ZeroRiskyAnnuity);
        }

        let t = (i64::from(opt.exercise.days()) - i64::from(eval.days())) as f64 / 365.0;
        let df = discount.discount_factor(t);
        let q_te = credit.survival_probability(t);
        let pd = credit.default_probability(0.0, t);
        if !df.all_lanes_finite()
            || df.val() <= 0.0
            || !q_te.all_lanes_finite()
            || q_te.val() <= 0.0
            || !pd.all_lanes_finite()
            || !(0.0..=1.0).contains(&pd.val())
            || forward.val() < 0.0
        {
            return Err(CreditError::InvalidInput);
        }

        let t_pillar =
            ((i64::from(cds.maturity().days()) - i64::from(eval.days())) as f64 / 365.0).max(1.0);
        let strike_implied_hazard = solve_strike_flat_hazard(
            cds,
            opt.exercise,
            opt.strike_spread,
            opt.recovery,
            discount,
            t_pillar,
        )?;
        let strike_curve =
            SurvivalProbabilityCurve::try_new(eval, vec![t_pillar], vec![strike_implied_hazard])?;
        let v_k = price_forward_option_cds(
            cds,
            opt.exercise,
            1.0,
            opt.fixed_coupon,
            opt.recovery,
            discount,
            &strike_curve,
        )?;
        let q_k_te = strike_curve.survival_probability(t);
        if !v_k.clean_annuity.all_lanes_finite()
            || v_k.clean_annuity.val() <= 0.0
            || !q_k_te.all_lanes_finite()
            || q_k_te.val() <= 0.0
        {
            return Err(CreditError::ZeroRiskyAnnuity);
        }
        let forward_risky_annuity_strike = v_k.clean_annuity / (df * q_k_te);
        let strike_upfront_fraction =
            (opt.strike_spread - opt.fixed_coupon) * forward_risky_annuity_strike;
        let adjusted_strike_spread =
            opt.fixed_coupon + (df * q_te * strike_upfront_fraction) / forward_risky_annuity;

        let payer = opt.side == ProtectionSide::Buyer;
        let notional = T::from_f64(opt.notional);
        let knockout_npv = black_cds_option_price(
            forward,
            adjusted_strike_spread,
            forward_risky_annuity,
            opt.volatility,
            T::from_f64(t),
            pd,
            df,
            opt.recovery,
            notional,
            payer,
            true,
        );
        let front_end_protection_npv = if payer && !opt.knocks_out {
            notional * (T::one() - opt.recovery) * pd * df
        } else {
            T::zero()
        };
        let npv = knockout_npv + front_end_protection_npv;
        if ![
            npv,
            knockout_npv,
            front_end_protection_npv,
            forward,
            forward_risky_annuity,
            forward_risky_annuity_strike,
            adjusted_strike_spread,
            strike_upfront_fraction,
            strike_implied_hazard,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || npv.val() < 0.0
            || knockout_npv.val() < 0.0
        {
            return Err(CreditError::InvalidInput);
        }

        Ok(DatedFixedCouponCdsOptionReport {
            npv,
            knockout_npv,
            front_end_protection_npv,
            forward_spread: Some(forward),
            forward_risky_annuity,
            forward_risky_annuity_strike,
            adjusted_strike_spread,
            strike_upfront_fraction,
            strike_implied_hazard,
        })
    })
}
