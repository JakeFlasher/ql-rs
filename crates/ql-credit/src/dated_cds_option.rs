//! European single-name options on running-spread and post-Big-Bang fixed-coupon
//! CDS contracts. Exercise precedes both maturity and the first coupon payment.
//! [ISDA, Part B](https://www.isda.org/a/cMtEE/Part-7-%E2%80%93-Single-Name-CDS-Swaption-Standard-Terms-Supplement.pdf#page=8)
//! makes exercise the trade date. Protection starts no earlier than the next
//! calendar day, including when the supplied CDS starts on exercise.
use crate::cds_option::{cash_spread_payoff, exercise_protection};
use crate::{CreditError, DatedCds, IsdaDiscount, ProtectionSide, SurvivalProbabilityCurve};
use ql_ad::{Dual, Real, ScaledJetCoeff, TapeScope, sum_products};
use ql_math::try_brent_solve;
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

/// European single-name swaption on a fixed-coupon CDS. As in ORE's
/// `forwardRiskyAnnuityStrike`, the strike annuity is conditional on survival
/// under its own flat hazard. Here both legs use the supplied ISDA schedule,
/// the exercise upfront requires survival, and the effective strike is unfloored.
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

fn forward_spread_annuity<T: Real>(
    cds: &DatedCds,
    exercise: Date,
    recovery: T,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> Result<(T, T), CreditError> {
    let stepped = cds.start <= exercise;
    let forward_cds;
    let underlying = if stepped {
        // The ISDA leg integrates from the close preceding its step-in date.
        // Leave the exercise date itself to front-end protection.
        let step = Date::from_days(
            exercise
                .days()
                .checked_add(1)
                .ok_or(CreditError::InvalidInput)?,
        );
        forward_cds = DatedCds {
            start: step,
            cash: cds.cash.max(exercise),
            ..cds.clone()
        };
        &forward_cds
    } else {
        cds
    };
    // Both quantities are per unit notional and independent of the strike.
    let v = crate::dated_isda::price_dated_isda_cds_flags(
        underlying,
        ProtectionSide::Buyer,
        1.0,
        T::zero(),
        T::zero(),
        recovery,
        discount,
        credit,
        stepped,
        false,
    )?;
    let forward = v.fair_spread.ok_or(CreditError::ZeroRiskyAnnuity)?;
    if !v.clean_annuity.all_lanes_finite() || v.clean_annuity.val() <= 0.0 {
        return Err(CreditError::ZeroRiskyAnnuity);
    }
    Ok((forward, v.clean_annuity))
}

/// Price a running-spread option. Exercise must precede maturity and the
/// first payment. Protection can start on the next day or later.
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
            || !discount.valid()
            || credit.validate_nodes().is_err()
            || opt.exercise >= cds.first_payment_date().min(cds.maturity())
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
        let (forward, clean_annuity) =
            forward_spread_annuity(cds, opt.exercise, opt.recovery, discount, credit)?;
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
        let spread_leg = cash_spread_payoff(
            forward,
            opt.strike,
            clean_annuity,
            opt.volatility,
            T::from_f64(t),
            payer,
            notional,
        );
        // For a single name the non-knockout payer also receives the default claim
        // to exercise. It is not a shift of the strike or the Black forward.
        let fep = if payer && !opt.knocks_out {
            exercise_protection(notional, opt.recovery, pd, df)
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
        Ok(forward_spread_annuity(cds, exercise, r0, &disc_f64, &c)?.0)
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
        try_brent_solve(
            |lam| Ok(eval_fair_f64(lam.max(0.0))? - k0),
            0.0,
            hi,
            1e-15,
            200,
            |e| CreditError::Solver(e.to_string()),
        )?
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
    let slope = forward_spread_annuity(cds, exercise, Dual::<1>::from_value(r0), &disc_d1, &c_d1)?
        .0
        .d[0];
    if !slope.is_finite() || slope <= 0.0 {
        return Err(CreditError::Solver(
            "non-positive spread sensitivity at strike-implied hazard".into(),
        ));
    }

    let lam = ql_ad::try_ift_lift_1d_fallible(
        lam_star,
        slope,
        |lam| {
            let c = SurvivalProbabilityCurve::try_new(eval, vec![t_pillar], vec![lam])?;
            let err =
                forward_spread_annuity(cds, exercise, recovery, discount, &c)?.0 - strike_spread;
            Ok(if lam_star == 0.0 && err.val() > 0.0 {
                err - err.val()
            } else {
                err
            })
        },
        |_| CreditError::InvalidInput,
    )?;
    if lam.val() < 0.0 {
        return Err(CreditError::InvalidInput);
    }
    Ok(lam)
}

/// Price a [fixed-coupon swaption](DatedFixedCouponCdsOption) with Black-76.
/// A non-knockout payer also receives front-end protection at expiry.
/// The same exercise and step-in rules apply as in [`price_dated_cds_option`].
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
            || opt.exercise >= cds.first_payment_date().min(cds.maturity())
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

        let (forward, forward_risky_annuity) =
            forward_spread_annuity(cds, opt.exercise, opt.recovery, discount, credit)?;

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
        let (_, strike_annuity) =
            forward_spread_annuity(cds, opt.exercise, opt.recovery, discount, &strike_curve)?;
        let q_k_te = strike_curve.survival_probability(t);
        if !q_k_te.all_lanes_finite() || q_k_te.val() <= 0.0 {
            return Err(CreditError::ZeroRiskyAnnuity);
        }
        let forward_risky_annuity_strike = strike_annuity / (df * q_k_te);
        let strike_upfront_fraction =
            (opt.strike_spread - opt.fixed_coupon) * forward_risky_annuity_strike;
        // Cancel the exercise discount and net the two coupon cash amounts
        // before adding the strike. Rounding the upfront first loses tiny strikes.
        let w = ScaledJetCoeff::from_f64;
        let scale = w(1.) / w(q_k_te.val()) / w(forward_risky_annuity.val());
        let adjusted_strike_spread = sum_products(&[
            (scale, [opt.fixed_coupon, q_k_te, forward_risky_annuity]),
            (-scale, [opt.fixed_coupon, q_te, strike_annuity]),
            (scale, [opt.strike_spread, q_te, strike_annuity]),
        ]) / sum_products(&[(scale, [q_k_te, forward_risky_annuity])]);

        let payer = opt.side == ProtectionSide::Buyer;
        let notional = T::from_f64(opt.notional);
        let knockout_npv = cash_spread_payoff(
            forward,
            adjusted_strike_spread,
            forward_risky_annuity,
            opt.volatility,
            T::from_f64(t),
            payer,
            notional,
        );
        let front_end_protection_npv = if payer && !opt.knocks_out {
            exercise_protection(notional, opt.recovery, pd, df)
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
