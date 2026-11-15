//! Finite staged upfront/novation policy grid with an exhaustive oracle and a
//! certified (linear-tape) branch-and-bound path.

use super::*;
use crate::cb_ascot_xva::curve_quote_v14::{
    ConvertibleCurveCouponV14, ConvertibleCurveQuotePullbackV14,
};
use ql_ad::{Dual2, Real};
use ql_time::Date;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Clone, Debug, Default)]
struct PrimitiveNodeV14 {
    mark: f64,
    paid_cash: f64,
    delta: Vec<f64>,
    vega: Vec<(String, f64, f64)>,
    curvature: Vec<(String, f64, f64, f64)>,
}
#[derive(Clone, Debug)]
struct DualPrimitiveNodeV14<const Q: usize> {
    mark: Dual2<Q>,
    paid_cash: Dual2<Q>,
    delta: Vec<Dual2<Q>>,
    vega: Vec<ql_xva::BucketedVegaInputV14<Dual2<Q>>>,
    curvature: Vec<ql_xva::BucketedCurvatureRepricingV14<Dual2<Q>>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleDecisionNodeV14 {
    pub id: String,
    pub parent: Option<usize>,
    pub decision_date: Date,
    pub scenario_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleStagedCompressionV14 {
    pub node: usize,
    pub leg: ConvertibleCompressionLeg,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleStagedNovationV14 {
    pub node: usize,
    pub source_set: String,
    pub source_trade: String,
    pub destination_set: String,
    pub destination_trade: String,
    pub face_per_lot: f64,
    pub lot_choices: Vec<u32>,
    pub execution: ConvertibleHedgeExecutionCost,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleUpfrontHedgeKindV14 {
    EquityOption {
        equity_id: String,
        vol_factor_id: String,
        strike: f64,
        expiry: Date,
        is_call: bool,
    },
    AscotRecall {
        claim_id: String,
        recall_dates: Vec<Date>,
        alternative: usize,
    },
    StandardCouponCds {
        credit_curve: usize,
        running_coupon: f64,
        step_in: Date,
        coupons: Vec<ConvertibleCurveCouponV14>,
        buyer: bool,
        accrued_rebate: f64,
    },
    Irs {
        discount_curve: usize,
        projection_curve: usize,
        fixed_rate: f64,
        fixed: Vec<ConvertibleCurveCouponV14>,
        floating: Vec<ConvertibleCurveCouponV14>,
    },
    Swaption {
        discount_curve: usize,
        projection_curve: usize,
        vol_factor_id: String,
        expiry: Date,
        strike: f64,
        fixed: Vec<ConvertibleCurveCouponV14>,
        floating: Vec<ConvertibleCurveCouponV14>,
        payer: bool,
        settlement: ql_rates::SwaptionSettlement,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleUpfrontHedgeAxisV14 {
    pub id: String,
    pub node: usize,
    pub netting_set_id: String,
    pub currency: ccb::Currency,
    pub instrument: ConvertibleUpfrontHedgeKindV14,
    pub settlement_date: Date,
    pub premium_cash_per_long_unit: f64,
    pub quantity_choices: Vec<i32>,
    pub execution: ConvertibleHedgeExecutionCost,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuoteUnitNodeV14<const Q: usize> {
    pub scenario: usize,
    pub path: usize,
    pub time_index: usize,
    pub mark: Dual2<Q>,
    pub paid_cash: Dual2<Q>,
    pub delta_channels: Vec<Dual2<Q>>,
    pub vega_channels: Vec<ql_xva::BucketedVegaInputV14<Dual2<Q>>>,
    pub curvature_repricing: Vec<ql_xva::BucketedCurvatureRepricingV14<Dual2<Q>>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuoteUnitTapeV14<const Q: usize> {
    pub instrument_id: String,
    pub nodes: Vec<ConvertibleCurveQuoteUnitNodeV14<Q>>,
}

type UpfrontPriceChannelsV14<const Q: usize> = (
    Dual2<Q>,
    Vec<ql_xva::BucketedVegaInputV14<Dual2<Q>>>,
    Vec<ql_xva::BucketedCurvatureRepricingV14<Dual2<Q>>>,
);

/// Price one deterministic unit tape per upfront instrument from the solved
/// quote curves.  Callers that have several scenarios/paths can clone the
/// returned node and set its `(scenario, path, time_index)` coordinates; all
/// scalar lanes remain native `Dual2<Q>` values from the supplied curves.
pub fn price_upfront_hedge_unit_tapes_v14<const Q: usize>(
    market: &ConvertibleCurveQuotePullbackV14<Q>,
    hedges: &[ConvertibleUpfrontHedgeAxisV14],
) -> Result<
    Vec<ConvertibleCurveQuoteUnitTapeV14<Q>>,
    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14,
> {
    use ql_math::distributions::{norm_cdf, norm_pdf};
    use ql_xva::BucketedVolQuoteUnitV14;

    type QuoteError = crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14;

    fn invalid(message: impl Into<String>) -> QuoteError {
        QuoteError::InvalidInput(message.into())
    }

    fn external_quote<const Q: usize>(
        market: &ConvertibleCurveQuotePullbackV14<Q>,
        predicate: impl Fn(&ConvertibleCurveQuoteSlotV14) -> bool,
    ) -> Result<Dual2<Q>, QuoteError> {
        market
            .spec
            .slots
            .iter()
            .position(predicate)
            .and_then(|i| market.curves.external_quotes.get(i).copied())
            .filter(|x| x.all_lanes_finite())
            .ok_or_else(|| invalid("missing or non-finite external quote"))
    }

    fn volatility_quote<const Q: usize>(
        market: &ConvertibleCurveQuotePullbackV14<Q>,
        factor_id: &str,
    ) -> Result<(Dual2<Q>, BucketedVolQuoteUnitV14), QuoteError> {
        let index = market
            .spec
            .slots
            .iter()
            .position(|slot| {
                matches!(
                    slot,
                    ConvertibleCurveQuoteSlotV14::Volatility { factor_id: id, .. }
                        if id == factor_id
                )
            })
            .ok_or_else(|| invalid(format!("missing volatility factor {factor_id}")))?;
        let unit = match &market.spec.slots[index] {
            ConvertibleCurveQuoteSlotV14::Volatility { unit, .. } => *unit,
            _ => unreachable!(),
        };
        let sigma = market
            .curves
            .external_quotes
            .get(index)
            .copied()
            .filter(|x| x.all_lanes_finite())
            .ok_or_else(|| invalid(format!("missing volatility quote {factor_id}")))?;
        if sigma.val < 0.0 {
            return Err(invalid(format!("negative volatility quote {factor_id}")));
        }
        Ok((sigma, unit))
    }

    fn discount_at<const Q: usize>(
        market: &ConvertibleCurveQuotePullbackV14<Q>,
        curve: usize,
        date: Date,
    ) -> Result<Dual2<Q>, QuoteError> {
        let t = ql_time::DayCounter::Act365Fixed.year_fraction(market.spec.as_of, date, None, None);
        if !t.is_finite() {
            return Err(invalid("non-finite discount time"));
        }
        let curve = market
            .curves
            .discount_and_projection
            .get(curve)
            .ok_or(QuoteError::InvalidTriangularOrder)?;
        let df = curve.discount_factor(t);
        if !df.all_lanes_finite() || df.val <= 0.0 {
            return Err(invalid("invalid discount factor"));
        }
        Ok(df)
    }

    fn discount_curve_for_currency<const Q: usize>(
        market: &ConvertibleCurveQuotePullbackV14<Q>,
        currency: ccb::Currency,
    ) -> Result<usize, QuoteError> {
        if market.spec.currency != currency {
            return Err(invalid("hedge currency does not match quote currency"));
        }
        let mut matches = market
            .spec
            .curves
            .iter()
            .enumerate()
            .filter(|(_, block)| {
                matches!(
                    block.role,
                    super::curve_quote_v14::ConvertibleCurveRoleV14::Discount
                )
            })
            .map(|(block, _)| block);
        let block = matches.next().ok_or(QuoteError::InvalidTriangularOrder)?;
        if matches.next().is_some() {
            return Err(invalid("ambiguous discount curves for hedge currency"));
        }
        super::curve_quote_v14::locate_curve_index(&market.spec, block)
    }

    fn alpha<const Q: usize>(
        market: &ConvertibleCurveQuotePullbackV14<Q>,
        coupon: &ConvertibleCurveCouponV14,
    ) -> f64 {
        if coupon.accrual_fraction > 0.0 {
            coupon.accrual_fraction
        } else {
            ql_time::DayCounter::Act365Fixed.year_fraction(
                market.spec.as_of,
                coupon.accrual_end,
                None,
                None,
            ) - ql_time::DayCounter::Act365Fixed.year_fraction(
                market.spec.as_of,
                coupon.accrual_start,
                None,
                None,
            )
        }
    }

    fn european_option<T: Real>(
        forward: T,
        strike: f64,
        sigma: T,
        tau: f64,
        scale: T,
        unit: BucketedVolQuoteUnitV14,
        is_call: bool,
    ) -> Result<(T, T), QuoteError> {
        if !tau.is_finite() || tau <= 0.0 || !strike.is_finite() || strike < 0.0 {
            return Err(invalid("option expiry/strike must be finite and valid"));
        }
        if !forward.all_lanes_finite() || !sigma.all_lanes_finite() || sigma.val() < 0.0 {
            return Err(invalid(
                "option forward/volatility must be finite and non-negative",
            ));
        }
        let sqrt_tau = T::from_f64(tau.sqrt());
        let std_dev = sigma * sqrt_tau;
        let signed_m = if is_call {
            forward - T::from_f64(strike)
        } else {
            T::from_f64(strike) - forward
        };
        let intrinsic = signed_m.max_val(T::zero());
        match unit {
            BucketedVolQuoteUnitV14::DecimalNormal => {
                if std_dev.val().abs() <= 1e-14 {
                    let right_vega = if signed_m.val().abs() <= 1e-14 {
                        scale * sqrt_tau * T::from_f64(0.398_942_280_401_432_7)
                    } else {
                        T::zero()
                    };
                    Ok((scale * intrinsic, right_vega))
                } else {
                    let d = signed_m / std_dev;
                    Ok((
                        scale * (signed_m * norm_cdf(d) + std_dev * norm_pdf(d)),
                        scale * sqrt_tau * norm_pdf(d),
                    ))
                }
            }
            BucketedVolQuoteUnitV14::DecimalLognormal => {
                if strike == 0.0 || std_dev.val().abs() <= 1e-14 {
                    let right_vega = if strike > 0.0
                        && signed_m.val().abs() <= 1e-14
                        && std_dev.val().abs() <= 1e-14
                    {
                        scale
                            * forward.max_val(T::zero())
                            * sqrt_tau
                            * T::from_f64(0.398_942_280_401_432_7)
                    } else {
                        T::zero()
                    };
                    return Ok((scale * intrinsic, right_vega));
                }
                if forward.val() <= 0.0 {
                    return Err(invalid("lognormal forward must be positive"));
                }
                let d1 = ((forward / T::from_f64(strike)).ln()
                    + T::from_f64(0.5) * std_dev * std_dev)
                    / std_dev;
                let d2 = d1 - std_dev;
                let omega = if is_call { 1.0 } else { -1.0 };
                let o = T::from_f64(omega);
                Ok((
                    scale
                        * o
                        * (forward * norm_cdf(o * d1) - T::from_f64(strike) * norm_cdf(o * d2)),
                    scale * forward * sqrt_tau * norm_pdf(d1),
                ))
            }
        }
    }

    let value_for =
        |axis: &ConvertibleUpfrontHedgeAxisV14| -> Result<UpfrontPriceChannelsV14<Q>, QuoteError> {
            let h = &axis.instrument;
            let mut vega_channels = Vec::new();
            let mut curvature_repricing = Vec::new();
            let value = match h {
                ConvertibleUpfrontHedgeKindV14::EquityOption {
                    equity_id,
                    vol_factor_id,
                    strike,
                    expiry,
                    is_call,
                } => {
                    let spot = external_quote(
                        market,
                        |slot| matches!(slot, ConvertibleCurveQuoteSlotV14::Spot { equity_id: id } if id == equity_id),
                    )?;
                    let (sigma, unit) = volatility_quote(market, vol_factor_id)?;
                    let tau = ql_time::DayCounter::Act365Fixed.year_fraction(
                        market.spec.as_of,
                        *expiry,
                        None,
                        None,
                    );
                    if tau <= 0.0 || !tau.is_finite() || !strike.is_finite() || *strike < 0.0 {
                        return Err(invalid("equity option expiry/strike must be valid"));
                    }
                    let discount_curve =
                        discount_curve_for_currency(market, axis.currency.clone())?;
                    let df = discount_at(market, discount_curve, *expiry)?;
                    let forward = spot / df;
                    let (base, cash_vega) =
                        european_option(forward, *strike, sigma, tau, df, unit, *is_call)?;
                    let shock = match unit {
                        BucketedVolQuoteUnitV14::DecimalNormal => Dual2::from_value(0.01),
                        BucketedVolQuoteUnitV14::DecimalLognormal => {
                            Dual2::from_value(0.15) * sigma
                        }
                    };
                    let up_sigma = sigma + shock;
                    let down_sigma = (sigma - shock).max_val(Dual2::from_value(0.0));
                    let up_value =
                        european_option(forward, *strike, up_sigma, tau, df, unit, *is_call)?.0;
                    let down_value =
                        european_option(forward, *strike, down_sigma, tau, df, unit, *is_call)?.0;
                    vega_channels.push(ql_xva::BucketedVegaInputV14 {
                        factor_id: vol_factor_id.clone(),
                        volatility: sigma,
                        cash_vega_per_unit_vol: cash_vega,
                    });
                    curvature_repricing.push(ql_xva::BucketedCurvatureRepricingV14 {
                        factor_id: vol_factor_id.clone(),
                        base_value: base,
                        up_value,
                        down_value,
                    });
                    base
                }
                ConvertibleUpfrontHedgeKindV14::AscotRecall { recall_dates, .. } => {
                    let discount_curve =
                        discount_curve_for_currency(market, axis.currency.clone())?;
                    recall_dates
                        .iter()
                        .try_fold(Dual2::from_value(0.0), |sum, date| {
                            Ok(sum + discount_at(market, discount_curve, *date)?)
                        })?
                }
                ConvertibleUpfrontHedgeKindV14::StandardCouponCds {
                    credit_curve,
                    running_coupon,
                    step_in: _,
                    coupons,
                    buyer,
                    accrued_rebate,
                } => {
                    let credit_block =
                        super::curve_quote_v14::credit_block_index(&market.spec, *credit_curve)?;
                    let (recovery, discount_block) = match &market.spec.curves[credit_block].role {
                        super::curve_quote_v14::ConvertibleCurveRoleV14::Credit {
                            recovery,
                            discount_curve,
                            ..
                        } => (*recovery, *discount_curve),
                        _ => return Err(QuoteError::InvalidTriangularOrder),
                    };
                    let discount_index =
                        super::curve_quote_v14::locate_curve_index(&market.spec, discount_block)?;
                    let discount = market
                        .curves
                        .discount_and_projection
                        .get(discount_index)
                        .ok_or(QuoteError::InvalidTriangularOrder)?;
                    let credit = market
                        .curves
                        .credit
                        .get(*credit_curve)
                        .ok_or(QuoteError::InvalidTriangularOrder)?;
                    let cds = ql_credit::CreditDefaultSwap {
                        side: if *buyer {
                            ql_credit::ProtectionSide::Buyer
                        } else {
                            ql_credit::ProtectionSide::Seller
                        },
                        notional: 1.0,
                        running_spread: *running_coupon,
                        recovery_rate: recovery,
                        payment_times: coupons
                            .iter()
                            .map(|c| {
                                ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.payment_date,
                                    None,
                                    None,
                                )
                            })
                            .collect(),
                        accrual_fractions: coupons.iter().map(|c| alpha(market, c)).collect(),
                    };
                    let value = ql_credit::IsdaCdsEngine::try_price(&cds, discount, credit)
                        .map_err(|e| invalid(e.to_string()))?;
                    let rebate_sign = if *buyer { 1.0 } else { -1.0 };
                    value.npv
                        + Dual2::from_value(rebate_sign * *accrued_rebate)
                            * discount.discount_factor(
                                ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    axis.settlement_date,
                                    None,
                                    None,
                                ),
                            )
                }
                ConvertibleUpfrontHedgeKindV14::Irs {
                    discount_curve,
                    projection_curve,
                    fixed_rate,
                    fixed,
                    floating,
                } => {
                    let d = market
                        .curves
                        .discount_and_projection
                        .get(*discount_curve)
                        .ok_or(QuoteError::InvalidTriangularOrder)?;
                    let p = market
                        .curves
                        .discount_and_projection
                        .get(*projection_curve)
                        .ok_or(QuoteError::InvalidTriangularOrder)?;
                    let fixed_leg = fixed.iter().try_fold(Dual2::from_value(0.0), |sum, c| {
                        Ok(sum
                            + Dual2::from_value(alpha(market, c))
                                * d.discount_factor(
                                    ql_time::DayCounter::Act365Fixed.year_fraction(
                                        market.spec.as_of,
                                        c.payment_date,
                                        None,
                                        None,
                                    ),
                                ))
                    })?;
                    let float_leg =
                        floating.iter().try_fold(Dual2::from_value(0.0), |sum, c| {
                            let start =
                                p.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.accrual_start,
                                    None,
                                    None,
                                ));
                            let end =
                                p.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.accrual_end,
                                    None,
                                    None,
                                ));
                            let df =
                                d.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.payment_date,
                                    None,
                                    None,
                                ));
                            Ok(sum + (start / end - Dual2::from_value(1.0)) * df)
                        })?;
                    float_leg - fixed_leg * Dual2::from_value(*fixed_rate)
                }
                ConvertibleUpfrontHedgeKindV14::Swaption {
                    discount_curve,
                    projection_curve,
                    vol_factor_id,
                    expiry,
                    strike,
                    fixed,
                    floating,
                    payer,
                    settlement,
                } => {
                    let d = market
                        .curves
                        .discount_and_projection
                        .get(*discount_curve)
                        .ok_or(QuoteError::InvalidTriangularOrder)?;
                    let p = market
                        .curves
                        .discount_and_projection
                        .get(*projection_curve)
                        .ok_or(QuoteError::InvalidTriangularOrder)?;
                    if fixed.is_empty()
                        || floating.is_empty()
                        || !strike.is_finite()
                        || *strike < 0.0
                    {
                        return Err(invalid("swaption schedule/strike must be valid"));
                    }
                    let physical_annuity =
                        fixed.iter().try_fold(Dual2::from_value(0.0), |sum, c| {
                            Ok(sum
                                + Dual2::from_value(alpha(market, c))
                                    * d.discount_factor(
                                        ql_time::DayCounter::Act365Fixed.year_fraction(
                                            market.spec.as_of,
                                            c.payment_date,
                                            None,
                                            None,
                                        ),
                                    ))
                        })?;
                    if physical_annuity.val <= 0.0 {
                        return Err(invalid("swaption annuity must be positive"));
                    }
                    let float_leg =
                        floating.iter().try_fold(Dual2::from_value(0.0), |sum, c| {
                            let start =
                                p.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.accrual_start,
                                    None,
                                    None,
                                ));
                            let end =
                                p.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.accrual_end,
                                    None,
                                    None,
                                ));
                            let df =
                                d.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    c.payment_date,
                                    None,
                                    None,
                                ));
                            Ok(sum + (start / end - Dual2::from_value(1.0)) * df)
                        })?;
                    let forward = float_leg / physical_annuity;
                    let annuity = match settlement {
                        ql_rates::SwaptionSettlement::Physical => physical_annuity,
                        ql_rates::SwaptionSettlement::CashParYield => {
                            let first = fixed.first().expect("non-empty fixed schedule");
                            let mut cash_df =
                                d.discount_factor(ql_time::DayCounter::Act365Fixed.year_fraction(
                                    market.spec.as_of,
                                    first.accrual_start,
                                    None,
                                    None,
                                ));
                            let mut cash_annuity = Dual2::from_value(0.0);
                            for c in fixed {
                                let a = alpha(market, c);
                                let denominator = Dual2::from_value(1.0) + forward * a;
                                if denominator.val <= 0.0 {
                                    return Err(invalid("cash par-yield annuity denominator"));
                                }
                                cash_df /= denominator;
                                cash_annuity += cash_df * a;
                            }
                            cash_annuity
                        }
                    };
                    if annuity.val <= 0.0 {
                        return Err(invalid("swaption annuity must be positive"));
                    }
                    let tau = ql_time::DayCounter::Act365Fixed.year_fraction(
                        market.spec.as_of,
                        *expiry,
                        None,
                        None,
                    );
                    let (sigma, unit) = volatility_quote(market, vol_factor_id)?;
                    let (base, cash_vega) =
                        european_option(forward, *strike, sigma, tau, annuity, unit, *payer)?;
                    let shock = match unit {
                        BucketedVolQuoteUnitV14::DecimalNormal => Dual2::from_value(0.01),
                        BucketedVolQuoteUnitV14::DecimalLognormal => {
                            Dual2::from_value(0.15) * sigma
                        }
                    };
                    let up_value = european_option(
                        forward,
                        *strike,
                        sigma + shock,
                        tau,
                        annuity,
                        unit,
                        *payer,
                    )?
                    .0;
                    let down_value = european_option(
                        forward,
                        *strike,
                        (sigma - shock).max_val(Dual2::from_value(0.0)),
                        tau,
                        annuity,
                        unit,
                        *payer,
                    )?
                    .0;
                    vega_channels.push(ql_xva::BucketedVegaInputV14 {
                        factor_id: vol_factor_id.clone(),
                        volatility: sigma,
                        cash_vega_per_unit_vol: cash_vega,
                    });
                    curvature_repricing.push(ql_xva::BucketedCurvatureRepricingV14 {
                        factor_id: vol_factor_id.clone(),
                        base_value: base,
                        up_value,
                        down_value,
                    });
                    base
                }
            };
            Ok((value, vega_channels, curvature_repricing))
        };

    hedges
        .iter()
        .map(|h| {
            let (mark, vega_channels, curvature_repricing) = value_for(h)?;
            Ok(ConvertibleCurveQuoteUnitTapeV14 {
                instrument_id: h.id.clone(),
                nodes: vec![ConvertibleCurveQuoteUnitNodeV14 {
                    scenario: 0,
                    path: 0,
                    time_index: 0,
                    mark,
                    paid_cash: Dual2::from_value(0.0),
                    delta_channels: vec![mark],
                    vega_channels,
                    curvature_repricing,
                }],
            })
        })
        .collect()
}

pub struct ConvertibleCurveQuoteLegalSetV14<'a> {
    pub config: ConvertibleNettingSetXvaConfig<'a>,
    pub margin_capital: ConvertibleMarginCapitalConfig<'a>,
    pub original_bindings: Vec<ConvertibleNettingTradeBinding>,
    pub face_per_lot: Vec<f64>,
    pub original_signed_lots: Vec<i64>,
}

pub struct ConvertibleCurveQuoteUpfrontRequestV14<'a, const Q: usize> {
    pub market: &'a ConvertibleCurveQuotePullbackV14<Q>,
    pub legal_sets: &'a [ConvertibleCurveQuoteLegalSetV14<'a>],
    pub decision_nodes: &'a [ConvertibleDecisionNodeV14],
    pub compression: &'a [ConvertibleStagedCompressionV14],
    pub novations: &'a [ConvertibleStagedNovationV14],
    pub hedges: &'a [ConvertibleUpfrontHedgeAxisV14],
    pub limits: &'a [ConvertibleStressLimit],
    pub scenario_weights: &'a [(String, f64)],
    pub bucketed_margin: &'a ql_xva::CheckedBucketedVegaCurvatureImModel,
    pub max_evaluations: usize,
}

pub struct PreparedConvertibleCurveQuoteUpfrontGridV14<'a, const Q: usize> {
    request: &'a ConvertibleCurveQuoteUpfrontRequestV14<'a, Q>,
    tapes: Vec<ConvertibleCurveQuoteUnitTapeV14<Q>>,
    radices: Vec<usize>,
    suffix_cardinalities: Vec<usize>,
    axis_lower_bounds: Vec<Vec<f64>>,
    suffix_lower_bounds: Vec<f64>,
    subtree_nodes: Vec<Vec<usize>>,
    node_scenario_mask: Vec<Vec<bool>>,
    node_prob: Vec<f64>,
    leaf_node_for_scenario: Vec<usize>,
    total: usize,
    budget: usize,
    stages: usize,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum ConvertibleCurveQuoteSearchErrorV14 {
    #[error("curve quote input error: {0}")]
    Input(#[from] crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14),
    #[error("invalid policy leaf {rank} (scenario {scenario}, set {set}): {cause}")]
    Leaf {
        rank: usize,
        scenario: usize,
        set: usize,
        cause: AscotXvaError,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuoteUpfrontWinnerV14 {
    pub rank: usize,
    pub decision_indices: Vec<usize>,
    pub objective: f64,
    pub stage_remaining_signed_lots: Vec<Vec<Vec<i64>>>,
    pub stage_cash: Vec<f64>,
    pub stage_execution_fees: Vec<f64>,
    pub compressed_gross: f64,
    pub novated_gross: f64,
    pub limits: Vec<f64>,
    pub quote_channels: Vec<[ConvertibleQuoteJet; 10]>,
    pub desk_quote_channels: Vec<[ConvertibleQuoteJet; 10]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuoteUpfrontReportV14 {
    pub status: HedgeSearchStatus,
    pub total_points: usize,
    pub canonical_points: usize,
    pub priced_leaves: usize,
    pub pruned_points: usize,
    pub uncertified_nodes: usize,
    pub winner: Option<ConvertibleCurveQuoteUpfrontWinnerV14>,
}

#[derive(Clone, Debug)]
struct PolicyEval<const Q: usize> {
    objective: f64,
    feasible: bool,
    remaining: Vec<Vec<Vec<i64>>>,
    stage_cash: Vec<f64>,
    stage_fees: Vec<f64>,
    compressed: f64,
    novated: f64,
    limits: Vec<f64>,
    channels: Vec<[ConvertibleQuoteJet; 10]>,
    desk_channels: Vec<[ConvertibleQuoteJet; 10]>,
}

fn zero_channels<const Q: usize>() -> [ConvertibleQuoteJet; 10] {
    std::array::from_fn(|_| ConvertibleQuoteJet {
        value: 0.0,
        gradient: vec![0.0; Q],
        hessian: vec![vec![0.0; Q]; Q],
    })
}

fn finite_dual<const Q: usize>(x: &Dual2<Q>) -> bool {
    x.val.is_finite()
        && x.d1.iter().all(|v| v.is_finite())
        && x.d2.iter().flatten().all(|v| v.is_finite())
}

fn add_channel<const Q: usize>(dst: &mut ConvertibleQuoteJet, src: Dual2<Q>, scale: f64) {
    dst.value += scale * src.val;
    for (d, s) in dst.gradient.iter_mut().zip(src.d1) {
        *d += scale * s;
    }
    for (row, srow) in dst.hessian.iter_mut().zip(src.d2) {
        for (d, s) in row.iter_mut().zip(srow) {
            *d += scale * s;
        }
    }
}

fn checked_i64_abs(x: i64) -> Option<u64> {
    x.checked_abs().map(|v| v as u64)
}

fn currency_key(currency: &ccb::Currency) -> String {
    format!("{currency:?}")
}

fn outward_down(value: f64, magnitude: f64) -> f64 {
    if value.is_nan() {
        f64::NEG_INFINITY
    } else if value.is_finite() {
        (value - 8.0 * f64::EPSILON * (1.0 + magnitude.abs())).next_down()
    } else {
        value
    }
}

fn add_down(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NEG_INFINITY
    } else if a.is_finite() && b.is_finite() {
        (a + b - 2.0 * f64::EPSILON * (a.abs() + b.abs())).next_down()
    } else {
        let value = a + b;
        if value.is_nan() {
            f64::NEG_INFINITY
        } else {
            value
        }
    }
}

fn execution_magnitude(execution: ConvertibleHedgeExecutionCost, face: f64) -> f64 {
    execution.fixed.abs()
        + (execution.net_clean_cash_per_face * face).abs()
        + (execution.half_spread * face.abs()).abs()
        + (0.5 * execution.impact * face * face).abs()
}

impl<'a, const Q: usize> ConvertibleCurveQuoteUpfrontRequestV14<'a, Q> {
    fn validate(&self) -> Result<usize, ConvertibleCurveQuoteSearchErrorV14> {
        if self.legal_sets.is_empty()
            || self.decision_nodes.is_empty()
            || self.max_evaluations == 0
            || self.scenario_weights.is_empty()
        {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "empty upfront quote request".into(),
                ),
            ));
        }
        let mut scenario_ids = std::collections::BTreeSet::new();
        let mut weight_total = 0.0;
        for (id, weight) in self.scenario_weights {
            if id.trim().is_empty()
                || !scenario_ids.insert(id)
                || !weight.is_finite()
                || *weight < 0.0
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid scenario weights".into(),
                    ),
                ));
            }
            weight_total += *weight;
        }
        if !weight_total.is_finite() || weight_total <= 0.0 {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "scenario weights must have positive mass".into(),
                ),
            ));
        }
        let mut node_scenario_sets = Vec::with_capacity(self.decision_nodes.len());
        for n in self.decision_nodes {
            let mut local = std::collections::BTreeSet::new();
            if n.id.trim().is_empty()
                || n.scenario_ids.is_empty()
                || n.scenario_ids.iter().any(|id| !scenario_ids.contains(id))
                || n.scenario_ids.iter().any(|id| !local.insert(id))
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid decision tree".into(),
                    ),
                ));
            }
            node_scenario_sets.push(local);
        }
        let root = &self.decision_nodes[0];
        if root.parent.is_some()
            || scenario_ids
                .iter()
                .any(|id| !node_scenario_sets[0].contains(id))
        {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "invalid decision tree".into(),
                ),
            ));
        }
        for i in 1..self.decision_nodes.len() {
            let n = &self.decision_nodes[i];
            let Some(parent) = n.parent else {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid decision tree".into(),
                    ),
                ));
            };
            if parent >= i
                || n.decision_date < self.decision_nodes[parent].decision_date
                || node_scenario_sets[i]
                    .iter()
                    .any(|id| !node_scenario_sets[parent].contains(id))
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid decision tree".into(),
                    ),
                ));
            }
        }
        for i in 0..self.decision_nodes.len() {
            for j in (i + 1)..self.decision_nodes.len() {
                if self.decision_nodes[i].parent.is_some()
                    && self.decision_nodes[i].parent == self.decision_nodes[j].parent
                    && node_scenario_sets[i]
                        .intersection(&node_scenario_sets[j])
                        .next()
                        .is_some()
                {
                    return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                        crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                            "invalid decision tree".into(),
                        ),
                    ));
                }
            }
        }
        let stage_count = self.decision_nodes.len();
        for set in self.legal_sets {
            if set.original_bindings.len() != set.face_per_lot.len()
                || set.original_bindings.len() != set.original_signed_lots.len()
                || set.face_per_lot.iter().any(|x| !x.is_finite() || *x <= 0.0)
                || set
                    .original_signed_lots
                    .iter()
                    .any(|x| checked_i64_abs(*x).is_none())
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid signed lot inventory".into(),
                    ),
                ));
            }
        }
        for c in self.compression {
            if c.node >= stage_count
                || !c.leg.execution.validate()
                || !c.leg.face_per_lot.is_finite()
                || c.leg.face_per_lot <= 0.0
                || c.leg.max_removed_lots > i64::MAX as u64
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid staged compression".into(),
                    ),
                ));
            }
        }
        for n in self.novations {
            if n.node >= stage_count
                || n.lot_choices.is_empty()
                || n.lot_choices.windows(2).any(|w| w[1] < w[0])
                || !n.face_per_lot.is_finite()
                || n.face_per_lot <= 0.0
                || !n.execution.validate()
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid staged novation".into(),
                    ),
                ));
            }
        }
        let mut hedge_ids = std::collections::BTreeSet::new();
        for h in self.hedges {
            if h.node >= stage_count
                || h.id.trim().is_empty()
                || !hedge_ids.insert(&h.id)
                || h.quantity_choices.is_empty()
                || h.quantity_choices.contains(&i32::MIN)
                || !h.premium_cash_per_long_unit.is_finite()
                || !h.execution.validate()
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid upfront hedge axis".into(),
                    ),
                ));
            }
            if !self
                .legal_sets
                .iter()
                .any(|s| s.config.csa.netting_set_id == h.netting_set_id)
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "unknown upfront hedge netting set".into(),
                    ),
                ));
            }
        }
        let mut limit_ids = std::collections::BTreeSet::new();
        for l in self.limits {
            if l.id.trim().is_empty()
                || !limit_ids.insert(&l.id)
                || !scenario_ids.contains(&l.scenario_id)
                || l.lower.into_iter().chain(l.upper).any(|x| !x.is_finite())
                || (l.lower.is_none() && l.upper.is_none())
                || l.lower.zip(l.upper).is_some_and(|(a, b)| a > b)
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "invalid stress limit".into(),
                    ),
                ));
            }
            if l.netting_set_id.as_ref().is_some_and(|set_id| {
                !self
                    .legal_sets
                    .iter()
                    .any(|s| s.config.csa.netting_set_id == set_id)
            }) {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                    crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "unknown stress limit set".into(),
                    ),
                ));
            }
            if let ConvertibleStressLimitMetric::SpotGammaTotalXva { equity_id } = &l.metric {
                let mut spot_slot = None;
                let mut matches = 0;
                for (index, slot) in self.market.spec.slots.iter().enumerate() {
                    if matches!(
                        slot,
                        ConvertibleCurveQuoteSlotV14::Spot { equity_id: id }
                            if id == equity_id
                    ) {
                        matches += 1;
                        spot_slot = Some(index);
                    }
                }
                if matches != 1 || spot_slot.is_none_or(|index| index >= Q) {
                    return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                        crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                            "unknown gamma-limit equity".into(),
                        ),
                    ));
                }
            }
        }
        Ok(stage_count)
    }
}

pub fn prepare_convertible_curve_quote_upfront_grid_v14<'a, const Q: usize>(
    request: &'a ConvertibleCurveQuoteUpfrontRequestV14<'a, Q>,
    price_units: impl FnOnce(
        &ConvertibleCurveQuoteUpfrontRequestV14<'a, Q>,
    ) -> Result<
        Vec<ConvertibleCurveQuoteUnitTapeV14<Q>>,
        crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14,
    >,
) -> Result<PreparedConvertibleCurveQuoteUpfrontGridV14<'a, Q>, ConvertibleCurveQuoteSearchErrorV14>
{
    let stages = request.validate()?;
    let tapes = price_units(request).map_err(ConvertibleCurveQuoteSearchErrorV14::Input)?;
    if tapes.iter().any(|t| {
        t.instrument_id.trim().is_empty()
            || t.nodes.iter().any(|n| {
                n.scenario >= request.scenario_weights.len()
                    || !finite_dual(&n.mark)
                    || !finite_dual(&n.paid_cash)
                    || n.delta_channels.iter().any(|x| !finite_dual(x))
                    || n.vega_channels.iter().any(|x| {
                        !finite_dual(&x.volatility) || !finite_dual(&x.cash_vega_per_unit_vol)
                    })
                    || n.curvature_repricing.iter().any(|x| {
                        !finite_dual(&x.base_value)
                            || !finite_dual(&x.up_value)
                            || !finite_dual(&x.down_value)
                    })
            })
    }) {
        return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
            crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                "non-finite unit tape".into(),
            ),
        ));
    }
    let mut ids = BTreeMap::new();
    for (i, t) in tapes.iter().enumerate() {
        if ids.insert(t.instrument_id.clone(), i).is_some() {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
                crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "duplicate unit tape".into(),
                ),
            ));
        }
    }
    if request.hedges.iter().any(|h| !ids.contains_key(&h.id)) {
        return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
            crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                "missing unit tape for upfront instrument".into(),
            ),
        ));
    }
    let mut radices = Vec::new();
    radices.extend(
        request
            .compression
            .iter()
            .map(|x| x.leg.max_removed_lots as usize + 1),
    );
    radices.extend(request.novations.iter().map(|x| x.lot_choices.len()));
    radices.extend(request.hedges.iter().map(|x| x.quantity_choices.len()));
    let mut suffix = vec![1usize; radices.len() + 1];
    for i in (0..radices.len()).rev() {
        suffix[i] = suffix[i + 1].checked_mul(radices[i]).ok_or_else(|| {
            ConvertibleCurveQuoteSearchErrorV14::Input(
                crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "policy grid cardinality overflow".into(),
                ),
            )
        })?;
    }
    let total = suffix[0];
    if total == 0 {
        return Err(ConvertibleCurveQuoteSearchErrorV14::Input(
            crate::cb_ascot_xva::curve_quote_v14::ConvertibleCurveQuoteErrorV14::InvalidInput(
                "empty policy grid".into(),
            ),
        ));
    }
    let total_weight: f64 = request
        .scenario_weights
        .iter()
        .map(|(_, weight)| *weight)
        .sum();
    let node_scenario_mask = request
        .decision_nodes
        .iter()
        .map(|node| {
            request
                .scenario_weights
                .iter()
                .map(|(scenario, _)| node.scenario_ids.iter().any(|id| id == scenario))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let node_prob = node_scenario_mask
        .iter()
        .map(|mask| {
            mask.iter()
                .zip(request.scenario_weights.iter())
                .filter_map(|(included, (_, weight))| included.then_some(*weight))
                .sum::<f64>()
                / total_weight
        })
        .collect::<Vec<_>>();
    let mut subtree_nodes = vec![Vec::new(); stages];
    for (u, subtree) in subtree_nodes.iter_mut().enumerate() {
        for v in u..stages {
            let mut ancestor = v == u;
            let mut current = v;
            while !ancestor {
                let Some(parent) = request.decision_nodes[current].parent else {
                    break;
                };
                if parent == u {
                    ancestor = true;
                }
                current = parent;
            }
            if ancestor {
                subtree.push(v);
            }
        }
    }
    let leaf_node_for_scenario = (0..request.scenario_weights.len())
        .map(|scenario| {
            (0..stages)
                .filter(|&node| node_scenario_mask[node][scenario])
                .max()
                .expect("validated root scenario coverage")
        })
        .collect::<Vec<_>>();
    let axis_lower_bounds =
        axis_lower_bounds(request, &tapes, &radices, &node_scenario_mask, &node_prob);
    let mut suffix_lower_bounds = vec![0.0; radices.len() + 1];
    for i in (0..radices.len()).rev() {
        suffix_lower_bounds[i] = add_down(
            suffix_lower_bounds[i + 1],
            axis_lower_bounds[i]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
        );
    }
    let original_floor = request
        .legal_sets
        .iter()
        .flat_map(|set| {
            set.original_signed_lots
                .iter()
                .zip(set.face_per_lot.iter())
                .map(|(lots, face)| -(*lots as f64 * *face).abs())
        })
        .sum::<f64>();
    for bound in &mut suffix_lower_bounds {
        *bound = add_down(*bound, original_floor);
    }
    Ok(PreparedConvertibleCurveQuoteUpfrontGridV14 {
        request,
        tapes,
        radices,
        suffix_cardinalities: suffix,
        axis_lower_bounds,
        suffix_lower_bounds,
        subtree_nodes,
        node_scenario_mask,
        node_prob,
        leaf_node_for_scenario,
        total,
        budget: request.max_evaluations.min(total),
        stages,
    })
}

fn decode(mut rank: usize, radices: &[usize], indices: &mut [usize]) {
    for (i, r) in radices.iter().enumerate().rev() {
        indices[i] = rank % *r;
        rank /= *r;
    }
}

fn weighted_tape_primitive<const Q: usize>(
    request: &ConvertibleCurveQuoteUpfrontRequestV14<'_, Q>,
    scenario_mask: &[bool],
    tape: &ConvertibleCurveQuoteUnitTapeV14<Q>,
) -> f64 {
    let total_weight: f64 = request.scenario_weights.iter().map(|(_, w)| *w).sum();
    tape.nodes
        .iter()
        .filter(|node| scenario_mask.get(node.scenario).copied().unwrap_or(false))
        .map(|node| {
            let weight = request
                .scenario_weights
                .get(node.scenario)
                .map(|(_, w)| *w)
                .unwrap_or(0.0)
                / total_weight;
            weight * (node.mark.val + node.paid_cash.val)
        })
        .sum()
}

fn axis_lower_bounds<const Q: usize>(
    request: &ConvertibleCurveQuoteUpfrontRequestV14<'_, Q>,
    tapes: &[ConvertibleCurveQuoteUnitTapeV14<Q>],
    radices: &[usize],
    node_scenario_mask: &[Vec<bool>],
    node_prob: &[f64],
) -> Vec<Vec<f64>> {
    let mut rows = Vec::with_capacity(radices.len());
    for (axis, radix) in radices.iter().copied().enumerate() {
        let mut row = Vec::with_capacity(radix);
        if axis < request.compression.len() {
            let leg = &request.compression[axis].leg;
            let probability = node_prob[request.compression[axis].node];
            for choice in 0..radix {
                if choice == 0 {
                    let value = probability * leg.execution.at(0.0);
                    row.push(outward_down(value, probability.abs()));
                } else {
                    let face = choice as f64 * leg.face_per_lot;
                    let positive = leg.execution.at(-face) - face * leg.cash_price_per_face;
                    let negative = leg.execution.at(face) + face * leg.cash_price_per_face;
                    let positive_mag = probability.abs()
                        * (execution_magnitude(leg.execution, -face)
                            + (face * leg.cash_price_per_face).abs());
                    let negative_mag = probability.abs()
                        * (execution_magnitude(leg.execution, face)
                            + (face * leg.cash_price_per_face).abs());
                    row.push(
                        outward_down(probability * positive, positive_mag)
                            .min(outward_down(probability * negative, negative_mag)),
                    );
                }
            }
        } else if axis < request.compression.len() + request.novations.len() {
            let n = &request.novations[axis - request.compression.len()];
            let probability = node_prob[n.node];
            for choice in 0..radix {
                let choice_lots = n.lot_choices[choice];
                if choice_lots == 0 {
                    let value = probability * n.execution.at(0.0);
                    row.push(outward_down(value, probability.abs()));
                } else {
                    let face = choice_lots as f64 * n.face_per_lot;
                    let positive = probability * n.execution.at(face);
                    let negative = probability * n.execution.at(-face);
                    row.push(
                        outward_down(
                            positive,
                            probability.abs() * execution_magnitude(n.execution, face),
                        )
                        .min(outward_down(
                            negative,
                            probability.abs() * execution_magnitude(n.execution, -face),
                        )),
                    );
                }
            }
        } else {
            let h = &request.hedges[axis - request.compression.len() - request.novations.len()];
            let primitive = tapes
                .iter()
                .find(|t| t.instrument_id == h.id)
                .map(|t| weighted_tape_primitive(request, &node_scenario_mask[h.node], t))
                .unwrap_or(0.0);
            let probability = node_prob[h.node];
            for choice in 0..radix {
                let q = h.quantity_choices[choice] as f64;
                let execution = h.execution.at(q);
                let value =
                    q * primitive + probability * (execution - q * h.premium_cash_per_long_unit);
                let magnitude = (q * primitive).abs()
                    + probability.abs()
                        * (execution_magnitude(h.execution, q)
                            + (q * h.premium_cash_per_long_unit).abs());
                row.push(outward_down(value, magnitude));
            }
        }
        rows.push(row);
    }
    rows
}

impl<const Q: usize> PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q> {
    fn axis_count(&self) -> usize {
        self.radices.len()
    }

    fn tape(&self, id: &str) -> Option<&ConvertibleCurveQuoteUnitTapeV14<Q>> {
        self.tapes.iter().find(|t| t.instrument_id == id)
    }

    fn base_original(&self) -> Vec<Vec<i64>> {
        self.request
            .legal_sets
            .iter()
            .map(|s| s.original_signed_lots.clone())
            .collect()
    }

    fn locate_trade(&self, set: &str, trade: &str) -> Option<(usize, usize)> {
        self.request
            .legal_sets
            .iter()
            .enumerate()
            .find_map(|(s, x)| {
                x.original_bindings
                    .iter()
                    .position(|b| b.trade_id == trade)
                    .filter(|_| x.config.csa.netting_set_id == set)
                    .map(|t| (s, t))
            })
    }

    fn filtered_primitive_nodes(
        &self,
        indices: &[usize],
        scenario_index: usize,
        netting_set_id: Option<&str>,
    ) -> BTreeMap<(usize, usize), PrimitiveNodeV14> {
        let hedge_offset = self.request.compression.len() + self.request.novations.len();
        let mut nodes = BTreeMap::new();
        for (i, h) in self.request.hedges.iter().enumerate() {
            if !self.node_scenario_mask[h.node][scenario_index]
                || netting_set_id.is_some_and(|id| id != h.netting_set_id)
            {
                continue;
            }
            let q = self.request.hedges[i].quantity_choices[indices[hedge_offset + i]] as f64;
            let Some(tape) = self.tape(&h.id) else {
                continue;
            };
            for node in tape
                .nodes
                .iter()
                .filter(|node| node.scenario == scenario_index)
            {
                let entry = nodes
                    .entry((node.path, node.time_index))
                    .or_insert_with(|| PrimitiveNodeV14 {
                        delta: vec![0.0; node.delta_channels.len()],
                        ..Default::default()
                    });
                entry.mark += q * node.mark.val;
                entry.paid_cash += q * node.paid_cash.val;
                if entry.delta.len() < node.delta_channels.len() {
                    entry.delta.resize(node.delta_channels.len(), 0.0);
                }
                for (j, x) in node.delta_channels.iter().enumerate() {
                    entry.delta[j] += q * x.val;
                }
                for x in &node.vega_channels {
                    if let Some((_, _, cash)) =
                        entry.vega.iter_mut().find(|(id, _, _)| id == &x.factor_id)
                    {
                        *cash += q * x.cash_vega_per_unit_vol.val;
                    } else {
                        entry.vega.push((
                            x.factor_id.clone(),
                            x.volatility.val,
                            q * x.cash_vega_per_unit_vol.val,
                        ));
                    }
                }
                for x in &node.curvature_repricing {
                    if let Some((_, base, up, down)) = entry
                        .curvature
                        .iter_mut()
                        .find(|(id, _, _, _)| id == &x.factor_id)
                    {
                        *base += q * x.base_value.val;
                        *up += q * x.up_value.val;
                        *down += q * x.down_value.val;
                    } else {
                        entry.curvature.push((
                            x.factor_id.clone(),
                            q * x.base_value.val,
                            q * x.up_value.val,
                            q * x.down_value.val,
                        ));
                    }
                }
            }
        }
        for set in self.request.legal_sets {
            if !set
                .original_bindings
                .iter()
                .any(|binding| binding.signed_face_notional != 0.0)
            {
                continue;
            }
            if netting_set_id.is_some_and(|id| id != set.config.csa.netting_set_id) {
                continue;
            }
            for (trade_index, lots) in set.original_signed_lots.iter().enumerate() {
                if *lots == 0 {
                    continue;
                }
                let entry = nodes.entry((0, 0)).or_insert_with(|| PrimitiveNodeV14 {
                    delta: vec![0.0],
                    ..Default::default()
                });
                if entry.delta.is_empty() {
                    entry.delta.push(0.0);
                }
                entry.delta[0] += *lots as f64 * set.face_per_lot[trade_index];
            }
        }
        nodes
    }

    fn filtered_dual_nodes(
        &self,
        indices: &[usize],
        scenario_index: usize,
        netting_set_id: Option<&str>,
    ) -> BTreeMap<(usize, usize), DualPrimitiveNodeV14<Q>> {
        let hedge_offset = self.request.compression.len() + self.request.novations.len();
        let mut nodes = BTreeMap::new();
        for (i, h) in self.request.hedges.iter().enumerate() {
            if !self.node_scenario_mask[h.node][scenario_index]
                || netting_set_id.is_some_and(|id| id != h.netting_set_id)
            {
                continue;
            }
            let q = Dual2::from_value(
                self.request.hedges[i].quantity_choices[indices[hedge_offset + i]] as f64,
            );
            let Some(tape) = self.tape(&h.id) else {
                continue;
            };
            for node in tape
                .nodes
                .iter()
                .filter(|node| node.scenario == scenario_index)
            {
                let entry = nodes
                    .entry((node.path, node.time_index))
                    .or_insert_with(|| DualPrimitiveNodeV14 {
                        mark: Dual2::from_value(0.0),
                        paid_cash: Dual2::from_value(0.0),
                        delta: vec![Dual2::from_value(0.0); node.delta_channels.len()],
                        vega: Vec::new(),
                        curvature: Vec::new(),
                    });
                entry.mark += node.mark * q;
                entry.paid_cash += node.paid_cash * q;
                if entry.delta.len() < node.delta_channels.len() {
                    entry
                        .delta
                        .resize(node.delta_channels.len(), Dual2::from_value(0.0));
                }
                for (j, x) in node.delta_channels.iter().enumerate() {
                    entry.delta[j] += *x * q;
                }
                for x in &node.vega_channels {
                    if let Some(existing) =
                        entry.vega.iter_mut().find(|v| v.factor_id == x.factor_id)
                    {
                        // Volatility is the common market input; only the cash
                        // vega exposure is quantity-scaled.
                        existing.cash_vega_per_unit_vol += x.cash_vega_per_unit_vol * q;
                    } else {
                        entry.vega.push(ql_xva::BucketedVegaInputV14 {
                            factor_id: x.factor_id.clone(),
                            volatility: x.volatility,
                            cash_vega_per_unit_vol: x.cash_vega_per_unit_vol * q,
                        });
                    }
                }
                for x in &node.curvature_repricing {
                    if let Some(existing) = entry
                        .curvature
                        .iter_mut()
                        .find(|v| v.factor_id == x.factor_id)
                    {
                        existing.base_value += x.base_value * q;
                        existing.up_value += x.up_value * q;
                        existing.down_value += x.down_value * q;
                    } else {
                        entry.curvature.push(ql_xva::BucketedCurvatureRepricingV14 {
                            factor_id: x.factor_id.clone(),
                            base_value: x.base_value * q,
                            up_value: x.up_value * q,
                            down_value: x.down_value * q,
                        });
                    }
                }
            }
        }
        nodes
    }

    fn evaluate_filtered_primitive_nodes(
        &self,
        indices: &[usize],
        scenario_index: usize,
        netting_set_id: Option<&str>,
    ) -> Result<(f64, Vec<(usize, f64)>), AscotXvaError> {
        let nodes = self.filtered_primitive_nodes(indices, scenario_index, netting_set_id);
        let factors = self.request.bucketed_margin.factors();
        let mut total = 0.0;
        let mut margins = Vec::with_capacity(nodes.len());
        for ((_, time_index), node) in nodes {
            let vega = factors
                .iter()
                .map(|f| {
                    let (volatility, cash) = node
                        .vega
                        .iter()
                        .find(|(id, _, _)| id == &f.id)
                        .map(|(_, v, c)| (*v, *c))
                        .unwrap_or((0.0, 0.0));
                    ql_xva::BucketedVegaInputV14 {
                        factor_id: f.id.clone(),
                        volatility,
                        cash_vega_per_unit_vol: cash,
                    }
                })
                .collect::<Vec<_>>();
            let repricing = (self.request.bucketed_margin.spec().curvature_convention
                == ql_xva::BucketedCurvatureConventionV14::SymmetricRepricingProxy)
                .then(|| {
                    factors
                        .iter()
                        .map(|f| {
                            let (base, up, down) = node
                                .curvature
                                .iter()
                                .find(|(id, _, _, _)| id == &f.id)
                                .map(|(_, b, u, d)| (*b, *u, *d))
                                .unwrap_or((0.0, 0.0, 0.0));
                            ql_xva::BucketedCurvatureRepricingV14 {
                                factor_id: f.id.clone(),
                                base_value: base,
                                up_value: up,
                                down_value: down,
                            }
                        })
                        .collect::<Vec<_>>()
                });
            let delta_margin = node.delta.iter().map(|x| x.abs()).sum::<f64>();
            let margin = self
                .request
                .bucketed_margin
                .evaluate(
                    delta_margin,
                    &vega,
                    repricing.as_deref(),
                    ql_xva::MarginDerivativeScope::FixedPrimitiveInputs,
                )
                .map_err(|_| AscotXvaError::Numerical("bucketed margin evaluation failed"))?;
            total += node.mark + node.paid_cash + margin.total;
            margins.push((time_index, margin.total));
        }
        Ok((total, margins))
    }

    fn evaluate_filtered_dual_nodes(
        &self,
        indices: &[usize],
        scenario_index: usize,
        netting_set_id: Option<&str>,
        spot_slot: usize,
    ) -> Result<(Dual2<Q>, bool), AscotXvaError> {
        let nodes = self.filtered_dual_nodes(indices, scenario_index, netting_set_id);
        let factors = self.request.bucketed_margin.factors();
        let mut total = Dual2::from_value(0.0);
        let mut kink = false;
        for (_, node) in nodes {
            let mut delta_margin = Dual2::from_value(0.0);
            let mut abs_kink = false;
            for x in &node.delta {
                if x.val == 0.0 && (x.d1[spot_slot] != 0.0 || x.d2[spot_slot][spot_slot] != 0.0) {
                    abs_kink = true;
                }
                delta_margin += x.abs();
            }
            let vega = factors
                .iter()
                .map(|f| {
                    let (volatility, cash) = node
                        .vega
                        .iter()
                        .find(|x| x.factor_id == f.id)
                        .map(|x| (x.volatility, x.cash_vega_per_unit_vol))
                        .unwrap_or((Dual2::from_value(0.0), Dual2::from_value(0.0)));
                    ql_xva::BucketedVegaInputV14 {
                        factor_id: f.id.clone(),
                        volatility,
                        cash_vega_per_unit_vol: cash,
                    }
                })
                .collect::<Vec<_>>();
            let repricing = (self.request.bucketed_margin.spec().curvature_convention
                == ql_xva::BucketedCurvatureConventionV14::SymmetricRepricingProxy)
                .then(|| {
                    factors
                        .iter()
                        .map(|f| {
                            let (base, up, down) = node
                                .curvature
                                .iter()
                                .find(|x| x.factor_id == f.id)
                                .map(|x| (x.base_value, x.up_value, x.down_value))
                                .unwrap_or((
                                    Dual2::from_value(0.0),
                                    Dual2::from_value(0.0),
                                    Dual2::from_value(0.0),
                                ));
                            ql_xva::BucketedCurvatureRepricingV14 {
                                factor_id: f.id.clone(),
                                base_value: base,
                                up_value: up,
                                down_value: down,
                            }
                        })
                        .collect::<Vec<_>>()
                });
            let margin = self
                .request
                .bucketed_margin
                .evaluate::<Dual2<Q>>(
                    delta_margin,
                    &vega,
                    repricing.as_deref(),
                    ql_xva::MarginDerivativeScope::FixedPrimitiveInputs,
                )
                .map_err(|_| AscotXvaError::Numerical("bucketed margin evaluation failed"))?;
            total += node.mark + node.paid_cash + margin.total;
            kink |= abs_kink || margin.non_differentiable;
        }
        Ok((total, kink))
    }

    fn evaluate(&self, indices: &[usize]) -> Result<PolicyEval<Q>, AscotXvaError> {
        if indices.len() != self.axis_count()
            || indices
                .iter()
                .zip(&self.radices)
                .any(|(i, radix)| *i >= *radix)
        {
            return Err(AscotXvaError::InvalidInput(
                "upfront policy index out of range",
            ));
        }
        let sets = self.request.legal_sets.len();
        let mut remaining = vec![vec![vec![0_i64; 0]; sets]; self.stages];
        remaining[0] = self.base_original();
        for stage in 1..self.stages {
            remaining[stage] = remaining[stage - 1].clone();
        }
        let mut stage_cash = vec![0.0; self.stages];
        let mut stage_fees = vec![0.0; self.stages];
        let mut compressed = 0.0;
        let mut novated = 0.0;
        let mut channels = vec![zero_channels::<Q>(); self.tapes.len()];
        let mut desk_channels = vec![zero_channels::<Q>(); self.tapes.len()];
        let mut primitive_nodes: BTreeMap<(usize, String, String, usize, usize), PrimitiveNodeV14> =
            BTreeMap::new();

        for (axis, c) in self.request.compression.iter().enumerate() {
            let choice = indices[axis] as u64;
            let (s, t) = self
                .locate_trade(&c.leg.netting_set_id, &c.leg.trade_id)
                .ok_or(AscotXvaError::InvalidInput("compression trade not bound"))?;
            let sign = remaining[c.node][s][t].signum();
            let available = checked_i64_abs(remaining[c.node][s][t]).unwrap_or(0);
            if choice > available
                || (choice > 0
                    && (sign == 0
                        || self.subtree_nodes[c.node].iter().any(|&v| {
                            remaining[v][s][t].signum() != sign
                                || checked_i64_abs(remaining[v][s][t]).unwrap_or(0) < choice
                        })))
            {
                return Ok(PolicyEval {
                    objective: f64::INFINITY,
                    feasible: false,
                    remaining,
                    stage_cash,
                    stage_fees,
                    compressed,
                    novated,
                    limits: Vec::new(),
                    channels,
                    desk_channels,
                });
            }
            let lots = choice as i64 * sign;
            for &v in &self.subtree_nodes[c.node] {
                remaining[v][s][t] =
                    remaining[v][s][t]
                        .checked_sub(lots)
                        .ok_or(AscotXvaError::InvalidInput(
                            "compression inventory overflow",
                        ))?;
            }
            let face = lots as f64 * c.leg.face_per_lot;
            stage_cash[c.node] += face * c.leg.cash_price_per_face;
            stage_fees[c.node] += c.leg.execution.at(-face);
            compressed += face.abs();
        }
        let novation_offset = self.request.compression.len();
        for (i, n) in self.request.novations.iter().enumerate() {
            let axis = novation_offset + i;
            let choice = n.lot_choices[indices[axis]] as i64;
            let (ss, st) = self
                .locate_trade(&n.source_set, &n.source_trade)
                .ok_or(AscotXvaError::InvalidInput("novation source not bound"))?;
            let (ds, dt) = self
                .locate_trade(&n.destination_set, &n.destination_trade)
                .ok_or(AscotXvaError::InvalidInput(
                    "novation destination not bound",
                ))?;
            let sign = remaining[n.node][ss][st].signum();
            if checked_i64_abs(remaining[n.node][ss][st]).unwrap_or(0) < choice as u64
                || (choice > 0
                    && (sign == 0
                        || self.subtree_nodes[n.node].iter().any(|&v| {
                            remaining[v][ss][st].signum() != sign
                                || checked_i64_abs(remaining[v][ss][st]).unwrap_or(0)
                                    < choice as u64
                        })))
            {
                return Ok(PolicyEval {
                    objective: f64::INFINITY,
                    feasible: false,
                    remaining,
                    stage_cash,
                    stage_fees,
                    compressed,
                    novated,
                    limits: Vec::new(),
                    channels,
                    desk_channels,
                });
            }
            let lots = choice * sign;
            for &v in &self.subtree_nodes[n.node] {
                remaining[v][ss][st] = remaining[v][ss][st]
                    .checked_sub(lots)
                    .ok_or(AscotXvaError::InvalidInput("novation inventory overflow"))?;
            }
            // The destination lot is effective at the decision node and is
            // inherited by every descendant, including the node itself.
            for &v in &self.subtree_nodes[n.node] {
                remaining[v][ds][dt] = remaining[v][ds][dt]
                    .checked_add(lots)
                    .ok_or(AscotXvaError::InvalidInput("novation inventory overflow"))?;
            }
            let face = lots as f64 * n.face_per_lot;
            stage_fees[n.node] += n.execution.at(face);
            novated += face.abs();
        }
        let total_weight: f64 = self.request.scenario_weights.iter().map(|(_, w)| *w).sum();
        let hedge_offset = self.request.compression.len() + self.request.novations.len();
        for (i, h) in self.request.hedges.iter().enumerate() {
            let q = h.quantity_choices[indices[hedge_offset + i]] as f64;
            stage_cash[h.node] += q * h.premium_cash_per_long_unit;
            stage_fees[h.node] += h.execution.at(q);
            if let Some(tape) = self.tape(&h.id) {
                let ti = self
                    .tapes
                    .iter()
                    .position(|t| t.instrument_id == h.id)
                    .expect("validated unit tape");
                for node in &tape.nodes {
                    if !self.node_scenario_mask[h.node][node.scenario] {
                        continue;
                    }
                    let scenario_prob =
                        self.request.scenario_weights[node.scenario].1 / total_weight;
                    let entry = primitive_nodes
                        .entry((
                            node.scenario,
                            h.netting_set_id.clone(),
                            currency_key(&h.currency),
                            node.path,
                            node.time_index,
                        ))
                        .or_insert_with(|| PrimitiveNodeV14 {
                            delta: vec![0.0; node.delta_channels.len()],
                            ..Default::default()
                        });
                    entry.mark += q * node.mark.val;
                    entry.paid_cash += q * node.paid_cash.val;
                    if entry.delta.len() < node.delta_channels.len() {
                        entry.delta.resize(node.delta_channels.len(), 0.0);
                    }
                    for (j, x) in node.delta_channels.iter().enumerate() {
                        entry.delta[j] += q * x.val;
                        if j < 10 {
                            add_channel(&mut channels[ti][j], *x, q * scenario_prob);
                        }
                    }
                    for x in &node.vega_channels {
                        if let Some((_, volatility, cash)) =
                            entry.vega.iter_mut().find(|(id, _, _)| id == &x.factor_id)
                        {
                            *volatility = x.volatility.val;
                            *cash += q * x.cash_vega_per_unit_vol.val;
                        } else {
                            entry.vega.push((
                                x.factor_id.clone(),
                                x.volatility.val,
                                q * x.cash_vega_per_unit_vol.val,
                            ));
                        }
                    }
                    for x in &node.curvature_repricing {
                        if let Some((_, base, up, down)) = entry
                            .curvature
                            .iter_mut()
                            .find(|(id, _, _, _)| id == &x.factor_id)
                        {
                            *base += q * x.base_value.val;
                            *up += q * x.up_value.val;
                            *down += q * x.down_value.val;
                        } else {
                            entry.curvature.push((
                                x.factor_id.clone(),
                                q * x.base_value.val,
                                q * x.up_value.val,
                                q * x.down_value.val,
                            ));
                        }
                    }
                }
                for j in 0..10 {
                    desk_channels[ti][j].value = channels[ti][j].value;
                    for a in 0..Q {
                        desk_channels[ti][j].gradient[a] =
                            channels[ti][j].gradient[a] * self.request.market.spec.quote_units[a];
                        for b in 0..Q {
                            desk_channels[ti][j].hessian[a][b] = channels[ti][j].hessian[a][b]
                                * self.request.market.spec.quote_units[a]
                                * self.request.market.spec.quote_units[b];
                        }
                    }
                }
            }
        }

        // Original legal-set claims are primitive exposures even when the
        // policy has no hedge tape.  Keep them partitioned by CSA and
        // currency, and use post-decision leaf inventory so compression and
        // novation cannot disappear from the margin base.
        for (scenario, _) in self.request.scenario_weights.iter().enumerate() {
            let leaf = self.leaf_node_for_scenario[scenario];
            for (set_index, set) in self.request.legal_sets.iter().enumerate() {
                if !set
                    .original_bindings
                    .iter()
                    .any(|binding| binding.signed_face_notional != 0.0)
                {
                    continue;
                }
                let currency = currency_key(set.config.csa.currency);
                for (trade_index, lots) in remaining[leaf][set_index].iter().enumerate() {
                    if *lots == 0 {
                        continue;
                    }
                    let face = set.face_per_lot[trade_index] * *lots as f64;
                    let entry = primitive_nodes
                        .entry((
                            scenario,
                            set.config.csa.netting_set_id.to_owned(),
                            currency.clone(),
                            0,
                            0,
                        ))
                        .or_insert_with(|| PrimitiveNodeV14 {
                            delta: vec![0.0],
                            ..Default::default()
                        });
                    if entry.delta.is_empty() {
                        entry.delta.push(0.0);
                    }
                    entry.delta[0] += face;
                }
            }
        }

        let mut scenario_costs = self
            .request
            .scenario_weights
            .iter()
            .map(|(id, _)| (id.clone(), 0.0))
            .collect::<Vec<_>>();
        let mut scenario_margin_by_time = Vec::new();
        let mut weighted_primitive = 0.0;
        let mut margin_cost = 0.0;
        for ((scenario, _netting_set, _currency, _path, time_index), node) in primitive_nodes {
            let (scenario_id, scenario_weight) = self
                .request
                .scenario_weights
                .get(scenario)
                .ok_or(AscotXvaError::InvalidInput(
                    "unit tape scenario out of range",
                ))?;
            let factors = self.request.bucketed_margin.factors();
            let vega = factors
                .iter()
                .map(|f| {
                    let (volatility, cash) = node
                        .vega
                        .iter()
                        .find(|(id, _, _)| id == &f.id)
                        .map(|(_, v, c)| (*v, *c))
                        .unwrap_or((0.0, 0.0));
                    ql_xva::BucketedVegaInputV14 {
                        factor_id: f.id.clone(),
                        volatility,
                        cash_vega_per_unit_vol: cash,
                    }
                })
                .collect::<Vec<_>>();
            let repricing = (self.request.bucketed_margin.spec().curvature_convention
                == ql_xva::BucketedCurvatureConventionV14::SymmetricRepricingProxy)
                .then(|| {
                    factors
                        .iter()
                        .map(|f| {
                            let (base, up, down) = node
                                .curvature
                                .iter()
                                .find(|(id, _, _, _)| id == &f.id)
                                .map(|(_, b, u, d)| (*b, *u, *d))
                                .unwrap_or((0.0, 0.0, 0.0));
                            ql_xva::BucketedCurvatureRepricingV14 {
                                factor_id: f.id.clone(),
                                base_value: base,
                                up_value: up,
                                down_value: down,
                            }
                        })
                        .collect::<Vec<_>>()
                });
            let delta_margin = node.delta.iter().map(|x| x.abs()).sum::<f64>();
            let margin = self
                .request
                .bucketed_margin
                .evaluate(
                    delta_margin,
                    &vega,
                    repricing.as_deref(),
                    ql_xva::MarginDerivativeScope::FixedPrimitiveInputs,
                )
                .map_err(|_| AscotXvaError::Numerical("bucketed margin evaluation failed"))?;
            let primitive = node.mark + node.paid_cash;
            let scenario_index = self
                .request
                .scenario_weights
                .iter()
                .position(|(id, _)| id == scenario_id)
                .unwrap();
            scenario_costs[scenario_index].1 += primitive + margin.total;
            scenario_margin_by_time.push((scenario_id.clone(), time_index, margin.total));
            weighted_primitive += scenario_weight / total_weight * primitive;
            margin_cost += scenario_weight / total_weight * margin.total;
        }
        let staged_objective = self
            .node_prob
            .iter()
            .enumerate()
            .map(|(node, probability)| probability * (stage_fees[node] - stage_cash[node]))
            .sum::<f64>();
        let additive_objective = staged_objective + weighted_primitive;
        let objective = additive_objective + margin_cost;
        if !objective.is_finite() {
            return Err(AscotXvaError::Numerical(
                "upfront policy objective overflow",
            ));
        }
        let mut limits = Vec::with_capacity(self.request.limits.len());
        let mut feasible = true;
        let native_horizon_time = |time_index: usize, set_id: Option<&str>| {
            self.request
                .legal_sets
                .first()
                .and_then(|_| {
                    set_id
                        .and_then(|id| {
                            self.request
                                .legal_sets
                                .iter()
                                .find(|set| set.config.csa.netting_set_id == id)
                        })
                        .or_else(|| self.request.legal_sets.first())
                })
                .and_then(|set| set.config.horizon_times.get(time_index))
                .copied()
                .unwrap_or(time_index as f64)
        };
        for limit in self.request.limits {
            let scenario_index = self
                .request
                .scenario_weights
                .iter()
                .position(|(id, _)| id == &limit.scenario_id)
                .ok_or(AscotXvaError::InvalidInput("unknown stress limit scenario"))?;
            let value = match &limit.metric {
                ConvertibleStressLimitMetric::TotalXvaCost => {
                    if let Some(set_id) = limit.netting_set_id.as_deref() {
                        self.evaluate_filtered_primitive_nodes(
                            indices,
                            scenario_index,
                            Some(set_id),
                        )?
                        .0
                    } else {
                        scenario_costs[scenario_index].1
                    }
                }
                ConvertibleStressLimitMetric::PostedIm { time } => {
                    if let Some(set_id) = limit.netting_set_id.as_deref() {
                        self.evaluate_filtered_primitive_nodes(
                            indices,
                            scenario_index,
                            Some(set_id),
                        )?
                        .1
                        .into_iter()
                        .filter(|(ti, _)| {
                            (native_horizon_time(*ti, limit.netting_set_id.as_deref()) - *time)
                                .abs()
                                <= 1e-12
                        })
                        .map(|(_, v)| v)
                        .sum()
                    } else {
                        scenario_margin_by_time
                            .iter()
                            .filter(|(id, ti, _)| {
                                id == &limit.scenario_id
                                    && (native_horizon_time(*ti, None) - *time).abs() <= 1e-12
                            })
                            .map(|(_, _, v)| *v)
                            .sum()
                    }
                }
                ConvertibleStressLimitMetric::GrossFace => self
                    .request
                    .legal_sets
                    .iter()
                    .enumerate()
                    .filter(|(_, set)| {
                        limit
                            .netting_set_id
                            .as_ref()
                            .is_none_or(|id| id == set.config.csa.netting_set_id)
                    })
                    .map(|(s, set)| {
                        remaining[self.leaf_node_for_scenario[scenario_index]][s]
                            .iter()
                            .enumerate()
                            .map(|(i, lots)| {
                                lots.abs() as f64 * set.face_per_lot.get(i).copied().unwrap_or(0.0)
                            })
                            .sum::<f64>()
                    })
                    .sum(),
                ConvertibleStressLimitMetric::SpotGammaTotalXva { equity_id } => {
                    let spot_slot = self
                        .request
                        .market
                        .spec
                        .slots
                        .iter()
                        .enumerate()
                        .find_map(|(index, slot)| {
                            matches!(
                                slot,
                                ConvertibleCurveQuoteSlotV14::Spot { equity_id: id }
                                    if id == equity_id && index < Q
                            )
                            .then_some(index)
                        })
                        .ok_or(AscotXvaError::InvalidInput("unknown gamma-limit equity"))?;
                    let (total_xva_jet, kink) = self.evaluate_filtered_dual_nodes(
                        indices,
                        scenario_index,
                        limit.netting_set_id.as_deref(),
                        spot_slot,
                    )?;
                    let value = total_xva_jet.d2[spot_slot][spot_slot];
                    if kink
                        || !value.is_finite()
                        || limit.lower.is_some_and(|lower| value < lower)
                        || limit.upper.is_some_and(|upper| value > upper)
                    {
                        feasible = false;
                    }
                    value
                }
            };
            if !matches!(
                &limit.metric,
                ConvertibleStressLimitMetric::SpotGammaTotalXva { .. }
            ) && (limit.lower.is_some_and(|lower| value < lower)
                || limit.upper.is_some_and(|upper| value > upper))
            {
                feasible = false;
            }
            limits.push(value);
        }
        Ok(PolicyEval {
            objective: if feasible { objective } else { f64::INFINITY },
            feasible,
            remaining,
            stage_cash,
            stage_fees,
            compressed,
            novated,
            limits,
            channels,
            desk_channels,
        })
    }

    fn report_from_best(
        &self,
        best: Option<(usize, Vec<usize>, PolicyEval<Q>)>,
        priced: usize,
        pruned: usize,
        uncertified: usize,
    ) -> ConvertibleCurveQuoteUpfrontReportV14 {
        let winner = best.map(|(rank, indices, e)| ConvertibleCurveQuoteUpfrontWinnerV14 {
            rank,
            decision_indices: indices,
            objective: e.objective,
            stage_remaining_signed_lots: e.remaining,
            stage_cash: e.stage_cash,
            stage_execution_fees: e.stage_fees,
            compressed_gross: e.compressed,
            novated_gross: e.novated,
            limits: e.limits,
            quote_channels: e.channels,
            desk_quote_channels: e.desk_channels,
        });
        ConvertibleCurveQuoteUpfrontReportV14 {
            status: if self.budget < self.total {
                HedgeSearchStatus::BudgetLimitedBestFound
            } else if winner.is_some() {
                HedgeSearchStatus::GlobalGridOptimum
            } else {
                HedgeSearchStatus::InfeasibleGrid
            },
            total_points: self.total,
            canonical_points: self.budget,
            priced_leaves: priced,
            pruned_points: pruned,
            uncertified_nodes: uncertified,
            winner,
        }
    }
}

fn better<const Q: usize>(
    a: &PolicyEval<Q>,
    rank: usize,
    b: &(usize, Vec<usize>, PolicyEval<Q>),
) -> bool {
    a.objective < b.2.objective
        || (a.objective == b.2.objective
            && (a.compressed > b.2.compressed
                || (a.compressed == b.2.compressed
                    && (a.novated < b.2.novated || (a.novated == b.2.novated && rank < b.0)))))
}

fn upfront_subtree_count(rank: usize, suffix: usize, budget: usize) -> usize {
    budget.saturating_sub(rank).min(suffix)
}

struct UpfrontBnbVisitor<'g, const Q: usize> {
    grid: &'g PreparedConvertibleCurveQuoteUpfrontGridV14<'g, Q>,
    indices: &'g mut [usize],
    best: &'g mut Option<(usize, Vec<usize>, PolicyEval<Q>)>,
    priced: &'g mut usize,
    pruned: &'g mut usize,
}

impl<'g, const Q: usize> UpfrontBnbVisitor<'g, Q> {
    fn visit(
        &mut self,
        depth: usize,
        rank: usize,
        partial_lower: f64,
    ) -> Result<(), ConvertibleCurveQuoteSearchErrorV14> {
        let suffix = self.grid.suffix_cardinalities[depth];
        let eligible = upfront_subtree_count(rank, suffix, self.grid.budget);
        if eligible == 0 {
            return Ok(());
        }
        let lower = add_down(partial_lower, self.grid.suffix_lower_bounds[depth]);
        if let Some(current) = self.best.as_ref()
            && lower > current.2.objective
        {
            *self.pruned += eligible;
            return Ok(());
        }
        if depth == self.grid.axis_count() {
            let value = self.grid.evaluate(self.indices).map_err(|cause| {
                ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank,
                    scenario: 0,
                    set: 0,
                    cause,
                }
            })?;
            *self.priced += 1;
            if value.feasible && self.best.as_ref().is_none_or(|b| better(&value, rank, b)) {
                *self.best = Some((rank, self.indices.to_vec(), value));
            }
            return Ok(());
        }
        for choice in 0..self.grid.radices[depth] {
            self.indices[depth] = choice;
            self.visit(
                depth + 1,
                rank + choice * self.grid.suffix_cardinalities[depth + 1],
                add_down(partial_lower, self.grid.axis_lower_bounds[depth][choice]),
            )?;
        }
        Ok(())
    }
}

pub fn solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive<const Q: usize>(
    grid: &PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q>,
) -> Result<ConvertibleCurveQuoteUpfrontReportV14, ConvertibleCurveQuoteSearchErrorV14> {
    let mut indices = vec![0; grid.axis_count()];
    let mut best: Option<(usize, Vec<usize>, PolicyEval<Q>)> = None;
    let mut priced = 0;
    for rank in 0..grid.budget {
        decode(rank, &grid.radices, &mut indices);
        let eval =
            grid.evaluate(&indices)
                .map_err(|cause| ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank,
                    scenario: 0,
                    set: 0,
                    cause,
                })?;
        priced += 1;
        if eval.feasible && best.as_ref().is_none_or(|b| better(&eval, rank, b)) {
            best = Some((rank, indices.clone(), eval));
        }
    }
    Ok(grid.report_from_best(best, priced, 0, 0))
}

pub fn solve_convertible_curve_quote_upfront_hedge_and_novation_bnb<const Q: usize>(
    grid: &PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q>,
) -> Result<ConvertibleCurveQuoteUpfrontReportV14, ConvertibleCurveQuoteSearchErrorV14> {
    let axes = grid.axis_count();
    let mut indices = vec![0; axes];
    let mut best: Option<(usize, Vec<usize>, PolicyEval<Q>)> = None;
    let mut priced = 0usize;
    let mut pruned = 0usize;

    if axes == 0 {
        let value =
            grid.evaluate(&[])
                .map_err(|cause| ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank: 0,
                    scenario: 0,
                    set: 0,
                    cause,
                })?;
        if value.feasible {
            best = Some((0, Vec::new(), value));
        }
        priced = 1;
    } else {
        let mut visitor = UpfrontBnbVisitor {
            grid,
            indices: &mut indices,
            best: &mut best,
            priced: &mut priced,
            pruned: &mut pruned,
        };
        visitor.visit(0, 0, 0.0)?;
    }
    Ok(grid.report_from_best(best, priced, pruned, 0))
}

pub fn verify_convertible_curve_quote_upfront_enclosures_v14<const Q: usize>(
    grid: &PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q>,
) -> Result<usize, ConvertibleCurveQuoteSearchErrorV14> {
    fn verify_node<const Q: usize>(
        grid: &PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q>,
        depth: usize,
        rank: usize,
        partial_lower: f64,
        indices: &mut [usize],
        checked: &mut usize,
    ) -> Result<f64, ConvertibleCurveQuoteSearchErrorV14> {
        if rank >= grid.budget {
            return Ok(f64::INFINITY);
        }
        let mut min_leaf = f64::INFINITY;
        if depth == grid.axis_count() {
            let value = grid.evaluate(indices).map_err(|cause| {
                ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank,
                    scenario: 0,
                    set: 0,
                    cause,
                }
            })?;
            if value.feasible {
                min_leaf = value.objective;
            }
            return Ok(min_leaf);
        }
        for choice in 0..grid.radices[depth] {
            indices[depth] = choice;
            let child_rank = rank + choice * grid.suffix_cardinalities[depth + 1];
            let child_min = verify_node(
                grid,
                depth + 1,
                child_rank,
                add_down(partial_lower, grid.axis_lower_bounds[depth][choice]),
                indices,
                checked,
            )?;
            min_leaf = min_leaf.min(child_min);
        }
        let certified = add_down(partial_lower, grid.suffix_lower_bounds[depth]);
        if certified > min_leaf {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Leaf {
                rank,
                scenario: 0,
                set: 0,
                cause: AscotXvaError::Numerical("invalid upfront subtree enclosure"),
            });
        }
        *checked += 1;
        Ok(min_leaf)
    }
    if grid.axis_count() == 0 {
        return Ok(0);
    }
    let mut indices = vec![0; grid.axis_count()];
    let mut checked = 0;
    verify_node(grid, 0, 0, 0.0, &mut indices, &mut checked)?;
    Ok(checked)
}

impl ConvertibleCurveQuoteUpfrontReportV14 {
    pub fn validate_against<const Q: usize>(
        &self,
        grid: &PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q>,
    ) -> Result<(), ConvertibleCurveQuoteSearchErrorV14> {
        if self.total_points != grid.total || self.canonical_points != grid.budget {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Leaf {
                rank: 0,
                scenario: 0,
                set: 0,
                cause: AscotXvaError::InvalidInput("upfront report/grid cardinality mismatch"),
            });
        }
        if self.priced_leaves > self.canonical_points
            || self.pruned_points > self.canonical_points
            || self.uncertified_nodes > self.canonical_points
            || self.priced_leaves + self.pruned_points + self.uncertified_nodes
                > self.canonical_points
            || (matches!(self.status, HedgeSearchStatus::GlobalGridOptimum)
                && (self.canonical_points != self.total_points || self.winner.is_none()))
            || (matches!(self.status, HedgeSearchStatus::InfeasibleGrid) && self.winner.is_some())
            || (matches!(self.status, HedgeSearchStatus::BudgetLimitedBestFound)
                && (self.canonical_points >= self.total_points || self.winner.is_none()))
        {
            return Err(ConvertibleCurveQuoteSearchErrorV14::Leaf {
                rank: 0,
                scenario: 0,
                set: 0,
                cause: AscotXvaError::InvalidInput("upfront report status/count identity mismatch"),
            });
        }
        if let Some(w) = &self.winner {
            if w.rank >= grid.budget || w.decision_indices.len() != grid.axis_count() {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank: w.rank,
                    scenario: 0,
                    set: 0,
                    cause: AscotXvaError::InvalidInput("upfront winner index mismatch"),
                });
            }
            let expected = grid.evaluate(&w.decision_indices).map_err(|cause| {
                ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank: w.rank,
                    scenario: 0,
                    set: 0,
                    cause,
                }
            })?;
            let same_bits = |a: &[f64], b: &[f64]| {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            };
            if expected.objective.to_bits() != w.objective.to_bits()
                || expected.compressed.to_bits() != w.compressed_gross.to_bits()
                || expected.novated.to_bits() != w.novated_gross.to_bits()
                || expected.remaining != w.stage_remaining_signed_lots
                || !same_bits(&expected.stage_cash, &w.stage_cash)
                || !same_bits(&expected.stage_fees, &w.stage_execution_fees)
                || !same_bits(&expected.limits, &w.limits)
                || expected.channels != w.quote_channels
                || expected.desk_channels != w.desk_quote_channels
            {
                return Err(ConvertibleCurveQuoteSearchErrorV14::Leaf {
                    rank: w.rank,
                    scenario: 0,
                    set: 0,
                    cause: AscotXvaError::InvalidInput("upfront winner reconstruction mismatch"),
                });
            }
        }
        Ok(())
    }

    pub fn financial_bits_equal(&self, other: &Self) -> bool {
        fn eq_winner(
            a: &Option<ConvertibleCurveQuoteUpfrontWinnerV14>,
            b: &Option<ConvertibleCurveQuoteUpfrontWinnerV14>,
        ) -> bool {
            match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.rank == b.rank
                        && a.decision_indices == b.decision_indices
                        && a.objective.to_bits() == b.objective.to_bits()
                        && a.stage_remaining_signed_lots == b.stage_remaining_signed_lots
                        && a.stage_cash
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(b.stage_cash.iter().map(|x| x.to_bits()))
                        && a.stage_execution_fees
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(b.stage_execution_fees.iter().map(|x| x.to_bits()))
                        && a.compressed_gross.to_bits() == b.compressed_gross.to_bits()
                        && a.novated_gross.to_bits() == b.novated_gross.to_bits()
                        && a.limits
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(b.limits.iter().map(|x| x.to_bits()))
                        && a.quote_channels == b.quote_channels
                        && a.desk_quote_channels == b.desk_quote_channels
                }
                _ => false,
            }
        }
        eq_winner(&self.winner, &other.winner)
    }
}
