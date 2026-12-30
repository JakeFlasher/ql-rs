mod common;
use ccb::*;
use std::collections::BTreeMap;

fn day(n: u8) -> Date {
    Date::from_ymd(2024, 1, n).unwrap()
}

fn policy() -> ConversionDeliveryPolicy {
    ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    }
}

#[test]
fn signed_and_unsigned_amounts_reduce_before_narrowing() {
    // 1/(3d) +- 1/(5d). The common denominator 15d does not
    // fit before reduction, while both answers do.
    let d = 1u128 << 125;
    let a = ExactRatio::new(1, 3 * d).unwrap();
    let b = ExactRatio::new(1, 5 * d).unwrap();
    assert_eq!(
        a.plus(&b).unwrap(),
        ExactRatio::new(1, 15 * (d / 8)).unwrap()
    );
    assert_eq!(
        a.minus(&b).unwrap(),
        ExactRatio::new(1, 15 * (d / 2)).unwrap()
    );
    let a = ExactValueV11::new(1, 3 * d).unwrap();
    let b = ExactValueV11::new(1, 5 * d).unwrap();
    assert_eq!(
        a.checked_add(&b).unwrap(),
        ExactValueV11::new(1, 15 * (d / 8)).unwrap()
    );
    assert_eq!(
        a.checked_sub(&b).unwrap(),
        ExactValueV11::new(1, 15 * (d / 2)).unwrap()
    );
    assert_eq!(
        b.checked_sub(&a).unwrap(),
        ExactValueV11::new(-1, 15 * (d / 2)).unwrap()
    );
    let zero = ExactValueV11::from_fen(0).unwrap();
    let min = ExactValueV11::new(i128::MIN, 1).unwrap();
    let max = ExactValueV11::new(i128::MAX, 1).unwrap();
    assert_eq!(min.checked_add(&zero).unwrap(), min);
    assert!(zero.checked_sub(&min).is_err());
    assert_eq!(
        ccb::__internal_test_hooks::v11_gain(&max, &min).unwrap(),
        ExactRatio::integer(u128::MAX)
    );
    let a = ExactRatio::new(u128::MAX - 2, d).unwrap();
    assert_eq!(
        a.plus(&a).unwrap(),
        ExactRatio::new(u128::MAX - 2, d / 2).unwrap()
    );
    assert!(
        ExactRatio::integer(u128::MAX)
            .plus(&ExactRatio::integer(1))
            .is_err()
    );
    assert!(
        ExactRatio::integer(1)
            .minus(&ExactRatio::integer(2))
            .is_err()
    );
}

#[test]
fn rank_quotas_can_fit_even_when_total_demand_exceeds_fen() {
    let demands = BTreeMap::from([
        ("a".to_owned(), ExactRatio::integer(u128::MAX)),
        ("b".to_owned(), ExactRatio::integer(u128::MAX)),
    ]);
    let (paid, r) = allocate_w15_rank_v15(3, &demands).unwrap();
    assert_eq!((paid["a"], paid["b"]), (2, 1));
    assert_eq!(r["a"], ExactValueV11::new(-1, 2).unwrap());
    assert_eq!(r["b"], ExactValueV11::new(1, 2).unwrap());
    let mut invalid = demands;
    invalid.get_mut("a").unwrap().denominator = 0;
    assert!(allocate_w15_rank_v15(0, &invalid).is_err());
}

#[test]
fn contractual_decimals_are_multiplied_before_converting_to_whole_shares() {
    let mut spec = common::base_cb_spec("redemptions", day(2), day(3), day(30), day(3), 10., 100.);
    let actions = [4, 5, 8, 9, 10, 11, 12, 15].map(|n| CorporateAction::PartialRedemption {
        effective_date: day(n),
        fraction: 0.123456789012345,
        source_id: format!("redeem-{n}"),
    });
    spec.corporate_actions = actions.to_vec();
    let policy = policy();
    let c = common::resolve_sse_2024(spec, day(3));
    // Exact decimal values of 1000 (1 - 0.123456789012345)^k, split at a 10-yuan strike.
    for (n, shares, cash) in [
        (8, 67., 3.472692850327381),
        (9, 59., 0.32791670352868424),
        (15, 34., 8.4870492395283),
    ] {
        let d = resolve_conversion_delivery(&c, day(n), 10., 11., &policy).unwrap();
        assert_eq!((d.shares, d.fixed_cash), (shares, cash));
    }
    // A wide decimal residual must round just once, even without amortization.
    let spec = common::base_cb_spec(
        "residual",
        day(2),
        day(3),
        day(30),
        day(3),
        462.97581234929356,
        100.,
    );
    let c = common::resolve_sse_2024(spec, day(3));
    let d = resolve_conversion_delivery(&c, day(3), 494.69255806, 11., &policy).unwrap();
    // 494.69255806 * 100 - 106 * 462.97581234929356.
    assert_eq!((d.shares, d.fixed_cash), (106., 393.8196969748826));
}

#[test]
fn delivery_slices_use_the_exact_share_remainder_and_exclude_accrual() {
    let market = common::flat_market(day(3), vec![1.], 0., Some(0.), 15., 0., None);
    let cfg = JumpAfvPideConfig::default();
    let slices = |c: &ResolvedConvertibleBond, date| {
        price_conversion_delivery_slices(c, &market, None, &cfg, &policy(), &[date], &[])
    };
    for (strike, fraction, shares, cash) in [
        (10., 0.9, 1., 0.),
        (1.2, 0.46, 45., 0.),
        (1.2, 0.4600000000000001, 44., 1.19999999999999),
    ] {
        let mut s = common::base_cb_spec("slice", day(2), day(3), day(10), day(3), strike, 100.);
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: day(5),
                fraction,
                source_id: "partial".into(),
            });
        let c = common::resolve_sse_2024(s, day(3));
        let claim = resolve_conversion_delivery(&c, day(8), 1., market.spot, &policy()).unwrap();
        assert_eq!((claim.shares, claim.fixed_cash), (shares, cash));
        let result = slices(&c, day(8));
        if cash == 0. {
            let values = &result.unwrap().values[0];
            assert!((values[values.len() / 2] - market.spot * shares).abs() < 1e-10);
        } else {
            assert!(matches!(result, Err(CbPricingError::UnsupportedClause(_))));
        }
    }
    let mut s = common::base_cb_spec("accrual", day(2), day(3), day(10), day(3), 10., 100.);
    s.conversion.accrued_interest = true;
    s.coupons.push(CouponPeriod {
        start_date: day(2),
        end_date: day(10),
        payment_date: day(10),
        kind: CouponKind::Fixed { rate: 0.0365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = common::resolve_sse_2024(s, day(3));
    let values = &slices(&c, day(3)).unwrap().values[0];
    assert!((values[values.len() / 2] - 150.01).abs() < 1e-10);
}

#[test]
fn conversion_accrues_the_resolved_coupon_once_in_cash_until_ex_date() {
    let mut s = common::base_cb_spec("accrual", day(2), day(3), day(10), day(3), 10., 100.);
    s.face_per_unit = 1000.;
    s.conversion.initial_ratio = 100.;
    s.conversion_settlement.accrued_interest_on_conversion = true;
    s.coupons.push(CouponPeriod {
        start_date: day(2),
        end_date: day(10),
        payment_date: day(10),
        kind: CouponKind::Fixed { rate: 0.01 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 1,
        fixing_date: None,
    });
    for (date, days) in [(day(3), 1.), (day(8), 6.), (day(9), 0.)] {
        let c = common::resolve_sse_2024(s.clone(), date);
        let claim = resolve_conversion_delivery(&c, date, 2., 15., &policy()).unwrap();
        let one_unit = exercise_accrued_amount(&c.coupons, date, 1000.);
        assert!((one_unit - 10. * days / 365.).abs() < 1e-15);
        assert_eq!(claim.shares, 200.);
        assert_eq!(claim.fixed_cash, 2. * one_unit);
    }
}

#[test]
fn a_positive_cash_remainder_cannot_underflow_into_a_whole_share_claim() {
    let mut s = common::base_cb_spec("small", day(2), day(3), day(31), day(3), 1., 100.);
    s.face_per_unit = 1e-4;
    s.conversion.initial_ratio = s.face_per_unit;
    s.corporate_actions = [
        4, 5, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26, 29, 30, 31,
    ]
    .map(|n| CorporateAction::PartialRedemption {
        effective_date: day(n),
        fraction: 0.9999999999999999,
        source_id: format!("repay-{n}"),
    })
    .to_vec();
    let c = common::resolve_sse_2024(s, day(3));
    let claim = |n| resolve_conversion_delivery(&c, day(n), 1., 15., &policy());
    // The contractual decimal balance moves from 1e-308 to 1e-324.
    assert_eq!(claim(30).unwrap().fixed_cash, 1e-308);
    assert!(matches!(claim(31), Err(CbPricingError::ResourceLimit(_))));
}

#[test]
fn delivery_cannot_invent_a_future_cum_dividend_spot() {
    let mut s = common::base_cb_spec("dividend", day(2), day(3), day(10), day(3), 10., 100.);
    s.instrument_class = InstrumentClass::Exchangeable;
    s.corporate_actions.push(CorporateAction::Dividend {
        ex_date: day(5),
        amount_per_share: 5.,
        source_id: "div".into(),
    });
    let c = common::resolve_sse_2024(s.clone(), day(3));
    let market = common::flat_market(day(3), vec![1.], 0., Some(0.), 20., 0., None);
    let mut cfg = JumpAfvPideConfig::default();
    cfg.risk.include_greeks = false;
    let election = |c, date| resolve_conversion_delivery(c, date, 1., 15., &policy());
    assert_eq!(election(&c, day(4)).unwrap().shares, 10.);
    for err in [
        election(&c, day(8)).unwrap_err(),
        price_conversion_delivery_slices(&c, &market, None, &cfg, &policy(), &[day(8)], &[])
            .unwrap_err(),
        price_cb_with_conversion_delivery_policy(&c, &market, None, &cfg, &policy()).unwrap_err(),
    ] {
        assert!(matches!(err, CbPricingError::UnsupportedClause(_)));
    }
    s.conversion.exchangeable_dividend_rule = ExchangeableDividendRule::AdditiveConversionPrice;
    let c = common::resolve_sse_2024(s, day(3));
    assert_eq!(election(&c, day(8)).unwrap().shares, 20.);
}

#[test]
fn sequential_conversion_terms() {
    let d = |day| Date::from_ymd(2024, 1, day).unwrap();
    let mut spec = common::base_cb_spec("splits", d(2), d(3), d(30), d(3), 100., 100.);
    spec.corporate_actions = [4, 5]
        .map(|day| CorporateAction::CapitalReduction {
            effective_date: d(day),
            factor: 1e-154,
            source_id: format!("reduce-{day}"),
        })
        .to_vec();
    let result = resolve_contract(
        spec.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        d(3),
        None,
    );
    let c = result.unwrap();
    let before = try_conversion_terms_at(&c, Some(d(5)), false).unwrap();
    assert!(before.0.is_finite() && before.1 > 0.);
    assert_eq!(
        try_conversion_terms_at(&c, Some(d(5)), true),
        Err(CbResolveError::State(CbStateError::InvalidTerms {
            date: d(5)
        }))
    );
}
