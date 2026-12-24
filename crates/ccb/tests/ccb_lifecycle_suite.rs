mod common;

use ccb::*;
use ql_math::PhiloxRng;

fn d(month: u8, day: u8) -> Date {
    Date::from_ymd(2024, month, day).unwrap()
}

fn spec(maturity: Date) -> ConvertibleBondSpec {
    common::base_cb_spec(
        "wave2-lifecycle",
        Date::from_ymd(2023, 12, 29).unwrap(),
        d(1, 2),
        maturity,
        maturity,
        10.0,
        100.0,
    )
}

fn resolve(spec: ConvertibleBondSpec, valuation: Date) -> ResolvedConvertibleBond {
    common::resolve_with_calendar(
        spec,
        &ChinaExchangeCalendar::sse_2012_2026().unwrap(),
        valuation,
    )
}

fn market(valuation: Date, spot: f64, volatility: f64) -> ConvertibleMarketSnapshot {
    common::flat_market(valuation, vec![0.5, 2.0], 0.0, None, spot, volatility, None)
}

fn price(contract: &ResolvedConvertibleBond, spot: f64) -> f64 {
    price_lsmc_cb(
        contract,
        &market(contract.valuation_date, spot, 0.0),
        &LsmcConfig {
            num_paths: 16,
            enable_extended_clauses: true,
            ..LsmcConfig::default()
        },
    )
    .unwrap()
    .total_price
}

fn trigger(threshold: f64, direction: TriggerDirection, days: usize) -> TriggerRule {
    TriggerRule {
        threshold,
        direction,
        required_days: days,
        window_days: days.max(30),
        missing_policy: MissingObservationPolicy::Skip,
    }
}

fn put(start: Date, end: Date, rule: TriggerRule) -> HolderPutWindow {
    common::holder_put(start, end, 150.0, false, Some(rule))
}

fn call(start: Date, end: Date, rule: TriggerRule) -> IssuerCallWindow {
    common::issuer_call(start, end, 80.0, false, Some(rule))
}

#[test]
fn default_clock_observes_every_2024_exchange_close_once() {
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let expected = (0..366)
        .map(|day| d(1, 1).add_days(day))
        .filter(|date| calendar.is_business_day(*date).unwrap())
        .collect::<Vec<_>>();
    let valuation = Date::from_ymd(2023, 12, 29).unwrap();
    let mut s = spec(d(12, 31));
    s.holder_puts.push(put(
        d(1, 2),
        d(12, 31),
        trigger(1.0, TriggerDirection::Less, expected.len()),
    ));
    let contract = resolve(s.clone(), valuation);
    assert_eq!(contract.future_exchange_dates, expected);
    let config = LsmcConfig::default();
    assert_eq!(config.steps_per_year, 242);
    let report = price_lsmc_cb(&contract, &market(valuation, 1.0, 0.0), &config).unwrap();
    assert_eq!(report.total_price, 150.0);
    assert!(
        report
            .diagnostics
            .capability
            .details
            .contains(&format!("exchange-closes:{}", expected.len()))
    );

    // More diffusion points must not become extra qualifying observations.
    s.holder_puts[0].trigger = Some(trigger(1.0, TriggerDirection::Less, expected.len() + 1));
    let refined = price_lsmc_cb(
        &resolve(s, valuation),
        &market(valuation, 1.0, 0.0),
        &LsmcConfig {
            num_paths: 16,
            steps_per_year: 1000,
            ..config
        },
    )
    .unwrap();
    assert_eq!(refined.total_price, 100.0);
    assert!(
        refined
            .diagnostics
            .capability
            .details
            .contains(&format!("exchange-closes:{}", expected.len()))
    );
}

#[test]
fn distinct_call_put_and_reset_rules_use_their_own_counters() {
    let valuation = d(1, 2);
    for first_active in [false, true] {
        let mut s = spec(d(4, 1));
        let call_rules = if first_active {
            [0.01, 10.0]
        } else {
            [10.0, 0.01]
        };
        s.issuer_calls = vec![
            call(
                d(1, 3),
                d(1, 31),
                trigger(call_rules[0], TriggerDirection::AtLeast, 15),
            ),
            call(
                d(3, 1),
                d(3, 29),
                trigger(call_rules[1], TriggerDirection::AtLeast, 15),
            ),
        ];
        assert!((price(&resolve(s, valuation), 1.0) - 80.0).abs() < 1e-12);

        let mut s = spec(d(4, 1));
        let put_rules = if first_active {
            [1.0, 0.01]
        } else {
            [0.01, 1.0]
        };
        s.holder_puts = vec![
            put(
                d(1, 3),
                d(1, 31),
                trigger(put_rules[0], TriggerDirection::Less, 15),
            ),
            put(
                d(3, 1),
                d(3, 29),
                trigger(put_rules[1], TriggerDirection::Less, 15),
            ),
        ];
        assert!((price(&resolve(s, valuation), 1.0) - 150.0).abs() < 1e-12);
    }

    let mut s = spec(d(3, 4));
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let mut first = reset(d(1, 31), 4.0, "reused-reset-source");
    first.trigger = Some(trigger(0.1, TriggerDirection::Less, 15));
    let mut second = reset(d(3, 1), 8.0, "reused-reset-source");
    second.trigger = Some(trigger(0.8, TriggerDirection::Less, 15));
    s.resets = vec![first, second];
    assert!((price(&resolve(s, valuation), 5.0) - 62.5).abs() < 1e-12);
}

#[test]
fn antithetic_standard_error_matches_independent_pair_averages() {
    let valuation = d(1, 2);
    let mut s = spec(d(1, 31));
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let contract = resolve(s, valuation);
    let config = LsmcConfig {
        num_paths: 1024,
        steps_per_year: 1,
        ..LsmcConfig::default()
    };
    let sigma = 0.35;
    let spot = 20.0;
    let rate = 0.035;
    let mut snapshot = market(valuation, spot, sigma);
    for (time, discount) in snapshot
        .discount_curve
        .times
        .iter()
        .zip(&mut snapshot.discount_curve.discounts)
    {
        *discount = (-rate * time).exp();
    }
    let report = price_lsmc_cb(&contract, &snapshot, &config).unwrap();
    let rng = PhiloxRng::new(config.seed);
    let pairs = (0..config.num_paths / 2)
        .map(|pair| {
            let mut terminal = [spot; 2];
            let mut previous = valuation;
            for (index, date) in contract.future_exchange_dates.iter().enumerate() {
                let dt = (*date - previous) as f64 / 365.0;
                let z = rng.normal4(pair as u64, (index + 1) as u32)[0];
                terminal[0] *= ((rate - 0.5 * sigma * sigma) * dt + sigma * dt.sqrt() * z).exp();
                terminal[1] *= ((rate - 0.5 * sigma * sigma) * dt - sigma * dt.sqrt() * z).exp();
                previous = *date;
            }
            let maturity = (contract.spec.spec.maturity_date - valuation) as f64 / 365.0;
            5.0 * (terminal[0] + terminal[1]) * (-rate * maturity).exp()
        })
        .collect::<Vec<_>>();
    let mean = pairs.iter().sum::<f64>() / pairs.len() as f64;
    let se = (pairs
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / ((pairs.len() - 1) * pairs.len()) as f64)
        .sqrt();
    assert!((report.total_price - mean).abs() < 1e-10);
    assert!(se.is_finite() && se > 0.0);
    assert!((report.monte_carlo_confidence_interval().standard_error - se).abs() < 1e-12);
}

fn reset(date: Date, target: f64, source_id: &str) -> ResetRule {
    ResetRule {
        effective_date: date,
        lower_bound: 1.0,
        upper_bound: None,
        reset_price: target,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: source_id.into(),
    }
}

fn replay(s: &ConvertibleBondSpec, closes: &[DailyClose], valuation: Date) -> ConvertibleState {
    replay_historical(
        &s.clone().validate().unwrap(),
        &CbHistoricalState {
            closes,
            corporate_actions: &s.corporate_actions,
            observed_at: Timestamp("2024-12-31T15:00:00+08:00".into()),
            missing_observation_policy: MissingObservationPolicy::Skip,
        },
        valuation,
    )
    .unwrap()
    .0
}

#[test]
fn sequential_resets_and_interleaved_actions_agree_in_replay_resolution_and_lsmc() {
    for interleaved in [false, true] {
        let mut s = spec(d(1, 12));
        s.conversion_settlement.price_decimals = 2;
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        let mut second = reset(d(1, 10), 9.0, "second");
        second.lower_bound = 9.0;
        s.resets = vec![second, reset(d(1, 5), 8.0, "first")];
        let mut final_spot = 20.0;
        let expected_price = if interleaved {
            s.corporate_actions = vec![
                CorporateAction::Dividend {
                    ex_date: d(1, 9),
                    amount_per_share: 1.0,
                    source_id: "dividend".into(),
                },
                CorporateAction::BonusOrSplit {
                    effective_date: d(1, 8),
                    factor: 1.3,
                    source_id: "split".into(),
                },
            ];
            final_spot = final_spot / 1.3 - 1.0;
            5.15
        } else {
            8.0
        };
        let contract = resolve(s.clone(), d(1, 2));
        assert_eq!(contract.current_conversion_price_on(d(1, 5)), 8.0);
        assert_eq!(
            contract.current_conversion_price_on(d(1, 10)),
            expected_price
        );
        let reset_prices = contract
            .event_book
            .events
            .iter()
            .filter_map(|event| {
                if let EventKind::Reset { price, .. } = event.kind {
                    Some(price)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(reset_prices, vec![8.0, expected_price]);
        let mut historical_spec = s.clone();
        historical_spec
            .corporate_actions
            .extend(s.resets.iter().map(|reset| CorporateAction::DownwardReset {
                effective_date: reset.effective_date,
                new_price: reset.reset_price,
                source_id: reset.source_id.clone(),
            }));
        let historical = replay(&historical_spec, &[], d(1, 11));
        assert_eq!(historical.conversion_price, expected_price);
        assert_eq!(historical.conversion_ratio, 100.0 / expected_price);
        let anchored = resolve_contract(
            s.clone().validate().unwrap(),
            &ChinaExchangeCalendar::sse_2024().unwrap(),
            d(1, 11),
            Some(&CbHistoricalState {
                closes: &[],
                corporate_actions: &historical_spec.corporate_actions,
                observed_at: Timestamp("2024-01-11T15:00:00+08:00".into()),
                missing_observation_policy: MissingObservationPolicy::Skip,
            }),
        )
        .unwrap();
        assert_eq!(anchored.state.conversion_price, historical.conversion_price);
        assert_eq!(anchored.state.conversion_ratio, historical.conversion_ratio);
        assert!((price(&contract, 20.0) - final_spot * historical.conversion_ratio).abs() < 1e-10);
    }
}

#[test]
fn rounded_split_and_capital_reduction_preserve_face_value() {
    for (factor, expected) in [(1.3, 7.69), (0.7, 14.29)] {
        let mut s = spec(d(1, 12));
        s.conversion_settlement.price_decimals = 2;
        s.corporate_actions.push(if factor > 1.0 {
            CorporateAction::BonusOrSplit {
                effective_date: d(1, 5),
                factor,
                source_id: "split".into(),
            }
        } else {
            CorporateAction::CapitalReduction {
                effective_date: d(1, 5),
                factor,
                source_id: "reduction".into(),
            }
        });
        let historical = replay(&s, &[], d(1, 8));
        assert_eq!(historical.conversion_price, expected);
        assert_eq!(historical.conversion_ratio, 100.0 / expected);
        assert!((historical.conversion_price * historical.conversion_ratio - 100.0).abs() < 1e-12);
        assert_eq!(
            resolve(s, d(1, 2)).current_conversion_price_on(d(1, 8)),
            expected
        );
    }
}

fn close(date: Date, spot: f64) -> DailyClose {
    DailyClose {
        date,
        close: Some(spot),
        observed_at: Timestamp("2024-01-12T15:00:00+08:00".into()),
        status: ObservationStatus::Traded,
        published_at: None,
        effective_at: None,
        revision_of: None,
    }
}

fn delivery_policy() -> ConversionDeliveryPolicy {
    ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    }
}

#[test]
fn each_resolved_dividend_changes_terms_once_even_with_a_reused_source() {
    let m = market(d(1, 3), 20.0, 0.0);
    let mut cfg = JumpAfvPideConfig::default();
    cfg.afv.smoothing_width = 0.0;
    cfg.afv.time_steps = 24;
    cfg.risk.include_greeks = false;
    cfg.diagnostics.include_convergence = false;
    let policy = delivery_policy();
    for second in [d(1, 7), d(1, 10)] {
        let mut s = spec(d(1, 12));
        s.conversion_settlement.price_decimals = 2;
        for (ex_date, amount_per_share) in [(d(1, 6), 1.0), (second, 2.0)] {
            s.corporate_actions.push(CorporateAction::Dividend {
                ex_date,
                amount_per_share,
                source_id: "dividend".into(),
            });
        }
        let historical = replay(&s, &[], d(1, 10));
        let c = resolve(s, d(1, 3));
        assert_eq!(historical.conversion_price, 7.0);
        assert_eq!(c.current_conversion_price_on(d(1, 7)), 10.0);
        assert_eq!(c.try_current_conversion_price_on(d(1, 10)), Ok(7.0));
        let rolled = try_roll_cb_lifecycle(&c, 7, None).unwrap();
        assert_eq!(rolled.contract.state.conversion_price, 7.0);
        assert!((price(&c, 20.0) - 17.0 * historical.conversion_ratio).abs() < 1e-10);
        let delivery =
            price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &policy).unwrap();
        // A 100-unit face at strike 7 delivers fourteen shares and two units of cash.
        assert!((delivery.model_price - (14.0 * 17.0 + 2.0)).abs() < 1e-10);
    }
}

#[test]
fn exchangeable_dividends_share_rules_spot_references_and_serde_defaults() {
    let mut s = spec(d(1, 12));
    s.instrument_class = InstrumentClass::Exchangeable;
    s.conversion_settlement.price_decimals = 2;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.corporate_actions = vec![
        CorporateAction::Dividend {
            ex_date: d(1, 5),
            amount_per_share: 1.0,
            source_id: "div1".into(),
        },
        CorporateAction::Dividend {
            ex_date: d(1, 9),
            amount_per_share: 1.0,
            source_id: "div2".into(),
        },
    ];
    let tape = [
        close(d(1, 4), 20.0),
        close(d(1, 5), 19.0),
        close(d(1, 9), 18.0),
    ];
    assert_eq!(replay(&s, &tape, d(1, 10)).conversion_price, 9.0);
    assert!((price(&resolve(s.clone(), d(1, 2)), 20.0) - 200.0).abs() < 1e-10);
    // A scalar future path has no cum-dividend reference; K is not a spot proxy.
    let proportional = resolve(s.clone(), d(1, 2));
    assert_eq!(
        proportional.try_current_conversion_price_on(d(1, 4)),
        Ok(10.0)
    );
    assert_eq!(
        try_conversion_terms_at(&proportional, Some(d(1, 5)), false),
        Ok((10.0, 10.0))
    );
    assert_eq!(
        proportional.try_current_conversion_price_on(d(1, 5)),
        Err(CbResolveError::State(
            CbStateError::MissingDividendReference { date: d(1, 5) }
        ))
    );
    let validated = s.clone().validate().unwrap();
    let history = CbHistoricalState {
        closes: &[],
        corporate_actions: &s.corporate_actions,
        observed_at: Timestamp("2024-12-31T15:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    };
    assert_eq!(
        replay_historical(&validated, &history, d(1, 10)).unwrap_err(),
        CbDataError::MissingObservation { date: d(1, 5) }
    );
    for reference in [None, Some(0.0), Some(f64::NAN), Some(f64::INFINITY)] {
        let (mut strike, mut ratio) = (10.0, 10.0);
        assert_eq!(
            try_apply_corporate_action_to_terms(
                &validated,
                &mut strike,
                &mut ratio,
                &s.corporate_actions[0],
                reference
            ),
            Err(CbStateError::MissingDividendReference { date: d(1, 5) })
        );
        assert_eq!((strike, ratio), (10.0, 10.0));
    }
    let (mut strike, mut ratio) = (10.0, 10.0);
    for (action, spot) in s.corporate_actions.iter().zip([20.0, 19.0]) {
        try_apply_corporate_action_to_terms(
            &validated,
            &mut strike,
            &mut ratio,
            action,
            Some(spot),
        )
        .unwrap();
    }
    assert_eq!(strike, 9.0);
    assert!((strike * ratio - 100.0).abs() < 1e-12);

    s.conversion.exchangeable_dividend_rule = ExchangeableDividendRule::AdditiveConversionPrice;
    let contract = resolve(s.clone(), d(1, 2));
    assert_eq!(contract.current_conversion_price_on(d(1, 5)), 9.0);
    assert_eq!(contract.current_conversion_price_on(d(1, 9)), 8.0);
    assert_eq!(contract.try_current_conversion_price_on(d(1, 9)), Ok(8.0));
    assert_eq!(replay(&s, &[], d(1, 10)).conversion_price, 8.0);
    let historical = replay(&s, &tape, d(1, 10));
    assert_eq!(historical.conversion_price, 8.0);
    assert_eq!(historical.conversion_ratio, 12.5);
    assert!((price(&contract, 20.0) - 225.0).abs() < 1e-10);
    let encoded = serde_json::to_value(&s.conversion).unwrap();
    assert_eq!(
        serde_json::from_value::<ConversionTerms>(encoded.clone()).unwrap(),
        s.conversion
    );
    let mut legacy = encoded;
    legacy
        .as_object_mut()
        .unwrap()
        .remove("exchangeable_dividend_rule");
    assert_eq!(
        serde_json::from_value::<ConversionTerms>(legacy)
            .unwrap()
            .exchangeable_dividend_rule,
        ExchangeableDividendRule::ProportionalSpot
    );
}

#[test]
fn exchange_calendars_close_makeup_weekends_but_raw_calendars_remain_configurable() {
    let released = ChinaExchangeCalendar::sse_2012_2026().unwrap();
    for calendar in [
        ChinaExchangeCalendar::sse_2024().unwrap(),
        ChinaExchangeCalendar::szse_2024().unwrap(),
    ] {
        assert!(!calendar.is_business_day(d(10, 12)).unwrap());
        for day in 0..366 {
            let date = d(1, 1).add_days(day);
            assert_eq!(
                calendar.is_business_day(date).unwrap(),
                released.is_business_day(date).unwrap(),
                "{date:?}"
            );
        }
        let mut raw_version = calendar.version.clone();
        raw_version.id = "raw-2024".into();
        let raw = ChinaExchangeCalendar::from_version(raw_version).unwrap();
        assert!(raw.is_business_day(d(10, 12)).unwrap());
        let custom =
            ChinaExchangeCalendar::from_released_snapshot(calendar.version, &[], &[d(10, 12)])
                .unwrap();
        assert!(custom.is_business_day(d(10, 12)).unwrap());
    }
}

#[test]
fn delayed_coupon_accrual_retains_unpaid_cash_and_respects_ex_coupon_entitlement() {
    let mut unpaid = ResolvedCoupon {
        accrual_start: d(4, 1),
        accrual_end: d(10, 1),
        payment_date: d(10, 8),
        accrual_fraction: 0.5,
        rate: Some(0.04),
        amount: Some(2.0),
        ex_coupon_date: None,
    };
    let next = ResolvedCoupon {
        accrual_start: d(10, 1),
        accrual_end: Date::from_ymd(2025, 4, 1).unwrap(),
        payment_date: Date::from_ymd(2025, 4, 1).unwrap(),
        ..unpaid
    };
    let valuation = d(10, 7);
    let earned = accrued_interest(&unpaid, valuation, 100.0);
    assert_eq!(earned.amount, 2.0);
    assert_eq!(earned.fraction, 1.0);
    let next_accrual = accrued_interest(&next, valuation, 100.0).amount;
    assert_eq!(
        exercise_accrued_amount(&[unpaid, next], valuation, 100.0),
        2.0 + next_accrual
    );
    assert_eq!(
        exercise_accrued_amount(&[next, unpaid], valuation, 100.0),
        2.0 + next_accrual
    );
    unpaid.ex_coupon_date = Some(d(9, 30));
    assert_eq!(
        exercise_accrued_amount(&[unpaid, next], valuation, 100.0),
        next_accrual
    );
    assert_eq!(accrued_interest(&unpaid, d(10, 8), 100.0).amount, 0.0);

    // Resolve an earned coupon on an open session before its holiday-delayed
    // payment, so the analytics regression also exercises calendar resolution.
    let mut terms = spec(next.payment_date);
    terms.coupons = vec![
        CouponPeriod {
            start_date: d(4, 1),
            end_date: d(9, 29),
            payment_date: d(10, 1),
            kind: CouponKind::Fixed { rate: 0.04 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        },
        CouponPeriod {
            start_date: d(9, 29),
            end_date: next.accrual_end,
            payment_date: next.payment_date,
            kind: CouponKind::Fixed { rate: 0.04 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        },
    ];
    let mut contract = resolve(terms, d(9, 30));
    assert_eq!(contract.coupons[0].payment_date, d(10, 8));
    let unpaid_amount = contract.coupons[0].amount.unwrap();
    let current = accrued_interest(&contract.coupons[1], contract.valuation_date, 100.0);
    let total = unpaid_amount + current.amount;
    assert!((accrued_interest_per_100(&contract) - total).abs() < 1e-12);
    let report = clean_dirty_report(&contract, 100.0);
    assert_eq!(report.amount, total);
    assert_eq!(report.fraction, 1.0 + current.fraction);
    assert_eq!(report.dirty_price, 100.0 + total);
    contract.coupons[0].ex_coupon_date = Some(contract.valuation_date);
    assert!((accrued_interest_per_100(&contract) - current.amount).abs() < 1e-12);
    assert_eq!(
        clean_dirty_report(&contract, 100.0).dirty_price,
        100.0 + current.amount
    );
}

#[test]
fn independent_conversion_ratio_and_principal_scaling_agree_across_engines() {
    for face in [1e-8, 100.0, 250.0] {
        let mut terms = spec(d(1, 12));
        terms.face_per_unit = face;
        terms.conversion.initial_price = 25.0;
        terms.conversion.initial_ratio = face / 25.0;
        terms.clone().validate().unwrap();
        let mut rounded = terms.clone();
        rounded.conversion.initial_ratio *= 1.0 + 0.5e-4;
        rounded.validate().unwrap();
        for multiplier in [0.5, 2.0] {
            let mut independent = terms.clone();
            independent.conversion.initial_ratio *= multiplier;
            independent.validate().unwrap();
        }
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad = terms.clone();
            bad.conversion.initial_ratio = invalid;
            assert!(bad.validate().is_err());
            let mut bad = terms.clone();
            bad.conversion.initial_price = invalid;
            assert!(bad.validate().is_err());
        }
    }
    for multiplier in [0.5, 1.0, 2.0] {
        for repayment_date in [d(1, 4), d(1, 9)] {
            let mut terms = spec(d(1, 12));
            terms.face_per_unit = 250.0;
            terms.conversion.initial_price = 25.0;
            terms.conversion.initial_ratio = 10.0 * multiplier;
            terms.corporate_actions = vec![
                CorporateAction::BonusOrSplit {
                    effective_date: d(1, 5),
                    factor: 2.0,
                    source_id: "split".into(),
                },
                CorporateAction::DownwardReset {
                    effective_date: d(1, 8),
                    new_price: 10.0,
                    source_id: "reset".into(),
                },
                CorporateAction::PartialRedemption {
                    effective_date: repayment_date,
                    fraction: 0.5,
                    source_id: "repayment".into(),
                },
            ];
            let contract = resolve(terms.clone(), d(1, 2));
            let snapshot = market(d(1, 2), 100.0, 0.0);
            let afv = price_afv_pde(
                &contract,
                &snapshot,
                &AfvPdeConfig {
                    enable_extended_clauses: true,
                    smoothing_width: 0.0,
                    ..Default::default()
                },
                &DiagnosticsRequest {
                    include_convergence: false,
                    ..Default::default()
                },
            )
            .unwrap();
            // Half of face is cash; surviving shares retain the independent ratio multiplier.
            for actual in [afv.total_price, price(&contract, 100.0)] {
                assert!(
                    (actual - (125.0 + 625.0 * multiplier)).abs() < 1e-7,
                    "{actual}"
                );
            }
            let state = replay(&terms, &[], d(1, 10));
            assert_eq!(state.outstanding_principal, 125.0);
            assert_eq!(state.conversion_price, 10.0);
            assert_eq!(state.conversion_ratio, 12.5 * multiplier);
            let anchored = resolve_contract(
                terms.validate().unwrap(),
                &contract.calendar,
                d(1, 10),
                Some(&CbHistoricalState {
                    closes: &[],
                    corporate_actions: &contract.spec.spec.corporate_actions,
                    observed_at: Timestamp("2024-01-10T15:00:00+08:00".into()),
                    missing_observation_policy: MissingObservationPolicy::Skip,
                }),
            )
            .unwrap();
            let mut no_split = contract.spec.spec.clone();
            no_split.corporate_actions.remove(0);
            let mut scheduled_reset = no_split.clone();
            scheduled_reset
                .corporate_actions
                .retain(|action| !matches!(action, CorporateAction::DownwardReset { .. }));
            scheduled_reset.resets.push(ResetRule {
                effective_date: d(1, 8),
                lower_bound: 10.0,
                upper_bound: None,
                reset_price: 10.0,
                trigger: None,
                floor_ratio: None,
                source_id: "scheduled-reset".into(),
                statutory_floor: None,
            });
            let scheduled_reset = resolve(scheduled_reset, d(1, 2));
            let no_split = resolve(no_split, d(1, 2));
            // Compare share entitlements across all engines on a common stock path;
            // the split itself is already reflected in the historical anchor's spot.
            for (contract, spot, expected) in [
                (&no_split, 100.0, 125.0 + 1250.0 * multiplier),
                (&scheduled_reset, 100.0, 125.0 + 1250.0 * multiplier),
                (&anchored, 50.0, 625.0 * multiplier),
            ] {
                let snapshot = market(contract.valuation_date, spot, 0.0);
                let diagnostics = DiagnosticsRequest {
                    include_convergence: false,
                    ..Default::default()
                };
                let tf = price_tf_lattice(
                    contract,
                    &snapshot,
                    &TfLatticeConfig {
                        enable_extended_clauses: true,
                        include_convergence: false,
                        ..Default::default()
                    },
                    &diagnostics,
                )
                .unwrap();
                let afv = price_afv_pde(
                    contract,
                    &snapshot,
                    &AfvPdeConfig {
                        enable_extended_clauses: true,
                        smoothing_width: 0.0,
                        ..Default::default()
                    },
                    &diagnostics,
                )
                .unwrap();
                let hybrid = price_hybrid_amc_cb(
                    contract,
                    &snapshot,
                    &HwHazardCbModel {
                        rate_volatility: 0.0,
                        hazard_log_volatility: 0.0,
                        ..Default::default()
                    },
                    None,
                    &LsmcConfig {
                        num_paths: 16,
                        enable_extended_clauses: true,
                        ..Default::default()
                    },
                )
                .unwrap();
                for actual in [
                    tf.total_price,
                    afv.total_price,
                    price(contract, spot),
                    hybrid.total_price,
                ] {
                    assert!((actual - expected).abs() < 1e-7, "{actual} vs {expected}");
                }
            }
        }
    }
}

#[test]
fn historical_actions_and_equity_closes_reject_invalid_domains() {
    let terms = spec(d(1, 12)).validate().unwrap();
    let replay = |actions: &[CorporateAction], closes: &[DailyClose]| {
        replay_historical(
            &terms,
            &CbHistoricalState {
                closes,
                corporate_actions: actions,
                observed_at: Timestamp("2024-01-12T15:00:00+08:00".into()),
                missing_observation_policy: MissingObservationPolicy::Skip,
            },
            d(1, 12),
        )
    };
    for fraction in [-1.0, 0.0, 1.0, 1.01, f64::NAN, f64::INFINITY] {
        assert!(
            replay(
                &[CorporateAction::PartialRedemption {
                    effective_date: d(1, 5),
                    fraction,
                    source_id: "invalid-redemption".into()
                }],
                &[]
            )
            .is_err(),
            "{fraction}"
        );
    }
    for action in [
        CorporateAction::BonusOrSplit {
            effective_date: d(1, 5),
            factor: 0.0,
            source_id: "bad".into(),
        },
        CorporateAction::Dividend {
            ex_date: d(1, 5),
            amount_per_share: -1.0,
            source_id: "bad".into(),
        },
        CorporateAction::DownwardReset {
            effective_date: d(1, 5),
            new_price: f64::NAN,
            source_id: "bad".into(),
        },
    ] {
        assert!(replay(&[action], &[]).is_err());
    }
    let valid = CorporateAction::PartialRedemption {
        effective_date: d(1, 5),
        fraction: 0.5,
        source_id: "valid".into(),
    };
    assert_eq!(
        replay(std::slice::from_ref(&valid), &[])
            .unwrap()
            .0
            .outstanding_principal,
        50.0
    );
    assert!(matches!(
        replay(&[valid.clone(), valid], &[]),
        Err(CbDataError::ConflictingObservation { .. })
    ));
    for spot in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(replay(&[], &[close(d(1, 5), spot)]).is_err());
    }
    let suspended = DailyClose {
        close: None,
        status: ObservationStatus::Suspended,
        ..close(d(1, 5), 1.0)
    };
    assert!(replay(&[], &[suspended]).is_ok());
}

#[test]
fn clean_dirty_requires_finite_positive_face_and_finite_arithmetic() {
    for face in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(clean_dirty_from_amount(100.0, 1.0, face).is_err());
    }
    assert!(clean_dirty_from_amount(100.0, f64::MAX, f64::MIN_POSITIVE).is_err());
    assert!(clean_dirty_from_amount(f64::MAX, f64::MAX, 100.0).is_err());
    assert_eq!(
        clean_dirty_from_amount(100.0, -1.0, 250.0).unwrap(),
        (100.0, 99.6)
    );
}

#[test]
fn floating_coupon_resolution_rejects_malformed_curves_and_clamps_past_fixings() {
    let mut terms = spec(d(4, 1));
    terms.coupons = vec![CouponPeriod {
        start_date: d(1, 2),
        end_date: d(4, 1),
        payment_date: d(4, 1),
        kind: CouponKind::Floating {
            index: "SHIBOR-3M".into(),
            spread: 0.001,
        },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: Some(d(1, 2)),
    }];
    let terms = terms.validate().unwrap();
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut paid = terms.spec.clone();
    paid.coupons[0].end_date = d(1, 5);
    paid.coupons[0].payment_date = d(1, 5);
    assert!(matches!(
        resolve_contract(paid.validate().unwrap(), &calendar, d(1, 8), None),
        Err(CbPricingError::Contract(
            CbContractError::UnsupportedClause(_)
        ))
    ));
    for curve in [
        ForwardRateCurve {
            times: vec![],
            rates: vec![],
        },
        ForwardRateCurve {
            times: vec![0.0],
            rates: vec![],
        },
        ForwardRateCurve {
            times: vec![0.0, 1.0],
            rates: vec![0.02, f64::NAN],
        },
        ForwardRateCurve {
            times: vec![0.0, f64::INFINITY],
            rates: vec![0.02, 0.03],
        },
        ForwardRateCurve {
            times: vec![1.0, 0.0],
            rates: vec![0.02, 0.03],
        },
    ] {
        assert!(curve.validate().is_err());
        assert!(resolve_coupons_with_curve_at(&terms, &calendar, d(1, 2), Some(&curve)).is_err());
        assert!(
            resolve_contract_with_forward_curve(terms.clone(), &calendar, d(1, 2), None, &curve)
                .is_err()
        );
    }
    let curve = ForwardRateCurve::new(vec![0.0, 1.0], vec![-0.02, -0.01]).unwrap();
    let today =
        resolve_contract_with_forward_curve(terms.clone(), &calendar, d(1, 2), None, &curve)
            .unwrap();
    assert_eq!(today.coupons[0].rate, Some(-0.019));
    for fixing_date in [None, Some(d(1, 2))] {
        let mut past = terms.spec.clone();
        past.coupons[0].fixing_date = fixing_date;
        for forward in [&curve, &curve.bumped(0.05).unwrap()] {
            let resolved = resolve_contract_with_forward_curve(
                past.clone().validate().unwrap(),
                &calendar,
                d(1, 3),
                None,
                forward,
            )
            .unwrap();
            assert_eq!(resolved.coupons[0].rate, Some(forward.rate_at(0.0) + 0.001));
        }
    }
}

#[test]
fn scalar_trigger_mixtures_count_only_eligible_exchange_sessions() {
    for (valuation, start, end, required, active) in [
        (d(1, 5), d(1, 5), d(1, 8), 2, false),
        (d(1, 5), d(1, 5), d(1, 9), 2, true),
        (d(9, 30), d(9, 30), d(10, 8), 2, false),
        (d(9, 30), d(9, 30), d(10, 9), 2, true),
        (d(1, 2), d(1, 8), d(1, 9), 3, false),
    ] {
        let mut terms = spec(end.add_days(1));
        let rule = TriggerRule {
            window_days: 6,
            required_days: required,
            threshold: 1.0,
            direction: TriggerDirection::Less,
            missing_policy: MissingObservationPolicy::Skip,
        };
        terms.holder_puts.push(put(start, end, rule));
        let contract = resolve(terms, valuation);
        let snapshot = market(valuation, 1.0, 0.0);
        let diagnostics = DiagnosticsRequest {
            include_convergence: false,
            ..Default::default()
        };
        for steps in [8, 64] {
            let config = AfvPdeConfig {
                spot_nodes: 31,
                time_steps: steps,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                smoothing_width: 0.0,
                ..Default::default()
            };
            let ift =
                price_afv_pde_with_ift_greeks(&contract, &snapshot, &config, &diagnostics).unwrap();
            let expected = if active { 150.0 } else { 100.0 };
            assert!(
                (ift.pde_result.total_price - expected).abs() < 1e-8,
                "{valuation:?} to {end:?}: {}",
                ift.pde_result.total_price
            );
            assert_eq!(
                ift.pde_result,
                price_afv_pde(&contract, &snapshot, &config, &diagnostics).unwrap()
            );
            let tf = price_tf_lattice(
                &contract,
                &snapshot,
                &TfLatticeConfig {
                    steps_per_year: steps,
                    future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                    include_convergence: false,
                    ..Default::default()
                },
                &diagnostics,
            )
            .unwrap();
            assert!((tf.total_price - expected).abs() < 1e-8);
        }
    }
}

#[test]
fn scalar_call_trigger_restarts_after_waiver_and_protection() {
    for protected in [false, true] {
        let mut terms = spec(d(1, 12));
        let rule = TriggerRule {
            window_days: 6,
            required_days: 2,
            threshold: 1.0,
            direction: TriggerDirection::Less,
            missing_policy: MissingObservationPolicy::Skip,
        };
        let mut window = call(d(1, 2), d(1, 8), rule);
        if protected {
            window.hard_protection_until = Some(d(1, 5));
        } else {
            window.call_waivers.push(CallWaiverWindow {
                start_date: d(1, 2),
                end_date: d(1, 5),
                source_id: "waiver".into(),
            });
        }
        terms.issuer_calls.push(window);
        let contract = resolve(terms, d(1, 2));
        let snapshot = market(d(1, 2), 1.0, 0.2);
        let result = price_afv_pde_with_ift_greeks(
            &contract,
            &snapshot,
            &AfvPdeConfig {
                spot_nodes: 31,
                time_steps: 32,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            &DiagnosticsRequest {
                include_convergence: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((result.pde_result.total_price - 100.0).abs() < 1e-7);
    }
}

#[test]
fn fixed_income_bridges_allow_standard_schedules_but_reject_restrictions_and_redemptions() {
    let valuation = d(1, 2);
    let mut base = spec(d(4, 1));
    base.conversion.window_start = valuation;
    let snapshot = market(valuation, 10.0, 0.2);
    let supported = resolve(base.clone(), valuation);
    assert!(to_ql_step_up_convertible_spec(&supported, &snapshot, None, None, false).is_ok());
    assert!(to_ql_afv_convertible_spec(&supported, &snapshot, None).is_ok());
    for change in 0..7 {
        let mut terms = base.clone();
        match change {
            0 => terms.transfer_restrictions.restricted = true,
            1 => terms.transfer_restrictions.conversion_lockup_until = Some(d(1, 3)),
            2 => terms.conversion.window_start = d(1, 3),
            3 => terms
                .conversion
                .suspension_windows
                .push(ConversionSuspension {
                    start_date: valuation,
                    end_date: d(1, 3),
                }),
            4 | 5 => {
                let mut window = call(valuation, d(3, 29), TriggerRule::default());
                window.trigger = None;
                if change == 4 {
                    window.start_date = d(1, 3);
                } else {
                    window.hard_protection_until = Some(d(1, 3));
                }
                terms.issuer_calls.push(window);
            }
            _ => terms
                .corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date: d(1, 5),
                    fraction: 0.5,
                    source_id: "repayment".into(),
                }),
        }
        let contract = resolve(terms, valuation);
        if matches!(change, 2 | 4) {
            assert!(
                to_ql_step_up_convertible_spec(&contract, &snapshot, None, None, false).is_ok()
            );
            assert!(to_ql_afv_convertible_spec(&contract, &snapshot, None).is_ok());
            continue;
        }
        assert!(
            matches!(
                to_ql_step_up_convertible_spec(&contract, &snapshot, None, None, false),
                Err(CbPricingError::UnsupportedClause(_))
            ),
            "change {change}"
        );
        assert!(
            matches!(
                to_ql_afv_convertible_spec(&contract, &snapshot, None),
                Err(CbPricingError::UnsupportedClause(_))
            ),
            "change {change}"
        );
    }
    let mut bad = snapshot;
    bad.currency = Currency::Usd;
    assert!(matches!(
        to_ql_afv_convertible_spec(&supported, &bad, None),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn afv_resource_limit_counts_event_enriched_time_steps() {
    let mut terms = spec(d(1, 31));
    terms.holder_puts.push(HolderPutWindow {
        start_date: d(1, 3),
        end_date: d(1, 30),
        price: 90.0,
        clean_price: false,
        notice_days: 0,
        trigger: None,
    });
    let contract = resolve(terms, d(1, 2));
    let snapshot = market(d(1, 2), 1.0, 0.2);
    let config = AfvPdeConfig {
        spot_nodes: 15,
        time_steps: 8,
        max_working_cells: 120,
        ..Default::default()
    };
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    assert!(matches!(
        price_afv_pde(&contract, &snapshot, &config, &diagnostics),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(matches!(
        price_afv_pde_with_ift_greeks(&contract, &snapshot, &config, &diagnostics),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn interval_principal_uses_adjusted_future_events_and_historical_anchor() {
    let mut s = spec(d(1, 12));
    s.face_per_unit = 200.0;
    s.conversion.initial_ratio = 20.0;
    s.corporate_actions = vec![
        CorporateAction::PartialRedemption {
            effective_date: d(1, 3),
            fraction: 0.2,
            source_id: "past".into(),
        },
        CorporateAction::PartialRedemption {
            effective_date: d(1, 7),
            fraction: 0.25,
            source_id: "future1".into(),
        },
        CorporateAction::PartialRedemption {
            effective_date: d(1, 10),
            fraction: 0.5,
            source_id: "future2".into(),
        },
    ];
    let c = resolve_contract(
        s.clone().validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        d(1, 4),
        Some(&CbHistoricalState {
            closes: &[],
            corporate_actions: &s.corporate_actions,
            observed_at: Timestamp("2024-01-04T16:00:00+08:00".into()),
            missing_observation_policy: MissingObservationPolicy::Skip,
        }),
    )
    .unwrap();
    assert_eq!(c.state.outstanding_principal, 160.0);
    assert_eq!(
        c.state.principal_schedule,
        vec![(d(1, 8), 120.0), (d(1, 10), 60.0)]
    );
    for (time, expected) in [
        (0.0, 160.0),
        (4.0 / 365.0 - 1e-12, 160.0),
        (4.0 / 365.0, 120.0),
        (5.5 / 365.0, 120.0),
        (6.0 / 365.0, 60.0),
        (1.0, 60.0),
    ] {
        assert_eq!(c.outstanding_principal_after_events_at(time), expected);
    }
    let cash: f64 = c
        .event_book
        .events
        .iter()
        .filter(|e| e.date > c.valuation_date && matches!(e.kind, EventKind::Redemption))
        .map(|e| e.cash_amount)
        .sum();
    assert_eq!(cash, 160.0);
    // Dated storage remains correct after a theta-style origin shift and state clone.
    let mut shifted = c.clone();
    shifted.valuation_date = d(1, 9);
    shifted.state.outstanding_principal = 120.0;
    assert_eq!(shifted.outstanding_principal_after_events_at(0.0), 120.0);
    assert_eq!(
        shifted.outstanding_principal_after_events_at(1.0 / 365.0),
        60.0
    );
}

#[test]
fn amortization_collisions_and_cashflow_order_at_dated_default() {
    let mut s = spec(d(1, 12));
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 7),
            fraction: 0.25,
            source_id: "first".into(),
        });
    for (default_date, principal) in [(d(1, 5), 100.0), (d(1, 8), 75.0), (d(1, 9), 75.0)] {
        s.default_terms.default_date = Some(default_date);
        let c = resolve(s.clone(), d(1, 2));
        let event = c
            .events_on(default_date)
            .iter()
            .find(|e| matches!(e.kind, EventKind::Default))
            .unwrap();
        assert_eq!(event.cash_amount, principal * s.default_terms.recovery_rate);
        assert_eq!(c.outstanding_principal_after_events_at(6.0 / 365.0), 75.0);
    }
    s.default_terms.default_date = None;
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 8),
            fraction: 0.5,
            source_id: "second".into(),
        });
    assert!(matches!(
        resolve_contract(
            s.validate().unwrap(),
            &ChinaExchangeCalendar::sse_2024().unwrap(),
            d(1, 2),
            None
        ),
        Err(CbPricingError::Contract(
            CbContractError::UnsupportedClause(_)
        ))
    ));
}

fn w7_reset(date: Date, floor: f64) -> ResetRule {
    ResetRule {
        effective_date: date,
        lower_bound: 1.0,
        upper_bound: None,
        reset_price: 4.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: Some(StatutoryResetFloor {
            audited_bps: Some(floor),
            ..Default::default()
        }),
        source_id: "w7-reset".into(),
    }
}
fn w7_coupon(date: Date) -> CouponPeriod {
    CouponPeriod {
        start_date: d(1, 2),
        end_date: date,
        payment_date: date,
        kind: CouponKind::Fixed {
            rate: 3.65 / (date - d(1, 2)) as f64,
        },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    }
}
fn w7_config() -> LsmcConfig {
    LsmcConfig {
        num_paths: 32,
        steps_per_year: 1,
        basis_degree: 0,
        enable_extended_clauses: true,
        ..Default::default()
    }
}

#[test]
fn w7_f06_exact_floor_tick_projection_and_infeasible_caps() {
    for (floor, expected) in [
        (5.004, 5.01),
        (5.0, 5.0),
        (5.0_f64.next_up(), 5.01),
        (5.0_f64.next_down(), 5.0),
    ] {
        assert_eq!(
            project_reset_price(5.0, floor, None, 10.0, 2),
            Some(expected)
        );
        let mut s = spec(d(1, 10));
        s.conversion_settlement.price_decimals = 2;
        s.resets.push(w7_reset(d(1, 9), floor));
        let c = resolve(s, d(1, 8));
        assert!(
            c.events_on(d(1, 9))
                .iter()
                .any(|e| matches!(e.kind,EventKind::Reset {price,..} if price==expected))
        );
    }
    assert_eq!(project_reset_price(4.0, 5.004, Some(5.005), 10.0, 2), None);
    assert_eq!(project_reset_price(4.0, 10.001, None, 10.0, 2), None);
    assert_eq!(
        project_reset_price(10.0_f64.next_down(), 0.0, None, 20.0, 0),
        Some(10.0)
    );
}

#[test]
fn w7_f07_root_and_next_session_reset_are_applied_once() {
    for date in [d(1, 8), d(1, 9)] {
        let mut s = spec(d(1, 9));
        s.maturity_redemption_pct = 106.0;
        s.resets.push(w7_reset(date, 5.0));
        let c = resolve(s, d(1, 8));
        let m = market(d(1, 8), 8.0, 0.0);
        let r = price_lsmc_cb(&c, &m, &w7_config()).unwrap();
        assert_eq!(r.total_price, 160.0);
        assert_eq!(r.exercise_summary.prob_conversion, 1.0);
        let mut anchored = c.clone();
        anchored.state.conversion_price = 5.0;
        anchored.state.conversion_ratio = 20.0;
        assert_eq!(
            price_lsmc_cb(&anchored, &m, &w7_config())
                .unwrap()
                .total_price,
            160.0
        );
    }
}

#[test]
fn w7_f08_terminal_options_compare_ex_distribution_and_priority() {
    for kind in 0..4 {
        let mut s = spec(d(1, 9));
        s.maturity_redemption_pct = 106.0;
        s.coupons.push(w7_coupon(d(1, 9)));
        if kind == 0 || kind == 3 {
            s.holder_puts.push(HolderPutWindow {
                price: if kind == 3 { 120.0 } else { 95.0 },
                trigger: None,
                ..put(d(1, 9), d(1, 9), trigger(1.0, TriggerDirection::Less, 1))
            });
        }
        if kind == 1 || kind == 3 {
            s.issuer_calls.push(IssuerCallWindow {
                price: 110.0,
                trigger: None,
                ..call(d(1, 9), d(1, 9), trigger(1.0, TriggerDirection::Greater, 1))
            });
        }
        let mut c = resolve(s, d(1, 8));
        let m = market(d(1, 8), if kind == 2 { 10.65 } else { 5.0 }, 0.0);
        let expected = [107.0, 107.0, 107.5, 111.0][kind];
        assert!(
            (price_lsmc_cb(&c, &m, &w7_config()).unwrap().total_price - expected).abs() < 1e-10
        );
        if kind == 3 {
            c.event_book.conflict_policy.priority.swap(1, 2);
            assert_eq!(
                price_lsmc_cb(&c, &m, &w7_config()).unwrap().total_price,
                121.0
            );
        }
    }
}

#[test]
fn w7_f10_dated_default_preserves_contractual_coupon_and_policy() {
    for accrued in [false, true] {
        for policy in [
            DefaultResolutionPolicy::BondRecovery,
            DefaultResolutionPolicy::CashSettlement,
        ] {
            let mut s = spec(d(1, 10));
            s.default_terms.default_date = Some(d(1, 9));
            s.default_terms.accrued_coupon = accrued;
            s.default_terms.policy = policy;
            s.default_terms.recovery_rate = 0.4;
            s.coupons.push(w7_coupon(d(1, 9)));
            let c = resolve(s, d(1, 8));
            let r = price_lsmc_cb(&c, &market(d(1, 8), 1.0, 0.0), &w7_config()).unwrap();
            assert_eq!(r.total_price, 40.0 + f64::from(accrued));
            assert_eq!(
                try_roll_cb_lifecycle(&c, 2, None).unwrap().paid_cash,
                r.total_price
            );
            assert_eq!(r.exercise_summary.prob_default, 1.0);
        }
    }
}

#[test]
fn w7_f11_callable_policy_estimate_is_not_floored_by_straight_debt() {
    let mut s = spec(d(1, 10));
    s.maturity_redemption_pct = 106.0;
    s.issuer_calls.push(IssuerCallWindow {
        price: 95.0,
        trigger: None,
        ..call(
            d(1, 8),
            d(1, 10),
            trigger(1.0, TriggerDirection::Greater, 1),
        )
    });
    let c = resolve(s, d(1, 8));
    let r = evaluate_lsmc_primal_dual_bounds(&c, &market(d(1, 8), 5.0, 0.0), &w7_config()).unwrap();
    assert_eq!(r.primal_lower_bound, 95.0);
    assert_eq!(r.dual_upper_bound, 95.0);
    assert_eq!(r.duality_gap, 0.0);
    assert_eq!(r.dual_standard_error, 0.0);
    assert!(r.bond_floor > r.primal_lower_bound);
}

#[test]
fn w7_f12_dual_child_history_and_coupon_have_deterministic_oracles() {
    let mut s = spec(d(1, 10));
    s.coupons.push(w7_coupon(d(1, 9)));
    s.holder_puts.push(HolderPutWindow {
        price: 150.0,
        ..put(
            d(1, 9),
            d(1, 9),
            TriggerRule {
                threshold: 1.0,
                required_days: 1,
                window_days: 1,
                direction: TriggerDirection::Less,
                ..Default::default()
            },
        )
    });
    s.resets.push(w7_reset(d(1, 9), 5.0));
    let c = resolve(s, d(1, 8));
    let m = market(d(1, 8), 4.0, 0.0);
    let r = evaluate_lsmc_primal_dual_bounds(&c, &m, &w7_config()).unwrap();
    assert_eq!(r.primal_lower_bound, 151.0);
    assert!((r.dual_upper_bound - 151.0).abs() < 1e-9);
    assert!(
        evaluate_lsmc_primal_dual_bounds(
            &c,
            &m,
            &LsmcConfig {
                daily_stock_price_limit_pct: Some(0.1),
                ..w7_config()
            }
        )
        .is_err()
    );
}

#[test]
fn w7_f13_f14_dividend_tangent_and_odd_antithetic_clusters() {
    let c = resolve(spec(d(1, 10)), d(1, 8));
    let mut m = market(d(1, 8), 20.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: d(1, 9),
        amount: 1.0,
    });
    for count in [31, 32] {
        let r = evaluate_lsmc_pathwise_lr_greeks(
            &c,
            &m,
            &LsmcConfig {
                num_paths: count,
                ..w7_config()
            },
            &DiagnosticsRequest::default(),
        )
        .unwrap();
        assert!((r.pathwise_delta - 10.0).abs() < 1e-12);
        assert!((r.bump_delta - 10.0).abs() < 1e-10);
        assert_eq!(r.pathwise_delta_se, 0.0);
    }
}

#[test]
fn w7_f18_effective_lag_uses_either_field_and_rejects_conflicts() {
    let mut s = spec(d(1, 15));
    s.conversion.window_start = d(1, 5);
    let c = resolve(s, d(1, 5));
    for (a, b) in [(2, 0), (0, 2), (2, 2)] {
        let mut c = c.clone();
        c.spec.spec.conversion.settlement_lag_days = a;
        c.spec.spec.conversion_settlement.settlement_lag_days = b;
        assert_eq!(c.conversion_settlement_date(d(1, 5)).unwrap(), d(1, 9));
    }
    let mut c = c;
    c.spec.spec.conversion.settlement_lag_days = 1;
    c.spec.spec.conversion_settlement.settlement_lag_days = 2;
    assert!(c.conversion_settlement_date(d(1, 5)).is_err());
}

#[test]
fn w7_f19_f20_event_groups_and_nested_terms_validate_on_creation_and_decode() {
    let call = EventKind::IssuerCall {
        price: 100.0,
        clean_price: false,
        notice_days: 0,
        trigger: None,
    };
    let put = EventKind::HolderPut {
        price: 100.0,
        clean_price: false,
        trigger: None,
    };
    let event = |kind, id: &str| ResolvedEvent {
        date: d(1, 9),
        phase: EventPhase::Exercise,
        priority: EventPriority(300),
        kind,
        cash_amount: 100.0,
        source_id: id.into(),
    };
    for ids in [["a", "b", "c"], ["c", "a", "b"], ["b", "c", "a"]] {
        assert!(
            ResolvedEventBook::new(
                vec![
                    event(call.clone(), ids[0]),
                    event(put.clone(), ids[1]),
                    event(call.clone(), ids[2])
                ],
                Default::default()
            )
            .is_err()
        );
    }
    let book = ResolvedEventBook::new(
        vec![event(call.clone(), "a"), event(put, "b")],
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        serde_json::from_value::<ResolvedEventBook>(serde_json::to_value(&book).unwrap()).unwrap(),
        book
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for kind in [
            EventKind::IssuerCall {
                price: bad,
                clean_price: false,
                notice_days: 0,
                trigger: None,
            },
            EventKind::Reset {
                price: 5.0,
                lower_bound: 1.0,
                upper_bound: Some(bad),
                trigger: None,
            },
            EventKind::HolderPut {
                price: 100.0,
                clean_price: false,
                trigger: Some(TriggerRule {
                    threshold: bad,
                    ..Default::default()
                }),
            },
        ] {
            assert!(ResolvedEventBook::new(vec![event(kind, "bad")], Default::default()).is_err());
        }
    }
    let mut json = serde_json::to_value(book).unwrap();
    json["events"][0]["kind"]["IssuerCall"]["price"] = serde_json::json!(-1.0);
    assert!(serde_json::from_value::<ResolvedEventBook>(json).is_err());
}

#[test]
fn w7_f21_serialized_trigger_invariants_fail_before_observation() {
    let state = FutureTriggerPathState::new(TriggerRule {
        window_days: 3,
        ..Default::default()
    })
    .unwrap();
    let json = serde_json::to_value(&state).unwrap();
    assert_eq!(
        serde_json::from_value::<FutureTriggerPathState>(json.clone()).unwrap(),
        state
    );
    for (field, value) in [
        ("observations", serde_json::json!([])),
        ("cursor", serde_json::json!(30)),
        ("qualifying_days", serde_json::json!(31)),
        ("observations_seen", serde_json::json!(1)),
    ] {
        let mut bad = json.clone();
        bad[field] = value;
        assert!(serde_json::from_value::<FutureTriggerPathState>(bad).is_err());
    }
    let space = TriggerStateSpace::new(
        TriggerRule {
            window_days: 3,
            required_days: 2,
            ..Default::default()
        },
        8,
    )
    .unwrap();
    let mut bad = serde_json::to_value(space).unwrap();
    bad["state_count"] = serde_json::json!(1024);
    assert!(serde_json::from_value::<TriggerStateSpace>(bad).is_err());
}

#[test]
fn w7_f14_greek_errors_use_whole_antithetic_clusters_with_odd_singleton() {
    let c = resolve(spec(d(1, 9)), d(1, 8));
    let mut m = market(d(1, 8), 20.0, 0.2);
    m.dividends.push(DiscreteDividend {
        date: d(1, 9),
        amount: 1.0,
    });
    let cfg = LsmcConfig {
        num_paths: 31,
        ..w7_config()
    };
    let report =
        evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default()).unwrap();
    let rng = PhiloxRng::new(cfg.seed);
    let dt = 1.0_f64 / 365.0;
    let mut delta = Vec::new();
    let mut gamma = Vec::new();
    let mut vega = Vec::new();
    for path in 0..31 {
        let z = rng.normal4((path / 2) as u64, 1)[0] * if path % 2 == 0 { 1.0 } else { -1.0 };
        let j = (-0.5 * 0.2 * 0.2 * dt + 0.2 * dt.sqrt() * z).exp();
        delta.push(10.0 * j);
        gamma.push(10.0 * j * (z / (20.0 * 0.2 * dt.sqrt()) - 1.0 / 20.0));
        vega.push(200.0 * j * (-0.2 * dt + dt.sqrt() * z));
    }
    let stats = |samples: &[f64]| {
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let clusters = samples.len().div_ceil(2);
        let variance = samples
            .chunks(2)
            .map(|c| (c.iter().sum::<f64>() - c.len() as f64 * mean).powi(2))
            .sum::<f64>();
        (
            mean,
            (variance * clusters as f64 / (clusters - 1) as f64).sqrt() / samples.len() as f64,
        )
    };
    for ((mean, se), actual, error) in [
        (
            stats(&delta),
            report.pathwise_delta,
            report.pathwise_delta_se,
        ),
        (stats(&gamma), report.lr_gamma, report.lr_gamma_se),
        (
            stats(&vega),
            report.pathwise_lr_vega,
            report.pathwise_lr_vega_se,
        ),
    ] {
        assert!((mean - actual).abs() < 1e-10);
        assert!((se - error).abs() < 1e-10);
    }
    let qmc = price_lsmc_cb(
        &c,
        &m,
        &LsmcConfig {
            sampling_method: LsmcSamplingMethod::HaltonQmc,
            ..cfg
        },
    )
    .unwrap();
    assert!(
        qmc.monte_carlo_confidence_interval()
            .ci_95_half_width
            .is_nan()
    );
    let single = price_lsmc_cb(
        &c,
        &m,
        &LsmcConfig {
            num_paths: 2,
            ..cfg
        },
    )
    .unwrap();
    assert!(
        single
            .monte_carlo_confidence_interval()
            .standard_error
            .is_infinite()
    );
}

#[test]
fn w7_f12_nested_child_trigger_matches_one_step_digital_stock_oracle() {
    let mut s = spec(d(1, 9));
    s.holder_puts.push(HolderPutWindow {
        price: 150.0,
        ..put(
            d(1, 9),
            d(1, 9),
            TriggerRule {
                threshold: 1.0,
                window_days: 1,
                required_days: 1,
                direction: TriggerDirection::Less,
                ..Default::default()
            },
        )
    });
    let c = resolve(s, d(1, 8));
    let sigma = 0.2 * 365.0_f64.sqrt();
    let m = market(d(1, 8), 10.0, sigma);
    let cfg = LsmcConfig {
        num_paths: 2048,
        ..w7_config()
    };
    let r = evaluate_lsmc_primal_dual_bounds(&c, &m, &cfg).unwrap();
    // 150 below K, ten shares above K; both truncated lognormal probabilities are Phi(0.1).
    let oracle = 250.0 * ql_math::norm_cdf(0.1);
    assert!(
        (r.dual_upper_bound - oracle).abs() < 5.0 * r.dual_standard_error + 0.05,
        "{r:?}; oracle={oracle}"
    );
    assert!((r.primal_lower_bound - oracle).abs() < 5.0 * r.primal_standard_error + 0.05);
}

fn w8_lifecycle_game(c: &ResolvedConvertibleBond) -> CbInstitutionalGameConfig {
    let policy = CbResetHistoryPolicy {
        call: CounterRestart::PreserveContemporaneousComparisons,
        reset: CounterRestart::NextEligibleClose,
        put: CounterRestart::PreserveContemporaneousComparisons,
    };
    CbInstitutionalGameConfig {
        initial_state: CbInstitutionalState {
            market_node: 0,
            strike_ticks: 100000,
            principal_per_unit: 100.0,
            issue_cb_units: 1.0,
            existing_shares: 10.0,
            economic_book_equity: 500.0,
            audited_bps: None,
            firm_assets: 500.0,
            histories: Default::default(),
            averages: vec![],
            call_decision_due: false,
            reset_decision_due: false,
            noncall_through: None,
            nonreset_through: None,
            pending_vote: None,
            interest_year: 0,
            annual_put: AnnualPutState::NotTriggered,
            pending: vec![],
        },
        market_nodes: (0..3)
            .map(|i| CbInstitutionalMarketNode {
                observation: TradingAverageObservation {
                    date: c.valuation_date.add_days(i),
                    close: 5.0,
                    turnover_minor_units: 500,
                    volume_shares: 1,
                },
                audited_bps_update: None,
                asset_gross_return: 1.0,
                stock_trading_open: true,
                conversion_service_open: true,
                successors: if i < 2 {
                    vec![(i as usize + 1, 1.0)]
                } else {
                    vec![]
                },
                interval_default_probability: 0.0,
            })
            .collect(),
        issuance_regime: CbIssuanceRegime::Public,
        conversion_eligible_from: c.valuation_date,
        delivered_shares_transferable_from: c.valuation_date,
        history_policy: policy,
        adjustment_history_policy: policy,
        average_normalizations: vec![],
        shareholders: ShareholderVoteStructure::default(),
        objective: IssuerGovernanceObjective::MaximizeExistingShareholderValue,
        candidate_reset_ticks: vec![],
        board_to_meeting_dates: vec![],
        lawful_decline_call_end_dates: vec![],
        lawful_decline_reset_end_dates: vec![],
        call_notice_dates: vec![],
        put_declaration_windows: vec![],
        par_floor: None,
        max_joint_states: 10000,
    }
}
#[test]
fn w8_r2_f05_f06_amortized_notice_default_and_post_call_claim_oracles() {
    let mut s = spec(d(1, 5));
    s.default_terms.default_date = Some(d(1, 5));
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.5,
            source_id: "notice-amortization".into(),
        });
    s.coupons.push(CouponPeriod {
        start_date: d(1, 2),
        end_date: d(1, 4),
        payment_date: d(1, 4),
        kind: CouponKind::Fixed { rate: 1.825 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s, d(1, 3));
    let mut cfg = w8_lifecycle_game(&c);
    let dates = CbResolvedNoticeDates {
        announcement: d(1, 3),
        last_trade: d(1, 3),
        last_conversion: d(1, 5),
        registration: d(1, 5),
        payment: d(1, 5),
    };
    cfg.initial_state.pending = vec![
        CbPendingInstitutionalClaim::Call {
            dates,
            cash_per_unit: 110.0,
        },
        CbPendingInstitutionalClaim::EarnedCoupon {
            payment: d(1, 4),
            cash_per_unit: 2.0,
        },
    ];
    let r = solve_cb_institutional_governance_game(&c, &market(d(1, 3), 5.0, 0.0), &cfg).unwrap();
    assert!((r.holder_price_per_unit - 73.0).abs() < 1e-12); // 50 amortization + 1 coupon + 2 earned + .4*50 remaining debt.
    let mut s = spec(d(1, 5));
    s.default_terms.default_date = Some(d(1, 4));
    let c = resolve(s, d(1, 3));
    let mut cfg = w8_lifecycle_game(&c);
    cfg.initial_state.pending = vec![CbPendingInstitutionalClaim::Call {
        dates: CbResolvedNoticeDates {
            announcement: d(1, 3),
            last_trade: d(1, 3),
            last_conversion: d(1, 3),
            registration: d(1, 4),
            payment: d(1, 4),
        },
        cash_per_unit: 110.0,
    }];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(d(1, 3), 5.0, 0.0), &cfg)
            .unwrap()
            .holder_price_per_unit,
        44.0
    );
}
#[test]
fn w8_r2_f06_same_day_default_recovers_coupon_and_residual_before_payment() {
    let mut s = spec(d(1, 5));
    s.default_terms.default_date = Some(d(1, 4));
    let c = resolve(s, d(1, 3));
    let mut cfg = w8_lifecycle_game(&c);
    cfg.initial_state.principal_per_unit = 0.0;
    cfg.initial_state.pending = vec![
        CbPendingInstitutionalClaim::EarnedCoupon {
            payment: d(1, 4),
            cash_per_unit: 5.0,
        },
        CbPendingInstitutionalClaim::Conversion {
            delivery: d(1, 4),
            shares: 0,
            residual_minor_units: 1000,
            residual_payment: d(1, 4),
        },
    ];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(d(1, 3), 5.0, 0.0), &cfg)
            .unwrap()
            .holder_price_per_unit,
        6.0
    );
    cfg.market_nodes[0].interval_default_probability = 1.0;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(d(1, 3), 5.0, 0.0), &cfg)
            .unwrap()
            .holder_price_per_unit,
        6.0
    );
}

#[test]
fn w8_r2_f07_resolved_final_coupon_is_earned_once_and_follows_scenario_tail() {
    for included in [false, true] {
        let mut s = spec(d(1, 4));
        s.final_coupon_included_in_redemption = included;
        s.coupons.push(CouponPeriod {
            start_date: d(1, 2),
            end_date: d(1, 4),
            payment_date: d(1, 4),
            kind: CouponKind::Fixed { rate: 1.825 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        });
        let mut c = resolve(s, d(1, 3));
        // A resolved payment postponement, not an invalid raw coupon schedule.
        c.coupons[0].payment_date = d(1, 5);
        let mut events = c.event_book.events.clone();
        for e in &mut events {
            if matches!(e.kind, EventKind::Coupon) {
                e.date = d(1, 5);
            }
        }
        c.event_book =
            ResolvedEventBook::new(events, c.event_book.conflict_policy.clone()).unwrap();
        let mut cfg = w8_lifecycle_game(&c);
        let m = market(d(1, 3), 5.0, 0.0);
        let cash = if included { 100.0 } else { 101.0 };
        let principal = try_roll_cb_lifecycle(&c, 1, None).unwrap();
        assert_eq!(principal.paid_cash, cash - 1.0);
        let coupon = try_roll_cb_lifecycle(&principal.contract, 1, None).unwrap();
        assert_eq!(coupon.paid_cash, 1.0);
        assert!(
            (solve_cb_institutional_governance_game(&c, &m, &cfg)
                .unwrap()
                .holder_price_per_unit
                - cash)
                .abs()
                < 1e-12
        );
        cfg.market_nodes[1].interval_default_probability = 1.0;
        assert!(
            (solve_cb_institutional_governance_game(&c, &m, &cfg)
                .unwrap()
                .holder_price_per_unit
                - (cash - 0.6))
                .abs()
                < 1e-12
        );
    }
}
#[test]
fn w8_r2_f08_maturity_coverage_uses_resolved_payment_not_weekend_label() {
    let c = resolve(spec(d(1, 6)), d(1, 5));
    let mut cfg = w8_lifecycle_game(&c);
    cfg.market_nodes.truncate(2);
    cfg.market_nodes[1].observation.date = d(1, 8);
    cfg.market_nodes[1].successors.clear();
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(d(1, 5), 5.0, 0.0), &cfg)
            .unwrap()
            .holder_price_per_unit,
        100.0
    );
}

#[test]
fn w9_f12_every_supplied_result_is_bound_to_the_contract() {
    let c = resolve(spec(d(1, 5)), d(1, 2));
    let m = market(d(1, 2), 5.0, 0.0);
    let mut tf = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig::default(),
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    let case = ConformanceCase::new(
        "version",
        Some(tf.total_price),
        None,
        1e-12,
        canonical_event_trace(&c),
    )
    .unwrap();
    assert_eq!(
        case.evaluate(&c, Some(&tf), None)
            .event_state_version_matches,
        Some(true)
    );
    tf.diagnostics.event_state_version = EventLedgerVersion("stale".into());
    assert!(!case.evaluate(&c, Some(&tf), None).passed);
    let mut afv = AfvPdeResult {
        total_price: tf.total_price,
        bond_floor: tf.bond_floor,
        equity_value: tf.equity_value,
        diagnostics: tf.diagnostics.clone(),
    };
    assert!(!case.evaluate(&c, Some(&tf), Some(&afv)).passed);
    tf.diagnostics.event_state_version = c.state.event_version.clone();
    assert!(!case.evaluate(&c, Some(&tf), Some(&afv)).passed); // supplied, even though not priced by this case
    afv.diagnostics.event_state_version = c.state.event_version.clone();
    assert!(case.evaluate(&c, Some(&tf), Some(&afv)).passed);
    assert!(!case.evaluate(&c, None, None).passed);
}

#[test]
fn w10_r2_f11_released_exchange_metadata_reconstructs_session_mask() {
    for released in [
        ChinaExchangeCalendar::sse_2024().unwrap(),
        ChinaExchangeCalendar::szse_2024().unwrap(),
    ] {
        let rebuilt = ChinaExchangeCalendar::from_version(released.version.clone()).unwrap();
        for day in 0..366 {
            let date = d(1, 1).add_days(day);
            assert_eq!(
                released.is_business_day(date).unwrap(),
                rebuilt.is_business_day(date).unwrap(),
                "{date:?}"
            );
        }
        assert_eq!(rebuilt.advance_business_days(d(2, 2), 1).unwrap(), d(2, 5));
        let mut raw = released.version;
        raw.id = "raw-2024".into();
        assert!(
            ChinaExchangeCalendar::from_version(raw)
                .unwrap()
                .is_business_day(d(10, 12))
                .unwrap()
        );
    }
}

#[test]
fn w11_all_builtin_calendar_profiles_round_trip_every_date() {
    let mut profiles = vec![
        ChinaExchangeCalendar::sse_2024().unwrap(),
        ChinaExchangeCalendar::szse_2024().unwrap(),
        ChinaExchangeCalendar::sse_2026().unwrap(),
        ChinaExchangeCalendar::szse_2026().unwrap(),
        ChinaExchangeCalendar::sse_2012_2026().unwrap(),
        ChinaExchangeCalendar::szse_2012_2026().unwrap(),
        ChinaExchangeCalendar::sse_2005_2026().unwrap(),
        ChinaExchangeCalendar::szse_2005_2026().unwrap(),
        ChinaExchangeCalendar::sse_2005_2035().unwrap(),
        ChinaExchangeCalendar::szse_2005_2035().unwrap(),
    ];
    for (id, mut calendar) in [
        ("sse-2024", ChinaExchangeCalendar::sse_2024().unwrap()),
        ("szse-2024", ChinaExchangeCalendar::szse_2024().unwrap()),
    ] {
        calendar.version.id = id.into();
        profiles.push(calendar);
    }
    for venue in [Venue::Sse, Venue::Szse] {
        for (start, end, policy) in [
            (2024, 2026, CalendarHorizonPolicy::StrictReleasedOnly),
            (
                2026,
                2030,
                CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year: 2030 },
            ),
            (
                2027,
                2035,
                CalendarHorizonPolicy::StatutoryProjectedHoliday { max_year: 2035 },
            ),
        ] {
            profiles.push(ChinaExchangeCalendar::for_horizon(venue, start, end, policy).unwrap());
        }
    }
    for calendar in profiles {
        let copy = ChinaExchangeCalendar::from_version(calendar.version.clone()).unwrap();
        let mut date = calendar.version.valid_from;
        while date <= calendar.version.valid_to {
            assert_eq!(
                calendar.is_business_day(date),
                copy.is_business_day(date),
                "{} {date:?}",
                calendar.version.id
            );
            date = date.add_days(1);
        }
        let mut bad = calendar.version;
        bad.valid_from = bad.valid_from.add_days(1);
        assert!(ChinaExchangeCalendar::from_version(bad).is_err());
    }
    let mut bad = ChinaExchangeCalendar::sse_2026().unwrap().version;
    bad.venue = Venue::Szse;
    assert!(ChinaExchangeCalendar::from_version(bad).is_err());
}

#[test]
fn w11_trigger_distribution_validates_probability_and_discards_serialized_workspace() {
    let rule = TriggerRule {
        required_days: 1,
        window_days: 1,
        ..Default::default()
    };
    let initial = TriggerStateDistribution::new(TriggerStateSpace::new(rule, 2).unwrap());
    for masses in [
        serde_json::json!([-1.0, 2.0]),
        serde_json::json!([0.0, 0.0]),
        serde_json::json!([1.0]),
        serde_json::json!([0.5, 0.50000001]),
    ] {
        let mut raw = serde_json::to_value(&initial).unwrap();
        raw["masses"] = masses;
        assert!(serde_json::from_value::<TriggerStateDistribution>(raw).is_err());
    }
    let mut raw = serde_json::to_value(&initial).unwrap();
    raw["masses"] = serde_json::json!([0.25, 0.75]);
    raw["scratch"] = serde_json::json!([900, -700, 400]);
    let mut restored: TriggerStateDistribution = serde_json::from_value(raw).unwrap();
    assert_eq!(
        serde_json::to_value(&restored).unwrap()["scratch"],
        serde_json::json!([0.0, 0.0])
    );
    assert_eq!(restored.active_probability(), 0.75);
    restored.advance(0.25);
    assert_eq!(restored.total_probability(), 1.0);
    assert_eq!(restored.active_probability(), 0.25);
}

#[test]
fn w11_non_json_distribution_decoder_rejects_nonfinite_mass() {
    use serde::de::{
        IntoDeserializer, Visitor,
        value::{Error, MapDeserializer, SeqDeserializer},
    };
    use serde::{Deserialize, Deserializer};
    enum Field {
        Space(serde_json::Value),
        Masses(Vec<f64>),
    }
    impl<'de> IntoDeserializer<'de, Error> for Field {
        type Deserializer = Self;
        fn into_deserializer(self) -> Self {
            self
        }
    }
    impl<'de> Deserializer<'de> for Field {
        type Error = Error;
        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            match self {
                Self::Space(s) => s
                    .into_deserializer()
                    .deserialize_any(visitor)
                    .map_err(serde::de::Error::custom),
                Self::Masses(m) => visitor.visit_seq(SeqDeserializer::new(m.into_iter())),
            }
        }
        serde::forward_to_deserialize_any! {bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any}
    }
    let space = TriggerStateSpace::new(
        TriggerRule {
            required_days: 1,
            window_days: 1,
            ..Default::default()
        },
        2,
    )
    .unwrap();
    for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let raw = MapDeserializer::new(
            vec![
                ("space", Field::Space(serde_json::to_value(space).unwrap())),
                ("masses", Field::Masses(vec![nonfinite, 1.0])),
            ]
            .into_iter(),
        );
        assert!(TriggerStateDistribution::deserialize(raw).is_err());
    }
}

#[test]
fn w12_repair_distribution_sequence_schema() {
    let d = TriggerStateDistribution::new(
        TriggerStateSpace::new(
            TriggerRule {
                required_days: 1,
                window_days: 1,
                ..Default::default()
            },
            2,
        )
        .unwrap(),
    );
    let wire = serde_json::to_value(&d).unwrap();
    let sequence = serde_json::json!([wire["space"], wire["masses"], wire["scratch"]]);
    let actual = serde_json::from_value::<TriggerStateDistribution>(sequence.clone());

    assert!(actual.is_ok());
    let mut wire = sequence.as_array().unwrap().clone();
    wire[2] = serde_json::json!([900.0, -700.0, 400.0]);
    let restored: TriggerStateDistribution =
        serde_json::from_value(serde_json::Value::Array(wire.clone())).unwrap();
    assert_eq!(
        serde_json::to_value(&restored).unwrap()["scratch"],
        serde_json::json!([0.0, 0.0])
    );
    wire.pop();
    assert!(
        serde_json::from_value::<TriggerStateDistribution>(serde_json::Value::Array(wire)).is_ok()
    );
}

#[test]
fn w13_reset_caps_are_validated_before_projection() {
    for cap in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        assert_eq!(
            ccb::state::project_reset_price(9.0, 1.0, Some(cap), 10.0, 2),
            None
        );
    }
    assert_eq!(
        ccb::state::project_reset_price(9.0, 1.0, Some(9.5), 10.0, 2),
        Some(9.0)
    );
}

#[test]
fn w16_independent_call_waivers_preserve_other_owner_history() {
    let mut s = spec(d(2, 1));
    let rule = TriggerRule {
        threshold: 1.0,
        direction: TriggerDirection::AtLeast,
        required_days: 2,
        window_days: 2,
        missing_policy: MissingObservationPolicy::Skip,
    };
    let call = IssuerCallWindow {
        start_date: d(1, 3),
        end_date: d(1, 31),
        price: 100.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(rule),
        clean_price: false,
        call_waivers: vec![],
    };
    let mut waived = call.clone();
    waived.end_date = d(1, 15);
    waived.call_waivers.push(CallWaiverWindow {
        start_date: d(1, 3),
        end_date: d(1, 15),
        source_id: "only-owner-zero".into(),
    });
    s.issuer_calls = vec![waived, call];
    let closes = [close(d(1, 11), 20.0), close(d(1, 12), 20.0)];
    let history = CbHistoricalState {
        closes: &closes,
        corporate_actions: &[],
        observed_at: Timestamp("2024-01-12T16:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    };
    let c = resolve_contract(
        s.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2012_2026().unwrap(),
        d(1, 12),
        Some(&history),
    )
    .unwrap();
    assert!(!c.state.trigger_counters[0].active);
    assert!(c.state.trigger_counters[1].active);
    assert!(c.state.soft_call_active);
    assert!(c.state.in_call_waiver);
}

fn empty_lifecycle_history() -> CbHistoricalState<'static> {
    CbHistoricalState {
        closes: &[],
        corporate_actions: &[],
        observed_at: Timestamp("2024-01-12T16:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    }
}

#[test]
fn mandatory_election_stops_bond_cash_and_same_day_default_takes_priority() {
    for (election, default, accrued, expected) in [
        (4, None, false, 21.0),
        (4, Some(d(1, 4)), false, 52.0),
        (4, Some(d(1, 4)), true, 53.0),
        (4, Some(d(1, 5)), true, 21.0),
        (12, None, false, 21.0),
    ] {
        let date = d(1, election);
        let mut s = spec(d(1, 12));
        s.conversion.window_start = date;
        s.conversion.mandatory_conversion_date = Some(date);
        s.default_terms.default_date = default;
        s.default_terms.accrued_coupon = accrued;
        s.coupons.push(w7_coupon(date));
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: date,
                fraction: 0.2,
                source_id: "partial".into(),
            });
        let c = resolve(s, d(1, 3));
        let at_election = try_roll_cb_lifecycle(&c, date - c.valuation_date, None).unwrap();
        assert_eq!(at_election.paid_cash, expected);
        let after = try_roll_cb_lifecycle(&at_election.contract, d(1, 12) - date, None).unwrap();
        assert_eq!(after.paid_cash, 0.0);
        let replay =
            try_roll_cb_lifecycle_with_history(&c, d(1, 12), &empty_lifecycle_history()).unwrap();
        assert_eq!(replay.paid_cash, expected);
    }
}

#[test]
fn live_roll_cannot_replace_a_pending_mandatory_delivery() {
    let mut s = spec(d(1, 12));
    s.conversion.window_start = d(1, 5);
    s.conversion.mandatory_conversion_date = Some(d(1, 5));
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s.clone(), d(1, 3));
    let delivery = resolve_conversion_delivery(&c, d(1, 5), 1.0, 20.0, &delivery_policy()).unwrap();
    assert_eq!(delivery.settlement_date, d(1, 9));
    assert!(matches!(
        try_roll_cb_lifecycle(&c, 5, None),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    assert!(matches!(
        try_roll_cb_lifecycle_with_history(&c, d(1, 8), &empty_lifecycle_history()),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    assert_eq!(try_roll_cb_lifecycle(&c, 6, None).unwrap().paid_cash, 0.0);
    let mut prepaid = s.clone();
    prepaid.instrument_class = InstrumentClass::Exchangeable;
    prepaid
        .corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 1.0,
            source_id: "full".into(),
        });
    prepaid.coupons.push(w7_coupon(d(1, 4)));
    prepaid.corporate_actions.push(CorporateAction::Dividend {
        ex_date: d(1, 5),
        amount_per_share: 0.5,
        source_id: "after-payment".into(),
    });
    let prepaid = resolve(prepaid, d(1, 3));
    assert_eq!(
        try_roll_cb_lifecycle(&prepaid, 2, None).unwrap().paid_cash,
        101.0
    );
    assert_eq!(
        try_roll_cb_lifecycle_with_history(&prepaid, d(1, 5), &empty_lifecycle_history())
            .unwrap()
            .paid_cash,
        101.0
    );
    s.default_terms.default_date = Some(d(1, 5));
    let defaulted = resolve(s, d(1, 3));
    assert_eq!(
        try_roll_cb_lifecycle(&defaulted, 5, None)
            .unwrap()
            .paid_cash,
        40.0
    );
}

#[test]
fn closed_lifecycle_claims_stay_closed_without_bypassing_pricing_checks() {
    let history = empty_lifecycle_history();
    for (default, mandatory, recovery, cash) in [
        (true, false, 0.4, 40.0),
        (true, false, 0.0, 0.0),
        (true, true, 0.4, 40.0),
        (false, true, 0.0, 0.0),
        (false, false, 0.0, 100.0),
    ] {
        let mut s = spec(d(1, 12));
        s.default_terms.default_date = default.then_some(d(1, 4));
        s.default_terms.recovery_rate = recovery;
        s.conversion.window_start = d(1, 4);
        s.conversion.mandatory_conversion_date = mandatory.then_some(d(1, 4));
        if !mandatory && !default {
            s.corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date: d(1, 4),
                    fraction: 1.0,
                    source_id: "full".into(),
                });
        }
        let c = resolve(s, d(1, 3));
        for roll in [
            try_roll_cb_lifecycle(&c, 1, None).unwrap(),
            try_roll_cb_lifecycle_with_history(&c, d(1, 4), &history).unwrap(),
        ] {
            let closed = &roll.contract;
            assert_eq!(roll.paid_cash, cash);
            assert_eq!(closed.state.outstanding_principal, 0.0);
            assert_eq!(closed.state.conversion_ratio, 0.0);
            assert_eq!(closed.state.event_version, closed.event_book.version);
            assert_eq!(
                try_conversion_terms_at(closed, Some(d(1, 12)), true)
                    .unwrap()
                    .1,
                0.0
            );
            assert!(!closed.conversion_is_available(d(1, 5)));
            assert_eq!(price(closed, 5.0), 0.0);
            let m = market(d(1, 4), 5.0, 0.0);
            let mut request = CbPricingRequest::default();
            let report = try_price_cb(closed, &m, &request).unwrap();
            assert_eq!(report.greeks.theta, 0.0);
            assert_eq!(
                (report.model_price, report.bond_floor, report.parity),
                (0.0, 0.0, 0.0)
            );
            request.risk.theta_days = 0.0;
            assert!(try_price_cb(closed, &m, &request).is_err());
            request.risk.theta_days = 1.0;
            request.model = CbModel::TfLattice(TfLatticeConfig {
                steps_per_year: 0,
                ..Default::default()
            });
            assert!(try_price_cb(closed, &m, &request).is_err());
            for next in [
                try_roll_cb_lifecycle(closed, 1, None).unwrap(),
                try_roll_cb_lifecycle_with_history(closed, d(1, 5), &history).unwrap(),
            ] {
                assert_eq!(next.paid_cash, 0.0);
                assert_eq!(next.contract.state, closed.state);
                assert_eq!(next.contract.event_book, closed.event_book);
            }
        }
    }
}

#[test]
fn raw_valuation_and_unpaid_adjusted_maturity_remain_live() {
    let mut s = spec(d(1, 12));
    s.default_terms.default_date = Some(d(1, 4));
    let raw = resolve(s, d(1, 4));
    assert_eq!(price(&raw, 5.0), 40.0);
    let unchanged = try_roll_cb_lifecycle(&raw, 0, None).unwrap();
    assert_eq!(unchanged.paid_cash, 0.0);
    assert_eq!(unchanged.contract, raw);

    let mut s = spec(d(1, 6));
    s.coupons.push(w7_coupon(d(1, 6)));
    let c = resolve(s, d(1, 3));
    let weekend = try_roll_cb_lifecycle(&c, 3, None).unwrap();
    assert_eq!(weekend.paid_cash, 0.0);
    assert_eq!(price(&weekend.contract, 5.0), 101.0);
    let monday = try_roll_cb_lifecycle(&weekend.contract, 2, None).unwrap();
    assert_eq!(monday.paid_cash, 101.0);
    assert_eq!(monday.contract.state.outstanding_principal, 0.0);
}

#[test]
fn lifecycle_reconciles_supplied_partials_and_excludes_paid_root_cash() {
    let partial = |day, fraction, source: &str| CorporateAction::PartialRedemption {
        effective_date: d(1, day),
        fraction,
        source_id: source.into(),
    };
    let mut s = spec(d(1, 12));
    s.coupons.push(w7_coupon(d(1, 8)));
    s.corporate_actions.push(partial(6, 0.2, "A"));
    let c = resolve(s, d(1, 3));
    let history = empty_lifecycle_history();
    let direct = try_roll_cb_lifecycle(&c, 5, None).unwrap();
    assert_eq!(direct.paid_cash, 21.0);
    assert_cash_value(&direct.contract, 80.0);
    let same_day = try_roll_cb_lifecycle_with_history(&direct.contract, d(1, 8), &history).unwrap();
    assert_eq!(same_day.paid_cash, 0.0);
    assert_cash_value(&same_day.contract, 80.0);
    let saturday = try_roll_cb_lifecycle(&c, 3, None).unwrap();
    assert_eq!(saturday.paid_cash, 0.0);
    for (actions, balance) in [
        (vec![], 80.0),
        (vec![partial(6, 0.2, "A")], 80.0),
        (vec![partial(8, 0.2, "A")], 80.0),
        (vec![partial(6, 0.3, "B")], 56.0),
        (vec![partial(8, 0.3, "B")], 56.0),
    ] {
        let replay = CbHistoricalState {
            corporate_actions: &actions,
            ..history.clone()
        };
        let rolled = try_roll_cb_lifecycle_with_history(&c, d(1, 8), &replay).unwrap();
        let monday =
            try_roll_cb_lifecycle_with_history(&saturday.contract, d(1, 8), &replay).unwrap();
        assert_eq!(monday.paid_cash, rolled.paid_cash);
        assert_eq!(monday.contract.state.outstanding_principal, balance);
        assert_eq!(rolled.paid_cash, 101.0 - balance);
        assert_eq!(rolled.contract.state.outstanding_principal, balance);
        assert_cash_value(&rolled.contract, balance);
        let again =
            try_roll_cb_lifecycle_with_history(&rolled.contract, d(1, 9), &history).unwrap();
        assert_eq!(again.paid_cash, 0.0);
        assert_eq!(again.contract.state.outstanding_principal, balance);
    }
    let conflict = [partial(8, 0.3, "A")];
    assert!(matches!(
        try_roll_cb_lifecycle_with_history(
            &c,
            d(1, 8),
            &CbHistoricalState {
                corporate_actions: &conflict,
                ..history.clone()
            }
        ),
        Err(CbPricingError::Data(
            CbDataError::ConflictingObservation { .. }
        ))
    ));
    let closes = [close(d(1, 5), 10.0), close(d(1, 4), 10.0)];
    assert!(matches!(
        try_roll_cb_lifecycle_with_history(
            &c,
            d(1, 8),
            &CbHistoricalState {
                closes: &closes,
                ..history
            }
        ),
        Err(CbPricingError::Data(CbDataError::NonChronological))
    ));
}

#[test]
fn settled_partial_keeps_exact_conversion_entitlement_after_a_roll() {
    let mut s = spec(d(1, 12));
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.8,
            source_id: "partial".into(),
        });
    let c = resolve(s, d(1, 3));
    let rolled = try_roll_cb_lifecycle(&c, 2, None).unwrap();
    assert_eq!(rolled.paid_cash, 80.0);
    let delivery =
        resolve_conversion_delivery(&rolled.contract, d(1, 12), 1.0, 20.0, &delivery_policy())
            .unwrap();
    assert_eq!((delivery.shares, delivery.fixed_cash), (2.0, 0.0));
}

#[test]
fn w17_history_only_partial_redemption_pays_cash_once() {
    let original = resolve(spec(d(2, 1)), d(1, 2));
    let action = CorporateAction::PartialRedemption {
        effective_date: d(1, 5),
        fraction: 0.20,
        source_id: "history-only-partial".into(),
    };
    let history = CbHistoricalState {
        closes: &[],
        corporate_actions: std::slice::from_ref(&action),
        observed_at: Timestamp("2024-01-10T16:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    };
    let rolled = try_roll_cb_lifecycle_with_history(&original, d(1, 10), &history).unwrap();
    assert_eq!(rolled.contract.state.outstanding_principal, 80.0);
    assert_eq!(rolled.paid_cash, 20.0);

    let mut s = spec(d(1, 10));
    s.default_terms.default_date = Some(d(1, 5));
    s.default_terms.recovery_rate = 0.4;
    let defaulted = resolve(s, d(1, 2));
    let rolled = try_roll_cb_lifecycle_with_history(&defaulted, d(1, 10), &history).unwrap();
    assert_eq!(rolled.paid_cash, 20.0 + 80.0 * 0.4);

    let mut s = spec(d(1, 10));
    s.coupons.push(w7_coupon(d(1, 10)));
    s.maturity_redemption_pct = 110.0;
    for actions in [vec![], vec![action.clone()]] {
        s.corporate_actions = actions;
        for included in [false, true] {
            s.final_coupon_included_in_redemption = included;
            let c = resolve(s.clone(), d(1, 2));
            let rolled = try_roll_cb_lifecycle_with_history(&c, d(1, 10), &history).unwrap();
            let expected = 20.0 + 88.0 + if included { 0.0 } else { 0.8 };
            assert!((rolled.paid_cash - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn maturity_redeems_only_the_balance_after_same_day_amortization() {
    for (effective_date, source) in [(d(1, 6), "redemption"), (d(1, 8), "partial")] {
        let mut s = spec(d(1, 8));
        s.maturity_redemption_pct = 110.0;
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date,
                fraction: 0.25,
                source_id: source.into(),
            });
        let c = resolve(s, d(1, 3));
        assert_eq!(c.state.principal_schedule, [(d(1, 8), 75.0)]);
        // The Saturday amortization also settles on Monday. Only 75 carries the premium.
        assert_eq!(try_roll_cb_lifecycle(&c, 5, None).unwrap().paid_cash, 107.5);
        assert_eq!(price(&c, 1.0), 107.5);
        assert_eq!(price(&c, 20.0), 25.0 + 7.5 * 20.0);
    }
}

#[test]
fn scheduled_reset_uses_the_remaining_principal_for_conversion_and_delta() {
    let m = market(d(1, 3), 20.0, 0.0);
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    for (reset_day, repayment) in [(4, Some(4)), (12, None), (12, Some(4)), (12, Some(12))] {
        let mut s = spec(d(1, 12));
        s.resets.push(reset(d(1, reset_day), 5.0, "reset"));
        if let Some(day) = repayment {
            s.corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date: d(1, day),
                    fraction: 0.2,
                    source_id: "partial".into(),
                });
        }
        let c = resolve(s, d(1, 3));
        let paid = if repayment.is_some() { 20.0 } else { 0.0 };
        let ratio = (100.0 - paid) / 5.0;
        let expected = paid + ratio * m.spot;
        let tf = price_tf_lattice(&c, &m, &TfLatticeConfig::default(), &diagnostics).unwrap();
        let willow =
            price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &diagnostics).unwrap();
        let ift = price_afv_pde_with_ift_greeks(
            &c,
            &m,
            &AfvPdeConfig {
                smoothing_width: 0.0,
                ..Default::default()
            },
            &diagnostics,
        )
        .unwrap();
        let two = price_two_factor_cb(
            &c,
            &m,
            &TwoFactorCbConfig {
                spot_nodes: 15,
                rate_states: 3,
                time_steps: 8,
                rate_volatility: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        for value in [
            tf.total_price,
            willow.total_price,
            ift.pde_result.total_price,
            two.report.total_price,
            price(&c, m.spot),
        ] {
            assert!((value - expected).abs() < 1e-9, "{value} != {expected}");
        }
        assert!((ift.delta - ratio).abs() < 1e-9);
    }
}

#[test]
fn terminal_lattices_use_the_post_action_stock_and_conversion_terms_once() {
    let date = d(1, 12);
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    for (action, parity) in [
        (
            CorporateAction::Dividend {
                ex_date: date,
                amount_per_share: 2.0,
                source_id: "dividend".into(),
            },
            225.0,
        ),
        (
            CorporateAction::BonusOrSplit {
                effective_date: date,
                factor: 2.0,
                source_id: "split".into(),
            },
            200.0,
        ),
        (
            CorporateAction::DownwardReset {
                effective_date: date,
                new_price: 5.0,
                source_id: "reset".into(),
            },
            400.0,
        ),
    ] {
        for fraction in [0.0, 0.2] {
            let mut s = spec(date);
            s.corporate_actions.push(action.clone());
            if fraction > 0.0 {
                s.corporate_actions
                    .push(CorporateAction::PartialRedemption {
                        effective_date: date,
                        fraction,
                        source_id: "amortization".into(),
                    });
            }
            let c = resolve(s, d(1, 3));
            let mut m = market(d(1, 3), 20.0, 0.0);
            if fraction > 0.0 && matches!(action, CorporateAction::Dividend { .. }) {
                m.dividends.push(DiscreteDividend { date, amount: 2.0 });
            }
            let expected = 100.0 * fraction + (1.0 - fraction) * parity;
            let tf = price_tf_lattice(&c, &m, &TfLatticeConfig::default(), &diagnostics).unwrap();
            let willow =
                price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &diagnostics).unwrap();
            for value in [tf.total_price, willow.total_price] {
                assert!(
                    (value - expected).abs() < 1e-9,
                    "{action:?}: {value} != {expected}"
                );
            }
        }
    }
}

#[test]
fn amortization_matches_each_adjusted_date_even_with_reused_sources() {
    let mut s = spec(d(1, 12));
    for (date, fraction) in [(d(1, 6), 0.25), (d(1, 10), 0.5)] {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: date,
                fraction,
                source_id: "redemption".into(),
            });
    }
    let c = resolve(s, d(1, 3));
    let rolled = try_roll_cb_lifecycle(&c, 7, None).unwrap();
    assert_eq!(rolled.paid_cash, 62.5);
    assert_eq!(rolled.contract.state.outstanding_principal, 37.5);
    assert_eq!(rolled.contract.state.conversion_ratio, 3.75);
    let expected = 62.5 + 3.75 * 20.0;
    assert_eq!(price(&c, 20.0), expected);
    let tf = price_tf_lattice(
        &c,
        &market(d(1, 3), 20.0, 0.0),
        &TfLatticeConfig::default(),
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    assert_eq!(tf.total_price, expected);
}

#[test]
fn full_amortization_does_not_restore_principal_at_maturity() {
    let mut s = spec(d(1, 12));
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 1.0,
            source_id: "amortization".into(),
        });
    s.holder_puts
        .push(common::holder_put(d(1, 4), d(1, 12), 120.0, false, None));
    let c = resolve(s, d(1, 3));
    assert!(c.exercise_schedules.is_empty());
    assert_cash_value(&c, 100.0);
    let m = market(d(1, 3), 5.0, 0.0);
    let heston = price_heston_stochastic_vol_cb(&c, &m, &HestonCbConfig::default()).unwrap();
    let two_factor = price_two_factor_cb(
        &c,
        &m,
        &TwoFactorCbConfig {
            rate_volatility: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    for value in [heston.report.total_price, two_factor.report.total_price] {
        assert!((value - 100.0).abs() < 1e-7, "{value} != 100");
    }
}

fn convertible_with_saturday_repayment() -> ResolvedConvertibleBond {
    let mut s = spec(d(1, 12));
    s.conversion.window_start = d(1, 3);
    s.conversion_settlement.settlement_lag_days = 2;
    for (date, fraction) in [(d(1, 4), 0.2), (d(1, 6), 1.0)] {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: date,
                fraction,
                source_id: "amortization".into(),
            });
    }
    resolve(s, d(1, 3))
}

#[test]
fn conversion_ends_on_full_payment_and_preserves_earlier_elections() {
    let c = convertible_with_saturday_repayment();
    // Saturday's repayment settles Monday. Friday's delivery is already fixed.
    let delivery = resolve_conversion_delivery(&c, d(1, 5), 1.0, 20.0, &delivery_policy()).unwrap();
    assert_eq!((delivery.shares, delivery.settlement_date), (8.0, d(1, 9)));
    let rolled = try_roll_cb_lifecycle(&c, 2, None).unwrap();
    for contract in [&c, &rolled.contract] {
        assert!(contract.conversion_is_available(d(1, 4)));
        assert!(!contract.conversion_is_available(d(1, 8)));
        assert!(contract.conversion_settlement_date(d(1, 12)).is_err());
        for (&date, &available) in contract
            .mandatory_dates()
            .iter()
            .zip(&contract.conversion_available)
        {
            assert_eq!(available, date < d(1, 8));
        }
    }
    // Both lifecycle routes remember Monday's payment after the next roll.
    for roll in [
        try_roll_cb_lifecycle(&c, 6, None).unwrap(),
        try_roll_cb_lifecycle_with_history(&c, d(1, 9), &empty_lifecycle_history()).unwrap(),
    ] {
        assert!(roll.contract.conversion_is_available(d(1, 5)));
        assert!(roll.contract.conversion_is_available(d(1, 6)));
        assert!(!roll.contract.conversion_is_available(d(1, 8)));
        assert!(roll.contract.conversion_settlement_date(d(1, 8)).is_err());
    }
}

#[test]
fn conversion_replay_uses_the_frozen_delivery_after_a_roll() {
    let c = convertible_with_saturday_repayment();
    let policy = delivery_policy();
    let delivery = resolve_conversion_delivery(&c, d(1, 5), 1., 20., &policy).unwrap();
    let after_partial = try_roll_cb_lifecycle(&c, 2, None).unwrap().contract;
    assert!(resolve_conversion_delivery(&after_partial, d(1, 3), 1., 20., &policy).is_err());
    for (day, expected) in [(8, 160.), (9, 0.)] {
        let rolled = try_roll_cb_lifecycle(&c, day - 3, None).unwrap().contract;
        assert!(resolve_conversion_delivery(&rolled, d(1, 5), 1., 20., &policy).is_err());
        let (price, _) = price_resolved_conversion_delivery(
            &rolled,
            &market(rolled.valuation_date, 20., 0.),
            &delivery,
            None,
            &JumpAfvPideConfig::default(),
            &policy,
            &[],
        )
        .unwrap();
        assert!((price - expected).abs() < 1e-10);
    }
    // Resolving a fresh contract without a history starts from its original face.
    let direct = resolve_contract(c.spec.clone(), &c.calendar, d(1, 9), None).unwrap();
    assert_eq!(direct.state.outstanding_principal, 100.);
    assert!(direct.conversion_is_available(d(1, 9)));
}

#[test]
fn exercise_applies_to_the_balance_after_the_adjusted_principal_payment() {
    for (effective_date, date) in [(d(1, 6), d(1, 8)), (d(1, 12), d(1, 12))] {
        for quote in [80.0, 120.0] {
            let mut s = spec(d(1, 12));
            s.corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date,
                    fraction: 0.25,
                    source_id: "amortization".into(),
                });
            if quote < 100.0 {
                s.issuer_calls
                    .push(common::issuer_call(date, date, quote, false, None));
            } else {
                s.holder_puts
                    .push(common::holder_put(date, date, quote, false, None));
            }
            let c = resolve(s.clone(), d(1, 3));
            let exercise = c
                .events_on(date)
                .iter()
                .find(|e| e.kind.is_exercise())
                .unwrap();
            assert_eq!(exercise.cash_amount, 0.75 * quote);
            assert_cash_value(&c, 25.0 + 0.75 * quote);
            s.coupons.push(w7_coupon(date));
            assert_cash_value(&resolve(s, d(1, 3)), 26.0 + 0.75 * quote);
        }
    }
}

fn assert_cash_value(c: &ResolvedConvertibleBond, expected: f64) {
    let m = market(c.valuation_date, 5.0, 0.0);
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let tf = price_tf_lattice(c, &m, &TfLatticeConfig::default(), &diagnostics).unwrap();
    let willow = price_willow_tree_cb(c, &m, &WillowTreeConfig::default(), &diagnostics).unwrap();
    let afv = price_afv_pde(
        c,
        &m,
        &AfvPdeConfig {
            smoothing_width: 0.0,
            ..Default::default()
        },
        &diagnostics,
    )
    .unwrap();
    let coupled = price_coupled_clause_afv_pde(
        c,
        &m,
        &CoupledClausePdeConfig {
            spot_nodes: 21,
            strike_layers: 1,
            soft_call_buckets: 1,
            put_buckets: 1,
            smoothing_width: 1e-10,
            ..Default::default()
        },
    )
    .unwrap();
    for value in [
        price(c, 5.0),
        tf.total_price,
        willow.total_price,
        afv.total_price,
        coupled.total_price,
    ] {
        assert!((value - expected).abs() < 1e-9, "{value} != {expected}");
    }
}

#[test]
fn w16_amortization_default_same_date_uses_cashflow_before_default() {
    let mut s = spec(d(1, 5));
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.2,
            source_id: "partial".into(),
        });
    s.default_terms.default_date = Some(d(1, 4));
    s.default_terms.recovery_rate = 0.4;
    let c = resolve(s, d(1, 3));
    let events = c.events_on(d(1, 4));
    let default = events
        .iter()
        .find(|e| matches!(e.kind, EventKind::Default))
        .unwrap();
    let paid = events.iter().find(|e| e.source_id == "partial").unwrap();
    assert_eq!(default.cash_amount, 32.0);
    assert_eq!(paid.cash_amount, 20.0);
    assert_eq!(default.cash_amount + paid.cash_amount, 52.0);
    assert_cash_value(&c, 52.0);
    let rolled = try_roll_cb_lifecycle(&c, 1, None).unwrap();
    assert_eq!(rolled.paid_cash, 52.0);
    assert_eq!(
        try_roll_cb_lifecycle(&rolled.contract, 1, None)
            .unwrap()
            .paid_cash,
        0.0
    );
    assert_eq!(try_roll_cb_lifecycle(&c, 2, None).unwrap().paid_cash, 52.0);
    let history = CbHistoricalState {
        closes: &[],
        corporate_actions: &c.spec.spec.corporate_actions,
        observed_at: Timestamp("2024-01-05T16:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    };
    let replayed = try_roll_cb_lifecycle_with_history(&c, d(1, 5), &history).unwrap();
    assert_eq!(replayed.paid_cash, 52.0);

    // The institutional game defaults before payments, on the full outstanding debt.
    let m = market(d(1, 3), 5.0, 0.0);
    let game = solve_cb_institutional_governance_game(&c, &m, &w8_lifecycle_game(&c)).unwrap();
    assert_eq!(game.holder_price_per_unit, 40.0);
}

#[test]
fn theta_and_exposure_follow_the_ex_claim_lifecycle() {
    let m = market(d(1, 3), 5.0, 0.0);
    let exit = d(1, 4);
    for (default, mandatory, fraction, cash, live) in [
        (true, false, 0.2, 52.0, 0.0),
        (false, true, 0.2, 21.0, 0.0),
        (false, false, 1.0, 101.0, 0.0),
        (false, false, 0.2, 21.0, 80.0),
    ] {
        let mut s = spec(d(1, 12));
        s.default_terms.default_date = default.then_some(exit);
        s.default_terms.accrued_coupon = false;
        s.conversion.window_start = exit;
        s.conversion.mandatory_conversion_date = mandatory.then_some(exit);
        s.coupons.push(w7_coupon(exit));
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: exit,
                fraction,
                source_id: "amortization".into(),
            });
        let c = resolve(s, m.valuation_date);
        let mut request = CbPricingRequest::default();
        for days in [1, 2, 9] {
            request.risk.theta_days = f64::from(days);
            let theta = decompose_cb_theta(&c, &m, &request).unwrap();
            let price = try_price_cb(&c, &m, &request).unwrap();
            let remaining = if days == 9 { 0.0 } else { live };
            assert_eq!(theta.shifted_model_price, remaining);
            assert_eq!(theta.crossed_coupon_cash, cash + live - remaining);
            assert_eq!(
                theta.crossed_event_count,
                2 + usize::from(default || mandatory || live > remaining)
            );
            assert_eq!(
                price.greeks.theta,
                (remaining - price.model_price) / f64::from(days)
            );
            assert_eq!(price.greeks.theta, theta.total_theta_per_day);
        }
        if live == 0.0 {
            let xva = evaluate_cb_xva_exposure_profile(&c, &m, &xva_terms(), 24, 3).unwrap();
            assert!(xva.profile.iter().all(|p| p.expected_mark_to_market == 0.0
                && p.expected_positive_exposure == 0.0
                && p.expected_negative_exposure == 0.0));
        }
    }
}

#[test]
fn w16_lifecycle_roll_preserves_principal_and_requires_dividend_reference() {
    let mut s = spec(d(2, 1));
    s.instrument_class = InstrumentClass::Exchangeable;
    s.conversion.exchangeable_dividend_rule = ExchangeableDividendRule::ProportionalSpot;
    s.corporate_actions = vec![
        CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.2,
            source_id: "partial".into(),
        },
        CorporateAction::Dividend {
            ex_date: d(1, 5),
            amount_per_share: 1.0,
            source_id: "partial".into(),
        },
    ];
    let c = resolve(s, d(1, 3));
    assert!(try_roll_cb_lifecycle(&c, 2, None).is_err());
    let rolled = try_roll_cb_lifecycle(&c, 2, Some(20.0)).unwrap();
    assert_eq!(rolled.paid_cash, 20.0);
    assert_eq!(rolled.contract.state.outstanding_principal, 80.0);
    assert_eq!(rolled.contract.state.conversion_price, 9.5);
    assert!((rolled.contract.state.conversion_ratio - 80.0 / 9.5).abs() < 1e-12);
    assert!(!rolled.contract.event_grid.dates.contains(&d(1, 5)));
}

#[test]
fn w16_pricing_horizons_use_spot_without_relaxing_lifecycle_history() {
    let valuation = d(1, 3);
    let maturity = d(2, 1);
    let m = market(valuation, 12.0, 0.2);
    let mut cb = spec(maturity);
    cb.issuer_calls.push(call(
        d(1, 4),
        maturity,
        trigger(1.3, TriggerDirection::AtLeast, 1),
    ));
    cb.holder_puts.push(put(
        d(1, 4),
        maturity,
        trigger(0.7, TriggerDirection::Less, 1),
    ));
    let cb = resolve(cb, valuation);
    assert!(matches!(
        try_roll_cb_lifecycle(&cb, 1, Some(m.effective_spot())),
        Err(CbPricingError::UnsupportedClause(message))
            if message.contains("requires observations/elections")
    ));

    let mut eb = spec(maturity);
    eb.instrument_class = InstrumentClass::Exchangeable;
    eb.conversion.exchangeable_dividend_rule = ExchangeableDividendRule::ProportionalSpot;
    eb.corporate_actions.push(CorporateAction::Dividend {
        ex_date: d(1, 4),
        amount_per_share: 1.0,
        source_id: "horizon-dividend".into(),
    });
    let eb = resolve(eb, valuation);
    assert!(matches!(
        try_roll_cb_lifecycle(&eb, 1, None),
        Err(CbPricingError::InvalidRequest(message))
            if message.contains("missing positive finite cum-dividend spot")
    ));

    let request = CbPricingRequest {
        model: CbModel::TfLattice(TfLatticeConfig {
            steps_per_year: 24,
            include_convergence: false,
            enable_extended_clauses: true,
            future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
            ..Default::default()
        }),
        risk: RiskRequest {
            include_greeks: true,
            theta_days: 1.0,
            ..Default::default()
        },
        diagnostics: DiagnosticsRequest {
            include_convergence: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let xva_spec = xva_terms();
    for contract in [&cb, &eb] {
        let price = try_price_cb(contract, &m, &request).unwrap();
        let theta = decompose_cb_theta(contract, &m, &request).unwrap();
        assert!(price.greeks.theta.is_finite());
        assert!(theta.total_theta_per_day.is_finite());
        assert!((price.greeks.theta - theta.total_theta_per_day).abs() < 1e-10);
        let xva = evaluate_cb_xva_exposure_profile(contract, &m, &xva_spec, 4, 3).unwrap();
        assert_eq!(xva.profile.len(), 4);
        // The first horizon crosses the dividend/observation date before settlement.
        assert!(xva.profile[0].expected_positive_exposure > 0.0);
        assert!([xva.cva, xva.dva, xva.fva].iter().all(|v| v.is_finite()));
        assert!(xva.profile.iter().all(|point| {
            [
                point.time_years,
                point.expected_mark_to_market,
                point.expected_positive_exposure,
                point.expected_negative_exposure,
                point.potential_future_exposure_95,
                point.discount_factor,
            ]
            .iter()
            .all(|v| v.is_finite())
        }));
    }
}

fn xva_terms() -> CbXvaCounterpartySpec {
    CbXvaCounterpartySpec {
        counterparty_hazard_rate: 0.02,
        counterparty_lgd: 0.6,
        own_hazard_rate: 0.01,
        own_lgd: 0.6,
        funding_spread: 0.01,
        collateral_threshold: 0.0,
    }
}

#[test]
fn w16_first_hit_is_not_current_rolling_active_probability() {
    let rule = TriggerRule {
        threshold: 1.0,
        direction: TriggerDirection::AtLeast,
        required_days: 2,
        window_days: 2,
        missing_policy: MissingObservationPolicy::Skip,
    };
    let hit =
        verify_trigger_automaton_against_brute_force(rule, &[true, true], &[0.0, 0.0]).unwrap();
    assert_eq!(hit.automaton_trigger_probability, 1.0);
    assert_eq!(
        rolling_trigger_active_probability(rule, &[true, true], &[0.0, 0.0]).unwrap(),
        0.0
    );
}

#[test]
fn checked_historical_floating_fixings_reject_missing_and_resist_curve_bumps() {
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut terms = spec(d(7, 1));
    terms.coupons = vec![
        CouponPeriod {
            start_date: d(1, 2),
            end_date: d(4, 1),
            payment_date: d(4, 1),
            kind: CouponKind::Floating {
                index: "SHIBOR-3M".into(),
                spread: 0.0025,
            },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: Some(d(1, 2)),
        },
        CouponPeriod {
            start_date: d(4, 1),
            end_date: d(7, 1),
            payment_date: d(7, 1),
            kind: CouponKind::Floating {
                index: "SHIBOR-3M".into(),
                spread: 0.0025,
            },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: Some(d(4, 1)),
        },
    ];
    let validated = terms.validate().unwrap();
    let val_date = d(1, 5);
    let curve = ForwardRateCurve::new(vec![0.0, 1.0], vec![0.02, 0.03]).unwrap();
    let bumped = curve.bumped(0.05).unwrap();

    // 1. Missing historical fixing for fixing_date = 2024-01-02 < val_date = 2024-01-05
    // MUST error instead of silently overwriting with curve.rate_at(0.0).
    let missing_err =
        resolve_coupons_with_fixings_at(&validated, &calendar, val_date, Some(&curve), None)
            .unwrap_err();
    assert!(matches!(missing_err, CbContractError::UnsupportedClause(_)));
    assert!(
        resolve_contract_with_floating_fixings(
            validated.clone(),
            &calendar,
            val_date,
            None,
            Some(&curve),
            None,
        )
        .is_err()
    );

    // 2. Supplied historical fixing is preserved and completely immune to forward-curve bumps,
    // while the future coupon (fixing_date = 2024-04-01 > val_date) moves with the forward curve.
    let fixings = HistoricalFixingTable::new(vec![HistoricalRateFixing {
        index: "SHIBOR-3M".into(),
        fixing_date: d(1, 2),
        rate: 0.0175,
    }])
    .unwrap();
    let base_resolved = resolve_contract_with_floating_fixings(
        validated.clone(),
        &calendar,
        val_date,
        None,
        Some(&curve),
        Some(&fixings),
    )
    .unwrap();
    let bumped_resolved = resolve_contract_with_floating_fixings(
        validated.clone(),
        &calendar,
        val_date,
        None,
        Some(&bumped),
        Some(&fixings),
    )
    .unwrap();
    assert!((base_resolved.coupons[0].rate.unwrap() - 0.0200).abs() < 1e-15);
    assert!((bumped_resolved.coupons[0].rate.unwrap() - 0.0200).abs() < 1e-15);
    assert!(
        (bumped_resolved.coupons[1].rate.unwrap() - base_resolved.coupons[1].rate.unwrap() - 0.05)
            .abs()
            < 1e-14
    );

    // 3. When all floating coupons have already fixed historically, resolution works with forward_curve = None.
    let mut single_seasoned = validated.spec.clone();
    single_seasoned.coupons.truncate(1);
    let single_val = single_seasoned.validate().unwrap();
    let no_curve_coupons =
        resolve_coupons_with_fixings_at(&single_val, &calendar, val_date, None, Some(&fixings))
            .unwrap();
    assert!((no_curve_coupons[0].rate.unwrap() - 0.0200).abs() < 1e-15);

    // 4. Conflicting duplicate historical fixings and non-finite rates are rejected.
    assert!(
        HistoricalFixingTable::new(vec![
            HistoricalRateFixing {
                index: "SHIBOR-3M".into(),
                fixing_date: d(1, 2),
                rate: 0.0175,
            },
            HistoricalRateFixing {
                index: "SHIBOR-3M".into(),
                fixing_date: d(1, 2),
                rate: 0.0200,
            },
        ])
        .is_err()
    );
    assert!(
        HistoricalFixingTable::new(vec![HistoricalRateFixing {
            index: "SHIBOR-3M".into(),
            fixing_date: d(1, 2),
            rate: f64::NAN,
        }])
        .is_err()
    );
}
