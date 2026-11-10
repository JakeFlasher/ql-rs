use ccb::*;
use ql_math::PhiloxRng;

fn d(month: u8, day: u8) -> Date {
    Date::from_ymd(2024, month, day).unwrap()
}

fn spec(maturity: Date) -> ConvertibleBondSpec {
    ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("wave2-lifecycle").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: Date::from_ymd(2023, 12, 29).unwrap(),
        accrual_start_date: None,
        listing_date: d(1, 2),
        maturity_date: maturity,
        coupons: vec![],
        conversion: ConversionTerms {
            window_start: maturity,
            window_end: maturity,
            initial_ratio: 10.0,
            initial_price: 10.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
            exchangeable_dividend_rule: ExchangeableDividendRule::default(),
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    }
}

fn resolve(spec: ConvertibleBondSpec, valuation: Date) -> ResolvedConvertibleBond {
    resolve_contract(
        spec.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2012_2026().unwrap(),
        valuation,
        None,
    )
    .unwrap()
}

fn market(valuation: Date, spot: f64, volatility: f64) -> ConvertibleMarketSnapshot {
    ConvertibleMarketSnapshot::try_new(
        valuation,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation,
            times: vec![0.5, 2.0],
            discounts: vec![1.0, 1.0],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: valuation,
            spot,
            flat_volatility: volatility,
            min_time: 0.0,
            max_time: 2.0,
        }),
        spot,
        vec![],
        None,
        None,
    )
    .unwrap()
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
    HolderPutWindow {
        start_date: start,
        end_date: end,
        price: 150.0,
        clean_price: false,
        notice_days: 0,
        trigger: Some(rule),
    }
}

fn call(start: Date, end: Date, rule: TriggerRule) -> IssuerCallWindow {
    IssuerCallWindow {
        start_date: start,
        end_date: end,
        price: 80.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(rule),
        clean_price: false,
        call_waivers: vec![],
    }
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
        let raw = ChinaExchangeCalendar::from_version(calendar.version.clone()).unwrap();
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
fn amortization_collisions_reject_ambiguity_without_changing_dated_default() {
    let mut s = spec(d(1, 12));
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 7),
            fraction: 0.25,
            source_id: "first".into(),
        });
    for (default_date, principal) in [(d(1, 5), 100.0), (d(1, 8), 100.0), (d(1, 9), 75.0)] {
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
