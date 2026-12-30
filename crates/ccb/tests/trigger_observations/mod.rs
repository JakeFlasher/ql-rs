use super::*;
use ccb::{
    CbDataError, FutureTriggerMode, FutureTriggerPathState, TriggerCounterState, TriggerDirection,
    TriggerStateDistribution, ValidatedContractSpec, replay_historical,
};

fn day(offset: i32) -> Date {
    Date::from_ymd(2024, 1, 2).unwrap().add_days(offset)
}

fn rule(policy: MissingObservationPolicy, direction: TriggerDirection) -> TriggerRule {
    TriggerRule {
        threshold: 1.0,
        required_days: 2,
        window_days: 3,
        missing_policy: policy,
        direction,
    }
}

fn spec_with_rule(rule: TriggerRule) -> ConvertibleBondSpec {
    let mut spec = fixture_spec();
    spec.corporate_actions.clear();
    spec.resets.clear();
    spec.holder_puts.clear();
    spec.issuer_calls[0].start_date = day(0);
    spec.issuer_calls[0].end_date = day(60);
    spec.issuer_calls[0].clean_price = false;
    spec.issuer_calls[0].trigger = Some(rule);
    spec
}

fn spec_with_separated_windows(rule: TriggerRule) -> ConvertibleBondSpec {
    let mut spec = spec_with_rule(rule);
    spec.issuer_calls[0].end_date = day(2);
    let mut later = spec.issuer_calls[0].clone();
    later.start_date = day(7);
    later.end_date = day(9);
    spec.issuer_calls.push(later);
    spec.holder_puts = spec
        .issuer_calls
        .iter()
        .map(|call| HolderPutWindow {
            start_date: call.start_date,
            end_date: call.end_date,
            price: 100.0,
            notice_days: 0,
            clean_price: false,
            trigger: Some(rule),
        })
        .collect();
    spec
}

fn close(offset: i32, value: Option<f64>, status: ObservationStatus) -> DailyClose {
    DailyClose {
        date: day(offset),
        close: value,
        status,
        observed_at: Timestamp(format!("{}T15:00:00+08:00", day(offset))),
        published_at: None,
        effective_at: None,
        revision_of: None,
    }
}

fn history<'a>(
    closes: &'a [DailyClose],
    actions: &'a [CorporateAction],
    valuation: Date,
    policy: MissingObservationPolicy,
) -> CbHistoricalState<'a> {
    CbHistoricalState {
        closes,
        corporate_actions: actions,
        observed_at: Timestamp(format!("{valuation}T18:00:00+08:00")),
        missing_observation_policy: policy,
    }
}

fn replay(
    spec: &ValidatedContractSpec,
    closes: &[DailyClose],
    valuation: Date,
) -> Result<ccb::ConvertibleState, CbDataError> {
    replay_historical(
        spec,
        &history(
            closes,
            &spec.spec.corporate_actions,
            valuation,
            MissingObservationPolicy::Skip,
        ),
        valuation,
    )
    .map(|(state, _)| state)
}

#[test]
fn checked_status_boundaries_and_failures_are_transactional() {
    use MissingObservationPolicy::{CountAsNonQualifying, Fail, Skip};
    use ObservationStatus::{LimitHit, Missing, NoTrade, Suspended, Traded};
    use TriggerDirection::{AtLeast, AtMost, Greater, Less};
    for policy in [Skip, CountAsNonQualifying, Fail] {
        for direction in [AtLeast, Greater, AtMost, Less] {
            let rule = rule(policy, direction);
            let hit = if matches!(direction, AtLeast | Greater) {
                11.0
            } else {
                9.0
            };
            let mut base = FutureTriggerPathState::new(rule).unwrap();
            let empty = base.clone();
            assert!(!base.observe(Some(f64::NAN), 10.0, Traded));
            assert_eq!(base, empty);
            if policy == Fail {
                assert_eq!(
                    base.try_observe(day(0), None, 10.0, Missing),
                    Err(CbDataError::MissingObservation { date: day(0) })
                );
                assert!(!base.observe(None, 10.0, Missing));
                assert_eq!(base, empty);
            }
            base.try_observe(day(0), Some(hit), 10.0, Traded).unwrap();
            base.try_observe(day(1), Some(hit), 10.0, Traded).unwrap();
            for status in [Traded, LimitHit, Missing, Suspended, NoTrade] {
                for value in [None, Some(10.0), Some(hit)] {
                    let mut path = base.clone();
                    let missing = status == Missing
                        || (matches!(status, Traded | LimitHit) && value.is_none());
                    let result = path.try_observe(day(2), value, 10.0, status);
                    if missing && policy == Fail {
                        assert_eq!(
                            result,
                            Err(CbDataError::MissingObservation { date: day(2) })
                        );
                        assert_eq!(path, base);
                    } else if missing && policy == Skip {
                        assert_eq!(result, Ok(true));
                        assert_eq!(path, base);
                    } else {
                        let qualifies = matches!(status, Traded | LimitHit)
                            && value
                                .is_some_and(|v| v == hit || matches!(direction, AtLeast | AtMost));
                        assert_eq!(result, Ok(true));
                        assert_eq!(path.qualifying_days(), 2 + usize::from(qualifies));
                        let spec = spec_with_rule(rule).validate().unwrap();
                        let historical = replay(&spec, &[close(2, value, status)], day(2)).unwrap();
                        assert_eq!(
                            historical.trigger_counters[0].window_qualifying_mask,
                            vec![if missing {
                                0
                            } else if matches!(status, Suspended | NoTrade) {
                                1
                            } else if qualifies {
                                3
                            } else {
                                2
                            }]
                        );
                    }
                    let mut legacy = base.clone();
                    assert_eq!(legacy.observe(value, 10.0, status), path.active());
                    assert_eq!(legacy, path);
                }
                for (value, conversion) in [
                    (Some(f64::NAN), 10.0),
                    (Some(f64::INFINITY), 10.0),
                    (Some(f64::NEG_INFINITY), 10.0),
                    (Some(hit), f64::NAN),
                    (Some(hit), f64::INFINITY),
                    (None, 0.0),
                    (Some(hit), -1.0),
                ] {
                    let mut path = base.clone();
                    assert_eq!(
                        path.try_observe(day(2), value, conversion, status),
                        Err(CbDataError::InvalidObservation { date: day(2) })
                    );
                    assert_eq!(path, base);
                    assert!(path.observe(value, conversion, status));
                    assert_eq!(path, base);
                }
            }
        }
    }
}

#[test]
fn short_sequence_replay_seed_append_matches_independent_tail_oracle() {
    use MissingObservationPolicy::{CountAsNonQualifying, Fail, Skip};
    use ObservationStatus::{LimitHit, Missing, Traded};
    for policy in [Skip, CountAsNonQualifying, Fail] {
        for direction in [
            TriggerDirection::AtLeast,
            TriggerDirection::Greater,
            TriggerDirection::AtMost,
            TriggerDirection::Less,
        ] {
            let rule = rule(policy, direction);
            let mut raw = spec_with_rule(rule);
            raw.holder_puts = vec![HolderPutWindow {
                start_date: day(0),
                end_date: day(60),
                price: 100.0,
                notice_days: 0,
                clean_price: false,
                trigger: Some(rule),
            }];
            let spec = raw.validate().unwrap();
            let up = matches!(
                direction,
                TriggerDirection::AtLeast | TriggerDirection::Greater
            );
            // Exhaust all four-observation hit/miss/missing sequences. Missing Fail
            // errors are covered separately because replay's Fail scope is a tail.
            for mut pattern in 0..81 {
                let mut codes = Vec::new();
                let mut closes = Vec::new();
                for i in 0..4 {
                    let digit = pattern % 3;
                    pattern /= 3;
                    codes.push([3, 2, 0][digit]);
                    closes.push(match digit {
                        0 => close(i, Some(if up { 11.0 } else { 9.0 }), LimitHit),
                        1 => close(i, Some(if up { 9.0 } else { 11.0 }), Traded),
                        _ => match i % 3 {
                            0 => close(i, Some(100.0), Missing),
                            1 => close(i, None, Traded),
                            _ => close(i, None, LimitHit),
                        },
                    });
                }
                if policy == Fail && codes.contains(&0) {
                    continue;
                }
                let mut path = FutureTriggerPathState::new(rule).unwrap();
                for end in 1..=4 {
                    let row = &closes[end - 1];
                    path.try_observe(row.date, row.close, 10.0, row.status)
                        .unwrap();
                    let eligible: Vec<_> = codes[..end]
                        .iter()
                        .copied()
                        .filter(|code| policy != Skip || *code != 0)
                        .collect();
                    let tail = &eligible[eligible.len().saturating_sub(3)..];
                    let hits = tail.iter().filter(|&&code| code == 3).count();
                    let state = replay(&spec, &closes[..end], row.date).unwrap();
                    let counter = &state.trigger_counters[0];
                    assert_eq!(counter, &state.trigger_counters[1]);
                    assert_eq!(state.soft_call_active, state.conditional_put_active);
                    assert_eq!(counter.window_qualifying_mask, tail);
                    assert_eq!(counter.window_observations, tail.len());
                    assert_eq!(counter.qualifying_days, hits);
                    assert_eq!(counter.active, hits >= 2);
                    assert_eq!(path.qualifying_days(), hits);
                    assert_eq!(path.active(), hits >= 2);
                    assert!(counter.audit.windows(2).all(|w| w[0].date < w[1].date));
                    let mut seeded = FutureTriggerPathState::new(rule).unwrap();
                    seeded.seed_from_counter(counter);
                    let space = TriggerStateSpace::new(rule, 8).unwrap();
                    let mut distribution =
                        TriggerStateDistribution::from_counter(space, Some(counter));
                    assert_eq!(distribution.active_probability(), f64::from(hits >= 2));
                    for next in end..4 {
                        let row = &closes[next];
                        seeded
                            .try_observe(row.date, row.close, 10.0, row.status)
                            .unwrap();
                        if codes[next] != 0 || policy != Skip {
                            distribution.advance(f64::from(codes[next] == 3));
                        }
                        let full = replay(&spec, &closes[..=next], row.date).unwrap();
                        assert_eq!(
                            seeded.qualifying_days(),
                            full.trigger_counters[0].qualifying_days
                        );
                        assert_eq!(seeded.active(), full.soft_call_active);
                        assert_eq!(
                            distribution.active_probability(),
                            f64::from(seeded.active())
                        );
                        assert_eq!(distribution.total_probability(), 1.0);
                    }
                }
            }
        }
    }
}

#[test]
fn fifteen_of_thirty_drops_the_oldest_hit_not_a_skipped_row() {
    let rule = TriggerRule {
        required_days: 15,
        window_days: 30,
        ..rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast)
    };
    let spec = spec_with_rule(rule).validate().unwrap();
    let mut closes: Vec<_> = (0..30)
        .map(|i| {
            close(
                i,
                Some(if i < 15 { 11.0 } else { 9.0 }),
                ObservationStatus::Traded,
            )
        })
        .collect();
    closes.push(close(30, None, ObservationStatus::LimitHit));
    let state = replay(&spec, &closes, day(30)).unwrap();
    let counter = &state.trigger_counters[0];
    assert_eq!(
        counter.window_qualifying_mask,
        [vec![3; 15], vec![2; 15]].concat()
    );
    assert!(counter.active);
    let mut path = FutureTriggerPathState::new(rule).unwrap();
    path.seed_from_counter(counter);
    assert!(
        !path
            .try_observe(day(31), Some(9.0), 10.0, ObservationStatus::Traded)
            .unwrap()
    );
    closes.push(close(31, Some(9.0), ObservationStatus::Traded));
    let full = replay(&spec, &closes, day(31)).unwrap();
    assert_eq!(path.qualifying_days(), 14);
    assert_eq!(full.trigger_counters[0].qualifying_days, 14);
    assert!(!full.soft_call_active);
}

#[test]
fn rule_fail_scope_is_retained_tail_but_tape_validation_is_global() {
    use ObservationStatus::{Missing, Traded};
    let spec = spec_with_rule(rule(
        MissingObservationPolicy::Fail,
        TriggerDirection::AtLeast,
    ))
    .validate()
    .unwrap();
    let mut closes = vec![
        close(0, None, Missing),
        close(1, Some(11.0), Traded),
        close(2, Some(11.0), Traded),
        close(3, Some(11.0), Traded),
    ];
    assert!(replay(&spec, &closes, day(3)).unwrap().soft_call_active);
    let tape_fail = history(&closes, &[], day(3), MissingObservationPolicy::Fail);
    assert_eq!(
        replay_historical(&spec, &tape_fail, day(3)),
        Err(CbDataError::MissingObservation { date: day(0) })
    );
    // Tape completeness still rejects absent closes, even though the rule treats
    // an explicit suspension as a nonqualifying observation, not feed Missing.
    let suspension = [close(1, None, ObservationStatus::Suspended)];
    assert_eq!(
        replay(&spec, &suspension, day(1)).unwrap().trigger_counters[0].window_qualifying_mask,
        vec![1]
    );
    assert_eq!(
        replay_historical(
            &spec,
            &history(&suspension, &[], day(1), MissingObservationPolicy::Fail),
            day(1)
        ),
        Err(CbDataError::MissingObservation { date: day(1) })
    );
    for status in [Missing, Traded, ObservationStatus::LimitHit] {
        closes[1] = close(1, None, status);
        assert_eq!(
            replay(&spec, &closes, day(3)),
            Err(CbDataError::MissingObservation { date: day(1) })
        );
    }
    closes[0] = close(0, Some(f64::NAN), Missing);
    assert_eq!(
        replay(&spec, &closes, day(3)),
        Err(CbDataError::InvalidObservation { date: day(0) })
    );
    closes[0] = close(0, Some(11.0), Traded);
    closes[1] = closes[0].clone();
    assert_eq!(
        replay(&spec, &closes, day(3)),
        Err(CbDataError::ConflictingObservation { date: day(0) })
    );
    closes[1] = close(1, Some(11.0), Traded);
    for published in [false, true] {
        let mut future = closes.clone();
        if published {
            future[0].published_at = Some(Timestamp("2024-01-06T15:00:00+08:00".into()));
        } else {
            future[0].observed_at = Timestamp("2024-01-06T15:00:00+08:00".into());
        }
        assert_eq!(replay(&spec, &future, day(3)), Err(CbDataError::LookAhead));
    }
    let mut revision = closes.clone();
    revision[0].revision_of = Some("preliminary".into());
    revision[0].effective_at = Some(day(4));
    assert_eq!(
        replay(&spec, &revision, day(3)),
        Err(CbDataError::LookAhead)
    );
    revision[0].effective_at = Some(day(3));
    assert_eq!(
        replay(&spec, &revision, day(3)),
        replay(&spec, &closes, day(3))
    );
    assert_eq!(replay(&spec, &closes, day(2)), Err(CbDataError::LookAhead));
    closes.swap(0, 1);
    assert_eq!(
        replay(&spec, &closes, day(3)),
        Err(CbDataError::NonChronological)
    );
}

#[test]
fn restored_full_counter_wraps_without_losing_ring_position() {
    let rule = rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast);
    let mut raw = serde_json::to_value(FutureTriggerPathState::new(rule).unwrap()).unwrap();
    raw["cursor"] = serde_json::json!(usize::MAX % rule.window_days);
    raw["observations_seen"] = serde_json::json!(usize::MAX);
    let mut state: FutureTriggerPathState = serde_json::from_value(raw).unwrap();
    for (index, hit) in [true, true, false, false].into_iter().enumerate() {
        let close = if hit { 10. } else { 9. };
        assert_eq!(
            state
                .try_observe(
                    day(index as i32),
                    Some(close),
                    10.,
                    ObservationStatus::Traded
                )
                .unwrap(),
            matches!(index, 1 | 2)
        );
        state = serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
    }
    state.rule.window_days += 1;
    let saved = state.clone();
    assert_eq!(
        state.try_observe(day(5), Some(10.), 10., ObservationStatus::Traded),
        Err(CbDataError::InvalidTriggerRule)
    );
    assert_eq!(state, saved);
}

#[test]
fn incompatible_public_distribution_dimensions_leave_masses_unchanged() {
    let rule = rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast);
    let space = TriggerStateSpace::new(rule, 8).unwrap();
    let mut dist = TriggerStateDistribution::new(space);
    dist.advance(1.);
    let original = dist.clone();
    dist.space.rule.window_days = 20;
    dist.advance(1.);
    assert_eq!(dist.total_probability(), 0.);
    assert_eq!(dist.active_probability(), 0.);
    dist.space = space;
    assert_eq!(dist, original);
}

#[test]
fn expired_and_future_windows_do_not_resurrect_and_counter_order_is_preserved() {
    let rule = rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast);
    let spec = spec_with_separated_windows(rule).validate().unwrap();
    let closes: Vec<_> = (0..11)
        .map(|i| {
            close(
                i,
                Some(if i <= 2 || i == 8 || i == 9 {
                    11.0
                } else {
                    9.0
                }),
                ObservationStatus::Traded,
            )
        })
        .collect();
    // More than M nonqualifying rows separate the expired hits from the live
    // same-rule window. Inclusive boundaries and live partial history also matter.
    let cases: &[(usize, &[u8], &[u8])] = &[
        (2, &[3, 3, 3], &[]),
        (6, &[], &[]),
        (7, &[], &[2]),
        (8, &[], &[2, 3]),
        (9, &[], &[2, 3, 3]),
        (10, &[], &[]),
    ];
    for &(end, earlier_mask, later_mask) in cases {
        let state = replay(&spec, &closes[..=end], day(end as i32)).unwrap();
        assert_eq!(state.soft_call_active, end == 2 || end == 9);
        assert_eq!(state.conditional_put_active, end == 2 || end == 9);
        assert_eq!(state.trigger_counters.len(), 4);
        for (counter, mask) in
            state
                .trigger_counters
                .iter()
                .zip([earlier_mask, later_mask, earlier_mask, later_mask])
        {
            let hits = mask.iter().filter(|&&code| code == 3).count();
            assert_eq!(counter.rule, rule);
            assert_eq!(counter.window_qualifying_mask, mask);
            assert_eq!(counter.window_observations, mask.len());
            assert_eq!(counter.qualifying_days, hits);
            assert_eq!(counter.active, hits >= rule.required_days);
            assert_eq!(counter.audit.len(), mask.len());

            let mut path = FutureTriggerPathState::new(rule).unwrap();
            path.seed_from_counter(counter);
            let space = TriggerStateSpace::new(rule, 8).unwrap();
            let mut distribution = TriggerStateDistribution::from_counter(space, Some(counter));
            let mut oracle: Vec<_> = mask.iter().map(|&code| code == 3).collect();
            assert_eq!(path.qualifying_days(), hits);
            assert_eq!(path.active(), hits >= rule.required_days);
            assert_eq!(distribution.active_probability(), f64::from(hits >= 2));
            for (step, qualifying) in [false, true].into_iter().enumerate() {
                path.try_observe(
                    day((end + step + 1) as i32),
                    Some(if qualifying { 11.0 } else { 9.0 }),
                    10.0,
                    ObservationStatus::Traded,
                )
                .unwrap();
                distribution.advance(f64::from(qualifying));
                oracle.push(qualifying);
                if oracle.len() > rule.window_days {
                    oracle.remove(0);
                }
                let hits = oracle.iter().filter(|&&hit| hit).count();
                assert_eq!(path.qualifying_days(), hits);
                assert_eq!(path.active(), hits >= rule.required_days);
                assert_eq!(distribution.active_probability(), f64::from(hits >= 2));
                assert_eq!(distribution.total_probability(), 1.0);
            }
        }
    }
}

#[test]
fn expired_rule_fail_is_ignored_but_tape_fail_still_rejects() {
    let rule = rule(MissingObservationPolicy::Fail, TriggerDirection::AtLeast);
    let spec = spec_with_separated_windows(rule).validate().unwrap();
    let closes: Vec<_> = (0..=7)
        .map(|i| {
            if i == 1 {
                close(i, None, ObservationStatus::Missing)
            } else {
                close(
                    i,
                    Some(if i <= 2 { 11.0 } else { 9.0 }),
                    ObservationStatus::Traded,
                )
            }
        })
        .collect();
    assert_eq!(
        replay(&spec, &closes[..3], day(2)),
        Err(CbDataError::MissingObservation { date: day(1) })
    );
    for policy in [
        MissingObservationPolicy::Skip,
        MissingObservationPolicy::CountAsNonQualifying,
    ] {
        let input = history(&closes, &[], day(7), policy);
        let (state, _) = replay_historical(&spec, &input, day(7)).unwrap();
        assert_eq!(state.trigger_counters.len(), 4);
        for pair in state.trigger_counters.as_chunks::<2>().0 {
            assert_eq!(pair[0], counter(rule, &[]));
            assert_eq!(pair[1].window_qualifying_mask, vec![2]);
            assert_eq!(pair[1].qualifying_days, 0);
            assert!(!pair[1].active);
        }
    }
    assert_eq!(
        replay_historical(
            &spec,
            &history(&closes, &[], day(7), MissingObservationPolicy::Fail),
            day(7),
        ),
        Err(CbDataError::MissingObservation { date: day(1) })
    );
}

#[test]
fn expired_history_does_not_change_early_scalar_mixture_price() {
    let rule = rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast);
    let mut raw = spec_with_separated_windows(rule);
    raw.holder_puts.clear();
    raw.coupons.clear();
    raw.maturity_date = day(14);
    raw.conversion.window_start = day(0);
    raw.conversion.window_end = day(14);
    for call in &mut raw.issuer_calls {
        call.price = 95.0;
    }
    let closes: Vec<_> = (0..=7)
        .map(|i| {
            close(
                i,
                Some(if i <= 2 { 11.0 } else { 9.0 }),
                ObservationStatus::Traded,
            )
        })
        .collect();
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let valuation = day(7);
    let contract = resolve_contract(
        raw.clone().validate().unwrap(),
        &calendar,
        valuation,
        Some(&history(
            &closes,
            &[],
            valuation,
            MissingObservationPolicy::Skip,
        )),
    )
    .unwrap();
    // Remove both the expired right and its qualifying history. The remaining
    // clause is nonqualifying, so first-equal-rule selection cannot mask the bug.
    raw.issuer_calls.remove(0);
    let baseline = resolve_contract(
        raw.validate().unwrap(),
        &calendar,
        valuation,
        Some(&history(
            &closes[3..],
            &[],
            valuation,
            MissingObservationPolicy::Skip,
        )),
    )
    .unwrap();
    assert_eq!(
        baseline.state.trigger_counters[0].window_qualifying_mask,
        vec![2]
    );
    assert_eq!(contract.event_grid.times, baseline.event_grid.times);
    let mut market = fixture_market(0.27);
    market.valuation_date = valuation;
    market.discount_curve.reference_date = valuation;
    market.credit_curve.as_mut().unwrap().reference_date = valuation;
    market.spot = 9.0;
    let surface = market.equity_surface.as_mut().unwrap();
    surface.valuation_date = valuation;
    surface.spot = market.spot;
    let config = AfvPdeConfig {
        spot_nodes: 81,
        time_steps: 32,
        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
        ..AfvPdeConfig::default()
    };
    let request = DiagnosticsRequest {
        include_convergence: false,
        ..DiagnosticsRequest::default()
    };
    let actual = price_afv_pde(&contract, &market, &config, &request).unwrap();
    let expected = price_afv_pde(&baseline, &market, &config, &request).unwrap();
    assert!(
        (actual.total_price - expected.total_price).abs() < 1e-10,
        "expired history changed early price: {} versus no-stale {}",
        actual.total_price,
        expected.total_price,
    );
}

#[test]
fn waiver_and_reset_cutoffs_precede_tail_and_rule_fail() {
    use ObservationStatus::{Missing, Traded};
    let rule = rule(MissingObservationPolicy::Fail, TriggerDirection::AtLeast);
    let mut raw = spec_with_rule(rule);
    raw.issuer_calls[0].start_date = day(1);
    raw.issuer_calls[0].call_waivers = vec![ccb::CallWaiverWindow {
        start_date: day(2),
        end_date: day(4),
        source_id: "waiver".into(),
    }];
    let spec = raw.validate().unwrap();
    let closes = vec![
        close(0, None, Missing),
        close(1, Some(11.0), Traded),
        close(3, None, Missing),
        close(4, Some(11.0), Traded),
        close(5, Some(11.0), Traded),
        close(6, Some(11.0), Traded),
    ];
    assert_eq!(
        replay(&spec, &closes[..2], day(1))
            .unwrap()
            .trigger_counters[0]
            .qualifying_days,
        1
    );
    let waived = replay(&spec, &closes[..4], day(4)).unwrap();
    assert!(waived.in_call_waiver);
    assert_eq!(waived.trigger_counters[0].window_observations, 0);
    assert!(!waived.soft_call_active);
    let resumed = replay(&spec, &closes[..5], day(5)).unwrap();
    assert_eq!(resumed.trigger_counters[0].window_qualifying_mask, vec![3]);
    let mut path = FutureTriggerPathState::new(rule).unwrap();
    path.seed_from_counter(&resumed.trigger_counters[0]);
    assert!(path.try_observe(day(6), Some(11.0), 10.0, Traded).unwrap());
    assert!(replay(&spec, &closes, day(6)).unwrap().soft_call_active);

    let mut raw = spec_with_rule(rule);
    raw.issuer_calls.clear();
    raw.resets = fixture_spec().resets;
    raw.resets[0].trigger = Some(rule);
    raw.corporate_actions = vec![CorporateAction::DownwardReset {
        effective_date: day(2),
        new_price: 8.0,
        source_id: "reset".into(),
    }];
    let spec = raw.validate().unwrap();
    let closes = vec![
        close(0, None, Missing),
        close(1, Some(11.0), Traded),
        close(2, Some(9.0), Traded),
        close(3, Some(9.0), Traded),
    ];
    let state = replay(&spec, &closes, day(3)).unwrap();
    assert_eq!(state.conversion_price, 8.0);
    assert_eq!(state.trigger_counters[0].window_qualifying_mask, vec![3, 3]);
    assert!(state.reset_active); // Reset-day close uses the new price and is included.
    let reset_day = replay(&spec, &closes[..3], day(2)).unwrap();
    let mut path = FutureTriggerPathState::new(rule).unwrap();
    path.seed_from_counter(&reset_day.trigger_counters[0]);
    assert!(
        path.try_observe(day(3), Some(9.0), reset_day.conversion_price, Traded)
            .unwrap()
    );
    assert_eq!(
        path.qualifying_days(),
        state.trigger_counters[0].qualifying_days
    );
}

#[test]
fn audit_option_changes_no_numeric_state_or_event_order() {
    let spec = spec_with_rule(rule(
        MissingObservationPolicy::Skip,
        TriggerDirection::AtLeast,
    ))
    .validate()
    .unwrap();
    let closes = vec![
        close(0, Some(11.0), ObservationStatus::Traded),
        close(1, None, ObservationStatus::Traded),
        close(6, Some(11.0), ObservationStatus::LimitHit),
    ];
    let input = history(&closes, &[], day(6), MissingObservationPolicy::Skip);
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let plain = resolve_contract(spec.clone(), &calendar, day(6), Some(&input)).unwrap();
    let audited = ccb::resolve_contract_with_audit(spec, &calendar, day(6), Some(&input)).unwrap();
    assert_eq!(
        plain.state.key(day(6), "calendar", "SSE"),
        audited.state.key(day(6), "calendar", "SSE")
    );
    assert_eq!(
        ccb::canonical_event_trace(&plain),
        ccb::canonical_event_trace(&audited)
    );
    assert!(plain.state.trigger_counters[0].audit.is_empty());
    assert_eq!(
        audited.state.trigger_counters[0]
            .audit
            .iter()
            .map(|entry| entry.date)
            .collect::<Vec<_>>(),
        vec![day(0), day(6)]
    );
}

fn counter(rule: TriggerRule, mask: &[u8]) -> TriggerCounterState {
    let hits = mask.iter().filter(|&&code| code == 3).count();
    TriggerCounterState {
        rule,
        qualifying_days: hits,
        window_observations: mask.len(),
        active: hits >= rule.required_days,
        window_qualifying_mask: mask.to_vec(),
        audit: vec![],
    }
}

#[test]
fn legacy_masks_and_oldest_to_newest_order_agree_across_seeds() {
    for policy in [
        MissingObservationPolicy::Skip,
        MissingObservationPolicy::CountAsNonQualifying,
        MissingObservationPolicy::Fail,
    ] {
        let rule = rule(policy, TriggerDirection::AtLeast);
        let space = TriggerStateSpace::new(rule, 8).unwrap();
        for mask in [&[3, 0, 3][..], &[3, 3], &[3, 3, 2], &[2, 3, 3]] {
            let counter = counter(rule, mask);
            let mut path = FutureTriggerPathState::new(rule).unwrap();
            path.seed_from_counter(&counter);
            let mut distribution = TriggerStateDistribution::from_counter(space, Some(&counter));
            let mut oracle: Vec<_> = mask
                .iter()
                .copied()
                .filter(|code| policy != MissingObservationPolicy::Skip || *code != 0)
                .map(|code| code == 3)
                .collect();
            for _ in 0..4 {
                let hits = oracle.iter().filter(|&&hit| hit).count();
                assert_eq!(path.qualifying_days(), hits);
                assert_eq!(path.active(), hits >= 2);
                assert_eq!(distribution.active_probability(), f64::from(hits >= 2));
                path.try_observe(day(4), Some(9.0), 10.0, ObservationStatus::Traded)
                    .unwrap();
                distribution.advance(0.0);
                oracle.extend([false]);
                if oracle.len() > 3 {
                    oracle.remove(0);
                }
            }
        }
    }
}

#[test]
fn scalar_and_ift_use_the_same_legacy_skip_seed() {
    let rule = rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast);
    let mut raw = spec_with_rule(rule);
    raw.coupons.clear();
    raw.maturity_date = day(10);
    raw.conversion.window_start = day(1);
    raw.conversion.window_end = day(10);
    raw.issuer_calls[0].start_date = day(2);
    raw.issuer_calls[0].end_date = day(3);
    raw.issuer_calls[0].price = 100.0;
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let mut contract = resolve_contract(raw.validate().unwrap(), &calendar, day(1), None).unwrap();
    let mut market = fixture_market(0.27);
    market.spot = 9.91;
    market.equity_surface.as_mut().unwrap().spot = market.spot;
    let config = AfvPdeConfig {
        spot_nodes: 81,
        time_steps: 32,
        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
        ..AfvPdeConfig::default()
    };
    let request = DiagnosticsRequest {
        include_convergence: false,
        ..DiagnosticsRequest::default()
    };
    let mut prices = Vec::new();
    for mask in [&[3, 0, 3][..], &[3, 3], &[3, 2, 3]] {
        contract.state.trigger_counters = vec![counter(rule, mask)];
        let ift =
            ccb::price_afv_pde_with_ift_greeks(&contract, &market, &config, &request).unwrap();
        assert_eq!(
            ift.pde_result,
            price_afv_pde(&contract, &market, &config, &request).unwrap()
        );
        prices.push(ift.pde_result.total_price);
        for (lane, tangent) in [(0, ift.delta), (1, ift.vega), (3, ift.omicron_credit)] {
            let bump = if lane == 0 { 1e-4 } else { 1e-5 };
            let (up, down) = afv_bump_pair(&contract, &market, &config, &request, lane, bump);
            let fd = (up.total_price - down.total_price) / (2.0 * bump);
            assert!(
                (tangent - fd).abs() < 2e-4 * (1.0 + fd.abs()),
                "mask={mask:?} lane={lane}: tangent={tangent} fd={fd}"
            );
        }
    }
    assert_eq!(prices[0], prices[1]);
    assert!(
        (prices[0] - prices[2]).abs() > 1e-5,
        "seed must affect early exercise: {prices:?}"
    );
}

#[test]
fn legacy_exact_mode_reports_approximation_through_preflight_results_and_dispatch() {
    let mode = FutureTriggerMode::ExactDiscreteState;
    assert_eq!(
        serde_json::to_string(&mode).unwrap(),
        "\"ExactDiscreteState\""
    );
    let rule = rule(MissingObservationPolicy::Skip, TriggerDirection::AtLeast);
    let calendar = ChinaExchangeCalendar::sse_2024().unwrap();
    let market = fixture_market(0.2);
    let request = DiagnosticsRequest {
        include_convergence: false,
        ..DiagnosticsRequest::default()
    };
    let tf = TfLatticeConfig {
        steps_per_year: 12,
        future_trigger_mode: mode,
        enable_extended_clauses: true,
        ..TfLatticeConfig::default()
    };
    let afv = AfvPdeConfig {
        spot_nodes: 15,
        time_steps: 8,
        future_trigger_mode: mode,
        enable_extended_clauses: true,
        ..AfvPdeConfig::default()
    };
    let willow = WillowTreeConfig {
        spatial_nodes: 5,
        steps_per_year: 12,
        future_trigger_mode: mode,
        enable_extended_clauses: true,
        ..WillowTreeConfig::default()
    };
    let ctmc = CtmcConfig {
        state_count: 15,
        time_steps: 8,
        future_trigger_mode: mode,
        enable_extended_clauses: true,
        ..CtmcConfig::default()
    };
    let heston = ccb::HestonCbConfig {
        spot_nodes: 15,
        variance_states: 3,
        time_steps: 8,
        future_trigger_mode: mode,
        ..ccb::HestonCbConfig::default()
    };
    for kind in 0..4 {
        let mut raw = spec_with_rule(rule);
        if kind != 0 {
            raw.issuer_calls.clear();
        }
        if kind == 1 {
            raw.holder_puts = fixture_spec().holder_puts;
            raw.holder_puts[0].clean_price = false;
            raw.holder_puts[0].trigger = Some(rule);
        }
        if kind == 2 {
            raw.resets = fixture_spec().resets;
            raw.resets[0].trigger = Some(rule);
        }
        let contract = resolve_contract(raw.validate().unwrap(), &calendar, day(1), None).unwrap();
        let mut engines = vec![CbModel::TfLattice(tf), CbModel::AfvPde(afv)];
        if kind != 3 {
            engines.extend([
                CbModel::WillowTree(willow),
                CbModel::Ctmc(ctmc),
                CbModel::Heston(heston),
            ]);
        }
        for engine in engines {
            let capability = evaluate_engine_capability(&contract, &market, &engine);
            let reason = if kind == 3 {
                assert_eq!(capability, ComputedEngineCapability::SupportedExact);
                None
            } else {
                let ComputedEngineCapability::SupportedWithApproximation {
                    reason,
                    error_bound,
                } = capability
                else {
                    panic!("kind={kind} engine={engine:?}: {capability:?}");
                };
                assert!(reason.contains("scalar independent-hit probability-mixture"));
                assert!(
                    reason.contains("not joint stock/history rollback; no certified error bound")
                );
                assert_eq!(error_bound, None);
                Some(reason.split("; finite").next().unwrap().to_owned())
            };
            let diagnostics = match &engine {
                CbModel::TfLattice(config) => {
                    price_tf_lattice(&contract, &market, config, &request)
                        .unwrap()
                        .diagnostics
                }
                CbModel::AfvPde(config) => {
                    price_afv_pde(&contract, &market, config, &request)
                        .unwrap()
                        .diagnostics
                }
                CbModel::WillowTree(config) => {
                    price_willow_tree_cb(&contract, &market, config, &request)
                        .unwrap()
                        .diagnostics
                }
                CbModel::Ctmc(config) => {
                    price_ctmc_cb(&contract, &market, config, &request)
                        .unwrap()
                        .diagnostics
                }
                CbModel::Heston(config) => {
                    ccb::price_heston_stochastic_vol_cb(&contract, &market, config)
                        .unwrap()
                        .report
                        .diagnostics
                }
                _ => unreachable!(),
            };
            assert_eq!(
                diagnostics.capability.status,
                if kind == 3 {
                    ccb::CapabilityStatus::Supported
                } else {
                    ccb::CapabilityStatus::Approximation
                }
            );
            if let Some(reason) = &reason {
                assert!(
                    diagnostics.capability.details.contains(reason),
                    "{diagnostics:?}"
                );
            }
            let report = try_price_cb(
                &contract,
                &market,
                &CbPricingRequest {
                    model: engine,
                    diagnostics: request,
                    risk: RiskRequest {
                        include_greeks: false,
                        ..RiskRequest::default()
                    },
                    ..CbPricingRequest::default()
                },
            )
            .unwrap();
            assert_eq!(
                report.capability,
                if kind == 3 {
                    ccb::ModelCapability::Exact
                } else {
                    ccb::ModelCapability::Approximate
                }
            );
            if let Some(reason) = reason {
                assert!(report.diagnostics.capability.details.contains(&reason));
            }
        }
    }
}
