use ql_curves::DiscountCurve;
use ql_portfolio::{
    AscotCounterpartyWwrModel, AscotExerciseWindow, AscotMarketSnapshot, AscotStrikeConvention,
    AscotXvaConfig, AscotXvaOptions, ConvertibleAscotXvaSpec, evaluate_convertible_ascot_xva,
    evaluate_convertible_ascot_xva_with_options,
};
use ql_time::Date;

fn bond() -> ConvertibleAscotXvaSpec<'static> {
    ConvertibleAscotXvaSpec {
        face_value: 100.0,
        redemption_amount: 100.0,
        conversion_ratio: 1.0,
        maturity: 2.0,
        conversion_start: 0.0,
        conversion_end: 2.0,
        coupon_times: &[1.0, 2.0],
        coupon_amounts: &[2.0, 3.0],
        calls: &[],
        puts: &[],
    }
}

fn curve(rate: f64) -> DiscountCurve {
    DiscountCurve::new(
        Date::from_ymd(2024, 1, 2).unwrap(),
        vec![1.0, 2.0, 5.0],
        [1.0, 2.0, 5.0].map(|t| (-rate * t).exp()).to_vec(),
    )
}

fn market(discount_curve: &DiscountCurve) -> AscotMarketSnapshot<'_> {
    AscotMarketSnapshot {
        spot: 95.0,
        volatility: 0.3,
        dividend_yield: 0.0,
        discount_curve,
        issuer_hazard_times: &[1.0, 2.0],
        issuer_hazard_rates: &[0.015, 0.025],
        issuer_recovery: 0.4,
        issuer_wwr_elasticity: 0.0,
    }
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!((actual - expected).abs() <= tol, "{actual} != {expected}");
}

#[test]
fn legacy_entry_point_matches_default_options_bit_for_bit() {
    let curve = curve(0.02);
    let market = market(&curve);
    let config = AscotXvaConfig {
        notional: 123_456.0,
        ..Default::default()
    };
    let legacy = evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap();
    let estimate = evaluate_convertible_ascot_xva_with_options(
        &bond(),
        &market,
        &config,
        &AscotXvaOptions::default(),
    )
    .unwrap();
    assert_eq!(legacy, estimate.report);
    assert_eq!(estimate.cva_standard_error, None);
    // Independent pre-consolidation fixture, including a nonzero unwind fee.
    let legacy = evaluate_convertible_ascot_xva(
        &bond(),
        &market,
        &AscotXvaConfig {
            notional: 123_456.0,
            lattice_steps: 16,
            recall_penalty_bps: 50.0,
            repo_funding_spread_bps: 50.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        [
            legacy.cb_dirty_value,
            legacy.asset_swap_floor_value,
            legacy.ascot_option_value,
            legacy.fva,
            legacy.peak_epe
        ],
        [
            139348.28070409535,
            121658.60431175456,
            17478.95962158831,
            130.1553422602658,
            17876.693944936527
        ]
    );
}

#[test]
fn contractual_strike_schedule_matches_par_accrual_funding_oracle() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.spot = 20.0;
    market.volatility = 0.0;
    market.issuer_hazard_rates = &[0.0, 0.0];
    let calls = [AscotExerciseWindow {
        start: 0.0,
        end: 1.0,
        dirty_price: 999.0,
        trigger_spot: None,
    }];
    let bond = ConvertibleAscotXvaSpec {
        face_value: 250.0,
        redemption_amount: 300.0,
        conversion_ratio: 1.0,
        maturity: 1.0,
        conversion_start: 0.0,
        conversion_end: 1.0,
        coupon_times: &[0.5, 1.0],
        coupon_amounts: &[3.0, 4.0],
        calls: &calls,
        puts: &[],
    };
    let config = AscotXvaConfig {
        lattice_steps: 4,
        ..Default::default()
    };
    let accrued = vec![5.0, 4.0, 3.0, 2.0, 1.0];
    let spread = 50.0;
    let schedule: Vec<_> = accrued
        .iter()
        .enumerate()
        .map(|(i, ai)| 250.0 + ai + 250.0 * spread * 1e-4 * (1.0 - i as f64 / 4.0))
        .collect();
    let par = evaluate_convertible_ascot_xva_with_options(
        &bond,
        &market,
        &config,
        &AscotXvaOptions {
            strike_convention: AscotStrikeConvention::ParAccruedFunding {
                accrued_cash_by_step: accrued,
                recall_spread_bps: spread,
            },
            ..Default::default()
        },
    )
    .unwrap();
    let explicit = evaluate_convertible_ascot_xva_with_options(
        &bond,
        &market,
        &config,
        &AscotXvaOptions {
            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(schedule),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(par.report, explicit.report);
    assert!(
        evaluate_convertible_ascot_xva_with_options(
            &bond,
            &market,
            &config,
            &AscotXvaOptions {
                strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![1.0]),
                ..Default::default()
            },
        )
        .is_err()
    );
    assert!(
        evaluate_convertible_ascot_xva_with_options(
            &bond,
            &market,
            &AscotXvaConfig {
                recall_penalty_bps: 1.0,
                ..config
            },
            &AscotXvaOptions {
                strike_convention: AscotStrikeConvention::ParAccruedFunding {
                    accrued_cash_by_step: vec![0.0; 5],
                    recall_spread_bps: 0.0,
                },
                ..Default::default()
            },
        )
        .is_err()
    );
}

#[test]
fn gaussian_overlay_reduces_and_repeats_with_fixed_seed() {
    let curve = curve(0.01);
    let market = market(&curve);
    let config = AscotXvaConfig {
        counterparty_base_hazard: 0.03,
        own_base_hazard: 0.01,
        counterparty_wwr_elasticity: 0.0,
        ..Default::default()
    };
    let deterministic = evaluate_convertible_ascot_xva_with_options(
        &bond(),
        &market,
        &config,
        &AscotXvaOptions {
            counterparty_wwr_model: AscotCounterpartyWwrModel::GaussianCopulaLogOu {
                latent_correlation: 0.5,
                mean_reversion: 1.0,
                log_volatility: 0.0,
                calibration_pairs: 8,
                evaluation_pairs: 8,
                seed: 7,
            },
            ..Default::default()
        },
    )
    .unwrap();
    let legacy = evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap();
    assert_eq!(deterministic.report.cva, legacy.cva);
    assert_eq!(deterministic.report.fva, legacy.fva);
    assert_eq!(deterministic.cva_standard_error, Some(0.0));
    let stochastic_options = AscotXvaOptions {
        counterparty_wwr_model: AscotCounterpartyWwrModel::GaussianCopulaLogOu {
            latent_correlation: -1.0,
            mean_reversion: 0.4,
            log_volatility: 0.6,
            calibration_pairs: 16,
            evaluation_pairs: 16,
            seed: 99,
        },
        ..Default::default()
    };
    let first =
        evaluate_convertible_ascot_xva_with_options(&bond(), &market, &config, &stochastic_options)
            .unwrap();
    let second =
        evaluate_convertible_ascot_xva_with_options(&bond(), &market, &config, &stochastic_options)
            .unwrap();
    assert_eq!(first, second);
    assert!(first.cva_standard_error.unwrap().is_finite());
    let invalid = AscotXvaOptions {
        counterparty_wwr_model: AscotCounterpartyWwrModel::GaussianCopulaLogOu {
            latent_correlation: 1.1,
            mean_reversion: 0.0,
            log_volatility: 0.1,
            calibration_pairs: 1,
            evaluation_pairs: 1,
            seed: 1,
        },
        ..Default::default()
    };
    assert!(
        evaluate_convertible_ascot_xva_with_options(&bond(), &market, &config, &invalid).is_err()
    );
}

#[test]
fn issuer_jump_and_missed_conversion_grid_are_rejected_or_finite() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.volatility = 0.0;
    let jump = evaluate_convertible_ascot_xva_with_options(
        &bond(),
        &market,
        &AscotXvaConfig {
            lattice_steps: 2,
            ..Default::default()
        },
        &AscotXvaOptions {
            issuer_default_stock_jump_fraction: 0.5,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(jump.report.cb_dirty_value.is_finite());
    let narrow = ConvertibleAscotXvaSpec {
        conversion_start: 0.10,
        conversion_end: 0.11,
        ..bond()
    };
    assert!(
        evaluate_convertible_ascot_xva(
            &narrow,
            &market,
            &AscotXvaConfig {
                lattice_steps: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn frictionless_decomposition_and_zero_xva_with_equity_linked_issuer_credit() {
    let curve = curve(0.02);
    let config = AscotXvaConfig {
        notional: 1_000_000.0,
        ..Default::default()
    };
    for elasticity in [0.0, 1.0, -1.0] {
        let mut market = market(&curve);
        market.issuer_wwr_elasticity = elasticity;
        let report = evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap();
        close(
            report.asset_swap_floor_value + report.ascot_option_value,
            report.cb_dirty_value,
            1e-6,
        );
        assert_eq!(report.decomposition_basis, 0.0);
        assert_eq!((report.cva, report.dva, report.fva), (0.0, 0.0, 0.0));
        assert_eq!(
            report.bilateral_xva_adjusted_ascot_value,
            report.ascot_option_value
        );
        assert_eq!(
            report,
            evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap()
        );
    }
}

#[test]
fn recall_penalty_reduces_option_and_leaves_nonnegative_basis() {
    let curve = curve(0.02);
    let market = market(&curve);
    let mut previous = f64::INFINITY;
    for penalty in [0.0, 10.0, 100.0, 1000.0, 100_000.0] {
        let config = AscotXvaConfig {
            recall_penalty_bps: penalty,
            ..Default::default()
        };
        let report = evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap();
        assert!(report.ascot_option_value < previous);
        assert!(report.decomposition_basis >= 0.0);
        close(
            report.decomposition_basis,
            report.cb_dirty_value - report.asset_swap_floor_value - report.ascot_option_value,
            1e-10,
        );
        previous = report.ascot_option_value;
    }
}

#[test]
fn rally_distress_raises_cva_and_distress_intensity_is_right_way_for_long_ascot() {
    let curve = curve(0.02);
    let mut market = market(&curve);
    market.spot = 70.0;
    market.issuer_hazard_rates = &[0.0, 0.0];
    let reports = [-1.0, 0.0, 1.0].map(|elasticity| {
        evaluate_convertible_ascot_xva(
            &bond(),
            &market,
            &AscotXvaConfig {
                counterparty_base_hazard: 0.01,
                counterparty_wwr_elasticity: elasticity,
                ..Default::default()
            },
        )
        .unwrap()
    });
    assert!(
        reports[0].cva > reports[1].cva && reports[1].cva > reports[2].cva,
        "CVA: {:?}",
        reports.map(|r| r.cva)
    );
    assert!(reports[2].cva > 0.0);
    assert_eq!(reports[0].ascot_option_value, reports[2].ascot_option_value);
    assert_eq!(reports[0].peak_epe, reports[2].peak_epe);
}

#[test]
fn constant_exposure_matches_competing_default_integrals_and_no_long_option_dva() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.spot = 130.0;
    market.volatility = 0.0;
    market.issuer_hazard_rates = &[0.0, 0.0];
    let bond = ConvertibleAscotXvaSpec {
        coupon_times: &[],
        coupon_amounts: &[],
        ..bond()
    };
    let config = AscotXvaConfig {
        counterparty_base_hazard: 0.2,
        own_base_hazard: 0.3,
        repo_funding_spread_bps: 100.0,
        collateral_threshold: 5.0,
        ..Default::default()
    };
    let report = evaluate_convertible_ascot_xva(&bond, &market, &config).unwrap();
    let annuity = (1.0 - (-0.5_f64 * bond.maturity).exp()) / 0.5;
    close(report.cva, 25.0 * 0.2 * 0.6 * annuity, 1e-10);
    close(report.fva, 25.0 * 0.01 * annuity, 1e-10);
    close(report.peak_epe, 25.0, 1e-10);
    assert_eq!(report.dva, 0.0);
    let unilateral = evaluate_convertible_ascot_xva(
        &bond,
        &market,
        &AscotXvaConfig {
            own_base_hazard: 0.0,
            ..config
        },
    )
    .unwrap();
    assert!(unilateral.cva > report.cva);
    let full_loss = evaluate_convertible_ascot_xva(
        &bond,
        &market,
        &AscotXvaConfig {
            own_base_hazard: 0.0,
            counterparty_base_hazard: 1000.0,
            counterparty_recovery: 0.0,
            ..config
        },
    )
    .unwrap();
    close(full_loss.cva, 25.0, 1e-10);
}

#[test]
fn call_forces_recall_and_put_terminates_option_exposure() {
    let curve = curve(0.02);
    let market = market(&curve);
    let call = [AscotExerciseWindow {
        start: 0.0,
        end: 0.0,
        dirty_price: 90.0,
        trigger_spot: None,
    }];
    let config = AscotXvaConfig {
        counterparty_base_hazard: 0.05,
        repo_funding_spread_bps: 100.0,
        ..Default::default()
    };
    let callable = ConvertibleAscotXvaSpec {
        calls: &call,
        ..bond()
    };
    let report = evaluate_convertible_ascot_xva(&callable, &market, &config).unwrap();
    close(report.cb_dirty_value, market.spot, 1e-10);
    close(report.asset_swap_floor_value, 90.0, 1e-10);
    close(report.ascot_option_value, 5.0, 1e-10);
    assert_eq!(
        (report.cva, report.fva, report.decomposition_basis),
        (0.0, 0.0, 0.0)
    );
    for calls in [
        [
            call[0],
            AscotExerciseWindow {
                dirty_price: 92.0,
                ..call[0]
            },
        ],
        [
            AscotExerciseWindow {
                dirty_price: 92.0,
                ..call[0]
            },
            call[0],
        ],
    ] {
        let overlapping = ConvertibleAscotXvaSpec {
            calls: &calls,
            ..bond()
        };
        assert_eq!(
            evaluate_convertible_ascot_xva(&overlapping, &market, &config).unwrap(),
            report
        );
    }
    let put = [AscotExerciseWindow {
        dirty_price: 500.0,
        ..call[0]
    }];
    let puttable = ConvertibleAscotXvaSpec {
        puts: &put,
        ..bond()
    };
    let report = evaluate_convertible_ascot_xva(&puttable, &market, &config).unwrap();
    close(report.cb_dirty_value, 500.0, 1e-10);
    assert_eq!(
        (report.ascot_option_value, report.cva, report.fva),
        (0.0, 0.0, 0.0)
    );
}

#[test]
fn collateral_scaling_carry_and_recovery_conventions() {
    let curve = curve(0.02);
    let market = market(&curve);
    let config = AscotXvaConfig {
        notional: 10_000.0,
        counterparty_base_hazard: 0.02,
        repo_funding_spread_bps: 50.0,
        crmw_protection_fee_bps: 20.0,
        collateral_threshold: 10.0,
        ..Default::default()
    };
    let report = evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap();
    let doubled = evaluate_convertible_ascot_xva(
        &bond(),
        &market,
        &AscotXvaConfig {
            notional: 2.0 * config.notional,
            collateral_threshold: 2.0 * config.collateral_threshold,
            ..config
        },
    )
    .unwrap();
    for (a, b) in [
        (doubled.cb_dirty_value, report.cb_dirty_value),
        (doubled.ascot_option_value, report.ascot_option_value),
        (
            doubled.asset_swap_floor_value,
            report.asset_swap_floor_value,
        ),
        (doubled.cva, report.cva),
        (doubled.fva, report.fva),
        (doubled.peak_epe, report.peak_epe),
    ] {
        close(a, 2.0 * b, 1e-9);
    }
    close(report.crmw_hedged_net_carry_bps, -70.0, 1e-12);
    close(
        report.bilateral_xva_adjusted_ascot_value,
        report.ascot_option_value - report.cva + report.dva - report.fva,
        1e-12,
    );
    let collateralized = evaluate_convertible_ascot_xva(
        &bond(),
        &market,
        &AscotXvaConfig {
            collateral_threshold: 1e15,
            ..config
        },
    )
    .unwrap();
    assert_eq!(
        (
            collateralized.cva,
            collateralized.fva,
            collateralized.peak_epe
        ),
        (0.0, 0.0, 0.0)
    );
    let recovered = evaluate_convertible_ascot_xva(
        &bond(),
        &market,
        &AscotXvaConfig {
            counterparty_recovery: 1.0,
            ..config
        },
    )
    .unwrap();
    assert_eq!(recovered.cva, 0.0);
    assert!(recovered.fva > 0.0);
    let zero = evaluate_convertible_ascot_xva(
        &bond(),
        &market,
        &AscotXvaConfig {
            notional: 0.0,
            ..config
        },
    )
    .unwrap();
    assert_eq!(
        (zero.cb_dirty_value, zero.cva, zero.fva, zero.peak_epe),
        (0.0, 0.0, 0.0, 0.0)
    );
}

#[test]
fn flat_credit_floor_matches_independent_discounted_cashflows_and_recovery() {
    let curve = curve(0.03);
    let mut market = market(&curve);
    market.spot = 1.0;
    market.volatility = 0.0;
    market.issuer_hazard_rates = &[0.02, 0.02];
    let config = AscotXvaConfig::default();
    let report = evaluate_convertible_ascot_xva(&bond(), &market, &config).unwrap();
    let dt = 2.0 / config.lattice_steps as f64;
    let expected = 100.0 * (-0.05_f64 * 2.0).exp()
        + 2.0 * (-0.05_f64).exp()
        + 3.0 * (-0.05_f64 * 2.0).exp()
        + (1..=config.lattice_steps)
            .map(|i| {
                40.0 * (1.0 - (-0.02 * dt).exp())
                    * (-0.03 * i as f64 * dt - 0.02 * (i - 1) as f64 * dt).exp()
            })
            .sum::<f64>();
    close(report.asset_swap_floor_value, expected, 1e-10);
    close(report.cb_dirty_value, expected, 1e-10);
    assert_eq!(report.ascot_option_value, 0.0);
}

#[test]
fn validation_rejects_all_nonfinite_config_fields_and_invalid_domains() {
    let curve = curve(0.02);
    let market = market(&curve);
    let bond = bond();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in 0..11 {
            let mut config = AscotXvaConfig::default();
            *match field {
                0 => &mut config.notional,
                1 => &mut config.asset_swap_spread_bps,
                2 => &mut config.recall_penalty_bps,
                3 => &mut config.repo_funding_spread_bps,
                4 => &mut config.crmw_protection_fee_bps,
                5 => &mut config.counterparty_base_hazard,
                6 => &mut config.counterparty_wwr_elasticity,
                7 => &mut config.counterparty_recovery,
                8 => &mut config.own_base_hazard,
                9 => &mut config.own_recovery,
                _ => &mut config.collateral_threshold,
            } = bad;
            assert!(
                evaluate_convertible_ascot_xva(&bond, &market, &config).is_err(),
                "field {field}"
            );
        }
    }
    let default = AscotXvaConfig::default();
    for config in [
        AscotXvaConfig {
            notional: -1.0,
            ..default
        },
        AscotXvaConfig {
            counterparty_base_hazard: -1.0,
            ..default
        },
        AscotXvaConfig {
            own_base_hazard: -1.0,
            ..default
        },
        AscotXvaConfig {
            counterparty_recovery: -0.01,
            ..default
        },
        AscotXvaConfig {
            own_recovery: 1.01,
            ..default
        },
        AscotXvaConfig {
            recall_penalty_bps: -1.0,
            ..default
        },
        AscotXvaConfig {
            collateral_threshold: -1.0,
            ..default
        },
        AscotXvaConfig {
            lattice_steps: 0,
            ..default
        },
        AscotXvaConfig {
            lattice_steps: usize::MAX,
            ..default
        },
    ] {
        assert!(evaluate_convertible_ascot_xva(&bond, &market, &config).is_err());
    }
}

#[test]
fn validation_rejects_malformed_curves_contracts_markets_and_overflows() {
    let curve = curve(0.02);
    let market = market(&curve);
    let config = AscotXvaConfig::default();
    for bad in [f64::NAN, -1.0, f64::INFINITY] {
        assert!(
            evaluate_convertible_ascot_xva(
                &bond(),
                &AscotMarketSnapshot {
                    volatility: bad,
                    ..market
                },
                &config
            )
            .is_err()
        );
        assert!(
            evaluate_convertible_ascot_xva(
                &bond(),
                &AscotMarketSnapshot {
                    spot: bad,
                    ..market
                },
                &config
            )
            .is_err()
        );
        assert!(
            evaluate_convertible_ascot_xva(
                &bond(),
                &AscotMarketSnapshot {
                    issuer_hazard_rates: &[bad, 0.02],
                    ..market
                },
                &config
            )
            .is_err()
        );
    }
    assert!(
        evaluate_convertible_ascot_xva(
            &ConvertibleAscotXvaSpec {
                coupon_amounts: &[2.0],
                ..bond()
            },
            &market,
            &config
        )
        .is_err()
    );
    assert!(
        evaluate_convertible_ascot_xva(
            &bond(),
            &AscotMarketSnapshot {
                issuer_recovery: 1.01,
                ..market
            },
            &config
        )
        .is_err()
    );
    assert!(
        evaluate_convertible_ascot_xva(
            &bond(),
            &AscotMarketSnapshot {
                volatility: 1e-6,
                ..market
            },
            &config
        )
        .is_err()
    );
    assert!(
        evaluate_convertible_ascot_xva(
            &bond(),
            &AscotMarketSnapshot {
                issuer_wwr_elasticity: f64::MAX,
                ..market
            },
            &config
        )
        .is_err()
    );
    let mut broken = curve.clone();
    broken.discounts[0] = f64::NAN;
    assert!(
        evaluate_convertible_ascot_xva(
            &bond(),
            &AscotMarketSnapshot {
                discount_curve: &broken,
                ..market
            },
            &config
        )
        .is_err()
    );
}

#[test]
fn lattice_cva_matches_explicit_pathwise_survival_not_current_node_hazard_shortcut() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.issuer_hazard_rates = &[0.0, 0.0];
    let bond = ConvertibleAscotXvaSpec {
        coupon_times: &[],
        coupon_amounts: &[],
        ..bond()
    };
    let config = AscotXvaConfig {
        lattice_steps: 5,
        counterparty_base_hazard: 0.2,
        counterparty_wwr_elasticity: -1.5,
        own_base_hazard: 0.1,
        repo_funding_spread_bps: 80.0,
        ..Default::default()
    };
    let dt = bond.maturity / config.lattice_steps as f64;
    let up = (market.volatility * dt.sqrt()).exp();
    let p = (1.0 - 1.0 / up) / (up - 1.0 / up);
    let (mut expected_cva, mut expected_fva) = (0.0, 0.0);
    // Enumerate every history independently, including its own survival product.
    for i in 0..config.lattice_steps {
        for path in 0..(1_usize << i) {
            let (mut stock, mut probability, mut survival) = (market.spot, 1.0, 1.0);
            for k in 0..i {
                let hazard = config.counterparty_base_hazard
                    * (market.spot / stock).powf(config.counterparty_wwr_elasticity);
                survival *= (-(hazard + config.own_base_hazard) * dt).exp();
                let is_up = path & (1 << k) != 0;
                stock *= if is_up { up } else { 1.0 / up };
                probability *= if is_up { p } else { 1.0 - p };
            }
            let remaining = config.lattice_steps - i;
            let mut option = 0.0;
            for future in 0..(1_usize << remaining) {
                let ups = future.count_ones() as i32;
                let downs = remaining as i32 - ups;
                let terminal = stock * up.powi(ups - downs);
                option += p.powi(ups) * (1.0 - p).powi(downs) * (terminal - 100.0).max(0.0);
            }
            let hazard = config.counterparty_base_hazard
                * (market.spot / stock).powf(config.counterparty_wwr_elasticity);
            let total = hazard + config.own_base_hazard;
            let weighted = probability * survival * option * (1.0 - (-total * dt).exp()) / total;
            expected_cva += weighted * hazard * (1.0 - config.counterparty_recovery);
            expected_fva += weighted * config.repo_funding_spread_bps * 1e-4;
        }
    }
    let report = evaluate_convertible_ascot_xva(&bond, &market, &config).unwrap();
    close(report.cva, expected_cva, 1e-10);
    close(report.fva, expected_fva, 1e-10);
}

#[test]
fn zero_credit_zero_coupon_ascot_converges_to_black_scholes_call() {
    let curve = curve(0.02);
    let market = AscotMarketSnapshot {
        issuer_hazard_times: &[],
        issuer_hazard_rates: &[],
        ..market(&curve)
    };
    let bond = ConvertibleAscotXvaSpec {
        coupon_times: &[],
        coupon_amounts: &[],
        ..bond()
    };
    let sigma_t = market.volatility * bond.maturity.sqrt();
    let d1 = ((market.spot / bond.redemption_amount).ln()
        + (0.02 + 0.5 * market.volatility.powi(2)) * bond.maturity)
        / sigma_t;
    let expected = market.spot * ql_math::norm_cdf(d1)
        - bond.redemption_amount * (-0.02 * bond.maturity).exp() * ql_math::norm_cdf(d1 - sigma_t);
    let report = evaluate_convertible_ascot_xva(
        &bond,
        &market,
        &AscotXvaConfig {
            lattice_steps: 512,
            ..Default::default()
        },
    )
    .unwrap();
    close(report.ascot_option_value, expected, 0.03);
    close(
        report.asset_swap_floor_value,
        100.0 * (-0.04_f64).exp(),
        1e-10,
    );
    let missed_call = [AscotExerciseWindow {
        start: 0.101,
        end: 0.102,
        dirty_price: 90.0,
        trigger_spot: None,
    }];
    assert!(
        evaluate_convertible_ascot_xva(
            &ConvertibleAscotXvaSpec {
                calls: &missed_call,
                ..bond
            },
            &market,
            &AscotXvaConfig {
                lattice_steps: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn ascot_exercise_strikes_never_override_issuer_calls() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.spot = 1.0;
    market.volatility = 0.0;
    market.issuer_hazard_rates = &[0.0, 0.0];
    let call = [AscotExerciseWindow {
        start: 0.0,
        end: 0.0,
        dirty_price: 80.0,
        trigger_spot: None,
    }];
    let config = AscotXvaConfig {
        lattice_steps: 4,
        ..Default::default()
    };
    for calls in [&[][..], &call[..]] {
        let bond = ConvertibleAscotXvaSpec {
            coupon_times: &[],
            coupon_amounts: &[],
            calls,
            ..bond()
        };
        let cb = if calls.is_empty() { 100.0 } else { 80.0 };
        for strike in [0.0, 50.0, 100.0, 150.0] {
            let result = evaluate_convertible_ascot_xva_with_options(
                &bond,
                &market,
                &config,
                &AscotXvaOptions {
                    strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![strike; 5]),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(result.cb_dirty_value, cb);
            assert_eq!(result.ascot_option_value, (cb - strike).max(0.0));
        }
    }
    let no_calls = ConvertibleAscotXvaSpec {
        coupon_times: &[],
        coupon_amounts: &[],
        ..bond()
    };
    // A cheap strike only at an intermediate exercise date must also be honored.
    let result = evaluate_convertible_ascot_xva_with_options(
        &no_calls,
        &market,
        &config,
        &AscotXvaOptions {
            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![
                150.0, 150.0, 50.0, 150.0, 150.0,
            ]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.cb_dirty_value, 100.0);
    assert_eq!(result.ascot_option_value, 50.0);
}

fn gaussian_options(log_volatility: f64, pairs: usize) -> AscotXvaOptions {
    AscotXvaOptions {
        counterparty_wwr_model: AscotCounterpartyWwrModel::GaussianCopulaLogOu {
            latent_correlation: 0.0,
            mean_reversion: 0.7,
            log_volatility,
            calibration_pairs: 32,
            evaluation_pairs: pairs,
            seed: 42,
        },
        ..Default::default()
    }
}

#[test]
fn gaussian_exposure_termination_is_absorbing_for_call_put_conversion_and_recall() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.issuer_hazard_rates = &[0.0, 0.0];
    let config = AscotXvaConfig {
        lattice_steps: 12,
        counterparty_base_hazard: 0.1,
        repo_funding_spread_bps: 100.0,
        ..Default::default()
    };
    let call = [AscotExerciseWindow {
        start: 0.0,
        end: 0.0,
        dirty_price: 1.0,
        trigger_spot: None,
    }];
    let put = [AscotExerciseWindow {
        start: 0.0,
        end: 0.0,
        dirty_price: 500.0,
        trigger_spot: None,
    }];
    for mode in 0..4 {
        let mut bond = ConvertibleAscotXvaSpec {
            coupon_times: &[],
            coupon_amounts: &[],
            ..bond()
        };
        let mut options = gaussian_options(0.7, 32);
        options.strike_convention = AscotStrikeConvention::DirtyStrikeSchedule(vec![50.0; 13]);
        let mut local_market = market;
        match mode {
            0 => bond.calls = &call,
            1 => bond.puts = &put,
            2 => {
                local_market.spot = 200.0;
                local_market.volatility = 0.0;
                local_market.dividend_yield = 0.5;
            }
            _ => {
                local_market.spot = 1.0;
                local_market.volatility = 0.0;
                options.strike_convention = AscotStrikeConvention::DirtyStrikeSchedule(
                    std::iter::once(0.0)
                        .chain(std::iter::repeat_n(150.0, 12))
                        .collect(),
                );
            }
        }
        let result =
            evaluate_convertible_ascot_xva_with_options(&bond, &local_market, &config, &options)
                .unwrap();
        assert!(result.ascot_option_value > 0.0);
        assert_eq!(result.cva, 0.0, "termination mode {mode}");
        assert_eq!(result.fva, 0.0, "termination mode {mode}");
        assert_eq!(result.combined_cost_standard_error, Some(0.0));
    }
}

#[test]
fn gaussian_pair_legs_share_shocks_and_tend_to_deterministic_exposure() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.issuer_hazard_rates = &[0.0, 0.0];
    market.spot = 100.0;
    let dt: f64 = 1.0;
    let up = (market.volatility * dt.sqrt()).exp();
    // Exactly symmetric branching: a single antithetic pair visits both level-one nodes.
    market.dividend_yield = -((up + 1.0 / up) / 2.0).ln() / dt;
    let bond = ConvertibleAscotXvaSpec {
        coupon_times: &[],
        coupon_amounts: &[],
        ..bond()
    };
    let config = AscotXvaConfig {
        lattice_steps: 2,
        counterparty_base_hazard: 0.03,
        repo_funding_spread_bps: 100.0,
        ..Default::default()
    };
    let mut options = gaussian_options(1e-12, 1);
    options.strike_convention = AscotStrikeConvention::DirtyStrikeSchedule(vec![0.0; 3]);
    let deterministic = evaluate_convertible_ascot_xva_with_options(
        &bond,
        &market,
        &config,
        &AscotXvaOptions {
            counterparty_wwr_model: AscotCounterpartyWwrModel::CoxElasticity,
            ..options.clone()
        },
    )
    .unwrap();
    let gaussian =
        evaluate_convertible_ascot_xva_with_options(&bond, &market, &config, &options).unwrap();
    assert!(deterministic.cva > 0.0);
    close(gaussian.cva, deterministic.cva, 1e-9);
    close(gaussian.fva, deterministic.fva, 1e-9);
}
