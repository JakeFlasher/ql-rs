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

fn ascot_cfg(configure: impl FnOnce(&mut AscotXvaConfig)) -> AscotXvaConfig {
    ascot_with(AscotXvaConfig::default(), configure)
}

fn ascot_with(
    mut base: AscotXvaConfig,
    configure: impl FnOnce(&mut AscotXvaConfig),
) -> AscotXvaConfig {
    configure(&mut base);
    base
}

#[test]
fn legacy_entry_point_matches_default_options_bit_for_bit() {
    let curve = curve(0.02);
    let market = market(&curve);
    let config = ascot_cfg(|c| c.notional = 123_456.0);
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
    let config = ascot_cfg(|c| c.lattice_steps = 4);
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
            &ascot_with(config, |c| c.recall_penalty_bps = 1.0),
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
        &ascot_cfg(|c| c.lattice_steps = 2),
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
        evaluate_convertible_ascot_xva(&narrow, &market, &ascot_cfg(|c| c.lattice_steps = 1))
            .is_err()
    );
}

#[test]
fn single_date_conversion_cannot_fall_between_lattice_dates() {
    let curve = curve(0.0);
    let market = market(&curve);
    let mut b = bond();
    b.conversion_start = 0.1;
    b.conversion_end = 0.1;
    assert!(
        evaluate_convertible_ascot_xva(&b, &market, &ascot_cfg(|c| c.lattice_steps = 1)).is_err()
    );
    assert!(
        evaluate_convertible_ascot_xva(&b, &market, &ascot_cfg(|c| c.lattice_steps = 20)).is_ok()
    );
}

#[test]
fn ascot_uses_the_supplied_spot_for_an_exact_trigger_tie() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.spot = 100.0;
    market.volatility = 0.0;
    let b = ConvertibleAscotXvaSpec {
        puts: &[AscotExerciseWindow {
            start: 0.0,
            end: 0.0,
            dirty_price: 120.0,
            trigger_spot: Some(100.0),
        }],
        ..bond()
    };
    let config = ascot_cfg(|c| c.lattice_steps = 2);
    assert_eq!(
        evaluate_convertible_ascot_xva(&b, &market, &config)
            .unwrap()
            .cb_dirty_value,
        120.0
    );
    market.spot = market.spot.next_up();
    assert!(
        evaluate_convertible_ascot_xva(&b, &market, &config)
            .unwrap()
            .cb_dirty_value
            < 110.0
    );
}

#[test]
fn ascot_retains_a_small_terminal_conversion_option() {
    let curve = curve(0.0);
    let mut market = market(&curve);
    market.spot = 100.0;
    market.issuer_hazard_rates = &[0.0, 0.0];
    let b = ConvertibleAscotXvaSpec {
        maturity: 1.0,
        conversion_start: 1.0,
        conversion_end: 1.0,
        coupon_times: &[],
        coupon_amounts: &[],
        ..bond()
    };
    let config = ascot_cfg(|c| c.lattice_steps = 1);
    for sigma in [1e-18_f64, 0.0, 1e-14, 1e-9] {
        market.volatility = sigma;
        for eta in [0.0, 0.5, 1.0] {
            let options = AscotXvaOptions {
                issuer_default_stock_jump_fraction: eta,
                ..Default::default()
            };
            let report =
                evaluate_convertible_ascot_xva_with_options(&b, &market, &config, &options)
                    .unwrap();
            // The one-step CRR call is S (exp(sigma)-1)/(exp(sigma)+1).
            let expected = 100.0 * (sigma * 0.5).tanh();
            close(report.ascot_option_value, expected, expected * 1e-12);
            close(report.cb_dirty_value, 100.0 + expected, 3e-14);
        }
    }
}

#[test]
fn frictionless_decomposition_and_zero_xva_with_equity_linked_issuer_credit() {
    let curve = curve(0.02);
    let config = ascot_cfg(|c| c.notional = 1_000_000.0);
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
        let config = ascot_cfg(|c| c.recall_penalty_bps = penalty);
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
        &ascot_with(config, |c| c.own_base_hazard = 0.0),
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
        &ascot_with(config, |c| c.collateral_threshold = 1e15),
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
        &ascot_with(config, |c| c.counterparty_recovery = 1.0),
    )
    .unwrap();
    assert_eq!(recovered.cva, 0.0);
    assert!(recovered.fva > 0.0);
    let zero =
        evaluate_convertible_ascot_xva(&bond(), &market, &ascot_with(config, |c| c.notional = 0.0))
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
    for mutate in [
        (|c: &mut AscotXvaConfig| c.notional = -1.0) as fn(&mut AscotXvaConfig),
        |c| c.counterparty_base_hazard = -1.0,
        |c| c.own_base_hazard = -1.0,
        |c| c.counterparty_recovery = -0.01,
        |c| c.own_recovery = 1.01,
        |c| c.recall_penalty_bps = -1.0,
        |c| c.collateral_threshold = -1.0,
        |c| c.lattice_steps = 0,
        |c| c.lattice_steps = usize::MAX,
    ] {
        assert!(evaluate_convertible_ascot_xva(&bond, &market, &ascot_cfg(mutate)).is_err());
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
    let report =
        evaluate_convertible_ascot_xva(&bond, &market, &ascot_cfg(|c| c.lattice_steps = 512))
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
            &ascot_cfg(|c| c.lattice_steps = 1)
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
    let config = ascot_cfg(|c| c.lattice_steps = 4);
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

fn hybrid_fixture(
    stochastic: bool,
    early_conversion: bool,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    use ccb::*;
    let date = Date::from_ymd(2024, 1, 3).unwrap();
    let end = Date::from_ymd(2024, 4, 3).unwrap();
    let terms = ConvertibleBondSpec {
        schema_version: Default::default(),
        id: InstrumentId::new("surface-ascot").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: Default::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: Default::default(),
        face_per_unit: 100.0,
        issue_date: date,
        accrual_start_date: None,
        listing_date: date,
        maturity_date: end,
        coupons: vec![],
        conversion: ConversionTerms {
            window_start: if early_conversion { date } else { end },
            window_end: end,
            initial_ratio: 1.0,
            initial_price: 100.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
            exchangeable_dividend_rule: Default::default(),
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: Default::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let contract = resolve_contract(
        terms.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        date,
        None,
    )
    .unwrap();
    let spot = if early_conversion { 200.0 } else { 80.0 };
    let market = ConvertibleMarketSnapshot::try_new(
        date,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: date,
            times: vec![1.0],
            discounts: vec![(-0.02_f64).exp()],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        Some(CreditCurveSnapshot {
            reference_date: date,
            pillar_times: vec![1.0],
            hazard_rates: vec![0.08],
            recovery_rate: 0.4,
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        Some(EquityVolSnapshot {
            valuation_date: date,
            spot,
            flat_volatility: if stochastic { 0.2 } else { 0.0 },
            min_time: 0.0,
            max_time: 2.0,
        }),
        spot,
        vec![],
        if early_conversion {
            Some(CurveSnapshot {
                times: vec![1.0],
                values: vec![0.5],
                extrapolation: CurveExtrapolation::FlatForward,
            })
        } else {
            None
        },
        None,
    )
    .unwrap();
    let model = HwHazardCbModel {
        rate_volatility: if stochastic { 0.02 } else { 0.0 },
        hazard_log_volatility: if stochastic { 0.2 } else { 0.0 },
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.3,
        rate_hazard_correlation: 0.1,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        basis_degree: 2,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let prepared = prepare_hybrid_cb_model(&contract, &market, &model, &cfg).unwrap();
    let end = *prepared.times().last().unwrap();
    let times = if stochastic {
        vec![
            0.0,
            prepared.times()[prepared.times().len() / 3],
            prepared.times()[2 * prepared.times().len() / 3],
            end,
        ]
    } else {
        vec![0.0, end]
    };
    let horizons = times
        .into_iter()
        .map(|t| {
            if t == 0.0 {
                HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(spot.ln(), spot.ln()), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                }
            } else if t == end {
                HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(1.0_f64.ln(), 1000.0_f64.ln()), (-1.0, 1.0), (-5.0, 5.0)],
                    degrees: [0; 3],
                }
            } else {
                HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [
                        (spot.ln() - 0.07 * t.sqrt(), spot.ln() + 0.07 * t.sqrt()),
                        (-0.007 * t.sqrt(), 0.007 * t.sqrt()),
                        (-0.07 * t.sqrt(), 0.07 * t.sqrt()),
                    ],
                    degrees: [2; 3],
                }
            }
        })
        .collect();
    let surface = fit_hybrid_cb_chebyshev_surface(
        &prepared,
        &HybridCbSurfaceRequest {
            horizons,
            config: cfg,
        },
    )
    .unwrap();
    (prepared, surface)
}

fn hybrid_spec(prepared: &ccb::PreparedHybridCbModel) -> ConvertibleAscotXvaSpec<'static> {
    let contract = prepared.contract();
    let maturity = *prepared.times().last().unwrap();
    ConvertibleAscotXvaSpec {
        face_value: 100.0,
        redemption_amount: 100.0,
        conversion_ratio: 1.0,
        maturity,
        conversion_start: ((contract.spec.spec.conversion.window_start - contract.valuation_date)
            as f64
            / 365.0)
            .max(0.0),
        conversion_end: maturity,
        coupon_times: &[],
        coupon_amounts: &[],
        calls: &[],
        puts: &[],
    }
}

fn hybrid_config(horizons: usize) -> ql_portfolio::HybridSurfaceAscotXvaConfig {
    let mut strikes = vec![200.0; horizons];
    strikes[horizons - 1] = 0.0;
    ql_portfolio::HybridSurfaceAscotXvaConfig {
        xva: AscotXvaConfig {
            notional: 250.0,
            counterparty_base_hazard: 0.12,
            own_base_hazard: 0.07,
            repo_funding_spread_bps: 50.0,
            ..Default::default()
        },
        strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(strikes),
        training_paths: 128,
        evaluation_paths: 128,
        domain_policy: ql_portfolio::HybridAscotDomainPolicy::Clamp,
        ..Default::default()
    }
}

#[test]
fn hybrid_surface_multi_horizon_queries_are_pure_and_first_to_default_costs_agree() {
    use ql_portfolio::*;
    let (prepared, surface) = hybrid_fixture(true, false);
    let spec = hybrid_spec(&prepared);
    let config = hybrid_config(surface.slices().len());
    let diagnostics = surface.diagnostics().clone();
    let report = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        &spec, &prepared, &surface, &config,
    )
    .unwrap();
    assert_eq!(surface.diagnostics(), &diagnostics);
    assert_eq!(diagnostics.conditional_amc_calls, 0);
    assert_eq!(diagnostics.training_rollbacks, 1);
    assert_eq!(
        report.surface_queries,
        (config.training_paths + config.evaluation_paths) * surface.slices().len()
    );
    assert!(report.out_of_domain_count > 0 && report.out_of_domain_count < report.surface_queries);
    assert_eq!(report.expected_exposure_profile.len(), 4);
    assert!(
        report
            .expected_exposure_profile
            .iter()
            .chain(&report.pfe_95_profile)
            .all(|v| v.is_finite() && *v >= 0.0)
    );
    assert_eq!(report.expected_negative_exposure_profile, vec![0.0; 4]);
    assert_eq!(report.dva, 0.0);
    assert_eq!(*report.expected_exposure_profile.last().unwrap(), 0.0);
    assert_eq!(*report.pfe_95_profile.last().unwrap(), 0.0);
    assert!(report.cva > 0.0 && report.fva > 0.0 && report.time_weighted_epe > 0.0);
    assert_eq!(
        report.peak_epe,
        report
            .expected_exposure_profile
            .iter()
            .copied()
            .fold(0.0, f64::max)
    );
    close(report.cva / (0.12 * 0.6), report.fva / 0.005, 1e-10);
    let mut no_own = config.clone();
    no_own.xva.own_base_hazard = 0.0;
    let unilateral = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        &spec, &prepared, &surface, &no_own,
    )
    .unwrap();
    assert!(unilateral.cva > report.cva && unilateral.fva > report.fva);
    assert_eq!(
        unilateral.expected_exposure_profile,
        report.expected_exposure_profile
    );
    let repeat = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        &spec, &prepared, &surface, &config,
    )
    .unwrap();
    assert_eq!(repeat, report);
    let strict = HybridSurfaceAscotXvaConfig {
        domain_policy: HybridAscotDomainPolicy::Reject,
        ..config.clone()
    };
    assert!(
        evaluate_convertible_ascot_xva_with_hybrid_surface_config(
            &spec, &prepared, &surface, &strict
        )
        .is_err()
    );
    for mutate in 0..5 {
        let mut invalid = config.clone();
        match mutate {
            0 => invalid.xva.counterparty_base_hazard = f64::NAN,
            1 => invalid.xva.notional = -1.0,
            2 => invalid.training_paths = usize::MAX,
            3 => invalid.xva.asset_swap_spread_bps = 1.0,
            _ => invalid.strike_convention = AscotStrikeConvention::DirtyStrikeSchedule(vec![0.0]),
        }
        assert!(
            evaluate_convertible_ascot_xva_with_hybrid_surface_config(
                &spec, &prepared, &surface, &invalid
            )
            .is_err()
        );
    }
    let wrong = ConvertibleAscotXvaSpec {
        conversion_ratio: 2.0,
        ..spec
    };
    assert!(
        evaluate_convertible_ascot_xva_with_hybrid_surface_config(
            &wrong, &prepared, &surface, &config
        )
        .is_err()
    );
}

#[test]
fn hybrid_surface_deterministic_competing_risk_integral_and_contractual_strikes() {
    use ql_portfolio::*;
    let (prepared, surface) = hybrid_fixture(false, false);
    let spec = hybrid_spec(&prepared);
    let mut config = hybrid_config(2);
    config.domain_policy = HybridAscotDomainPolicy::Reject;
    let report = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        &spec, &prepared, &surface, &config,
    )
    .unwrap();
    let ee = 250.0 * (-0.10 * spec.maturity).exp();
    let total = 0.02 + 0.08 + 0.12 + 0.07;
    let integral = -(-total * spec.maturity).exp_m1() / total;
    close(report.expected_exposure_profile[0], ee, 1e-9);
    close(report.ascot_option_value, ee, 1e-9);
    close(report.cva, ee * integral * 0.12 * 0.6, 1e-10);
    close(report.fva, ee * integral * 0.005, 1e-10);
    close(
        report.time_weighted_epe,
        ee * (-(-0.08 * spec.maturity).exp_m1()) / (0.08 * spec.maturity),
        1e-9,
    );
    assert_eq!(report.out_of_domain_count, 0);
    close(report.pfe_95_profile[0], ee, 1e-9);
    config.strike_convention = AscotStrikeConvention::ParAccruedFunding {
        accrued_cash_by_step: vec![100.0, -100.0],
        recall_spread_bps: 0.0,
    };
    assert_eq!(
        evaluate_convertible_ascot_xva_with_hybrid_surface_config(
            &spec, &prepared, &surface, &config
        )
        .unwrap(),
        report
    );
    let default =
        evaluate_convertible_ascot_xva_with_hybrid_surface(&spec, &prepared, &surface).unwrap();
    assert_eq!(default.cva, 0.0);
    assert_eq!(default.fva, 0.0);
}

#[test]
fn hybrid_surface_call_put_recall_and_conversion_terminate_absorbingly() {
    use ql_portfolio::*;
    let (prepared, surface) = hybrid_fixture(true, false);
    let base = hybrid_spec(&prepared);
    let t = surface.slices()[1].value.horizon_time();
    for event in 0..3 {
        let mut config = hybrid_config(4);
        config.strike_convention =
            AscotStrikeConvention::DirtyStrikeSchedule(vec![200.0, 0.0, 500.0, 500.0]);
        let windows = [AscotExerciseWindow {
            start: t,
            end: t,
            dirty_price: if event == 0 { 1.0 } else { 1000.0 },
            trigger_spot: None,
        }];
        let spec = ConvertibleAscotXvaSpec {
            calls: if event == 0 { &windows } else { &[] },
            puts: if event == 1 { &windows } else { &[] },
            ..base
        };
        let report = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
            &spec, &prepared, &surface, &config,
        )
        .unwrap();
        assert!(report.expected_exposure_profile[0] > 0.0);
        assert_eq!(&report.expected_exposure_profile[1..], &[0.0; 3]);
        assert_eq!(&report.pfe_95_profile[1..], &[0.0; 3]);
    }
    let (prepared, surface) = hybrid_fixture(false, true);
    let report = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        &hybrid_spec(&prepared),
        &prepared,
        &surface,
        &hybrid_config(2),
    )
    .unwrap();
    assert_eq!(report.expected_exposure_profile, vec![0.0; 2]);
    assert_eq!(report.cva, 0.0);
    assert_eq!(report.fva, 0.0);
}

#[test]
fn w6_one_pair_has_no_standard_error_but_two_pairs_do() {
    let curve = curve(0.02);
    let market = market(&curve);
    let config = ascot_cfg(|c| c.lattice_steps = 4);
    for pairs in [1, 2] {
        let estimate = evaluate_convertible_ascot_xva_with_options(
            &bond(),
            &market,
            &config,
            &gaussian_options(0.0, pairs),
        )
        .unwrap();
        assert_eq!(estimate.cva_standard_error.is_some(), pairs >= 2);
        assert_eq!(estimate.fva_standard_error.is_some(), pairs >= 2);
        assert_eq!(estimate.combined_cost_standard_error.is_some(), pairs >= 2);
    }
}

fn netting_fixture(
    face: f64,
    hazard: f64,
    stochastic: bool,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    netting_fixture_named(face, hazard, stochastic, "netting-fixture")
}

fn netting_fixture_named(
    face: f64,
    hazard: f64,
    stochastic: bool,
    id: &str,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    let (base, _) = hybrid_fixture(false, false);
    let mut spec = base.contract().spec.spec.clone();
    spec.id = ccb::InstrumentId::new(id).unwrap();
    spec.face_per_unit = face;
    spec.conversion.initial_ratio = face / spec.conversion.initial_price;
    let contract = ccb::resolve_contract(
        spec.validate().unwrap(),
        &base.contract().calendar,
        base.contract().valuation_date,
        None,
    )
    .unwrap();
    let mut market = base.market().clone();
    market
        .credit_curve
        .as_mut()
        .unwrap()
        .hazard_rates
        .fill(hazard);
    market.discount_curve.discounts.fill(1.0);
    market.equity_surface.as_mut().unwrap().flat_volatility = if stochastic { 0.15 } else { 0.0 };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        basis_degree: 2,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(&contract, &market, &model, &cfg).unwrap();
    let times = [
        0.0,
        p.times()[p.times().len() / 2],
        *p.times().last().unwrap(),
    ];
    let mut req = Vec::new();
    for time in times {
        let x = market.spot.ln() + hazard * time;
        req.push(ccb::HybridCbHorizonRequest {
            horizon_time: time,
            bounds: [
                if stochastic && time > 0.0 && time < times[2] {
                    (x - 0.04, x + 0.04)
                } else {
                    (x, x)
                },
                (0.0, 0.0),
                (0.0, 0.0),
            ],
            degrees: if stochastic && time > 0.0 && time < times[2] {
                [2, 0, 0]
            } else {
                [0; 3]
            },
        });
    }
    let surface = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            horizons: req,
            config: cfg,
        },
    )
    .unwrap();
    (p, surface)
}

fn netting_factors(ids: &[(&str, &str)]) -> ql_portfolio::ConvertibleNettingFactorConfig {
    ql_portfolio::ConvertibleNettingFactorConfig {
        rate_loadings: vec![0.0],
        equity_loadings: ids
            .iter()
            .map(|(_, e)| (e.to_string(), vec![0.0]))
            .collect(),
        issuer_loadings: ids
            .iter()
            .map(|(i, _)| (i.to_string(), vec![0.0]))
            .collect(),
        counterparty_loadings: vec![0.0],
        counterparty_base_hazard: 0.2,
        counterparty_mean_reversion: 0.3,
        counterparty_log_volatility: 0.0,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.1,
        own_recovery: 0.4,
    }
}

fn netting_config<'a>(
    times: &'a [f64],
    factors: &'a ql_portfolio::ConvertibleNettingFactorConfig,
) -> ql_portfolio::ConvertibleNettingSetXvaConfig<'a> {
    use ql_portfolio::*;
    ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "csa",
            counterparty_id: "cp",
            own_entity_id: "own",
            currency: &ccb::Currency::Cny,
            vm_enabled: false,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 1.0,
            coverage_post: 1.0,
            margin_period_of_risk_steps: 0,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors,
        horizon_times: times,
        exposure_horizon_count: times.len(),
        training_paths: 32,
        evaluation_paths: 4,
        seed: 71,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: ccb::LsmcConfig {
            num_paths: 64,
            steps_per_year: 12,
            antithetic_control_variate: true,
            ..Default::default()
        },
        domain_policy: HybridAscotDomainPolicy::Clamp,
        funding_borrow_spread: 0.03,
        funding_lend_spread: 0.01,
        im_funding_spread: 0.02,
    }
}

fn cb_trade<'a>(
    trade_id: &'a str,
    signed_face_notional: f64,
    prepared: &'a ccb::PreparedHybridCbModel,
    surface: &'a ccb::HybridCbChebyshevSurface,
) -> ql_portfolio::ConvertibleNettingSetTradeSpec<'a> {
    cb_trade_ids(trade_id, "i", "e", signed_face_notional, prepared, surface)
}

fn cb_trade_ids<'a>(
    trade_id: &'a str,
    issuer_id: &'a str,
    equity_id: &'a str,
    signed_face_notional: f64,
    prepared: &'a ccb::PreparedHybridCbModel,
    surface: &'a ccb::HybridCbChebyshevSurface,
) -> ql_portfolio::ConvertibleNettingSetTradeSpec<'a> {
    ql_portfolio::ConvertibleNettingSetTradeSpec {
        trade_id,
        issuer_id,
        equity_id,
        signed_face_notional,
        prepared,
        surface,
        payoff: ql_portfolio::ConvertibleExposurePayoff::CbLinkedClaim,
    }
}

fn frozen_risk(
    factors: Vec<ql_portfolio::NettingXvaRiskFactor>,
) -> ql_portfolio::NettingXvaRiskConfig {
    ql_portfolio::NettingXvaRiskConfig {
        factors,
        scope: ql_portfolio::NettingXvaRiskScope::FrozenSurfacePathLaw,
        include_trade_marginals: false,
        include_removals: false,
    }
}

fn conditional_risk(
    factors: Vec<ql_portfolio::NettingXvaRiskFactor>,
    include_trade_marginals: bool,
    include_removals: bool,
) -> ql_portfolio::NettingXvaRiskConfig {
    ql_portfolio::NettingXvaRiskConfig {
        factors,
        scope: ql_portfolio::NettingXvaRiskScope::ConditionalUnitClaims,
        include_trade_marginals,
        include_removals,
    }
}

fn stress_limit(
    id: &str,
    scenario_id: &str,
    netting_set_id: Option<&str>,
    metric: ql_portfolio::ConvertibleStressLimitMetric,
    lower: Option<f64>,
    upper: Option<f64>,
) -> ql_portfolio::ConvertibleStressLimit {
    ql_portfolio::ConvertibleStressLimit {
        id: id.into(),
        scenario_id: scenario_id.into(),
        netting_set_id: netting_set_id.map(Into::into),
        metric,
        lower,
        upper,
    }
}

#[test]
fn w6_netting_signed_face_first_to_default_csa_and_euler_oracles() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(250.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("issuer", "equity")]);
    let mut cfg = netting_config(&times, &f);
    let long = cb_trade_ids("long", "issuer", "equity", 500.0, &p, &s);
    let report = evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    close(report.expected_exposure[0], 500.0, 1e-8);
    let a = (1.0 - (-0.3 * times[2]).exp()) / 0.3;
    close(report.cva, 500.0 * 0.2 * 0.6 * a, 1e-8);
    close(report.fca, 500.0 * 0.03 * a, 1e-8);
    close(report.dva, 0.0, 0.0);
    close(
        report.cva,
        report.trade_cva_contributions[0].euler_cva.unwrap(),
        1e-7,
    );
    close(
        report.fva,
        report.fca - report.fba + report.im_funding_cost,
        0.0,
    );
    assert_eq!(report.cva_standard_error, Some(0.0));
    assert_eq!(report.conditional_amc_calls, 0);
    cfg.evaluation_paths = 2;
    assert_eq!(
        evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg)
            .unwrap()
            .cva_standard_error,
        None
    );
    cfg.evaluation_paths = 32;
    let short = ConvertibleNettingSetTradeSpec {
        trade_id: "short",
        signed_face_notional: -500.0,
        ..long.clone()
    };
    let cancelled =
        evaluate_convertible_netting_set_xva(&[long.clone(), short.clone()], &cfg).unwrap();
    assert_eq!(cancelled.net_face_notional, 0.0);
    assert_eq!(cancelled.gross_face_notional, 1000.0);
    close(cancelled.cva, 0.0, 0.0);
    close(cancelled.fva, 0.0, 0.0);
    assert!(cancelled.expected_exposure.iter().all(|x| *x == 0.0));
    assert!(cancelled.trade_cva_contributions[1].removal_cva < 0.0);
    let negative = evaluate_convertible_netting_set_xva(&[short], &cfg).unwrap();
    close(negative.dva, 500.0 * 0.1 * 0.6 * a, 1e-8);
    cfg.csa.vm_enabled = true;
    let margined = evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    close(margined.cva, 0.0, 1e-10);
    close(margined.fca, 0.0, 1e-10);
    cfg.csa.received_vm_reusable = false;
    let segregated =
        evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    close(segregated.cva, 0.0, 1e-10);
    close(segregated.fca, report.fca, 1e-8);
    cfg.csa.vm_enabled = false;
    cfg.csa.opening_vm_received = -20.0;
    cfg.csa.initial_margin_received = 30.0;
    cfg.csa.initial_margin_posted = 40.0;
    let im = evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    close(im.expected_exposure[0], 490.0, 1e-8);
    close(im.im_funding_cost, 40.0 * 0.02 * a, 1e-8);
    assert_eq!(im.trade_cva_contributions[0].euler_cva, None);
    cfg.csa.vm_enabled = true;
    cfg.csa.coverage_receive = 0.5;
    cfg.csa.threshold_receive = 100.0;
    cfg.csa.mta_receive = 300.0;
    let mta = evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    close(mta.expected_exposure[0], 490.0, 1e-8); // transfer 220 < receive MTA
    cfg.csa.mta_receive = 100.0;
    let partial = evaluate_convertible_netting_set_xva(&[long], &cfg).unwrap();
    close(partial.expected_exposure[0], 270.0, 1e-8);
}

#[test]
fn w6_netting_forward_mpor_keeps_maturity_cash_and_validates_extension() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    let t = cb_trade("t", 100.0, &p, &s);
    cfg.csa.margin_period_of_risk_steps = 1;
    assert!(evaluate_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).is_err());
    cfg.exposure_horizon_count = 2;
    let report = evaluate_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let analytic = 100.0 * 0.2 * 0.6 * (1.0 - (-0.3 * times[2]).exp()) / 0.3;
    close(report.cva, analytic, 1e-8); // zero post-maturity mark still has unpaid redemption
    cfg.csa.vm_enabled = true;
    close(
        evaluate_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg)
            .unwrap()
            .cva,
        0.0,
        1e-10,
    );
    cfg.csa.vm_enabled = false;
    cfg.csa.coverage_post = 0.5;
    cfg.csa.threshold_post = 10.0;
    cfg.csa.mta_post = 1.0;
    cfg.csa.vm_enabled = true;
    let short = ConvertibleNettingSetTradeSpec {
        signed_face_notional: -100.0,
        ..t
    };
    let report = evaluate_convertible_netting_set_xva(&[short], &cfg).unwrap();
    close(report.expected_negative_exposure[0], 55.0, 1e-8);
}

#[test]
fn w6_netting_identity_shared_defaults_permutation_and_rejections() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 2.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("a", "ea"), ("b", "eb")]);
    let mut cfg = netting_config(&times, &f);
    cfg.evaluation_paths = 32;
    let a = cb_trade_ids("a", "a", "ea", 100.0, &p, &s);
    let (p_b, s_b) = netting_fixture_named(100.0, 2.0, false, "independent-b");
    let b = ConvertibleNettingSetTradeSpec {
        trade_id: "b",
        issuer_id: "b",
        equity_id: "eb",
        signed_face_notional: -100.0,
        prepared: &p_b,
        surface: &s_b,
        ..a.clone()
    };
    let report = evaluate_convertible_netting_set_xva(&[a.clone(), b.clone()], &cfg).unwrap();
    let reversed = evaluate_convertible_netting_set_xva(&[b.clone(), a.clone()], &cfg).unwrap();
    assert_eq!(report.cva, reversed.cva);
    assert_eq!(report.expected_exposure, reversed.expected_exposure);
    assert_eq!(reversed.trade_cva_contributions[0].trade_id, "b");
    assert!(report.expected_exposure[1] > 0.0);
    let shared_f = netting_factors(&[("a", "ea")]);
    let shared_cfg = netting_config(&times, &shared_f);
    let shared = ConvertibleNettingSetTradeSpec {
        issuer_id: "a",
        equity_id: "ea",
        ..b.clone()
    };
    close(
        evaluate_convertible_netting_set_xva(&[a.clone(), shared], &shared_cfg)
            .unwrap()
            .cva,
        0.0,
        0.0,
    );
    assert!(evaluate_convertible_netting_set_xva(&[a.clone(), a.clone()], &shared_cfg).is_err());
    let mut wrong = shared_cfg.clone();
    wrong.csa.counterparty_id = "a";
    assert!(evaluate_convertible_netting_set_xva(std::slice::from_ref(&a), &wrong).is_err());
    wrong = shared_cfg.clone();
    wrong.csa.currency = &ccb::Currency::Usd;
    assert!(evaluate_convertible_netting_set_xva(std::slice::from_ref(&a), &wrong).is_err());
    let mut bad_f = shared_f.clone();
    bad_f.equity_loadings.get_mut("ea").unwrap()[0] = 2.0;
    wrong = shared_cfg.clone();
    wrong.factors = &bad_f;
    assert!(evaluate_convertible_netting_set_xva(std::slice::from_ref(&a), &wrong).is_err());
    let mut market = p.market().clone();
    market.credit_recovery = Some(0.5);
    let bad_p = ccb::prepare_hybrid_cb_model(
        p.contract(),
        &market,
        p.model(),
        &shared_cfg.conditional_lsmc,
    )
    .unwrap();
    let bad = ConvertibleNettingSetTradeSpec {
        prepared: &bad_p,
        ..a
    };
    assert!(evaluate_convertible_netting_set_xva(&[bad], &shared_cfg).is_err());
}

#[test]
fn w6_contractual_high_strike_settles_on_underlying_conversion_not_recall() {
    let discount = curve(0.0);
    let mut m = market(&discount);
    m.spot = 200.0;
    m.volatility = 0.0;
    m.dividend_yield = 0.5;
    m.issuer_hazard_times = &[];
    m.issuer_hazard_rates = &[];
    let mut b = bond();
    b.coupon_times = &[];
    b.coupon_amounts = &[];
    let cfg = AscotXvaConfig {
        lattice_steps: 4,
        counterparty_base_hazard: 0.2,
        ..Default::default()
    };
    let options = AscotXvaOptions {
        strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![
            1000.0, 0.0, 0.0, 0.0, 0.0,
        ]),
        ..Default::default()
    };
    let result = evaluate_convertible_ascot_xva_with_options(&b, &m, &cfg, &options).unwrap();
    close(result.ascot_option_value, 0.0, 0.0);
    close(result.peak_epe, 0.0, 0.0);
    close(result.cva, 0.0, 0.0);
}

#[test]
fn w6_hybrid_overlay_guard_and_early_settlement_skip_unusable_tail_domains() {
    use ql_portfolio::*;
    let (p, s) = hybrid_fixture(true, false);
    let mut spec = hybrid_spec(&p);
    let calls = [AscotExerciseWindow {
        start: 0.0,
        end: 0.0,
        dirty_price: 1.0,
        trigger_spot: None,
    }];
    spec.calls = &calls;
    let mut cfg = hybrid_config(s.slices().len());
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let report =
        evaluate_convertible_ascot_xva_with_hybrid_surface_config(&spec, &p, &s, &cfg).unwrap();
    assert_eq!(
        report.surface_queries,
        cfg.training_paths + cfg.evaluation_paths
    );
    assert!(report.expected_exposure_profile.iter().all(|x| *x == 0.0));
    cfg.strike_convention = AscotStrikeConvention::ModeledFloorPlusFee;
    assert!(matches!(
        evaluate_convertible_ascot_xva_with_hybrid_surface_config(&spec, &p, &s, &cfg),
        Err(AscotXvaError::InvalidInput(_))
    ));
}

#[test]
fn w6_netting_shared_equity_cancellation_zero_hazards_and_conditional_fallback() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.0, true);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let mut f = netting_factors(&[("i", "e")]);
    f.counterparty_base_hazard = 0.0;
    f.own_hazard_rate = 0.0;
    let mut cfg = netting_config(&times, &f);
    let long = cb_trade("l", 100.0, &p, &s);
    let short = ConvertibleNettingSetTradeSpec {
        trade_id: "s",
        signed_face_notional: -100.0,
        ..long.clone()
    };
    let r = evaluate_convertible_netting_set_xva(&[long.clone(), short], &cfg).unwrap();
    assert!(
        r.expected_exposure
            .iter()
            .chain(&r.expected_negative_exposure)
            .all(|x| *x == 0.0)
    );
    assert_eq!(r.cva, 0.0);
    assert_eq!(r.dva, 0.0);
    cfg.mark_mode = ConvertibleNettingMarkMode::SurfaceWithConditionalFallback;
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.evaluation_paths = 4;
    let r = evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    assert!(r.conditional_amc_calls > 0);
    assert_eq!(r.conditional_amc_calls, r.out_of_domain_count);
    cfg.mark_mode = ConvertibleNettingMarkMode::DirectConditionalAmc;
    let r = evaluate_convertible_netting_set_xva(std::slice::from_ref(&long), &cfg).unwrap();
    assert_eq!(r.surface_queries, 0);
    assert_eq!(r.conditional_amc_calls, 8);
    cfg.mark_mode = ConvertibleNettingMarkMode::SurfaceOnly;
    assert!(evaluate_convertible_netting_set_xva(&[long], &cfg).is_err());
}

#[test]
fn w6_finite_huge_issuer_hazard_underflow_is_absorbing_without_future_queries() {
    use ql_portfolio::*;
    let (base, _) = hybrid_fixture(false, false);
    let mut market = base.market().clone();
    market
        .credit_curve
        .as_mut()
        .unwrap()
        .hazard_rates
        .fill(4000.0);
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(base.contract(), &market, &model, &cfg).unwrap();
    let end = *p.times().last().unwrap();
    let s = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config: cfg,
            horizons: [0.0, end]
                .map(|t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(market.spot.ln(), market.spot.ln()), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                })
                .to_vec(),
        },
    )
    .unwrap();
    let trajectory = p
        .sample_path_trajectory(
            ccb::HybridCbConditionalState {
                horizon_time: 0.0,
                log_spot: market.spot.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            7,
            0,
        )
        .unwrap();
    assert_eq!(trajectory.last().unwrap().survival, 0.0);
    let mut outer = hybrid_config(2);
    outer.strike_convention = AscotStrikeConvention::DirtyStrikeSchedule(vec![1000.0, 0.0]);
    let report =
        evaluate_convertible_ascot_xva_with_hybrid_surface_config(&hybrid_spec(&p), &p, &s, &outer)
            .unwrap();
    assert_eq!(
        report.surface_queries,
        outer.training_paths + outer.evaluation_paths
    );
    assert_eq!(report.pfe_95_profile[1], 0.0);
    let factors = netting_factors(&[("i", "e")]);
    let times = [0.0, end];
    let config = netting_config(&times, &factors);
    let trade = cb_trade("t", 100.0, &p, &s);
    let report = evaluate_convertible_netting_set_xva(&[trade], &config).unwrap();
    assert_eq!(report.expected_exposure[1], 0.0);
    assert_eq!(report.pfe_95[1], 0.0);
}

#[test]
fn w6_netting_ascot_continuation_reduces_to_matched_single_trade_engine() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("i", "e")]);
    let cfg = netting_config(&times, &f);
    let strike = AscotStrikeConvention::DirtyStrikeSchedule(vec![1000.0, 1000.0, 0.0]);
    let trade = ConvertibleNettingSetTradeSpec {
        payoff: ConvertibleExposurePayoff::Ascot {
            strike_convention: strike.clone(),
            recall_penalty_bps: 0.0,
        },
        ..cb_trade("ascot", 100.0, &p, &s)
    };
    let net = evaluate_convertible_netting_set_xva(&[trade], &cfg).unwrap();
    let single = evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        &hybrid_spec(&p),
        &p,
        &s,
        &HybridSurfaceAscotXvaConfig {
            xva: AscotXvaConfig {
                counterparty_base_hazard: 0.2,
                own_base_hazard: 0.1,
                repo_funding_spread_bps: 300.0,
                ..Default::default()
            },
            strike_convention: strike,
            training_paths: 32,
            evaluation_paths: 32,
            seed: 71,
            domain_policy: HybridAscotDomainPolicy::Clamp,
        },
    )
    .unwrap();
    assert!(net.expected_exposure[0] > 99.0); // current intrinsic is zero, continuation is not
    for (a, b) in net
        .expected_exposure
        .iter()
        .zip(&single.expected_exposure_profile)
    {
        close(*a, *b, 1e-8);
    }
    close(net.cva, single.cva, 1e-8);
    close(net.fva, single.fva, 1e-8);
}

#[test]
fn w6_missing_supported_horizon_falls_back_but_never_changes_legal_dynamics() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.0, false);
    let times = [0.0, 0.5 / 365.0, *p.times().last().unwrap()];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.evaluation_paths = 2;
    let t = cb_trade("t", 100.0, &p, &s);
    assert!(evaluate_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).is_err());
    cfg.mark_mode = ConvertibleNettingMarkMode::SurfaceWithConditionalFallback;
    let result = evaluate_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    assert_eq!(result.conditional_amc_calls, 2);
    assert_eq!(result.surface_queries, 2);
    close(result.expected_exposure[1], 100.0, 1e-8);
    cfg.conditional_lsmc.enable_auto_downward_reset = true;
    assert!(matches!(
        evaluate_convertible_netting_set_xva(&[t], &cfg),
        Err(AscotXvaError::InvalidInput(_))
    ));
}

#[test]
fn w6_pfe_keeps_sampled_issuer_default_zero_mass_before_maturity() {
    use ql_portfolio::*;
    let (base, _) = hybrid_fixture(false, false);
    let mut market = base.market().clone();
    market
        .credit_curve
        .as_mut()
        .unwrap()
        .hazard_rates
        .fill(32.0);
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let lsmc = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(base.contract(), &market, &model, &lsmc).unwrap();
    let end = *p.times().last().unwrap();
    let surface = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config: lsmc,
            horizons: [0.0, end]
                .map(|t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(market.spot.ln(), market.spot.ln()), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                })
                .to_vec(),
        },
    )
    .unwrap();
    let times = [0.0, p.times()[p.times().len() / 2], end];
    let factors = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.evaluation_paths = 512;
    cfg.mark_mode = ConvertibleNettingMarkMode::SurfaceWithConditionalFallback;
    let trade = cb_trade("t", 100.0, &p, &surface);
    let report = evaluate_convertible_netting_set_xva(&[trade], &cfg).unwrap();
    assert!(report.expected_exposure[1] > 0.0);
    assert_eq!(report.pfe_95[1], 0.0);
    assert!(
        report.conditional_amc_calls > 0
            && report.conditional_amc_calls < cfg.evaluation_paths / 20
    );
    assert_eq!(report.surface_queries, cfg.evaluation_paths);
}

fn w7_risk_config() -> ql_portfolio::NettingXvaRiskConfig {
    use ql_portfolio::*;
    NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::CounterpartyBaseHazard,
            NettingXvaRiskFactor::OwnHazardRate,
            NettingXvaRiskFactor::BorrowFundingSpread,
            NettingXvaRiskFactor::LendFundingSpread,
            NettingXvaRiskFactor::ImFundingSpread,
        ],
        scope: NettingXvaRiskScope::ConditionalUnitClaims,
        include_trade_marginals: true,
        include_removals: true,
    }
}

fn w7_cash_fixture(
    rate: f64,
    face: f64,
    coupon: bool,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    let (base, _) = netting_fixture(face, 0.0, false);
    let mut spec = base.contract().spec.spec.clone();
    if coupon {
        spec.coupons.push(ccb::CouponPeriod {
            start_date: spec.issue_date,
            end_date: spec.issue_date.add_days(30),
            payment_date: spec.issue_date.add_days(30),
            ex_coupon_days: 0,
            fixing_date: None,
            kind: ccb::CouponKind::Fixed { rate: 0.12 },
            day_count: ccb::DayCountConvention::Act365Fixed,
        });
    }
    let c = ccb::resolve_contract(
        spec.validate().unwrap(),
        &base.contract().calendar,
        base.contract().valuation_date,
        None,
    )
    .unwrap();
    let mut market = base.market().clone();
    for (t, d) in market
        .discount_curve
        .times
        .iter()
        .zip(&mut market.discount_curve.discounts)
    {
        *d = (-rate * t).exp();
    }
    let cfg = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &market, base.model(), &cfg).unwrap();
    let horizons = p
        .times()
        .iter()
        .map(|&t| ccb::HybridCbHorizonRequest {
            horizon_time: t,
            bounds: [
                (market.spot.ln() + rate * t, market.spot.ln() + rate * t),
                (0.0, 0.0),
                (0.0, 0.0),
            ],
            degrees: [0; 3],
        })
        .collect();
    let s = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            horizons,
            config: cfg,
        },
    )
    .unwrap();
    (p, s)
}

#[test]
fn w7_forward_mpor_credit_and_funding_have_distinct_discount_integrals() {
    use ql_portfolio::*;
    for rate in [-0.1, 0.0, 0.1] {
        for coupon in [false, true] {
            let (p, s) = w7_cash_fixture(rate, 250.0, coupon);
            let end = *p.times().last().unwrap();
            let times = [0.0, end];
            let f = netting_factors(&[("i", "e")]);
            let mut cfg = netting_config(&times, &f);
            cfg.csa.margin_period_of_risk_steps = 1;
            cfg.exposure_horizon_count = 1;
            cfg.csa.opening_vm_received = 5.0;
            cfg.csa.initial_margin_received = 3.0;
            cfg.csa.initial_margin_posted = 2.0;
            let trade = cb_trade("cash", 100.0, &p, &s);
            let a = |r: f64| {
                if r == 0.0 {
                    end
                } else {
                    -(-r * end).exp_m1() / r
                }
            };
            let coupon_pv = if coupon {
                100.0 * 0.12 * 30.0 / 365.0 * (-rate * 30.0 / 365.0).exp()
            } else {
                0.0
            };
            let pv = 100.0 * (-rate * end).exp() + coupon_pv;
            let report = prepare_convertible_netting_set_xva(std::slice::from_ref(&trade), &cfg)
                .unwrap()
                .evaluate_risk(cfg.mark_mode, &w7_risk_config())
                .unwrap();
            close(report.clean_value, pv, 2e-9);
            close(
                report.base.cva,
                (pv - 5.0 - 3.0 * (-rate * end).exp()) * 0.2 * 0.6 * a(0.3),
                2e-10,
            );
            close(report.base.fca, (pv - 5.0) * 0.03 * a(rate + 0.3), 2e-10);
            close(
                report.base.im_funding_cost,
                2.0 * 0.02 * a(rate + 0.3),
                1e-13,
            );
            assert!(report.allocations[0].euler.is_none());
            let short = ConvertibleNettingSetTradeSpec {
                signed_face_notional: -100.0,
                ..trade
            };
            cfg.csa.opening_vm_received = -5.0;
            let r = evaluate_convertible_netting_set_xva(&[short], &cfg).unwrap();
            close(
                r.dva,
                (pv - 5.0 - 2.0 * (-rate * end).exp()) * 0.1 * 0.6 * a(0.3),
                2e-10,
            );
        }
    }
}

#[test]
fn w7_exact_signed_face_marginals_conserve_every_homogeneous_component_near_kinks() {
    use ql_portfolio::*;
    for face in [100.0, 250.0] {
        let (p, s) = netting_fixture(face, 0.0, false);
        let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
        let f = netting_factors(&[("i", "e")]);
        let mut cfg = netting_config(&times, &f);
        cfg.csa.vm_enabled = true;
        cfg.csa.coverage_receive = 0.3;
        cfg.csa.coverage_post = 0.6;
        for reusable in [true, false] {
            cfg.csa.received_vm_reusable = reusable;
            for faces in [
                [100.0, -99.995],
                [100.0, -100.0],
                [-100.0, 99.995],
                [1e8, -99_995_000.0],
            ] {
                let trades: Vec<_> = faces
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| cb_trade(if i == 0 { "long" } else { "short" }, n, &p, &s))
                    .collect();
                let prepared = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
                let cached = prepared.prepare_unit_claims(cfg.mark_mode).unwrap();
                let r = cached.evaluate_risk(&w7_risk_config()).unwrap();
                for component in 0..6 {
                    let base = r.base.components().components()[component];
                    let total: f64 = r
                        .allocations
                        .iter()
                        .map(|a| a.euler.unwrap().components()[component])
                        .sum();
                    let gross: f64 = r
                        .allocations
                        .iter()
                        .map(|a| a.euler.unwrap().components()[component].abs())
                        .sum();
                    close(total, base, 128.0 * f64::EPSILON * gross.max(1.0));
                }
                if faces[0] + faces[1] > 0.0 {
                    assert!(r.allocations[1].euler.unwrap().cva < 0.0);
                    close(
                        r.allocations[0].marginal_per_face.cva,
                        r.base.cva / (faces[0] + faces[1]),
                        1e-10,
                    );
                } else if faces[0] + faces[1] == 0.0 {
                    assert_eq!(r.base.components(), NettingXvaComponents::default());
                    assert_eq!(r.allocations[0].status, NettingXvaDerivativeStatus::AtKink);
                }
                for (i, a) in r.allocations.iter().enumerate() {
                    let mut removed = faces;
                    removed[i] = 0.0;
                    let without = cached.evaluate_components_with_notionals(&removed).unwrap();
                    for ((x, y), z) in r
                        .base
                        .components()
                        .components()
                        .into_iter()
                        .zip(without.components())
                        .zip(a.removal.unwrap().components())
                    {
                        close(x - y, z, 1e-8);
                    }
                }
                assert_eq!(r.work.bumped_full_evaluations, 0);
            }
        }
    }
}

#[test]
fn w7_ledger_risk_matches_full_netting_bump_ladders_and_nonhomogeneous_replays() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(250.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let mut factors = netting_factors(&[("i", "e")]);
    factors.counterparty_log_volatility = 0.2;
    let mut cfg = netting_config(&times, &factors);
    cfg.csa.vm_enabled = true;
    cfg.csa.coverage_receive = 0.6;
    cfg.csa.coverage_post = 0.4;
    cfg.csa.threshold_receive = 10.0;
    cfg.csa.threshold_post = 7.0;
    cfg.csa.mta_receive = 2.0;
    cfg.csa.mta_post = 3.0;
    cfg.csa.opening_vm_received = 4.0;
    cfg.csa.initial_margin_received = 2.0;
    cfg.csa.initial_margin_posted = 5.0;
    let trades: Vec<_> = [100.0, -60.0]
        .into_iter()
        .enumerate()
        .map(|(i, n)| cb_trade(if i == 0 { "a" } else { "b" }, n, &p, &s))
        .collect();
    let prepared = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
    let cached = prepared.prepare_unit_claims(cfg.mark_mode).unwrap();
    let r = cached.evaluate_risk(&w7_risk_config()).unwrap();
    assert!(r.euler_residual.is_none());
    assert!(r.allocations.iter().all(|a| a.euler.is_none()));
    assert!(
        r.allocations
            .iter()
            .all(|a| a.status == NettingXvaDerivativeStatus::BranchLocalMta)
    );
    for (i, a) in r.allocations.iter().enumerate() {
        for h in [1e-3, 5e-4, 2e-3] {
            let mut up = [100.0, -60.0];
            let mut down = up;
            up[i] += h;
            down[i] -= h;
            let u = cached.evaluate_components_with_notionals(&up).unwrap();
            let d = cached.evaluate_components_with_notionals(&down).unwrap();
            for ((u, d), expected) in u
                .components()
                .into_iter()
                .zip(d.components())
                .zip(a.marginal_per_face.components())
            {
                close((u - d) / (2.0 * h), expected, 2e-9);
            }
        }
    }
    for (lane, sensitivity) in r.sensitivities.iter().enumerate() {
        assert!(sensitivity.standard_error.is_some());
        for h in [1e-5, 5e-6, 2e-5] {
            let bump = |sign: f64| {
                let mut f = factors.clone();
                let mut c = cfg.clone();
                match lane {
                    0 => f.counterparty_base_hazard += sign * h,
                    1 => f.own_hazard_rate += sign * h,
                    2 => c.funding_borrow_spread += sign * h,
                    3 => c.funding_lend_spread += sign * h,
                    _ => c.im_funding_spread += sign * h,
                }
                c.factors = &f;
                evaluate_convertible_netting_set_xva(&trades, &c)
                    .unwrap()
                    .components()
            };
            let u = bump(1.0);
            let d = bump(-1.0);
            for ((u, d), expected) in u
                .components()
                .into_iter()
                .zip(d.components())
                .zip(sensitivity.derivative.unwrap().components())
            {
                close((u - d) / (2.0 * h), expected, 2e-8);
            }
        }
    }
    let mut risk = w7_risk_config();
    risk.factors.push(NettingXvaRiskFactor::LogSpot {
        equity_id: "e".into(),
    });
    let unavailable = cached.evaluate_risk(&risk).unwrap();
    assert_eq!(
        unavailable.sensitivities.last().unwrap().status,
        NettingXvaDerivativeStatus::Unavailable
    );
    assert!(
        unavailable
            .sensitivities
            .last()
            .unwrap()
            .derivative
            .is_none()
    );
    risk.scope = NettingXvaRiskScope::RecalibratedModel;
    assert!(
        cached
            .evaluate_risk(&risk)
            .unwrap()
            .sensitivities
            .iter()
            .all(|s| s.derivative.is_none())
    );
}

#[test]
fn w7_zero_hazard_one_sided_risk_and_finite_derived_report_guards() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let mut f = netting_factors(&[("i", "e")]);
    f.counterparty_base_hazard = 0.0;
    f.own_hazard_rate = 0.0;
    let mut cfg = netting_config(&times, &f);
    let t = cb_trade("a", 100.0, &p, &s);
    let r = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg)
        .unwrap()
        .evaluate_risk(cfg.mark_mode, &w7_risk_config())
        .unwrap();
    assert_eq!(r.base.cva, 0.0);
    assert_eq!(
        r.sensitivities[0].status,
        NettingXvaDerivativeStatus::OneSided
    );
    close(
        r.sensitivities[0].derivative.unwrap().cva,
        100.0 * 0.6 * times.last().unwrap(),
        1e-10,
    );
    assert!(r.sensitivities[1].derivative.unwrap().fca < 0.0); // survival affects funding even at zero own hazard
    cfg.csa.initial_margin_posted = 100.0;
    cfg.funding_borrow_spread = 4e306;
    cfg.im_funding_spread = 4e306;
    assert!(matches!(
        evaluate_convertible_netting_set_xva(&[t], &cfg),
        Err(AscotXvaError::Numerical(_))
    ));
    let mut bad = r.base.clone();
    bad.fca = 1e308;
    bad.im_funding_cost = 1e308;
    bad.fva = f64::INFINITY;
    assert!(bad.validate().is_err());
    let mut bad = r.clone();
    bad.all_in_value = f64::INFINITY;
    assert!(bad.validate().is_err());
}

#[test]
fn w7_antithetic_cluster_error_and_exact_mta_boundary_are_explicit() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.8, false);
    let end = *p.times().last().unwrap();
    let times = [0.0, end];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.evaluation_paths = 128;
    cfg.exposure_horizon_count = 1;
    cfg.csa.margin_period_of_risk_steps = 1;
    let trade = cb_trade("cash", 100.0, &p, &s);
    let r = prepare_convertible_netting_set_xva(&[trade], &cfg)
        .unwrap()
        .evaluate_risk(cfg.mark_mode, &w7_risk_config())
        .unwrap();
    let a = -(-0.3 * end).exp_m1() / 0.3;
    let da = ((1.0 + 0.3 * end) * (-0.3 * end).exp() - 1.0) / 0.09;
    let coefficient = 0.6 * (a + 0.2 * da);
    let derivative = r.sensitivities[0].derivative.unwrap().cva;
    // With p(default)<1/2 an antithetic pair has either no default (100 cash)
    // or exactly one default (70 average cash). Infer the observed pair fraction.
    let fraction = (100.0 - derivative / coefficient) / 30.0;
    assert!(fraction > 0.0 && fraction < 1.0);
    let expected_se = 30.0 * coefficient * (fraction * (1.0 - fraction) / 63.0).sqrt();
    close(
        r.sensitivities[0].standard_error.unwrap().cva,
        expected_se,
        2e-12,
    );
    let (p, s) = netting_fixture(100.0, 0.0, false);
    let times = [0.0, *p.times().last().unwrap()];
    let mut cfg = netting_config(&times, &f);
    cfg.csa.vm_enabled = true;
    cfg.csa.coverage_receive = 0.5;
    cfg.csa.mta_receive = 50.0;
    let trade = cb_trade("mta", 100.0, &p, &s);
    let prepared = prepare_convertible_netting_set_xva(&[trade], &cfg).unwrap();
    let r = prepared
        .evaluate_risk(cfg.mark_mode, &w7_risk_config())
        .unwrap();
    assert_eq!(r.allocations[0].status, NettingXvaDerivativeStatus::AtKink);
    assert!(r.allocations[0].euler.is_none());
    let mut risk = w7_risk_config();
    risk.include_trade_marginals = false;
    risk.include_removals = false;
    let no_allocations = prepared.evaluate_risk(cfg.mark_mode, &risk).unwrap();
    assert!(no_allocations.allocations.is_empty());
    assert!(no_allocations.base.trade_cva_contributions.is_empty());
    assert_eq!(no_allocations.work.ledger_sweeps, 1);
}

fn w8_margin_fixture(
    face: f64,
    hazard: f64,
    rate: f64,
    equity_term: bool,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    w9_named_margin_fixture(face, hazard, rate, equity_term, &format!("w8-{face}"))
}

fn w9_named_margin_fixture(
    face: f64,
    hazard: f64,
    rate: f64,
    equity_term: bool,
    id: &str,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    let (base, _) = netting_fixture_named(face, hazard, false, id);
    let mut market = base.market().clone();
    market.discount_curve.discounts.fill((-rate).exp());
    market.credit_recovery = Some(0.0);
    let model = ccb::HwHazardCbModel {
        rate_mean_reversion: 0.0,
        hazard_mean_reversion: 0.0,
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let config = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        basis_degree: 2,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(base.contract(), &market, &model, &config).unwrap();
    let times = [
        0.0,
        p.times()[p.times().len() / 2],
        *p.times().last().unwrap(),
    ];
    let mut surface = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config,
            horizons: times
                .iter()
                .map(|&t| {
                    let x = market.spot.ln() + (rate + hazard) * t;
                    ccb::HybridCbHorizonRequest {
                        horizon_time: t,
                        bounds: [(x, x), (0.0, 0.0), (0.0, 0.0)],
                        degrees: [0; 3],
                    }
                })
                .collect(),
        },
    )
    .unwrap();
    for t in times.into_iter().take(2) {
        let tau = times[2] - t;
        let key = surface
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == t)
            .unwrap()
            .value
            .event_state_key()
            .clone();
        let bounds = [
            (market.spot.ln() - 1.0, market.spot.ln() + 1.0),
            (-0.1, 0.1),
            (-0.6, 0.6),
        ];
        let floor = |_: f64, z: f64, y: f64| face * (-(rate + z + hazard * y.exp()) * tau).exp();
        let value =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key.clone(), bounds, [4, 8, 8], |x, z, y| {
                floor(x, z, y)
                    + if equity_term {
                        face * 0.02
                            * (1.0 + (x - market.spot.ln()).powi(2) + 0.2 * (x - market.spot.ln()))
                    } else {
                        0.0
                    }
            })
            .unwrap();
        let floor =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key, bounds, [0, 8, 8], floor).unwrap();
        surface = surface.with_local_risk_patch(&p, value, floor).unwrap();
    }
    (p, surface)
}

fn w8_margin_config<'a>(
    model: &'a ccb::CheckedSensitivityImModel,
    mapping: &'a [ql_portfolio::ConvertibleImFactor],
    calls: &'a [f64],
    release: f64,
) -> ql_portfolio::ConvertibleMarginCapitalConfig<'a> {
    use ql_portfolio::*;
    let posted = ConvertibleImAccountTerms {
        opening_balance: 0.0,
        multiplier: 1.0,
        threshold: 0.0,
        addon: 0.0,
        minimum_transfer: 0.0,
        call_times: calls,
        release_time: release,
    };
    let mut received = posted.clone();
    received.multiplier = 0.6;
    ConvertibleMarginCapitalConfig {
        im_model: model,
        factor_mapping: mapping,
        posted,
        received,
        funding_convention: ConvertibleImFundingConvention::AccruingOisAccount,
        im_funding_spread: 0.02,
        capital: ConvertibleCapitalRule::ExposureProxy {
            exposure_multiplier: 0.08,
            posted_im_multiplier: 0.1,
            floor: 0.0,
        },
        capital_cost_rate: 0.12,
        ascot_risk_patches: &[],
    }
}
fn w8_im_model(concentration: Option<f64>) -> ccb::CheckedSensitivityImModel {
    ccb::CheckedSensitivityImModel::new(
        [("equity", 0.1), ("rate", 0.01), ("hazard", 0.2)]
            .into_iter()
            .map(|(id, risk_weight)| ccb::SensitivityImFactor {
                id: id.into(),
                risk_weight,
                concentration_threshold: concentration,
            })
            .collect(),
        &[
            vec![1.0, 0.1, -0.2],
            vec![0.1, 1.0, 0.3],
            vec![-0.2, 0.3, 1.0],
        ],
    )
    .unwrap()
}

#[test]
fn w8_root_immediate_settlement_is_clean_cash_not_live_exposure() {
    use ql_portfolio::*;
    let (original, _) = hybrid_fixture(false, true);
    for face in [100.0, 250.0] {
        let mut spec = original.contract().spec.spec.clone();
        spec.face_per_unit = face;
        spec.conversion.initial_ratio = face / spec.conversion.initial_price;
        let c = ccb::resolve_contract(
            spec.validate().unwrap(),
            &original.contract().calendar,
            original.contract().valuation_date,
            None,
        )
        .unwrap();
        let model = ccb::HwHazardCbModel {
            rate_volatility: 0.0,
            hazard_log_volatility: 0.0,
            ..Default::default()
        };
        let lsmc = ccb::LsmcConfig {
            num_paths: 128,
            steps_per_year: 12,
            basis_degree: 0,
            antithetic_control_variate: true,
            ..Default::default()
        };
        let p = ccb::prepare_hybrid_cb_model(&c, original.market(), &model, &lsmc).unwrap();
        let horizons = p
            .times()
            .iter()
            .map(|&t| ccb::HybridCbHorizonRequest {
                horizon_time: t,
                bounds: [
                    (
                        p.market().spot.ln() - 0.4 * t,
                        p.market().spot.ln() - 0.4 * t,
                    ),
                    (0.0, 0.0),
                    (0.0, 0.0),
                ],
                degrees: [0; 3],
            })
            .collect();
        let s = ccb::fit_hybrid_cb_chebyshev_surface(
            &p,
            &ccb::HybridCbSurfaceRequest {
                horizons,
                config: lsmc,
            },
        )
        .unwrap();
        let factors = netting_factors(&[("i", "e")]);
        let mut cfg = netting_config(p.times(), &factors);
        cfg.conditional_lsmc = lsmc;
        for ascot in [false, true] {
            for sign in [-1.0, 1.0] {
                let trade = ConvertibleNettingSetTradeSpec {
                    payoff: if ascot {
                        ConvertibleExposurePayoff::Ascot {
                            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(
                                vec![0.5 * face; p.times().len()],
                            ),
                            recall_penalty_bps: 0.0,
                        }
                    } else {
                        ConvertibleExposurePayoff::CbLinkedClaim
                    },
                    ..cb_trade("root", sign * 100.0, &p, &s)
                };
                let r = prepare_convertible_netting_set_xva(&[trade], &cfg)
                    .unwrap()
                    .evaluate_risk(cfg.mark_mode, &w7_risk_config())
                    .unwrap();
                close(
                    r.clean_value,
                    sign * if ascot { 150.0 } else { 200.0 },
                    1e-9,
                );
                close(r.all_in_value, r.clean_value, 1e-12);
                assert_eq!(r.base.components(), NettingXvaComponents::default());
                assert!(r.base.expected_exposure.iter().all(|x| *x == 0.0));
            }
        }
    }
}

#[test]
fn w8_report_rejects_finite_identity_and_optional_channel_corruption() {
    use ql_portfolio::*;
    let (p, s) = netting_fixture(100.0, 0.0, false);
    let times = [0.0, *p.times().last().unwrap()];
    let f = netting_factors(&[("i", "e")]);
    let cfg = netting_config(&times, &f);
    let t = cb_trade("t", 100.0, &p, &s);
    let report = prepare_convertible_netting_set_xva(&[t], &cfg)
        .unwrap()
        .evaluate_risk(cfg.mark_mode, &w7_risk_config())
        .unwrap();
    for bad in 0..8 {
        let mut r = report.clone();
        match bad {
            0 => r.sensitivities[0].derivative.as_mut().unwrap().fva += 1.0,
            1 => r.allocations[0].euler.as_mut().unwrap().cva += 1.0,
            2 => r.allocations[0].marginal_per_face.fva += 1.0,
            3 => r.allocations[0].removal.as_mut().unwrap().fva += 1.0,
            4 => r.euler_residual.as_mut().unwrap().cva += 1.0,
            5 => r.base.trade_cva_contributions[0].marginal_cva_per_face += 1.0,
            6 => r.allocations[0].euler = None,
            _ => r.sensitivities[0].status = NettingXvaDerivativeStatus::Unavailable,
        }
        assert!(r.validate().is_err(), "corruption {bad}");
    }
    let mut r = report;
    // Standard errors are unsigned norms: they do not satisfy signed cost identities.
    r.sensitivities[0].standard_error = Some(NettingXvaComponents {
        cva: 1.0,
        dva: 2.0,
        fca: 3.0,
        fba: 4.0,
        im_funding_cost: 5.0,
        fva: 100.0,
    });
    r.validate().unwrap();
}

#[test]
fn netted_face_cash_and_margin_match_the_surviving_claim() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(250., 0.08, 0.02, true);
    let big = 2.0_f64.powi(60);
    let mixed = [
        cb_trade("a", big, &p, &s),
        cb_trade("b", 64., &p, &s),
        cb_trade("c", 100., &p, &s),
        cb_trade("d", -1., &p, &s),
    ];
    assert_eq!(
        ConvertibleNettingSetTradeSpec::face_totals(&mixed).unwrap(),
        (big.next_up(), big.next_up())
    );
    let times = [
        0.,
        p.times()[p.times().len() / 2],
        *p.times().last().unwrap(),
    ];
    let factors = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.csa.vm_enabled = true;
    cfg.csa.coverage_receive = 0.3;
    cfg.csa.coverage_post = 0.4;
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    let risk = NettingXvaRiskConfig {
        include_trade_marginals: true,
        include_removals: true,
        ..frozen_risk(vec![NettingXvaRiskFactor::LogSpot {
            equity_id: "e".into(),
        }])
    };
    let compare = |a: ConvertibleMarginRiskValues, b: ConvertibleMarginRiskValues| {
        for (u, v) in a.components().into_iter().zip(b.components()) {
            close(u, v, 2e-13 * v.abs().max(1.));
        }
    };
    for (faces, expected) in [
        (&[1e18, -1e18_f64.next_down()][..], 128.),
        (&[1e20, 100., -1e20], 100.),
        (&[-100., 1e20, -1e20], -100.),
        (&[1e80, 1e50, 100., -1e80, -1e50], 100.),
    ] {
        let pieces: Vec<_> = ["a", "b", "c", "d", "f"]
            .iter()
            .zip(faces)
            .map(|(id, &face)| cb_trade(id, face, &p, &s))
            .collect();
        let single = [cb_trade("residual", expected, &p, &s)];
        let whole = prepare_convertible_netting_set_xva(&single, &cfg).unwrap();
        let split = prepare_convertible_netting_set_xva(&pieces, &cfg).unwrap();
        let reference = whole.evaluate_risk(cfg.mark_mode, &risk).unwrap();
        let direct = split.evaluate_risk(cfg.mark_mode, &risk).unwrap();
        direct.validate().unwrap();
        assert_eq!(direct.base.net_face_notional, expected);
        assert_eq!(
            direct.base.gross_face_notional,
            faces.iter().map(|f| f.abs()).sum::<f64>()
        );
        close(direct.clean_value, reference.clean_value, 2e-12);
        close(direct.base.cva, reference.base.cva, 2e-13);
        close(direct.base.dva, reference.base.dva, 2e-13);
        for (u, v) in direct
            .base
            .expected_exposure
            .iter()
            .zip(&reference.base.expected_exposure)
        {
            close(*u, *v, 2e-12);
        }
        let full = whole.prepare_margin_cache(&margin, &risk).unwrap();
        let expected = full.report();
        let cache = split.prepare_margin_cache(&margin, &risk).unwrap();
        let actual = cache.report();
        actual.validate().unwrap();
        compare(actual.values(), expected.values());
        compare(
            actual.sensitivities[0].derivative.unwrap(),
            expected.sensitivities[0].derivative.unwrap(),
        );
        let (candidate, existing) = pieces.split_last().unwrap();
        let book = prepare_convertible_netting_set_xva(existing, &cfg).unwrap();
        for r in [&risk, &frozen_risk(vec![])] {
            let before = book.prepare_margin_cache(&margin, r).unwrap();
            let quote = book.evaluate_incremental_trade(&before, candidate).unwrap();
            compare(quote.augmented, expected.values());
            assert_eq!(quote.work.incumbent_queries, 0);
            assert_eq!(quote.work.new_outer_paths, 0);
        }
    }
}

#[test]
fn w8_dynamic_margin_full_incremental_replay_notional_and_spread_oracles() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.08, 0.02, true);
    let times = [
        0.0,
        p.times()[p.times().len() / 2],
        *p.times().last().unwrap(),
    ];
    let factors = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.csa.vm_enabled = true;
    cfg.csa.coverage_receive = 0.3;
    cfg.csa.coverage_post = 0.4;
    let model = w8_im_model(None);
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
    ];
    let margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    let risk = NettingXvaRiskConfig {
        include_trade_marginals: true,
        include_removals: true,
        ..frozen_risk(vec![
            NettingXvaRiskFactor::ImFundingSpread,
            NettingXvaRiskFactor::CapitalCostRate,
            NettingXvaRiskFactor::LogSpot {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::IssuerParallelHazard {
                issuer_id: "i".into(),
            },
        ])
    };
    let trade = cb_trade("base", 100.0, &p, &s);
    let prepared = prepare_convertible_netting_set_xva(std::slice::from_ref(&trade), &cfg).unwrap();
    let cache = prepared.prepare_margin_cache(&margin, &risk).unwrap();
    let r = cache.report();
    r.validate().unwrap();
    let values = prepared
        .prepare_margin_cache(
            &margin,
            &NettingXvaRiskConfig {
                factors: vec![],
                include_trade_marginals: false,
                include_removals: false,
                ..risk.clone()
            },
        )
        .unwrap();
    assert_eq!(values.report().values(), r.values());
    assert_eq!(values.report().standard_error, r.standard_error);
    for (value_only, with_risk) in [
        (&values.report().expected_posted_im, &r.expected_posted_im),
        (
            &values.report().expected_received_im,
            &r.expected_received_im,
        ),
        (&values.report().expected_capital, &r.expected_capital),
        (
            &values.report().xva_risk.base.expected_exposure,
            &r.xva_risk.base.expected_exposure,
        ),
        (
            &values.report().xva_risk.base.expected_negative_exposure,
            &r.xva_risk.base.expected_negative_exposure,
        ),
        (
            &values.report().xva_risk.base.pfe_95,
            &r.xva_risk.base.pfe_95,
        ),
    ] {
        assert_eq!(value_only, with_risk);
    }
    assert!(r.mva > 0.0 && r.kva > 0.0 && r.expected_posted_im[0] > 0.0);
    assert!(r.work.value_gradient_hessian_queries > 0);
    close(
        r.sensitivities[0].derivative.unwrap().xva.im_funding_cost,
        r.mva / margin.im_funding_spread,
        1e-11,
    );
    close(
        r.sensitivities[1].derivative.unwrap().kva,
        r.kva / margin.capital_cost_rate,
        1e-11,
    );
    assert!(
        r.sensitivities[2]
            .derivative
            .unwrap()
            .xva
            .im_funding_cost
            .abs()
            > 1e-8
    );
    assert!(
        r.sensitivities[3]
            .standard_error
            .unwrap()
            .iter()
            .all(|x| x.is_finite())
    );
    for face in [-100.0, -99.999, 23.0] {
        let mut candidate = trade.clone();
        candidate.trade_id = "aaa-candidate";
        candidate.signed_face_notional = face;
        let q = prepared
            .evaluate_incremental_trade(&cache, &candidate)
            .unwrap();
        let value_only = prepared
            .evaluate_incremental_trade(&values, &candidate)
            .unwrap();
        assert_eq!(value_only.augmented, q.augmented);
        assert_eq!(value_only.incremental, q.incremental);
        assert_eq!(value_only.standard_error, q.standard_error);
        assert_eq!(
            value_only.expected_posted_im_change,
            q.expected_posted_im_change
        );
        assert_eq!(
            value_only.expected_received_im_change,
            q.expected_received_im_change
        );
        assert_eq!(
            value_only.expected_capital_change,
            q.expected_capital_change
        );
        assert_eq!(
            value_only.expected_exposure_change,
            q.expected_exposure_change
        );
        assert_eq!(
            value_only.expected_negative_exposure_change,
            q.expected_negative_exposure_change
        );
        let full = evaluate_convertible_netting_set_xva_with_mva_kva(
            &[trade.clone(), candidate],
            &cfg,
            &margin,
            &NettingXvaRiskConfig {
                include_removals: false,
                include_trade_marginals: false,
                ..risk.clone()
            },
        )
        .unwrap();
        for (a, b) in q
            .augmented
            .components()
            .into_iter()
            .zip(full.values().components())
        {
            close(a, b, 2e-10);
        }
        for (delta, (base, aug)) in q
            .expected_posted_im_change
            .iter()
            .zip(r.expected_posted_im.iter().zip(&full.expected_posted_im))
        {
            close(base + delta, *aug, 1e-12);
        }
        assert_eq!(q.work.incumbent_queries, 0);
        assert_eq!(q.work.new_outer_paths, 0);
        assert_eq!(q.work.bumped_full_evaluations, 0);
        assert_eq!(q.work.ledger_sweeps, 1);
        if face == -100.0 {
            close(q.augmented.total_cost(), 0.0, 1e-12);
            close(q.incremental.total_cost(), -r.total_cost, 1e-12);
        }
    }
    for h in [0.001, 0.0005, 0.002] {
        let quote = |face| {
            let mut t = trade.clone();
            t.signed_face_notional = face;
            prepared
                .evaluate_incremental_trade(&cache, &t)
                .unwrap()
                .augmented
        };
        for ((up, dn), d) in quote(h)
            .components()
            .into_iter()
            .zip(quote(-h).components())
            .zip(r.allocations[0].marginal_per_face.components())
        {
            close((up - dn) / (2.0 * h), d, 3e-8);
        }
    }
    let before = cache.report().clone();
    let mut invalid = trade.clone();
    invalid.issuer_id = "new-issuer";
    assert!(
        prepared
            .evaluate_incremental_trade(&cache, &invalid)
            .is_err()
    );
    let other = prepare_convertible_netting_set_xva(std::slice::from_ref(&trade), &cfg).unwrap();
    assert!(other.evaluate_incremental_trade(&cache, &trade).is_err());
    assert!(other.evaluate_incremental_trade(&values, &trade).is_err());
    assert_eq!(*before, **cache.report());
}

#[test]
fn w8_margin_annuity_carry_tail_and_nonhomogeneous_mta_replay() {
    use ql_portfolio::*;
    for rate in [-0.04, 0.0, 0.05] {
        let (p, s) = w8_margin_fixture(100.0, 0.0, rate, false);
        let maturity = *p.times().last().unwrap();
        let times = [
            0.0,
            p.times()[p.times().len() / 2],
            maturity,
            maturity + 0.1,
        ];
        let factors = netting_factors(&[("i", "e")]);
        let mut cfg = netting_config(&times, &factors);
        cfg.domain_policy = HybridAscotDomainPolicy::Reject;
        cfg.csa.initial_margin_posted = 999.0; // dynamic mode replaces, never adds this legacy buffer
        let model = w8_im_model(None);
        let mapping = [
            ConvertibleImFactor::EquityLogSpot("e".into()),
            ConvertibleImFactor::DomesticRateState,
            ConvertibleImFactor::IssuerLogHazard("i".into()),
        ];
        let mut margin = w8_margin_config(&model, &mapping, &times[..3], times[3]);
        margin.posted.multiplier = 0.0;
        margin.posted.addon = 7.0;
        margin.received.multiplier = 0.0;
        margin.received.addon = 2.0;
        let profile = [11.0; 4];
        margin.capital = ConvertibleCapitalRule::Profile(&profile);
        margin.funding_convention = ConvertibleImFundingConvention::LeftFrozenNominal;
        let risk = conditional_risk(
            vec![
                NettingXvaRiskFactor::OwnHazardRate,
                NettingXvaRiskFactor::CounterpartyBaseHazard,
            ],
            true,
            false,
        );
        let t = cb_trade("t", 100.0, &p, &s);
        let prepared = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
        let cache = prepared.prepare_margin_cache(&margin, &risk).unwrap();
        let r = cache.report();
        let a = rate + 0.3;
        let end = times[3];
        let annuity = if a == 0.0 {
            end
        } else {
            -(-a * end).exp_m1() / a
        };
        close(r.mva, 0.02 * 7.0 * annuity, 1e-11);
        close(r.kva, 0.12 * 11.0 * annuity, 1e-11);
        assert!(r.allocations[0].euler.is_none());
        assert!(r.expected_posted_im[2] > 0.0);
        assert_eq!(r.expected_posted_im[3], 0.0);
        let da = ((1.0 + a * end) * (-a * end).exp() - 1.0) / (a * a);
        for d in &r.sensitivities {
            close(
                d.derivative.unwrap().xva.im_funding_cost,
                0.02 * 7.0 * da,
                1e-10,
            );
            close(d.derivative.unwrap().kva, 0.12 * 11.0 * da, 1e-10);
        }
        // No calls: OIS account growth cancels risk-free discount inside every cell.
        margin.posted.call_times = &[];
        margin.posted.opening_balance = 7.0;
        margin.posted.addon = 0.0;
        margin.funding_convention = ConvertibleImFundingConvention::AccruingOisAccount;
        let carry = prepared.prepare_margin_cache(&margin, &risk).unwrap();
        close(
            carry.report().mva,
            0.02 * 7.0 * (-(-0.3 * end).exp_m1() / 0.3),
            1e-11,
        );
    }
    let (p, s) = w8_margin_fixture(100.0, 0.08, 0.02, true);
    let times = [
        0.0,
        p.times()[p.times().len() / 2],
        *p.times().last().unwrap(),
    ];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.csa.vm_enabled = true;
    cfg.csa.coverage_receive = 0.4;
    cfg.csa.mta_receive = 8.0;
    cfg.csa.opening_vm_received = 2.0;
    let model = w8_im_model(Some(0.01));
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
    ];
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    margin.posted.threshold = 0.1;
    margin.posted.minimum_transfer = 0.2;
    margin.posted.opening_balance = 0.3;
    let risk = conditional_risk(vec![], true, true);
    let t = cb_trade("t", 100.0, &p, &s);
    let prepared = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let cache = prepared.prepare_margin_cache(&margin, &risk).unwrap();
    assert!(cache.report().allocations[0].euler.is_none());
    for face in [-100.0, -37.0, 80.0] {
        let mut c = t.clone();
        c.trade_id = "candidate";
        c.signed_face_notional = face;
        let q = prepared.evaluate_incremental_trade(&cache, &c).unwrap();
        let full = evaluate_convertible_netting_set_xva_with_mva_kva(
            &[t.clone(), c],
            &cfg,
            &margin,
            &risk,
        )
        .unwrap();
        for (a, b) in q
            .augmented
            .components()
            .into_iter()
            .zip(full.values().components())
        {
            close(a, b, 2e-10);
        }
        for (delta, (base, aug)) in q.expected_received_im_change.iter().zip(
            cache
                .report()
                .expected_received_im
                .iter()
                .zip(&full.expected_received_im),
        ) {
            close(base + delta, *aug, 1e-12);
        }
    }
}

#[test]
fn w8_identified_root_cash_bond_risk_and_scalar_fd_margin_agree() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(250.0, 0.08, 0.02, false);
    let state = ccb::HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: p.market().spot.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let root = &s.slices()[0].value;
    let jet = root
        .eval_value_gradient_hessian(state, root.event_state_key())
        .unwrap();
    let tau = *p.times().last().unwrap();
    let v = 250.0 * (-0.10 * tau).exp();
    close(jet.value, v, 1e-9);
    close(jet.gradient[0], 0.0, 1e-10);
    close(jet.gradient[1], -tau * v, 1e-8);
    close(jet.gradient[2], -0.08 * tau * v, 1e-7);
    close(jet.hessian_upper[3], tau * tau * v, 1e-7);
    close(jet.hessian_upper[4], tau * tau * 0.08 * v, 1e-7);
    close(
        jet.hessian_upper[5],
        (tau * tau * 0.08 * 0.08 - tau * 0.08) * v,
        1e-6,
    );
    let times = [0.0, p.times()[p.times().len() / 2], tau];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let model = w8_im_model(None);
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
    ];
    let margin = w8_margin_config(&model, &mapping, &times[..2], tau);
    let t = cb_trade("t", 100.0, &p, &s);
    let risk = conditional_risk(vec![], true, false);
    let prepared = prepare_convertible_netting_set_xva(&[t], &cfg).unwrap();
    let analytic = prepared.prepare_margin_cache(&margin, &risk).unwrap();
    for h in [0.5, 1.0, 2.0] {
        let fd = prepared
            .prepare_margin_cache_with_state_fd(&margin, &risk, [h * 1e-4, h * 1e-5, h * 1e-4])
            .unwrap();
        for (a, b) in fd
            .report()
            .values()
            .components()
            .into_iter()
            .zip(analytic.report().values().components())
        {
            close(a, b, 2e-8);
        }
    }
    let (p2, s2) = w8_margin_fixture(100.0, 0.08, 0.02, false);
    let candidate = cb_trade("hedge", -100.0, &p2, &s2);
    let q = prepared
        .evaluate_incremental_trade(&analytic, &candidate)
        .unwrap();
    assert!(q.augmented.xva.im_funding_cost < 1e-12);
    assert!(q.augmented.total_cost().abs() < 1e-10);
}

#[test]
fn w8_forward_closeout_uses_future_stopped_issuer_score_once_per_issuer() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.08, 0.0, false);
    let end = *p.times().last().unwrap();
    let times = [0.0, end];
    let factors = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.csa.margin_period_of_risk_steps = 1;
    cfg.exposure_horizon_count = 1;
    cfg.evaluation_paths = 4096;
    let model = w8_im_model(None);
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
    ];
    let margin = w8_margin_config(&model, &mapping, &[], 0.0);
    let risk = frozen_risk(vec![NettingXvaRiskFactor::IssuerParallelHazard {
        issuer_id: "i".into(),
    }]);
    let trade = cb_trade("one", 100.0, &p, &s);
    let r = evaluate_convertible_netting_set_xva_with_mva_kva(
        std::slice::from_ref(&trade),
        &cfg,
        &margin,
        &risk,
    )
    .unwrap();
    let expected = 100.0 * (-0.08 * end).exp() * 0.2 * 0.6 * (-(-0.3 * end).exp_m1() / 0.3);
    let d = r.sensitivities[0].derivative.unwrap();
    let se = r.sensitivities[0].standard_error.unwrap();
    assert!((r.xva_risk.base.cva - expected).abs() < 5.0 * r.standard_error.unwrap()[0] + 1e-10);
    assert!((d.xva.cva + end * expected).abs() < 5.0 * se[0] + 1e-10);
    assert!(d.xva.cva < 0.0); // stopping the score at the default-cell start incorrectly gives zero
    let mut one = trade.clone();
    one.signed_face_notional = 50.0;
    let mut two = one.clone();
    two.trade_id = "two";
    let split =
        evaluate_convertible_netting_set_xva_with_mva_kva(&[one, two], &cfg, &margin, &risk)
            .unwrap();
    for (a, b) in split.sensitivities[0]
        .derivative
        .unwrap()
        .components()
        .into_iter()
        .zip(d.components())
    {
        close(a, b, 1e-11);
    }
    for (a, b) in split.sensitivities[0]
        .standard_error
        .unwrap()
        .into_iter()
        .zip(se)
    {
        close(a, b, 1e-11);
    }
}

#[test]
fn w8_live_ascot_requires_identified_actual_continuation_not_cb_intrinsic() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.0, 0.0, false);
    let times = [
        0.0,
        p.times()[p.times().len() / 2],
        *p.times().last().unwrap(),
    ];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let t = ConvertibleNettingSetTradeSpec {
        payoff: ConvertibleExposurePayoff::Ascot {
            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![
                1000.0, 1000.0, 0.0,
            ]),
            recall_penalty_bps: 0.0,
        },
        ..cb_trade("ascot", 100.0, &p, &s)
    };
    let book = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let risk = conditional_risk(vec![], true, false);
    let model = w8_im_model(None);
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
    ];
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    assert!(book.prepare_margin_cache(&margin, &risk).is_err()); // deterministic training is not rate-risk identification
    let slices: Vec<_> = s
        .slices()
        .iter()
        .take(2)
        .map(|slice| {
            let time = slice.value.horizon_time();
            let tau = times[2] - time;
            ccb::fit_hybrid_cb_chebyshev_slice_3d(
                time,
                slice.value.event_state_key().clone(),
                [
                    (p.market().spot.ln() - 0.01, p.market().spot.ln() + 0.01),
                    (-0.05, 0.05),
                    (-0.1, 0.1),
                ],
                [2, 8, 2],
                |_, z, _| 100.0 * (-tau * z).exp(),
            )
            .unwrap()
        })
        .collect();
    let patches: Vec<_> = slices
        .iter()
        .map(|slice| ConvertibleAscotRiskPatch {
            trade_id: "ascot",
            slice,
        })
        .collect();
    margin.ascot_risk_patches = &patches;
    let cache = book.prepare_margin_cache(&margin, &risk).unwrap();
    close(cache.report().xva_risk.clean_value, 100.0, 1e-10);
    // The current intrinsic is zero, but the actual continuation has nonzero rate IM.
    close(cache.report().expected_posted_im[0], times[2], 1e-9);
    let mut hedge = t;
    hedge.trade_id = "new-identical-ascot";
    hedge.signed_face_notional = -100.0;
    let quote = book.evaluate_incremental_trade(&cache, &hedge).unwrap();
    close(quote.augmented.total_cost(), 0.0, 1e-12);
}

#[test]
fn w8_default_freezes_ois_im_through_fixed_closeout_and_keeps_maturity_cash() {
    use ql_portfolio::*;
    for rate in [-0.04, 0.0, 0.05] {
        let (p, s) = w8_margin_fixture(100.0, 0.0, rate, false);
        let end = *p.times().last().unwrap();
        let times = [0.0, end];
        let f = netting_factors(&[("i", "e")]);
        let mut cfg = netting_config(&times, &f);
        cfg.domain_policy = HybridAscotDomainPolicy::Reject;
        cfg.csa.margin_period_of_risk_steps = 1;
        cfg.exposure_horizon_count = 1;
        let model = w8_im_model(None);
        let mapping = [
            ConvertibleImFactor::EquityLogSpot("e".into()),
            ConvertibleImFactor::DomesticRateState,
            ConvertibleImFactor::IssuerLogHazard("i".into()),
        ];
        let mut margin = w8_margin_config(&model, &mapping, &times[..1], end);
        margin.posted.multiplier = 0.0;
        margin.posted.addon = 7.0;
        margin.received.multiplier = 0.0;
        margin.received.addon = 3.0;
        let risk = conditional_risk(vec![], false, false);
        let a = -(-0.3 * end).exp_m1() / 0.3;
        for face in [-100.0, 100.0] {
            let t = cb_trade("t", face, &p, &s);
            let r = evaluate_convertible_netting_set_xva_with_mva_kva(
                std::slice::from_ref(&t),
                &cfg,
                &margin,
                &risk,
            )
            .unwrap();
            let pv = 100.0 * (-rate * end).exp();
            close(
                r.xva_risk.base.cva,
                if face > 0.0 {
                    0.2 * 0.6 * a * (pv - 3.0)
                } else {
                    0.0
                },
                1e-10,
            );
            close(
                r.xva_risk.base.dva,
                if face < 0.0 {
                    0.1 * 0.6 * a * (pv - 7.0)
                } else {
                    0.0
                },
                1e-10,
            );
            close(r.mva, 0.02 * 7.0 * a, 1e-11);
            let mut segregated = margin.clone();
            segregated.received.addon = 1000.0;
            let large =
                evaluate_convertible_netting_set_xva_with_mva_kva(&[t], &cfg, &segregated, &risk)
                    .unwrap();
            close(large.xva_risk.base.fca, r.xva_risk.base.fca, 1e-12);
            close(large.xva_risk.base.fba, r.xva_risk.base.fba, 1e-12);
        }
    }
}

fn w9_risk() -> ql_portfolio::NettingXvaRiskConfig {
    use ql_portfolio::*;
    NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::LogSpot {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::EquityFlatVolatility {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::DomesticParallelZeroRate,
            NettingXvaRiskFactor::IssuerParallelHazard {
                issuer_id: "i".into(),
            },
            NettingXvaRiskFactor::CounterpartyBaseHazard,
            NettingXvaRiskFactor::ImFundingSpread,
            NettingXvaRiskFactor::CapitalCostRate,
        ],
        scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
        include_trade_marginals: false,
        include_removals: false,
    }
}
fn w9_mapping() -> [ql_portfolio::ConvertibleImFactor; 3] {
    use ql_portfolio::*;
    [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
    ]
}
#[test]
fn w9_new_live_ascot_candidate_local_patches_match_cold_without_mutation() {
    use ql_portfolio::*;
    let (p, s) = w9_named_margin_fixture(100.0, 0.0, 0.0, false, "incumbent");
    let (cp, cs) = w9_named_margin_fixture(100.0, 0.0, 0.0, false, "genuinely-new");
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let base = cb_trade("base", 100.0, &p, &s);
    let mut candidate = ConvertibleNettingSetTradeSpec {
        trade_id: "new-live",
        prepared: &cp,
        surface: &cs,
        payoff: ConvertibleExposurePayoff::Ascot {
            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![
                1000.0, 1000.0, 0.0,
            ]),
            recall_penalty_bps: 0.0,
        },
        ..base.clone()
    };
    let book = prepare_convertible_netting_set_xva(std::slice::from_ref(&base), &cfg).unwrap();
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    let risk = w9_risk();
    let cache = book.prepare_margin_cache(&margin, &risk).unwrap();
    let before = cache.report().as_ref().clone();
    assert!(book.evaluate_incremental_trade(&cache, &candidate).is_err());
    let slices: Vec<_> = cs
        .slices()
        .iter()
        .take(2)
        .map(|s| {
            let tau = times[2] - s.value.horizon_time();
            ccb::fit_hybrid_cb_chebyshev_slice_3d(
                s.value.horizon_time(),
                s.value.event_state_key().clone(),
                s.value.tensor().bounds(),
                [4, 8, 8],
                |_, z, _| 100.0 * (-tau * z).exp(),
            )
            .unwrap()
        })
        .collect();
    let patches: Vec<_> = slices
        .iter()
        .map(|slice| ConvertibleAscotRiskPatch {
            trade_id: "new-live",
            slice,
        })
        .collect();
    margin.ascot_risk_patches = &patches;
    assert!(book.prepare_margin_cache(&margin, &risk).is_err()); // incumbent checks are unchanged
    let warm = book
        .evaluate_incremental_trade_with_patches(&cache, &candidate, &patches)
        .unwrap();
    let cold = prepare_convertible_netting_set_xva(&[base, candidate.clone()], &cfg).unwrap();
    let cold = cold.prepare_margin_cache(&margin, &risk).unwrap();
    for (a, b) in warm
        .augmented
        .components()
        .into_iter()
        .zip(cold.report().values().components())
    {
        close(a, b, 1e-10);
    }
    assert!(warm.augmented.xva.im_funding_cost > before.mva);
    for (i, s) in warm.sensitivities.iter().enumerate() {
        if let Some(d) = s.derivative {
            for ((a, b), c) in d
                .components()
                .into_iter()
                .zip(before.sensitivities[i].derivative.unwrap().components())
                .zip(
                    cold.report().sensitivities[i]
                        .derivative
                        .unwrap()
                        .components(),
                )
            {
                close(a + b, c, 1e-10);
            }
        }
    }
    assert_eq!(*cache.report().as_ref(), before);
    let duplicated = [patches[0].clone(), patches[0].clone(), patches[1].clone()];
    assert!(
        book.evaluate_incremental_trade_with_patches(&cache, &candidate, &duplicated)
            .is_err()
    );
    let wrong = ccb::fit_hybrid_cb_chebyshev_slice_3d(
        0.0,
        slices[0].event_state_key().clone(),
        slices[0].tensor().bounds(),
        [2; 3],
        |_, _, _| 101.0,
    )
    .unwrap();
    let wrong = [
        ConvertibleAscotRiskPatch {
            trade_id: "new-live",
            slice: &wrong,
        },
        patches[1].clone(),
    ];
    assert!(
        book.evaluate_incremental_trade_with_patches(&cache, &candidate, &wrong)
            .is_err()
    );
    candidate.signed_face_notional = 0.0;
    let zero = book
        .evaluate_incremental_trade_with_patches(&cache, &candidate, &patches)
        .unwrap();
    assert!(
        zero.incremental
            .components()
            .iter()
            .all(|x| x.abs() < 1e-12)
    );
}

#[test]
fn w9_parameter_vega_face_curvature_and_mixed_risk_are_actual_ledger_derivatives() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.08, 0.02, true);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let t = cb_trade("base", 100.0, &p, &s);
    let book = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let model = w8_im_model(Some(0.5));
    let mapping = w9_mapping();
    let margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    let risk = w9_risk();
    let base = book.prepare_margin_cache(&margin, &risk).unwrap();
    let response_factors = [
        risk.factors[1].clone(),
        risk.factors[2].clone(),
        risk.factors[3].clone(),
    ];
    let mut response_maps = Vec::new();
    for slice in s.slices().iter().take(2) {
        let tau = times[2] - slice.value.horizon_time();
        for d in 0..3 {
            response_maps.push(
                ccb::HybridCbCoefficientResponsePatch::from_analytic_response(
                    &slice.value,
                    |x, z, y| {
                        let floor = 100.0 * (-(0.02 + z + 0.08 * y.exp()) * tau).exp();
                        match d {
                            0 => 5.0 + 0.4 * x + z,
                            1 => -tau * floor,
                            _ => -tau * y.exp() * floor,
                        }
                    },
                )
                .unwrap(),
            );
        }
    }
    let patches_for = |id| {
        response_maps
            .iter()
            .enumerate()
            .map(|(i, patch)| ConvertibleParameterResponsePatch {
                trade_id: id,
                factor: response_factors[i % 3].clone(),
                patch,
            })
            .collect::<Vec<_>>()
    };
    let responses = patches_for("base");
    let cache = prepare_convertible_xva_greek_cache(
        &base,
        &ConvertibleGreekPreparation {
            equity_id: "e",
            issuer_id: "i",
            scope: ConvertibleGreekScope::ParameterResponsiveFrozenActions,
            responses: &responses,
        },
    )
    .unwrap();
    let responses = patches_for("candidate");
    let spec = IncrementalConvertibleCandidateSpec {
        trade: ConvertibleNettingSetTradeSpec {
            trade_id: "candidate",
            ..t
        },
        ascot_risk_patches: &[],
        parameter_responses: &responses,
    };
    let candidate = prepare_incremental_convertible_trade(&cache, &spec).unwrap();
    let q = evaluate_incremental_convertible_trade_xva_with_greeks(&cache, &candidate, 40.0, &[])
        .unwrap();
    close(
        q.vega_sigma0.derivative.unwrap().clean_value,
        0.4 * (5.0 + 0.4 * p.market().spot.ln()),
        1e-10,
    );
    assert_eq!(q.gamma_s0.status, RiskChannelStatus::Unavailable);
    assert!(
        q.d2_incremental_xva_dq2
            .derivative
            .unwrap()
            .xva
            .im_funding_cost
            .abs()
            > 1e-10
    );
    assert_eq!(q.quote.work.value_gradient_hessian_queries, 0);
    assert_eq!(q.quote.work.new_outer_paths, 0);
    assert_eq!(q.quote.work.incumbent_queries, 0);
    for h in [0.02, 0.01, 0.04] {
        let up = evaluate_incremental_convertible_trade_xva_with_greeks(
            &cache,
            &candidate,
            40.0 + h,
            &[],
        )
        .unwrap();
        let dn = evaluate_incremental_convertible_trade_xva_with_greeks(
            &cache,
            &candidate,
            40.0 - h,
            &[],
        )
        .unwrap();
        for i in 0..10 {
            close(
                (up.quote.incremental.components()[i] - dn.quote.incremental.components()[i])
                    / (2.0 * h),
                q.d_incremental_xva_dq.derivative.unwrap().components()[i],
                2e-7,
            );
            close(
                (up.d_incremental_xva_dq.derivative.unwrap().components()[i]
                    - dn.d_incremental_xva_dq.derivative.unwrap().components()[i])
                    / (2.0 * h),
                q.d2_incremental_xva_dq2.derivative.unwrap().components()[i],
                2e-8,
            );
            close(
                (up.delta_s0.derivative.unwrap().components()[i]
                    - dn.delta_s0.derivative.unwrap().components()[i])
                    / (2.0 * h),
                q.d2_incremental_xva_dq_ds0.derivative.unwrap().components()[i],
                2e-8,
            );
        }
    }
    let missing = IncrementalConvertibleCandidateSpec {
        parameter_responses: &[],
        ..spec
    };
    assert!(prepare_incremental_convertible_trade(&cache, &missing).is_err());
}

#[test]
fn w9_bounded_hedge_solver_matches_independent_absolute_value_objective_and_limits() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let mut f = netting_factors(&[("i", "e")]);
    f.counterparty_base_hazard = 0.0;
    f.own_hazard_rate = 0.0;
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.funding_borrow_spread = 0.0;
    cfg.funding_lend_spread = 0.0;
    let t = cb_trade("base", 100.0, &p, &s);
    let book = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    margin.im_funding_spread = 1.0;
    margin.capital_cost_rate = 0.0;
    let base = book.prepare_margin_cache(&margin, &w9_risk()).unwrap();
    let cache = prepare_convertible_xva_greek_cache(
        &base,
        &ConvertibleGreekPreparation {
            equity_id: "e",
            issuer_id: "i",
            scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
            responses: &[],
        },
    )
    .unwrap();
    let hedge = prepare_incremental_convertible_trade(
        &cache,
        &IncrementalConvertibleCandidateSpec {
            trade: ConvertibleNettingSetTradeSpec {
                trade_id: "hedge",
                ..t
            },
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
    )
    .unwrap();
    let alpha: f64 = times
        .windows(2)
        .map(|w| 0.01 * (times[2] - w[0]) * (w[1] - w[0]))
        .sum();
    let execution = ConvertibleHedgeExecutionCost {
        impact: alpha / 30.0,
        ..Default::default()
    };
    let hedges = [ConvertibleHedgeGridLeg {
        hedge: &hedge,
        grid: IncrementalXvaHedgeGridConfig {
            min_lots: -20,
            max_lots: 0,
            face_per_lot: 10.0,
        },
        execution,
    }];
    for upper in [None, Some(alpha * 20.1)] {
        let limits: Vec<_> = upper
            .map(|upper| ConvertiblePreDealLimit {
                id: "cost".into(),
                metric: ConvertiblePreDealMetric::TotalXvaCost,
                view: ConvertiblePreDealView::Augmented,
                lower: None,
                upper: Some(upper),
            })
            .into_iter()
            .collect();
        let request = ConvertibleHedgeSizingRequest {
            fixed_trades: &[],
            hedges: &hedges,
            limits: &limits,
            max_evaluations: 21,
        };
        let out = solve_incremental_convertible_xva_hedge_sizing(&cache, &request).unwrap();
        let expected = (-20i64..=0)
            .filter(|lot| upper.is_none_or(|u| alpha * (100.0 + *lot as f64 * 10.0).abs() <= u))
            .min_by(|a, b| {
                let j = |lot: i64| {
                    let n = lot as f64 * 10.0;
                    alpha * ((100.0 + n).abs() - 100.0) + 0.5 * execution.impact * n * n
                };
                j(*a)
                    .total_cmp(&j(*b))
                    .then(a.abs().cmp(&b.abs()))
                    .then(a.cmp(b))
            })
            .unwrap();
        assert_eq!(out.status, HedgeSearchStatus::GlobalGridOptimum);
        assert_eq!(out.selected_lots, Some(vec![expected]));
        assert_eq!(out.evaluated_points, 21);
        assert_eq!(out.work.incumbent_queries, 0);
        assert_eq!(out.work.new_outer_paths, 0);
        let limited = solve_incremental_convertible_xva_hedge_sizing(
            &cache,
            &ConvertibleHedgeSizingRequest {
                max_evaluations: 1,
                ..request
            },
        )
        .unwrap();
        assert_eq!(limited.status, HedgeSearchStatus::BudgetLimitedBestFound);
    }
    let unavailable = [ConvertiblePreDealLimit {
        id: "hazard".into(),
        metric: ConvertiblePreDealMetric::MarketRisk {
            factor: NettingXvaRiskFactor::IssuerParallelHazard {
                issuer_id: "i".into(),
            },
            scale: 1e-4,
        },
        view: ConvertiblePreDealView::Augmented,
        lower: Some(-1.0),
        upper: Some(1.0),
    }];
    let out = solve_incremental_convertible_xva_hedge_sizing(
        &cache,
        &ConvertibleHedgeSizingRequest {
            fixed_trades: &[],
            hedges: &hedges,
            limits: &unavailable,
            max_evaluations: 21,
        },
    )
    .unwrap();
    assert_eq!(out.status, HedgeSearchStatus::InfeasibleGrid);
    assert!(out.selected_lots.is_none());
}

#[test]
fn w9_shared_routing_offsets_novation_capacity_and_native_call_dates() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let coarse = [times[0], times[2]];
    let fa = netting_factors(&[("i", "e")]);
    let mut fb = fa.clone();
    fb.counterparty_base_hazard = 0.4;
    let mut a = netting_config(&times, &fa);
    a.csa.netting_set_id = "A";
    a.csa.counterparty_id = "cp-A";
    a.domain_policy = HybridAscotDomainPolicy::Reject;
    let mut b = netting_config(&coarse, &fb);
    b.csa.netting_set_id = "B";
    b.csa.counterparty_id = "cp-B";
    b.domain_policy = HybridAscotDomainPolicy::Reject;
    b.csa.vm_enabled = true;
    b.csa.coverage_receive = 0.5;
    b.csa.coverage_post = 0.5;
    b.csa.mta_receive = 3.0;
    b.csa.mta_post = 3.0;
    b.csa.opening_vm_received = 7.0;
    let ta = cb_trade("source", 100.0, &p, &s);
    let tb = ConvertibleNettingSetTradeSpec {
        trade_id: "destination",
        signed_face_notional: -100.0,
        ..ta.clone()
    };
    let ba = prepare_convertible_netting_set_xva(std::slice::from_ref(&ta), &a).unwrap();
    let bb = prepare_convertible_netting_set_xva(std::slice::from_ref(&tb), &b).unwrap();
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let ma = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    let mb = w8_margin_config(&model, &mapping, &coarse[..1], times[2]);
    let risk = w9_risk();
    let native = bb
        .prepare_margin_cache(&mb, &risk)
        .unwrap()
        .report()
        .clone();
    let universe = PreparedConvertibleXvaRoutingUniverse::new(vec![ba, bb]).unwrap();
    let margins = [
        universe.sets()[0].prepare_margin_cache(&ma, &risk).unwrap(),
        universe.sets()[1].prepare_margin_cache(&mb, &risk).unwrap(),
    ];
    let req = ConvertibleGreekPreparation {
        equity_id: "e",
        issuer_id: "i",
        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
        responses: &[],
    };
    let caches = [
        prepare_convertible_xva_greek_cache(&margins[0], &req).unwrap(),
        prepare_convertible_xva_greek_cache(&margins[1], &req).unwrap(),
    ];
    assert_eq!(caches[0].simulation_times(), caches[1].simulation_times());
    for (pa, pb) in caches[0]
        .scenario_paths()
        .iter()
        .zip(caches[1].scenario_paths())
    {
        for (a, b) in pa.iter().zip(pb) {
            assert_eq!(a.equity_states, b.equity_states);
            assert_eq!(a.issuer_defaulted, b.issuer_defaulted);
            assert_eq!(a.discount, b.discount);
        }
    }
    for (x, y) in native
        .values()
        .components()
        .into_iter()
        .zip(margins[1].report().values().components())
    {
        close(x, y, 1e-12);
    }
    assert_eq!(margins[1].report().expected_posted_im.len(), 2); // union middle node is not an IM/VM call
    let cache = PreparedConvertibleXvaRoutingCache::new(&universe, &caches).unwrap();
    let route = |id: &str, source, destination, face| ConvertiblePreDealRoute {
        route_id: id.into(),
        source,
        destination,
        signed_face: face,
        execution_fee: 0.0,
    };
    let routes = [
        route("A-to-B", Some((0, "source".into())), 1, 100.0),
        route("same-set", Some((0, "source".into())), 0, 100.0),
        route("too-much", Some((0, "source".into())), 1, 101.0),
    ];
    let candidate = ConvertibleAuctionCandidate {
        candidate_id: "novation",
        rfq_group: "rfq",
        spec: IncrementalConvertibleCandidateSpec {
            trade: ConvertibleNettingSetTradeSpec {
                trade_id: "move",
                ..ta.clone()
            },
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
        routes: &routes,
    };
    let limits = vec![vec![], vec![]];
    let request = ConvertibleAuctionRequest {
        mode: ConvertibleAuctionMode::IndependentQuotes,
        required_groups: &[],
        max_selected: 1,
        max_evaluations: 16,
        limits: &limits,
    };
    let report =
        evaluate_batch_predeal_convertible_xva_and_novation(&cache, &[candidate], &request)
            .unwrap();
    let moved = report.rows[0].report.as_ref().unwrap();
    close(moved.incremental.clean_value, 0.0, 1e-12);
    for set in &moved.sets {
        assert!(set.augmented.components().iter().all(|x| x.abs() < 1e-10));
    }
    assert!(moved.incremental.xva.im_funding_cost < 0.0);
    assert!(moved.incremental.kva < 0.0);
    assert!(
        report.rows[1]
            .report
            .as_ref()
            .unwrap()
            .incremental
            .components()
            .iter()
            .all(|x| x.abs() < 1e-12)
    );
    assert!(report.rows[2].rejection.is_some());
    assert_eq!(report.work.new_outer_paths, 0);
    assert_eq!(report.work.incumbent_queries, 0);
    let prepared = prepare_incremental_convertible_trade(
        &caches[0],
        &IncrementalConvertibleCandidateSpec {
            trade: ConvertibleNettingSetTradeSpec {
                trade_id: "move",
                ..ta.clone()
            },
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
    )
    .unwrap();
    assert_eq!(
        report.work.value_gradient_hessian_queries,
        prepared.preparation_work.value_gradient_hessian_queries
    );
    // The contractual identity permits a new destination valuation. Closing
    // the source must remove its own surface, even on the sequential path.
    let (_, alternate) = w8_margin_fixture(100., 0., 0., true);
    let alternate_candidate = ConvertibleAuctionCandidate {
        candidate_id: "alternate",
        rfq_group: "rfq",
        spec: IncrementalConvertibleCandidateSpec {
            trade: cb_trade("move", 100., &p, &alternate),
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
        routes: &routes[..1],
    };
    let addition =
        prepare_incremental_convertible_trade(&caches[1], &alternate_candidate.spec).unwrap();
    let destination =
        evaluate_combined_incremental_convertible_xva(&caches[1], &[(&addition, 100.)], &[])
            .unwrap();
    assert!(destination.augmented.clean_value.abs() > 1.);
    for solve in [
        evaluate_batch_predeal_convertible_xva_and_novation,
        evaluate_batch_predeal_convertible_xva_and_novation_sequential,
    ] {
        let report = solve(&cache, std::slice::from_ref(&alternate_candidate), &request).unwrap();
        let sets = &report.rows[0].report.as_ref().unwrap().sets;
        assert!(
            sets[0]
                .augmented
                .components()
                .iter()
                .all(|x| x.abs() < 1e-10)
        );
        assert_eq!(sets[1].augmented, destination.augmented);
        assert_eq!(sets[1].sensitivities, destination.sensitivities);
    }

    // A destination can deliberately use the state-FD oracle. Its candidate
    // must use that oracle too, preserving the local offset and risk.
    let fd = universe.sets()[1]
        .prepare_margin_cache_with_state_fd(&mb, &risk, [0.04, 0.07, 0.3])
        .unwrap();
    let fd_nodes = [
        prepare_convertible_xva_greek_cache(&margins[0], &req).unwrap(),
        prepare_convertible_xva_greek_cache(&fd, &req).unwrap(),
    ];
    let fd_cache = PreparedConvertibleXvaRoutingCache::new(&universe, &fd_nodes).unwrap();
    let original = ConvertibleAuctionCandidate {
        spec: IncrementalConvertibleCandidateSpec {
            trade: cb_trade("move", 100., &p, &s),
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
        ..alternate_candidate
    };
    let proposals = std::slice::from_ref(&original);
    let fast = evaluate_batch_predeal_convertible_xva_and_novation(&fd_cache, proposals, &request)
        .unwrap();
    let reference = evaluate_batch_predeal_convertible_xva_and_novation_sequential(
        &fd_cache, proposals, &request,
    )
    .unwrap();
    let fast = fast.rows[0].report.as_ref().unwrap();
    let reference = reference.rows[0].report.as_ref().unwrap();
    assert_eq!(fast.sets[1].augmented, reference.sets[1].augmented);
    assert_eq!(fast.sets[1].sensitivities, reference.sets[1].sensitivities);

    // Explicit, identical responses can share a unit across distinct CSAs.
    // Changing even one response requires the incumbent's original removal.
    let response = |level| {
        s.slices()[..2]
            .iter()
            .map(|slice| {
                ccb::HybridCbCoefficientResponsePatch::from_analytic_response(
                    &slice.value,
                    |_, _, _| level,
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let patches = response(1.);
    let alternate = response(2.);
    let bind = |id| {
        patches
            .iter()
            .flat_map(|patch| {
                risk.factors[1..4]
                    .iter()
                    .map(move |factor| ConvertibleParameterResponsePatch {
                        trade_id: id,
                        factor: factor.clone(),
                        patch,
                    })
            })
            .collect::<Vec<_>>()
    };
    let responsive_nodes = [0, 1].map(|i| {
        prepare_convertible_xva_greek_cache(
            &margins[i],
            &ConvertibleGreekPreparation {
                scope: ConvertibleGreekScope::ParameterResponsiveFrozenActions,
                responses: &bind(["source", "destination"][i]),
                ..req
            },
        )
        .unwrap()
    });
    let responsive = PreparedConvertibleXvaRoutingCache::new(&universe, &responsive_nodes).unwrap();
    for changed in [false, true] {
        let mut responses = bind("move");
        if changed {
            responses[0].patch = &alternate[0];
        }
        let proposal = ConvertibleAuctionCandidate {
            spec: IncrementalConvertibleCandidateSpec {
                trade: cb_trade("move", 100., &p, &s),
                ascot_risk_patches: &[],
                parameter_responses: &responses,
            },
            routes: &routes[..1],
            ..original
        };
        let proposals = std::slice::from_ref(&proposal);
        let routed =
            evaluate_batch_predeal_convertible_xva_and_novation(&responsive, proposals, &request)
                .unwrap();
        let sequential = evaluate_batch_predeal_convertible_xva_and_novation_sequential(
            &responsive,
            proposals,
            &request,
        )
        .unwrap();
        assert_eq!(routed.rows, sequential.rows);
        assert_eq!(routed.work.incumbent_queries > 0, changed);
        assert!(
            routed.work.value_gradient_hessian_queries
                < sequential.work.value_gradient_hessian_queries
        );
        let sets = &routed.rows[0].report.as_ref().unwrap().sets;
        for (i, face) in [(0, -100.), (1, 100.)] {
            let incumbent = IncrementalConvertibleCandidateSpec {
                trade: ta.clone(),
                parameter_responses: &[],
                ascot_risk_patches: &[],
            };
            let node = &responsive_nodes[i];
            let local = prepare_incremental_convertible_trade(
                node,
                if i == 0 { &incumbent } else { &proposal.spec },
            )
            .unwrap();
            let fresh = evaluate_combined_incremental_convertible_xva(node, &[(&local, face)], &[])
                .unwrap();
            assert_eq!(sets[i].augmented, fresh.augmented);
            assert_eq!(sets[i].sensitivities, fresh.sensitivities);
        }
    }

    // Two different RFQs cannot both consume the same original source position.
    let first = [route("first", Some((0, "source".into())), 1, 60.0)];
    let second = [route("second", Some((0, "source".into())), 1, 60.0)];
    let candidates = [
        ConvertibleAuctionCandidate {
            candidate_id: "one",
            rfq_group: "one",
            spec: IncrementalConvertibleCandidateSpec {
                trade: ta.clone(),
                ascot_risk_patches: &[],
                parameter_responses: &[],
            },
            routes: &first,
        },
        ConvertibleAuctionCandidate {
            candidate_id: "two",
            rfq_group: "two",
            spec: IncrementalConvertibleCandidateSpec {
                trade: ta,
                ascot_risk_patches: &[],
                parameter_responses: &[],
            },
            routes: &second,
        },
    ];
    let required = ["one".into(), "two".into()];
    let out = evaluate_batch_predeal_convertible_xva_and_novation(
        &cache,
        &candidates,
        &ConvertibleAuctionRequest {
            mode: ConvertibleAuctionMode::BestBundle,
            required_groups: &required,
            max_selected: 2,
            ..request
        },
    )
    .unwrap();
    assert_eq!(out.status, ConvertibleRoutingSearchStatus::InfeasibleGrid);
    assert!(out.selected.is_none());
}

#[test]
fn w9_joint_rfq_offset_is_not_the_sum_of_standalone_quotes() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.0, 0.0, false);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("i", "e")]);
    let mut a = netting_config(&times, &f);
    a.domain_policy = HybridAscotDomainPolicy::Reject;
    a.csa.netting_set_id = "A";
    a.csa.counterparty_id = "cp-A";
    let mut b = a.clone();
    b.csa.netting_set_id = "B";
    b.csa.counterparty_id = "cp-B";
    let t = cb_trade("registry", 0.0, &p, &s);
    let universe = PreparedConvertibleXvaRoutingUniverse::new(vec![
        prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &a).unwrap(),
        prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &b).unwrap(),
    ])
    .unwrap();
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    let risk = w9_risk();
    let margins: Vec<_> = universe
        .sets()
        .iter()
        .map(|p| p.prepare_margin_cache(&margin, &risk).unwrap())
        .collect();
    let req = ConvertibleGreekPreparation {
        equity_id: "e",
        issuer_id: "i",
        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
        responses: &[],
    };
    let nodes: Vec<_> = margins
        .iter()
        .map(|c| prepare_convertible_xva_greek_cache(c, &req).unwrap())
        .collect();
    let cache = PreparedConvertibleXvaRoutingCache::new(&universe, &nodes).unwrap();
    let routes: Vec<Vec<_>> = [100.0, -100.0]
        .into_iter()
        .enumerate()
        .map(|(i, face)| {
            (0..2)
                .map(|d| ConvertiblePreDealRoute {
                    route_id: format!("{i}-{d}"),
                    source: None,
                    destination: d,
                    signed_face: face,
                    execution_fee: d as f64 * 0.01,
                })
                .collect()
        })
        .collect();
    let candidates: Vec<_> = [("plus", "buy"), ("minus", "sell")]
        .into_iter()
        .enumerate()
        .map(|(i, (id, group))| ConvertibleAuctionCandidate {
            candidate_id: id,
            rfq_group: group,
            spec: IncrementalConvertibleCandidateSpec {
                trade: ConvertibleNettingSetTradeSpec {
                    trade_id: id,
                    ..t.clone()
                },
                ascot_risk_patches: &[],
                parameter_responses: &[],
            },
            routes: &routes[i],
        })
        .collect();
    let required = ["buy".into(), "sell".into()];
    let limits = vec![vec![], vec![]];
    let request = ConvertibleAuctionRequest {
        mode: ConvertibleAuctionMode::BestBundle,
        required_groups: &required,
        max_selected: 2,
        max_evaluations: 4,
        limits: &limits,
    };
    let report =
        evaluate_batch_predeal_convertible_xva_and_novation(&cache, &candidates, &request).unwrap();
    assert_eq!(
        report.status,
        ConvertibleRoutingSearchStatus::GlobalGridOptimum
    );
    let best = report.selected.as_ref().unwrap();
    assert_eq!(best.selected_route_ids, ["0-0", "1-0"]);
    assert!(
        best.incremental
            .components()
            .iter()
            .all(|x| x.abs() < 1e-12)
    );
    assert!(
        report.rows[0]
            .report
            .as_ref()
            .unwrap()
            .incremental
            .xva
            .im_funding_cost
            + report.rows[2]
                .report
                .as_ref()
                .unwrap()
                .incremental
                .xva
                .im_funding_cost
            > 0.0
    );
    // Independent scalar financial oracle: two deterministic live cash claims,
    // native OIS IM accounts, exact first-default annuities, and signed benefits.
    for (row, sign) in [(0, 1.0), (2, -1.0)] {
        let mut x = NettingXvaComponents::default();
        let mut kva = 0.0;
        for cell in times.windows(2) {
            let dt = cell[1] - cell[0];
            let posted = times[2] - cell[0];
            let received = 0.6 * posted;
            let w = (-0.3 * cell[0]).exp() * (-(-0.3 * dt).exp_m1()) / 0.3;
            if sign > 0.0 {
                x.cva += w * 0.6 * 0.2 * (100.0 - received);
                x.fca += w * 0.03 * 100.0;
                kva += w * 0.12 * (0.08 * (100.0 - received) + 0.1 * posted);
            } else {
                x.dva += w * 0.6 * 0.1 * (100.0 - posted);
                x.fba += w * 0.01 * 100.0;
                kva += w * 0.12 * 0.1 * posted;
            }
            x.im_funding_cost += w * 0.02 * posted;
        }
        x.fva = x.fca - x.fba + x.im_funding_cost;
        let expected = ConvertibleMarginRiskValues {
            xva: x,
            kva,
            clean_value: sign * 100.0,
        };
        for (a, b) in report.rows[row]
            .report
            .as_ref()
            .unwrap()
            .incremental
            .components()
            .into_iter()
            .zip(expected.components())
        {
            close(a, b, 2e-10);
        }
    }
    assert!(best.standard_error.unwrap().iter().all(|x| *x == 0.0));
    assert_eq!(report.evaluated_bundles, 4);
    let tight = vec![
        vec![ConvertiblePreDealLimit {
            id: "final-cost".into(),
            metric: ConvertiblePreDealMetric::TotalXvaCost,
            view: ConvertiblePreDealView::Augmented,
            lower: None,
            upper: Some(1e-10)
        }];
        2
    ];
    let offset = evaluate_batch_predeal_convertible_xva_and_novation(
        &cache,
        &candidates,
        &ConvertibleAuctionRequest {
            limits: &tight,
            ..request
        },
    )
    .unwrap();
    assert!(offset.rows[0].rejection.is_some()); // a later offset repairs the standalone breach
    assert_eq!(
        offset.selected.as_ref().unwrap().selected_route_ids,
        ["0-0", "1-0"]
    );
    assert_eq!(
        offset.status,
        ConvertibleRoutingSearchStatus::GlobalGridOptimum
    );
    let invalid = vec![
        vec![ConvertiblePreDealLimit {
            id: "bad".into(),
            metric: ConvertiblePreDealMetric::TotalXvaCost,
            view: ConvertiblePreDealView::Augmented,
            lower: Some(2.0),
            upper: Some(1.0)
        }];
        2
    ];
    assert!(
        evaluate_batch_predeal_convertible_xva_and_novation(
            &cache,
            &candidates,
            &ConvertibleAuctionRequest {
                limits: &invalid,
                ..request
            }
        )
        .is_err()
    );
    let budget = evaluate_batch_predeal_convertible_xva_and_novation(
        &cache,
        &candidates,
        &ConvertibleAuctionRequest {
            max_evaluations: 1,
            ..request
        },
    )
    .unwrap();
    assert_eq!(
        budget.status,
        ConvertibleRoutingSearchStatus::BudgetLimitedBestFound
    );
    let mut bad = report.clone();
    bad.selected.as_mut().unwrap().objective += 1.0;
    assert!(bad.validate().is_err());
}

#[test]
fn w9_cash_exposure_gamma_is_scoped_and_matches_the_closed_form_ledger() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100.0, 0.0, 0.0, true);
    let times: Vec<_> = s.slices().iter().map(|s| s.value.horizon_time()).collect();
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let t = cb_trade("base", 100.0, &p, &s);
    let book = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], times[2]);
    margin.posted.multiplier = 0.0;
    margin.received.multiplier = 0.0;
    let base = book.prepare_margin_cache(&margin, &w9_risk()).unwrap();
    let cache = prepare_convertible_xva_greek_cache(
        &base,
        &ConvertibleGreekPreparation {
            equity_id: "e",
            issuer_id: "i",
            scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
            responses: &[],
        },
    )
    .unwrap();
    let candidate = prepare_incremental_convertible_trade(
        &cache,
        &IncrementalConvertibleCandidateSpec {
            trade: ConvertibleNettingSetTradeSpec {
                trade_id: "gamma",
                ..t
            },
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
    )
    .unwrap();
    let q = evaluate_incremental_convertible_trade_xva_with_greeks(&cache, &candidate, 100.0, &[])
        .unwrap();
    let gamma = q.gamma_s0.derivative.unwrap();
    let cash_gamma = 3.6 / (p.market().spot * p.market().spot);
    close(gamma.clean_value, cash_gamma, 1e-11);
    let a = -(-0.3 * times[2]).exp_m1() / 0.3;
    close(
        gamma.total_cost(),
        cash_gamma * a * (0.6 * 0.2 + 0.03 + 0.12 * 0.08),
        1e-11,
    );
    assert_eq!(q.vega_sigma0.status, RiskChannelStatus::OneSided);
}

fn w10_cubic_fixture(spot: f64) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    let (base, _) = w8_margin_fixture(100.0, 0.0, 0.0, false);
    let mut spec = base.contract().spec.spec.clone();
    spec.maturity_date = spec.issue_date.add_days(365);
    spec.conversion.window_start = spec.maturity_date;
    spec.conversion.window_end = spec.maturity_date;
    let c = ccb::resolve_contract(
        spec.validate().unwrap(),
        &base.contract().calendar,
        base.contract().valuation_date,
        None,
    )
    .unwrap();
    let mut market = base.market().clone();
    market.spot = spot;
    market.equity_surface.as_mut().unwrap().spot = spot;
    let cfg = ccb::LsmcConfig {
        num_paths: 64,
        steps_per_year: 12,
        basis_degree: 2,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &market, base.model(), &cfg).unwrap();
    let mut s = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config: cfg,
            horizons: [0.0, 1.0]
                .into_iter()
                .map(|t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(spot.ln(), spot.ln()), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                })
                .collect(),
        },
    )
    .unwrap();
    let key = s.slices()[0].value.event_state_key().clone();
    let bounds = [
        (100.0_f64.ln() - 0.5, 100.0_f64.ln() + 0.5),
        (-0.1, 0.1),
        (-0.5, 0.5),
    ];
    let value =
        ccb::fit_hybrid_cb_chebyshev_slice_3d(0.0, key.clone(), bounds, [3, 1, 1], |x, _, _| {
            let x = x - 100.0_f64.ln();
            100.0 + 3.0 * x + 2.0 * x * x + x * x * x
        })
        .unwrap();
    let floor =
        ccb::fit_hybrid_cb_chebyshev_slice_3d(0.0, key, bounds, [1; 3], |_, _, _| 90.0).unwrap();
    s = s.with_local_risk_patch(&p, value, floor).unwrap();
    (p, s)
}
#[test]
fn w10_order3_full_dynamic_im_gamma_cubic_oracle_and_f03_baseline_kink() {
    use ql_portfolio::*;
    let (p, s) = w10_cubic_fixture(100.0);
    let times = [0.0, 1.0];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.funding_borrow_spread = 0.0;
    let t = cb_trade("base", 100.0, &p, &s);
    let model = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "equity".into(),
            risk_weight: 0.1,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let mapping = [ConvertibleImFactor::EquityLogSpot("e".into())];
    let mut margin = w8_margin_config(&model, &mapping, &times[..1], 1.0);
    margin.received.multiplier = 0.0;
    let book = prepare_convertible_netting_set_xva(std::slice::from_ref(&t), &cfg).unwrap();
    let base = book.prepare_margin_cache(&margin, &w9_risk()).unwrap();
    let request = ConvertibleGreekPreparationOrder3 {
        first_order: ConvertibleGreekPreparation {
            equity_id: "e",
            issuer_id: "i",
            scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
            responses: &[],
        },
        settlement_cash: &[],
    };
    let cache = prepare_convertible_xva_greek_cache_order3(&base, &request).unwrap();
    let spec = IncrementalConvertibleCandidateSpec {
        trade: ConvertibleNettingSetTradeSpec {
            trade_id: "new",
            ..t.clone()
        },
        ascot_risk_patches: &[],
        parameter_responses: &[],
    };
    let candidate = prepare_incremental_convertible_trade_order3(&cache, &spec, &[]).unwrap();
    let report =
        evaluate_incremental_convertible_trade_xva_order3(&cache, &candidate, 100.0, &[]).unwrap();
    close(report.d2_mva_ds02().unwrap(), 3.4557570575770966e-7, 1e-12);
    assert_eq!(report.gamma_status(), RiskChannelStatus::Smooth);
    assert!(
        report
            .gamma_standard_error
            .unwrap()
            .iter()
            .all(|v| *v == 0.0)
    );
    let old = prepare_convertible_xva_greek_cache(&base, &request.first_order).unwrap();
    let old_candidate = prepare_incremental_convertible_trade(&old, &spec).unwrap();
    assert_eq!(
        evaluate_incremental_convertible_trade_xva_with_greeks(&old, &old_candidate, 100.0, &[])
            .unwrap()
            .gamma_s0
            .status,
        RiskChannelStatus::Unavailable
    );
    for face in [0.0, -100.0, 50.0] {
        let r = evaluate_incremental_convertible_trade_xva_order3(&cache, &candidate, face, &[])
            .unwrap();
        close(
            r.d2_mva_ds02().unwrap(),
            3.4557570575770966e-7 * face / 100.0,
            1e-12,
        );
    }
    let scalar = |spot| {
        let (p, s) = w10_cubic_fixture(spot);
        let tt = ConvertibleNettingSetTradeSpec {
            prepared: &p,
            surface: &s,
            ..t.clone()
        };
        evaluate_convertible_netting_set_xva_with_mva_kva(
            &[tt],
            &cfg,
            &margin,
            &conditional_risk(vec![], false, false),
        )
        .unwrap()
        .mva
    };
    let center = scalar(100.0);
    for h in [0.1, 0.05, 0.025] {
        let fd = (scalar(100.0 + h) - 2.0 * center + scalar(100.0 - h)) / (h * h);
        close(fd, report.d2_mva_ds02().unwrap(), 1e-11);
    }
    // A baseline-only threshold kink belongs to market gamma, never face curvature.
    cfg.csa.vm_enabled = true;
    cfg.csa.threshold_receive = s.slices()[0]
        .value
        .eval_value(
            ccb::HybridCbConditionalState {
                horizon_time: 0.0,
                log_spot: 100.0_f64.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            s.slices()[0].value.event_state_key(),
        )
        .unwrap();
    margin.posted.multiplier = 0.0;
    let book = prepare_convertible_netting_set_xva(&[t], &cfg).unwrap();
    let base = book.prepare_margin_cache(&margin, &w9_risk()).unwrap();
    for order3 in [false, true] {
        let cache = if order3 {
            prepare_convertible_xva_greek_cache_order3(&base, &request).unwrap()
        } else {
            prepare_convertible_xva_greek_cache(&base, &request.first_order).unwrap()
        };
        let candidate = prepare_incremental_convertible_trade(&cache, &spec).unwrap();
        let r =
            evaluate_incremental_convertible_trade_xva_with_greeks(&cache, &candidate, 100.0, &[])
                .unwrap();
        assert_eq!(r.gamma_s0.status, RiskChannelStatus::AtKink);
        assert_eq!(r.d2_incremental_xva_dq2.status, RiskChannelStatus::Smooth);
    }
}

#[test]
fn w10_credit_native_notice_shapley_compression_capacity_and_statuses() {
    use ql_portfolio::*;
    let (p, s) = w10_cubic_fixture(100.0);
    let times = [0.0, 1.0];
    let observations = [0.0, 0.25, 0.75];
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.csa.vm_enabled = true;
    cfg.csa.threshold_receive = 50.0;
    cfg.csa.threshold_post = 50.0;
    let book = vec![cb_trade("long", 100.0, &p, &s)];
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let mut margin = w8_margin_config(&model, &mapping, &times[..1], 1.0);
    margin.posted.multiplier = 0.0;
    margin.received.multiplier = 0.0;
    let configs = [cfg.clone()];
    let margins = [margin.clone()];
    let grades = vec![vec![0, 2, 0]; cfg.evaluation_paths];
    let drivers = [ConvertibleCreditDriver {
        party: ConvertibleCreditParty::Counterparty("cp".into()),
        grade_law: ConvertibleCreditGradeLaw::External {
            grades_by_path: &grades,
        },
    }];
    let steps = [ConvertibleCsaStepDown {
        netting_set_id: "csa".into(),
        receive: Some(ConvertibleCsaThresholdSchedule {
            party: ConvertibleCreditParty::Counterparty("cp".into()),
            notice_lag_years: 0.1,
            stages: vec![ConvertibleCsaThresholdStage {
                trigger: ConvertibleCsaCreditTrigger::RatingAtOrWorse(2),
                threshold: 10.0,
            }],
        }),
        post: None,
    }];
    let ids: Vec<_> = (0..8).map(|i| format!("s{i}")).collect();
    let scenes: Vec<_> = (0..8)
        .map(|i| ConvertibleCreditStressScenario {
            scenario_id: &ids[i],
            toggle_mask: i as u8,
            observation_times: &observations,
            netting_configs: &configs,
            margin_terms: &margins,
            credit_drivers: &drivers,
            step_downs: if i & 2 != 0 { &steps } else { &[] },
        })
        .collect();
    let universe =
        prepare_convertible_credit_stress_universe(std::slice::from_ref(&book), &scenes).unwrap();
    assert!(universe.simulation_times().contains(&0.35));
    let requests: Vec<_> = (0..8)
        .map(|_| {
            vec![ConvertibleGreekPreparationOrder3 {
                first_order: ConvertibleGreekPreparation {
                    equity_id: "e",
                    issuer_id: "i",
                    scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
                    responses: &[],
                },
                settlement_cash: &[],
            }]
        })
        .collect();
    let cache = prepare_convertible_credit_stress_cache(&universe, &requests).unwrap();
    let base = evaluate_convertible_credit_stress_attribution(&cache, &[]).unwrap();
    assert_eq!(base.scenarios[2].baseline_profiles[0].times, times);
    assert_eq!(
        base.scenarios[2].baseline_profiles[0].expected_receive_threshold,
        vec![50.0, 10.0]
    );
    assert_eq!(
        base.scenarios[2].baseline_profiles[0].receive_stage_probability,
        vec![vec![0.0, 1.0]]
    );
    let original = prepare_convertible_netting_set_xva(&book, &cfg).unwrap();
    let no_trigger = original.prepare_margin_cache(&margin, &w9_risk()).unwrap();
    for (a, b) in base.scenarios[0]
        .baseline
        .components()
        .into_iter()
        .zip(no_trigger.report().values().components())
    {
        close(a, b, 1e-10);
    }
    // Repeated source legs share the original capacity; fair-price zero-movement remains admitted.
    let legs = vec![
        ConvertibleCompressionLeg {
            netting_set_id: "csa".into(),
            trade_id: "long".into(),
            face_per_lot: 50.0,
            max_removed_lots: 2,
            cash_price_per_face: 1.0,
            execution: Default::default()
        };
        2
    ];
    let weights = [("s0".into(), 1.0)];
    let request = ConvertibleCompressionRequest {
        legs: &legs,
        groups: &[],
        limits: &[],
        scenario_weights: &weights,
        max_evaluations: 9,
    };
    for budget in 1..9 {
        w11_compression_parity(
            &cache,
            &ConvertibleCompressionRequest {
                max_evaluations: budget,
                ..request
            },
        )
        .unwrap();
    }
    let unavailable = [stress_limit(
        "gamma",
        "s0",
        None,
        ConvertibleStressLimitMetric::SpotGammaTotalXva {
            equity_id: "e".into(),
        },
        Some(-1e6),
        Some(1e6),
    )];
    w11_compression_parity(
        &cache,
        &ConvertibleCompressionRequest {
            limits: &unavailable,
            ..request
        },
    )
    .unwrap();
    let wrong_time = [stress_limit(
        "native",
        "s0",
        None,
        ConvertibleStressLimitMetric::PostedIm { time: 0.5 },
        Some(0.0),
        None,
    )];
    assert!(
        w11_compression_parity(
            &cache,
            &ConvertibleCompressionRequest {
                limits: &wrong_time,
                ..request
            }
        )
        .is_err()
    );
    let solved = w11_compression_parity(&cache, &request).unwrap();
    assert_eq!(solved.status, HedgeSearchStatus::GlobalGridOptimum);
    assert_eq!(solved.evaluated_points, 9);
    assert_eq!(solved.feasible_points, 6);
    assert!(
        solved
            .selected_removed_lots
            .as_ref()
            .unwrap()
            .iter()
            .sum::<u64>()
            <= 2
    );
    solved.validate().unwrap();
    let mut bad = solved.clone();
    bad.capacity_slack_by_leg[0] += 1.0;
    assert!(bad.validate().is_err());
    // A sub-ulp second removal still settles in cash. It cannot coexist
    // with an instruction consuming the entire original face.
    for faces in [[100., 1e-16], [1e-16, 100.]] {
        let overdraw = faces.map(|face| ConvertibleUnwindInstruction {
            netting_set_id: "csa".into(),
            trade_id: "long".into(),
            signed_face_removed: face,
            settlement_cash: face,
        });
        assert!(evaluate_convertible_credit_stress_attribution(&cache, &overdraw).is_err());
    }
    // Two rounded removals can leave a strictly positive balance. Rebuild
    // the same book independently to compare values, limits and all risks.
    for second in [50., 50.0_f64.next_down()] {
        let residual = 50. - second;
        let mut split = legs.clone();
        split[1].face_per_lot = second;
        for l in &mut split {
            l.max_removed_lots = 1;
            l.cash_price_per_face = 100.;
        }
        let solved = w11_compression_parity(
            &cache,
            &ConvertibleCompressionRequest {
                legs: &split,
                ..request
            },
        )
        .unwrap();
        assert_eq!(solved.selected_removed_lots, Some(vec![1, 1]));
        assert_eq!(solved.capacity_slack_by_leg, vec![residual; 2]);
        let warm = solved.selected_stress.unwrap();
        let held = vec![cb_trade("long", residual, &p, &s)];
        let fresh = prepare_convertible_credit_stress_universe(&[held], &scenes).unwrap();
        let fresh = prepare_convertible_credit_stress_cache(&fresh, &requests).unwrap();
        let cold = evaluate_convertible_credit_stress_attribution(&fresh, &[]).unwrap();
        for (used, new) in warm.scenarios.iter().zip(&cold.scenarios) {
            assert_eq!(used.proposed, new.proposed);
            assert_eq!(used.proposed_profiles, new.proposed_profiles);
            assert_eq!(used.proposed_spot_gammas, new.proposed_spot_gammas);
            assert_eq!(used.proposed_sensitivities, new.proposed_sensitivities);
        }
    }
    let mut repriced = legs.clone();
    repriced[0].face_per_lot = 100.;
    repriced[0].cash_price_per_face = 100.;
    repriced[1].face_per_lot = 1e-16;
    repriced.iter_mut().for_each(|l| l.max_removed_lots = 1);
    for (price, expected) in [(1e19, vec![1, 0]), (1e21, vec![0, 1])] {
        repriced[1].cash_price_per_face = price;
        let mut r = w11_compression_parity(
            &cache,
            &ConvertibleCompressionRequest {
                legs: &repriced,
                ..request
            },
        )
        .unwrap();
        assert_eq!(r.feasible_points, 3);
        assert_eq!(r.selected_removed_lots, Some(expected));
        // A report cannot identify a winner beyond its evaluated prefix.
        r.evaluated_points = 1;
        r.feasible_points = 1;
        r.max_evaluations = 1;
        r.status = HedgeSearchStatus::BudgetLimitedBestFound;
        assert!(r.validate().is_err());
    }
    let impossible = [stress_limit(
        "impossible",
        "s0",
        None,
        ConvertibleStressLimitMetric::GrossFace,
        Some(101.0),
        None,
    )];
    for budget in [1, 9] {
        let result = w11_compression_parity(
            &cache,
            &ConvertibleCompressionRequest {
                limits: &impossible,
                max_evaluations: budget,
                ..request
            },
        )
        .unwrap();
        assert!(result.selected_removed_lots.is_none());
        assert_eq!(
            result.status,
            if budget == 1 {
                HedgeSearchStatus::BudgetLimitedBestFound
            } else {
                HedgeSearchStatus::InfeasibleGrid
            }
        );
    }
    let unwinds = [ConvertibleUnwindInstruction {
        netting_set_id: "csa".into(),
        trade_id: "long".into(),
        signed_face_removed: 101.0,
        settlement_cash: 101.0,
    }];
    assert!(evaluate_convertible_credit_stress_attribution(&cache, &unwinds).is_err());
    // Independent one-cell downgrade cash oracle, inclusive observation at zero.
    let instant_steps = [ConvertibleCsaStepDown {
        netting_set_id: "csa".into(),
        receive: Some(ConvertibleCsaThresholdSchedule {
            party: ConvertibleCreditParty::Counterparty("cp".into()),
            notice_lag_years: 0.0,
            stages: vec![ConvertibleCsaThresholdStage {
                trigger: ConvertibleCsaCreditTrigger::RatingAtOrWorse(2),
                threshold: 10.0,
            }],
        }),
        post: None,
    }];
    let instant_driver = [ConvertibleCreditDriver {
        party: ConvertibleCreditParty::Counterparty("cp".into()),
        grade_law: ConvertibleCreditGradeLaw::Constant(2),
    }];
    let instant_scenes: Vec<_> = (0..8)
        .map(|i| ConvertibleCreditStressScenario {
            scenario_id: &ids[i],
            toggle_mask: i as u8,
            observation_times: &[0.0],
            netting_configs: &configs,
            margin_terms: &margins,
            credit_drivers: &instant_driver,
            step_downs: if i & 2 != 0 { &instant_steps } else { &[] },
        })
        .collect();
    let u = prepare_convertible_credit_stress_universe(&[book], &instant_scenes).unwrap();
    let c = prepare_convertible_credit_stress_cache(&u, &requests).unwrap();
    let r = evaluate_convertible_credit_stress_attribution(&c, &[]).unwrap();
    close(
        r.scenarios[0].baseline_profiles[0].expected_vm_received[0],
        50.0,
        1e-10,
    );
    close(
        r.scenarios[2].baseline_profiles[0].expected_vm_received[0],
        90.0,
        1e-10,
    );
    close(
        r.scenarios[2].baseline.xva.cva - r.scenarios[0].baseline.xva.cva,
        -4.146908469092514,
        2e-12,
    );
    let mut corrupt = base.clone();
    corrupt.scenarios[1].toggle_mask = 0;
    assert!(corrupt.validate().is_err());
    let mut corrupt = base;
    corrupt.attributions[0].incremental.clean_value += 1.0;
    assert!(corrupt.validate().is_err());
}

#[test]
fn w10_responsive_root_settlement_tape_is_bound_complete_and_atomic() {
    use ql_portfolio::*;
    let (original, base_surface) = hybrid_fixture(false, true);
    let fit = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        basis_degree: 2,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(
        original.contract(),
        original.market(),
        &ccb::HwHazardCbModel {
            rate_volatility: 0.0,
            hazard_log_volatility: 0.0,
            ..Default::default()
        },
        &fit,
    )
    .unwrap();
    let times = p.times();
    let mut s = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config: fit,
            horizons: times
                .iter()
                .map(|&t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [
                        (
                            p.market().spot.ln() - 0.4 * t,
                            p.market().spot.ln() - 0.4 * t,
                        ),
                        (0.0, 0.0),
                        (0.0, 0.0),
                    ],
                    degrees: [0; 3],
                })
                .collect(),
        },
    )
    .unwrap();
    for &t in &times[..times.len() - 1] {
        let key = s
            .slices()
            .iter()
            .find(|x| x.value.horizon_time() == t)
            .unwrap()
            .value
            .event_state_key()
            .clone();
        let bounds = [(100.0_f64.ln(), 300.0_f64.ln()), (-0.1, 0.1), (-0.5, 0.5)];
        let v =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key.clone(), bounds, [1; 3], |_, _, _| 220.0)
                .unwrap();
        let floor =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key, bounds, [1; 3], |_, _, _| 90.0).unwrap();
        s = s.with_local_risk_patch(&p, v, floor).unwrap();
    }
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let trade = ConvertibleNettingSetTradeSpec {
        payoff: ConvertibleExposurePayoff::Ascot {
            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![50.0; times.len()]),
            recall_penalty_bps: 0.0,
        },
        ..cb_trade("early", 100.0, &p, &s)
    };
    let owner = prepare_convertible_netting_set_xva(std::slice::from_ref(&trade), &cfg).unwrap();
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let margin = w8_margin_config(
        &model,
        &mapping,
        &times[..times.len() - 1],
        *times.last().unwrap(),
    );
    let base = owner.prepare_margin_cache(&margin, &w9_risk()).unwrap();
    let maps: Vec<_> = s
        .slices()
        .iter()
        .take(times.len() - 1)
        .map(|s| {
            ccb::HybridCbCoefficientResponsePatch::from_analytic_response(&s.value, |_, _, _| 0.0)
                .unwrap()
        })
        .collect();
    let factors = [
        NettingXvaRiskFactor::EquityFlatVolatility {
            equity_id: "e".into(),
        },
        NettingXvaRiskFactor::DomesticParallelZeroRate,
        NettingXvaRiskFactor::IssuerParallelHazard {
            issuer_id: "i".into(),
        },
    ];
    let responses: Vec<_> = maps
        .iter()
        .flat_map(|patch| {
            factors
                .iter()
                .cloned()
                .map(move |factor| ConvertibleParameterResponsePatch {
                    trade_id: "early",
                    factor,
                    patch,
                })
        })
        .collect();
    let request = ConvertibleGreekPreparation {
        equity_id: "e",
        issuer_id: "i",
        scope: ConvertibleGreekScope::ParameterResponsiveFrozenActions,
        responses: &responses,
    };
    assert!(prepare_convertible_xva_greek_cache(&base, &request).is_err());
    let binding = base.report().xva_risk.trade_bindings[0].clone();
    let paths = vec![
        vec![ConvertibleSettlementCashJet {
            simulation_node: 0,
            payment_ordinal: 0,
            event_state_key: s.slices()[0].value.event_state_key().clone(),
            kind: ConvertibleSettlementCashKind::EarlyAscotExercise,
            undiscounted_cash: 170.0,
            spatial_gradient: [0.0; 3],
            spatial_hessian_upper: [0.0; 6],
            parameter_tangents: factors
                .iter()
                .cloned()
                .map(|factor| ConvertibleCashParameterTangent {
                    fixed_state_partial: if factor == NettingXvaRiskFactor::DomesticParallelZeroRate
                    {
                        -2.0
                    } else {
                        0.0
                    },
                    factor,
                    fixed_state_partial_gradient: [0.0; 3],
                    source: ParameterResponseSource::AnalyticCoefficientTangents
                })
                .collect(),
            status: RiskChannelStatus::Smooth
        }];
        cfg.evaluation_paths
    ];
    let tape = [ConvertibleSettlementCashTape {
        binding: &binding,
        paths: &paths,
    }];
    let spot_risk = frozen_risk(vec![NettingXvaRiskFactor::LogSpot {
        equity_id: "e".into(),
    }]);
    let spot_base = owner.prepare_margin_cache(&margin, &spot_risk).unwrap();
    assert!(
        prepare_convertible_spot_block_cache(
            &spot_base,
            &ConvertibleSpotBlockPreparation {
                equity_ids: ["e"],
                settlement_cash: &tape
            }
        )
        .is_err()
    );
    let mut spatial_paths = paths.clone();
    for row in spatial_paths.iter_mut().flatten() {
        row.parameter_tangents.clear();
    }
    let spatial_tape = [ConvertibleSettlementCashTape {
        binding: &binding,
        paths: &spatial_paths,
    }];
    let spot_cache = prepare_convertible_spot_block_cache(
        &spot_base,
        &ConvertibleSpotBlockPreparation {
            equity_ids: ["e"],
            settlement_cash: &spatial_tape,
        },
    )
    .unwrap();
    let spot_report = evaluate_convertible_spot_block(&spot_cache, &[]).unwrap();
    close(spot_report.proposed.values.clean_value, 170.0, 1e-10);
    close(spot_report.proposed.values.xva.im_funding_cost, 0.0, 1e-12);
    close(
        spot_report.proposed.gammas[0][0]
            .derivative
            .unwrap()
            .clean_value,
        0.0,
        1e-12,
    );
    let cache = prepare_convertible_xva_greek_cache_order3(
        &base,
        &ConvertibleGreekPreparationOrder3 {
            first_order: request,
            settlement_cash: &tape,
        },
    )
    .unwrap();
    let candidate = prepare_incremental_convertible_trade_order3(
        &cache,
        &IncrementalConvertibleCandidateSpec {
            trade,
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
        &[],
    )
    .unwrap();
    let r =
        evaluate_incremental_convertible_trade_xva_order3(&cache, &candidate, 100.0, &[]).unwrap();
    close(r.greeks.quote.incremental.clean_value, 170.0, 1e-10);
    close(
        r.greeks.dv01_r0.derivative.unwrap().clean_value,
        -0.0002,
        1e-12,
    );
    close(
        r.greeks.delta_s0.derivative.unwrap().clean_value,
        0.0,
        1e-12,
    );
    close(
        r.greeks.gamma_s0.derivative.unwrap().clean_value,
        0.0,
        1e-12,
    );
    close(r.greeks.quote.incremental.xva.im_funding_cost, 0.0, 1e-12);
    for case in 0..5 {
        let mut bad = paths.clone();
        match case {
            0 => bad[0][0].undiscounted_cash += 1.0,
            1 => bad[0][0].simulation_node = 1,
            2 => {
                bad[0][0].parameter_tangents.pop();
            }
            3 => {
                let row = bad[0][0].clone();
                bad[0].push(row);
            }
            _ => bad[0][0].spatial_gradient[0] = f64::NAN,
        };
        let t = [ConvertibleSettlementCashTape {
            binding: &binding,
            paths: &bad,
        }];
        let req = ConvertibleGreekPreparationOrder3 {
            first_order: ConvertibleGreekPreparation {
                equity_id: "e",
                issuer_id: "i",
                scope: ConvertibleGreekScope::ParameterResponsiveFrozenActions,
                responses: &responses,
            },
            settlement_cash: &t,
        };
        assert!(prepare_convertible_xva_greek_cache_order3(&base, &req).is_err());
    }
    assert_eq!(
        base.report().values().clean_value,
        cache.report().values().clean_value
    );
    assert_eq!(base_surface.slices()[0].value.horizon_time(), 0.0);
}

fn w11_compression_parity(
    cache: &ql_portfolio::PreparedConvertibleCreditStressCache<'_, '_>,
    request: &ql_portfolio::ConvertibleCompressionRequest<'_>,
) -> Result<ql_portfolio::ConvertibleCompressionReport, ql_portfolio::AscotXvaError> {
    use ql_portfolio::*;
    let reference = solve_convertible_portfolio_compression_and_unwind(cache, request);
    let optimized = prepare_convertible_compression_grid(cache, request)
        .and_then(|g| solve_convertible_compression_grid_exact(&g));
    match (&reference, &optimized) {
        (Ok(a), Ok(b)) => {
            let normalize = |mut r: ConvertibleCompressionReport| {
                assert_eq!(r.work.incumbent_queries, 0);
                assert_eq!(r.work.new_outer_paths, 0);
                assert_eq!(r.work.bumped_full_evaluations, 0);
                r.work = Default::default();
                if let Some(s) = &mut r.selected_stress {
                    s.work = Default::default();
                }
                r
            };
            w11_assert_bits(&normalize(a.clone()), &normalize(b.clone()));
            if let Some(selected) = &b.selected_stress {
                let mut uncached =
                    evaluate_convertible_credit_stress_attribution(cache, &b.selected_unwinds)
                        .unwrap();
                let mut selected = selected.clone();
                uncached.work = Default::default();
                selected.work = Default::default();
                w11_assert_bits(&selected, &uncached);
            }
        }
        _ => assert_eq!(reference, optimized),
    }
    reference
}
fn w11_assert_bits(a: &impl std::fmt::Debug, b: &impl std::fmt::Debug) {
    // Derived Debug is lossless for these finite public reports and includes every
    // field. Compare metadata verbatim and round-trip every numeric token to bits.
    let (a, b) = (format!("{a:?}"), format!("{b:?}"));
    assert!(
        a == b,
        "complete report metadata/numeric representation differs"
    );
    let split = |c: char| c.is_whitespace() || "[](),:{}".contains(c);
    let a: Vec<_> = a.split(split).collect();
    let b: Vec<_> = b.split(split).collect();
    assert_eq!(a.len(), b.len());
    for (a, b) in a.into_iter().zip(b) {
        match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(a), Ok(b)) => assert_eq!(a.to_bits(), b.to_bits(), "{a} != {b}"),
            _ => assert_eq!(a, b),
        }
    }
}

fn w11_spot_fixture(
    spot: f64,
    anchor: f64,
    coefficients: [f64; 3],
    times: &[f64],
    dividend: f64,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    w13_maturity_fixture(spot, anchor, coefficients, times, dividend, 365, 0.)
}

#[test]
fn w11_two_equity_spot_hessian_analytic_bumps_and_single_lane_bits() {
    use ql_portfolio::*;
    let times = [0.0, 1.0];
    let factors = netting_factors(&[("i", "e"), ("j", "a")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.conditional_lsmc.steps_per_year = 10;
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::EquityLogSpot("a".into()),
    ];
    let model = ccb::CheckedSensitivityImModel::new(
        (0..2)
            .map(|i| ccb::SensitivityImFactor {
                id: i.to_string(),
                risk_weight: 0.1,
                concentration_threshold: None,
            })
            .collect(),
        &[vec![1.0, 0.0], vec![0.0, 1.0]],
    )
    .unwrap();
    let mut margin = w8_margin_config(&model, &mapping, &times[..1], 1.0);
    margin.received.multiplier = 0.0;
    let risk = frozen_risk(vec![
        NettingXvaRiskFactor::LogSpot {
            equity_id: "e".into(),
        },
        NettingXvaRiskFactor::LogSpot {
            equity_id: "a".into(),
        },
    ]);
    let (p1, s1) = w11_spot_fixture(100.0, 100.0, [3.0, 2.0, 1.0], &times, 0.0);
    let (p2, s2) = w11_spot_fixture(200.0, 200.0, [4.0, 2.5, 2.0], &times, 0.0);
    fn trade<'a>(
        id: &'a str,
        e: &'a str,
        i: &'a str,
        p: &'a ccb::PreparedHybridCbModel,
        s: &'a ccb::HybridCbChebyshevSurface,
    ) -> ConvertibleNettingSetTradeSpec<'a> {
        cb_trade_ids(id, i, e, 100.0, p, s)
    }
    let trades = [
        trade("one", "e", "i", &p1, &s1),
        trade("two", "a", "j", &p2, &s2),
    ];
    let owner = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
    let base = owner.prepare_margin_cache(&margin, &risk).unwrap();
    let cache = prepare_convertible_spot_block_cache(
        &base,
        &ConvertibleSpotBlockPreparation {
            equity_ids: ["e", "a"],
            settlement_cash: &[],
        },
    )
    .unwrap();
    let r = evaluate_convertible_spot_block(&cache, &[]).unwrap();
    for (i, j, expected) in [
        (0, 0, 5.612149461505202e-7),
        (0, 1, -1.6587633876370058e-7),
        (1, 0, -1.6587633876370058e-7),
        (1, 1, 3.196575278258813e-7),
    ] {
        let channel = &r.proposed.gammas[i][j];
        assert_eq!(channel.status, RiskChannelStatus::Smooth);
        close(
            channel.derivative.unwrap().xva.im_funding_cost,
            expected,
            1e-16,
        );
    }
    w11_assert_bits(&r.proposed.gammas[0][1], &r.proposed.gammas[1][0]);
    let scalar = |spots: [f64; 2]| {
        let (p, s) = w11_spot_fixture(spots[0], 100.0, [3.0, 2.0, 1.0], &times, 0.0);
        let (q, t) = w11_spot_fixture(spots[1], 200.0, [4.0, 2.5, 2.0], &times, 0.0);
        evaluate_convertible_netting_set_xva_with_mva_kva(
            &[
                trade("one", "e", "i", &p, &s),
                trade("two", "a", "j", &q, &t),
            ],
            &cfg,
            &margin,
            &NettingXvaRiskConfig {
                factors: vec![],
                ..risk.clone()
            },
        )
        .unwrap()
        .mva
    };
    let mut errors = Vec::new();
    for h in [0.4, 0.2, 0.1] {
        let cross = (scalar([100.0 + h, 200.0 + h])
            - scalar([100.0 + h, 200.0 - h])
            - scalar([100.0 - h, 200.0 + h])
            + scalar([100.0 - h, 200.0 - h]))
            / (4.0 * h * h);
        errors.push((cross + 1.6587633876370058e-7).abs());
    }
    assert!(errors[2] < errors[0] && errors[2] < 2e-12, "{errors:?}");
    // The one-lane path must preserve first-order subtraction/division/reduction ordering.
    let one_risk = NettingXvaRiskConfig {
        factors: vec![risk.factors[0].clone()],
        ..risk.clone()
    };
    let base = owner.prepare_margin_cache(&margin, &one_risk).unwrap();
    let block = prepare_convertible_spot_block_cache(
        &base,
        &ConvertibleSpotBlockPreparation {
            equity_ids: ["e"],
            settlement_cash: &[],
        },
    )
    .unwrap();
    let old = prepare_convertible_xva_greek_cache_order3(
        &base,
        &ConvertibleGreekPreparationOrder3 {
            first_order: ConvertibleGreekPreparation {
                equity_id: "e",
                issuer_id: "i",
                scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
                responses: &[],
            },
            settlement_cash: &[],
        },
    )
    .unwrap();
    let candidate = prepare_incremental_convertible_trade_order3(
        &old,
        &IncrementalConvertibleCandidateSpec {
            trade: ConvertibleNettingSetTradeSpec {
                trade_id: "new",
                ..trades[0].clone()
            },
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
        &[],
    )
    .unwrap();
    for face in [0.0, 25.0, 100.0] {
        let r = evaluate_convertible_spot_block(
            &block,
            &[ConvertibleUnwindInstruction {
                netting_set_id: "csa".into(),
                trade_id: "one".into(),
                signed_face_removed: face,
                settlement_cash: face,
            }],
        )
        .unwrap();
        let old = evaluate_incremental_convertible_trade_xva_order3(&old, &candidate, -face, &[])
            .unwrap();
        w11_assert_bits(&r.proposed.values, &old.greeks.quote.augmented);
        w11_assert_bits(&r.incremental.values, &old.greeks.quote.incremental);
        w11_assert_bits(&r.incremental.deltas[0], &old.greeks.delta_s0);
        w11_assert_bits(&r.incremental.gammas[0][0], &old.greeks.gamma_s0);
        w11_assert_bits(&r.gamma_standard_errors[0][0], &old.gamma_standard_error);
    }
    assert!(
        prepare_convertible_spot_block_cache(
            &base,
            &ConvertibleSpotBlockPreparation {
                equity_ids: ["unknown"],
                settlement_cash: &[]
            }
        )
        .is_err()
    );
    assert!(
        prepare_convertible_spot_block_cache(
            &base,
            &ConvertibleSpotBlockPreparation {
                equity_ids: ["e", "e"],
                settlement_cash: &[]
            }
        )
        .is_err()
    );
    assert!(
        prepare_convertible_spot_block_cache(
            &base,
            &ConvertibleSpotBlockPreparation {
                equity_ids: [],
                settlement_cash: &[]
            }
        )
        .is_err()
    );
    assert!(
        prepare_convertible_spot_block_cache(
            &base,
            &ConvertibleSpotBlockPreparation {
                equity_ids: ["e"; 9],
                settlement_cash: &[]
            }
        )
        .is_err()
    );
}

#[test]
fn w11_notice_native_day_counts_and_exact_face_conservation() {
    use ql_portfolio::*;
    let times = [0.0, 219.0 / 365.0, 1.0];
    let (p, s) = w11_spot_fixture(100.0, 100.0, [3.0, 2.0, 1.0], &times, 0.0);
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.conditional_lsmc.steps_per_year = 10;
    cfg.csa.vm_enabled = true;
    cfg.csa.threshold_receive = 50.0;
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], 1.0);
    margin.posted.multiplier = 0.0;
    margin.received.multiplier = 0.0;
    let trade = |id, face| cb_trade(id, face, &p, &s);
    let configs = [cfg];
    let margins = [margin];
    let observations = [73.0 / 365.0];
    let drivers = [ConvertibleCreditDriver {
        party: ConvertibleCreditParty::Counterparty("cp".into()),
        grade_law: ConvertibleCreditGradeLaw::Constant(2),
    }];
    let ids: Vec<_> = (0..8).map(|i| format!("s{i}")).collect();
    for lag in [
        146.0 / 365.0,
        146.0 / 365.0 + 1e-9,
        146.0 / 365.0 - 1e-9,
        147.0 / 365.0,
    ] {
        let steps = [ConvertibleCsaStepDown {
            netting_set_id: "csa".into(),
            receive: Some(ConvertibleCsaThresholdSchedule {
                party: ConvertibleCreditParty::Counterparty("cp".into()),
                notice_lag_years: lag,
                stages: vec![ConvertibleCsaThresholdStage {
                    trigger: ConvertibleCsaCreditTrigger::RatingAtOrWorse(2),
                    threshold: 10.0,
                }],
            }),
            post: None,
        }];
        let mut scenes: Vec<_> = (0..8)
            .map(|i| ConvertibleCreditStressScenario {
                scenario_id: &ids[i],
                toggle_mask: i as u8,
                observation_times: &observations,
                netting_configs: &configs,
                margin_terms: &margins,
                credit_drivers: &drivers,
                step_downs: if i & 2 != 0 { &steps } else { &[] },
            })
            .collect();
        scenes.reverse();
        let universe =
            prepare_convertible_credit_stress_universe(&[vec![trade("one", 100.0)]], &scenes)
                .unwrap();
        let requests: Vec<_> = (0..8)
            .map(|_| {
                vec![ConvertibleGreekPreparationOrder3 {
                    first_order: ConvertibleGreekPreparation {
                        equity_id: "e",
                        issuer_id: "i",
                        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
                        responses: &[],
                    },
                    settlement_cash: &[],
                }]
            })
            .collect();
        let cache = prepare_convertible_credit_stress_cache(&universe, &requests).unwrap();
        let r = evaluate_convertible_credit_stress_attribution(&cache, &[]).unwrap();
        let on_call = lag <= 146.0 / 365.0;
        assert_eq!(
            r.scenarios[2].baseline_profiles[0].expected_receive_threshold,
            vec![50.0, if on_call { 10.0 } else { 50.0 }, 10.0]
        );
        close(
            r.scenarios[2].baseline.xva.cva,
            if on_call {
                3.6724037346927756
            } else {
                5.183635586365634
            },
            1e-12,
        );
    }
    // Both exact-zero and genuine unit residual, independent of enumeration order.
    for faces in [[10.0, 20.0, -30.0], [1e16, 1.0, -1e16]] {
        let scenes: Vec<_> = (0..8)
            .map(|i| ConvertibleCreditStressScenario {
                scenario_id: &ids[i],
                toggle_mask: i as u8,
                observation_times: &[],
                netting_configs: &configs,
                margin_terms: &margins,
                credit_drivers: &[],
                step_downs: &[],
            })
            .collect();
        let book: Vec<_> = faces
            .iter()
            .enumerate()
            .map(|(i, &face)| trade(["a", "b", "c"][i], face))
            .collect();
        let universe = prepare_convertible_credit_stress_universe(&[book], &scenes).unwrap();
        let requests: Vec<_> = (0..8)
            .map(|_| {
                vec![ConvertibleGreekPreparationOrder3 {
                    first_order: ConvertibleGreekPreparation {
                        equity_id: "e",
                        issuer_id: "i",
                        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
                        responses: &[],
                    },
                    settlement_cash: &[],
                }]
            })
            .collect();
        let cache = prepare_convertible_credit_stress_cache(&universe, &requests).unwrap();
        let legs: Vec<_> = faces
            .iter()
            .enumerate()
            .map(|(i, face)| ConvertibleCompressionLeg {
                netting_set_id: "csa".into(),
                trade_id: ["a", "b", "c"][i].into(),
                face_per_lot: face.abs(),
                max_removed_lots: 1,
                cash_price_per_face: 1.0,
                execution: Default::default(),
            })
            .collect();
        let limit = [stress_limit(
            "flat",
            "s0",
            None,
            ConvertibleStressLimitMetric::GrossFace,
            None,
            Some(0.0),
        )];
        let weights = [("s0".into(), 1.0)];
        for order in [
            vec![0, 1, 2],
            vec![0, 2, 1],
            vec![1, 0, 2],
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![2, 1, 0],
        ] {
            let groups = [ConvertibleCompressionGroup {
                id: "exact".into(),
                leg_indices: order,
                preserve_net_claim: true,
            }];
            let r = w11_compression_parity(
                &cache,
                &ConvertibleCompressionRequest {
                    legs: &legs,
                    groups: &groups,
                    limits: &limit,
                    scenario_weights: &weights,
                    max_evaluations: 8,
                },
            )
            .unwrap();
            assert_eq!(
                r.status,
                if faces[0] == 10.0 {
                    HedgeSearchStatus::GlobalGridOptimum
                } else {
                    HedgeSearchStatus::InfeasibleGrid
                }
            );
            if faces[0] == 10.0 {
                assert_eq!(r.selected_removed_lots, Some(vec![1, 1, 1]));
                r.validate().unwrap();
            }
        }
    }
}

#[test]
fn w11_dividend_spot_pullback_and_cached_remaining_book() {
    use ql_portfolio::*;
    let times = [0.0, 0.6, 1.0];
    let (p, s) = w11_spot_fixture(100.0, 100.0, [3.0, 2.0, 1.0], &times, 10.0);
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.conditional_lsmc.steps_per_year = 10;
    cfg.csa.opening_vm_received = 7.0;
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let trade = cb_trade("one", 100.0, &p, &s);
    let model = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "e".into(),
            risk_weight: 0.1,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let mapping = [ConvertibleImFactor::EquityLogSpot("e".into())];
    let mut margin = w8_margin_config(&model, &mapping, &times[..2], 1.0);
    margin.received.multiplier = 0.0;
    let risk = frozen_risk(vec![NettingXvaRiskFactor::LogSpot {
        equity_id: "e".into(),
    }]);
    let owner = prepare_convertible_netting_set_xva(std::slice::from_ref(&trade), &cfg).unwrap();
    let base = owner.prepare_margin_cache(&margin, &risk).unwrap();
    let cache = prepare_convertible_spot_block_cache(
        &base,
        &ConvertibleSpotBlockPreparation {
            equity_ids: ["e"],
            settlement_cash: &[],
        },
    )
    .unwrap();
    let r = evaluate_convertible_spot_block(&cache, &[]).unwrap();
    let q = 0.9_f64.ln();
    let j = 100.0 / 90.0;
    let k = -1000.0 / (90.0 * 90.0);
    let h = 4.0 + 6.0 * q;
    let a0 = 0.02 * (-(-0.18_f64).exp_m1()) / 0.3;
    let a1 = 0.02 * ((-0.18_f64).exp() - (-0.3_f64).exp()) / 0.3;
    let expected = 0.1 * (a0 * (6.0 - 4.0) + a1 * (6.0 * j * j + h * k - h * j)) / 10000.0;
    close(
        r.proposed.gammas[0][0]
            .derivative
            .unwrap()
            .xva
            .im_funding_cost,
        expected,
        1e-16,
    );
    for (first, second) in [
        (25., 0.),
        (100., 0.),
        (50., 50.),
        (50., 50.0_f64.next_down()),
    ] {
        let remaining = (100. - first) - second;
        let warm = evaluate_convertible_spot_block(
            &cache,
            &[first, second].map(|face| ConvertibleUnwindInstruction {
                netting_set_id: "csa".into(),
                trade_id: "one".into(),
                signed_face_removed: face,
                settlement_cash: face,
            }),
        )
        .unwrap();
        let cold = prepare_convertible_netting_set_xva(
            &[ConvertibleNettingSetTradeSpec {
                signed_face_notional: remaining,
                ..trade.clone()
            }],
            &cfg,
        )
        .unwrap();
        let cold = cold.prepare_margin_cache(&margin, &risk).unwrap();
        let cold = prepare_convertible_spot_block_cache(
            &cold,
            &ConvertibleSpotBlockPreparation {
                equity_ids: ["e"],
                settlement_cash: &[],
            },
        )
        .unwrap();
        let cold = evaluate_convertible_spot_block(&cold, &[]).unwrap();
        assert_eq!(warm.proposed, cold.proposed);
    }
}

#[test]
fn w11_score_first_retains_losing_unrequested_gamma_overflow() {
    use ql_portfolio::*;
    let times = [0.0, 1.0];
    let (p, s) = w11_spot_fixture(1e-160, 1e-160, [3.0, 2.0, 1.0], &times, 0.0);
    let f = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &f);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.conditional_lsmc.steps_per_year = 10;
    let model = w8_im_model(None);
    let mapping = w9_mapping();
    let margin = w8_margin_config(&model, &mapping, &times[..1], 1.0);
    let configs = [cfg];
    let margins = [margin];
    let ids: Vec<_> = (0..8).map(|i| format!("s{i}")).collect();
    let scenes: Vec<_> = (0..8)
        .map(|i| ConvertibleCreditStressScenario {
            scenario_id: &ids[i],
            toggle_mask: i as u8,
            observation_times: &[],
            netting_configs: &configs,
            margin_terms: &margins,
            credit_drivers: &[],
            step_downs: &[],
        })
        .collect();
    let book: Vec<_> = [("long", 100.0), ("short", -100.0)]
        .into_iter()
        .map(|(id, face)| cb_trade(id, face, &p, &s))
        .collect();
    let universe = prepare_convertible_credit_stress_universe(&[book], &scenes).unwrap();
    let requests: Vec<_> = (0..8)
        .map(|_| {
            vec![ConvertibleGreekPreparationOrder3 {
                first_order: ConvertibleGreekPreparation {
                    equity_id: "e",
                    issuer_id: "i",
                    scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
                    responses: &[],
                },
                settlement_cash: &[],
            }]
        })
        .collect();
    let cache = prepare_convertible_credit_stress_cache(&universe, &requests).unwrap();
    let legs = [ConvertibleCompressionLeg {
        netting_set_id: "csa".into(),
        trade_id: "long".into(),
        face_per_lot: 50.0,
        max_removed_lots: 1,
        cash_price_per_face: 0.0,
        execution: Default::default(),
    }];
    let limits = [stress_limit(
        "impossible",
        "s0",
        None,
        ConvertibleStressLimitMetric::GrossFace,
        None,
        Some(0.0),
    )];
    let weights = [("s0".into(), 1.0)];
    let r = w11_compression_parity(
        &cache,
        &ConvertibleCompressionRequest {
            legs: &legs,
            groups: &[],
            limits: &limits,
            scenario_weights: &weights,
            max_evaluations: 2,
        },
    );
    assert_eq!(
        r.unwrap_err(),
        AscotXvaError::InvalidInput("invalid stress gamma")
    );
}

#[test]
fn w12_equity_slices_agree_with_w11_and_native_spot_bumps() {
    use ql_portfolio::*;
    let times = [0.0, 0.6, 1.0];
    let factors = netting_factors(&[("i", "e"), ("j", "a")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.conditional_lsmc.steps_per_year = 10;
    let model = ccb::CheckedSensitivityImModel::new(
        ["e", "a"]
            .map(|id| ccb::SensitivityImFactor {
                id: id.into(),
                risk_weight: 0.1,
                concentration_threshold: None,
            })
            .to_vec(),
        &[vec![1.0, 0.2], vec![0.2, 1.0]],
    )
    .unwrap();
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::EquityLogSpot("a".into()),
    ];
    let im_mapping = [
        ConvertibleImFactorMapping::EquityLogSpot("e".into()),
        ConvertibleImFactorMapping::EquityLogSpot("a".into()),
    ];
    let margin = w8_margin_config(&model, &mapping, &times[..2], 1.0);
    let evaluate = |spots: [f64; 2], check_old: bool| {
        let (p, s) = w11_spot_fixture(spots[0], 100.0, [3.0, 2.0, 1.0], &times, 2.0);
        let (q, t) = w11_spot_fixture(spots[1], 200.0, [4.0, 2.5, 2.0], &times, 3.0);
        let trades = [
            cb_trade("one", 100.0, &p, &s),
            cb_trade_ids("two", "j", "a", 100.0, &q, &t),
        ];
        let owner = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
        let cache = prepare_convertible_cross_factor_curvature(
            &owner,
            &ConvertibleCrossFactorPreparation {
                factors: [
                    ConvertibleCrossFactor::EquitySpot {
                        equity_id: "e".into(),
                    },
                    ConvertibleCrossFactor::EquitySpot {
                        equity_id: "a".into(),
                    },
                ],
                scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                margin: margin.clone(),
                im_mapping: &im_mapping,
                settlement_cash: &[],
            },
        )
        .unwrap();
        let r = evaluate_convertible_cross_factor_curvature(&cache).unwrap();
        if check_old {
            let risk = frozen_risk(vec![
                NettingXvaRiskFactor::LogSpot {
                    equity_id: "e".into(),
                },
                NettingXvaRiskFactor::LogSpot {
                    equity_id: "a".into(),
                },
            ]);
            let base = owner.prepare_margin_cache(&margin, &risk).unwrap();
            let block = prepare_convertible_spot_block_cache(
                &base,
                &ConvertibleSpotBlockPreparation {
                    equity_ids: ["e", "a"],
                    settlement_cash: &[],
                },
            )
            .unwrap();
            let old = evaluate_convertible_spot_block(&block, &[]).unwrap();
            let mut residual = 0.0_f64;
            for (k, channel) in r.channels.iter().enumerate() {
                residual = residual.max((channel.val - old.proposed.values.components()[k]).abs());
                for i in 0..2 {
                    residual = residual.max(
                        (channel.d1[i]
                            - old.proposed.deltas[i].derivative.unwrap().components()[k])
                            .abs(),
                    );
                    for j in 0..2 {
                        residual = residual.max(
                            (channel.d2[i][j]
                                - old.proposed.gammas[i][j].derivative.unwrap().components()[k])
                                .abs(),
                        );
                    }
                }
            }
            eprintln!("W12/W11 two-equity dividend max_abs={residual:.17e}");
            assert!(residual < 1e-10);
            let one = prepare_convertible_cross_factor_curvature(
                &owner,
                &ConvertibleCrossFactorPreparation {
                    factors: [ConvertibleCrossFactor::EquitySpot {
                        equity_id: "e".into(),
                    }],
                    scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                    margin: margin.clone(),
                    im_mapping: &im_mapping,
                    settlement_cash: &[],
                },
            )
            .unwrap();
            let one = evaluate_convertible_cross_factor_curvature(&one).unwrap();
            for k in 0..10 {
                close(one.channels[k].d1[0], r.channels[k].d1[0], 1e-12);
                close(one.channels[k].d2[0][0], r.channels[k].d2[0][0], 1e-12);
            }
        }
        r
    };
    let r = evaluate([100.0, 200.0], true);
    let mut errors = Vec::new();
    for h in [0.4, 0.2, 0.1] {
        let v = |a, b| evaluate([100.0 + a * h, 200.0 + b * h], false).channels[4].val;
        let fd = (v(1.0, 1.0) - v(1.0, -1.0) - v(-1.0, 1.0) + v(-1.0, -1.0)) / (4.0 * h * h);
        errors.push((fd - r.channels[4].d2[0][1]).abs());
    }
    eprintln!("W12 native spot mixed MVA bump ladder errors={errors:?}");
    assert!(errors[2] < errors[0] && errors[2] < 1e-10);
}

#[test]
fn w12_twelve_factor_streaming_and_exact_grid_error_parity() {
    use ql_portfolio::*;
    let times = [0.0, 1.0];
    let fixtures = (0..6)
        .map(|i| w11_spot_fixture(100.0, 100.0 + i as f64, [3.0, 2.0, 1.0], &times, 0.0))
        .collect::<Vec<_>>();
    let equity = ["e0", "e1", "e2", "e3", "e4", "e5"];
    let issuer = ["i0", "i1", "i2", "i3", "i4", "i4"];
    let factor = netting_factors(&issuer.into_iter().zip(equity).collect::<Vec<_>>());
    let mut cfg = netting_config(&times, &factor);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.conditional_lsmc.steps_per_year = 10;
    cfg.evaluation_paths = 4;
    let trades = equity
        .iter()
        .enumerate()
        .map(|(i, id)| cb_trade_ids(id, issuer[i], id, 100.0, &fixtures[i].0, &fixtures[i].1))
        .collect::<Vec<_>>();
    let owner = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
    let model = w8_im_model(None);
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e0".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i0".into()),
    ];
    let im_mapping = [
        ConvertibleImFactorMapping::EquityLogSpot("e0".into()),
        ConvertibleImFactorMapping::DomesticRateState,
        ConvertibleImFactorMapping::IssuerLogHazard("i0".into()),
    ];
    let margin = w8_margin_config(&model, &mapping, &times[..1], 1.0);
    let cache = prepare_convertible_cross_factor_curvature(
        &owner,
        &ConvertibleCrossFactorPreparation {
            factors: std::array::from_fn::<_, 12, _>(|i| {
                if i < 6 {
                    ConvertibleCrossFactor::EquitySpot {
                        equity_id: equity[i].into(),
                    }
                } else if i == 6 {
                    ConvertibleCrossFactor::DomesticShortRate
                } else {
                    ConvertibleCrossFactor::IssuerLogHazard {
                        issuer_id: issuer[i - 7].into(),
                    }
                }
            }),
            scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
            margin,
            im_mapping: &im_mapping,
            settlement_cash: &[],
        },
    )
    .unwrap();
    let report = evaluate_convertible_cross_factor_curvature(&cache).unwrap();
    assert!(report.workspace_bytes <= 64 * 1024 * 1024);
    report.to_summary().validate().unwrap();
    eprintln!(
        "W12 F=12 bounded workspace={} bytes",
        report.workspace_bytes
    );
    let sets = [cache];
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: &sets,
    }];
    let hedge = ConvertibleHedgeAxisSpec {
        hedge: ConvertibleHedgeInstrumentSpec {
            id: "e".into(),
            netting_set_id: "csa".into(),
            instrument: ConvertibleCrossFactorHedgeInstrument::EquitySpotUnit {
                equity_id: "e0".into(),
            },
            purchase_cash_per_unit: 0.0,
            execution: Default::default(),
            maturity: 1.0,
            payments: vec![(1.0, 1.0)],
        },
        quantities: vec![0.0, 1.0],
    };
    let weights = [("base".into(), 1.0)];
    let solve = |axis: ConvertibleHedgeAxisSpec| {
        let hedges = [axis];
        let grid = prepare_convertible_compression_and_hedge_grid(
            &scenes,
            &ConvertibleCompressionHedgeRequest {
                compression: ConvertibleCompressionRequest {
                    legs: &[],
                    groups: &[],
                    limits: &[],
                    scenario_weights: &weights,
                    max_evaluations: 4,
                },
                hedges: &hedges,
            },
        )
        .unwrap();
        (
            solve_convertible_compression_and_hedge_exhaustive_reference(&grid),
            solve_convertible_compression_and_hedge_exact(&grid),
        )
    };
    let (a, b) = solve(hedge.clone());
    assert!(a.unwrap().financial_bits_equal(&b.unwrap()));
    let legs = [100., 1e-16].map(|face| ConvertibleCompressionLeg {
        netting_set_id: "csa".into(),
        trade_id: "e0".into(),
        face_per_lot: face,
        max_removed_lots: 1,
        cash_price_per_face: 1.,
        execution: Default::default(),
    });
    let grid = prepare_convertible_compression_and_hedge_grid(
        &scenes,
        &ConvertibleCompressionHedgeRequest {
            compression: ConvertibleCompressionRequest {
                legs: &legs,
                groups: &[],
                limits: &[],
                scenario_weights: &weights,
                max_evaluations: 4,
            },
            hedges: &[],
        },
    )
    .unwrap();
    let cold = solve_convertible_compression_and_hedge_exhaustive_reference(&grid).unwrap();
    let reused = solve_convertible_compression_and_hedge_exact(&grid).unwrap();
    assert!(cold.financial_bits_equal(&reused));
    assert_eq!(cold.feasible_points, 3);
    let mut overflowing = hedge;
    overflowing.quantities = vec![0.0, 1e308];
    let (a, b) = solve(overflowing);
    assert!(a.is_err());
    assert_eq!(a.unwrap_err(), b.unwrap_err());
}

#[test]
fn w12_joint_rate_hazard_equity_mva_psi_and_four_corner_oracles() {
    use ql_ad::{Dual2, Real};
    use ql_portfolio::*;
    let times = [0.0, 1.0];
    let (p, mut surface) = w11_spot_fixture(100.0, 100.0, [3.0, 2.0, 1.0], &times, 0.0);
    let key = surface.slices()[0].value.event_state_key().clone();
    let polynomial = |x: f64, z: f64, y: f64| {
        let x = x - 100.0_f64.ln();
        100.0
            + 3.0 * x
            + 2.0 * x * x
            + x * x * x
            + 4.0 * z
            + 3.0 * y
            + 2.0 * x * z
            + 1.5 * x * y
            + 0.8 * z * y
            + 0.5 * x * x * z
            + 0.3 * x * z * y
            + 0.2 * z * z * y
            + 0.1 * x * y * y
            + 0.3 * z * z * z
            + 0.1 * y * y * y
    };
    let bounds = [
        (100.0_f64.ln() - 0.5, 100.0_f64.ln() + 0.5),
        (-0.1, 0.1),
        (-0.5, 0.5),
    ];
    let value = ccb::fit_hybrid_cb_chebyshev_slice_3d(0.0, key.clone(), bounds, [3; 3], polynomial)
        .unwrap();
    let floor =
        ccb::fit_hybrid_cb_chebyshev_slice_3d(0.0, key, bounds, [1; 3], |_, _, _| 90.0).unwrap();
    surface = surface.with_local_risk_patch(&p, value, floor).unwrap();
    let factors = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    cfg.conditional_lsmc.steps_per_year = 10;
    let trades = [cb_trade("cb", 100.0, &p, &surface)];
    let owner = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
    let class = |id: &str, w| {
        ccb::CheckedSensitivityImModel::new(
            vec![ccb::SensitivityImFactor {
                id: id.into(),
                risk_weight: w,
                concentration_threshold: None,
            }],
            &[vec![1.0]],
        )
        .unwrap()
    };
    let model = ccb::CheckedSensitivityImModel::cross_class_with_isda_v2_6([
        class("IR", 0.01),
        class("CR", 0.2),
        class("EQ", 0.1),
    ])
    .unwrap();
    let mapping = [
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
        ConvertibleImFactor::EquityLogSpot("e".into()),
    ];
    let im_mapping = [
        ConvertibleImFactorMapping::DomesticRateState,
        ConvertibleImFactorMapping::IssuerLogHazard("i".into()),
        ConvertibleImFactorMapping::EquityLogSpot("e".into()),
    ];
    let mut margin = w8_margin_config(&model, &mapping, &times[..1], 1.0);
    margin.funding_convention = ConvertibleImFundingConvention::LeftFrozenNominal;
    let cache = prepare_convertible_cross_factor_curvature(
        &owner,
        &ConvertibleCrossFactorPreparation {
            factors: [
                ConvertibleCrossFactor::EquitySpot {
                    equity_id: "e".into(),
                },
                ConvertibleCrossFactor::DomesticShortRate,
                ConvertibleCrossFactor::IssuerLogHazard {
                    issuer_id: "i".into(),
                },
            ],
            scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
            margin,
            im_mapping: &im_mapping,
            settlement_cash: &[],
        },
    )
    .unwrap();
    let got = evaluate_convertible_cross_factor_curvature(&cache)
        .unwrap()
        .channels[4];
    fn direct<T: Real>(q: [T; 3], b: f64) -> T {
        let x = q[0].ln() - 100.0_f64.ln();
        let z = q[1];
        let y = q[2];
        let eq = (T::from_f64(3.0)
            + x * 4.0
            + x * x * 3.0
            + z * 2.0
            + y * 1.5
            + x * z
            + z * y * 0.3
            + y * y * 0.1)
            * 0.1;
        let ir = (T::from_f64(4.0)
            + x * 2.0
            + y * 0.8
            + x * x * 0.5
            + x * y * 0.3
            + z * y * 0.4
            + z * z * 0.9)
            * 0.01;
        let cr = (T::from_f64(3.0)
            + x * 1.5
            + z * 0.8
            + x * z * 0.3
            + z * z * 0.2
            + x * y * 0.2
            + y * y * 0.3)
            * 0.2;
        let im =
            (ir * ir + cr * cr + eq * eq + ir * cr * 0.08 + ir * eq * 0.14 + cr * eq * 1.4).sqrt();
        let discount = z * b + 0.3;
        im * 0.02 * (T::one() - (-discount).exp()) / discount
    }
    let b = ccb::hybrid_amc::hw_b_kernel(p.model().rate_mean_reversion, 1.0);
    let expected = direct(
        [
            Dual2::<3>::variable(100.0, 0),
            Dual2::variable(0.0, 1),
            Dual2::variable(0.0, 2),
        ],
        b,
    );
    let mut residual = (got.val - expected.val).abs();
    for i in 0..3 {
        residual = residual.max((got.d1[i] - expected.d1[i]).abs());
        for j in 0..3 {
            residual = residual.max((got.d2[i][j] - expected.d2[i][j]).abs());
        }
    }
    eprintln!("W12 joint equity/HW/log-hazard MVA independent Dual2 max_abs={residual:.17e}");
    assert!(residual < 1e-11);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let mut errors = Vec::new();
        for scale in [1.0, 0.3, 0.1] {
            let steps = [0.1, 0.001, 0.001];
            let hi = steps[i] * scale;
            let hj = steps[j] * scale;
            let f = |si, sj| {
                let mut q = [100.0, 0.0, 0.0];
                q[i] += si * hi;
                q[j] += sj * hj;
                direct(q, b)
            };
            let fd = (f(1.0, 1.0) - f(1.0, -1.0) - f(-1.0, 1.0) + f(-1.0, -1.0)) / (4.0 * hi * hj);
            errors.push((fd - got.d2[i][j]).abs());
        }
        eprintln!("W12 joint MVA ({i},{j}) FD errors={errors:?}");
        assert!(errors[2] < 1e-8 && errors[1] < errors[0]);
    }
}

#[test]
fn w12_box_quadratic_advisory_is_separate_and_exact() {
    use ql_portfolio::ConvertibleQuadraticHedgeAdvisory as Qp;
    let r = Qp::solve(
        [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]],
        [-6.0, 2.0, 0.0],
        [-1.0; 3],
        [1.0; 3],
    )
    .unwrap();
    assert_eq!(r.quantities, [1.0, -0.5, 0.0]);
    assert_eq!(r.objective, -5.5);
    assert!(
        Qp::solve(
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
            [-1.0; 3],
            [1.0; 3]
        )
        .is_err()
    );
    let flat = Qp::solve([[0.0; 3]; 3], [1.0, 0.0, -1.0], [-1.0; 3], [1.0; 3]).unwrap();
    assert_eq!(flat.objective, -2.0);
}

fn single_factor_im(id: &str) -> ccb::CheckedSensitivityImModel {
    ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: id.into(),
            risk_weight: 0.1,
            concentration_threshold: None,
        }],
        &[vec![1.]],
    )
    .unwrap()
}

fn w13_maturity_fixture(
    spot: f64,
    anchor: f64,
    coefficients: [f64; 3],
    times: &[f64],
    dividend: f64,
    maturity_days: i32,
    hazard: f64,
) -> (ccb::PreparedHybridCbModel, ccb::HybridCbChebyshevSurface) {
    let (base, _) = w8_margin_fixture(100.0, hazard, 0.0, false);
    let mut spec = base.contract().spec.spec.clone();
    spec.id = ccb::InstrumentId::new(format!("w11-{:x}", anchor.to_bits())).unwrap();
    spec.maturity_date = spec.issue_date.add_days(maturity_days);
    spec.conversion.window_start = spec.maturity_date;
    spec.conversion.window_end = spec.maturity_date;
    let calendar = if maturity_days > 365 {
        ccb::ChinaExchangeCalendar::sse_2005_2035().unwrap()
    } else {
        base.contract().calendar.clone()
    };
    let c = ccb::resolve_contract(
        spec.validate().unwrap(),
        &calendar,
        base.contract().valuation_date,
        None,
    )
    .unwrap();
    let mut market = base.market().clone();
    market.spot = spot;
    market.equity_surface.as_mut().unwrap().spot = spot;
    if dividend != 0.0 {
        market.dividends = vec![ccb::DiscreteDividend {
            date: c.valuation_date.add_days(73),
            amount: dividend,
        }];
    }
    let cfg = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 10,
        basis_degree: 2,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &market, base.model(), &cfg).unwrap();
    let mut s = ccb::fit_hybrid_cb_chebyshev_surface(
        &p,
        &ccb::HybridCbSurfaceRequest {
            config: cfg,
            horizons: times
                .iter()
                .copied()
                .map(|t| {
                    let x = (spot
                        - if t >= 0.2 {
                            dividend * (-0.2 * hazard).exp()
                        } else {
                            0.
                        })
                    .ln()
                        + hazard * t;
                    ccb::HybridCbHorizonRequest {
                        horizon_time: t,
                        bounds: [(x, x), (0., 0.), (0., 0.)],
                        degrees: [0; 3],
                    }
                })
                .collect(),
        },
    )
    .unwrap();
    for &time in &times[..times.len() - 1] {
        let key = s
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == time)
            .unwrap()
            .value
            .event_state_key()
            .clone();
        let bounds = [
            (anchor.ln() - 0.5, anchor.ln() + 0.5),
            (-0.1, 0.1),
            (-0.5, 0.5),
        ];
        let value = ccb::fit_hybrid_cb_chebyshev_slice_3d(
            time,
            key.clone(),
            bounds,
            [3, 1, 1],
            |x, _, _| {
                let x = x - anchor.ln();
                100.0 + coefficients[0] * x + coefficients[1] * x * x + coefficients[2] * x * x * x
            },
        )
        .unwrap();
        let floor =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(time, key, bounds, [1; 3], |_, _, _| 90.0)
                .unwrap();
        s = s.with_local_risk_patch(&p, value, floor).unwrap();
    }
    (p, s)
}

#[test]
fn w13_duplicate_equity_maturity_order() {
    use ql_portfolio::*;
    let end = 145. / 365.;
    let times = [0., 72. / 365., end, 219. / 365., 1.];
    let (ps, ss) = w13_maturity_fixture(100., 100., [3., 2., 1.], &times[..3], 0., 145, 0.);
    let (pl, sl) = w13_maturity_fixture(100., 100., [3., 2., 1.], &times, 0., 365, 0.);
    let factors = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &factors);
    cfg.conditional_lsmc.steps_per_year = 10;
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let model = single_factor_im("eq");
    let mapping = [ConvertibleImFactor::EquityLogSpot("e".into())];
    let im_mapping = [ConvertibleImFactorMapping::EquityLogSpot("e".into())];
    let make = |short: bool| {
        cb_trade(
            if short { "short" } else { "long" },
            100.,
            if short { &ps } else { &pl },
            if short { &ss } else { &sl },
        )
    };
    let calc = |order: [bool; 2]| {
        let ts = order.map(make);
        let o = prepare_convertible_netting_set_xva(&ts, &cfg).unwrap();
        let margin = w8_margin_config(&model, &mapping, &times[..4], 1.);
        let c = prepare_convertible_cross_factor_curvature(
            &o,
            &ConvertibleCrossFactorPreparation {
                factors: [ConvertibleCrossFactor::DomesticShortRate],
                scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                margin,
                im_mapping: &im_mapping,
                settlement_cash: &[],
            },
        )
        .unwrap();
        evaluate_convertible_cross_factor_curvature(&c)
            .unwrap()
            .channels
    };
    let a = calc([true, false]);
    let b = calc([false, true]);
    for k in [0, 2, 4, 8] {
        println!(
            "F11 channel={k} short_first={:?} long_first_oracle={:?}",
            a[k], b[k]
        );
    }

    let mut oracle = ql_ad::Dual2::<1>::from_value(0.);
    let z = ql_ad::Dual2::<1>::variable(0., 0);
    use ql_ad::Real;
    for k in 0..4 {
        let time = times[k];
        let dt = times[k + 1] - time;
        let live = if k < 2 { 2. } else { 1. };
        let x = z * time;
        let posted = (x * x * 3. + x * 4. + 3.) * (0.1 * live);
        oracle +=
            (-z * time).exp() * posted * (0.02 * (-0.3 * time).exp() * -(-0.3 * dt).exp_m1() / 0.3);
    }
    println!("F11 exact polynomial/annuity MVA oracle={oracle:?}");
    assert!((b[4].d1[0] - oracle.d1[0]).abs() < 1e-13);
    assert!((b[4].d2[0][0] - oracle.d2[0][0]).abs() < 1e-13);
    for got in [a[4], b[4]] {
        for (v, expected) in [got.val, got.d1[0], got.d2[0][0]].into_iter().zip([
            0.007430641344771293,
            0.000660896024124637,
            0.0003102711993110083,
        ]) {
            assert!((v - expected).abs() < 1e-14, "{v} != {expected}");
        }
    }
    // Equal-maturity duplicates retain the first representative and trade order.
    let mut long = make(false);
    long.trade_id = "equal-long";
    long.signed_face_notional = 50.0;
    let mut equal = long.clone();
    equal.trade_id = "equal-copy";
    for pair in [[long.clone(), equal.clone()], [equal, long]] {
        let ts = [make(true), pair[0].clone(), pair[1].clone()];
        let o = prepare_convertible_netting_set_xva(&ts, &cfg).unwrap();
        let c = prepare_convertible_cross_factor_curvature(
            &o,
            &ConvertibleCrossFactorPreparation {
                factors: [ConvertibleCrossFactor::DomesticShortRate],
                scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                margin: w8_margin_config(&model, &mapping, &times[..4], 1.0),
                im_mapping: &im_mapping,
                settlement_cash: &[],
            },
        )
        .unwrap();
        let v = evaluate_convertible_cross_factor_curvature(&c)
            .unwrap()
            .channels[4];
        for (v, e) in [v.val, v.d1[0], v.d2[0][0]].into_iter().zip([
            oracle.val,
            oracle.d1[0],
            oracle.d2[0][0],
        ]) {
            assert!((v - e).abs() < 1e-14);
        }
    }
}

#[test]
fn quote_desk_units_preserve_representable_extreme_hessians() {
    for (unit, gamma, expected) in [(1e200, 1e-300, 1e100), (1e-200, 1e300, 1e-100)] {
        let jet = ql_portfolio::ConvertibleQuoteJet {
            value: 1.0,
            gradient: vec![0.0],
            hessian: vec![vec![gamma]],
        };
        let scaled = jet.desk_units(&[unit]).unwrap();
        assert!((scaled.hessian[0][0] / expected - 1.0).abs() < 4e-16);
    }
}

fn single_payment_hedge(
    cache: &ql_portfolio::PreparedConvertibleCrossFactorCache<'_, 1>,
    instrument: ql_portfolio::ConvertibleCrossFactorHedgeInstrument,
    maturity: f64,
    quantities: Vec<f64>,
) -> Result<ql_portfolio::ConvertibleCompressionHedgeReport, ql_portfolio::AscotXvaError> {
    use ql_portfolio::*;
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: std::slice::from_ref(cache),
    }];
    let grid = prepare_convertible_compression_and_hedge_grid(
        &scenes,
        &ConvertibleCompressionHedgeRequest {
            compression: ConvertibleCompressionRequest {
                legs: &[],
                groups: &[],
                limits: &[],
                scenario_weights: &[("base".into(), 1.)],
                max_evaluations: quantities.len(),
            },
            hedges: &[ConvertibleHedgeAxisSpec {
                hedge: ConvertibleHedgeInstrumentSpec {
                    id: "h".into(),
                    netting_set_id: "csa".into(),
                    instrument,
                    purchase_cash_per_unit: 0.,
                    execution: Default::default(),
                    maturity,
                    payments: vec![(maturity, 1.)],
                },
                quantities,
            }],
        },
    )?;
    let result = solve_convertible_compression_and_hedge_exact(&grid)?;
    let reference = solve_convertible_compression_and_hedge_exhaustive_reference(&grid)?;
    assert!(result.financial_bits_equal(&reference));
    Ok(result)
}

#[test]
fn hedge_scenarios_keep_claim_identities_while_credit_changes() {
    use ql_portfolio::*;
    let times = [0., 1.];
    let (p, s) = w13_maturity_fixture(80., 80., [0.; 3], &times, 0., 365, 0.);
    let (stressed, marks) = w13_maturity_fixture(80., 80., [0.; 3], &times, 0., 365, 0.01);
    let model = single_factor_im("rates");
    let entities = [("i", "e"), ("j", "e"), ("i", "f")];
    let drivers = entities.map(|ids| netting_factors(&[ids]));
    let cfgs = drivers.each_ref().map(|driver| {
        let mut cfg = netting_config(&times, driver);
        cfg.conditional_lsmc.steps_per_year = 10;
        cfg.domain_policy = HybridAscotDomainPolicy::Reject;
        cfg
    });
    let base =
        prepare_convertible_netting_set_xva(&[cb_trade("claim", 100., &p, &s)], &cfgs[0]).unwrap();
    let setup = ConvertibleCrossFactorPreparation {
        factors: [ConvertibleCrossFactor::DomesticShortRate],
        scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
        margin: w8_margin_config(
            &model,
            &[ConvertibleImFactor::DomesticRateState],
            &times[..1],
            1.,
        ),
        im_mapping: &[ConvertibleImFactorMapping::DomesticRateState],
        settlement_cash: &[],
    };
    let base_cache = prepare_convertible_cross_factor_curvature(&base, &setup).unwrap();
    for ((issuer, equity), cfg) in entities.into_iter().zip(&cfgs) {
        let trade = cb_trade_ids("claim", issuer, equity, 100., &stressed, &marks);
        let owner = prepare_convertible_netting_set_xva(&[trade], cfg).unwrap();
        let cache = prepare_convertible_cross_factor_curvature(&owner, &setup).unwrap();
        let scenes = [("base", &base_cache), ("stress", &cache)].map(|(scenario_id, set)| {
            ConvertibleCompressionHedgeScenario {
                scenario_id,
                sets: std::slice::from_ref(set),
            }
        });
        let result = prepare_convertible_compression_and_hedge_grid(
            &scenes,
            &ConvertibleCompressionHedgeRequest {
                compression: ConvertibleCompressionRequest {
                    legs: &[],
                    groups: &[],
                    limits: &[],
                    scenario_weights: &[("base".into(), 0.5), ("stress".into(), 0.5)],
                    max_evaluations: 1,
                },
                hedges: &[],
            },
        );
        if (issuer, equity) == entities[0] {
            result.unwrap();
        } else {
            assert!(matches!(
                result,
                Err(AscotXvaError::InvalidInput(
                    "co-optimization scenario book mismatch"
                ))
            ));
        }
    }
}

#[test]
fn hedge_level_risk_and_cash_follow_the_covered_entity() {
    use ConvertibleCrossFactorHedgeInstrument::*;
    use ql_portfolio::*;
    let model = single_factor_im("factor");
    let cds = IssuerHazardCdsProxy {
        issuer_id: "i".into(),
        strike_intensity: 0.01,
        loss_given_default: 0.6,
    };
    let stock = EquitySpotUnit {
        equity_id: "e".into(),
    };
    let rate = DomesticRateSwapProxy {
        fixed_rate: 0.,
        dv01_scale: 1.,
    };
    for (hazard, days, different_issuer) in [
        (0., 365, false),
        (0.01, 365, false),
        (0.01, 365, true),
        (0.01, 1840, false),
    ] {
        let expiry = days as f64 / 365.;
        let times = [0., 145. / 365., expiry];
        let (p, s) = w13_maturity_fixture(80., 80., [0.; 3], &times, 0., days, hazard);
        let (short_p, short_s) =
            w13_maturity_fixture(80., 81., [0.; 3], &times[..2], 0., 145, hazard);
        let ids = [
            ("i", "e"),
            if different_issuer {
                ("j", "f")
            } else {
                ("i", "e")
            },
        ];
        let factors = netting_factors(&ids);
        let mut cfg = netting_config(&times, &factors);
        cfg.domain_policy = HybridAscotDomainPolicy::Reject;
        cfg.conditional_lsmc.steps_per_year = 10;
        cfg.csa.margin_period_of_risk_steps = 1;
        cfg.exposure_horizon_count = 2;
        let mut trades = [
            cb_trade("short", 100., &short_p, &short_s),
            cb_trade_ids("long", ids[1].0, ids[1].1, 100., &p, &s),
        ];
        for _ in 0..2 {
            let owner = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
            let (mapping, im) = if hazard == 0. {
                (
                    ConvertibleImFactor::IssuerLogHazard("i".into()),
                    ConvertibleImFactorMapping::IssuerHazardIntensity("i".into()),
                )
            } else {
                (
                    ConvertibleImFactor::EquityLogSpot("e".into()),
                    ConvertibleImFactorMapping::EquitySpotDelta("e".into()),
                )
            };
            let cache = prepare_convertible_cross_factor_curvature(
                &owner,
                &ConvertibleCrossFactorPreparation {
                    factors: [ConvertibleCrossFactor::DomesticShortRate],
                    scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                    margin: w8_margin_config(&model, &[mapping], &times[..1], times[1]),
                    im_mapping: &[im],
                    settlement_cash: &[],
                },
            )
            .unwrap();
            let solve = |h, qs| single_payment_hedge(&cache, h, expiry, qs);
            if different_issuer {
                for h in [stock.clone(), cds.clone()] {
                    assert!(matches!(
                        solve(h, vec![1.]),
                        Err(AscotXvaError::InvalidInput(
                            "hedge exceeds prepared entity horizon"
                        ))
                    ));
                }
                solve(rate.clone(), vec![1.]).unwrap();
            } else if hazard == 0. {
                for h in [stock.clone(), rate.clone()] {
                    solve(h, vec![0., 1., -1.]).unwrap();
                }
                for q in [0_f64, 1., -1.] {
                    let result = solve(cds.clone(), vec![q]).unwrap();
                    let winner = &result.winner[0];
                    close(winner.expected_posted_im[0], 0.1 * 0.6 * q.abs(), 1e-12);
                    close(winner.values[7], 200. - 0.01 * 0.6 * q, 1e-10);
                }
            } else {
                // A constant intensity equal to the strike makes every
                // mark and the final MPOR payment zero. The first lot wins.
                let result = solve(cds.clone(), vec![0., 1., -1.]).unwrap();
                assert_eq!(result.selected_hedge_quantities, [0.]);
                for c in result.candidates {
                    close(c.objective, result.objective.unwrap(), 1e-12);
                }
            }
            trades.reverse();
        }
    }
}

#[test]
fn quote_forward_after_full_equity_default_keeps_cash_and_zero_spot_delta() {
    use ql_portfolio::*;
    let (p, s) = w8_margin_fixture(100., 0.1, 0., false);
    let expiry = *p.times().last().unwrap();
    let times = [0., p.times()[p.times().len() / 2], expiry];
    let drivers = netting_factors(&[("i", "e")]);
    let mut cfg = netting_config(&times, &drivers);
    cfg.evaluation_paths = 128;
    cfg.domain_policy = HybridAscotDomainPolicy::Reject;
    let owner =
        prepare_convertible_netting_set_xva(&[cb_trade("claim", 100., &p, &s)], &cfg).unwrap();
    let model = single_factor_im("eq");
    let mapping = [ConvertibleImFactor::EquityLogSpot("e".into())];
    let cache = prepare_convertible_cross_factor_curvature(
        &owner,
        &ConvertibleCrossFactorPreparation {
            factors: [ConvertibleCrossFactor::EquitySpot {
                equity_id: "e".into(),
            }],
            scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
            margin: w8_margin_config(&model, &mapping, &times[..2], expiry),
            im_mapping: &[ConvertibleImFactorMapping::EquitySpotDelta("e".into())],
            settlement_cash: &[],
        },
    )
    .unwrap();
    let spot = p.market().spot;
    let maps = [implicit_convertible_quote_pullback::<2>(
        &[spot],
        &["eq".into()],
        &[spot],
        &[1.],
        |k, q| Ok(vec![k[0] - q[0]]),
        |k, _| Ok(k.to_vec()),
    )
    .unwrap()];
    let hedge =
        calibrate_convertible_at_par_quote_hedge(&cache, "h", "e", expiry, Default::default())
            .unwrap();
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: std::slice::from_ref(&cache),
    }];
    for quantities in [vec![0.], vec![1.], vec![-1.], vec![0., 1., -1.]] {
        let grid = prepare_convertible_quote_novation_grid(
            &scenes,
            &ConvertibleQuoteNovationRequest {
                compression: ConvertibleCompressionRequest {
                    legs: &[],
                    groups: &[],
                    limits: &[],
                    scenario_weights: &[("base".into(), 1.)],
                    max_evaluations: quantities.len(),
                },
                novations: &[],
                hedges: &[ConvertibleAtParQuoteHedgeAxis {
                    hedge: hedge.clone(),
                    quantities: quantities.clone(),
                }],
                pullbacks: &maps,
            },
        )
        .unwrap();
        let report = solve_convertible_quote_novation_bnb(&grid).unwrap();
        assert!(
            report
                .financial_bits_equal(&solve_convertible_quote_novation_exhaustive(&grid).unwrap())
        );
        report.validate_against_grid(&grid).unwrap();
        let selected = report.winner.unwrap();
        // With no carry, rates or dividends the independent single-payment
        // hedge pays the surviving shares less the full cash strike.
        let direct = single_payment_hedge(
            &cache,
            ConvertibleCrossFactorHedgeInstrument::EquityForwardProxy {
                equity_id: "e".into(),
                strike: spot.ln().exp(),
            },
            expiry,
            quantities,
        )
        .unwrap();
        assert_eq!(selected.hedge_quantities, direct.selected_hedge_quantities);
        close(selected.objective, direct.objective.unwrap(), 1e-11);
        let channels = &selected.sets[0].primitive;
        for (im, expected) in channels
            .expected_posted_im
            .iter()
            .zip(&direct.winner[0].expected_posted_im)
        {
            close(*im, *expected, 1e-12);
        }
        for k in 0..10 {
            close(channels.values[k], direct.winner[0].values[k], 1e-11);
            close(
                channels.gradients[0][k],
                direct.winner[0].gradients[0][k],
                1e-11,
            );
            close(
                channels.hessians[0][0][k],
                direct.winner[0].hessians[0][0][k],
                1e-11,
            );
        }
    }
}

#[test]
fn w13_quote_novation_prefix_capacity_duplicates_and_first_errors() {
    use ql_ad::Dual2;
    use ql_portfolio::*;
    let times = [0.0, 145.0 / 365.0, 1.0];
    let (p, s) = w11_spot_fixture(100.0, 100.0, [3.0, 2.0, 1.0], &times, 0.0);
    let factors = netting_factors(&[("i", "e")]);
    let mut a = netting_config(&times, &factors);
    a.conditional_lsmc.steps_per_year = 10;
    a.domain_policy = HybridAscotDomainPolicy::Reject;
    a.csa.netting_set_id = "A";
    a.csa.counterparty_id = "cp-A";
    let mut b = a.clone();
    b.csa.netting_set_id = "B";
    b.csa.counterparty_id = "cp-B";
    b.csa.threshold_receive = 5.0;
    b.csa.margin_period_of_risk_steps = 1;
    b.exposure_horizon_count = 2;
    let make = |face| cb_trade("claim", face, &p, &s);
    let owners = [
        prepare_convertible_netting_set_xva(&[make(100.0)], &a).unwrap(),
        prepare_convertible_netting_set_xva(&[make(50.0)], &b).unwrap(),
    ];
    let model = single_factor_im("eq");
    let mapping = [ConvertibleImFactor::EquityLogSpot("e".into())];
    let im = [ConvertibleImFactorMapping::EquityLogSpot("e".into())];
    let caches = owners
        .iter()
        .enumerate()
        .map(|(i, o)| {
            prepare_convertible_cross_factor_curvature(
                o,
                &ConvertibleCrossFactorPreparation {
                    factors: [ConvertibleCrossFactor::EquitySpot {
                        equity_id: "e".into(),
                    }],
                    scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                    margin: w8_margin_config(&model, &mapping, &times[..2 - i], times[2 - i]),
                    im_mapping: &im,
                    settlement_cash: &[],
                },
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: &caches,
    }];
    let make_pullback = |scale: f64, offset: f64| {
        implicit_convertible_quote_pullback::<2>(
            &[100.0],
            &["spot".into()],
            &[100.0],
            &[1.0],
            move |k, q| Ok(vec![(k[0] - q[0] + Dual2::from_value(offset)) * scale]),
            |k, _| Ok(k.to_vec()),
        )
    };
    for scale in [2.0_f64.powi(40), 2.0_f64.powi(-40)] {
        assert!(make_pullback(scale, 0.0).is_ok());
    }
    assert!(make_pullback(2.0_f64.powi(-40), 1e-4).is_err());
    let map = make_pullback(1.0, 0.0).unwrap();
    let maps = vec![map; 2];
    let free = ConvertibleHedgeExecutionCost {
        fixed: 0.0,
        net_clean_cash_per_face: 0.0,
        half_spread: 0.0,
        impact: 0.0,
    };
    let legs = [ConvertibleCompressionLeg {
        netting_set_id: "A".into(),
        trade_id: "claim".into(),
        face_per_lot: 50.0,
        max_removed_lots: 2,
        cash_price_per_face: 1.0,
        execution: free,
    }];
    let novations = [ConvertibleNovationLeg {
        source_set: "A".into(),
        source_trade: "claim".into(),
        destination_set: "B".into(),
        destination_trade: "claim".into(),
        face_quantities: vec![0.0, 50.0, 100.0],
        execution: free,
    }];
    let hedges = [ConvertibleAtParQuoteHedgeAxis {
        hedge: calibrate_convertible_at_par_quote_hedge(
            &caches[1],
            "hedge",
            "e",
            145.0 / 365.0,
            free,
        )
        .unwrap(),
        quantities: vec![-0.0, 0.0, 1.0, 1.0],
    }];
    let weights = [("base".into(), 1.0)];
    let compare = |legs: &[ConvertibleCompressionLeg],
                   novations: &[ConvertibleNovationLeg],
                   hedges: &[ConvertibleAtParQuoteHedgeAxis],
                   budget| {
        let request = ConvertibleQuoteNovationRequest {
            compression: ConvertibleCompressionRequest {
                legs,
                groups: &[],
                limits: &[],
                scenario_weights: &weights,
                max_evaluations: budget,
            },
            novations,
            hedges,
            pullbacks: &maps,
        };
        let grid = prepare_convertible_quote_novation_grid(&scenes, &request).unwrap();
        let a = solve_convertible_quote_novation_exhaustive(&grid);
        let b = solve_convertible_quote_novation_bnb(&grid);
        match (&a, &b) {
            (Ok(a), Ok(b)) => assert!(a.financial_bits_equal(b)),
            (Err(a), Err(b)) => assert_eq!(a, b),
            _ => panic!("solver outcome differs: {a:?} / {b:?}"),
        };
        a
    };
    let mut full = legs.clone();
    full[0].face_per_lot = 100.;
    full[0].max_removed_lots = 1;
    let mut fractional = novations.clone();
    fractional[0].face_quantities = vec![0., 1e-16];
    let capacity = compare(&full, &fractional, &[], 4).unwrap();
    assert_eq!(capacity.feasible_points, Some(3));
    for second in [50., 50.0_f64.next_down()] {
        let split = [50., second].map(|face| ConvertibleCompressionLeg {
            face_per_lot: face,
            cash_price_per_face: 100.,
            ..full[0].clone()
        });
        let result = compare(&split, &[], &[], 4).unwrap();
        let winner = result.winner.unwrap();
        assert_eq!(winner.indices, [1, 1]);
        assert_eq!(winner.sets[0].remaining_face, [50. - second]);
    }
    // The transfers total just over half an ulp above 33 in destination units.
    let transfers = [1.0_f64.next_up(), 32.0_f64.next_up()].map(|q| ConvertibleNovationLeg {
        face_quantities: vec![q],
        ..novations[0].clone()
    });
    let result = compare(&[], &transfers, &[], 1).unwrap();
    let sets = result.winner.unwrap().sets;
    assert_eq!(sets[0].remaining_face, [67.0_f64.next_down()]);
    assert_eq!(sets[1].remaining_face, [83.0_f64.next_up()]);
    for budget in [1, 2, 7, 13, 25, 35, 36] {
        let report = compare(&legs, &novations, &hedges, budget).unwrap();
        assert_eq!(report.canonical_points, budget);
        let w = report.winner.unwrap();
        assert!(w.rank < budget);
        assert!(w.sets[0].remaining_face[0] >= 0.0);
        assert!(
            (w.sets[0].remaining_face[0] + w.sets[1].remaining_face[0]
                - (150.0 - w.compressed_gross))
                .abs()
                < 1e-12
        );
        if budget <= 2 {
            assert_eq!(w.hedge_quantities[0].to_bits(), (-0.0_f64).to_bits());
        }
    }
    let request = ConvertibleQuoteNovationRequest {
        compression: ConvertibleCompressionRequest {
            legs: &legs,
            groups: &[],
            limits: &[],
            scenario_weights: &weights,
            max_evaluations: 36,
        },
        novations: &novations,
        hedges: &hedges,
        pullbacks: &maps,
    };
    let grid = prepare_convertible_quote_novation_grid(&scenes, &request).unwrap();
    let genuine = solve_convertible_quote_novation_exhaustive(&grid).unwrap();
    genuine.validate_against_grid(&grid).unwrap();
    for tamper in [
        |w: &mut ConvertibleQuoteNovationWinner| w.objective += 1.0,
        |w: &mut ConvertibleQuoteNovationWinner| w.sets[0].scene_id.push_str("stale"),
        |w: &mut ConvertibleQuoteNovationWinner| {
            w.sets[0].original_bindings[0].equity_id.push_str("stale")
        },
        |w: &mut ConvertibleQuoteNovationWinner| w.limits.push(1.0),
        |w: &mut ConvertibleQuoteNovationWinner| w.settlement_cash += 1.0,
        |w: &mut ConvertibleQuoteNovationWinner| w.execution_fees += 1.0,
        |w: &mut ConvertibleQuoteNovationWinner| w.sets[0].remaining_face[0] += 1.0,
        |w: &mut ConvertibleQuoteNovationWinner| w.sets[0].primitive.expected_posted_im[0] += 1.,
    ] {
        let mut bad = genuine.clone();
        tamper(bad.winner.as_mut().unwrap());
        assert!(bad.validate_against_grid(&grid).is_err());
    }
    // Alter both default channels so the net cost and both quote views
    // still reconcile. The selected decision must reproduce the risk.
    let mut bad = genuine.clone();
    let set = &mut bad.winner.as_mut().unwrap().sets[0];
    for channel in [0, 1] {
        set.primitive.gradients[0][channel] += 1.;
    }
    set.quotes = maps[0].summary_channels(&set.primitive).unwrap();
    set.desk_quotes = set.quotes.clone();
    bad.validate().unwrap();
    assert!(bad.validate_against_grid(&grid).is_err());
    let mut bad = genuine.clone();
    bad.legs[0].trade_id = "unbound".into();
    assert!(bad.validate_against_grid(&grid).is_err());
    let mut bad = genuine.clone();
    bad.feasible_points = Some(0);
    assert!(bad.validate().is_err());
    // Reachable local poison is surfaced only at its canonical scene/set/rank.
    let mut poison = hedges.clone();
    poison[0].quantities = vec![0.0, 1e308];
    assert!(compare(&[], &[], &poison, 1).is_ok());
    let e = compare(&[], &[], &poison, 2).unwrap_err();
    assert_eq!((e.rank, e.scene, e.set), (1, Some(0), Some(1)));
    // Both pre-pricing cash overflow and aggregate objective overflow must replay.
    let mut cash = legs.clone();
    cash[0].cash_price_per_face = f64::MAX;
    assert!(compare(&cash, &[], &[], 1).is_ok());
    let e = compare(&cash, &[], &[], 3).unwrap_err();
    assert_eq!((e.rank, e.scene, e.set), (1, None, None));
    let mut objective = legs.clone();
    objective[0].face_per_lot = 100.0;
    objective[0].max_removed_lots = 1;
    objective[0].cash_price_per_face = -1e306;
    objective[0].execution.half_spread = 1e306;
    let e = compare(&objective, &[], &[], 2).unwrap_err();
    assert_eq!(e.rank, 1);
    assert_eq!(
        e.cause,
        AscotXvaError::InvalidInput("quote proposal objective overflow")
    );
    // Poison in every leaf is unreachable when aggregate source capacity rejects first.
    let mut impossible = novations.clone();
    impossible[0].face_quantities = vec![200.0];
    poison[0].quantities = vec![1e308];
    assert!(
        compare(&[], &impossible, &poison, 1)
            .unwrap()
            .winner
            .is_none()
    );
    // Duplicate removal legs share source capacity, rather than each consuming it anew.
    let duplicate = [legs[0].clone(), legs[0].clone()];
    let r = compare(&duplicate, &novations, &hedges, 108).unwrap();
    assert!(r.winner.unwrap().compressed_gross <= 100.0);
    // Finite local cells can still overflow a legal limit or the final objective.
    let huge_owners = [
        prepare_convertible_netting_set_xva(&[make(1e308)], &a).unwrap(),
        prepare_convertible_netting_set_xva(&[make(1e308)], &b).unwrap(),
    ];
    let zero_model = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "eq".into(),
            risk_weight: 0.0,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let huge = huge_owners
        .iter()
        .enumerate()
        .map(|(i, o)| {
            prepare_convertible_cross_factor_curvature(
                o,
                &ConvertibleCrossFactorPreparation {
                    factors: [ConvertibleCrossFactor::EquitySpot {
                        equity_id: "e".into(),
                    }],
                    scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                    margin: w8_margin_config(&zero_model, &mapping, &times[..2 - i], times[2 - i]),
                    im_mapping: &im,
                    settlement_cash: &[],
                },
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: &huge,
    }];
    let limit = [stress_limit(
        "overflow",
        "base",
        None,
        ConvertibleStressLimitMetric::GrossFace,
        None,
        Some(f64::MAX),
    )];
    for limits in [&limit[..], &[][..]] {
        let request = ConvertibleQuoteNovationRequest {
            compression: ConvertibleCompressionRequest {
                legs: &[],
                groups: &[],
                limits,
                scenario_weights: &weights,
                max_evaluations: 1,
            },
            novations: &[],
            hedges: &[],
            pullbacks: &maps,
        };
        let grid = prepare_convertible_quote_novation_grid(&scenes, &request).unwrap();
        let a = solve_convertible_quote_novation_exhaustive(&grid).unwrap_err();
        let b = solve_convertible_quote_novation_bnb(&grid).unwrap_err();
        assert_eq!(a, b);
        assert_eq!(a.rank, 0);
        assert_eq!(
            a.cause,
            AscotXvaError::InvalidInput(if limits.is_empty() {
                "quote proposal objective overflow"
            } else {
                "quote proposal limit overflow"
            })
        );
    }
}

#[test]
fn w14_k4a_bootstrap_multicurve_cds_repricing_and_dual2_curvature() {
    use ql_ad::Dual2;
    use ql_credit::{CreditDefaultSwap, IsdaCdsEngine, ProtectionSide};
    use ql_curves::YieldTermStructure;
    use ql_portfolio::*;
    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let y1 = as_of.add_days(365);
    let y2 = as_of.add_days(730);
    let c1 = ConvertibleCurveCouponV14 {
        accrual_start: as_of,
        accrual_end: y1,
        payment_date: y1,
        accrual_fraction: 1.0,
    };
    let c2 = ConvertibleCurveCouponV14 {
        accrual_start: y1,
        accrual_end: y2,
        payment_date: y2,
        accrual_fraction: 1.0,
    };
    let make = |quotes: [f64; 4]| {
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![
                ConvertibleCurveBlockV14 {
                    id: "ois".into(),
                    role: ConvertibleCurveRoleV14::Discount,
                    pillar_dates: vec![y1, y2],
                },
                ConvertibleCurveBlockV14 {
                    id: "sofr".into(),
                    role: ConvertibleCurveRoleV14::Projection,
                    pillar_dates: vec![y1],
                },
                ConvertibleCurveBlockV14 {
                    id: "issuer".into(),
                    role: ConvertibleCurveRoleV14::Credit {
                        issuer_id: "issuer".into(),
                        recovery: 0.4,
                        discount_curve: 0,
                    },
                    pillar_dates: vec![y1],
                },
            ],
            quote_ids: ["dep", "ois-2y", "irs-1y", "cds-1y"]
                .into_iter()
                .map(String::from)
                .collect(),
            quote_units: vec![1.0; 4],
            slots: vec![
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::Deposit {
                        curve: 0,
                        start: as_of,
                        end: y1,
                        accrual: 1.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 1,
                    helper: ConvertibleCurveHelperV14::OisSwap {
                        discount_curve: 0,
                        start: as_of,
                        fixed: vec![c1.clone(), c2.clone()],
                        floating: vec![c1.clone(), c2.clone()],
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 1,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::IrsSwap {
                        discount_curve: 0,
                        projection_curve: 1,
                        fixed: vec![c1.clone()],
                        floating: vec![c1.clone()],
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 2,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::ParCds {
                        credit_curve: 0,
                        step_in: as_of,
                        cash_settlement: as_of.add_days(3),
                        coupons: vec![c1.clone()],
                        accrued_rebate: 0.0,
                    },
                },
            ],
        };
        bootstrap_convertible_curve_quotes_v14(
            &spec,
            quotes,
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2], [0.5, 1.2], [0.5, 1.2], [1e-8, 1.0]],
                root_coordinate_tolerance: 1e-11,
                residual_tolerance: 1e-12,
                max_iterations: 64,
                max_scaled_condition: 1e12,
            },
        )
        .unwrap()
    };
    let market = make([0.02, 0.022, 0.025, 0.03]);
    let discount = &market.curves.discount_and_projection[0];
    let projection = &market.curves.discount_and_projection[1];
    let credit = &market.curves.credit[0];
    let dep = discount.discount_factor(0.0) - (1.0 + 0.02) * discount.discount_factor(1.0);
    let ois = discount.discount_factor(0.0)
        - discount.discount_factor(2.0)
        - 0.022 * (discount.discount_factor(1.0) + discount.discount_factor(2.0));
    let irs = (projection.discount_factor(0.0) / projection.discount_factor(1.0) - 1.0)
        * discount.discount_factor(1.0)
        - 0.025 * discount.discount_factor(1.0);
    let cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: 0.03,
        recovery_rate: 0.4,
        payment_times: vec![1.0],
        accrual_fractions: vec![1.0],
    };
    let cds_value = IsdaCdsEngine::price(&cds, discount, credit);
    assert!(dep.val.abs() < 1e-11 && ois.val.abs() < 1e-11 && irs.val.abs() < 1e-11);
    assert!(cds_value.npv.val.abs() < 1e-11);

    let portfolio = |m: &ConvertibleCurveQuotePullbackV14<4>| -> Dual2<4> {
        let d = &m.curves.discount_and_projection[0];
        let p = &m.curves.discount_and_projection[1];
        let c = &m.curves.credit[0];
        let cds = CreditDefaultSwap {
            side: ProtectionSide::Buyer,
            notional: 1.0,
            running_spread: 0.017,
            recovery_rate: 0.4,
            payment_times: vec![1.0],
            accrual_fractions: vec![1.0],
        };
        (p.discount_factor(0.0) / p.discount_factor(1.0) - Dual2::from_value(1.0))
            * d.discount_factor(1.0)
            + IsdaCdsEngine::try_price(&cds, d, c).unwrap().npv
            + d.discount_factor(2.0)
    };
    let base = portfolio(&market);
    let h = 1e-4;
    for i in 0..4 {
        let mut up = [0.02, 0.022, 0.025, 0.03];
        let mut down = up;
        up[i] += h;
        down[i] -= h;
        let fd = (portfolio(&make(up)).val - portfolio(&make(down)).val) / (2.0 * h);
        assert!(
            (base.d1[i] - fd).abs() < 1e-6,
            "d1 {i}: {} vs {fd}",
            base.d1[i]
        );
        for j in i..4 {
            let fd2 = if i == j {
                let mut up = [0.02, 0.022, 0.025, 0.03];
                let mut down = up;
                up[i] += h;
                down[i] -= h;
                (portfolio(&make(up)).val - 2.0 * base.val + portfolio(&make(down)).val) / (h * h)
            } else {
                let mut pp = [0.02, 0.022, 0.025, 0.03];
                let mut pm = pp;
                let mut mp = pp;
                let mut mm = pp;
                pp[i] += h;
                pp[j] += h;
                pm[i] += h;
                pm[j] -= h;
                mp[i] -= h;
                mp[j] += h;
                mm[i] -= h;
                mm[j] -= h;
                (portfolio(&make(pp)).val - portfolio(&make(pm)).val - portfolio(&make(mp)).val
                    + portfolio(&make(mm)).val)
                    / (4.0 * h * h)
            };
            assert!(
                (base.d2[i][j] - fd2).abs() < 1e-6,
                "d2 {i},{j}: {} vs {fd2}",
                base.d2[i][j]
            );
        }
    }
}

#[test]
fn w14_k4c_lagged_ois_bootstrap_and_quote_pullback() {
    use ql_curves::YieldTermStructure;
    use ql_portfolio::*;

    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let y1 = as_of.add_days(365);
    let y2 = as_of.add_days(730);
    let lag = |date: Date| date.add_days(2);
    let coupon = |start: Date, end: Date| ConvertibleCurveCouponV14 {
        accrual_start: start,
        accrual_end: end,
        payment_date: lag(end),
        accrual_fraction: 1.0,
    };
    let fixed = vec![coupon(as_of, y1), coupon(y1, y2)];
    let floating = fixed.clone();
    let spec = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Usd,
        curves: vec![ConvertibleCurveBlockV14 {
            id: "ois".into(),
            role: ConvertibleCurveRoleV14::Discount,
            pillar_dates: vec![y1, y2],
        }],
        quote_ids: vec!["dep".into(), "ois".into()],
        quote_units: vec![1.0, 1.0],
        slots: vec![
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end: y1,
                    accrual: 1.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 1,
                helper: ConvertibleCurveHelperV14::OisSwap {
                    discount_curve: 0,
                    start: as_of,
                    fixed: fixed.clone(),
                    floating: floating.clone(),
                },
            },
        ],
    };
    let config = ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![[0.5, 1.2], [0.5, 1.2]],
        root_coordinate_tolerance: 1e-11,
        residual_tolerance: 1e-12,
        max_iterations: 64,
        max_scaled_condition: 1e12,
    };
    let bootstrap =
        |quotes: [f64; 2]| bootstrap_convertible_curve_quotes_v14(&spec, quotes, &config).unwrap();
    let quotes = [0.02, 0.022];
    let base = bootstrap(quotes);
    let curve = &base.curves.discount_and_projection[0];
    let year = |date: Date| ql_time::DayCounter::Act365Fixed.year_fraction(as_of, date, None, None);
    let residual = floating.iter().fold(0.0, |sum, cpn| {
        let a = curve.discount_factor(year(cpn.accrual_start)).val;
        let b = curve.discount_factor(year(cpn.accrual_end)).val;
        sum + (a / b - 1.0) * curve.discount_factor(year(cpn.payment_date)).val
    }) - quotes[1]
        * fixed.iter().fold(0.0, |sum, cpn| {
            sum + cpn.accrual_fraction * curve.discount_factor(year(cpn.payment_date)).val
        });
    assert!(residual.abs() < 1e-13, "lagged OIS residual: {residual}");

    let h = 1e-4;
    let node = |q: [f64; 2], pillar: usize| {
        bootstrap(q).curves.discount_and_projection[0].discounts[pillar].val
    };
    for (pillar, _) in base.pillar_jets.iter().enumerate().take(2) {
        for i in 0..2 {
            let mut up = quotes;
            let mut down = quotes;
            up[i] += h;
            down[i] -= h;
            let d1 = (node(up, pillar) - node(down, pillar)) / (2.0 * h);
            assert!(
                (base.pillar_jets[pillar].d1[i] - d1).abs() < 2e-6,
                "lagged OIS d1 pillar={pillar} quote={i}: {} vs {d1}",
                base.pillar_jets[pillar].d1[i]
            );
            let d2 = (node(up, pillar) - 2.0 * node(quotes, pillar) + node(down, pillar)) / (h * h);
            assert!(
                (base.pillar_jets[pillar].d2[i][i] - d2).abs() < 2e-6,
                "lagged OIS d2 pillar={pillar} quote={i}: {} vs {d2}",
                base.pillar_jets[pillar].d2[i][i]
            );
        }
        let mut pp = quotes;
        let mut pm = quotes;
        let mut mp = quotes;
        let mut mm = quotes;
        pp[0] += h;
        pp[1] += h;
        pm[0] += h;
        pm[1] -= h;
        mp[0] -= h;
        mp[1] += h;
        mm[0] -= h;
        mm[1] -= h;
        let d2 = (node(pp, pillar) - node(pm, pillar) - node(mp, pillar) + node(mm, pillar))
            / (4.0 * h * h);
        assert!(
            (base.pillar_jets[pillar].d2[0][1] - d2).abs() < 2e-6,
            "lagged OIS cross d2 pillar={pillar}: {} vs {d2}",
            base.pillar_jets[pillar].d2[0][1]
        );
    }
}

#[test]
fn w14_k4c_decimal_lognormal_upfront_tapes_match_volatility_finite_differences() {
    use ql_portfolio::*;
    use ql_xva::BucketedVolQuoteUnitV14;

    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let expiry = as_of.add_days(365);
    let coupon = ConvertibleCurveCouponV14 {
        accrual_start: as_of,
        accrual_end: expiry,
        payment_date: expiry,
        accrual_fraction: 1.0,
    };
    let spec = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Usd,
        curves: vec![
            ConvertibleCurveBlockV14 {
                id: "ois".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![expiry],
            },
            ConvertibleCurveBlockV14 {
                id: "projection".into(),
                role: ConvertibleCurveRoleV14::Projection,
                pillar_dates: vec![expiry],
            },
        ],
        quote_ids: ["dep", "irs", "vol", "spot"]
            .into_iter()
            .map(String::from)
            .collect(),
        quote_units: vec![1.0; 4],
        slots: vec![
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end: expiry,
                    accrual: 1.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 1,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::IrsSwap {
                    discount_curve: 0,
                    projection_curve: 1,
                    fixed: vec![coupon.clone()],
                    floating: vec![coupon.clone()],
                },
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalLognormal,
            },
            ConvertibleCurveQuoteSlotV14::Spot {
                equity_id: "eq".into(),
            },
        ],
    };
    let config = ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![[0.5, 1.2], [0.5, 1.2], [0.01, 1.0], [50.0, 150.0]],
        root_coordinate_tolerance: 1e-11,
        residual_tolerance: 1e-12,
        max_iterations: 64,
        max_scaled_condition: 1e12,
    };
    let bootstrap =
        |quotes: [f64; 4]| bootstrap_convertible_curve_quotes_v14(&spec, quotes, &config).unwrap();
    let hedges = vec![
        ConvertibleUpfrontHedgeAxisV14 {
            id: "equity-option".into(),
            node: 0,
            netting_set_id: "desk".into(),
            currency: ccb::Currency::Usd,
            instrument: ConvertibleUpfrontHedgeKindV14::EquityOption {
                equity_id: "eq".into(),
                vol_factor_id: "vol".into(),
                strike: 100.0,
                expiry,
                is_call: true,
            },
            settlement_date: expiry,
            premium_cash_per_long_unit: 0.0,
            quantity_choices: vec![1],
            execution: ConvertibleHedgeExecutionCost::default(),
        },
        ConvertibleUpfrontHedgeAxisV14 {
            id: "swaption".into(),
            node: 0,
            netting_set_id: "desk".into(),
            currency: ccb::Currency::Usd,
            instrument: ConvertibleUpfrontHedgeKindV14::Swaption {
                discount_curve: 0,
                projection_curve: 1,
                vol_factor_id: "vol".into(),
                expiry,
                strike: 0.025,
                fixed: vec![coupon.clone()],
                floating: vec![coupon],
                payer: true,
                settlement: ql_rates::SwaptionSettlement::Physical,
            },
            settlement_date: expiry,
            premium_cash_per_long_unit: 0.0,
            quantity_choices: vec![1],
            execution: ConvertibleHedgeExecutionCost::default(),
        },
    ];
    let quotes = [0.02, 0.025, 0.20, 100.0];
    let base_tapes = price_upfront_hedge_unit_tapes_v14(&bootstrap(quotes), &hedges).unwrap();
    let tape_at = |q: [f64; 4]| price_upfront_hedge_unit_tapes_v14(&bootstrap(q), &hedges).unwrap();
    let h = 1e-4;
    for (index, base_tape) in base_tapes.iter().enumerate() {
        let base = base_tape.nodes[0]
            .curvature_repricing
            .iter()
            .find(|x| x.factor_id == "vol")
            .unwrap();
        for side in [true, false] {
            let value = |q: [f64; 4]| {
                let tape = tape_at(q);
                let repricing = tape[index].nodes[0]
                    .curvature_repricing
                    .iter()
                    .find(|x| x.factor_id == "vol")
                    .unwrap();
                if side {
                    repricing.up_value.val
                } else {
                    repricing.down_value.val
                }
            };
            let mut up = quotes;
            let mut down = quotes;
            up[2] += h;
            down[2] -= h;
            let center = if side {
                base.up_value.val
            } else {
                base.down_value.val
            };
            let d1 = (value(up) - value(down)) / (2.0 * h);
            let d2 = (value(up) - 2.0 * center + value(down)) / (h * h);
            let jet = if side { base.up_value } else { base.down_value };
            assert!((jet.d1[2] - d1).abs() < 5e-6);
            assert!((jet.d2[2][2] - d2).abs() < 5e-6);
        }
    }
}

#[test]
fn w14_k4b_staged_upfront_vega_curvature_and_stress_limit() {
    use ql_portfolio::*;
    use ql_xva::*;
    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let y1 = as_of.add_days(365);
    let y2 = as_of.add_days(730);
    let coupon = |start: Date, end: Date| ConvertibleCurveCouponV14 {
        accrual_start: start,
        accrual_end: end,
        payment_date: end,
        accrual_fraction: 1.0,
    };
    let c1 = coupon(as_of, y1);
    let c2 = coupon(y1, y2);
    let spec = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Usd,
        curves: vec![
            ConvertibleCurveBlockV14 {
                id: "ois".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![y1, y2],
            },
            ConvertibleCurveBlockV14 {
                id: "sofr".into(),
                role: ConvertibleCurveRoleV14::Projection,
                pillar_dates: vec![y1],
            },
            ConvertibleCurveBlockV14 {
                id: "issuer".into(),
                role: ConvertibleCurveRoleV14::Credit {
                    issuer_id: "issuer".into(),
                    recovery: 0.4,
                    discount_curve: 0,
                },
                pillar_dates: vec![y1],
            },
        ],
        quote_ids: ["dep", "ois", "irs", "cds", "eq-vol", "swaption-vol", "spot"]
            .into_iter()
            .map(String::from)
            .collect(),
        quote_units: vec![1.0; 7],
        slots: vec![
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end: y1,
                    accrual: 1.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 1,
                helper: ConvertibleCurveHelperV14::OisSwap {
                    discount_curve: 0,
                    start: as_of,
                    fixed: vec![c1.clone(), c2.clone()],
                    floating: vec![c1.clone(), c2.clone()],
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 1,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::IrsSwap {
                    discount_curve: 0,
                    projection_curve: 1,
                    fixed: vec![c1.clone()],
                    floating: vec![c1.clone()],
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 2,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::ParCds {
                    credit_curve: 0,
                    step_in: as_of,
                    cash_settlement: as_of.add_days(3),
                    coupons: vec![c1.clone()],
                    accrued_rebate: 0.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "eq-vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "swaption-vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
            },
            ConvertibleCurveQuoteSlotV14::Spot {
                equity_id: "eq".into(),
            },
        ],
    };
    let bootstrap_config = ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![
            [0.5, 1.2],
            [0.5, 1.2],
            [0.5, 1.2],
            [1e-8, 1.0],
            [0.1, 1.0],
            [0.1, 1.0],
            [50.0, 150.0],
        ],
        root_coordinate_tolerance: 1e-11,
        residual_tolerance: 1e-12,
        max_iterations: 64,
        max_scaled_condition: 1e12,
    };
    let market = bootstrap_convertible_curve_quotes_v14(
        &spec,
        [0.02, 0.022, 0.025, 0.03, 0.20, 0.25, 100.0],
        &bootstrap_config,
    )
    .unwrap();
    let instruments = vec![
        ConvertibleUpfrontHedgeKindV14::EquityOption {
            equity_id: "eq".into(),
            vol_factor_id: "eq-vol".into(),
            strike: 100.0,
            expiry: y1,
            is_call: true,
        },
        ConvertibleUpfrontHedgeKindV14::StandardCouponCds {
            credit_curve: 0,
            running_coupon: 0.03,
            step_in: as_of,
            coupons: vec![c1.clone(), c2.clone()],
            buyer: true,
            accrued_rebate: 0.0,
        },
        ConvertibleUpfrontHedgeKindV14::Irs {
            discount_curve: 0,
            projection_curve: 1,
            fixed_rate: 0.025,
            fixed: vec![c1.clone()],
            floating: vec![c1.clone()],
        },
        ConvertibleUpfrontHedgeKindV14::Swaption {
            discount_curve: 0,
            projection_curve: 1,
            vol_factor_id: "swaption-vol".into(),
            expiry: y1,
            strike: 0.025,
            fixed: vec![c2.clone()],
            floating: vec![c2.clone()],
            payer: true,
            settlement: ql_rates::SwaptionSettlement::CashParYield,
        },
        ConvertibleUpfrontHedgeKindV14::AscotRecall {
            claim_id: "claim".into(),
            recall_dates: vec![y1, y2],
            alternative: 0,
        },
        ConvertibleUpfrontHedgeKindV14::EquityOption {
            equity_id: "eq".into(),
            vol_factor_id: "eq-vol".into(),
            strike: 95.0,
            expiry: y2,
            is_call: false,
        },
        ConvertibleUpfrontHedgeKindV14::Swaption {
            discount_curve: 0,
            projection_curve: 1,
            vol_factor_id: "swaption-vol".into(),
            expiry: y1,
            strike: 0.02,
            fixed: vec![c2.clone()],
            floating: vec![c2],
            payer: false,
            settlement: ql_rates::SwaptionSettlement::Physical,
        },
        ConvertibleUpfrontHedgeKindV14::StandardCouponCds {
            credit_curve: 0,
            running_coupon: 0.02,
            step_in: as_of,
            coupons: vec![c1],
            buyer: false,
            accrued_rebate: 0.0,
        },
    ];
    let hedges = instruments
        .into_iter()
        .enumerate()
        .map(|(i, instrument)| ConvertibleUpfrontHedgeAxisV14 {
            id: format!("h{i}"),
            node: if i < 4 { 0 } else { 1 },
            netting_set_id: "desk".into(),
            currency: ccb::Currency::Usd,
            instrument,
            settlement_date: y1,
            premium_cash_per_long_unit: 0.01,
            quantity_choices: vec![0, 1, 2],
            execution: ConvertibleHedgeExecutionCost::default(),
        })
        .collect::<Vec<_>>();
    assert!(matches!(
        price_upfront_hedge_unit_tapes_v14(&market,&hedges[4..5]),
        Err(ConvertibleCurveQuoteErrorV14::InvalidInput(message)) if message.contains("ASCOT recall")
    ));
    // The test claim pays 1.75 on exercise at year one, versus 1 on waiting.
    let price_units = |market: &ConvertibleCurveQuotePullbackV14<7>,
                       hedges: &[ConvertibleUpfrontHedgeAxisV14]| {
        price_upfront_hedge_unit_tapes_with_recalls_v14(market, hedges, |id, dates, alt| {
            assert_eq!((id, dates, alt), ("claim", [y1, y2].as_slice(), 0));
            Ok(market.pillar_jets[0] * 1.75)
        })
    };
    let tapes = price_units(&market, &hedges).unwrap();
    let recall = &tapes[4].nodes[0];
    assert!((recall.mark.val - 1.75 / 1.02).abs() < 1e-12);
    assert!((recall.mark.d1[0] + 1.75 / 1.02_f64.powi(2)).abs() < 1e-12);
    assert!((recall.mark.d2[0][0] - 3.5 / 1.02_f64.powi(3)).abs() < 1e-12);
    assert_eq!(recall.delta_channels.len(), 1);
    assert_eq!(
        recall.delta_channels[0].into_parts(),
        recall.mark.into_parts()
    );
    assert!(matches!(
        price_upfront_hedge_unit_tapes_with_recalls_v14(&market, &hedges, |_, _, _| Err(
            ConvertibleCurveQuoteErrorV14::NonDifferentiable
        )),
        Err(ConvertibleCurveQuoteErrorV14::NonDifferentiable)
    ));
    assert!(tapes.iter().any(|t| !t.nodes[0].vega_channels.is_empty()));
    assert!(tapes.iter().any(|t| {
        t.nodes[0]
            .curvature_repricing
            .iter()
            .any(|x| (x.up_value.val - x.down_value.val).abs() > 0.0)
    }));
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![0.0],
        equity_loadings: Default::default(),
        issuer_loadings: Default::default(),
        counterparty_loadings: vec![0.0],
        counterparty_base_hazard: 0.0,
        counterparty_mean_reversion: 0.0,
        counterparty_log_volatility: 0.0,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.0,
        own_recovery: 0.4,
    };
    let horizon = vec![0.0, 1.0, 2.0];
    let im_model = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "rate".into(),
            risk_weight: 0.01,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let im_mapping = vec![ConvertibleImFactor::DomesticRateState];
    let config = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "desk",
            counterparty_id: "cp",
            own_entity_id: "desk",
            currency: &ccb::Currency::Usd,
            vm_enabled: true,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 1.0,
            coverage_post: 1.0,
            margin_period_of_risk_steps: 0,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &factors,
        horizon_times: &horizon,
        exposure_horizon_count: 2,
        training_paths: 1,
        evaluation_paths: 1,
        seed: 1,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: ccb::LsmcConfig::default(),
        domain_policy: HybridAscotDomainPolicy::Reject,
        funding_borrow_spread: 0.0,
        funding_lend_spread: 0.0,
        im_funding_spread: 0.0,
    };
    let margin = ConvertibleMarginCapitalConfig {
        im_model: &im_model,
        factor_mapping: &im_mapping,
        posted: ConvertibleImAccountTerms {
            opening_balance: 0.0,
            multiplier: 1.0,
            threshold: 0.0,
            addon: 0.0,
            minimum_transfer: 0.0,
            call_times: &horizon,
            release_time: 2.0,
        },
        received: ConvertibleImAccountTerms {
            opening_balance: 0.0,
            multiplier: 1.0,
            threshold: 0.0,
            addon: 0.0,
            minimum_transfer: 0.0,
            call_times: &horizon,
            release_time: 2.0,
        },
        funding_convention: ConvertibleImFundingConvention::LeftFrozenNominal,
        im_funding_spread: 0.0,
        capital: ConvertibleCapitalRule::ExposureProxy {
            exposure_multiplier: 0.0,
            posted_im_multiplier: 0.0,
            floor: 0.0,
        },
        capital_cost_rate: 0.0,
        ascot_risk_patches: &[],
    };
    let legal_sets = vec![ConvertibleCurveQuoteLegalSetV14 {
        config,
        margin_capital: margin,
        original_bindings: Vec::new(),
        face_per_lot: Vec::new(),
        original_signed_lots: Vec::new(),
    }];
    let nodes = vec![
        ConvertibleDecisionNodeV14 {
            id: "root".into(),
            parent: None,
            decision_date: as_of,
            scenario_ids: vec!["base".into()],
        },
        ConvertibleDecisionNodeV14 {
            id: "child".into(),
            parent: Some(0),
            decision_date: as_of.add_days(180),
            scenario_ids: vec!["base".into()],
        },
    ];
    let bucketed = CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpecV14 {
        parameter_version: "w14".into(),
        factors: vec![
            BucketedVegaFactorV14 {
                id: "eq-vol".into(),
                risk_class: SimmRiskClass::Equity,
                bucket_id: "eq".into(),
                underlying_id: "eq".into(),
                expiry_days: 365.0,
                underlying_tenor_years: 1.0,
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
                risk_weight: 1.0,
                concentration_group: 0,
            },
            BucketedVegaFactorV14 {
                id: "swaption-vol".into(),
                risk_class: SimmRiskClass::InterestRate,
                bucket_id: "usd".into(),
                underlying_id: "usd".into(),
                expiry_days: 365.0,
                underlying_tenor_years: 2.0,
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
                risk_weight: 1.0,
                concentration_group: 0,
            },
        ],
        concentration_thresholds: vec![100.0],
        within_bucket_correlations: vec![vec![vec![1.0]], vec![vec![1.0]]],
        between_bucket_correlations: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
        curvature_within_bucket_correlations: vec![vec![vec![1.0]], vec![vec![1.0]]],
        curvature_between_bucket_correlations: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
        curvature_convention: BucketedCurvatureConventionV14::SymmetricRepricingProxy,
    })
    .unwrap();
    let gamma_bucketed = CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpecV14 {
        parameter_version: "w14-gamma".into(),
        factors: vec![
            BucketedVegaFactorV14 {
                id: "eq-vol".into(),
                risk_class: SimmRiskClass::Equity,
                bucket_id: "joint".into(),
                underlying_id: "eq".into(),
                expiry_days: 365.0,
                underlying_tenor_years: 1.0,
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
                risk_weight: 1.0,
                concentration_group: 0,
            },
            BucketedVegaFactorV14 {
                id: "swaption-vol".into(),
                risk_class: SimmRiskClass::Equity,
                bucket_id: "joint".into(),
                underlying_id: "usd".into(),
                expiry_days: 365.0,
                underlying_tenor_years: 2.0,
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
                risk_weight: 1.0,
                concentration_group: 0,
            },
        ],
        concentration_thresholds: vec![100.0],
        within_bucket_correlations: vec![vec![vec![1.0, 0.2], vec![0.2, 1.0]]],
        between_bucket_correlations: vec![vec![1.0]],
        curvature_within_bucket_correlations: vec![vec![vec![1.0, 0.2], vec![0.2, 1.0]]],
        curvature_between_bucket_correlations: vec![vec![1.0]],
        curvature_convention: BucketedCurvatureConventionV14::VegaMappedProxy,
    })
    .unwrap();
    let weights = vec![("base".into(), 1.0)];
    let limits = vec![stress_limit(
        "cap",
        "base",
        None,
        ConvertibleStressLimitMetric::TotalXvaCost,
        None,
        Some(1e9),
    )];
    let request = ConvertibleCurveQuoteUpfrontRequestV14 {
        market: &market,
        legal_sets: &legal_sets,
        decision_nodes: &nodes,
        compression: &[],
        novations: &[],
        hedges: &hedges,
        limits: &limits,
        scenario_weights: &weights,
        bucketed_margin: &bucketed,
        max_evaluations: 6_561,
    };
    let grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&request, |_| Ok(tapes.clone())).unwrap();
    let exhaustive =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&grid).unwrap();
    let bnb = solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&grid).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert!(verify_convertible_curve_quote_upfront_enclosures_v14(&grid).unwrap() > 0);
    assert!(exhaustive.winner.is_some());
    let fixed_hedges = hedges
        .iter()
        .cloned()
        .map(|mut hedge| {
            hedge.quantity_choices = vec![1];
            hedge
        })
        .collect::<Vec<_>>();
    let fixed_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        hedges: &fixed_hedges,
        max_evaluations: 1,
        ..request
    };
    let fixed_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&fixed_request, |_| Ok(tapes.clone()))
            .unwrap();
    let fixed = solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&fixed_grid)
        .unwrap()
        .winner
        .unwrap();
    assert!(
        fixed
            .quote_channels
            .iter()
            .flat_map(|channels| channels.iter())
            .any(|channel| channel.value != 0.0)
    );
    for (raw, desk) in fixed
        .quote_channels
        .iter()
        .flat_map(|channels| channels.iter())
        .zip(
            fixed
                .desk_quote_channels
                .iter()
                .flat_map(|channels| channels.iter()),
        )
    {
        assert_eq!(desk.value, raw.value);
    }
    let stressed = stress_limit(
        "forced-fail",
        "base",
        None,
        ConvertibleStressLimitMetric::TotalXvaCost,
        Some(1e12),
        None,
    );
    let rejected = ConvertibleCurveQuoteUpfrontRequestV14 {
        limits: std::slice::from_ref(&stressed),
        ..request
    };
    let rejected_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&rejected, |_| Ok(tapes.clone())).unwrap();
    assert!(
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&rejected_grid)
            .unwrap()
            .winner
            .is_none()
    );

    let gamma_limit = stress_limit(
        "gamma",
        "base",
        None,
        ConvertibleStressLimitMetric::SpotGammaTotalXva {
            equity_id: "eq".into(),
        },
        None,
        Some(1e9),
    );
    let gamma_hedges = hedges
        .iter()
        .cloned()
        .map(|mut hedge| {
            if let ConvertibleUpfrontHedgeKindV14::EquityOption { strike, .. } =
                &mut hedge.instrument
            {
                *strike = 102.0;
            }
            hedge.quantity_choices = vec![1];
            hedge
        })
        .collect::<Vec<_>>();
    let gamma_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        hedges: &gamma_hedges,
        limits: std::slice::from_ref(&gamma_limit),
        bucketed_margin: &gamma_bucketed,
        max_evaluations: 1,
        ..request
    };
    let gamma_tapes = price_units(&market, &gamma_hedges).unwrap();
    let gamma_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&gamma_request, |_| Ok(gamma_tapes))
            .unwrap();
    let gamma_winner =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&gamma_grid)
            .unwrap()
            .winner
            .unwrap();
    let gamma = gamma_winner.limits[0];
    let quote_primal_sum: f64 = gamma_winner
        .quote_channels
        .iter()
        .flat_map(|channels| channels.iter())
        .map(|channel| channel.value)
        .sum();
    assert!((gamma - quote_primal_sum).abs() > 1e-8);

    let cost_limit = stress_limit(
        "cost",
        "base",
        None,
        ConvertibleStressLimitMetric::TotalXvaCost,
        None,
        Some(1e12),
    );
    let cost_at = |spot: f64| {
        let bumped_market = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02, 0.022, 0.025, 0.03, 0.20, 0.25, spot],
            &bootstrap_config,
        )
        .unwrap();
        let bumped_tapes = price_units(&bumped_market, &gamma_hedges).unwrap();
        let bumped_request = ConvertibleCurveQuoteUpfrontRequestV14 {
            market: &bumped_market,
            limits: std::slice::from_ref(&cost_limit),
            ..gamma_request
        };
        let bumped_grid =
            prepare_convertible_curve_quote_upfront_grid_v14(&bumped_request, |_| Ok(bumped_tapes))
                .unwrap();
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&bumped_grid)
            .unwrap()
            .winner
            .unwrap()
            .limits[0]
    };
    let h = 1e-3;
    let finite_difference =
        (cost_at(100.0 + h) - 2.0 * cost_at(100.0) + cost_at(100.0 - h)) / (h * h);
    assert!((gamma - finite_difference).abs() < 1e-5);

    let mut gamma_search_hedges = gamma_hedges.clone();
    gamma_search_hedges[0].quantity_choices = vec![0, 1, 2];
    gamma_search_hedges[0].premium_cash_per_long_unit = 3.0;
    let search_limit = stress_limit(
        "gamma-search",
        "base",
        None,
        ConvertibleStressLimitMetric::SpotGammaTotalXva {
            equity_id: "eq".into(),
        },
        None,
        Some(1e9),
    );
    let search_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        hedges: &gamma_search_hedges,
        limits: std::slice::from_ref(&search_limit),
        bucketed_margin: &gamma_bucketed,
        max_evaluations: 3,
        ..request
    };
    let search_tapes = price_units(&market, &gamma_search_hedges).unwrap();
    let search_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&search_request, |_| Ok(search_tapes))
            .unwrap();
    let search_exhaustive =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&search_grid).unwrap();
    let search_winner = search_exhaustive.winner.as_ref().unwrap();
    let tight_limit = stress_limit(
        "gamma-tight",
        "base",
        None,
        ConvertibleStressLimitMetric::SpotGammaTotalXva {
            equity_id: "eq".into(),
        },
        None,
        Some(search_winner.limits[0] - 1e-8),
    );
    let tight_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        limits: std::slice::from_ref(&tight_limit),
        ..search_request
    };
    let tight_grid = prepare_convertible_curve_quote_upfront_grid_v14(&tight_request, |_| {
        price_units(&market, &gamma_search_hedges)
    })
    .unwrap();
    let tight_exhaustive =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&tight_grid).unwrap();
    let tight_bnb =
        solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&tight_grid).unwrap();
    assert!(tight_exhaustive.financial_bits_equal(&tight_bnb));
    assert_ne!(
        search_winner.decision_indices,
        tight_exhaustive.winner.as_ref().unwrap().decision_indices
    );
    assert!(verify_convertible_curve_quote_upfront_enclosures_v14(&tight_grid).unwrap() > 0);

    let assert_upfront_invalid_input = |limit: ConvertibleStressLimit, expected: &str| {
        let probe_request = ConvertibleCurveQuoteUpfrontRequestV14 {
            limits: std::slice::from_ref(&limit),
            ..request
        };
        let error = match prepare_convertible_curve_quote_upfront_grid_v14(&probe_request, |_| {
            Ok(tapes.clone())
        }) {
            Err(error) => error,
            Ok(_) => panic!("{expected} was accepted"),
        };
        assert!(matches!(
            error,
            ConvertibleCurveQuoteSearchErrorV14::Input(
                ConvertibleCurveQuoteErrorV14::InvalidInput(message)
            ) if message == expected
        ));
    };
    assert_upfront_invalid_input(
        stress_limit(
            "bad-equity",
            "base",
            None,
            ConvertibleStressLimitMetric::SpotGammaTotalXva {
                equity_id: "missing".into(),
            },
            None,
            Some(1e9),
        ),
        "unknown gamma-limit equity",
    );
    assert_upfront_invalid_input(
        stress_limit(
            "bad-set",
            "base",
            Some("missing-set"),
            ConvertibleStressLimitMetric::TotalXvaCost,
            None,
            Some(1e9),
        ),
        "unknown stress limit set",
    );
}

#[test]
fn w14_k4b_asymmetric_execution_and_branching_decision_tree_bnb_parity() {
    use ql_ad::Dual2;
    use ql_portfolio::*;
    use ql_xva::*;

    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let next = as_of.add_days(365);
    let (prepared, _) = hybrid_fixture(false, false);
    let factors = netting_factors(&[("issuer", "equity")]);
    let times = [0.0, 1.0];
    let mut source_config = netting_config(&times, &factors);
    source_config.csa.netting_set_id = "source_set";
    let mut destination_config = source_config.clone();
    destination_config.csa.netting_set_id = "dest_set";
    destination_config.horizon_times = &[0.0, 0.5, 1.0];
    destination_config.exposure_horizon_count = 3;
    let im_model = w8_im_model(None);
    let mapping = w9_mapping();
    let margin = w8_margin_config(&im_model, &mapping, &times, 1.0);
    let binding = |trade_id: &str| ConvertibleNettingTradeBinding {
        trade_id: trade_id.into(),
        issuer_id: "issuer".into(),
        equity_id: "equity".into(),
        signed_face_notional: 0.0,
        contract: prepared.contract().clone(),
        market: prepared.market().clone(),
        model: *prepared.model(),
        payoff: ConvertibleExposurePayoff::CbLinkedClaim,
    };
    let legal_sets = vec![
        ConvertibleCurveQuoteLegalSetV14 {
            config: source_config,
            margin_capital: margin.clone(),
            original_bindings: vec![binding("up_src"), binding("down_src")],
            face_per_lot: vec![1.0, 1.0],
            original_signed_lots: vec![2, -2],
        },
        ConvertibleCurveQuoteLegalSetV14 {
            config: destination_config,
            margin_capital: margin,
            original_bindings: vec![binding("up_dst"), binding("down_dst")],
            face_per_lot: vec![1.0, 1.0],
            original_signed_lots: vec![0, 0],
        },
    ];
    let market = ConvertibleCurveQuotePullbackV14::<0> {
        spec: ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![],
            quote_ids: vec![],
            quote_units: vec![],
            slots: vec![],
        },
        quote_values: [],
        curves: ConvertibleCurveSetV14 {
            discount_and_projection: vec![],
            credit: vec![],
            external_quotes: vec![],
        },
        pillar_jets: vec![],
        max_normalized_root_correction: 0.0,
        max_scaled_solve_residual: 0.0,
        scaled_condition: 1.0,
    };
    let node = |scenario: usize, mark: f64| ConvertibleCurveQuoteUnitNodeV14 {
        scenario,
        path: 0,
        time_index: 0,
        mark: Dual2::from_value(mark),
        paid_cash: Dual2::from_value(0.0),
        delta_channels: vec![],
        vega_channels: vec![],
        curvature_repricing: vec![],
    };
    let tapes = vec![
        ConvertibleCurveQuoteUnitTapeV14 {
            instrument_id: "h_root".into(),
            nodes: vec![node(0, 1.0), node(1, 2.0)],
        },
        ConvertibleCurveQuoteUnitTapeV14 {
            instrument_id: "h_up".into(),
            nodes: vec![node(0, 3.0)],
        },
        ConvertibleCurveQuoteUnitTapeV14 {
            instrument_id: "h_down".into(),
            nodes: vec![node(1, 4.0)],
        },
    ];
    let nodes = vec![
        ConvertibleDecisionNodeV14 {
            id: "root".into(),
            parent: None,
            decision_date: as_of,
            scenario_ids: vec!["up".into(), "down".into()],
        },
        ConvertibleDecisionNodeV14 {
            id: "child_up".into(),
            parent: Some(0),
            decision_date: next,
            scenario_ids: vec!["up".into()],
        },
        ConvertibleDecisionNodeV14 {
            id: "child_down".into(),
            parent: Some(0),
            decision_date: next,
            scenario_ids: vec!["down".into()],
        },
    ];
    let compression = vec![
        ConvertibleStagedCompressionV14 {
            node: 1,
            leg: ConvertibleCompressionLeg {
                netting_set_id: "source_set".into(),
                trade_id: "up_src".into(),
                face_per_lot: 1.0,
                max_removed_lots: 1,
                cash_price_per_face: 10.0,
                execution: ConvertibleHedgeExecutionCost {
                    fixed: 0.1,
                    net_clean_cash_per_face: 0.3,
                    half_spread: 0.4,
                    impact: 0.1,
                },
            },
        },
        ConvertibleStagedCompressionV14 {
            node: 2,
            leg: ConvertibleCompressionLeg {
                netting_set_id: "source_set".into(),
                trade_id: "down_src".into(),
                face_per_lot: 1.0,
                max_removed_lots: 1,
                cash_price_per_face: -10.0,
                execution: ConvertibleHedgeExecutionCost {
                    fixed: 0.1,
                    net_clean_cash_per_face: 0.3,
                    half_spread: 0.4,
                    impact: 0.1,
                },
            },
        },
    ];
    let novations = vec![
        ConvertibleStagedNovationV14 {
            node: 1,
            source_set: "source_set".into(),
            source_trade: "up_src".into(),
            destination_set: "dest_set".into(),
            destination_trade: "up_dst".into(),
            face_per_lot: 1.0,
            lot_choices: vec![0, 1],
            execution: ConvertibleHedgeExecutionCost {
                fixed: 0.1,
                net_clean_cash_per_face: -1.0,
                half_spread: 0.1,
                impact: 0.0,
            },
        },
        ConvertibleStagedNovationV14 {
            node: 2,
            source_set: "source_set".into(),
            source_trade: "down_src".into(),
            destination_set: "dest_set".into(),
            destination_trade: "down_dst".into(),
            face_per_lot: 1.0,
            lot_choices: vec![0, 1],
            execution: ConvertibleHedgeExecutionCost {
                fixed: 0.1,
                net_clean_cash_per_face: 1.0,
                half_spread: 0.1,
                impact: 0.0,
            },
        },
    ];
    let hedge = |id: &str, node: usize, netting_set_id: &str| ConvertibleUpfrontHedgeAxisV14 {
        id: id.into(),
        node,
        netting_set_id: netting_set_id.into(),
        currency: ccb::Currency::Usd,
        instrument: ConvertibleUpfrontHedgeKindV14::AscotRecall {
            claim_id: id.into(),
            recall_dates: vec![next],
            alternative: 0,
        },
        settlement_date: next,
        premium_cash_per_long_unit: 0.2,
        quantity_choices: vec![0, 1],
        execution: ConvertibleHedgeExecutionCost {
            fixed: 0.5,
            net_clean_cash_per_face: -0.2,
            half_spread: 0.5,
            impact: 0.1,
        },
    };
    let hedges = vec![
        hedge("h_root", 0, "source_set"),
        hedge("h_up", 1, "source_set"),
        hedge("h_down", 2, "dest_set"),
    ];
    let limits = vec![
        stress_limit(
            "up_gross",
            "up",
            Some("source_set"),
            ConvertibleStressLimitMetric::GrossFace,
            None,
            Some(100.0),
        ),
        stress_limit(
            "down_gross",
            "down",
            Some("source_set"),
            ConvertibleStressLimitMetric::GrossFace,
            None,
            Some(100.0),
        ),
    ];
    let weights = vec![("up".into(), 0.6), ("down".into(), 0.4)];
    let bucketed = CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpecV14 {
        parameter_version: "w14".into(),
        factors: vec![BucketedVegaFactorV14 {
            id: "eq-vol".into(),
            risk_class: SimmRiskClass::Equity,
            bucket_id: "eq".into(),
            underlying_id: "eq".into(),
            expiry_days: 365.0,
            underlying_tenor_years: 1.0,
            unit: BucketedVolQuoteUnitV14::DecimalNormal,
            risk_weight: 0.0,
            concentration_group: 0,
        }],
        concentration_thresholds: vec![100.0],
        within_bucket_correlations: vec![vec![vec![1.0]]],
        between_bucket_correlations: vec![vec![1.0]],
        curvature_within_bucket_correlations: vec![vec![vec![1.0]]],
        curvature_between_bucket_correlations: vec![vec![1.0]],
        curvature_convention: BucketedCurvatureConventionV14::SymmetricRepricingProxy,
    })
    .unwrap();
    let request = ConvertibleCurveQuoteUpfrontRequestV14 {
        market: &market,
        legal_sets: &legal_sets,
        decision_nodes: &nodes,
        compression: &compression,
        novations: &novations,
        hedges: &hedges,
        limits: &limits,
        scenario_weights: &weights,
        bucketed_margin: &bucketed,
        max_evaluations: 128,
    };
    for missing in [vec![], vec![node(1, 3.0)]] {
        let mut bad = tapes.clone();
        bad[1].nodes = missing;
        assert!(
            matches!(prepare_convertible_curve_quote_upfront_grid_v14(&request, |_| Ok(bad)),
                Err(ConvertibleCurveQuoteSearchErrorV14::Input(ConvertibleCurveQuoteErrorV14::InvalidInput(message))) if message.contains("ASCOT recall")
            )
        );
    }
    for (claim, dates) in [
        ("", vec![next]),
        ("h", vec![]),
        ("h", vec![next, next]),
        ("h", vec![next, as_of]),
    ] {
        let mut invalid_axes = hedges.clone();
        invalid_axes[0].instrument = ConvertibleUpfrontHedgeKindV14::AscotRecall {
            claim_id: claim.into(),
            recall_dates: dates,
            alternative: 0,
        };
        let invalid = ConvertibleCurveQuoteUpfrontRequestV14 {
            hedges: &invalid_axes,
            ..request
        };
        assert!(
            prepare_convertible_curve_quote_upfront_grid_v14(&invalid, |_| panic!(
                "invalid claim reached pricer"
            ))
            .is_err()
        );
    }
    let grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&request, |_| Ok(tapes.clone())).unwrap();
    let exhaustive =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&grid).unwrap();
    let bnb = solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&grid).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert!(bnb.pruned_points > 0);
    assert!(verify_convertible_curve_quote_upfront_enclosures_v14(&grid).unwrap() > 0);
    // The destination has an extra observation: time 1 is node 2 there,
    // but node 1 in the source set. Both limits must see the same cash.
    let mut dated = hedges[2..].to_vec();
    dated[0].quantity_choices = vec![1];
    let mut margin_tape = tapes[2].clone();
    margin_tape.nodes[0].time_index = 2;
    margin_tape.nodes[0].delta_channels = vec![Dual2::from_value(6.0)];
    let posted = |id: &str, set: Option<&str>, time| {
        stress_limit(
            id,
            "down",
            set,
            ConvertibleStressLimitMetric::PostedIm { time },
            None,
            Some(10.0),
        )
    };
    let dated_limits = [
        posted("all", None, 1.0),
        posted("set", Some("dest_set"), 1.0),
    ];
    let dated_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        compression: &[],
        novations: &[],
        hedges: &dated,
        limits: &dated_limits,
        ..request
    };
    let dated_grid = prepare_convertible_curve_quote_upfront_grid_v14(&dated_request, |_| {
        Ok(vec![margin_tape.clone()])
    })
    .unwrap();
    let dated_report =
        solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&dated_grid).unwrap();
    assert_eq!(dated_report.winner.unwrap().limits, [6.0, 6.0]);
    let missing = [posted("all", None, 0.5)];
    let missing_date = ConvertibleCurveQuoteUpfrontRequestV14 {
        limits: &missing,
        ..dated_request
    };
    assert!(
        prepare_convertible_curve_quote_upfront_grid_v14(&missing_date, |_| Ok(vec![
            margin_tape.clone()
        ]))
        .is_err()
    );
    margin_tape.nodes[0]
        .vega_channels
        .push(BucketedVegaInputV14 {
            factor_id: "unregistered".into(),
            volatility: Dual2::from_value(0.2),
            cash_vega_per_unit_vol: Dual2::from_value(1.0),
        });
    assert!(
        prepare_convertible_curve_quote_upfront_grid_v14(&dated_request, |_| Ok(vec![margin_tape]))
            .is_err()
    );
    // Tape order differs from path order. Grouping by path drops the small
    // middle cash flow when added between the opposing large legs.
    let mut single = hedges[..1].to_vec();
    single[0].premium_cash_per_long_unit = 3.0;
    single[0].execution = Default::default();
    let mut cancel_tape = tapes[0].clone();
    cancel_tape.nodes = [(0, 1e19), (2, -1e19), (1, 20.0)]
        .into_iter()
        .map(|(path, cash)| {
            let mut x = node(0, cash);
            x.path = path;
            x
        })
        .collect();
    let cancel_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        compression: &[],
        novations: &[],
        hedges: &single,
        limits: &[],
        ..request
    };
    let cancel_grid = prepare_convertible_curve_quote_upfront_grid_v14(&cancel_request, |_| {
        Ok(vec![cancel_tape])
    })
    .unwrap();
    let oracle =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&cancel_grid).unwrap();
    let pruned =
        solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&cancel_grid).unwrap();
    assert_eq!(oracle.winner.as_ref().unwrap().rank, 1);
    assert!(
        oracle.financial_bits_equal(&pruned),
        "oracle={oracle:?} pruned={pruned:?}"
    );
    verify_convertible_curve_quote_upfront_enclosures_v14(&cancel_grid).unwrap();

    let mut bad = bnb.clone();
    bad.winner.as_mut().unwrap().rank ^= 1;
    assert!(bad.validate_against(&grid).is_err());
    let mut bad = bnb.clone();
    bad.priced_leaves = 0;
    bad.pruned_points = bad.canonical_points;
    assert!(bad.validate_against(&grid).is_err());

    let mut malformed = compression.clone();
    malformed[0].leg.face_per_lot = 100.0;
    let invalid = ConvertibleCurveQuoteUpfrontRequestV14 {
        compression: &malformed,
        ..request
    };
    assert!(
        prepare_convertible_curve_quote_upfront_grid_v14(&invalid, |_| Ok(tapes.clone())).is_err()
    );
    let mut mismatched = novations.clone();
    mismatched[0].face_per_lot = 2.0;
    let invalid = ConvertibleCurveQuoteUpfrontRequestV14 {
        novations: &mismatched,
        ..request
    };
    assert!(
        prepare_convertible_curve_quote_upfront_grid_v14(&invalid, |_| Ok(tapes.clone())).is_err()
    );
    let mut duplicate = novations.clone();
    duplicate[0].destination_set = duplicate[0].source_set.clone();
    duplicate[0].destination_trade = duplicate[0].source_trade.clone();
    let invalid = ConvertibleCurveQuoteUpfrontRequestV14 {
        novations: &duplicate,
        ..request
    };
    assert!(
        prepare_convertible_curve_quote_upfront_grid_v14(&invalid, |_| Ok(tapes.clone())).is_err()
    );
    let mut large = compression[..1].to_vec();
    large[0].leg.max_removed_lots = (usize::MAX / 2) as u64;
    let prefix = ConvertibleCurveQuoteUpfrontRequestV14 {
        compression: &large,
        novations: &[],
        hedges: &[],
        limits: &[],
        max_evaluations: 2,
        ..request
    };
    let prefix_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&prefix, |_| Ok(vec![])).unwrap();
    let oracle =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&prefix_grid).unwrap();
    let pruned =
        solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&prefix_grid).unwrap();
    assert!(oracle.financial_bits_equal(&pruned));
    verify_convertible_curve_quote_upfront_enclosures_v14(&prefix_grid).unwrap();
    let winner = exhaustive.winner.as_ref().unwrap();
    // Each novation saves 0.8 execution cash but increases legal-set IM
    // from 1 to 3; the former zero-binding omission incorrectly selected it.
    assert_eq!(winner.decision_indices[..4], [1, 1, 0, 0]);
    assert_eq!(winner.stage_remaining_signed_lots[2][0][0], 2);
    assert_eq!(winner.stage_remaining_signed_lots[1][0][1], -2);
    assert_eq!(winner.stage_remaining_signed_lots[1][1][0], 0);
    assert_eq!(winner.stage_remaining_signed_lots[2][1][1], 0);
    let q_root = winner.decision_indices[4] as f64;
    let q_up = winner.decision_indices[5] as f64;
    let q_down = winner.decision_indices[6] as f64;
    let branch_expectation = (winner.stage_execution_fees[0] - winner.stage_cash[0])
        + 0.6 * (winner.stage_execution_fees[1] - winner.stage_cash[1])
        + 0.4 * (winner.stage_execution_fees[2] - winner.stage_cash[2])
        + 0.6 * (q_root * 1.0 + q_up * 3.0)
        + 0.4 * (q_root * 2.0 + q_down * 4.0)
        + 0.6 * 1.0
        + 0.4 * 1.0;
    assert!((winner.objective - branch_expectation).abs() < 1e-12);

    let mut mandatory_novations = novations.clone();
    for axis in &mut mandatory_novations {
        axis.lot_choices = vec![1];
    }
    let forced_request = ConvertibleCurveQuoteUpfrontRequestV14 {
        novations: &mandatory_novations,
        ..request
    };
    let forced_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&forced_request, |_| Ok(tapes.clone()))
            .unwrap();
    let forced =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&forced_grid).unwrap();
    let forced = forced.winner.unwrap();
    assert_eq!(forced.stage_remaining_signed_lots[1][1][0], 1);
    assert_eq!(forced.stage_remaining_signed_lots[2][1][1], -1);
    // Two CSAs now carry |-2| and |1|; both empty-destination legs count.
    let cash_cost = forced.stage_execution_fees[0] - forced.stage_cash[0]
        + 0.6 * (forced.stage_execution_fees[1] - forced.stage_cash[1])
        + 0.4 * (forced.stage_execution_fees[2] - forced.stage_cash[2]);
    assert!((forced.objective - cash_cost - 3.0).abs() < 1e-12);
    for budget in [0, 1] {
        let empty_request = ConvertibleCurveQuoteUpfrontRequestV14 {
            compression: &[],
            novations: &[],
            hedges: &[],
            max_evaluations: budget,
            ..request
        };
        let empty =
            prepare_convertible_curve_quote_upfront_grid_v14(&empty_request, |_| Ok(vec![]))
                .unwrap();
        let a =
            solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&empty).unwrap();
        let b = solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&empty).unwrap();
        a.validate_against(&empty).unwrap();
        b.validate_against(&empty).unwrap();
        assert!(a.financial_bits_equal(&b));
        assert_eq!(b.priced_leaves, budget);
        assert_eq!(b.winner.is_some(), budget == 1);
    }

    let mut overlapping = nodes.clone();
    overlapping[2].scenario_ids = vec!["up".into()];
    let mut missing_parent = nodes.clone();
    missing_parent.push(ConvertibleDecisionNodeV14 {
        id: "grandchild_bad".into(),
        parent: Some(1),
        decision_date: next,
        scenario_ids: vec!["down".into()],
    });
    let mut early_child = nodes.clone();
    early_child[1].decision_date = as_of.add_days(-1);
    let mut missing_root = nodes.clone();
    missing_root[0].scenario_ids = vec!["up".into()];
    for bad_nodes in [overlapping, missing_parent, early_child, missing_root] {
        let invalid_request = ConvertibleCurveQuoteUpfrontRequestV14 {
            decision_nodes: &bad_nodes,
            ..request
        };
        assert!(
            prepare_convertible_curve_quote_upfront_grid_v14(&invalid_request, |_| {
                Ok(tapes.clone())
            })
            .is_err()
        );
    }
}

#[test]
fn w14_r3_f07_row_scale_invariant_and_nonroot_rejection() {
    use ql_ad::Dual2;
    use ql_portfolio::implicit_convertible_quote_pullback;
    let build = |scale: f64, offset: f64| {
        implicit_convertible_quote_pullback::<2>(
            &[3.0],
            &["q".into()],
            &[3.0],
            &[1.0],
            move |k, q| Ok(vec![(k[0] - q[0] + Dual2::from_value(offset)) * scale]),
            |k, _| Ok(k.to_vec()),
        )
    };
    for scale in [2.0_f64.powi(40), 2.0_f64.powi(-40)] {
        assert!(build(scale, 0.0).is_ok());
    }
    assert!(build(2.0_f64.powi(-40), 1e-4).is_err());
}

#[test]
fn w16_upfront_zero_volatility_uses_atm_right_jet_and_positive_tiny_formula() {
    use ql_portfolio::*;
    use ql_xva::BucketedVolQuoteUnitV14;
    let expiry = Date::from_days(365);
    let mut spec = ConvertibleCurveQuoteSpecV14 {
        as_of: Date::EPOCH,
        currency: ccb::Currency::Usd,
        curves: vec![ConvertibleCurveBlockV14 {
            id: "d".into(),
            role: ConvertibleCurveRoleV14::Discount,
            pillar_dates: vec![expiry],
        }],
        quote_ids: vec!["d".into(), "vol".into(), "spot".into()],
        quote_units: vec![1.0; 3],
        slots: vec![
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: Date::EPOCH,
                    end: expiry,
                    accrual: 1.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
            },
            ConvertibleCurveQuoteSlotV14::Spot {
                equity_id: "eq".into(),
            },
        ],
    };
    let config = ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![[0.5, 1.2]; 3],
        root_coordinate_tolerance: 1e-10,
        residual_tolerance: 1e-10,
        max_iterations: 100,
        max_scaled_condition: 1e10,
    };
    let hedge = ConvertibleUpfrontHedgeAxisV14 {
        id: "call".into(),
        node: 0,
        netting_set_id: "set".into(),
        currency: ccb::Currency::Usd,
        instrument: ConvertibleUpfrontHedgeKindV14::EquityOption {
            equity_id: "eq".into(),
            vol_factor_id: "vol".into(),
            strike: 100.0,
            expiry,
            is_call: true,
        },
        settlement_date: expiry,
        premium_cash_per_long_unit: 0.0,
        quantity_choices: vec![1],
        execution: Default::default(),
    };
    for sigma in [0.0, 1e-16, 0.005] {
        let market =
            bootstrap_convertible_curve_quotes_v14(&spec, [0.0, sigma, 100.0], &config).unwrap();
        let tape =
            price_upfront_hedge_unit_tapes_v14(&market, std::slice::from_ref(&hedge)).unwrap();
        let node = &tape[0].nodes[0];
        let phi = 1.0 / std::f64::consts::TAU.sqrt();
        assert!((node.mark.d1[1] - phi).abs() < 1e-14);
        assert!((node.mark.val - sigma * phi).abs() < 1e-14);
        if sigma == 0.005 {
            assert_eq!(node.curvature_repricing[0].down_value.val, 0.0);
        }
    }
    spec.slots[1] = ConvertibleCurveQuoteSlotV14::Volatility {
        factor_id: "vol".into(),
        unit: BucketedVolQuoteUnitV14::DecimalLognormal,
    };
    for sigma in [0.0, 1e-18, 1e-12] {
        let market =
            bootstrap_convertible_curve_quotes_v14(&spec, [0.0, sigma, 100.0], &config).unwrap();
        let tape =
            price_upfront_hedge_unit_tapes_v14(&market, std::slice::from_ref(&hedge)).unwrap();
        let node = &tape[0].nodes[0];
        let atm_vega = 100.0 / std::f64::consts::TAU.sqrt();
        let expected = sigma * atm_vega;
        close(node.mark.val, expected, expected * 2e-14);
        close(node.mark.d1[1], atm_vega, 1e-13);
        close(
            node.vega_channels[0].cash_vega_per_unit_vol.val,
            atm_vega,
            1e-13,
        );
        close(
            node.curvature_repricing[0].up_value.val,
            1.15 * expected,
            expected * 2e-14,
        );
        close(
            node.curvature_repricing[0].down_value.val,
            0.85 * expected,
            expected * 2e-14,
        );
        if sigma == 0.0 {
            // Preserve the deterministic intrinsic tie on the spot lane.
            assert_eq!(node.mark.d1[2], 1.0);
        } else {
            close(node.mark.d2[1][2], 0.5 * atm_vega / 100.0, 2e-14);
        }
    }
    let mut market =
        bootstrap_convertible_curve_quotes_v14(&spec, [0.0, 0.0, 100.0], &config).unwrap();
    market.curves.external_quotes[2] = ql_ad::Dual2::from_value(-1.0);
    assert!(price_upfront_hedge_unit_tapes_v14(&market, &[hedge]).is_err());
}

mod curve_quote_tests {
    use ql_ad::Dual2;
    use ql_portfolio::*;
    use ql_time::Date;

    #[test]
    fn deposit_quote_lifts_discount_pillar_to_dual2() {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let end = as_of.add_days(365);
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![ConvertibleCurveBlockV14 {
                id: "usd-ois".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![end],
            }],
            quote_ids: vec!["dep-1y".into()],
            quote_units: vec![1.0],
            slots: vec![ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end,
                    accrual: 1.0,
                },
            }],
        };
        let result = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02],
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2]],
                root_coordinate_tolerance: 1e-8,
                residual_tolerance: 1e-10,
                max_iterations: 32,
                max_scaled_condition: 1e8,
            },
        )
        .unwrap();
        assert!(
            (result.curves.discount_and_projection[0].discounts[0].val - 1.0 / 1.02).abs() < 1e-8
        );
        assert!((result.pillar_jets[0].d1[0] + 1.0 / 1.02_f64.powi(2)).abs() < 1e-13);
        assert!((result.pillar_jets[0].d2[0][0] - 2.0 / 1.02_f64.powi(3)).abs() < 1e-13);
    }

    #[test]
    fn full_quote_jacobian_and_ift_hessian_are_unit_invariant() {
        let as_of = Date::EPOCH;
        let y1 = as_of.add_days(365);
        let y2 = as_of.add_days(730);
        let coupon = |start, end| ConvertibleCurveCouponV14 {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 1.0,
        };
        let coupons = vec![coupon(as_of, y1), coupon(y1, y2)];
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![ConvertibleCurveBlockV14 {
                id: "ois".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![y1, y2],
            }],
            quote_ids: vec!["deposit".into(), "spot".into(), "ois".into()],
            quote_units: vec![1.0; 3],
            slots: vec![
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::Deposit {
                        curve: 0,
                        start: as_of,
                        end: y1,
                        accrual: 1.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Spot {
                    equity_id: "equity".into(),
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 1,
                    helper: ConvertibleCurveHelperV14::OisSwap {
                        discount_curve: 0,
                        start: as_of,
                        fixed: coupons.clone(),
                        floating: coupons,
                    },
                },
            ],
        };
        let config = ConvertibleCurveBootstrapConfigV14 {
            coordinate_brackets: vec![[0.5, 1.2]; 3],
            root_coordinate_tolerance: 1e-12,
            residual_tolerance: 1e-12,
            max_iterations: 64,
            max_scaled_condition: 1e8,
        };
        let quotes = [0.03, 100.0, 0.035];
        let base = bootstrap_convertible_curve_quotes_v14(&spec, quotes, &config).unwrap();
        let jacobian = base.normalized_quote_jacobian().unwrap();
        assert_eq!(jacobian.len(), 2);
        assert_eq!(jacobian[0].len(), 3);
        assert!((jacobian[0][0] + 1.03).abs() < 1e-13);
        assert!((jacobian[1][0] + 0.035).abs() < 1e-13);
        assert!((jacobian[1][2] + 1.035).abs() < 1e-13);
        assert_eq!(jacobian[0][1], 0.0);
        assert_eq!(jacobian[1][1], 0.0);
        let expected_mixed = 1.0 / ((1.0 + quotes[0]).powi(2) * (1.0 + quotes[2]).powi(2));
        assert!((base.pillar_jets[1].d2[0][2] - expected_mixed).abs() < 1e-12);
        assert_eq!(base.pillar_jets[1].d2[0][2], base.pillar_jets[1].d2[2][0]);
        for units in [[1e-4, 1.0, 1e-2], [1e-2, 1e-4, 1e-4]] {
            let mut scaled = spec.clone();
            scaled.quote_units = units.to_vec();
            let result = bootstrap_convertible_curve_quotes_v14::<3>(
                &scaled,
                std::array::from_fn(|i| quotes[i] * units[i]),
                &config,
            )
            .unwrap();
            let normalized = result.normalized_quote_jacobian().unwrap();
            for (row, expected) in normalized.iter().zip(&jacobian) {
                for (actual, expected) in row.iter().zip(expected) {
                    assert!((actual - expected).abs() < 1e-12);
                }
            }
            assert!((result.scaled_condition - base.scaled_condition).abs() < 1e-12);
            assert!(result.max_scaled_solve_residual < 1e-14);
            for (jet, reference) in result.pillar_jets.iter().zip(&base.pillar_jets) {
                assert!((jet.val - reference.val).abs() < 1e-14);
                for i in 0..3 {
                    assert!((jet.d1[i] * units[i] - reference.d1[i]).abs() < 1e-12);
                    for j in 0..3 {
                        assert!(
                            (jet.d2[i][j] * units[i] * units[j] - reference.d2[i][j]).abs() < 1e-11
                        );
                    }
                }
            }
            assert!((result.curves.external_quotes[1].val - 100.0).abs() < 1e-12);
        }
    }

    #[test]
    fn risk_rejects_non_differentiable_margin_channels() {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let end = as_of.add_days(365);
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![ConvertibleCurveBlockV14 {
                id: "usd".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![end],
            }],
            quote_ids: vec!["q".into()],
            quote_units: vec![1.0],
            slots: vec![ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end,
                    accrual: 1.0,
                },
            }],
        };
        let market = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02],
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2]],
                root_coordinate_tolerance: 1e-8,
                residual_tolerance: 1e-10,
                max_iterations: 32,
                max_scaled_condition: 1e8,
            },
        )
        .unwrap();
        let error = evaluate_convertible_curve_quote_risk_v14(&market, |_| {
            Ok(ConvertibleCurveQuoteRiskV14 {
                channels: std::array::from_fn(|_| Dual2::from_value(0.0)),
                horizon_times: vec![1.0],
                exposure: vec![Dual2::from_value(0.0)],
                initial_margin: vec![Dual2::from_value(0.0)],
                non_differentiable: true,
            })
        })
        .unwrap_err();
        assert_eq!(error, ConvertibleCurveQuoteErrorV14::NonDifferentiable);
    }

    #[test]
    fn par_cds_uses_the_credit_role_discount_curve() {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let end = as_of.add_days(365);
        let coupon = ConvertibleCurveCouponV14 {
            accrual_start: as_of,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 1.0,
        };
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![
                ConvertibleCurveBlockV14 {
                    id: "discount".into(),
                    role: ConvertibleCurveRoleV14::Discount,
                    pillar_dates: vec![end],
                },
                ConvertibleCurveBlockV14 {
                    id: "projection".into(),
                    role: ConvertibleCurveRoleV14::Projection,
                    pillar_dates: vec![end],
                },
                ConvertibleCurveBlockV14 {
                    id: "credit".into(),
                    role: ConvertibleCurveRoleV14::Credit {
                        issuer_id: "issuer".into(),
                        recovery: 0.4,
                        discount_curve: 1,
                    },
                    pillar_dates: vec![end],
                },
            ],
            quote_ids: vec!["dep".into(), "irs".into(), "cds".into()],
            quote_units: vec![1.0; 3],
            slots: vec![
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::Deposit {
                        curve: 0,
                        start: as_of,
                        end,
                        accrual: 1.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 1,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::IrsSwap {
                        discount_curve: 0,
                        projection_curve: 1,
                        fixed: vec![coupon.clone()],
                        floating: vec![coupon.clone()],
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 2,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::ParCds {
                        credit_curve: 0,
                        step_in: as_of,
                        cash_settlement: as_of.add_days(3),
                        coupons: vec![coupon],
                        accrued_rebate: 0.0,
                    },
                },
            ],
        };
        let result = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02, 0.03, 0.04],
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2], [0.5, 1.2], [1e-8, 1.0]],
                root_coordinate_tolerance: 1e-10,
                residual_tolerance: 1e-11,
                max_iterations: 64,
                max_scaled_condition: 1e10,
            },
        )
        .unwrap();
        let credit = &result.curves.credit[0];
        let cds = ql_credit::CreditDefaultSwap {
            side: ql_credit::ProtectionSide::Buyer,
            notional: 1.0,
            running_spread: 0.04,
            recovery_rate: 0.4,
            payment_times: vec![1.0],
            accrual_fractions: vec![1.0],
        };
        let value = ql_credit::IsdaCdsEngine::try_price(
            &cds,
            &result.curves.discount_and_projection[1],
            credit,
        )
        .unwrap();
        assert!(value.npv.val.abs() < 1e-9);
    }
}
