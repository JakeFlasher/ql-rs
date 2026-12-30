use ccb::{
    CbPricingError, CbSchemaVersion, ChinaExchangeCalendar, ConversionSettlementTerms,
    ConversionTerms, ConvertibleBondSpec, ConvertibleMarketSnapshot, CreditCurveSnapshot,
    CreditSupport, Currency, CurveExtrapolation, DefaultTerms, DiscountCurveSnapshot,
    EventStateKey, HwHazardCbModel, InstrumentClass, InstrumentId, LsmcConfig,
    TransferRestrictions, Venue, factor_psd_covariance, fit_hybrid_cb_chebyshev_slice, hw_b_kernel,
    hw_c_kernel, hw_d_kernel, hw_e_kernel, hw_gaussian_step, interpolate_slv_leverage,
    price_hybrid_amc_cb, price_lsmc_cb_with_slv,
};
use ql_models::{CalibratedSlvModel, HestonParams, HullWhite1F, SlvLeverageSlice};
use ql_time::Date;

#[test]
fn fractional_default_compensator_is_exact_and_bounded() {
    let lambda = 0.2;
    let eta = 0.5;
    let compensator = ccb::default_jump_compensator(lambda, eta);
    let survival = (-lambda).exp();
    let expected = -((1.0 - eta) + eta * survival).ln();
    assert!((compensator - expected).abs() < 1e-15);
    assert_eq!(ccb::default_jump_compensator(0.0, eta), 0.0);
    assert_eq!(ccb::default_jump_compensator(1_000.0, 1.0), 1_000.0);
    assert!(ccb::default_jump_compensator(-1.0, eta).is_nan());
}

fn event_state() -> EventStateKey {
    EventStateKey {
        valuation_date: Date::from_ymd(2024, 1, 3).unwrap(),
        event_version: ccb::EventLedgerVersion("test".into()),
        calendar_version: "test-calendar".into(),
        venue_code: "SSE".into(),
        conversion_ratio_bits: 1.0f64.to_bits(),
        conversion_price_bits: 100.0f64.to_bits(),
        principal_bits: 100.0f64.to_bits(),
        soft_call_active: false,
        reset_active: false,
        conditional_put_active: false,
        in_call_waiver: false,
        trigger_counters: Vec::new(),
    }
}

fn simple_contract(restricted: bool) -> ccb::ResolvedConvertibleBond {
    let valuation = Date::from_ymd(2024, 1, 3).unwrap();
    let maturity = Date::from_ymd(2025, 1, 3).unwrap();
    let spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("hybrid-test").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: TransferRestrictions {
            restricted,
            conversion_lockup_until: None,
        },
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation,
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date: maturity,
        coupons: Vec::new(),
        conversion: ConversionTerms {
            window_start: valuation,
            window_end: maturity,
            initial_ratio: 1.0,
            initial_price: 100.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: Vec::new(),
            exchangeable_dividend_rule: ccb::ExchangeableDividendRule::default(),
        },
        issuer_calls: Vec::new(),
        holder_puts: Vec::new(),
        resets: Vec::new(),
        make_whole: None,
        corporate_actions: Vec::new(),
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    }
    .validate()
    .unwrap();
    let calendar = ChinaExchangeCalendar::for_horizon(
        Venue::Sse,
        2024,
        2026,
        ccb::CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year: 2026 },
    )
    .unwrap();
    ccb::resolve_contract(spec, &calendar, valuation, None).unwrap()
}

fn market(hazard: Option<f64>) -> ConvertibleMarketSnapshot {
    let valuation = Date::from_ymd(2024, 1, 3).unwrap();
    ConvertibleMarketSnapshot::try_new(
        valuation,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation,
            times: vec![0.5, 1.0, 2.0],
            discounts: vec![
                (-0.02f64 * 0.5).exp(),
                (-0.02f64).exp(),
                (-0.02f64 * 2.0).exp(),
            ],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        hazard.map(|value| CreditCurveSnapshot {
            reference_date: valuation,
            pillar_times: vec![0.5, 1.0, 2.0],
            hazard_rates: vec![value; 3],
            recovery_rate: 0.4,
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        Some(ccb::EquityVolSnapshot {
            valuation_date: valuation,
            spot: 100.0,
            flat_volatility: 0.2,
            min_time: 0.0,
            max_time: 10.0,
        }),
        100.0,
        Vec::new(),
        None,
        None,
    )
    .unwrap()
}

#[test]
fn small_parameter_gaussian_step_and_singular_factor_are_finite() {
    let step = hw_gaussian_step(1e-8, 0.02, 2e-8, 0.03, 0.5, 0.5, -0.5, 1.0, 0.0, 0.0).unwrap();
    assert!((hw_b_kernel(1e-8, 1.0) - 1.0).abs() < 1e-8);
    assert!((hw_c_kernel(1e-8, 1.0) - 1.0 / 3.0).abs() < 1e-8);
    assert!((hw_e_kernel(1e-8, 1.0) - 0.5).abs() < 1e-8);
    assert!((hw_d_kernel(1e-8, 2e-8, 1.0) - 0.5).abs() < 1e-8);
    let factor = factor_psd_covariance(step.covariance).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            let reconstructed = (0..4)
                .map(|column| factor[i][column] * factor[j][column])
                .sum::<f64>();
            assert!((reconstructed - step.covariance[i][j]).abs() < 1e-8);
        }
    }
    for correlations in [(1.0, 0.0, 0.0), (0.5, 0.5, -0.5)] {
        let covariance = hw_gaussian_step(
            0.03,
            0.02,
            0.5,
            0.2,
            correlations.0,
            correlations.1,
            correlations.2,
            0.25,
            0.0,
            0.0,
        )
        .unwrap()
        .covariance;
        assert!(factor_psd_covariance(covariance).is_ok());
    }
}

#[test]
fn model_validation_and_hull_white_round_trip_are_strict() {
    let model = HwHazardCbModel::from_hull_white(
        HullWhite1F {
            a: 1e-8,
            sigma: 0.02,
        },
        0.4,
        0.2,
        0.5,
        0.5,
        -0.5,
        0.5,
    );
    model.validate().unwrap();
    assert_eq!(
        model.hull_white(),
        HullWhite1F {
            a: 1e-8,
            sigma: 0.02
        }
    );
    let mut invalid = model;
    invalid.rate_hazard_correlation = -0.8;
    assert!(matches!(
        invalid.validate(),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn slv_time_interpolation_is_calendar_and_forward_coordinate_based() {
    let slv = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.0,
            rho: 0.0,
        },
        mixing_fraction: 1.0,
        slices: vec![
            SlvLeverageSlice {
                time: 0.0,
                log_moneyness_grid: vec![-1.0, 1.0],
                leverage: vec![0.8, 1.2],
            },
            SlvLeverageSlice {
                time: 2.0,
                log_moneyness_grid: vec![-1.0, 1.0],
                leverage: vec![1.2, 1.6],
            },
        ],
    };
    assert!((interpolate_slv_leverage(&slv, 1.0, 0.0) - 1.2).abs() < 1e-12);
    assert!((interpolate_slv_leverage(&slv, -1.0, 0.0) - 1.0).abs() < 1e-12);
    assert_eq!(
        interpolate_slv_leverage(
            &CalibratedSlvModel {
                heston: slv.heston,
                mixing_fraction: 1.0,
                slices: Vec::new(),
            },
            1.0,
            0.0
        ),
        1.0
    );
}

#[test]
fn conditional_slice_falls_back_on_context_and_domain_mismatch() {
    let key = event_state();
    let slice = fit_hybrid_cb_chebyshev_slice(
        1.0,
        0.1,
        1e-8,
        key.clone(),
        (3.0, 5.0),
        (-1.0, 1.0),
        5,
        |log_spot, rate_z| Ok(log_spot * log_spot + rate_z * rate_z),
    )
    .unwrap();
    let (value, fallback) = slice
        .eval_or_fallback(4.0, 0.0, 0.1, &key, || Ok(-1.0))
        .unwrap();
    assert!(!fallback && (value - 16.0).abs() < 1e-8);
    let (_, fallback) = slice
        .eval_or_fallback(6.0, 0.0, 0.1, &key, || Ok(7.0))
        .unwrap();
    assert!(fallback);
    let (_, fallback) = slice
        .eval_or_fallback(4.0, 0.0, 0.3, &key, || Ok(8.0))
        .unwrap();
    assert!(fallback);
}

#[test]
fn zero_factor_hybrid_and_slv_reduce_to_canonical_lsmc() {
    let contract = simple_contract(true);
    let market = market(None);
    let config = LsmcConfig {
        num_paths: 16,
        steps_per_year: 8,
        basis_degree: 0,
        ..LsmcConfig::default()
    };
    let baseline = ccb::price_lsmc_cb(&contract, &market, &config).unwrap();
    let hybrid = price_hybrid_amc_cb(
        &contract,
        &market,
        &HwHazardCbModel {
            rate_mean_reversion: 1e-8,
            rate_volatility: 0.0,
            hazard_mean_reversion: 0.5,
            hazard_log_volatility: 0.0,
            equity_rate_correlation: 0.0,
            equity_hazard_correlation: 0.0,
            rate_hazard_correlation: 0.0,
            default_stock_jump_fraction: 1.0,
        },
        None,
        &config,
    )
    .unwrap();
    assert!((hybrid.total_price - baseline.total_price).abs() < 1e-12);
    let slv = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.0,
            rho: 0.0,
        },
        mixing_fraction: 1.0,
        slices: vec![SlvLeverageSlice {
            time: 0.0,
            log_moneyness_grid: vec![-1.0, 1.0],
            leverage: vec![1.0, 1.0],
        }],
    };
    let slv_report = price_lsmc_cb_with_slv(&contract, &market, &config, &slv).unwrap();
    assert!((slv_report.total_price - baseline.total_price).abs() < 1e-12);
}

#[test]
fn curve_fit_and_survival_weighted_simple_debt_are_finite() {
    let contract = simple_contract(true);
    let config = LsmcConfig {
        num_paths: 128,
        steps_per_year: 24,
        basis_degree: 0,
        ..LsmcConfig::default()
    };
    let model = HwHazardCbModel {
        rate_mean_reversion: 1e-8,
        rate_volatility: 0.05,
        hazard_mean_reversion: 0.5,
        hazard_log_volatility: 0.0,
        equity_rate_correlation: 0.0,
        equity_hazard_correlation: 0.0,
        rate_hazard_correlation: 0.0,
        default_stock_jump_fraction: 1.0,
    };
    let report = price_hybrid_amc_cb(&contract, &market(None), &model, None, &config).unwrap();
    assert!(report.total_price.is_finite());
    let risk_free = 100.0 * (-0.02f64).exp();
    assert!(
        (report.total_price - risk_free).abs()
            < 2.5 * report.monte_carlo_confidence_interval().standard_error + 1e-8
    );
    let risky = price_hybrid_amc_cb(&contract, &market(Some(0.08)), &model, None, &config).unwrap();
    let expected = 100.0 * (-0.1f64).exp() + 0.4 * 100.0 * 0.08 * (-0.1f64).exp_m1().abs() / 0.1;
    assert!(
        (risky.total_price - expected).abs()
            < 2.5 * risky.monte_carlo_confidence_interval().standard_error + 1e-8
    );
    assert!(risky.total_price.is_finite() && risky.total_price <= report.total_price + 1e-8);
    for correlations in [(1.0, 0.0, 0.0), (0.5, 0.5, -0.5)] {
        let boundary_model = HwHazardCbModel {
            equity_rate_correlation: correlations.0,
            equity_hazard_correlation: correlations.1,
            rate_hazard_correlation: correlations.2,
            ..model
        };
        assert!(
            price_hybrid_amc_cb(
                &contract,
                &market(Some(0.08)),
                &boundary_model,
                None,
                &config
            )
            .unwrap()
            .total_price
            .is_finite()
        );
    }
}

#[test]
fn nontrivial_slv_path_uses_left_adapted_variance_without_recentring() {
    let contract = simple_contract(false);
    let market = market(None);
    let config = LsmcConfig {
        num_paths: 64,
        steps_per_year: 16,
        basis_degree: 0,
        ..LsmcConfig::default()
    };
    let slv = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.3,
            theta: 0.05,
            sigma_v: 0.45,
            rho: -0.6,
        },
        mixing_fraction: 0.7,
        slices: vec![
            SlvLeverageSlice {
                time: 0.0,
                log_moneyness_grid: vec![-1.0, 1.0],
                leverage: vec![0.9, 1.1],
            },
            SlvLeverageSlice {
                time: 1.0,
                log_moneyness_grid: vec![-1.0, 1.0],
                leverage: vec![1.0, 1.2],
            },
        ],
    };
    let report = price_lsmc_cb_with_slv(&contract, &market, &config, &slv).unwrap();
    assert!(report.total_price.is_finite());
}

fn resolve_spec(spec: ConvertibleBondSpec, valuation: Date) -> ccb::ResolvedConvertibleBond {
    let calendar = ChinaExchangeCalendar::for_horizon(
        Venue::Sse,
        2024,
        2026,
        ccb::CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year: 2026 },
    )
    .unwrap();
    ccb::resolve_contract(spec.validate().unwrap(), &calendar, valuation, None).unwrap()
}

fn config(paths: usize) -> LsmcConfig {
    LsmcConfig {
        num_paths: paths,
        steps_per_year: 12,
        basis_degree: 2,
        ..Default::default()
    }
}

fn constant_slv(variance: f64) -> CalibratedSlvModel<f64> {
    CalibratedSlvModel {
        heston: HestonParams {
            v0: variance,
            theta: variance,
            kappa: 1.0,
            sigma_v: 0.0,
            rho: 0.0,
        },
        mixing_fraction: 1.0,
        slices: vec![],
    }
}

fn put_on(date: Date, price: f64) -> ccb::HolderPutWindow {
    ccb::HolderPutWindow {
        start_date: date,
        end_date: date,
        price,
        notice_days: 0,
        trigger: None,
        clean_price: false,
    }
}

fn call_on(date: Date, price: f64) -> ccb::IssuerCallWindow {
    ccb::IssuerCallWindow {
        start_date: date,
        end_date: date,
        price,
        notice_days: 0,
        trigger: None,
        clean_price: false,
        hard_protection_until: None,
        call_waivers: vec![],
    }
}

fn fixed_coupon(start: Date, end: Date, cash: f64) -> ccb::CouponPeriod {
    ccb::CouponPeriod {
        start_date: start,
        end_date: end,
        payment_date: end,
        kind: ccb::CouponKind::Fixed {
            rate: cash / 100.0 * 365.0 / (end - start) as f64,
        },
        day_count: ccb::DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected} (tol {tolerance})"
    );
}

#[test]
fn ou_covariances_match_independent_quadrature_and_cutoff_limits() {
    fn integral(f: impl Fn(f64) -> f64, h: f64) -> f64 {
        let n = 10_000;
        (0..n)
            .map(|i| f((i as f64 + 0.5) * h / n as f64))
            .sum::<f64>()
            * h
            / n as f64
    }
    assert_close(
        hw_d_kernel(0.0, 1.0, 1.0),
        1.0 - 2.0 / std::f64::consts::E,
        1e-14,
    );
    for a in [0.0, 1e-8, 0.000099, 0.0001, 0.000101, 0.03] {
        for b in [0.0, 0.000999, 0.001001, 1.0, 3.0] {
            let h = 1.0;
            let kernel = |u: f64| if a == 0.0 { u } else { -(-a * u).exp_m1() / a };
            assert_close(hw_e_kernel(a, h), integral(kernel, h), 2e-9);
            assert_close(
                hw_d_kernel(a, b, h),
                integral(|u| kernel(u) * (-b * u).exp(), h),
                2e-9,
            );
            let sigmas = [0.02, 0.03];
            let rho = [0.2, -0.3, 0.1];
            let step = hw_gaussian_step(
                a, sigmas[0], b, sigmas[1], rho[0], rho[1], rho[2], h, 0.04, -0.2,
            )
            .unwrap();
            let functions = |u: f64| {
                [
                    sigmas[0] * (-a * u).exp(),
                    sigmas[0] * kernel(u),
                    sigmas[1] * (-b * u).exp(),
                    1.0,
                ]
            };
            let correlations = [
                [1.0, 1.0, rho[2], rho[0]],
                [1.0, 1.0, rho[2], rho[0]],
                [rho[2], rho[2], 1.0, rho[1]],
                [rho[0], rho[0], rho[1], 1.0],
            ];
            for (i, row) in correlations.iter().enumerate() {
                for (j, correlation) in row.iter().enumerate() {
                    let expected = integral(|u| functions(u)[i] * functions(u)[j] * correlation, h);
                    assert_close(step.covariance[i][j], expected, 2e-9);
                }
            }
        }
    }
    assert!((hw_e_kernel(1e-4 - 1e-10, 1.0) - hw_e_kernel(1e-4 + 1e-10, 1.0)).abs() < 1e-9);
    assert!(
        (hw_d_kernel(1e-4 - 1e-10, 1.0, 1.0) - hw_d_kernel(1e-4 + 1e-10, 1.0, 1.0)).abs() < 1e-9
    );
}

#[test]
fn root_put_call_conversion_default_and_priority_are_shared_by_all_amc_models() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let mut m = market(None);
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 2.0],
        values: vec![0.5; 2],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    for oos in [false, true] {
        let cfg = LsmcConfig {
            out_of_sample_evaluation: oos,
            ..config(32)
        };
        for case in 0..7 {
            let mut s = base.spec.spec.clone();
            let (expected, action) = match case {
                0 => {
                    s.holder_puts.push(put_on(today, 250.0));
                    (250.0, 2)
                }
                1 => {
                    s.transfer_restrictions.restricted = true;
                    s.issuer_calls.push(call_on(today, 90.0));
                    (90.0, 1)
                }
                2 => {
                    s.conversion.window_end = today;
                    (200.0, 0)
                }
                3 => (200.0, 0),
                4 => {
                    s.default_terms.default_date = Some(today);
                    (40.0, 3)
                }
                5 => {
                    s.conversion.mandatory_conversion_date = Some(today);
                    (200.0, 0)
                }
                _ => {
                    s.transfer_restrictions.restricted = true;
                    s.issuer_calls.push(call_on(today, 90.0));
                    s.holder_puts.push(put_on(today, 150.0));
                    (90.0, 1)
                }
            };
            let c = resolve_spec(s, today);
            for report in [
                ccb::price_lsmc_cb(&c, &m, &cfg).unwrap(),
                price_hybrid_amc_cb(&c, &m, &HwHazardCbModel::default(), None, &cfg).unwrap(),
                price_lsmc_cb_with_slv(&c, &m, &cfg, &constant_slv(0.0)).unwrap(),
            ] {
                assert_close(report.total_price, expected, 1e-10);
                assert_eq!(
                    [
                        report.exercise_summary.prob_conversion,
                        report.exercise_summary.prob_call,
                        report.exercise_summary.prob_put,
                        report.exercise_summary.prob_default
                    ][action],
                    1.0
                );
                assert_eq!(report.monte_carlo_confidence_interval().standard_error, 0.0);
            }
            if case == 6 {
                let mut c = c;
                c.event_book.conflict_policy.priority.swap(1, 2);
                assert_close(
                    ccb::price_lsmc_cb(&c, &m, &cfg).unwrap().total_price,
                    150.0,
                    1e-10,
                );
            }
        }
    }
    let mut s = base.spec.spec.clone();
    s.conversion.window_end = today;
    let c = resolve_spec(s, today);
    let greeks = ccb::evaluate_lsmc_pathwise_lr_greeks(
        &c,
        &m,
        &config(32),
        &ccb::DiagnosticsRequest::default(),
    )
    .unwrap();
    assert_close(greeks.pathwise_delta, 1.0, 1e-12);
    assert_close(greeks.bump_delta, 1.0, 1e-12);
    assert_eq!(greeks.pathwise_rho, 0.0);
    assert_eq!(greeks.pathwise_lr_vega, 0.0);
    assert_eq!(greeks.lr_gamma, 0.0);
}

#[test]
fn zero_remaining_horizon_settles_instead_of_requiring_diffusion() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let mut s = base.spec.spec;
    s.maturity_date = today;
    s.conversion.window_end = today;
    let c = resolve_spec(s, today);
    let m = market(None);
    for report in [
        ccb::price_lsmc_cb(&c, &m, &config(8)).unwrap(),
        price_hybrid_amc_cb(&c, &m, &HwHazardCbModel::default(), None, &config(8)).unwrap(),
    ] {
        assert_close(report.total_price, 100.0, 1e-12);
    }
}

#[test]
fn hybrid_and_slv_roll_coupons_partial_principal_and_future_exercise() {
    let base = simple_contract(true);
    let today = base.valuation_date;
    let payment = Date::from_ymd(2024, 7, 3).unwrap();
    let mut s = base.spec.spec.clone();
    s.coupons.push(fixed_coupon(today, payment, 4.0));
    s.corporate_actions
        .push(ccb::CorporateAction::PartialRedemption {
            effective_date: payment,
            fraction: 0.5,
            source_id: "half".into(),
        });
    let c = resolve_spec(s.clone(), today);
    let m = market(None);
    let cfg = config(256);
    let model = HwHazardCbModel {
        rate_volatility: 0.02,
        hazard_log_volatility: 0.3,
        ..Default::default()
    };
    let expected = 54.0 * m.discount_factor((payment - today) as f64 / 365.0)
        + 50.0 * m.discount_factor((c.spec.spec.maturity_date - today) as f64 / 365.0);
    let hybrid = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
    assert_close(
        hybrid.total_price,
        expected,
        4.0 * hybrid.monte_carlo_confidence_interval().standard_error + 0.02,
    );
    assert_close(hybrid.bond_floor, hybrid.total_price, 1e-10);
    let slv = price_lsmc_cb_with_slv(&c, &m, &cfg, &constant_slv(0.16)).unwrap();
    assert_close(slv.total_price, expected, 1e-9);
    s.holder_puts
        .push(put_on(Date::from_ymd(2024, 9, 3).unwrap(), 150.0));
    let put = resolve_spec(s.clone(), today);
    for report in [
        price_hybrid_amc_cb(&put, &m, &model, None, &cfg).unwrap(),
        price_lsmc_cb_with_slv(&put, &m, &cfg, &constant_slv(0.16)).unwrap(),
    ] {
        assert!(report.total_price > expected + 20.0);
        assert_eq!(report.exercise_summary.prob_put, 1.0);
        assert!(report.total_price > report.bond_floor);
    }
    s.holder_puts.clear();
    s.issuer_calls
        .push(call_on(Date::from_ymd(2024, 9, 3).unwrap(), 80.0));
    let call = resolve_spec(s, today);
    let report = price_hybrid_amc_cb(&call, &m, &model, None, &cfg).unwrap();
    assert_eq!(report.exercise_summary.prob_call, 1.0);
    assert!(report.total_price < expected - 5.0);
}

#[test]
fn constant_slv_level_and_local_variance_only_inputs_change_prices() {
    let mut s = simple_contract(false).spec.spec;
    s.conversion.window_start = s.maturity_date;
    let c = resolve_spec(s, market(None).valuation_date);
    let m = market(None);
    let cfg = config(1024);
    let low = price_lsmc_cb_with_slv(&c, &m, &cfg, &constant_slv(0.01)).unwrap();
    let high = price_lsmc_cb_with_slv(&c, &m, &cfg, &constant_slv(0.36)).unwrap();
    assert!(high.total_price > low.total_price + 8.0);
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let grid = ccb::LocalVarianceGrid {
        times: vec![0.0, 2.0],
        log_spots: vec![0.0, 10.0],
        variances: vec![0.36; 4],
    };
    let lv = price_hybrid_amc_cb(&c, &m, &model, Some(&grid), &cfg).unwrap();
    let flat = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
    assert!(lv.total_price > flat.total_price + 5.0);
}

#[test]
fn future_reset_and_high_carry_conversion_are_not_terminal_only_claims() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let reset_date = Date::from_ymd(2024, 7, 3).unwrap();
    let mut s = base.spec.spec;
    s.conversion.window_start = reset_date;
    s.resets.push(ccb::ResetRule {
        effective_date: reset_date,
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "reset".into(),
    });
    let c = resolve_spec(s, today);
    let mut m = market(None);
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 2.0],
        values: vec![0.5; 2],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let expected = 400.0 * (-0.5 * (reset_date - today) as f64 / 365.0).exp();
    let model = HwHazardCbModel {
        rate_volatility: 1e-7,
        hazard_log_volatility: 0.2,
        ..Default::default()
    };
    for report in [
        price_hybrid_amc_cb(&c, &m, &model, None, &config(64)).unwrap(),
        price_lsmc_cb_with_slv(&c, &m, &config(64), &constant_slv(0.0)).unwrap(),
    ] {
        assert_close(report.total_price, expected, 1e-5);
        assert_eq!(report.exercise_summary.prob_conversion, 1.0);
    }
}

#[test]
fn unmatched_jdcev_and_delisting_laws_do_not_receive_constant_hazard_cv() {
    let c = simple_contract(true);
    let mut m = market(Some(0.4));
    m.discount_curve.discounts = m
        .discount_curve
        .times
        .iter()
        .map(|t| (-0.2 * t).exp())
        .collect();
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    for delisting in [false, true] {
        let cfg = LsmcConfig {
            jdcev: Some(ccb::JdcevParams {
                hazard_equity_elasticity: if delisting { 0.0 } else { -3.0 },
                reference_spot: 100.0,
                compensate_default_drift: false,
                ..Default::default()
            }),
            face_value_delisting: delisting.then_some(ccb::FaceValueDelistingRule {
                face_threshold: 101.0,
                consecutive_trading_days: 1,
                delisting_recovery_rate: 0.15,
            }),
            ..config(2048)
        };
        let raw = ccb::price_lsmc_cb(&c, &m, &cfg).unwrap();
        let cv = ccb::price_lsmc_cb(
            &c,
            &m,
            &LsmcConfig {
                use_bond_floor_control_variate: true,
                ..cfg
            },
        )
        .unwrap();
        assert_eq!(raw.total_price, cv.total_price);
        assert_eq!(
            raw.monte_carlo_confidence_interval(),
            cv.monte_carlo_confidence_interval()
        );
        assert!(
            cv.diagnostics
                .capability
                .details
                .iter()
                .any(|x| x.contains("disabled-unmatched"))
        );
    }
}

#[test]
fn hybrid_report_uses_own_floor_policy_and_weighted_odd_cluster_error() {
    let base = simple_contract(true);
    let mut s = base.spec.spec;
    s.maturity_date = s.issue_date.add_days(1);
    s.conversion.window_end = s.maturity_date;
    let c = resolve_spec(s, base.valuation_date);
    let m = market(None);
    let cfg = config(5);
    let model = HwHazardCbModel {
        rate_volatility: 0.2,
        ..Default::default()
    };
    let report = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
    let h = 1.0 / 365.0;
    let step = hw_gaussian_step(
        model.rate_mean_reversion,
        model.rate_volatility,
        model.hazard_mean_reversion,
        model.hazard_log_volatility,
        0.0,
        0.0,
        0.0,
        h,
        0.0,
        0.0,
    )
    .unwrap();
    let factor = factor_psd_covariance(step.covariance).unwrap();
    let shift = ccb::hw_discount_shift(&model, &m, 0.0, h).unwrap();
    let rng = ql_math::PhiloxRng::new(cfg.seed);
    let values = (0..5)
        .map(|path| {
            let z = rng.normal4((path / 2) as u64, 1);
            let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
            100.0 * (-shift - (0..4).map(|j| factor[1][j] * z[j] * sign).sum::<f64>()).exp()
        })
        .collect::<Vec<_>>();
    let mean = values.iter().sum::<f64>() / 5.0;
    let se = (3.0 / 2.0
        * values
            .chunks(2)
            .map(|pair| (pair.iter().sum::<f64>() - pair.len() as f64 * mean).powi(2))
            .sum::<f64>())
    .sqrt()
        / 5.0;
    assert_close(report.total_price, mean, 1e-12);
    assert_close(report.bond_floor, mean, 1e-12);
    assert_close(
        report.monte_carlo_confidence_interval().standard_error,
        se,
        1e-12,
    );
    assert_eq!(report.diagnostics.capability.mode, "hybrid-amc-logS-z-y");
    assert!(
        report
            .diagnostics
            .capability
            .details
            .contains(&format!("se:{se:.6}"))
    );
}

#[test]
fn conditional_amc_retains_time_zero_shifts_and_matches_horizon_slices() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let horizon = Date::from_ymd(2024, 7, 3).unwrap();
    let put_date = Date::from_ymd(2024, 9, 3).unwrap();
    let mut s = base.spec.spec;
    s.holder_puts.push(put_on(put_date, 110.0));
    s.coupons.push(fixed_coupon(today, put_date, 2.0));
    let c = resolve_spec(s.clone(), today);
    let rolled = resolve_spec(s, horizon);
    let m = market(Some(0.08));
    let model = HwHazardCbModel {
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.35,
        rate_hazard_correlation: -0.15,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        out_of_sample_evaluation: true,
        ..config(128)
    };
    let prepared = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let t = (horizon - today) as f64 / 365.0;
    let direct = |x: f64, z: f64, y: f64| {
        ccb::price_hybrid_amc_cb_conditioned(
            &rolled,
            &prepared,
            ccb::HybridCbConditionalState {
                horizon_time: t,
                log_spot: x,
                rate_z: z,
                hazard_y: y,
            },
            None,
            &cfg,
        )
        .map(|r| r.total_price)
    };
    assert!(direct(50.0f64.ln(), -0.02, 0.0).unwrap() > direct(50.0f64.ln(), 0.02, 0.0).unwrap());
    assert!(direct(50.0f64.ln(), 0.0, -1.0).unwrap() > direct(50.0f64.ln(), 0.0, 1.0).unwrap());
    let key = rolled.event_state_key(&rolled.calendar);
    for y in [-0.2, 0.0, 0.2] {
        let slice = fit_hybrid_cb_chebyshev_slice(
            t,
            y,
            0.0,
            key.clone(),
            (40.0f64.ln(), 70.0f64.ln()),
            (-0.01, 0.01),
            3,
            |x, z| direct(x, z, y),
        )
        .unwrap();
        assert!(
            slice.max_held_out_abs_error < 0.01,
            "{}",
            slice.max_held_out_abs_error
        );
        for (spot, z) in [(40.0, -0.01), (47.3, 0.0031), (59.1, -0.0067), (70.0, 0.01)] {
            let x = f64::ln(spot);
            let (approx, fallback) = slice
                .eval_at_horizon_or_fallback(t, x, z, y, &key, 0.01, || {
                    panic!("accurate slice should be lazy")
                })
                .unwrap();
            assert!(!fallback);
            assert_close(approx, direct(x, z, y).unwrap(), 0.01);
        }
        let expected = direct(50.0f64.ln(), 0.0, y).unwrap();
        let (value, fallback) = slice
            .eval_at_horizon_or_fallback(t + 0.1, 50.0f64.ln(), 0.0, y, &key, 0.01, || Ok(expected))
            .unwrap();
        assert!(fallback);
        assert_eq!(value, expected);
    }
    let legacy = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
    let root = ccb::price_hybrid_amc_cb_conditioned(
        &c,
        &prepared,
        ccb::HybridCbConditionalState {
            horizon_time: 0.0,
            log_spot: m.spot.ln(),
            rate_z: 0.0,
            hazard_y: 0.0,
        },
        None,
        &cfg,
    )
    .unwrap();
    assert_eq!(legacy, root);
    let wrong_horizon = ccb::HybridCbConditionalState {
        horizon_time: t + 0.1,
        log_spot: 50.0f64.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    assert!(
        ccb::price_hybrid_amc_cb_conditioned(&rolled, &prepared, wrong_horizon, None, &cfg)
            .is_err()
    );
    let mut wrong_contract = rolled.clone();
    wrong_contract.spec.spec.transfer_restrictions.restricted = true;
    assert!(
        ccb::price_hybrid_amc_cb_conditioned(
            &wrong_contract,
            &prepared,
            ccb::HybridCbConditionalState {
                horizon_time: t,
                ..wrong_horizon
            },
            None,
            &cfg
        )
        .is_err()
    );
}

#[test]
fn slices_reject_inaccurate_metadata_and_nonfinite_fallbacks() {
    let key = event_state();
    let coarse = fit_hybrid_cb_chebyshev_slice(
        0.5,
        0.0,
        0.0,
        key.clone(),
        (3.0, 5.0),
        (-1.0, 1.0),
        1,
        |x, z| x.exp() + z * z,
    )
    .unwrap();
    assert!(coarse.max_held_out_abs_error > 0.01);
    assert_eq!(
        coarse
            .eval_or_fallback(4.0, 0.0, 0.0, &key, || Ok(42.0))
            .unwrap(),
        (42.0, true)
    );
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            coarse.eval_or_fallback(4.0, 0.0, 0.0, &key, || Ok(bad)),
            Err(CbPricingError::NonFiniteResult)
        ));
    }
    let exact = fit_hybrid_cb_chebyshev_slice(
        0.5,
        0.0,
        0.0,
        key.clone(),
        (3.0, 5.0),
        (-1.0, 1.0),
        2,
        |x, z| x + z,
    )
    .unwrap();
    let mut changed_key = key.clone();
    changed_key.principal_bits = 50.0f64.to_bits();
    for (x, z, y, k, tol, t) in [
        (6.0, 0.0, 0.0, &key, 0.01, 0.5),
        (4.0, 2.0, 0.0, &key, 0.01, 0.5),
        (4.0, 0.0, 0.1, &key, 0.01, 0.5),
        (4.0, 0.0, 0.0, &changed_key, 0.01, 0.5),
        (f64::NAN, 0.0, 0.0, &key, 0.01, 0.5),
        (4.0, 0.0, 0.0, &key, f64::NAN, 0.5),
        (4.0, 0.0, 0.0, &key, 0.01, 0.6),
    ] {
        assert_eq!(
            exact
                .eval_at_horizon_or_fallback(t, x, z, y, k, tol, || Ok(7.0))
                .unwrap(),
            (7.0, true)
        );
    }
    for mutation in 0..4 {
        let mut bad = exact.clone();
        match mutation {
            0 => bad.max_held_out_abs_error = f64::NAN,
            1 => bad.tensor.coeffs[0][0] = f64::NAN,
            2 => bad.tensor.values.clear(),
            _ => bad.horizon_time = f64::NAN,
        }
        assert_eq!(
            bad.eval_or_fallback(4.0, 0.0, 0.0, &key, || Ok(9.0))
                .unwrap(),
            (9.0, true)
        );
    }
}

#[test]
fn incompatible_dynamics_are_typed_errors_not_canonical_substitutions() {
    let c = simple_contract(false);
    let m = market(None);
    for cfg in [
        LsmcConfig {
            jdcev: Some(ccb::JdcevParams::default()),
            ..config(8)
        },
        LsmcConfig {
            daily_stock_price_limit_pct: Some(0.1),
            ..config(8)
        },
        LsmcConfig {
            sampling_method: ccb::LsmcSamplingMethod::HaltonQmc,
            ..config(8)
        },
    ] {
        assert!(matches!(
            price_hybrid_amc_cb(&c, &m, &HwHazardCbModel::default(), None, &cfg),
            Err(CbPricingError::UnsupportedClause(_))
        ));
        assert!(matches!(
            price_lsmc_cb_with_slv(&c, &m, &cfg, &constant_slv(0.04)),
            Err(CbPricingError::UnsupportedClause(_))
        ));
    }
}

#[test]
fn daily_limits_apply_once_per_weekend_or_holiday_session_and_preserve_carry() {
    for (today, maturity) in [
        (
            Date::from_ymd(2024, 1, 5).unwrap(),
            Date::from_ymd(2024, 1, 8).unwrap(),
        ),
        (
            Date::from_ymd(2024, 2, 8).unwrap(),
            Date::from_ymd(2024, 2, 19).unwrap(),
        ),
    ] {
        let mut s = simple_contract(false).spec.spec;
        s.maturity_date = maturity;
        s.conversion.window_start = maturity;
        s.conversion.window_end = maturity;
        s.conversion.mandatory_conversion_date = Some(maturity);
        let c = resolve_spec(s, today);
        let mut m = market(None);
        m.valuation_date = today;
        m.discount_curve.reference_date = today;
        m.discount_curve.discounts.fill(1.0);
        m.equity_surface.as_mut().unwrap().valuation_date = today;
        m.equity_surface.as_mut().unwrap().flat_volatility = 2.0;
        for steps in [1, 1000] {
            let cfg = LsmcConfig {
                steps_per_year: steps,
                daily_stock_price_limit_pct: Some(0.1),
                ..config(4096)
            };
            let r = ccb::price_lsmc_cb(&c, &m, &cfg).unwrap();
            assert_close(
                r.total_price,
                100.0,
                4.0 * r.monte_carlo_confidence_interval().standard_error + 0.02,
            );
            for seed in 0..12 {
                let one = ccb::price_lsmc_cb(
                    &c,
                    &m,
                    &LsmcConfig {
                        num_paths: 1,
                        seed,
                        ..cfg
                    },
                )
                .unwrap();
                assert!(
                    (90.0 - 1e-10..=110.0 + 1e-10).contains(&one.total_price),
                    "{}",
                    one.total_price
                );
            }
        }
    }
}

#[test]
fn deterministic_hazard_cv_matches_amortizing_recovery_not_one_sample_path() {
    let base = simple_contract(true);
    let today = base.valuation_date;
    let partial = Date::from_ymd(2024, 7, 3).unwrap();
    let mut s = base.spec.spec;
    s.corporate_actions
        .push(ccb::CorporateAction::PartialRedemption {
            effective_date: partial,
            fraction: 0.5,
            source_id: "half".into(),
        });
    let c = resolve_spec(s, today);
    let m = market(Some(0.8));
    let cfg = LsmcConfig {
        use_bond_floor_control_variate: true,
        ..config(512)
    };
    let report = ccb::price_lsmc_cb(&c, &m, &cfg).unwrap();
    let mut previous = 0.0;
    let mut expected = 0.0;
    for date in &c.future_exchange_dates {
        let t = (*date - today) as f64 / 365.0;
        let principal = if *date >= partial { 50.0 } else { 100.0 };
        expected += 40.0 / 100.0
            * principal
            * ((-0.8_f64 * previous).exp() - (-0.8 * t).exp())
            * m.discount_factor(t);
        expected += c
            .events_on(*date)
            .iter()
            .filter(|e| matches!(e.kind, ccb::EventKind::Redemption))
            .map(|e| e.cash_amount)
            .sum::<f64>()
            * (-0.8 * t).exp()
            * m.discount_factor(t);
        previous = t;
    }
    assert_close(report.bond_floor, expected, 1e-10);
    assert_close(report.total_price, expected, 1e-10);
}

#[test]
fn hybrid_and_slv_honor_dilution_delisting_and_automatic_reset_options() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let mut m = market(None);
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 2.0],
        values: vec![0.5; 2],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let dilution = ccb::DilutionTerms {
        existing_shares: 1000.0,
        total_issue_units: 100.0,
        treasury_shares: 0.0,
        mode: ccb::DilutionMode::BlockDilution,
    };
    let cfg = LsmcConfig {
        dilution: Some(dilution),
        ..config(32)
    };
    let expected = 200.0 * dilution.effective_ratio_multiplier(1.0);
    for report in [
        price_hybrid_amc_cb(&base, &m, &HwHazardCbModel::default(), None, &cfg).unwrap(),
        price_lsmc_cb_with_slv(&base, &m, &cfg, &constant_slv(0.0)).unwrap(),
    ] {
        assert_close(report.total_price, expected, 1e-10);
    }
    m.spot = 1.0;
    let cfg = LsmcConfig {
        face_value_delisting: Some(ccb::FaceValueDelistingRule {
            face_threshold: 2.0,
            consecutive_trading_days: 1,
            delisting_recovery_rate: 0.15,
        }),
        ..config(64)
    };
    for report in [
        price_hybrid_amc_cb(&base, &m, &HwHazardCbModel::default(), None, &cfg).unwrap(),
        price_lsmc_cb_with_slv(&base, &m, &cfg, &constant_slv(0.0)).unwrap(),
    ] {
        assert_close(
            report.total_price,
            15.0 * m.discount_factor(1.0 / 365.0),
            1e-5,
        );
        assert_eq!(report.exercise_summary.prob_default, 1.0);
    }
    m.spot = 80.0;
    let reset_date = today.add_days(1);
    let mut s = base.spec.spec;
    s.resets.push(ccb::ResetRule {
        effective_date: reset_date,
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: Some(ccb::TriggerRule {
            threshold: 0.9,
            required_days: 1,
            window_days: 1,
            missing_policy: ccb::MissingObservationPolicy::Skip,
            direction: ccb::TriggerDirection::AtMost,
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "conditional-reset".into(),
    });
    let c = resolve_spec(s, today);
    let cfg = LsmcConfig {
        enable_auto_downward_reset: true,
        downward_reset_probability: 1.0,
        downward_reset_floor: Some(50.0),
        ..config(64)
    };
    let model = HwHazardCbModel {
        rate_volatility: 1e-7,
        ..Default::default()
    };
    for report in [
        price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap(),
        price_lsmc_cb_with_slv(&c, &m, &cfg, &constant_slv(0.0)).unwrap(),
    ] {
        assert_close(report.total_price, 160.0 * (-0.5_f64 / 365.0).exp(), 1e-5);
        assert_eq!(report.exercise_summary.prob_conversion, 1.0);
    }
}

#[test]
fn inactive_exercise_dates_match_nonbinding_call_regressions() {
    let base = simple_contract(true);
    let today = base.valuation_date;
    let put = Date::from_ymd(2024, 9, 3).unwrap();
    let mut spec = base.spec.spec;
    spec.coupons.push(fixed_coupon(today, put, 2.0));
    spec.holder_puts.push(put_on(put, 100.0));
    let sparse = resolve_spec(spec.clone(), today);
    let mut call = call_on(today, 1e6);
    call.end_date = put;
    spec.issuer_calls.push(call);
    let fitted = resolve_spec(spec, today);
    let m = market(Some(0.02));
    let model = HwHazardCbModel::default();
    for out_of_sample_evaluation in [false, true] {
        let cfg = LsmcConfig {
            out_of_sample_evaluation,
            ..config(128)
        };
        let skipped = price_hybrid_amc_cb(&sparse, &m, &model, None, &cfg).unwrap();
        let full = price_hybrid_amc_cb(&fitted, &m, &model, None, &cfg).unwrap();
        assert_eq!(skipped.total_price, full.total_price);
        assert_eq!(skipped.bond_floor, full.bond_floor);
        assert_eq!(skipped.exercise_summary, full.exercise_summary);
        assert_eq!(
            skipped.monte_carlo_confidence_interval(),
            full.monte_carlo_confidence_interval()
        );
    }
}

#[test]
fn fractional_day_horizon_keeps_dated_cashflows_and_exercise_aligned() {
    let base = simple_contract(true);
    let today = base.valuation_date;
    let horizon = today.add_days(182);
    let next = horizon.add_days(1);
    let mut spec = base.spec.spec;
    spec.coupons = vec![
        fixed_coupon(today, horizon, 3.0),
        fixed_coupon(horizon, next, 2.0),
    ];
    let m = market(None);
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = config(32);
    for put in [false, true] {
        let mut spec = spec.clone();
        if put {
            spec.holder_puts.push(put_on(next, 110.0));
        }
        let original = resolve_spec(spec.clone(), today);
        let rolled = resolve_spec(spec.clone(), horizon);
        let prepared = ccb::prepare_hybrid_cb_model(&original, &m, &model, &cfg).unwrap();
        let state = ccb::HybridCbConditionalState {
            horizon_time: 0.5,
            log_spot: 100.0_f64.ln(),
            rate_z: 0.0,
            hazard_y: 0.0,
        };
        let price = |contract: &ccb::ResolvedConvertibleBond| {
            ccb::price_hybrid_amc_cb_conditioned(contract, &prepared, state, None, &cfg)
        };
        let coupon_df = m.discount_factor(183.0 / 365.0) / m.discount_factor(0.5);
        let expected = if put {
            112.0 * coupon_df
        } else {
            2.0 * coupon_df
                + 100.0 * m.discount_factor((spec.maturity_date - today) as f64 / 365.0)
                    / m.discount_factor(0.5)
        };
        let report = price(&rolled).unwrap();
        assert_close(report.total_price, expected, 1e-10);
        assert_eq!(report.exercise_summary.prob_put, f64::from(put));
        for wrong_day in [horizon.add_days(-1), next] {
            assert!(price(&resolve_spec(spec.clone(), wrong_day)).is_err());
        }
    }
}

#[test]
fn conditional_discount_moment_uses_original_shift_not_a_new_curve_fit() {
    let c = simple_contract(true);
    let horizon = Date::from_ymd(2024, 7, 3).unwrap();
    let rolled = resolve_spec(c.spec.spec.clone(), horizon);
    let m = market(None);
    let model = HwHazardCbModel {
        rate_volatility: 0.08,
        rate_mean_reversion: 0.1,
        ..Default::default()
    };
    let cfg = config(1024);
    let prepared = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let t = (horizon - c.valuation_date) as f64 / 365.0;
    let total = (c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0;
    let remaining = total - t;
    for z in [-0.03, 0.0, 0.03] {
        let expected = 100.0 * m.discount_factor(total) / m.discount_factor(t)
            * (-hw_b_kernel(model.rate_mean_reversion, remaining) * z
                + 0.5
                    * model.rate_volatility.powi(2)
                    * (hw_c_kernel(model.rate_mean_reversion, remaining)
                        - hw_c_kernel(model.rate_mean_reversion, total)
                        + hw_c_kernel(model.rate_mean_reversion, t)))
            .exp();
        let r = ccb::price_hybrid_amc_cb_conditioned(
            &rolled,
            &prepared,
            ccb::HybridCbConditionalState {
                horizon_time: t,
                log_spot: 100.0f64.ln(),
                rate_z: z,
                hazard_y: 0.0,
            },
            None,
            &cfg,
        )
        .unwrap();
        assert_close(
            r.total_price,
            expected,
            4.0 * r.monte_carlo_confidence_interval().standard_error + 1e-8,
        );
    }
}

#[test]
fn fractional_default_stock_settlement_obeys_discounted_equity_martingale() {
    let base = simple_contract(false);
    let mut s = base.spec.spec;
    s.conversion.window_start = s.maturity_date;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.default_terms.policy = ccb::DefaultResolutionPolicy::StockSettlement;
    let c = resolve_spec(s, base.valuation_date);
    let m = market(Some(0.2));
    let model = HwHazardCbModel {
        default_stock_jump_fraction: 0.5,
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.35,
        rate_hazard_correlation: -0.15,
        ..Default::default()
    };
    for seed in [7, 29] {
        let cfg = LsmcConfig {
            seed,
            enable_extended_clauses: true,
            ..config(4096)
        };
        let r = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
        assert_close(
            r.total_price,
            100.0,
            4.0 * r.monte_carlo_confidence_interval().standard_error + 0.02,
        );
        assert!(r.exercise_summary.prob_default > 0.1);
        assert_close(
            r.exercise_summary.prob_default + r.exercise_summary.prob_conversion,
            1.0,
            1e-12,
        );
    }
}

#[test]
fn w5_post_dividend_conditioning_is_order_independent_and_preserves_calibration() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let mut s = base.spec.spec;
    s.conversion.window_start = s.maturity_date;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve_spec(s.clone(), today);
    let mut m = market(None);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.dividends = vec![
        ccb::DiscreteDividend {
            date: today.add_days(182),
            amount: 2.0,
        },
        ccb::DiscreteDividend {
            date: today.add_days(300),
            amount: 3.0,
        },
    ];
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        enable_extended_clauses: true,
        ..config(32)
    };
    let prepared = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let frozen_scales = prepared.survival_scales().to_vec();
    let query = |day: f64| {
        let rolled = resolve_spec(s.clone(), today.add_days(day.floor() as i32));
        let t = day / 365.0;
        let r = ccb::price_hybrid_amc_cb_conditioned(
            &rolled,
            &prepared,
            ccb::HybridCbConditionalState {
                horizon_time: t,
                log_spot: 100.0f64.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            None,
            &cfg,
        )
        .unwrap();
        let expected = 100.0
            - m.dividends
                .iter()
                .filter(|d| d.date > rolled.valuation_date)
                .map(|d| {
                    d.amount * m.discount_factor((d.date - today) as f64 / 365.0)
                        / m.discount_factor(t)
                })
                .sum::<f64>();
        assert_close(r.total_price, expected, 2e-10);
        r.total_price
    };
    let days = [181.0, 181.75, 182.0, 182.25, 183.0, 301.0];
    let first = days.map(query);
    for i in (0..days.len()).rev() {
        assert_eq!(query(days[i]), first[i]);
    }
    assert_eq!(prepared.market(), &m);
    assert_eq!(prepared.survival_scales(), frozen_scales);
}

#[test]
fn w5_newton_calibration_reproduces_every_target_with_frozen_independent_masses() {
    let mut c = simple_contract(true);
    c.future_exchange_dates.clear();
    let cfg = config(257); // Odd calibration sample retains the unpaired path.
    let model = HwHazardCbModel {
        hazard_log_volatility: 1.2,
        rate_volatility: 0.08,
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.2,
        rate_hazard_correlation: 0.4,
        ..Default::default()
    };
    for hazard in [0.0, 0.3, 45.0] {
        let mut m = market(Some(hazard));
        m.credit_curve.as_mut().unwrap().hazard_rates = vec![0.0, hazard, hazard];
        let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
        assert_eq!(p.contract(), &c);
        assert_eq!(p.model(), &model);
        let rng = ql_math::PhiloxRng::new(cfg.seed ^ 0xA57C_19D3_EB62_804F);
        let mut ys = vec![0.0f64; cfg.num_paths];
        let mut weights = vec![1.0; cfg.num_paths];
        for (step, times) in p.times().windows(2).enumerate() {
            let dt = times[1] - times[0];
            let factor = factor_psd_covariance(
                hw_gaussian_step(
                    model.rate_mean_reversion,
                    model.rate_volatility,
                    model.hazard_mean_reversion,
                    model.hazard_log_volatility,
                    model.equity_rate_correlation,
                    model.equity_hazard_correlation,
                    model.rate_hazard_correlation,
                    dt,
                    0.0,
                    0.0,
                )
                .unwrap()
                .covariance,
            )
            .unwrap();
            for i in 0..cfg.num_paths {
                let normals = rng.normal4((i / 2) as u64, step as u32);
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let next = (-model.hazard_mean_reversion * dt).exp() * ys[i]
                    + (0..4)
                        .map(|j| factor[2][j] * normals[j] * sign)
                        .sum::<f64>();
                let mass = 0.5 * dt * (ys[i].exp() + next.exp());
                weights[i] *= (-p.survival_scales()[step] * mass).exp();
                ys[i] = next;
            }
            let q = weights.iter().sum::<f64>() / cfg.num_paths as f64;
            assert_close(q, m.survival_probability(times[1]), 1e-13);
            assert!(p.calibration_iterations()[step] <= 128);
            if times[1] <= 0.5 || hazard == 0.0 {
                assert_eq!(p.survival_scales()[step], 0.0);
            }
        }
    }
}

#[test]
fn w5_lsmc_integrates_pillar_hazard_and_piecewise_linear_borrow_exactly() {
    let mut spec = simple_contract(true).spec.spec;
    let today = spec.issue_date;
    spec.maturity_date = today.add_days(365);
    spec.conversion.window_end = spec.maturity_date;
    let mut c = resolve_spec(spec.clone(), today);
    c.future_exchange_dates.clear();
    let mut m = market(Some(0.1));
    m.discount_curve.discounts.fill(1.0);
    let credit = m.credit_curve.as_mut().unwrap();
    credit.pillar_times = vec![0.17, 0.63, 1.0];
    credit.hazard_rates = vec![0.02, 1.0, 0.1];
    let cfg = LsmcConfig {
        steps_per_year: 1,
        use_bond_floor_control_variate: true,
        ..config(512)
    };
    let r = ccb::price_lsmc_cb(&c, &m, &cfg).unwrap();
    let q = (-0.17f64 * 0.02 - 0.46 * 1.0 - 0.37 * 0.1).exp();
    assert_close(r.total_price, 100.0 * q + 40.0 * (1.0 - q), 1e-10);
    spec.transfer_restrictions.restricted = false;
    spec.conversion.window_start = spec.maturity_date;
    spec.conversion.mandatory_conversion_date = Some(spec.maturity_date);
    let mut c = resolve_spec(spec, today);
    c.future_exchange_dates.clear();
    m.credit_curve = None;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 0.17, 0.63, 1.0],
        values: vec![0.01, 0.6, 0.03, 0.2],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let r = ccb::price_lsmc_cb(
        &c,
        &m,
        &LsmcConfig {
            enable_extended_clauses: true,
            ..cfg
        },
    )
    .unwrap();
    let integral =
        0.17 * 0.5 * (0.01 + 0.6) + 0.46 * 0.5 * (0.6 + 0.03) + 0.37 * 0.5 * (0.03 + 0.2);
    assert_close(r.total_price, 100.0 * f64::exp(-integral), 1e-10);
}

#[test]
fn w5_prepared_trajectory_matches_sampled_default_cashflows_and_continues_factors() {
    let mut c = simple_contract(true);
    c.future_exchange_dates.clear();
    let m = market(Some(0.8));
    let model = HwHazardCbModel {
        rate_volatility: 0.08,
        hazard_log_volatility: 0.5,
        rate_hazard_correlation: 0.5,
        ..Default::default()
    };
    let cfg = config(65);
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let state = ccb::HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: m.spot.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let report = ccb::price_hybrid_amc_cb_conditioned(&c, &p, state, None, &cfg).unwrap();
    let mut values = Vec::new();
    let mut observed_default = false;
    for i in 0..cfg.num_paths {
        let path = p.sample_path_trajectory(state, cfg.seed, i).unwrap();
        assert_eq!(path.len(), p.times().len());
        let first = path.iter().position(|x| x.defaulted);
        if let Some(k) = first {
            observed_default = true;
            assert!(path[k..].iter().all(|x| x.defaulted));
            assert!(
                path[k..]
                    .windows(2)
                    .all(|w| w[0].state.rate_z != w[1].state.rate_z)
            );
        }
        values.push(first.map_or(100.0 * path.last().unwrap().discount, |k| {
            40.0 * path[k].discount
        }));
    }
    assert!(observed_default);
    assert_close(
        report.total_price,
        values.iter().sum::<f64>() / cfg.num_paths as f64,
        1e-11,
    );
    assert!(
        p.sample_path_trajectory(
            ccb::HybridCbConditionalState {
                horizon_time: 0.12345,
                ..state
            },
            1,
            0
        )
        .is_err()
    );
    assert!(
        p.sample_path_trajectory(
            ccb::HybridCbConditionalState {
                hazard_y: f64::NAN,
                ..state
            },
            1,
            0
        )
        .is_err()
    );
}

#[test]
fn w5_matched_hybrid_controls_reduce_variance_without_bias_across_replications() {
    let mut c = simple_contract(true);
    c.future_exchange_dates.clear();
    let m = market(Some(0.25));
    let model = HwHazardCbModel {
        rate_volatility: 0.1,
        hazard_log_volatility: 0.4,
        rate_hazard_correlation: 0.6,
        ..Default::default()
    };
    let mut differences = Vec::new();
    let mut raw_variance = 0.0;
    let mut cv_variance = 0.0;
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &config(1025)).unwrap();
    let state = ccb::HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: m.spot.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    // Independent reference integrates out default uniforms and uses the exact
    // risk-free conditional mean, under this same frozen calibrated law.
    let rf_mean = 100.0 * m.discount_factor(*p.times().last().unwrap());
    let references = (0..16_384)
        .map(|i| {
            let path = p.sample_path_trajectory(state, 718_937, i).unwrap();
            let end = path.last().unwrap();
            path.windows(2)
                .map(|w| 40.0 * (w[0].survival - w[1].survival) * w[1].discount)
                .sum::<f64>()
                + 100.0 * end.survival * end.discount
                - (100.0 * end.discount - rf_mean)
        })
        .collect::<Vec<_>>();
    let reference = references.iter().sum::<f64>() / references.len() as f64;
    let pair_means = references
        .chunks(2)
        .map(|v| 0.5 * (v[0] + v[1]))
        .collect::<Vec<_>>();
    let ref_se = (pair_means
        .iter()
        .map(|v| (v - reference).powi(2))
        .sum::<f64>()
        / ((pair_means.len() - 1) * pair_means.len()) as f64)
        .sqrt();
    let mut controlled_means = Vec::new();
    let mut covered = 0;
    for seed in [13, 29, 47, 89, 101, 137, 173, 211] {
        let cfg = LsmcConfig {
            seed,
            ..config(1025)
        };
        let raw = ccb::price_hybrid_amc_cb_conditioned(&c, &p, state, None, &cfg).unwrap();
        let cv = ccb::price_hybrid_amc_cb_conditioned(
            &c,
            &p,
            state,
            None,
            &LsmcConfig {
                antithetic_control_variate: true,
                ..cfg
            },
        )
        .unwrap();
        let rse = raw.monte_carlo_confidence_interval().standard_error;
        let cse = cv.monte_carlo_confidence_interval().standard_error;
        assert!(
            cv.diagnostics
                .capability
                .details
                .iter()
                .any(|d| d.starts_with("cv:hybrid-matched:true;raw-mean:"))
        );
        assert!(cse < rse * 0.4, "raw={rse}, controlled={cse}");
        assert_close(cv.total_price, cv.bond_floor, 1e-10);
        if (cv.total_price - reference).abs() <= 3.0 * (cse * cse + ref_se * ref_se).sqrt() {
            covered += 1;
        }
        controlled_means.push(cv.total_price);
        differences.push(cv.total_price - raw.total_price);
        raw_variance += rse * rse;
        cv_variance += cse * cse;
    }
    assert!(cv_variance < raw_variance * 0.1);
    assert!(
        covered >= 6,
        "only {covered}/8 replications cover the independent matched-law reference"
    );
    assert_close(
        controlled_means.iter().sum::<f64>() / 8.0,
        reference,
        4.0 * (cv_variance / 64.0 + ref_se * ref_se).sqrt(),
    );
    assert!(differences.iter().sum::<f64>().abs() < 4.0 * raw_variance.sqrt());
}

#[test]
fn w5_controls_handle_single_rank_conditioned_mean_and_deterministic_root_exercise() {
    let mut c = simple_contract(true);
    c.future_exchange_dates.clear();
    let m = market(None);
    let model = HwHazardCbModel {
        rate_volatility: 0.12,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        antithetic_control_variate: true,
        ..config(257)
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let t = p.times()[p.times().len() / 2];
    let date = c
        .valuation_date
        .add_days((t * 365.0 + 1e-10).floor() as i32);
    let rolled = resolve_spec(c.spec.spec.clone(), date);
    let z = 0.031;
    let r = ccb::price_hybrid_amc_cb_conditioned(
        &rolled,
        &p,
        ccb::HybridCbConditionalState {
            horizon_time: t,
            log_spot: 100.0f64.ln(),
            rate_z: z,
            hazard_y: 0.2,
        },
        None,
        &cfg,
    )
    .unwrap();
    let end = *p.times().last().unwrap();
    let expected = 100.0
        * (-ccb::hw_discount_shift(&model, &m, t, end).unwrap()
            - hw_b_kernel(model.rate_mean_reversion, end - t) * z
            + 0.5
                * model.rate_volatility.powi(2)
                * hw_c_kernel(model.rate_mean_reversion, end - t))
        .exp();
    assert_close(r.total_price, expected, 2e-10);
    assert!(r.monte_carlo_confidence_interval().standard_error < 1e-10);
    let mut s = simple_contract(false).spec.spec;
    s.holder_puts.push(put_on(s.issue_date, 200.0));
    let root = resolve_spec(s, c.valuation_date);
    let r = price_hybrid_amc_cb(&root, &market(Some(0.2)), &model, None, &cfg).unwrap();
    assert_eq!(r.total_price, 200.0);
    assert_eq!(r.monte_carlo_confidence_interval().standard_error, 0.0);
    assert!(
        r.diagnostics
            .capability
            .details
            .iter()
            .any(|d| d.starts_with("cv:hybrid-matched:false"))
    );
}

#[test]
fn w5_slice_3d_has_physical_greeks_strict_keys_and_no_evaluator_calls_on_query() {
    use ccb::hybrid_amc::fit_hybrid_cb_chebyshev_slice_3d;
    let key = event_state();
    let bounds = [(80.0f64.ln(), 120.0f64.ln()), (-0.04, 0.04), (-0.3, 0.3)];
    let calls = std::cell::Cell::new(0);
    let f = |x: f64, z: f64, y: f64| {
        3.0 + 2.0 * x * x + x.powi(3) + 4.0 * x * z + 5.0 * x * y + 6.0 * z * y + 7.0 * z * z
    };
    let slice = fit_hybrid_cb_chebyshev_slice_3d(0.5, key.clone(), bounds, [3, 2, 1], |x, z, y| {
        calls.set(calls.get() + 1);
        f(x, z, y)
    })
    .unwrap();
    assert_eq!(calls.get(), 24 + 27);
    assert!(slice.max_held_out_abs_error < 1e-10);
    for (spot, z, y) in [(80.0, -0.04, -0.3), (97.5, 0.013, 0.11), (120.0, 0.04, 0.3)] {
        let x = f64::ln(spot);
        let state = ccb::HybridCbConditionalState {
            horizon_time: 0.5,
            log_spot: x,
            rate_z: z,
            hazard_y: y,
        };
        let e = slice.eval(state, &key).unwrap();
        let vx = 4.0 * x + 3.0 * x * x + 4.0 * z + 5.0 * y;
        assert_close(e.value, f(x, z, y), 1e-10);
        assert_close(e.delta, vx / spot, 1e-10);
        assert_close(e.gamma, (4.0 + 6.0 * x - vx) / (spot * spot), 1e-10);
        assert_close(e.dv_dz, 4.0 * x + 6.0 * y + 14.0 * z, 1e-9);
        assert_close(e.dv_dy, 5.0 * x + 6.0 * z, 1e-9);
        assert_close(e.d2v_dsdz, 4.0 / spot, 1e-9);
        assert_close(e.d2v_dsdy, 5.0 / spot, 1e-9);
        let mut wrong = key.clone();
        wrong.principal_bits = 99.0f64.to_bits();
        assert!(slice.eval(state, &wrong).is_err());
        assert!(
            slice
                .eval(
                    ccb::HybridCbConditionalState {
                        horizon_time: 0.51,
                        ..state
                    },
                    &key
                )
                .is_err()
        );
        assert!(
            slice
                .eval(
                    ccb::HybridCbConditionalState {
                        hazard_y: 0.31,
                        ..state
                    },
                    &key
                )
                .is_err()
        );
        assert!(
            slice
                .eval(
                    ccb::HybridCbConditionalState {
                        rate_z: f64::NAN,
                        ..state
                    },
                    &key
                )
                .is_err()
        );
    }
    assert_eq!(calls.get(), 51);
    assert!(
        fit_hybrid_cb_chebyshev_slice_3d(0.5, key, bounds, [2; 3], |_, _, _| Err::<f64, _>(
            CbPricingError::NonFiniteResult
        ))
        .is_err()
    );
}

#[test]
fn w5_surface_captures_one_rollback_and_prices_held_out_three_factor_states() {
    use ccb::hybrid_amc::{
        HybridCbEventSide, HybridCbHorizonRequest, HybridCbSurfaceRequest,
        fit_hybrid_cb_chebyshev_surface,
    };
    let base = simple_contract(false);
    let mut spec = base.spec.spec;
    spec.conversion.window_start = spec.maturity_date;
    let mut c = resolve_spec(spec, base.valuation_date);
    c.future_exchange_dates.clear();
    let m = market(Some(0.08));
    let model = HwHazardCbModel {
        rate_volatility: 0.025,
        hazard_log_volatility: 0.2,
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.3,
        rate_hazard_correlation: 0.4,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        basis_degree: 3,
        ..config(8192)
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let t1 = p.times()[p.times().len() / 3];
    let t2 = p.times()[2 * p.times().len() / 3];
    let end = *p.times().last().unwrap();
    let bounds = [
        (90.0f64.ln(), 115.0f64.ln()),
        (-0.006, 0.006),
        (-0.05, 0.05),
    ];
    let at = |t| HybridCbHorizonRequest {
        horizon_time: t,
        bounds,
        degrees: [3; 3],
    };
    let request = HybridCbSurfaceRequest {
        horizons: vec![
            at(t2),
            HybridCbHorizonRequest {
                horizon_time: 0.0,
                bounds: [(m.spot.ln(), m.spot.ln()), (0.0, 0.0), (0.0, 0.0)],
                degrees: [0; 3],
            },
            at(end),
            at(t1),
        ],
        config: cfg,
    };
    let surface = fit_hybrid_cb_chebyshev_surface(&p, &request).unwrap();
    assert_eq!(
        surface
            .slices()
            .iter()
            .map(|s| s.value.horizon_time())
            .collect::<Vec<_>>(),
        vec![0.0, t1, t2, end]
    );
    let d = surface.diagnostics().clone();
    assert_eq!(d.training_rollbacks, 1);
    assert_eq!(d.training_paths, cfg.num_paths);
    assert_eq!(d.regression_solves, 4);
    assert_eq!(d.conditional_amc_calls, 0);
    assert_eq!(
        d.stored_coefficients,
        surface
            .slices()
            .iter()
            .map(|s| s.value.tensor().coefficient_count() + s.floor.tensor().coefficient_count())
            .sum::<usize>()
    );
    for t in [t1, t2] {
        let rolled = resolve_spec(
            c.spec.spec.clone(),
            c.valuation_date
                .add_days((t * 365.0 + 1e-10).floor() as i32),
        );
        let key = rolled.event_state_key(&rolled.calendar);
        for (spot, z, y) in [
            (94.0, -0.004, -0.03),
            (103.0, 0.002, 0.01),
            (111.0, 0.004, 0.04),
        ] {
            let state = ccb::HybridCbConditionalState {
                horizon_time: t,
                log_spot: f64::ln(spot),
                rate_z: z,
                hazard_y: y,
            };
            let approx = surface
                .eval(state, &key, HybridCbEventSide::PostEvent)
                .unwrap();
            let direct = ccb::price_hybrid_amc_cb_conditioned(
                &rolled,
                &p,
                state,
                None,
                &LsmcConfig {
                    seed: 88991,
                    antithetic_control_variate: true,
                    ..cfg
                },
            )
            .unwrap();
            let tolerance =
                (4.0 * direct.monte_carlo_confidence_interval().standard_error).max(0.6);
            assert_close(approx.value.value, direct.total_price, tolerance);
            assert_close(approx.floor.value, direct.bond_floor, 0.25);
            assert_eq!(approx.floor.delta, 0.0);
            assert_eq!(approx.floor.gamma, 0.0);
            assert_eq!(approx.floor.d2v_dsdz, 0.0);
            assert_eq!(approx.floor.d2v_dsdy, 0.0);
            assert!(
                surface
                    .eval(state, &key, HybridCbEventSide::PreEvent)
                    .is_err()
            );
            assert!(
                surface
                    .eval(
                        ccb::HybridCbConditionalState {
                            rate_z: 0.2,
                            ..state
                        },
                        &key,
                        HybridCbEventSide::PostEvent
                    )
                    .is_err()
            );
            assert!(
                surface
                    .eval(
                        ccb::HybridCbConditionalState {
                            horizon_time: t + 1e-6,
                            ..state
                        },
                        &key,
                        HybridCbEventSide::PostEvent
                    )
                    .is_err()
            );
            let mut wrong = key.clone();
            wrong.reset_active = true;
            assert!(
                surface
                    .eval(state, &wrong, HybridCbEventSide::PostEvent)
                    .is_err()
            );
        }
    }
    let terminal = &surface.slices()[3];
    let at_end = surface
        .eval(
            ccb::HybridCbConditionalState {
                horizon_time: end,
                log_spot: m.spot.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            terminal.value.event_state_key(),
            HybridCbEventSide::PostEvent,
        )
        .unwrap();
    assert_eq!(at_end.value.value, 0.0);
    assert_eq!(at_end.floor.value, 0.0);
    for slice in &surface.slices()[1..3] {
        assert!(slice.training_samples > 0 && slice.held_out_samples > 0);
        assert!(slice.held_out_value_rmse.is_finite() && slice.held_out_floor_rmse.is_finite());
        assert!(slice.value.max_held_out_abs_error < 1e-8);
        assert!(slice.floor.max_held_out_abs_error < 1e-8);
    }
    assert_eq!(surface.diagnostics(), &d); // Queries cannot launch a fit/conditional simulation.
    let mut bad = request.clone();
    bad.horizons = vec![at(0.0)];
    assert!(fit_hybrid_cb_chebyshev_surface(&p, &bad).is_err());
    bad.horizons = vec![at(t1), at(t1)];
    assert!(fit_hybrid_cb_chebyshev_surface(&p, &bad).is_err());
    bad.horizons = vec![at(t1 + 1e-6)];
    assert!(fit_hybrid_cb_chebyshev_surface(&p, &bad).is_err());
    bad.horizons = vec![at(t1)];
    bad.horizons[0].bounds[1] = (-1.0, 1.0);
    bad.config.num_paths = 256;
    assert!(fit_hybrid_cb_chebyshev_surface(&p, &bad).is_err());
}

#[test]
fn w5_surface_collapsed_factors_and_exact_conversion_obstacle_are_not_smoothed() {
    use ccb::hybrid_amc::{
        HybridCbEventSide, HybridCbHorizonRequest, HybridCbSurfaceRequest,
        fit_hybrid_cb_chebyshev_surface,
    };
    let c = simple_contract(false);
    let mut m = market(None);
    // Very high carry makes immediate conversion optimal, while the floor has
    // nonzero time value. Its obstacle Greeks must not be a smoothed tensor kink.
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 2.0],
        values: vec![0.5; 2],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = config(2048);
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let t = p.times()[p.times().len() / 2];
    let req = HybridCbSurfaceRequest {
        horizons: vec![HybridCbHorizonRequest {
            horizon_time: t,
            bounds: [(90.0f64.ln(), 115.0f64.ln()), (0.0, 0.0), (0.0, 0.0)],
            degrees: [3, 0, 0],
        }],
        config: cfg,
    };
    let surface = fit_hybrid_cb_chebyshev_surface(&p, &req).unwrap();
    let slice = &surface.slices()[0];
    let point = ccb::HybridCbConditionalState {
        horizon_time: t,
        log_spot: 110.0f64.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let e = surface
        .eval(
            point,
            slice.value.event_state_key(),
            HybridCbEventSide::PostEvent,
        )
        .unwrap();
    assert_close(
        surface
            .eval_values_at_horizon(
                point,
                slice.value.event_state_key(),
                HybridCbEventSide::PostEvent,
            )
            .unwrap()
            .0,
        110.0,
        1e-10,
    );
    let fused = surface
        .eval_value_gradients_at_horizon(
            point,
            slice.value.event_state_key(),
            HybridCbEventSide::PostEvent,
        )
        .unwrap();
    assert_close(fused.value.value, e.value.value, 1e-12);
    assert_eq!(fused.value.branch, ccb::HybridCbGradientBranch::Conversion);
    assert_eq!(fused.value.identified_axes, [true; 3]);
    assert!(fused.value.market_gradient(110.0, 1.0, 0.02).is_ok());
    let (third, _) = surface
        .eval_jets3_at_horizon(
            point,
            slice.value.event_state_key(),
            HybridCbEventSide::PostEvent,
        )
        .unwrap();
    assert_eq!(third.identified_axes, [true; 3]);
    assert_eq!(
        third.jet.third_upper,
        [
            point.log_spot.exp(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
        ]
    );
    assert_eq!(
        third.market_jet(110.0, 1.0, 0.02).unwrap().third_upper,
        [0.0; 10]
    );

    assert_eq!(fused.value.gradient, [point.log_spot.exp(), 0.0, 0.0]);
    assert!(
        surface
            .eval_value_gradients_at_horizon(
                point,
                slice.value.event_state_key(),
                HybridCbEventSide::PreEvent
            )
            .is_err()
    );
    assert_close(e.value.value, 110.0, 1e-10);
    assert_eq!(e.value.delta, 1.0);
    assert_eq!(e.value.gamma, 0.0);
    assert_eq!(e.value.dv_dz, 0.0);
    assert_eq!(e.value.dv_dy, 0.0);
    assert_close(
        e.floor.value,
        100.0 * m.discount_factor(*p.times().last().unwrap()) / m.discount_factor(t),
        1e-8,
    );
    assert!(
        surface
            .eval(
                ccb::HybridCbConditionalState {
                    rate_z: 1e-15,
                    ..point
                },
                slice.value.event_state_key(),
                HybridCbEventSide::PostEvent
            )
            .is_err()
    );
    let mut spec = c.spec.spec.clone();
    spec.holder_puts.push(put_on(spec.maturity_date, 101.0));
    let unsupported = resolve_spec(spec, c.valuation_date);
    let p = ccb::prepare_hybrid_cb_model(&unsupported, &m, &model, &cfg).unwrap();
    assert!(matches!(
        fit_hybrid_cb_chebyshev_surface(&p, &req),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn w5_surface_coupon_horizons_are_post_cashflow_not_interpolated_across_events() {
    use ccb::hybrid_amc::{
        HybridCbEventSide, HybridCbHorizonRequest, HybridCbSurfaceRequest,
        fit_hybrid_cb_chebyshev_surface,
    };
    let base = simple_contract(true);
    let today = base.valuation_date;
    let mut s = base.spec.spec;
    s.coupons = vec![
        fixed_coupon(today, today.add_days(182), 3.0),
        fixed_coupon(today.add_days(182), today.add_days(183), 2.0),
    ];
    let c = resolve_spec(s, today);
    let mut m = market(None);
    m.dividends = vec![ccb::DiscreteDividend {
        date: today.add_days(182),
        amount: 1.0,
    }];
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = config(512);
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let req = HybridCbSurfaceRequest {
        horizons: [181, 182, 183]
            .map(|d| HybridCbHorizonRequest {
                horizon_time: d as f64 / 365.0,
                bounds: [(95.0f64.ln(), 105.0f64.ln()), (0.0, 0.0), (0.0, 0.0)],
                degrees: [2, 0, 0],
            })
            .to_vec(),
        config: cfg,
    };
    let surface = fit_hybrid_cb_chebyshev_surface(&p, &req).unwrap();
    for slice in surface.slices() {
        let t = slice.value.horizon_time();
        let remaining_coupons = [(182.0 / 365.0, 3.0), (183.0 / 365.0, 2.0)]
            .iter()
            .filter(|(u, _)| *u > t)
            .map(|(u, cash)| cash * m.discount_factor(*u) / m.discount_factor(t))
            .sum::<f64>();
        let expected = remaining_coupons
            + 100.0 * m.discount_factor(*p.times().last().unwrap()) / m.discount_factor(t);
        let e = surface
            .eval(
                ccb::HybridCbConditionalState {
                    horizon_time: t,
                    log_spot: 100.0f64.ln(),
                    rate_z: 0.0,
                    hazard_y: 0.0,
                },
                slice.value.event_state_key(),
                HybridCbEventSide::PostEvent,
            )
            .unwrap();
        assert_close(e.value.value, expected, 1e-8);
        assert_close(e.floor.value, expected, 1e-8);
    }
}

#[test]
fn w5_scaled_legal_features_are_reused_out_of_sample_with_nearly_collapsed_factors() {
    let base = simple_contract(false);
    let today = base.valuation_date;
    let reset = today.add_days(182);
    let mut s = base.spec.spec;
    s.conversion.window_start = reset;
    s.resets.push(ccb::ResetRule {
        effective_date: reset,
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "reset-scaled".into(),
    });
    let c = resolve_spec(s, today);
    let mut m = market(None);
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 2.0],
        values: vec![0.5; 2],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let model = HwHazardCbModel {
        rate_volatility: 1e-8,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        out_of_sample_evaluation: true,
        basis_degree: 0,
        ..config(128)
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let state = ccb::HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: m.spot.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let r = ccb::price_hybrid_amc_cb_conditioned(&c, &p, state, None, &cfg).unwrap();
    assert_close(
        r.total_price,
        400.0 * (-0.5 * (reset - today) as f64 / 365.0).exp(),
        1e-6,
    );
    assert!(
        r.diagnostics
            .capability
            .details
            .iter()
            .any(|d| d == "regression:unit-variance;legal-features:true")
    );
    assert_eq!(
        r,
        ccb::price_hybrid_amc_cb_conditioned(&c, &p, state, None, &cfg).unwrap()
    );
}

#[test]
fn w5_unmatched_hybrid_recovery_controls_are_disabled() {
    let mut c = simple_contract(true);
    c.future_exchange_dates.clear();
    let m = market(Some(0.3));
    let cfg = config(64);
    let model = HwHazardCbModel {
        default_stock_jump_fraction: 0.5,
        ..Default::default()
    };
    let raw = price_hybrid_amc_cb(&c, &m, &model, None, &cfg).unwrap();
    let cv = price_hybrid_amc_cb(
        &c,
        &m,
        &model,
        None,
        &LsmcConfig {
            antithetic_control_variate: true,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!(raw.total_price, cv.total_price);
    assert_eq!(raw.bond_floor, cv.bond_floor);
    assert!(
        cv.diagnostics
            .capability
            .details
            .iter()
            .any(|d| d.starts_with("cv:hybrid-matched:false"))
    );
}

#[test]
fn w5_surface_rejects_unidentified_rectangles_in_singular_joint_factor_clouds() {
    use ccb::hybrid_amc::{
        HybridCbHorizonRequest, HybridCbSurfaceRequest, fit_hybrid_cb_chebyshev_surface,
    };
    let mut c = simple_contract(true);
    c.future_exchange_dates.clear();
    let m = market(Some(0.1));
    let cfg = config(512);
    let model = HwHazardCbModel {
        rate_mean_reversion: 0.1,
        hazard_mean_reversion: 0.1,
        rate_volatility: 0.02,
        hazard_log_volatility: 0.4,
        rate_hazard_correlation: 1.0,
        ..Default::default()
    };
    let p = ccb::prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let request = HybridCbSurfaceRequest {
        horizons: vec![HybridCbHorizonRequest {
            horizon_time: p.times()[p.times().len() / 2],
            bounds: [
                (99.0f64.ln(), 101.0f64.ln()),
                (-0.001, 0.001),
                (-0.02, 0.02),
            ],
            degrees: [2; 3],
        }],
        config: cfg,
    };
    let result = fit_hybrid_cb_chebyshev_surface(&p, &request);
    assert!(
        matches!(result,Err(CbPricingError::InvalidRequest(message)) if message.contains("joint factor cloud's rank"))
    );
}

#[test]
fn w6_value_only_queries_bind_complete_financial_provenance() {
    use ccb::hybrid_amc::*;
    let c = simple_contract(false);
    let m = market(Some(0.04));
    let model = HwHazardCbModel::default();
    let cfg = config(256);
    let p = prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let root = HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: m.spot.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let request = HybridCbSurfaceRequest {
        horizons: vec![HybridCbHorizonRequest {
            horizon_time: 0.0,
            bounds: [(root.log_spot, root.log_spot), (0.0, 0.0), (0.0, 0.0)],
            degrees: [0; 3],
        }],
        config: cfg,
    };
    let s = fit_hybrid_cb_chebyshev_surface(&p, &request).unwrap();
    let key = c.event_state_key(&c.calendar);
    let old = s.eval(root, &key, HybridCbEventSide::PostEvent).unwrap();
    let new = s
        .eval_values_at_horizon(root, &key, HybridCbEventSide::PostEvent)
        .unwrap();
    assert_eq!(new, (old.value.value, old.floor.value));
    assert!(
        s.eval_values_at_horizon(root, &key, HybridCbEventSide::PreEvent)
            .is_err()
    );
    s.validate_prepared_model(&p).unwrap();
    for field in 0..7 {
        let mut changed = m.clone();
        let mut changed_model = model;
        match field {
            0 => changed.spot += 1.0,
            1 => changed.credit_recovery = Some(0.7),
            2 => changed.equity_surface.as_mut().unwrap().flat_volatility += 0.01,
            3 => changed.discount_curve.discounts[0] *= 0.99,
            4 => changed.credit_curve.as_mut().unwrap().hazard_rates[0] += 0.01,
            5 => changed_model.hazard_mean_reversion += 0.1,
            _ => {
                changed.borrow_curve = Some(ccb::CurveSnapshot {
                    times: vec![0.0, 2.0],
                    values: vec![0.0; 2],
                    extrapolation: CurveExtrapolation::FlatForward,
                })
            }
        }
        let p2 = prepare_hybrid_cb_model(&c, &changed, &changed_model, &cfg).unwrap();
        assert!(s.validate_prepared_model(&p2).is_err(), "field {field}");
    }
    let mut shifted = m.clone();
    shifted.discount_curve.reference_date = shifted.valuation_date.add_days(1);
    if let Ok(p2) = prepare_hybrid_cb_model(&c, &shifted, &model, &cfg) {
        assert!(s.validate_prepared_model(&p2).is_err());
    }
    let mut tiny = m.clone();
    tiny.spot += 1e-13;
    let p2 = prepare_hybrid_cb_model(&c, &tiny, &model, &cfg).unwrap();
    s.validate_prepared_model(&p2).unwrap();
    assert_eq!(s.diagnostics().conditional_amc_calls, 0);
}

#[test]
fn w6_joint_sampler_matches_integral_covariances_and_shared_cox_threshold() {
    use ccb::hybrid_amc::*;
    let c = simple_contract(false);
    let m = market(Some(0.2));
    let model = HwHazardCbModel {
        rate_volatility: 0.03,
        hazard_log_volatility: 0.4,
        rate_mean_reversion: 0.1,
        hazard_mean_reversion: 0.8,
        equity_rate_correlation: 0.3,
        equity_hazard_correlation: 0.12,
        rate_hazard_correlation: 0.4,
        ..Default::default()
    };
    let p = prepare_hybrid_cb_model(&c, &m, &model, &config(512)).unwrap();
    let h = p.times()[1];
    let sampler = HybridCbJointSampler::new(
        &[0.0, h],
        &[1.0],
        vec![HybridCbJointIssuer {
            prepared: &p,
            loadings: vec![0.4],
        }],
        vec![
            HybridCbJointEquity {
                prepared: &p,
                issuer_index: 0,
                loadings: vec![0.3],
            },
            HybridCbJointEquity {
                prepared: &p,
                issuer_index: 0,
                loadings: vec![0.3],
            },
        ],
        HybridCbJointCounterparty {
            base_hazard: 0.3,
            mean_reversion: 0.6,
            log_volatility: 0.2,
            loadings: vec![0.5],
        },
        88,
    )
    .unwrap();
    let target = hw_gaussian_step(0.1, 0.03, 0.8, 0.4, 0.3, 0.12, 0.4, h, 0.0, 0.0)
        .unwrap()
        .covariance;
    let shift = hw_discount_shift(&model, &m, 0.0, h).unwrap();
    let mut sum = [0.0; 4];
    let mut squares = [[0.0; 4]; 4];
    let count = 12000;
    for path in 0..count {
        let points = sampler.sample_path(990, path).unwrap();
        let end = &points[1];
        let state = end.equity_states[0];
        let iz = -end.discount.ln() - shift;
        let mass = 0.5 * h * p.survival_scales()[0] * (1.0 + state.hazard_y.exp());
        if end.issuer_defaulted[0] {
            continue;
        }
        let ws =
            (state.log_spot - m.spot.ln() - shift - iz + 0.5 * 0.2_f64.powi(2) * h - mass) / 0.2;
        let x = [state.rate_z, iz, state.hazard_y, ws];
        for i in 0..4 {
            sum[i] += x[i] / count as f64;
            for j in 0..4 {
                squares[i][j] += x[i] * x[j] / count as f64;
            }
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            assert!(
                (squares[i][j] - sum[i] * sum[j] - target[i][j]).abs()
                    < 0.055 * (target[i][i] * target[j][j]).sqrt(),
                "cov {i} {j}"
            );
        }
    }
}

#[test]
fn w6_joint_counterparty_log_ou_is_calibrated_to_survival_not_mean_intensity() {
    use ccb::hybrid_amc::*;
    let c = simple_contract(false);
    let mut m = market(None);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let p = prepare_hybrid_cb_model(&c, &m, &model, &config(256)).unwrap();
    let sampler = HybridCbJointSampler::new(
        p.times(),
        &[],
        vec![HybridCbJointIssuer {
            prepared: &p,
            loadings: vec![],
        }],
        vec![HybridCbJointEquity {
            prepared: &p,
            issuer_index: 0,
            loadings: vec![],
        }],
        HybridCbJointCounterparty {
            base_hazard: 1.0,
            mean_reversion: 0.3,
            log_volatility: 0.8,
            loadings: vec![],
        },
        15,
    )
    .unwrap();
    let mut pairs = Vec::new();
    for pair in 0..1024 {
        let mut q = 0.0;
        for leg in 0..2 {
            let path = sampler.sample_path(71, 2 * pair + leg).unwrap();
            q += 0.5
                * (-path
                    .iter()
                    .map(|p| p.counterparty_hazard_integral)
                    .sum::<f64>())
                .exp();
        }
        pairs.push(q);
    }
    let mean = pairs.iter().sum::<f64>() / pairs.len() as f64;
    let se = (pairs.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
        / (pairs.len() * (pairs.len() - 1)) as f64)
        .sqrt();
    let expected = (-p.times().last().unwrap()).exp();
    // Independent calibration and evaluation use equal pair budgets.
    assert!(
        (mean - expected).abs() < 5.0 * 2.0_f64.sqrt() * se,
        "survival {mean} versus {expected}, SE {se}"
    );
}

#[test]
fn w7_fused_slice_gradient_chain_rule_and_checked_identity() {
    use ccb::*;
    let key = event_state();
    let s = fit_hybrid_cb_chebyshev_slice_3d(
        0.5,
        key.clone(),
        [(3.0, 5.0), (-0.1, 0.1), (-0.5, 0.5)],
        [2, 2, 2],
        |x, z, y| 10.0 + x * x + 3.0 * x * z - 2.0 * x * y + z * y,
    )
    .unwrap();
    let state = HybridCbConditionalState {
        horizon_time: 0.5,
        log_spot: 4.1,
        rate_z: 0.02,
        hazard_y: 0.3,
    };
    let g = s.eval_value_gradient(state, &key).unwrap();
    let old = s.eval(state, &key).unwrap();
    assert!((g.value - s.eval_value(state, &key).unwrap()).abs() < 1e-12);
    for (a, b) in
        g.gradient
            .into_iter()
            .zip([old.delta * state.log_spot.exp(), old.dv_dz, old.dv_dy])
    {
        assert!((a - b).abs() < 1e-11);
    }
    let hazard = 0.2 * state.hazard_y.exp();
    let mapped = g
        .market_gradient(state.log_spot.exp(), 2.0, hazard)
        .unwrap();
    assert!((mapped[0] - old.delta).abs() < 1e-12);
    assert!((mapped[1] - 2.0 * old.dv_dz).abs() < 1e-12);
    assert!((mapped[2] - old.dv_dy / hazard).abs() < 1e-11);
    assert!(g.market_gradient(state.log_spot.exp(), 1.0, 0.0).is_err());
    assert!(
        s.eval_value_gradient(
            HybridCbConditionalState {
                horizon_time: 0.6,
                ..state
            },
            &key
        )
        .is_err()
    );
    assert!(
        s.eval_value_gradient(
            HybridCbConditionalState {
                rate_z: 0.2,
                ..state
            },
            &key
        )
        .is_err()
    );
    let root = fit_hybrid_cb_chebyshev_slice_3d(
        0.0,
        key.clone(),
        [(4.0, 4.0), (0.0, 0.0), (0.0, 0.0)],
        [0; 3],
        |_, _, _| 100.0,
    )
    .unwrap();
    let g = root
        .eval_value_gradient(
            HybridCbConditionalState {
                horizon_time: 0.0,
                log_spot: 4.0,
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            &key,
        )
        .unwrap();
    assert_eq!(g.gradient, [0.0; 3]);
    assert!(g.market_gradient(4.0_f64.exp(), 1.0, 0.2).is_err());
}

fn w7_joint<'a>(
    p: &'a ccb::PreparedHybridCbModel,
    equity: &'a ccb::PreparedHybridCbModel,
    cp: f64,
) -> Result<ccb::HybridCbJointSampler<'a>, CbPricingError> {
    ccb::HybridCbJointSampler::new(
        p.times(),
        &[0.0],
        vec![ccb::HybridCbJointIssuer {
            prepared: p,
            loadings: vec![0.0],
        }],
        vec![ccb::HybridCbJointEquity {
            prepared: equity,
            issuer_index: 0,
            loadings: vec![0.0],
        }],
        ccb::HybridCbJointCounterparty {
            base_hazard: cp,
            mean_reversion: 0.4,
            log_volatility: 0.2,
            loadings: vec![0.0],
        },
        17,
    )
}

#[test]
fn w7_joint_rejects_conflicting_issuer_credit_recovery_and_accepts_shorter_equity() {
    let contract = simple_contract(false);
    let cfg = LsmcConfig {
        num_paths: 256,
        steps_per_year: 4,
        ..Default::default()
    };
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let m = market(Some(0.1));
    let p = ccb::prepare_hybrid_cb_model(&contract, &m, &model, &cfg).unwrap();
    for field in 0..4 {
        let mut bad = m.clone();
        let mut model_bad = model;
        match field {
            0 => bad.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0),
            1 => bad.credit_recovery = Some(0.2),
            2 => model_bad.hazard_mean_reversion += 0.2,
            _ => model_bad.hazard_log_volatility = 0.1,
        }
        let q = ccb::prepare_hybrid_cb_model(&contract, &bad, &model_bad, &cfg).unwrap();
        assert!(
            matches!(
                w7_joint(&p, &q, 0.2),
                Err(CbPricingError::InvalidRequest(_))
            ),
            "field={field}"
        );
    }
    let mut spec = contract.spec.spec.clone();
    spec.maturity_date = contract.valuation_date.add_days(60);
    spec.conversion.window_end = spec.maturity_date;
    let short = ccb::resolve_contract(
        spec.validate().unwrap(),
        &contract.calendar,
        contract.valuation_date,
        None,
    )
    .unwrap();
    let q = ccb::prepare_hybrid_cb_model(&short, &m, &model, &cfg).unwrap();
    let mut times = p.times().to_vec();
    times.extend(q.times());
    times.sort_by(f64::total_cmp);
    times.dedup();
    ccb::HybridCbJointSampler::new(
        &times,
        &[0.0],
        vec![ccb::HybridCbJointIssuer {
            prepared: &p,
            loadings: vec![0.0],
        }],
        vec![ccb::HybridCbJointEquity {
            prepared: &q,
            issuer_index: 0,
            loadings: vec![0.0],
        }],
        ccb::HybridCbJointCounterparty {
            base_hazard: 0.2,
            mean_reversion: 0.4,
            log_volatility: 0.0,
            loadings: vec![0.0],
        },
        17,
    )
    .unwrap();
}

#[allow(clippy::needless_range_loop)]
#[test]
fn w7_joint_path_tangents_match_calibrated_crn_bumps_and_default_scores() {
    use ccb::*;
    let contract = simple_contract(false);
    let cfg = LsmcConfig {
        num_paths: 256,
        steps_per_year: 4,
        seed: 17,
        ..Default::default()
    };
    let model = HwHazardCbModel {
        rate_volatility: 0.01,
        hazard_log_volatility: 0.2,
        default_stock_jump_fraction: 0.5,
        ..Default::default()
    };
    let m = market(Some(0.1));
    let p = prepare_hybrid_cb_model(&contract, &m, &model, &cfg).unwrap();
    let sampler = w7_joint(&p, &p, 0.2).unwrap();
    let directions = [
        HybridCbRiskDirection::InitialLogSpot { equity_index: 0 },
        HybridCbRiskDirection::DomesticParallelZeroRate,
        HybridCbRiskDirection::IssuerParallelHazard { issuer_index: 0 },
        HybridCbRiskDirection::CounterpartyBaseHazard,
    ];
    let path = sampler
        .sample_path_with_tangents(29, 0, &directions)
        .unwrap();
    let observed = sampler
        .sample_path_with_credit_states(29, 0, &directions)
        .unwrap();
    let other = sampler
        .sample_path_with_credit_states(29, 1, &directions)
        .unwrap();
    assert_eq!(observed.path.tangents, path.tangents);
    assert_eq!(
        observed.credit[0].counterparty_intensities,
        other.credit[0].counterparty_intensities
    );
    assert_ne!(
        observed.credit[0].counterparty_intensities[0],
        path.points[1].counterparty_hazard_integral / (p.times()[1] - p.times()[0])
    );
    let plain = sampler.sample_path(29, 0).unwrap();
    for (a, b) in path.points.iter().zip(&plain) {
        assert_eq!(a.discount, b.discount);
        assert_eq!(a.equity_states, b.equity_states);
        assert_eq!(a.issuer_defaulted, b.issuer_defaulted);
    }
    let h = 1e-5;
    for lane in 0..4 {
        let bumped = |sign: f64| {
            let mut market = m.clone();
            match lane {
                0 => {
                    market.spot *= (sign * h).exp();
                    market.equity_surface.as_mut().unwrap().spot = market.spot;
                }
                1 => {
                    for (t, d) in market
                        .discount_curve
                        .times
                        .iter()
                        .zip(&mut market.discount_curve.discounts)
                    {
                        *d *= (-sign * h * t).exp();
                    }
                }
                2 => market
                    .credit_curve
                    .as_mut()
                    .unwrap()
                    .hazard_rates
                    .iter_mut()
                    .for_each(|x| *x += sign * h),
                _ => {}
            }
            let pp = prepare_hybrid_cb_model(&contract, &market, &model, &cfg).unwrap();
            w7_joint(&pp, &pp, 0.2 + if lane == 3 { sign * h } else { 0.0 })
                .unwrap()
                .sample_path(29, 0)
                .unwrap()
        };
        let up = bumped(1.0);
        let down = bumped(-1.0);
        for k in 0..plain.len() {
            assert_eq!(up[k].issuer_defaulted, down[k].issuer_defaulted);
            let t = &path.tangents[k][lane];
            assert!(
                ((up[k].discount.ln() - down[k].discount.ln()) / (2.0 * h) - t.log_discount).abs()
                    < 2e-8
            );
            assert!(
                ((up[k].equity_states[0].log_spot - down[k].equity_states[0].log_spot) / (2.0 * h)
                    - t.equity_coordinates[0][0])
                    .abs()
                    < 2e-7
            );
            assert!(
                ((up[k].counterparty_hazard_integral - down[k].counterparty_hazard_integral)
                    / (2.0 * h)
                    - t.counterparty_hazard_integral)
                    .abs()
                    < 2e-8
            );
        }
    }
    // One independent antithetic cluster per observation; E[score]=0 and E[1_survive*score]=Q'.
    let mut means = Vec::new();
    let mut survival = Vec::new();
    for pair in 0..2048 {
        let mut score = 0.0;
        let mut survival_score = 0.0;
        for lane in 0..2 {
            let x = sampler
                .sample_path_with_tangents(91, 2 * pair + lane, &directions[2..3])
                .unwrap();
            let score_last = x.tangents.last().unwrap()[0].issuer_default_score;
            score += 0.5 * score_last;
            if !x.points.last().unwrap().issuer_defaulted[0] {
                survival_score += 0.5 * score_last;
            }
        }
        means.push(score);
        survival.push(survival_score);
    }
    let check = |xs: &[f64], expected: f64| {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let se = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
        assert!(
            (mean - expected).abs() < 5.0 * se + 0.002,
            "mean {mean}, expected {expected}, SE {se}"
        );
    };
    check(&means, 0.0);
    let t = *p.times().last().unwrap();
    check(&survival, -t * (-0.1 * t).exp());
    let zero = prepare_hybrid_cb_model(&contract, &market(Some(0.0)), &model, &cfg).unwrap();
    assert!(
        w7_joint(&zero, &zero, 0.0)
            .unwrap()
            .sample_path_with_tangents(1, 0, &directions[2..3])
            .is_err()
    );
    assert!(
        w7_joint(&zero, &zero, 0.0)
            .unwrap()
            .sample_path_with_tangents(1, 0, &directions[3..])
            .is_ok()
    );
}

#[test]
fn w7_cash_dividend_path_jacobian_and_unique_shared_issuer_score() {
    use ccb::*;
    let c = simple_contract(false);
    let mut m = market(Some(0.01));
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let date = c.valuation_date.add_days(60);
    m.dividends = vec![DiscreteDividend { date, amount: 2.0 }];
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let config = LsmcConfig {
        num_paths: 256,
        steps_per_year: 4,
        ..Default::default()
    };
    let p = prepare_hybrid_cb_model(&c, &m, &model, &config).unwrap();
    let one = w7_joint(&p, &p, 0.2).unwrap();
    let two = HybridCbJointSampler::new(
        p.times(),
        &[0.0],
        vec![HybridCbJointIssuer {
            prepared: &p,
            loadings: vec![0.0],
        }],
        vec![
            HybridCbJointEquity {
                prepared: &p,
                issuer_index: 0,
                loadings: vec![0.0]
            };
            2
        ],
        HybridCbJointCounterparty {
            base_hazard: 0.2,
            mean_reversion: 0.4,
            log_volatility: 0.2,
            loadings: vec![0.0],
        },
        17,
    )
    .unwrap();
    let dirs = [
        HybridCbRiskDirection::InitialLogSpot { equity_index: 0 },
        HybridCbRiskDirection::IssuerParallelHazard { issuer_index: 0 },
    ];
    for path in 0..64 {
        let a = one.sample_path_with_tangents(77, path, &dirs).unwrap();
        let sidecar = one.sample_path_with_credit_states(77, path, &dirs).unwrap();
        assert_eq!(sidecar.path.tangents, a.tangents);
        for (a, b) in a.points.iter().zip(&sidecar.path.points) {
            assert_eq!(a.discount.to_bits(), b.discount.to_bits());
            assert_eq!(a.equity_states, b.equity_states);
            assert_eq!(
                a.counterparty_hazard_integrals,
                b.counterparty_hazard_integrals
            );
        }
        assert_eq!(sidecar.credit.len(), a.points.len());
        assert!(
            sidecar
                .credit
                .iter()
                .flat_map(|c| &c.counterparty_intensities)
                .all(|x| x.is_finite() && *x >= 0.0)
        );

        let b = two.sample_path_with_tangents(77, path, &dirs).unwrap();
        for k in 0..a.points.len() {
            assert_eq!(a.points[k].issuer_defaulted, b.points[k].issuer_defaulted);
            assert_eq!(
                a.tangents[k][1].issuer_default_score,
                b.tangents[k][1].issuer_default_score
            );
            if p.times()[k] >= 60.0 / 365.0 && !a.points[k].issuer_defaulted[0] {
                let before = m.spot * ((0.02_f64 + 0.01) * 60.0 / 365.0).exp();
                assert!(
                    (a.tangents[k][0].equity_coordinates[0][0] - before / (before - 2.0)).abs()
                        < 1e-12
                );
            }
            assert_eq!(b.tangents[k][0].equity_coordinates[1], [0.0; 3]);
        }
    }
}

#[test]
fn w8_full_hybrid_jet_physical_hessian_and_collapsed_identification() {
    use ccb::*;
    let key = event_state();
    let bounds = [(3.0, 5.0), (-0.1, 0.1), (-0.5, 0.5)];
    let slice = fit_hybrid_cb_chebyshev_slice_3d(0.5, key.clone(), bounds, [2, 2, 2], |x, z, y| {
        10.0 + x * x + 3.0 * x * z - 2.0 * x * y + z * y + 4.0 * z * z + 5.0 * y * y
    })
    .unwrap();
    let state = HybridCbConditionalState {
        horizon_time: 0.5,
        log_spot: 4.1,
        rate_z: 0.02,
        hazard_y: 0.3,
    };
    let j = slice.eval_value_gradient_hessian(state, &key).unwrap();
    for (a, b) in j
        .hessian_upper
        .into_iter()
        .zip([2.0, 3.0, -2.0, 8.0, 1.0, 10.0])
    {
        assert!((a - b).abs() < 1e-9);
    }
    assert_eq!(j.identified_axes, [true; 3]);
    let spot = state.log_spot.exp();
    let hazard = 0.2 * state.hazard_y.exp();
    let m = j.market_jet(spot, 2.0, hazard).unwrap();
    let expected = [
        (2.0 - j.gradient[0]) / spot / spot,
        6.0 / spot,
        -2.0 / spot / hazard,
        32.0,
        2.0 / hazard,
        (10.0 - j.gradient[2]) / hazard / hazard,
    ];
    for (a, b) in m.hessian_upper.into_iter().zip(expected) {
        assert!((a - b).abs() < 1e-8);
    }
    assert!(j.market_jet(spot, 1.0, 0.0).is_err());
    assert!(
        slice
            .eval_value_gradient_hessian(
                HybridCbConditionalState {
                    rate_z: 0.11,
                    ..state
                },
                &key
            )
            .is_err()
    );
    let collapsed = fit_hybrid_cb_chebyshev_slice_3d(
        0.5,
        key.clone(),
        [(4.1, 4.1), (0.02, 0.02), (0.3, 0.3)],
        [0; 3],
        |_, _, _| 100.0,
    )
    .unwrap();
    let j = collapsed.eval_value_gradient_hessian(state, &key).unwrap();
    assert_eq!(j.identified_axes, [false; 3]);
    assert!(j.market_jet(spot, 1.0, hazard).is_err());
}

#[test]
fn w8_conditioned_root_patch_is_prepared_not_a_clamped_query() {
    use ccb::*;
    let base = simple_contract(false);
    let mut spec = base.spec.spec.clone();
    spec.conversion.window_start = spec.maturity_date;
    let c = resolve_contract(
        spec.validate().unwrap(),
        &base.calendar,
        base.valuation_date,
        None,
    )
    .unwrap();
    let mut m = market(Some(0.02));
    m.spot = 10.0;
    m.equity_surface.as_mut().unwrap().spot = 10.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let cfg = LsmcConfig {
        num_paths: 128,
        steps_per_year: 4,
        basis_degree: 0,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let p = prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let root = HybridCbHorizonRequest {
        horizon_time: 0.0,
        bounds: [(10.0_f64.ln(), 10.0_f64.ln()), (0.0, 0.0), (0.0, 0.0)],
        degrees: [0; 3],
    };
    let surface = fit_hybrid_cb_chebyshev_surface(
        &p,
        &HybridCbSurfaceRequest {
            config: cfg,
            horizons: vec![root],
        },
    )
    .unwrap();
    let patch = surface
        .with_conditioned_risk_patch(
            &p,
            0.0,
            [(2.2, 2.4), (-0.01, 0.01), (-0.1, 0.1)],
            [2, 2, 2],
            &cfg,
        )
        .unwrap();
    assert!(patch.diagnostics().conditional_amc_calls > 0);
    let s = &patch.slices()[0].value;
    let state = HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: 10.0_f64.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let jet = s
        .eval_value_gradient_hessian(state, s.event_state_key())
        .unwrap();
    assert_eq!(jet.identified_axes, [true; 3]);
    assert!(jet.gradient[1] < -1.0);
    assert!(
        s.eval_value_gradient_hessian(
            HybridCbConditionalState {
                rate_z: 0.02,
                ..state
            },
            s.event_state_key()
        )
        .is_err()
    );
}

#[test]
fn w9_indexed_equity_vega_preserves_rng_and_dividend_chain_rule() {
    use ccb::*;
    fn joint(p: &PreparedHybridCbModel) -> HybridCbJointSampler<'_> {
        HybridCbJointSampler::new(
            p.times(),
            &[0.0],
            vec![HybridCbJointIssuer {
                prepared: p,
                loadings: vec![0.0],
            }],
            vec![HybridCbJointEquity {
                prepared: p,
                issuer_index: 0,
                loadings: vec![0.0],
            }],
            HybridCbJointCounterparty {
                base_hazard: 0.2,
                mean_reversion: 0.4,
                log_volatility: 0.0,
                loadings: vec![0.0],
            },
            17,
        )
        .unwrap()
    }
    let c = simple_contract(false);
    let mut m = market(Some(0.01));
    m.dividends = vec![DiscreteDividend {
        date: c.valuation_date.add_days(60),
        amount: 2.0,
    }];
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let config = LsmcConfig {
        num_paths: 256,
        steps_per_year: 4,
        ..Default::default()
    };
    for sigma in [0.0, 0.25] {
        m.equity_surface.as_mut().unwrap().flat_volatility = sigma;
        let p = prepare_hybrid_cb_model(&c, &m, &model, &config).unwrap();
        let sampler = joint(&p);
        let direction = [HybridCbRiskDirection::EquityFlatVolatility { equity_index: 0 }];
        assert!(
            sampler
                .sample_path_with_tangents(
                    77,
                    0,
                    &[HybridCbRiskDirection::EquityFlatVolatility { equity_index: 5 }]
                )
                .is_err()
        );
        for path in 0..8 {
            let exact = sampler
                .sample_path_with_tangents(77, path, &direction)
                .unwrap();
            let plain = sampler.sample_path(77, path).unwrap();
            for (a, b) in exact.points.iter().zip(&plain) {
                assert_eq!(a.equity_states, b.equity_states);
                assert_eq!(a.issuer_defaulted, b.issuer_defaulted);
            }
            for h in [1e-5, 5e-6, 2e-5] {
                let mut up = m.clone();
                up.equity_surface.as_mut().unwrap().flat_volatility += h;
                let up = prepare_hybrid_cb_model(&c, &up, &model, &config).unwrap();
                let up = joint(&up).sample_path(77, path).unwrap();
                let mut dn = m.clone();
                dn.equity_surface.as_mut().unwrap().flat_volatility = (sigma - h).max(0.0);
                let dn = prepare_hybrid_cb_model(&c, &dn, &model, &config).unwrap();
                let dn = joint(&dn).sample_path(77, path).unwrap();
                for k in 0..exact.points.len() {
                    let fd = (up[k].equity_states[0].log_spot - dn[k].equity_states[0].log_spot)
                        / (if sigma == 0.0 { h } else { 2.0 * h });
                    assert!(
                        (fd - exact.tangents[k][0].equity_coordinates[0][0]).abs() < 5e-5,
                        "{sigma} {k}: {fd}"
                    );
                }
            }
        }
    }
}

#[test]
fn w9_coefficient_response_preserves_fixed_state_parameter_gradient_and_source() {
    use ccb::*;
    let key = event_state();
    let bounds = [(3.0, 5.0), (-0.1, 0.1), (-0.5, 0.5)];
    let fit = |sigma| {
        fit_hybrid_cb_chebyshev_slice_3d(0.0, key.clone(), bounds, [4; 3], |x, z, y| {
            10.0 + x * x + sigma * (3.0 + x * z + y * y)
        })
        .unwrap()
    };
    let base = fit(0.2);
    let response = HybridCbCoefficientResponsePatch::from_analytic_response(&base, |x, z, y| {
        3.0 + x * z + y * y
    })
    .unwrap();
    let state = HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: 4.0,
        rate_z: 0.03,
        hazard_y: 0.2,
    };
    let jet = response.evaluate(state, &key).unwrap();
    assert!((jet.value - 3.16).abs() < 1e-12);
    assert!((jet.gradient[0] - 0.03).abs() < 1e-12);
    assert!((jet.gradient[1] - 4.0).abs() < 1e-12);
    assert!((jet.gradient[2] - 0.4).abs() < 1e-12);
    assert_eq!(
        response.source,
        ParameterResponseSource::AnalyticCoefficientTangents
    );
    let fd =
        HybridCbCoefficientResponsePatch::from_bumped_surrogates(&fit(0.199), &fit(0.201), 0.001)
            .unwrap();
    assert_eq!(
        fd.source,
        ParameterResponseSource::FiniteDifferenceBumpedSurrogate
    );
    assert!((fd.evaluate(state, &key).unwrap().value - jet.value).abs() < 1e-10);
    assert!(HybridCbCoefficientResponsePatch::from_bumped_surrogates(&base, &base, 0.0).is_err());
}

#[test]
fn w10_third_hybrid_jet_pullbacks_and_unidentified_axes() {
    use ccb::*;
    let key = event_state();
    let q = HybridCbConditionalState {
        horizon_time: 0.5,
        log_spot: 4.1,
        rate_z: 0.02,
        hazard_y: 0.3,
    };
    let slice = fit_hybrid_cb_chebyshev_slice_3d(
        0.5,
        key.clone(),
        [(3.0, 5.0), (-0.1, 0.1), (-0.5, 0.5)],
        [3; 3],
        |x, z, y| {
            100.0
                + x * x * x
                + 2.0 * x * x * z
                + 3.0 * x * x * y
                + 4.0 * x * z * z
                + 5.0 * x * z * y
                + 6.0 * x * y * y
                + 7.0 * z * z * z
                + 8.0 * z * z * y
                + 9.0 * z * y * y
                + 10.0 * y * y * y
        },
    )
    .unwrap();
    let j = slice.eval_jet3_clenshaw(q, &key).unwrap();
    for (a, b) in j
        .jet
        .third_upper
        .into_iter()
        .zip([6.0, 4.0, 6.0, 8.0, 5.0, 12.0, 42.0, 16.0, 18.0, 60.0])
    {
        assert!((a - b).abs() < 1e-7);
    }
    let m = j.market_jet(q.log_spot.exp(), 2.0, 0.2).unwrap();
    assert!(m.third_upper.iter().all(|x| x.is_finite()));
    assert!(j.market_jet(100.0, 1.0, 0.0).is_err());
    let constant = fit_hybrid_cb_chebyshev_slice_3d(
        0.5,
        key.clone(),
        [(4.1, 4.1), (0.02, 0.02), (0.3, 0.3)],
        [0; 3],
        |_, _, _| 100.0,
    )
    .unwrap();
    assert_eq!(
        constant
            .eval_jet3_clenshaw(q, &key)
            .unwrap()
            .identified_axes,
        [false; 3]
    );
    let exact = HybridCb3DJetOrder3 {
        jet: ChebyshevJet3DOrder3 {
            value: 100.0,
            gradient: [100.0, 0.0, 0.0],
            hessian_upper: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            third_upper: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        branch: HybridCbGradientBranch::Conversion,
        identified_axes: [true; 3],
    };
    assert_eq!(
        exact.market_jet(100.0, 1.0, 0.2).unwrap().third_upper,
        [0.0; 10]
    );
}

#[test]
fn w12_covariance_factor_is_scale_invariant() {
    for scale in [1e-16_f64, 1.0, 1e16] {
        let l = ccb::factor_psd_covariance([[scale; 4]; 4]).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let value: f64 = (0..4).map(|k| l[i][k] * l[j][k]).sum();
                assert!((value / scale - 1.0).abs() < 1e-12);
            }
        }
    }
    assert_eq!(
        ccb::factor_psd_covariance([[0.0; 4]; 4]).unwrap(),
        [[0.0; 4]; 4]
    );
    let mut bad = [[1e-16; 4]; 4];
    bad[0][1] = 0.0;
    assert!(ccb::factor_psd_covariance(bad).is_err());
}

#[test]
fn w13_zero_a_ou_kernel_retains_dimensionful_and_extreme_limits() {
    for b in [0.0_f64, 1e-10, 1.0, 2.0] {
        for h in [0.0, 1.0, 1e100] {
            let expected = if h == 0.0 {
                0.0
            } else if b == 0.0 {
                h * h * 0.5
            } else if h == 1e100 {
                1.0 / (b * b)
            } else if b == 1e-10 {
                0.5 - b / 3.0
            } else {
                (1.0 - (1.0 + b * h) * (-b * h).exp()) / (b * b)
            };
            let actual = hw_d_kernel(0.0, b, h);
            assert!(actual.is_finite());
            assert!(
                (actual - expected).abs() <= 2e-15 * expected.abs().max(1.0),
                "b={b} h={h}: {actual} != {expected}"
            );
        }
    }
    assert_close(hw_d_kernel(0.0, -1.0, 1.0), 1.0, 1e-14);
    assert_close(hw_d_kernel(1e-110, 1.0, 1e100), 1.0, 1e-14);
}

#[test]
fn captured_surface_rejects_stale_ledger_and_refits_resolved_cashflows() {
    use ccb::*;
    let c = simple_contract(true);
    let m = market(None);
    let model = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let cfg = config(8);
    let root = HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: m.spot.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let request = HybridCbSurfaceRequest {
        config: cfg,
        horizons: vec![HybridCbHorizonRequest {
            horizon_time: 0.0,
            bounds: [(root.log_spot, root.log_spot), (0., 0.), (0., 0.)],
            degrees: [0; 3],
        }],
    };
    let prepare =
        |c: &ResolvedConvertibleBond| prepare_hybrid_cb_model(c, &m, &model, &cfg).unwrap();
    let p = prepare(&c);
    let old = fit_hybrid_cb_chebyshev_surface(&p, &request).unwrap();
    let key = c.event_state_key(&c.calendar);
    for change_policy in [false, true] {
        let mut stale = c.clone();
        if change_policy {
            stale.event_book.conflict_policy.priority.swap(1, 2);
        } else {
            stale
                .event_book
                .events
                .iter_mut()
                .find(|e| matches!(e.kind, EventKind::Redemption))
                .unwrap()
                .cash_amount = 300.;
        }
        let p2 = prepare(&stale);
        assert!(matches!(
            old.validate_prepared_model(&p2),
            Err(CbPricingError::InvalidRequest(_))
        ));
        assert!(matches!(
            fit_hybrid_cb_chebyshev_surface(&p2, &request),
            Err(CbPricingError::UnsupportedClause(_))
        ));
    }
    let mut spec = c.spec.spec.clone();
    spec.maturity_redemption_pct = 300.;
    let updated = resolve_spec(spec, c.valuation_date);
    let p2 = prepare(&updated);
    let surface = fit_hybrid_cb_chebyshev_surface(&p2, &request).unwrap();
    let post = HybridCbEventSide::PostEvent;
    let new_key = updated.event_state_key(&updated.calendar);
    assert!(matches!(
        surface.eval(root, &key, post),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let (price, floor) = surface
        .eval_values_at_horizon(root, &new_key, post)
        .unwrap();
    let direct = price_hybrid_amc_cb(&updated, &m, &model, None, &cfg).unwrap();
    assert_eq!((price, floor), (direct.total_price, direct.bond_floor));
    assert_close(
        price,
        300. * m.discount_factor(*p2.times().last().unwrap()),
        1e-10,
    );
}

#[test]
fn conditioned_patch_matches_the_ex_coupon_roll_and_admits_only_surface_terms() {
    use ccb::*;
    let base = simple_contract(true);
    let today = base.valuation_date;
    let mut spec = base.spec.spec;
    spec.coupons = vec![
        fixed_coupon(today, today.add_days(182), 3.),
        fixed_coupon(today.add_days(182), today.add_days(183), 2.),
    ];
    let c = resolve_spec(spec, today);
    let m = market(None);
    let model = HwHazardCbModel {
        rate_volatility: 0.,
        hazard_log_volatility: 0.,
        ..Default::default()
    };
    let cfg = config(8);
    let p = prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let x = m.spot.ln();
    let surface = fit_hybrid_cb_chebyshev_surface(
        &p,
        &HybridCbSurfaceRequest {
            horizons: vec![HybridCbHorizonRequest {
                horizon_time: 0.,
                bounds: [(x, x), (0., 0.), (0., 0.)],
                degrees: [0; 3],
            }],
            config: cfg,
        },
    )
    .unwrap();
    let bounds = [(x - 0.01, x + 0.01), (-0.02, 0.02), (-0.02, 0.02)];
    let dilution = DilutionTerms {
        existing_shares: 1000.,
        total_issue_units: 100.,
        treasury_shares: 0.,
        mode: DilutionMode::BlockDilution,
    };
    let incompatible = LsmcConfig {
        dilution: Some(dilution),
        ..cfg
    };
    assert!(matches!(
        surface.with_conditioned_risk_patch(&p, 0., bounds, [2; 3], &incompatible),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    for day in [181, 182, 183] {
        let t = day as f64 / 365.;
        let rolled = try_roll_cb_lifecycle(&c, day, None).unwrap().contract;
        let canonical = resolve_spec(c.spec.spec.clone(), rolled.valuation_date);
        let key = canonical.event_state_key(&canonical.calendar);
        let state = HybridCbConditionalState {
            horizon_time: t,
            log_spot: x,
            rate_z: 0.,
            hazard_y: 0.,
        };
        let direct = price_hybrid_amc_cb_conditioned(&rolled, &p, state, None, &cfg).unwrap();
        let patch = surface
            .with_conditioned_risk_patch(&p, t, bounds, [2; 3], &cfg)
            .unwrap();
        let (price, floor) = patch
            .eval_values_at_horizon(state, &key, HybridCbEventSide::PostEvent)
            .unwrap();
        assert_close(price, direct.total_price, 1e-10);
        assert_close(floor, direct.bond_floor, 1e-10);
    }
}

#[test]
fn lsmc_greeks_exclude_opening_cash_and_distinguish_scheduled_from_simulated_default() {
    use ccb::*;
    let base = simple_contract(true);
    let today = base.valuation_date;
    let mut m = market(Some(0.));
    m.discount_curve.discounts.fill(1.);
    m.spot = 200.;
    let surface = m.equity_surface.as_mut().unwrap();
    surface.spot = m.spot;
    surface.flat_volatility = 0.;
    let cfg = config(16);
    let greeks =
        |c| evaluate_lsmc_pathwise_lr_greeks(c, &m, &cfg, &DiagnosticsRequest::default()).unwrap();
    let mut spec = base.spec.spec;
    let yesterday = today.add_days(-1);
    spec.issue_date = yesterday;
    spec.coupons = vec![fixed_coupon(yesterday, today, 10.)];
    let t = (spec.maturity_date - today) as f64 / 365.;
    let opening = greeks(&resolve_spec(spec.clone(), today));
    assert_close(opening.base_price, 110., 1e-12);
    assert_close(opening.pathwise_rho, -100. * t, 1e-10);
    assert_close(opening.lr_cs01, 1e-4 * (40. - 100.) * t, 1e-12);

    let scheduled = today.add_days(182);
    spec.default_terms.default_date = Some(scheduled);
    spec.default_terms.equity_loss = 0.25;
    let c = resolve_spec(spec, today);
    let previous = c
        .future_exchange_dates
        .iter()
        .copied()
        .take_while(|d| *d < scheduled)
        .last()
        .unwrap();
    for hazard in [0., 0.2] {
        let mut market = m.clone();
        market
            .credit_curve
            .as_mut()
            .unwrap()
            .hazard_rates
            .fill(hazard);
        let g = evaluate_lsmc_pathwise_lr_greeks(&c, &market, &cfg, &DiagnosticsRequest::default())
            .unwrap();
        if hazard == 0. {
            assert_close(g.base_price, 50., 1e-12);
            assert_eq!(g.pathwise_delta, 0.);
            assert_close(g.pathwise_rho, -40. * 182. / 365., 1e-10);
            // Earlier simulated shocks receive max(40, 0.75*200) instead of the scheduled 40.
            assert_close(
                g.lr_cs01,
                1e-4 * (150. - 40.) * (previous - today) as f64 / 365.,
                1e-12,
            );
        }
        assert_close(g.pathwise_delta, g.bump_delta, 1e-11);
        assert_close(g.pathwise_rho, g.bump_rho, 1e-6);
    }
}

#[test]
fn conditional_fit_preserves_the_evaluators_first_typed_error() {
    let calls = std::cell::Cell::new(0);
    let error =
        fit_hybrid_cb_chebyshev_slice(0., 0., 0., event_state(), (3., 5.), (0., 0.), 2, |_, _| {
            calls.set(calls.get() + 1);
            Err::<f64, _>(CbPricingError::ResourceLimit("evaluation stopped".into()))
        })
        .unwrap_err();
    assert!(matches!(error, CbPricingError::ResourceLimit(_)));
    assert_eq!(calls.get(), 1);
}

#[test]
fn joint_grid_must_include_each_equitys_dividend_boundary() {
    use ccb::*;
    let mut c = simple_contract(false);
    c.future_exchange_dates.clear();
    let mut m = market(None);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.;
    let model = HwHazardCbModel {
        rate_volatility: 0.,
        hazard_log_volatility: 0.,
        ..Default::default()
    };
    let cfg = LsmcConfig {
        steps_per_year: 1,
        ..config(8)
    };
    let issuer = prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    m.dividends = vec![DiscreteDividend {
        date: c.valuation_date.add_days(60),
        amount: 30.,
    }];
    let equity = prepare_hybrid_cb_model(&c, &m, &model, &cfg).unwrap();
    let joint = |grid: &[f64]| {
        HybridCbJointSampler::new(
            grid,
            &[],
            vec![HybridCbJointIssuer {
                prepared: &issuer,
                loadings: vec![],
            }],
            vec![HybridCbJointEquity {
                prepared: &equity,
                issuer_index: 0,
                loadings: vec![],
            }],
            HybridCbJointCounterparty {
                base_hazard: 0.,
                mean_reversion: 0.,
                log_volatility: 0.,
                loadings: vec![],
            },
            13,
        )
    };
    assert!(matches!(
        joint(issuer.times()),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let path = joint(equity.times()).unwrap().sample_path(1, 1).unwrap();
    let end = path.last().unwrap();
    assert_close(
        end.discount * end.equity_states[0].log_spot.exp(),
        100. - 30. * m.discount_factor(60. / 365.),
        1e-12,
    );
}

#[test]
fn jump_compensator_and_gaussian_moments_preserve_small_risks() {
    assert_eq!(ccb::default_jump_compensator(1e-19, 0.5), 5e-20);
    assert!(ccb::default_jump_compensator(0., 1.01).is_nan());
    let eta = 1. - f64::EPSILON;
    let expected = -((1. - eta) + eta * (-37_f64).exp()).ln();
    assert_close(ccb::default_jump_compensator(37., eta), expected, 1e-14);
    // Integral of u*exp(-0.001001*u) on [0,1] and the large-b tail 1/(b*(a+b)).
    assert_close(hw_d_kernel(0., 0.001001, 1.), 0.49966645855003183, 2e-15);
    assert_close(hw_d_kernel(0.02, 1e16, 1.) * 1e32, 1., 2e-15);
    assert!(matches!(
        hw_gaussian_step(0., 0., 0., 0., 0., 0., 0., 2., 1e308, 0.),
        Err(CbPricingError::NonFiniteResult)
    ));
    let cov = hw_gaussian_step(0.1, 1e-8, 0.3, 1e-7, 0., 0., 0., 1. / 365., 0., 0.)
        .unwrap()
        .covariance;
    let l = factor_psd_covariance(cov).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            let got = (0..4).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            let scale = cov[i][i].sqrt() * cov[j][j].sqrt();
            assert!((got - cov[i][j]).abs() < 1e-12 * scale, "i={i} j={j} {got}");
        }
    }
    let mut indefinite = cov;
    indefinite[0][1] = 2. * cov[0][0].sqrt() * cov[1][1].sqrt();
    indefinite[1][0] = indefinite[0][1];
    assert!(factor_psd_covariance(indefinite).is_err());
}

#[test]
fn flat_hull_white_shift_resolves_adjacent_time_nodes() {
    let mut m = market(None);
    m.discount_curve.discounts.fill(1.);
    let model = HwHazardCbModel {
        rate_volatility: 0.1,
        rate_mean_reversion: 0.,
        ..Default::default()
    };
    let t = 1_f64;
    let u = t.next_up();
    let shift = ccb::hw_discount_shift(&model, &m, t, u).unwrap();
    assert_close(shift / (u - t), 0.005, 1e-16);
}

#[test]
fn inactive_call_windows_do_not_override_the_live_notice_period() {
    use ccb::*;
    let c = simple_contract(true);
    let t = c.valuation_date;
    let m = market(None);
    let cfg = LsmcConfig {
        enable_extended_clauses: true,
        ..config(8)
    };
    for day in [0, 7] {
        let at = t.add_days(day);
        let mut live = call_on(at, 90.);
        live.notice_days = 21;
        let mut waived = call_on(at, 50.);
        waived.call_waivers.push(CallWaiverWindow {
            start_date: at,
            end_date: at,
            source_id: "waived".into(),
        });
        let mut protected = call_on(at, 50.);
        protected.hard_protection_until = Some(at);
        for inactive in [waived, protected] {
            let mut s = c.spec.spec.clone();
            s.issuer_calls = vec![inactive, live.clone()];
            let resolved = resolve_spec(s, t);
            let g = evaluate_lsmc_pathwise_lr_greeks(
                &resolved,
                &m,
                &cfg,
                &DiagnosticsRequest::default(),
            )
            .unwrap();
            let pay = day as f64 / 365. + 21. / 252.;
            let pv = 90. * (-0.02 * pay).exp();
            assert_close(g.base_price, pv, 1e-10);
            assert_close(g.pathwise_rho, -pay * pv, 1e-10);
        }
    }
}

#[test]
fn price_control_keeps_the_stopped_cashflows_for_lr_and_duration() {
    use ccb::*;
    let mut spec = simple_contract(true).spec.spec;
    let today = spec.issue_date;
    spec.maturity_date = today.add_days(365);
    spec.conversion.window_end = spec.maturity_date;
    spec.conversion.window_start = spec.maturity_date;
    let mut c = resolve_spec(spec, today);
    c.future_exchange_dates.clear();
    let mut m = market(Some(std::f64::consts::LN_2));
    m.discount_curve.discounts.fill(1.);
    let cfg = LsmcConfig {
        steps_per_year: 1,
        use_bond_floor_control_variate: true,
        ..config(64)
    };
    let risk = |cfg| {
        evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default()).unwrap()
    };
    let p = price_lsmc_cb(&c, &m, &cfg)
        .unwrap()
        .exercise_summary
        .prob_default;
    assert!(p > 0. && p < 1.);
    let one = risk(cfg);
    // One payment at year end. The hazard scores are +1 on default and -1
    // on survival. The controlled price has no sampling error.
    assert_close(one.base_price, 70., 1e-12);
    assert_close(one.bump_cs01, -0.003, 1e-10);
    assert_close(one.lr_cs01, 1e-4 * (40. * p - 100. * (1. - p)), 1e-14);
    assert_close(one.pathwise_rho, -(40. * p + 100. * (1. - p)), 1e-12);
    let many = LsmcConfig {
        steps_per_year: 4,
        ..cfg
    };
    let raw = risk(LsmcConfig {
        use_bond_floor_control_variate: false,
        ..many
    });
    let controlled = risk(many);
    assert_eq!(controlled.pathwise_rho, raw.pathwise_rho);
    assert_eq!(controlled.lr_cs01, raw.lr_cs01);
    assert_eq!(controlled.lr_cs01_se, raw.lr_cs01_se);
}

#[test]
fn small_stock_units_keep_zero_cash_gamma_finite() {
    use ccb::*;
    let c = simple_contract(true);
    let mut m = market(None);
    m.spot = 1e-200;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    for vol in [0.2, 1e-200] {
        m.equity_surface.as_mut().unwrap().flat_volatility = vol;
        let g =
            evaluate_lsmc_pathwise_lr_greeks(&c, &m, &config(8), &DiagnosticsRequest::default())
                .unwrap();
        assert_eq!((g.lr_gamma, g.bump_gamma), (0., 0.));
    }
    let key = c.event_state_key(&c.calendar);
    let x = m.spot.ln();
    let constant = fit_hybrid_cb_chebyshev_slice_3d(
        0.,
        key.clone(),
        [(x, x), (0., 0.), (0., 0.)],
        [0; 3],
        |_, _, _| 100.,
    )
    .unwrap();
    let state = HybridCbConditionalState {
        horizon_time: 0.,
        log_spot: x,
        rate_z: 0.,
        hazard_y: 0.,
    };
    assert_eq!(constant.eval(state, &key).unwrap().gamma, 0.);
}
#[test]
fn slv_calendar_leverage_respects_distinct_positive_time_slices() {
    let end = f64::MIN_POSITIVE / 2.0;
    let mut slv = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.0,
            rho: 0.0,
        },
        mixing_fraction: 1.0,
        slices: vec![
            SlvLeverageSlice {
                time: 0.0,
                log_moneyness_grid: vec![0.0],
                leverage: vec![1.0],
            },
            SlvLeverageSlice {
                time: end,
                log_moneyness_grid: vec![0.0],
                leverage: vec![3.0],
            },
        ],
    };
    assert_eq!(interpolate_slv_leverage(&slv, end / 2.0, 0.0), 2.0);
    assert_eq!(interpolate_slv_leverage(&slv, -1.0, 0.0), 1.0);
    slv.slices[1].time = 2.0;
    for invalid in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        slv.slices[0].leverage[0] = invalid;
        assert_eq!(interpolate_slv_leverage(&slv, 1.0, 0.0), 2.0);
        assert_eq!(interpolate_slv_leverage(&slv, 1.0, f64::NAN), 2.0);
    }
}
#[test]
fn hw_b_retains_dimensionless_decay_for_subnormal_reversion() {
    let c = 1e-308;
    let h = 1e308;
    let value = hw_b_kernel(c, h) / h;
    assert!((value - (1.0 - (-1.0_f64).exp())).abs() < 3e-15, "{value}");
}
#[test]
fn hw_gaussian_covariance_scales_across_time_units() {
    for h in [1.0, 1e-200, 1e200] {
        let sigma = 1.0 / h;
        let step = hw_gaussian_step(0.0, sigma, 0.0, sigma, 0.25, 0.25, 0.5, h, 0.0, 0.0).unwrap();
        // Brownian level, its time integral, another level and stock noise.
        let expected = [
            [sigma, 0.5, 0.5 * sigma, 0.25],
            [0.5, h / 3.0, 0.25, h / 8.0],
            [0.5 * sigma, 0.25, sigma, 0.25],
            [0.25, h / 8.0, 0.25, h],
        ];
        for (row, want) in step.covariance.iter().zip(expected) {
            for (&actual, target) in row.iter().zip(want) {
                assert!(
                    (actual / target - 1.0).abs() < 2e-14,
                    "{actual:e} vs {target:e}"
                );
            }
        }
        let factor = factor_psd_covariance(step.covariance).unwrap();
        for (i, row) in factor.iter().enumerate() {
            for (j, col) in factor.iter().enumerate() {
                let v: f64 = row.iter().zip(col).map(|(x, y)| x * y).sum();
                assert!((v / expected[i][j] - 1.0).abs() < 1e-11);
            }
        }
    }
}
#[test]
fn hw_gaussian_fast_reversion_allows_a_finite_stationary_variance() {
    let step = hw_gaussian_step(1e308, 1e154, 1e308, 1e154, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap();
    let cov = step.covariance;
    assert!((cov[0][0] - 0.5).abs() < 2e-14);
    assert!((cov[0][2] - 0.25).abs() < 2e-14);
    assert!((cov[1][1] / 1e-308 - 1.0).abs() < 2e-14);
}
#[test]
fn hw_discount_shift_preserves_finite_integrated_variance() {
    let mut curve = market(None);
    curve.discount_curve.discounts.fill(1.0);
    for h in [1.0, 1e-200, 1e200] {
        let model = HwHazardCbModel {
            rate_mean_reversion: 0.0,
            rate_volatility: 1.0 / h,
            ..Default::default()
        };
        let value = ccb::hw_discount_shift(&model, &curve, 0.0, h).unwrap();
        assert!((value / h - 1.0 / 6.0).abs() < 2e-15, "{value} at {h}");
        let incremental = ccb::hw_discount_shift(&model, &curve, h, 2.0 * h).unwrap();
        assert!(
            (incremental / h - 7.0 / 6.0).abs() < 4e-15,
            "{incremental} at {h}"
        );
    }
}
#[test]
fn hw_gaussian_decayed_mean_avoids_premature_underflow() {
    let step = hw_gaussian_step(800.0, 0.0, 800.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1e300, -1e300).unwrap();
    let expected = (1e300_f64.ln() - 800.0).exp();
    assert!((step.mean[0] / expected - 1.0).abs() < 1e-13);
    assert!((step.mean[2] / expected + 1.0).abs() < 1e-13);
}
