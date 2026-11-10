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
