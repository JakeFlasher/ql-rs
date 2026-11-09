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
