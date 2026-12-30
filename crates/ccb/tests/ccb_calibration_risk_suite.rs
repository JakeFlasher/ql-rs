use ccb::*;
use ql_time::Date;
use ql_vol::{AdEssviSlice, AdEssviSurface, AdSabrSmile, AdSviSmile};

fn fixture(conversion_price: f64) -> (ResolvedConvertibleBond, ConvertibleMarketSnapshot) {
    fixture_with_face(conversion_price, 100.0)
}

fn fixture_with_face(
    conversion_price: f64,
    face_per_unit: f64,
) -> (ResolvedConvertibleBond, ConvertibleMarketSnapshot) {
    let d = |y, m, d| Date::from_ymd(y, m, d).unwrap();
    let valuation = d(2024, 1, 3);
    let maturity = d(2025, 1, 2);
    let spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new(format!("wave2-{conversion_price}-{face_per_unit}")).unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit,
        issue_date: d(2024, 1, 2),
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date: maturity,
        coupons: vec![CouponPeriod {
            start_date: d(2024, 1, 2),
            end_date: maturity,
            payment_date: maturity,
            kind: CouponKind::Fixed { rate: 0.02 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        }],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: valuation,
            window_end: maturity,
            initial_ratio: face_per_unit / conversion_price,
            initial_price: conversion_price,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let contract = resolve_contract(
        spec.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        valuation,
        None,
    )
    .unwrap();
    let market = ConvertibleMarketSnapshot::try_new(
        valuation,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation,
            times: vec![0.5, 1.0, 2.0],
            discounts: vec![(-0.015_f64).exp(), (-0.03_f64).exp(), (-0.06_f64).exp()],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        Some(CreditCurveSnapshot {
            reference_date: valuation,
            pillar_times: vec![0.5, 1.0, 2.0],
            hazard_rates: vec![0.025; 3],
            recovery_rate: 0.4,
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        Some(EquityVolSnapshot {
            valuation_date: valuation,
            spot: 10.0,
            flat_volatility: 0.30,
            min_time: 0.0,
            max_time: 10.0,
        }),
        10.0,
        vec![],
        None,
        None,
    )
    .unwrap();
    (contract, market)
}

fn model() -> CbModel {
    CbModel::TfLattice(TfLatticeConfig {
        steps_per_year: 60,
        max_steps: 100,
        include_convergence: false,
        ..Default::default()
    })
}

fn request(model: CbModel, greeks: bool) -> CbPricingRequest {
    CbPricingRequest {
        model,
        risk: RiskRequest {
            include_greeks: greeks,
            vol_bump: 1e-4,
            ..Default::default()
        },
        diagnostics: DiagnosticsRequest {
            include_convergence: false,
            include_probabilities: false,
            include_lattice_summary: false,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn quote(target: f64, convention: QuoteConvention) -> CalibrationQuote {
    CalibrationQuote {
        target,
        convention,
        bid: None,
        ask: None,
        weight: 1.0,
        stale: false,
        limit_hit: false,
    }
}

fn value(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: CbModel,
    convention: QuoteConvention,
) -> f64 {
    let p = try_price_cb(c, m, &request(model, false))
        .unwrap()
        .model_price;
    model_quote_value_with_market(c, m, p, convention).unwrap()
}

fn shifted(m: &ConvertibleMarketSnapshot, oas: f64, vol: f64) -> ConvertibleMarketSnapshot {
    apply_oas_shift(m, oas, OasShiftMode::CreditOnly)
        .with_parallel_vol_shift(vol)
        .unwrap()
}

#[test]
fn joint_lm_is_identifiable_order_invariant_and_honestly_repriced() {
    let (c, m) = fixture(10.0);
    for model in [
        model(),
        CbModel::AfvPde(AfvPdeConfig {
            spot_nodes: 61,
            time_steps: 60,
            ..Default::default()
        }),
    ] {
        let target = shifted(&m, 0.012, 0.02);
        let objective = CbCalibrationObjective {
            oas_shift_mode: OasShiftMode::CreditOnly,
            ..Default::default()
        };
        let quotes = [
            quote(0.012, QuoteConvention::Oas),
            quote(
                value(&c, &target, model, QuoteConvention::CleanPrice),
                QuoteConvention::CleanPrice,
            ),
            quote(
                value(&c, &target, model, QuoteConvention::Yield),
                QuoteConvention::Yield,
            ),
        ];
        let calibrate = |qs: &[CalibrationQuote]| match model {
            CbModel::AfvPde(config) => CbCalibrator::calibrate_joint_oas_and_volatility_afv_ift(
                &c, &m, config, qs, &objective,
            ),
            _ => CbCalibrator::calibrate_joint_oas_and_volatility_lm(&c, &m, model, qs, &objective),
        };
        let fit = calibrate(&quotes).unwrap();
        let reversed = calibrate(&quotes.iter().copied().rev().collect::<Vec<_>>()).unwrap();
        assert!(fit.converged, "{fit:?}");
        assert_eq!(fit.diagnostics.jacobian_rank, 2);
        assert!((fit.oas - 0.012).abs() < 1e-7);
        assert!((fit.volatility - 0.32).abs() < 1e-7);
        assert_eq!(fit.oas, reversed.oas);
        assert_eq!(fit.volatility, reversed.volatility);
        assert_eq!(
            fit.residuals,
            reversed.residuals.iter().rev().copied().collect::<Vec<_>>()
        );
        let returned = shifted(&m, fit.oas, fit.volatility - 0.30);
        for (i, q) in quotes.iter().enumerate() {
            let actual = if q.convention == QuoteConvention::Oas {
                fit.oas
            } else {
                value(&c, &returned, model, q.convention)
            };
            assert!((actual - q.target - fit.residuals[i]).abs() < 1e-10);
        }
        let error = calibrate(&quotes[1..]).unwrap_err();
        assert!(matches!(error, CbPricingError::InvalidRequest(_)));
        assert!(error.to_string().contains("data_jacobian_rank=1"));
    }
}

#[test]
fn panel_identification_permutation_and_native_quote_ift() {
    let (a, ma) = fixture(9.0);
    let (b, mut mb) = fixture(13.0);
    mb.equity_surface.as_mut().unwrap().flat_volatility = 0.25;
    let config = CbPanelCalibrationConfig {
        model: model(),
        tolerance: 1e-10,
        // Initialize the local fit on the intended nonmonotone credit/vol branch.
        prior_oas_shift: 0.01,
        prior_vol_shift: 0.05,
        ..Default::default()
    };
    let rows = [
        CbPanelObservationRow {
            contract: &a,
            market: &ma,
            quote: quote(
                value(
                    &a,
                    &shifted(&ma, 0.012, 0.04),
                    model(),
                    QuoteConvention::CleanPrice,
                ),
                QuoteConvention::CleanPrice,
            ),
            quote_scale: 0.3,
        },
        CbPanelObservationRow {
            contract: &b,
            market: &mb,
            quote: quote(
                value(
                    &b,
                    &shifted(&mb, 0.012, 0.04),
                    model(),
                    QuoteConvention::DirtyPrice,
                ),
                QuoteConvention::DirtyPrice,
            ),
            quote_scale: 1.7,
        },
        // With jump-to-default stock drift, two American CB quotes can have
        // multiple exact parameter roots. A native OAS anchor identifies the
        // intended credit branch without changing any calibration tolerance.
        CbPanelObservationRow {
            contract: &a,
            market: &ma,
            quote: quote(0.012, QuoteConvention::Oas),
            quote_scale: 0.01,
        },
    ];
    let fit = calibrate_cb_panel_joint(&rows, &config).unwrap();
    let reversed = calibrate_cb_panel_joint(&[rows[2], rows[1], rows[0]], &config).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert_eq!(fit.data_jacobian_rank, 2);
    assert!((fit.oas_shift - 0.012).abs() < 1e-8, "{fit:?}");
    assert!((fit.volatility_shift - 0.04).abs() < 1e-8);
    assert_eq!(fit.oas_shift, reversed.oas_shift);
    assert_eq!(fit.volatility_shift, reversed.volatility_shift);
    assert_eq!(
        fit.standardized_residuals[0],
        reversed.standardized_residuals[2]
    );
    assert_eq!(
        fit.quote_sensitivities_doas_dy[0],
        reversed.quote_sensitivities_doas_dy[2]
    );
    for (i, row) in rows.iter().enumerate() {
        let actual = if row.quote.convention == QuoteConvention::Oas {
            fit.oas_shift
        } else {
            value(
                row.contract,
                &shifted(row.market, fit.oas_shift, fit.volatility_shift),
                model(),
                row.quote.convention,
            )
        };
        assert!((fit.repriced_quotes[i] - actual).abs() < 1e-10);
        assert!(
            ((actual - row.quote.target) / row.quote_scale - fit.standardized_residuals[i]).abs()
                < 1e-10
        );
        let mut up = rows;
        let mut down = rows;
        let bump = 1e-4;
        up[i].quote.target += bump;
        down[i].quote.target -= bump;
        let high = calibrate_cb_panel_joint(&up, &config).unwrap();
        let low = calibrate_cb_panel_joint(&down, &config).unwrap();
        assert!(
            high.converged && low.converged,
            "high: {high:?}; low: {low:?}"
        );
        for (fd, ift) in [
            (
                (high.oas_shift - low.oas_shift) / (2.0 * bump),
                fit.quote_sensitivities_doas_dy[i],
            ),
            (
                (high.volatility_shift - low.volatility_shift) / (2.0 * bump),
                fit.quote_sensitivities_dvol_dy[i],
            ),
        ] {
            assert!((fd - ift).abs() < 2e-5 * fd.abs().max(1.0), "{fd} vs {ift}");
        }
    }
}

#[test]
fn redundant_panel_requires_prior_and_reports_data_rank_not_regularized_rank() {
    let (c, m) = fixture(10.0);
    let clean = value(&c, &m, model(), QuoteConvention::CleanPrice);
    let dirty = value(&c, &m, model(), QuoteConvention::DirtyPrice);
    let rows = [
        CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote: quote(clean, QuoteConvention::CleanPrice),
            quote_scale: 1.0,
        },
        CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote: quote(dirty, QuoteConvention::DirtyPrice),
            quote_scale: 2.0,
        },
    ];
    let config = CbPanelCalibrationConfig {
        model: model(),
        ..Default::default()
    };
    let mut yield_rows = rows;
    yield_rows[1].quote = quote(
        value(&c, &m, model(), QuoteConvention::Yield),
        QuoteConvention::Yield,
    );
    yield_rows[1].quote_scale = 0.01;
    assert!(
        calibrate_cb_panel_joint(&yield_rows, &config)
            .unwrap_err()
            .to_string()
            .contains("data_jacobian_rank=1")
    );
    let error = calibrate_cb_panel_joint(&rows, &config).unwrap_err();
    assert!(matches!(error, CbPricingError::InvalidRequest(_)));
    assert!(error.to_string().contains("data_jacobian_rank=1"));
    let config = CbPanelCalibrationConfig {
        prior_weight: 1.0,
        ..config
    };
    let fit = calibrate_cb_panel_joint(&rows, &config).unwrap();
    assert!(fit.converged);
    assert_eq!(fit.data_jacobian_rank, 1);
    assert!(fit.condition_number > 1e10);
    assert_eq!(fit.standardized_residuals, vec![0.0, 0.0]);
    let reverse = calibrate_cb_panel_joint(&[rows[1], rows[0]], &config).unwrap();
    assert_eq!(fit.oas_shift, reverse.oas_shift);
    assert_eq!(fit.volatility_shift, reverse.volatility_shift);
}

#[test]
fn panel_residual_curvature_and_active_bound_quote_risk() {
    let (a, ma) = fixture(9.0);
    let (b, mb) = fixture(13.0);
    let config = CbPanelCalibrationConfig {
        model: model(),
        prior_weight: 100.0,
        tolerance: 1e-8,
        ..Default::default()
    };
    let rows = [
        CbPanelObservationRow {
            contract: &a,
            market: &ma,
            quote: quote(
                value(
                    &a,
                    &shifted(&ma, 0.012, 0.04),
                    model(),
                    QuoteConvention::DirtyPrice,
                ),
                QuoteConvention::DirtyPrice,
            ),
            quote_scale: 1.0,
        },
        CbPanelObservationRow {
            contract: &b,
            market: &mb,
            quote: quote(
                value(
                    &b,
                    &shifted(&mb, 0.012, 0.04),
                    model(),
                    QuoteConvention::DirtyPrice,
                ),
                QuoteConvention::DirtyPrice,
            ),
            quote_scale: 1.0,
        },
    ];
    let fit = calibrate_cb_panel_joint(&rows, &config).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert!(fit.standardized_residuals.iter().any(|r| r.abs() > 1e-3));
    let gn =
        calibrate_cb_panel_joint_with_hessian(&rows, &config, CbCalibrationHessian::GaussNewton)
            .unwrap();
    assert_eq!(gn.oas_shift, fit.oas_shift);
    for i in 0..2 {
        let mut up = rows;
        let mut down = rows;
        up[i].quote.target += 1e-3;
        down[i].quote.target -= 1e-3;
        let high = calibrate_cb_panel_joint(&up, &config).unwrap();
        let low = calibrate_cb_panel_joint(&down, &config).unwrap();
        for (fd, ift) in [
            (
                (high.oas_shift - low.oas_shift) / 2e-3,
                fit.quote_sensitivities_doas_dy[i],
            ),
            (
                (high.volatility_shift - low.volatility_shift) / 2e-3,
                fit.quote_sensitivities_dvol_dy[i],
            ),
        ] {
            assert!((fd - ift).abs() < 2e-4, "{fd} vs {ift}");
        }
    }
    let mut zero = ma.clone();
    zero.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0);
    let bound_rows = [CbPanelObservationRow {
        contract: &a,
        market: &zero,
        quote: quote(-0.02, QuoteConvention::Oas),
        quote_scale: 0.001,
    }];
    let bound = calibrate_cb_panel_joint(&bound_rows, &config).unwrap();
    assert!(bound.converged);
    assert_eq!(bound.oas_shift, 0.0);
    assert_eq!(bound.quote_sensitivities_doas_dy, vec![0.0]);
    let vol_bound = calibrate_cb_panel_joint(
        &bound_rows,
        &CbPanelCalibrationConfig {
            prior_vol_shift: -1.0,
            ..config
        },
    )
    .unwrap();
    assert_eq!(vol_bound.volatility_shift, -0.30);
    assert_eq!(vol_bound.quote_sensitivities_dvol_dy, vec![0.0]);
}

#[test]
fn active_flat_smile_has_flat_surface_vega_and_implied_level() {
    let (c, m) = fixture(10.0);
    let smile = m
        .clone()
        .with_volatility_smile(EquityVolSmileSource::Flat(0.30));
    for model in [
        CbModel::TfLattice(TfLatticeConfig {
            use_volatility_smile: true,
            steps_per_year: 60,
            max_steps: 100,
            include_convergence: false,
            ..Default::default()
        }),
        CbModel::AfvPde(AfvPdeConfig {
            use_volatility_smile: true,
            spot_nodes: 61,
            time_steps: 60,
            ..Default::default()
        }),
    ] {
        let flat = try_price_cb(&c, &m, &request(model, true)).unwrap();
        let active = try_price_cb(&c, &smile, &request(model, true)).unwrap();
        assert!(active.greeks.vega > 1.0);
        assert!((flat.greeks.vega - active.greeks.vega).abs() < 1e-9);
        let target = value(
            &c,
            &smile.with_parallel_vol_shift(0.025).unwrap(),
            model,
            QuoteConvention::CleanPrice,
        );
        let implied = CbCalibrator::implied_volatility(
            &c,
            &smile,
            model,
            &quote(target, QuoteConvention::CleanPrice),
            &Default::default(),
        )
        .unwrap();
        assert!((implied.parameter - 0.325).abs() < 1e-8);
    }
}

#[test]
fn smile_backbones_shift_and_time_queries_use_requested_tenor() {
    let (_, m) = fixture(10.0);
    let essvi = AdEssviSurface::try_new(vec![
        AdEssviSlice {
            forward: 10.0,
            expiry: 1.0,
            theta: 0.09,
            rho: -0.2,
            psi: 0.05,
        },
        AdEssviSlice {
            forward: 10.0,
            expiry: 2.0,
            theta: 0.32,
            rho: -0.2,
            psi: 0.08,
        },
    ])
    .unwrap();
    let sources = [
        EquityVolSmileSource::Flat(0.30),
        EquityVolSmileSource::Svi(AdSviSmile::new(10.0, 2.0, 0.16, 0.05, -0.2, 0.0, 0.4)),
        EquityVolSmileSource::Sabr(AdSabrSmile::new(10.0, 2.0, 0.7, 0.6, -0.2, 0.3)),
        EquityVolSmileSource::Essvi {
            surface: essvi,
            expiry: 1.0,
        },
    ];
    for source in sources {
        let before = source.implied_vol_at_strike(10.0).unwrap();
        let market = m.clone().with_volatility_smile(source.clone());
        let bumped = market.with_parallel_vol_shift(0.01).unwrap();
        bumped.validate().unwrap();
        let after = bumped
            .equity_smile
            .as_ref()
            .unwrap()
            .implied_vol_at_strike(10.0)
            .unwrap();
        assert!(after > before);
        if !matches!(source, EquityVolSmileSource::Sabr(_)) {
            assert!((after - before - 0.01).abs() < 1e-12);
        }
        if matches!(
            source,
            EquityVolSmileSource::Essvi { .. } | EquityVolSmileSource::Sabr(_)
        ) {
            let view = market
                .equity_vol_view(CurveExtrapolation::FlatForward)
                .unwrap();
            assert!(
                (view.implied_volatility(1.0, 10.0).unwrap()
                    - view.implied_volatility(2.0, 10.0).unwrap())
                .abs()
                    > 1e-4
            );
            assert_eq!(
                view.implied_volatility(2.0, 10.0).unwrap(),
                source.implied_vol_at(2.0, 10.0).unwrap()
            );
        }
    }
}

#[test]
fn clipped_hazard_volatility_and_recovery_use_realized_spans() {
    let (c, mut m) = fixture(12.0);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0);
    let req = request(model(), true);
    let price = try_price_cb(&c, &m, &req).unwrap();
    let credit = evaluate_bucketed_credit_cs01(&c, &m, &req).unwrap();
    assert!(credit.parallel_cs01.abs() > 1e-4);
    assert!((price.greeks.cs01_per_bp() / credit.parallel_cs01 - 1.0).abs() < 1e-4);
    // A single clipped node must shorten the entire parallel down shift.
    m.credit_curve.as_mut().unwrap().hazard_rates[2] = 0.02;
    let price = try_price_cb(&c, &m, &req).unwrap();
    let credit = evaluate_bucketed_credit_cs01(&c, &m, &req).unwrap();
    assert!((price.greeks.cs01_per_bp() / credit.parallel_cs01 - 1.0).abs() < 1e-4);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.001;
    let req = CbPricingRequest {
        risk: RiskRequest {
            vol_bump: 0.01,
            ..req.risk
        },
        ..req
    };
    let actual = try_price_cb(&c, &m, &req).unwrap().greeks.vega;
    let up = value(
        &c,
        &m.with_parallel_vol_shift(0.01).unwrap(),
        model(),
        QuoteConvention::DirtyPrice,
    );
    let down = value(
        &c,
        &m.with_parallel_vol_shift(-0.01).unwrap(),
        model(),
        QuoteConvention::DirtyPrice,
    );
    assert!((actual - (up - down) / 0.011).abs() < 1e-10);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.02);
    for recovery in [0.0, 1.0] {
        m.credit_recovery = Some(recovery);
        let risk = evaluate_bucketed_credit_cs01(&c, &m, &req).unwrap();
        let mut up = m.clone();
        let mut down = m.clone();
        up.credit_recovery = Some((recovery + req.risk.credit_bump).min(1.0));
        down.credit_recovery = Some((recovery - req.risk.credit_bump).max(0.0));
        let expected = (value(&c, &up, model(), QuoteConvention::DirtyPrice)
            - value(&c, &down, model(), QuoteConvention::DirtyPrice))
            / (up.credit_recovery.unwrap() - down.credit_recovery.unwrap());
        assert!((risk.recovery_upsilon - expected).abs() < 1e-9);
    }
}

fn deterministic_engines() -> [CbModel; 6] {
    [
        model(),
        CbModel::WillowTree(WillowTreeConfig {
            steps_per_year: 15,
            spatial_nodes: 9,
            ..Default::default()
        }),
        CbModel::AfvPde(AfvPdeConfig {
            spot_nodes: 41,
            time_steps: 30,
            smoothing_width: 0.,
            ..Default::default()
        }),
        CbModel::Ctmc(CtmcConfig {
            state_count: 41,
            time_steps: 30,
            ..Default::default()
        }),
        CbModel::TwoFactor(TwoFactorCbConfig {
            spot_nodes: 41,
            time_steps: 30,
            rate_volatility: 0.,
            ..Default::default()
        }),
        CbModel::Lsmc(LsmcConfig {
            num_paths: 32,
            ..Default::default()
        }),
    ]
}

#[test]
fn maturity_coupon_cannot_change_a_cash_conversion_tie() {
    // At parity a one-ulp error from (redemption + coupon) - coupon used
    // to reclassify the entire principal as equity.
    let (c, mut m) = fixture_with_face(10., 1000.);
    let mut spec = c.spec.spec;
    spec.coupons[0].kind = CouponKind::Fixed { rate: 0.025 };
    spec.conversion.window_start = spec.maturity_date;
    let c = resolve_contract(
        spec.validate().unwrap(),
        &c.calendar,
        c.valuation_date,
        None,
    )
    .unwrap();
    m.discount_curve.discounts.fill(1.);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.;
    let coupon = c.coupons[0].amount.unwrap();
    let mut req = request(model(), false);
    req.diagnostics.include_probabilities = true;
    for hazard in [0., 0.25] {
        m.credit_curve.as_mut().unwrap().hazard_rates.fill(hazard);
        for engine in deterministic_engines() {
            req.model = engine;
            let report = try_price_cb(&c, &m, &req).unwrap();
            if matches!(engine, CbModel::TfLattice(_) | CbModel::WillowTree(_)) || hazard == 0. {
                let expected = 400. + (600. + coupon) * (-hazard).exp();
                assert!(
                    (report.model_price - expected).abs() < 1e-8,
                    "{engine:?} {} vs {expected}",
                    report.model_price
                );
            }
            assert!(
                (report.bond_floor - report.model_price).abs() < 1e-8,
                "{engine:?} floor {}",
                report.bond_floor
            );
            assert_eq!(
                report.diagnostics.probabilities.conversion, 0.,
                "{engine:?}"
            );
        }
    }
}

#[test]
fn ad_lattice_and_coupon_preserve_face_units() {
    let (contract, m) = fixture(10.);
    let quote = |face| {
        let mut spec = contract.spec.spec.clone();
        spec.face_per_unit = face;
        spec.conversion.initial_ratio = face / 10.;
        let c = resolve_contract(
            spec.validate().unwrap(),
            &contract.calendar,
            contract.valuation_date,
            None,
        )
        .unwrap();
        let expected = 0.02 * 366. / 365.;
        assert!((c.coupons[0].amount.unwrap() / face - expected).abs() < 1e-15);
        lattice_ad_cb_greeks(&c, &m, 24, 0.01).unwrap()
    };
    let base = quote(100.);
    for face in [1e-20, 1e-200, 1e200] {
        let scaled = quote(face);
        for (x, y) in [
            (scaled.total_price, base.total_price),
            (scaled.bond_floor, base.bond_floor),
            (scaled.delta, base.delta),
            (scaled.gamma, base.gamma),
            (scaled.vega, base.vega),
            (scaled.rho, base.rho),
            (scaled.omicron_credit, base.omicron_credit),
        ] {
            assert!((x - y).abs() < 1e-9 * (1. + y.abs()), "{face:e} {x} vs {y}");
        }
    }
}

#[test]
fn quoted_share_units_leave_parity_payoff_and_risk_unchanged() {
    let (base, mut m) = fixture(10.);
    let req = request(model(), false);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.;
    m.discount_curve.discounts.fill(1.);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.);
    for unit in [1., 1e-8, 1e-10, 1e-14] {
        let mut spec = base.spec.spec.clone();
        spec.coupons.clear();
        spec.conversion.window_start = spec.maturity_date;
        spec.conversion.initial_price *= unit;
        spec.conversion.initial_ratio /= unit;
        let bond = resolve_contract(
            spec.validate().unwrap(),
            &base.calendar,
            base.valuation_date,
            None,
        )
        .unwrap();
        m.spot = 12. * unit;
        m.equity_surface.as_mut().unwrap().spot = m.spot;
        for engine in deterministic_engines() {
            let report = try_price_cb(
                &bond,
                &m,
                &CbPricingRequest {
                    model: engine,
                    ..req
                },
            )
            .unwrap();
            assert!(
                (report.model_price - 120.).abs() < 1e-10,
                "unit {unit:e} {engine:?} {}",
                report.model_price
            );
        }
        let lattice = lattice_ad_cb_greeks(&bond, &m, 24, 1e-5).unwrap();
        let smooth = smooth_ad_cb_greeks(&bond, &m, 1e-5).unwrap();
        for (price, delta, chi) in [
            (
                lattice.total_price,
                lattice.delta,
                lattice.chi_conversion_price,
            ),
            (
                smooth.approx_price,
                smooth.delta,
                smooth.chi_conversion_price,
            ),
        ] {
            assert!((price - 120.).abs() < 1e-10);
            assert!((delta * unit - 10.).abs() < 1e-10);
            assert!((chi * unit + 12.).abs() < 1e-10);
        }
        // Symmetric relative conversion-price bumps give this exact secant.
        let risk = compute_extended_cb_greeks(&bond, &m, &req).unwrap();
        assert!((risk.base.delta * unit - 10.).abs() < 1e-10);
        let expected = -12. / (1. - req.risk.spot_bump.powi(2));
        assert!(
            (risk.chi_conversion_price * unit - expected).abs() < 1e-9,
            "unit {unit:e} {}",
            risk.chi_conversion_price * unit
        );
    }
}

fn spot_samples(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    quotes: &[(f64, f64)],
    unit: f64,
) -> CbSurrogateDataset {
    let records = quotes
        .iter()
        .map(|&(spot, price)| {
            let mut query = m.clone();
            query.spot = spot;
            query.equity_surface.as_mut().unwrap().spot = spot;
            extract_cb_feature_record(c, &query, price * unit, 90. * unit, (price - 90.) * unit)
        })
        .collect::<Vec<_>>();
    let a = &records[0];
    CbSurrogateDataset {
        event_state_key: a.event_state_key.clone(),
        event_state_version: a.event_state_version.clone(),
        spot_bounds: (a.spot, records.last().unwrap().spot),
        vol_bounds: (a.flat_volatility, a.flat_volatility),
        rate_bounds: (a.zero_rate_1y, a.zero_rate_1y),
        credit_bounds: (a.hazard_rate_1y, a.hazard_rate_1y),
        records,
    }
}

#[test]
fn surrogate_empirical_error_scales_with_the_quoted_cash_unit() {
    let (c, m) = fixture(10.);
    for unit in [1., 1e-200, 1e200] {
        let data = spot_samples(&c, &m, &[(9., 100.), (10., 102.), (11., 100.)], unit);
        let fit = train_cb_chebyshev_surrogate(&data, &data.records[..1], 1, 1e-12, unit, model())
            .unwrap();
        // The best affine fit is the constant mean, 100 + 2/3.
        let expected = (8_f64 / 9.).sqrt();
        assert!((fit.in_sample_rmse / unit - expected).abs() < 1e-10);
        assert!((fit.certified_error_envelope / unit - expected).abs() < 1e-10);
    }
}

#[test]
fn chebyshev_training_and_pricing_share_the_same_exact_box() {
    let (c, m) = fixture(10.);
    let req = request(model(), false);
    for width in [1, 9] {
        let shifted = |offset| {
            let mut query = m.clone();
            query.spot = f64::from_bits(m.spot.to_bits() + offset);
            query.equity_surface.as_mut().unwrap().spot = query.spot;
            query
        };
        // A two-point affine price reveals a rounded midpoint or a discarded axis.
        let data = spot_samples(&c, &m, &[(m.spot, 100.), (shifted(width).spot, 101.)], 1.);
        let fit =
            train_cb_chebyshev_surrogate(&data, &data.records, 1, 1e-12, 1., model()).unwrap();
        let price = |query| price_cb_with_certified_surrogate(&fit, &c, query, &req).unwrap();
        let fast = price(&m);
        assert!(!fast.fallback_triggered);
        assert!((fast.model_price - 100.).abs() < 1e-9);
        let span = data.spot_bounds.1 - data.spot_bounds.0;
        assert!((fast.delta * span - 1.).abs() < 1e-9);
        assert!(price(&shifted(width + 1)).fallback_triggered);
    }
}

#[test]
fn surrogate_revalidates_empirical_prices_and_typed_requests() {
    let (c, m) = fixture(10.);
    let req = request(model(), false);
    let scenarios = [0.9, 1., 1.1].map(|spot_multiplier| CbScenarioPerturbation {
        spot_multiplier,
        vol_shift: 0.,
        rate_shift: 0.,
        credit_spread_shift: 0.,
    });
    let data =
        generate_cb_surrogate_dataset(&c, &m, &scenarios, model(), &req.diagnostics).unwrap();
    let train = |records: &[CbFeatureRecord]| {
        train_cb_chebyshev_surrogate(&data, records, 1, 1e-8, 100., model())
    };
    let fitted = train(&data.records).unwrap();
    let evaluate = |s: &CbChebyshevSurrogate, r: &CbPricingRequest| {
        price_cb_with_certified_surrogate(s, &c, &m, r)
    };
    assert!(!evaluate(&fitted, &req).unwrap().fallback_triggered);
    for mut bad in [
        req,
        CbPricingRequest {
            clean_price: Some(f64::NAN),
            ..req
        },
    ] {
        if bad.clean_price.is_none() {
            bad.risk.spot_bump = 0.;
        }
        assert!(matches!(
            try_price_cb(&c, &m, &bad),
            Err(CbPricingError::InvalidRequest(_))
        ));
        assert!(matches!(
            evaluate(&fitted, &bad),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
    for i in 0..5 {
        let mut sample = data.records[0].clone();
        match i {
            0 => sample.trusted_model_price = f64::NAN,
            1 => sample.trusted_bond_floor = f64::NAN,
            2 => sample.spot = f64::NAN,
            3 => sample.spot = data.records[1].spot,
            _ => sample.trusted_equity_value = f64::NAN,
        }
        assert!(
            matches!(train(&[sample]), Err(CbPricingError::InvalidRequest(_))),
            "bad sample {i}"
        );
    }
    let mut broken = fitted.clone();
    broken.multi_indices.clear();
    broken.price_coefficients.clear();
    broken.bond_floor_coefficients.clear();
    assert!(matches!(
        evaluate(&broken, &req),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let mut stale = fitted.clone();
    stale.held_out_max_abs_error = 1e7;
    let rejected = evaluate(&stale, &req).unwrap();
    assert!(rejected.fallback_triggered);
    assert_eq!(
        rejected.model_price,
        try_price_cb(&c, &m, &req).unwrap().model_price
    );
    for bounds in [(1., 1_000.), (10., 10.)] {
        let mut invalid = data.clone();
        invalid.spot_bounds = bounds;
        assert!(matches!(
            train_cb_chebyshev_surrogate(&invalid, &data.records, 1, 1e-8, 100., model()),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
    let mut invalid = fitted.clone();
    invalid.multi_indices[0] = invalid.multi_indices[1];
    assert!(matches!(
        evaluate(&invalid, &req),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn surrogate_hazard_units_and_full_state_identity_match_fallback() {
    let (c, m) = fixture(13.0);
    let scenarios =
        [-0.001, -0.0005, 0.0, 0.0005, 0.001].map(|credit_spread_shift| CbScenarioPerturbation {
            spot_multiplier: 1.0,
            vol_shift: 0.0,
            rate_shift: 0.0,
            credit_spread_shift,
        });
    let req = request(model(), true);
    let data =
        generate_cb_surrogate_dataset(&c, &m, &scenarios, model(), &req.diagnostics).unwrap();
    assert!(train_cb_chebyshev_surrogate(&data, &[], 2, 1e-10, 0.1, model()).is_err());
    let held_out_scenarios =
        [-0.00075, 0.00075].map(|credit_spread_shift| CbScenarioPerturbation {
            spot_multiplier: 1.0,
            vol_shift: 0.0,
            rate_shift: 0.0,
            credit_spread_shift,
        });
    let held_out =
        generate_cb_surrogate_dataset(&c, &m, &held_out_scenarios, model(), &req.diagnostics)
            .unwrap();
    let surrogate =
        train_cb_chebyshev_surrogate(&data, &held_out.records, 2, 1e-10, 0.1, model()).unwrap();
    let inside = shifted(&m, 0.001 - 1e-8, 0.0);
    let outside = shifted(&m, 0.001 + 1e-8, 0.0);
    let fast = price_cb_with_certified_surrogate(&surrogate, &c, &inside, &req).unwrap();
    let fallback = price_cb_with_certified_surrogate(&surrogate, &c, &outside, &req).unwrap();
    assert!(!fast.fallback_triggered && fallback.fallback_triggered);
    assert!(fallback.cs01.abs() > 1.0);
    assert!(
        (fast.cs01 / fallback.cs01 - 1.0).abs() < 1e-3,
        "{} vs {}",
        fast.cs01,
        fallback.cs01
    );
    for change in 0..12 {
        let mut changed = c.clone();
        match change {
            0 => changed.state.conversion_ratio *= 0.9,
            1 => changed.state.outstanding_principal *= 0.9,
            2 => changed.state.soft_call_active = true,
            3 => changed.state.conversion_price *= 1.1,
            4 => changed.state.in_call_waiver = true,
            5 => changed.state.trigger_counters.push(TriggerCounterState {
                rule: TriggerRule::default(),
                qualifying_days: 1,
                window_observations: 1,
                active: false,
                window_qualifying_mask: vec![3],
                audit: vec![],
            }),
            6 => changed.valuation_date = changed.valuation_date.add_days(1),
            7 => changed.spec.spec.transfer_restrictions.restricted = true,
            8 => {
                changed
                    .spec
                    .spec
                    .transfer_restrictions
                    .conversion_lockup_until = Some(changed.valuation_date.add_days(7))
            }
            9 => changed.spec.spec.conversion.window_start = changed.valuation_date.add_days(7),
            10 => changed.spec.spec.conversion.window_end = changed.valuation_date.add_days(30),
            _ => changed
                .spec
                .spec
                .conversion
                .suspension_windows
                .push(ConversionSuspension {
                    start_date: changed.valuation_date,
                    end_date: changed.valuation_date.add_days(7),
                }),
        }
        assert_eq!(changed.state.event_version, c.state.event_version);
        let mut matched_market = m.clone();
        matched_market.valuation_date = changed.valuation_date;
        matched_market.discount_curve.reference_date = changed.valuation_date;
        matched_market.credit_curve.as_mut().unwrap().reference_date = changed.valuation_date;
        matched_market
            .equity_surface
            .as_mut()
            .unwrap()
            .valuation_date = changed.valuation_date;
        let result =
            price_cb_with_certified_surrogate(&surrogate, &changed, &matched_market, &req).unwrap();
        assert!(result.fallback_triggered, "change {change}");
    }
    let mut legacy = surrogate.clone();
    legacy.event_state_key = None;
    assert!(
        price_cb_with_certified_surrogate(&legacy, &c, &m, &req)
            .unwrap()
            .fallback_triggered
    );
    let mut inconsistent = data.clone();
    inconsistent.records[0]
        .event_state_key
        .as_mut()
        .unwrap()
        .principal_bits = 50.0_f64.to_bits();
    assert!(train_cb_chebyshev_surrogate(&inconsistent, &[], 2, 1e-10, 0.1, model()).is_err());
}

#[test]
fn mutated_and_deserialized_market_inputs_are_revalidated() {
    let (c, m) = fixture(10.0);
    m.validate().unwrap();
    for change in 0..13 {
        let mut bad = m.clone();
        match change {
            0 => bad.discount_curve.times.swap(0, 1),
            1 => bad.discount_curve.discounts[0] = 0.0,
            2 => bad.discount_curve.discounts[0] = f64::NAN,
            3 => bad.credit_curve.as_mut().unwrap().hazard_rates[0] = -0.01,
            4 => bad.credit_curve.as_mut().unwrap().pillar_times.swap(0, 1),
            5 => bad.credit_recovery = Some(1.01),
            6 => bad.credit_recovery = Some(f64::NAN),
            7 => bad.equity_surface.as_mut().unwrap().flat_volatility = -0.1,
            8 => bad.equity_surface.as_mut().unwrap().flat_volatility = f64::INFINITY,
            9 => bad.equity_smile = Some(EquityVolSmileSource::Flat(-0.1)),
            10 => {
                bad.equity_surface.as_mut().unwrap().valuation_date = m.valuation_date.add_days(1)
            }
            11 => bad
                .credit_curve
                .as_mut()
                .unwrap()
                .hazard_rates
                .pop()
                .map(|_| ())
                .unwrap(),
            _ => bad.credit_curve.as_mut().unwrap().hazard_rates[0] = f64::INFINITY,
        }
        assert!(bad.validate().is_err(), "change {change}");
        for model in [
            model(),
            CbModel::AfvPde(AfvPdeConfig::default()),
            CbModel::Lsmc(LsmcConfig::default()),
            CbModel::TwoFactor(TwoFactorCbConfig::default()),
            CbModel::Heston(HestonCbConfig::default()),
        ] {
            for include_greeks in [false, true] {
                assert!(
                    matches!(
                        try_price_cb(&c, &bad, &request(model, include_greeks)),
                        Err(CbPricingError::Market(_))
                    ),
                    "change {change}: {model:?}"
                );
            }
        }
        assert!(matches!(
            evaluate_afv_ift_cb_risk(
                &c,
                &bad,
                &AfvPdeConfig::default(),
                None,
                &DiagnosticsRequest::default()
            ),
            Err(CbPricingError::Market(_))
        ));
    }
    let mut json = serde_json::to_value(&m).unwrap();
    json["credit_recovery"] = serde_json::json!(-0.1);
    let bad: ConvertibleMarketSnapshot = serde_json::from_value(json).unwrap();
    assert!(bad.validate().is_err());
    assert!(m.with_parallel_vol_shift(f64::NAN).is_err());
    // Pricing uses relative curve times even when a caller changes the snapshot date.
    let mut stale_dates = m.clone();
    stale_dates.discount_curve.reference_date = m.valuation_date.add_days(-1);
    stale_dates.credit_curve.as_mut().unwrap().reference_date = m.valuation_date.add_days(-1);
    assert!(stale_dates.validate().is_err());
    for model in [model(), CbModel::AfvPde(AfvPdeConfig::default())] {
        let req = request(model, false);
        assert_eq!(
            try_price_cb(&c, &stale_dates, &req).unwrap().model_price,
            try_price_cb(&c, &m, &req).unwrap().model_price
        );
    }
    // Increasing discount factors are valid under negative rates.
    let mut negative_rates = m;
    negative_rates.discount_curve.discounts = vec![1.01, 1.02, 1.04];
    negative_rates.validate().unwrap();
}

#[test]
fn panel_huber_quote_risk_and_invalid_input_guards() {
    let (a, ma) = fixture(9.0);
    let (b, mb) = fixture(13.0);
    let target_a = value(
        &a,
        &shifted(&ma, 0.01, 0.03),
        model(),
        QuoteConvention::DirtyPrice,
    );
    let target_b = value(
        &b,
        &shifted(&mb, 0.01, 0.03),
        model(),
        QuoteConvention::DirtyPrice,
    );
    let rows = [
        CbPanelObservationRow {
            contract: &a,
            market: &ma,
            quote: quote(target_a, QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        },
        CbPanelObservationRow {
            contract: &b,
            market: &mb,
            quote: quote(target_b, QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        },
        CbPanelObservationRow {
            contract: &a,
            market: &ma,
            quote: quote(target_a + 20.0, QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        },
    ];
    let config = CbPanelCalibrationConfig {
        model: model(),
        prior_weight: 20.0,
        huber_delta: Some(0.25),
        tolerance: 1e-7,
        ..Default::default()
    };
    let fit = calibrate_cb_panel_joint(&rows, &config).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert!(fit.standardized_residuals[2] < -config.huber_delta.unwrap());
    assert_eq!(fit.quote_sensitivities_doas_dy[2], 0.0);
    assert_eq!(fit.quote_sensitivities_dvol_dy[2], 0.0);
    let mut up = rows;
    let mut down = rows;
    up[2].quote.target += 0.1;
    down[2].quote.target -= 0.1;
    let high = calibrate_cb_panel_joint(&up, &config).unwrap();
    let low = calibrate_cb_panel_joint(&down, &config).unwrap();
    assert!((high.oas_shift - low.oas_shift).abs() < 1e-7);
    assert!((high.volatility_shift - low.volatility_shift).abs() < 1e-7);
    let reverse = calibrate_cb_panel_joint(&[rows[2], rows[1], rows[0]], &config).unwrap();
    assert_eq!(fit.oas_shift, reverse.oas_shift);
    assert_eq!(fit.volatility_shift, reverse.volatility_shift);
    for change in 0..8 {
        let mut invalid = config;
        match change {
            0 => invalid.prior_weight = -1.0,
            1 => invalid.prior_weight = f64::INFINITY,
            2 => invalid.prior_oas_shift = f64::NAN,
            3 => invalid.prior_vol_shift = f64::INFINITY,
            4 => invalid.huber_delta = Some(0.0),
            5 => invalid.huber_delta = Some(f64::NAN),
            6 => invalid.max_iterations = 0,
            _ => invalid.tolerance = -1.0,
        }
        assert!(calibrate_cb_panel_joint(&rows, &invalid).is_err());
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut invalid = rows;
        invalid[0].quote_scale = bad;
        assert!(calibrate_cb_panel_joint(&invalid, &config).is_err());
    }
    assert!(calibrate_cb_panel_joint(&[], &config).is_err());
}

#[test]
fn panel_condition_number_is_the_weighted_singular_value_ratio() {
    let (c, m) = fixture(10.0);
    let rows = [
        CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote: CalibrationQuote {
                weight: 4.0,
                ..quote(0.0, QuoteConvention::Oas)
            },
            quote_scale: 2.0,
        },
        CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote: CalibrationQuote {
                weight: 9.0,
                ..quote(0.0, QuoteConvention::Oas)
            },
            quote_scale: 3.0,
        },
    ];
    let fit = calibrate_cb_panel_joint(
        &rows,
        &CbPanelCalibrationConfig {
            model: model(),
            prior_weight: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    // sqrt(W) J = [[1, 0], [1, 0]], sigma = [sqrt(2), 0].
    assert_eq!(fit.data_jacobian_rank, 1);
    assert_eq!(fit.condition_number, f64::INFINITY);
}

#[test]
fn afv_smile_joint_price_and_bond_floor_calibration_uses_active_level() {
    let (c, m) = fixture(11.0);
    let m = m.with_volatility_smile(EquityVolSmileSource::Flat(0.30));
    let afv_config = AfvPdeConfig {
        use_volatility_smile: true,
        spot_nodes: 61,
        time_steps: 60,
        ..Default::default()
    };
    let target = price_afv_pde(
        &c,
        &shifted(&m, 0.012, 0.025),
        &afv_config,
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    let fit = calibrate_afv_joint_vol_hazard_with_ift(
        &c,
        &m,
        target.total_price,
        target.bond_floor,
        &AfvIftJointCalibrationConfig {
            afv_config,
            tolerance: 1e-7,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit.converged, "{fit:?}");
    assert!((fit.hazard_spread_shift - 0.012).abs() < 1e-7);
    assert!((fit.implied_volatility - 0.325).abs() < 1e-7);
    assert!(fit.ift_report.vega > 0.0);
    let base = price_afv_pde(
        &c,
        &m,
        &afv_config,
        &DiagnosticsRequest {
            include_convergence: false,
            ..Default::default()
        },
    )
    .unwrap();
    let already_fitted = calibrate_afv_joint_vol_hazard_with_ift(
        &c,
        &m,
        base.total_price,
        base.bond_floor,
        &AfvIftJointCalibrationConfig {
            afv_config,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(already_fitted.converged);
    assert_eq!(already_fitted.pde_solves, 1);
    let repriced = price_afv_pde(
        &c,
        &fit.calibrated_market,
        &afv_config,
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    assert!((repriced.total_price - target.total_price - fit.price_residual).abs() < 1e-10);
}

#[test]
fn huber_quote_sensitivity_near_the_kink_uses_the_fitted_curvature_regime() {
    let (c, m) = fixture(1000.0);
    let config = CbPanelCalibrationConfig {
        model: model(),
        prior_weight: 1.0,
        huber_delta: Some(1.0),
        tolerance: 1e-12,
        max_iterations: 120,
        ..Default::default()
    };
    for (target, expected) in [(1.99998, 0.5), (2.00002, 0.0)] {
        let rows = [CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote: quote(target, QuoteConvention::Oas),
            quote_scale: 1.0,
        }];
        let fit = calibrate_cb_panel_joint(&rows, &config).unwrap();
        assert!(fit.converged, "{fit:?}");
        assert!((fit.oas_shift - (0.5 * target).min(1.0)).abs() < 1e-7);
        assert!(
            (fit.quote_sensitivities_doas_dy[0] - expected).abs() < 1e-6,
            "{fit:?}"
        );
    }
}

#[test]
fn absent_credit_and_explicit_zero_credit_have_identical_cash_bond_cs01() {
    let (mut c, mut m) = fixture(1e9);
    c.coupons.clear();
    c.event_book
        .events
        .retain(|e| !matches!(e.kind, EventKind::Coupon));
    c.spec.spec.default_terms.recovery_rate = 0.0;
    m.discount_curve.discounts.fill(1.0);
    m.credit_recovery = Some(0.0);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0);
    let req = request(model(), true);
    let explicit = try_price_cb(&c, &m, &req).unwrap();
    m.credit_curve = None;
    let absent = try_price_cb(&c, &m, &req).unwrap();
    assert!((explicit.model_price - 100.0).abs() < 1e-9);
    assert!((absent.greeks.cs01 - explicit.greeks.cs01).abs() < 1e-9);
    assert!((absent.greeks.cs01_per_bp() - explicit.greeks.cs01_per_bp()).abs() < 1e-9);
    let expected = 100.0 * (-req.risk.credit_bump).exp_m1() / req.risk.credit_bump;
    assert!((absent.greeks.cs01 - expected).abs() < 1e-7);
    assert!((absent.greeks.cs01_per_bp() - 1e-4 * absent.greeks.cs01).abs() < 1e-14);
}

#[test]
fn non_100_face_quotes_normalize_cash_prices_before_analytics() {
    let (contract_100, market_100) = fixture_with_face(10.0, 100.0);
    let (contract_1000, market_1000) = fixture_with_face(10.0, 1_000.0);
    let request = CbPricingRequest {
        model: model(),
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        clean_price: Some(100.0),
        ..Default::default()
    };
    let report_100 = try_price_cb(&contract_100, &market_100, &request).unwrap();
    let report_1000 = try_price_cb(&contract_1000, &market_1000, &request).unwrap();
    assert!((report_1000.model_price / report_100.model_price - 10.0).abs() < 1e-8);
    assert!((report_1000.parity - report_100.parity).abs() < 1e-12);
    assert!((report_1000.premium - report_100.premium).abs() < 1e-8);
    assert!(
        (report_1000.parity_report.as_ref().unwrap().premium
            - report_100.parity_report.as_ref().unwrap().premium)
            .abs()
            < 1e-12
    );

    let accrued_100 = accrued_interest_per_100(&contract_100);
    let accrued_1000 = accrued_interest_per_100(&contract_1000);
    assert!((accrued_1000 - accrued_100).abs() < 1e-12);
    let tile_100 = build_cb_workstation_tile_summary(
        &contract_100,
        &market_100,
        &CbEngineKind::TfLattice(TfLatticeConfig {
            steps_per_year: 24,
            max_steps: 64,
            include_convergence: false,
            ..Default::default()
        }),
        None,
    )
    .unwrap();
    let tile_1000 = build_cb_workstation_tile_summary(
        &contract_1000,
        &market_1000,
        &CbEngineKind::TfLattice(TfLatticeConfig {
            steps_per_year: 24,
            max_steps: 64,
            include_convergence: false,
            ..Default::default()
        }),
        None,
    )
    .unwrap();
    assert!((tile_1000.dirty_price - tile_100.dirty_price).abs() < 1e-8);
    assert!((tile_1000.clean_price - tile_100.clean_price).abs() < 1e-8);
    assert!((tile_1000.bond_floor - tile_100.bond_floor).abs() < 1e-8);
    let clean_dirty_100 = clean_dirty_report(&contract_100, tile_100.clean_price);
    let clean_dirty_1000 = clean_dirty_report(&contract_1000, tile_1000.clean_price);
    assert!((clean_dirty_100.dirty_price - tile_100.dirty_price).abs() < 1e-8);
    assert!((clean_dirty_1000.dirty_price - tile_1000.dirty_price).abs() < 1e-8);
    assert!((clean_dirty_1000.dirty_price - clean_dirty_100.dirty_price).abs() < 1e-8);
    let clean_cash_100 = report_100.model_price - accrued_100;
    let clean_cash_1000 = report_1000.model_price - accrued_1000 * 10.0;
    assert!((clean_cash_1000 / clean_cash_100 - 10.0).abs() < 1e-8);
}

#[test]
fn capital_structure_cds_jacobian_neutralizes_one_bp_hazard_and_spread_shock() {
    let (contract, market) = fixture(12.0);
    let request = request(model(), true);
    let spec = CapitalStructureArbSpec {
        cb_notional_units: 1.0,
        cds_running_spread_bps: 150.0,
        cds_risky_pv01: 4.0,
        cds_recovery_rate: 0.4,
        equity_credit_elasticity: 0.3,
        funding_rate_annual: 0.02,
        mode: CapitalStructureHedgeMode::DeltaAndCs01Neutral,
    };
    let report =
        evaluate_capital_structure_arbitrage_hedge(&contract, &market, &request, &spec).unwrap();
    let dh = 1e-4 / (1.0 - spec.cds_recovery_rate);
    let ds = 1e-4;
    let cb_pnl = report.cb_credit_cs01_per_unit * dh;
    let cds_pnl = report.cds_protection_notional * spec.cds_risky_pv01 * ds;
    assert!((cb_pnl + cds_pnl).abs() < 1e-10);
    assert!(report.residual_credit_cs01.abs() < 1e-10);
    assert!(matches!(
        evaluate_capital_structure_arbitrage_hedge(
            &contract,
            &market,
            &request,
            &CapitalStructureArbSpec {
                cds_recovery_rate: 1.0,
                ..spec
            },
        ),
        Err(CbPricingError::InvalidRequest(_))
    ));
    assert!(matches!(
        evaluate_capital_structure_arbitrage_hedge(
            &contract,
            &market,
            &request,
            &CapitalStructureArbSpec {
                cds_risky_pv01: 0.0,
                ..spec
            },
        ),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn unrepresentable_bumps_are_rejected_instead_of_returning_nonfinite_greeks() {
    let (c, m) = fixture(10.0);
    for dimension in 0..5 {
        let mut req = request(model(), true);
        match dimension {
            0 => req.risk.vol_bump = 1e-20,
            1 => req.risk.spot_bump = 1e-20,
            2 => req.risk.rate_bump = 1e-20,
            3 => req.risk.spot_bump = 1e-16,
            _ => req.risk.credit_bump = 1e-20,
        }
        assert!(matches!(
            try_price_cb(&c, &m, &req),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

fn risk_zero_coupon(days: i32) -> (ResolvedConvertibleBond, ConvertibleMarketSnapshot) {
    let (c, mut m) = fixture(10.);
    let mut s = c.spec.spec.clone();
    s.coupons.clear();
    s.maturity_date = c.valuation_date.add_days(days);
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    m.credit_curve = None;
    m.credit_recovery = None;
    m.discount_curve.discounts.fill(1.);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.;
    (w7_resolve_from(&c, s), m)
}

#[test]
fn narrow_lattice_obstacle_retains_the_softmax_delta_and_curvature() {
    let (c, mut m) = risk_zero_coupon(1);
    // At parity 100 the soft maximum has delta 10/2 and curvature 10²/(4w).
    for width in [1e-2, 1e-15, 1e-20, 1e-160, 1e-300] {
        let g = lattice_ad_cb_greeks(&c, &m, 2, width).unwrap();
        assert_eq!(g.bond_floor, 50.);
        assert_eq!(g.total_price, 100. + width * std::f64::consts::LN_2);
        assert_eq!((g.delta, g.chi_conversion_price), (5., -5.));
        assert!((g.gamma * width - 25.).abs() < 1e-12);
        assert!((g.volga * width - 2500. / 365.).abs() < 1e-12);
    }
    assert_eq!(
        lattice_ad_cb_greeks(&c, &m, 2, 1e-310),
        Err(CbPricingError::NonFiniteResult)
    );
    for (spot, delta) in [(9.9999, 0.), (10.0001, 10.)] {
        m.spot = spot;
        m.equity_surface.as_mut().unwrap().spot = spot;
        let g = lattice_ad_cb_greeks(&c, &m, 2, 1e-310).unwrap();
        assert_eq!((g.delta, g.gamma), (delta, 0.));
    }
    assert!(matches!(
        lattice_ad_cb_greeks(&c, &m, 1_000_000_000, 1.),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn finite_parity_is_independent_of_cash_scale_and_checked_in_ift_reports() {
    let (base, mut m) = risk_zero_coupon(2);
    let mut s = base.spec.spec.clone();
    s.transfer_restrictions.restricted = true;
    s.face_per_unit = 1e307;
    s.conversion.initial_ratio = 1e306;
    let mut req = request(model(), false);
    req.clean_price = Some(2100.);
    m.spot = 200.;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    let c = w7_resolve_from(&base, s);
    let report = try_price_cb(&c, &m, &req).unwrap();
    let (parity, delta) = parity_delta_with_ad(1e306, 1e307, 200.);
    assert!((delta - 10.).abs() < 1e-12);
    assert!((parity - 2000.).abs() < 1e-10);
    assert_eq!(report.parity, parity);
    assert_eq!(report.parity_report.unwrap().parity, parity);
    assert!((report.premium + 1900.).abs() < 1e-10);
    let metrics = convertible_break_even_metrics(&c, &m, report.model_price, 0., 0.).unwrap();
    assert_eq!(metrics.parity, parity);

    // The contractual ratio can be quoted independently of face / strike.
    let mut s = base.spec.spec.clone();
    s.face_per_unit = 1e307;
    s.conversion.initial_ratio = 2e307;
    s.conversion.initial_price = 20.;
    let independent = w7_resolve_from(&base, s);
    let p = lattice_ad_cb_greeks(&independent, &m, 4, 0.1).unwrap();
    assert!((p.total_price - 40_000.).abs() < 1e-10);
    assert!((p.delta - 200.).abs() < 1e-10);

    let mut restricted = base.spec.spec.clone();
    restricted.transfer_restrictions.restricted = true;
    let mut c = w7_resolve_from(&base, restricted);
    c.state.conversion_ratio = f64::MAX;
    let cfg = AfvPdeConfig {
        time_steps: 16,
        spot_nodes: 31,
        enable_extended_clauses: true,
        ..Default::default()
    };
    assert!(matches!(
        evaluate_afv_ift_cb_risk(&c, &m, &cfg, None, &req.diagnostics),
        Err(CbPricingError::NonFiniteResult)
    ));
}

#[test]
fn underflowing_discount_preserves_the_log_slope_and_discounted_cash_sensitivities() {
    let (base, mut m) = risk_zero_coupon(365);
    m.discount_curve.times = vec![0.1, 0.2];
    m.discount_curve.discounts = vec![(-100_f64).exp(), (-200_f64).exp()];
    m.credit_recovery = Some(0.4);
    assert_eq!(m.discount_factor(1.), 0.);
    for face in [100., 1e300] {
        let mut s = base.spec.spec.clone();
        s.transfer_restrictions.restricted = true;
        s.face_per_unit = face;
        s.conversion.initial_ratio = face / 10.;
        let payment = base.valuation_date.add_days(300);
        s.coupons.push(CouponPeriod {
            start_date: s.issue_date,
            end_date: payment,
            payment_date: payment,
            kind: CouponKind::Fixed { rate: 0. },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        });
        let c = w7_resolve_from(&base, s);
        let g = smooth_ad_cb_greeks(&c, &m, 0.1).unwrap();
        let expected = (face.ln() - 1000.).exp();
        for (x, y) in [
            (g.approx_price, expected),
            (g.rho, -expected),
            (g.omicron_credit, -0.6 * expected),
            (g.upsilon_recovery, 0.),
        ] {
            assert!((x - y).abs() <= 1e-12 * y.abs(), "{x:e} vs {y:e}");
        }
    }
}

#[test]
fn a_small_discount_node_can_still_move_outside_the_surrogate_family() {
    let (c, mut m) = risk_zero_coupon(9);
    m.discount_curve.discounts[2] = 1e-20;
    let req = request(model(), false);
    let row = CbScenarioPerturbation {
        spot_multiplier: 1.,
        vol_shift: 0.,
        rate_shift: 0.,
        credit_spread_shift: 0.,
    };
    let data = generate_cb_surrogate_dataset(&c, &m, &[row], model(), &req.diagnostics).unwrap();
    let fit = train_cb_chebyshev_surrogate(&data, &data.records, 1, 1e-8, 1., model()).unwrap();
    let eval = |m: &ConvertibleMarketSnapshot| {
        price_cb_with_certified_surrogate(&fit, &c, m, &req).unwrap()
    };
    assert!(!eval(&m).fallback_triggered);
    m.discount_curve.discounts[2] = 1e-100;
    let rejected = eval(&m);
    assert!(rejected.fallback_triggered);
    assert_eq!(
        rejected.model_price,
        try_price_cb(&c, &m, &req).unwrap().model_price
    );
}

#[test]
fn migration_spreads_use_the_supplied_recovery_and_the_same_flat_hazard() {
    let (c, mut m) = risk_zero_coupon(9);
    m.spot = 1.;
    m.equity_surface.as_mut().unwrap().spot = 1.;
    let mut spec = RatingMigrationMatrixSpec::china_ccxi_standard(CreditRatingBucket::Aaa);
    let req = request(model(), false);
    let r = 0.999;
    m.credit_recovery = Some(r);
    let p = price_jlt_rating_migration_cb(&c, &m, &req, &spec).unwrap();
    let hazard = 60e-4 / (1. - r);
    let shifted = apply_oas_shift(&m, hazard, OasShiftMode::CreditOnly);
    let expected = try_price_cb(&c, &shifted, &req).unwrap().model_price;
    assert!((p.static_rating_dirty_price - expected).abs() < 1e-10);
    m.credit_recovery = Some(1.);
    assert!(matches!(
        price_jlt_rating_migration_cb(&c, &m, &req, &spec),
        Err(CbPricingError::Market(_))
    ));
    spec.state_credit_spreads_bps.fill(0.);
    let p = price_jlt_rating_migration_cb(&c, &m, &req, &spec).unwrap();
    assert_eq!(p.static_rating_dirty_price, 100.);
}

fn hedge_step(
    m: &ConvertibleMarketSnapshot,
    days: i32,
    spot: f64,
    coupon: f64,
) -> CbArbitrageMarketStep {
    let mut market = m.clone();
    let date = m.valuation_date.add_days(days);
    market.valuation_date = date;
    market.discount_curve.reference_date = date;
    market.spot = spot;
    let surface = market.equity_surface.as_mut().unwrap();
    surface.spot = spot;
    surface.valuation_date = date;
    CbArbitrageMarketStep {
        valuation_date: date,
        market,
        coupon_cash_per_unit: coupon,
        stock_dividend_per_share: 0.,
    }
}

fn hedge_history(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    steps: &[CbArbitrageMarketStep],
    units: f64,
) -> Result<CbArbitrageBacktestReport, CbPricingError> {
    simulate_cb_arbitrage_pnl_attribution(
        &c.spec,
        &c.calendar,
        m,
        steps,
        &request(
            CbModel::TfLattice(TfLatticeConfig {
                enable_extended_clauses: true,
                include_convergence: false,
                ..Default::default()
            }),
            true,
        ),
        &CbArbitrageConfig {
            notional_units: units,
            funding_rate_annual: 0.,
        },
    )
}

#[test]
fn arbitrage_settles_principal_and_only_the_supplied_coupon_cash_once() {
    let (base, mut m) = risk_zero_coupon(2);
    m.spot = 1.;
    m.equity_surface.as_mut().unwrap().spot = 1.;
    let mut s = base.spec.spec.clone();
    let first = base.valuation_date.add_days(1);
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: first,
            fraction: 0.4,
            source_id: "installment".into(),
        });
    let coupon = CouponPeriod {
        start_date: s.issue_date,
        end_date: first,
        payment_date: first,
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    };
    s.coupons.push(coupon);
    let steps = [
        hedge_step(&m, 1, 1., 0.125),
        hedge_step(&m, 2, 1., 0.),
        hedge_step(&m, 5, 1., 0.075),
    ];
    for default in [false, true] {
        s.default_terms.default_date = default.then_some(s.maturity_date);
        s.default_terms.recovery_rate = 0.4;
        let c = w7_resolve_from(&base, s.clone());
        let r = hedge_history(&c, &m, &steps, 2.).unwrap();
        let settlement = if default { 24. } else { 60. };
        assert_eq!(r.steps[0].coupon_carry_pnl, 2. * (40. + 0.125));
        assert_eq!(r.steps[1].coupon_carry_pnl, 2. * settlement);
        assert_eq!(r.steps[2].coupon_carry_pnl, 0.15);
        assert_eq!(r.steps[2].cb_price_pnl, 0.);
        assert_eq!(r.steps[2].hedge_shares_per_unit, 0.);
        assert!((r.cumulative_hedged_pnl).abs() < 1e-10);
        assert!((r.cumulative_cb_price_pnl + 2. * (40. + 0.2 + settlement)).abs() < 1e-10);
    }
    s.default_terms.default_date = None;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = w7_resolve_from(&base, s);
    assert!(matches!(
        hedge_history(&c, &m, &steps, 2.),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn arbitrage_annualized_pnl_dispersion_respects_the_cash_unit() {
    let (c, mut m) = risk_zero_coupon(9);
    m.spot = 1.;
    m.equity_surface.as_mut().unwrap().spot = 1.;
    let steps = [hedge_step(&m, 1, 1., 1.), hedge_step(&m, 2, 1., 3.)];
    for units in [1., 1e-200, 1e200] {
        let r = hedge_history(&c, &m, &steps, units).unwrap();
        // Two one-day observations 1 and 3 have sample variance 2.
        assert!((r.annualized_pnl_volatility / units - 730_f64.sqrt()).abs() < 1e-10);
    }
    assert!(matches!(
        hedge_history(&c, &m, &steps, f64::MAX),
        Err(CbPricingError::NonFiniteResult)
    ));
}

#[test]
fn split_and_bonus_shares_preserve_theta_the_hedge_and_the_par_exchange() {
    let (base, mut m) = risk_zero_coupon(9);
    m.spot = 20.;
    m.equity_surface.as_mut().unwrap().spot = 20.;
    let date = base.valuation_date.add_days(1);
    for action in [
        CorporateAction::BonusOrSplit {
            effective_date: date,
            factor: 2.,
            source_id: "split".into(),
        },
        CorporateAction::EquityDistribution {
            ex_date: date,
            cash_dividend_per_share: 0.,
            bonus_share_rate: 1.,
            new_share_rate: 0.,
            new_share_price: 1.,
            source_id: "bonus".into(),
        },
    ] {
        let mut s = base.spec.spec.clone();
        s.corporate_actions.push(action);
        let c = w7_resolve_from(&base, s);
        let mut first = hedge_step(&m, 1, 10., 0.);
        first.stock_dividend_per_share = 0.2;
        let second = hedge_step(&m, 2, 10., 0.);
        let r = hedge_history(&c, &m, &[first, second], 2.).unwrap();
        assert_eq!(r.steps[0].short_equity_pnl, 0.);
        assert!((r.steps[0].short_dividend_drag_pnl + 4.).abs() < 1e-10);
        assert!((r.steps[0].hedge_shares_per_unit + 10.).abs() < 1e-10);
        assert!((r.steps[1].hedge_shares_per_unit + 20.).abs() < 1e-10);
        assert!(r.steps[0].theta_pnl.abs() < 1e-10);
        assert!((r.cumulative_hedged_pnl + 4.).abs() < 1e-10);
        let req = request(
            CbModel::TfLattice(TfLatticeConfig {
                enable_extended_clauses: true,
                ..Default::default()
            }),
            true,
        );
        let t = decompose_cb_theta(&c, &m, &req).unwrap();
        assert!((t.shifted_model_price - 200.).abs() < 1e-10);
        assert!(t.discrete_event_crossing_pnl.abs() < 1e-10);
        let terms = CbXvaCounterpartySpec {
            counterparty_hazard_rate: 0.,
            own_hazard_rate: 0.,
            counterparty_lgd: 0.5,
            own_lgd: 0.5,
            funding_spread: 0.,
            collateral_threshold: 0.,
        };
        let profile = evaluate_cb_xva_exposure_profile(&c, &m, &terms, 2, 3).unwrap();
        assert!((profile.profile[0].expected_mark_to_market - 100.).abs() < 1e-10);
    }
}

#[test]
fn hedge_borrow_integrates_the_holding_interval_and_stops_after_settlement() {
    let (c, mut m) = risk_zero_coupon(2);
    m.spot = 20.;
    m.equity_surface.as_mut().unwrap().spot = 20.;
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0., 1. / 365., 2. / 365.],
        values: vec![0., 0.1, 0.3],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let r = hedge_history(
        &c,
        &m,
        &[
            hedge_step(&m, 1, 20., 0.),
            hedge_step(&m, 2, 20., 0.),
            hedge_step(&m, 5, 20., 0.),
        ],
        3.,
    )
    .unwrap();
    let first = r.steps[0];
    assert!(first.hedge_shares_per_unit < 0.);
    let expected = 3. * first.hedge_shares_per_unit * 20. * 0.05 / 365.;
    assert!((first.short_borrow_cost_pnl - expected).abs() < 1e-12);
    assert_eq!(r.steps[2].short_borrow_cost_pnl, 0.);
}

#[test]
fn capital_structure_jump_uses_quoted_spot_and_the_entire_recovery_range() {
    let (base, mut m) = risk_zero_coupon(2);
    m.cross_currency = Some(CrossCurrencyTerms {
        fixed_fx_rate: 1.,
        spot_fx_rate: 2.,
        fx_volatility: 0.,
        fx_equity_correlation: 0.,
        foreign_interest_rate: 0.,
        floating_fx_parity: true,
    });
    m.credit_recovery = Some(1.);
    let hedge = CapitalStructureArbSpec {
        cb_notional_units: 2.,
        cds_running_spread_bps: 100.,
        cds_risky_pv01: 1.,
        cds_recovery_rate: 0.4,
        equity_credit_elasticity: 0.,
        funding_rate_annual: 0.,
        mode: CapitalStructureHedgeMode::DeltaAndJumpToDefaultNeutral,
    };
    for loss in [0., 0.5, 1.] {
        let mut s = base.spec.spec.clone();
        s.default_terms.equity_loss = loss;
        let c = w7_resolve_from(&base, s);
        let actual =
            evaluate_capital_structure_arbitrage_hedge(&c, &m, &request(model(), true), &hedge)
                .unwrap();
        assert!((actual.cb_dirty_price - 200.).abs() < 1e-10);
        assert!((actual.cb_jump_to_default_loss_per_unit + 100.).abs() < 1e-10);
        assert!((actual.short_equity_shares - 40.).abs() < 1e-10);
        // Two bonds each lose 100. The stock hedge gains 40 * 10 * loss.
        let cds = (200. - 400. * loss) / 0.6;
        assert!((actual.cds_protection_notional - cds).abs() < 1e-10);
        assert!(actual.residual_jump_to_default.abs() < 1e-10);
    }
}

#[test]
fn clause_attribution_preserves_a_senior_put_during_reset_removal() {
    let (base, m) = risk_zero_coupon(9);
    let mut s = base.spec.spec.clone();
    s.transfer_restrictions.restricted = true;
    let date = base.valuation_date.add_days(1);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: date,
        end_date: date,
        price: 80.,
        clean_price: false,
        trigger: None,
        notice_days: 0,
        hard_protection_until: None,
        call_waivers: vec![],
    });
    s.holder_puts.push(HolderPutWindow {
        start_date: date,
        end_date: date,
        price: 120.,
        clean_price: false,
        trigger: None,
        notice_days: 0,
    });
    s.corporate_actions.push(CorporateAction::DownwardReset {
        effective_date: date.add_days(1),
        new_price: 8.,
        source_id: "irrelevant".into(),
    });
    let mut c = w7_resolve_from(&base, s);
    c.event_book.conflict_policy.priority.swap(1, 2);
    let cfg = CbModel::TfLattice(TfLatticeConfig {
        enable_extended_clauses: true,
        ..Default::default()
    });
    let r = decompose_cb_clause_attribution(&c, &m, &request(cfg, false)).unwrap();
    assert_eq!((r.total_model_price, r.holder_put_value), (120., 20.));
    assert_eq!((r.issuer_call_drag, r.downward_reset_value), (0., 0.));
}

#[test]
fn scaled_afv_obstacle_matches_its_implicit_greeks_in_cash_units() {
    let (base, mut m) = risk_zero_coupon(9);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.2;
    let quote = |unit| {
        let mut s = base.spec.spec.clone();
        s.face_per_unit *= unit;
        s.conversion.initial_ratio *= unit;
        s.conversion.window_start = base.valuation_date;
        let c = w7_resolve_from(&base, s);
        let cfg = AfvPdeConfig {
            time_steps: 16,
            spot_nodes: 31,
            smoothing_width: 0.1 * unit,
            ..Default::default()
        };
        let diag = request(model(), false).diagnostics;
        let report = evaluate_afv_ift_cb_risk(&c, &m, &cfg, None, &diag).unwrap();
        let v = report.valuation;
        assert_eq!(
            v.model_price,
            price_afv_pde(&c, &m, &cfg, &diag).unwrap().total_price
        );
        [
            v.model_price,
            v.greeks.delta,
            v.greeks.gamma,
            v.greeks.vega,
            v.greeks.rho,
            v.greeks.cs01,
        ]
        .map(|x| x / unit)
    };
    let expected = quote(1.);
    for unit in [1e-200, 1e200] {
        for (x, y) in quote(unit).into_iter().zip(expected) {
            assert!(
                (x - y).abs() < 1e-9 * (1. + y.abs()),
                "unit {unit:e} {x} vs {y}"
            );
        }
    }
}

#[test]
fn rating_generator_preserves_an_exit_smaller_than_one_ulp_at_unity() {
    let (c, m) = risk_zero_coupon(9);
    let mut migration = RatingMigrationMatrixSpec::china_ccxi_standard(CreditRatingBucket::Aaa);
    for (i, row) in migration
        .annual_transition_probabilities
        .iter_mut()
        .enumerate()
    {
        row.fill(0.);
        row[i] = 1.;
    }
    migration.annual_transition_probabilities[0][5] = 1e-20;
    migration.risk_neutral_drift_multiplier = 1e20;
    let p = price_jlt_rating_migration_cb(&c, &m, &request(model(), false), &migration).unwrap();
    // With only one outgoing edge, the continuous law is exponential.
    let rate = -(-1e-20_f64).ln_1p() * 1e20;
    assert!(
        (p.implied_cumulative_default_probability + (-rate * 9. / 365.).exp_m1()).abs() < 1e-13
    );
}

#[test]
fn asset_swap_opening_coupon_matches_the_mark_and_disappears_after_payment() {
    let (base, mut m) = risk_zero_coupon(9);
    let mut s = base.spec.spec.clone();
    s.transfer_restrictions.restricted = true;
    let date = base.valuation_date;
    s.coupons.push(CouponPeriod {
        start_date: s.issue_date,
        end_date: date,
        payment_date: date,
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = w7_resolve_from(&base, s);
    let req = request(model(), false);
    let opening = price_convertible_asset_swap(&c, &m, &req, 0.).unwrap();
    assert_eq!(opening.model_price, 100.1);
    assert_eq!(opening.risk_free_bond_value, opening.model_price);
    assert_eq!(opening.credit_bond_floor, opening.model_price);
    let rolled = try_roll_cb_lifecycle(&c, 1, None).unwrap();
    m = hedge_step(&m, 1, 10., 0.).market;
    let after = price_convertible_asset_swap(&rolled.contract, &m, &req, 0.).unwrap();
    assert_eq!(
        (after.risk_free_bond_value, after.credit_bond_floor),
        (100., 100.)
    );
}

#[test]
fn asset_swap_spread_and_leverage_are_invariant_to_face_and_delta_uses_raw_spot() {
    let (base, mut m) = risk_zero_coupon(365);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.2;
    let quote = |unit, fx| {
        let mut s = base.spec.spec.clone();
        s.face_per_unit *= unit;
        s.conversion.initial_ratio *= unit;
        let c = w7_resolve_from(&base, s);
        let mut market = m.clone().with_cross_currency(CrossCurrencyTerms {
            fixed_fx_rate: 1.,
            spot_fx_rate: fx,
            fx_volatility: 0.,
            fx_equity_correlation: 0.,
            foreign_interest_rate: 0.,
            floating_fx_parity: true,
        });
        market.spot = 11. / fx;
        market.equity_surface.as_mut().unwrap().spot = market.spot;
        let risky = apply_oas_shift(&market, 0.1, OasShiftMode::CreditOnly);
        let simple =
            price_convertible_asset_swap(&c, &risky, &request(model(), false), 0.).unwrap();
        let terms = AscotTermSheetSpec {
            cb_market_dirty_price: 110. * unit,
            asset_swap_spread_bps: 0.,
            equity_buyer_funding_spread_bps: 0.,
            recall_penalty_amortization_power: 1.,
            american_exercise_steps: 16,
        };
        let mark = |factor| {
            let mut query = market.clone();
            query.spot *= factor;
            query.equity_surface.as_mut().unwrap().spot = query.spot;
            price_convertible_asset_swap_schedule(&c, &query, &terms).unwrap()
        };
        let report = mark(1.);
        let delta = (mark(1.005).model_ascot_american_option_value
            - mark(0.995).model_ascot_american_option_value)
            / (market.spot * 0.01);
        assert!(delta > 0.);
        assert!((report.ascot_option_delta_per_unit / delta - 1.).abs() < 1e-10);
        [
            simple.asset_swap_spread_bps,
            simple.implied_leverage,
            report.ascot_effective_leverage_multiple,
        ]
    };
    let expected = quote(1., 1.);
    for (unit, fx) in [(1e-20, 1.), (1e200, 1.), (1., 2.), (1., 0.5)] {
        for (x, y) in quote(unit, fx).into_iter().zip(expected) {
            assert!((x / y - 1.).abs() < 1e-9, "{unit:e} {fx} {x} vs {y}");
        }
    }
}

#[test]
fn projected_exposure_keeps_the_quoted_share_unit_and_integrates_default_before_scaling() {
    let (base, mut m) = risk_zero_coupon(9);
    let terms = CbXvaCounterpartySpec {
        counterparty_hazard_rate: 1e307,
        own_hazard_rate: 0.,
        counterparty_lgd: 0.5,
        own_lgd: 0.5,
        funding_spread: 0.,
        collateral_threshold: 0.,
    };
    for unit in [1., 1e-11] {
        let mut s = base.spec.spec.clone();
        s.conversion.initial_price *= unit;
        s.conversion.initial_ratio /= unit;
        let c = w7_resolve_from(&base, s);
        m.spot = 20. * unit;
        m.equity_surface.as_mut().unwrap().spot = m.spot;
        let p = evaluate_cb_xva_exposure_profile(&c, &m, &terms, 2, 3).unwrap();
        assert!((p.profile[0].expected_mark_to_market - 100.).abs() < 1e-10);
        assert!((p.cva - 50.).abs() < 1e-10);
    }
}

#[test]
fn pending_delivery_rolls_quote_units_even_when_elected_shares_are_frozen() {
    let (base, mut m) = risk_zero_coupon(9);
    let mut s = base.spec.spec.clone();
    s.conversion.window_start = base.valuation_date;
    s.conversion_settlement.settlement_lag_days = 2;
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: base.valuation_date.add_days(1),
        factor: 2.,
        source_id: "split".into(),
    });
    let c = w7_resolve_from(&base, s);
    m.spot = 20.;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    let mut cfg = JumpAfvPideConfig::default();
    cfg.afv.spot_nodes = 31;
    cfg.afv.time_steps = 16;
    for adjust in [true, false] {
        let policy = ConversionDeliveryPolicy {
            dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
            default_settlement: PendingDefaultSettlement::Zero,
            adjust_elected_shares_for_corporate_actions: adjust,
        };
        let pending =
            resolve_conversion_delivery(&c, c.valuation_date, 1., m.spot, &policy).unwrap();
        let risk = |days| {
            evaluate_conversion_delivery_risk(
                &c,
                &m,
                &pending,
                None,
                &cfg,
                &policy,
                &[],
                Some(days),
            )
            .unwrap()
        };
        let value = if adjust { 200. } else { 100. };
        assert_eq!(risk(1).value, value);
        assert_eq!(risk(1).theta_per_day, Some(0.));
        assert_eq!(risk(2).theta_per_day, Some(-0.5 * value));
    }
}

#[test]
fn afv_ift_smile_vega_tracks_the_active_parallel_shift_in_one_solve() {
    let (c, m) = fixture(11.0);
    let config = AfvPdeConfig {
        spot_nodes: 81,
        time_steps: 80,
        use_volatility_smile: true,
        fallback_to_implicit: false,
        ..Default::default()
    };
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let sources = [
        EquityVolSmileSource::Flat(0.30),
        EquityVolSmileSource::Svi(AdSviSmile::new(10.0, 1.0, 0.07, 0.05, -0.2, 0.0, 0.4)),
        EquityVolSmileSource::Sabr(AdSabrSmile::new(10.0, 1.0, 0.7, 0.6, -0.2, 0.3)),
        EquityVolSmileSource::Essvi {
            surface: AdEssviSurface::try_new(vec![
                AdEssviSlice {
                    forward: 10.0,
                    expiry: 0.5,
                    theta: 0.045,
                    rho: -0.2,
                    psi: 0.03,
                },
                AdEssviSlice {
                    forward: 10.0,
                    expiry: 2.0,
                    theta: 0.24,
                    rho: -0.1,
                    psi: 0.08,
                },
            ])
            .unwrap(),
            expiry: 1.0,
        },
    ];
    for source in sources {
        for clipped_flat_field in [false, true] {
            let mut market = m.clone().with_volatility_smile(source.clone());
            if clipped_flat_field {
                market.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
            }
            let risk = evaluate_afv_ift_cb_risk(&c, &market, &config, None, &diagnostics).unwrap();
            assert_eq!(risk.pde_solves, 1);
            let direct = price_afv_pde_with_ift_greeks(&c, &market, &config, &diagnostics).unwrap();
            assert_eq!(direct.pde_result, risk.ift_greeks.pde_result);
            assert_eq!(direct.delta, risk.ift_greeks.delta);
            assert_eq!(direct.vega, 0.0);
            let bump = 1e-6;
            let up = market.with_parallel_vol_shift(bump).unwrap();
            let down = market.with_parallel_vol_shift(-bump).unwrap();
            let span = up.equity_surface.as_ref().unwrap().flat_volatility
                - down.equity_surface.as_ref().unwrap().flat_volatility;
            let fd = (price_afv_pde(&c, &up, &config, &diagnostics)
                .unwrap()
                .total_price
                - price_afv_pde(&c, &down, &config, &diagnostics)
                    .unwrap()
                    .total_price)
                / span;
            assert!(fd > 1.0, "{source:?}: {fd}");
            assert!(
                (risk.valuation.greeks.vega - fd).abs() < 2e-3 * fd.abs(),
                "{source:?}: IFT={} FD={fd}",
                risk.valuation.greeks.vega
            );
        }
    }

    // Quanto carry still depends on base volatility with an active smile.
    let (base, mut market) = fixture(10.0);
    let mut terms = base.spec.spec.clone();
    terms.coupons.clear();
    terms.default_terms.policy = DefaultResolutionPolicy::StockSettlement;
    terms.default_terms.equity_loss = 0.6;
    let contract = resolve_contract(
        terms.validate().unwrap(),
        &base.calendar,
        base.valuation_date,
        None,
    )
    .unwrap();
    market.spot = 9.21;
    market.equity_surface.as_mut().unwrap().spot = market.spot;
    market.discount_curve.discounts = vec![0.985, 0.965, 0.93];
    market.credit_curve.as_mut().unwrap().hazard_rates = vec![0.02, 0.025, 0.03];
    market.cross_currency = Some(CrossCurrencyTerms {
        fixed_fx_rate: 1.0,
        spot_fx_rate: 1.0,
        fx_volatility: 0.12,
        fx_equity_correlation: 0.3,
        foreign_interest_rate: 0.02,
        floating_fx_parity: false,
    });
    market.equity_smile = Some(EquityVolSmileSource::Svi(AdSviSmile::new(
        10.0, 1.0, 0.04, 0.1, -0.3, 0.0, 0.2,
    )));
    let config = AfvPdeConfig {
        spot_nodes: 121,
        time_steps: 120,
        enable_extended_clauses: true,
        use_volatility_smile: true,
        jdcev: Some(JdcevParams {
            reference_spot: 10.0,
            cev_exponent: -0.2,
            hazard_equity_elasticity: -0.4,
            ..Default::default()
        }),
        ..Default::default()
    };
    let raw = price_afv_pde_with_ift_greeks(&contract, &market, &config, &diagnostics).unwrap();
    let risk = evaluate_afv_ift_cb_risk(&contract, &market, &config, None, &diagnostics).unwrap();
    assert_eq!(risk.pde_solves, 1);
    assert_eq!(raw.pde_result, risk.ift_greeks.pde_result);
    for parallel in [false, true] {
        let bump = 1e-5;
        let price = |shift| {
            let bumped = if parallel {
                market.with_parallel_vol_shift(shift).unwrap()
            } else {
                let mut bumped = market.clone();
                bumped.equity_surface.as_mut().unwrap().flat_volatility += shift;
                bumped
            };
            price_afv_pde(&contract, &bumped, &config, &diagnostics)
                .unwrap()
                .total_price
        };
        let fd = (price(bump) - price(-bump)) / (2.0 * bump);
        let vega = if parallel {
            risk.valuation.greeks.vega
        } else {
            raw.vega
        };
        assert!(
            (vega - fd).abs() < 3e-3 * (1.0 + fd.abs()),
            "parallel={parallel}: {vega} vs {fd}"
        );
    }
    // Credit-free ATM benchmark: the active smile differs from the flat backbone.
    let mut atm = market.clone();
    atm.spot = 10.0;
    atm.equity_surface.as_mut().unwrap().spot = atm.spot;
    atm.discount_curve.discounts.fill(1.0);
    atm.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0);
    atm.cross_currency = None;
    atm.equity_smile = Some(EquityVolSmileSource::Flat(0.32));
    let risk = evaluate_afv_ift_cb_risk(
        &contract,
        &atm,
        &AfvPdeConfig {
            jdcev: None,
            ..config
        },
        None,
        &diagnostics,
    )
    .unwrap();
    assert!(
        (risk.valuation.greeks.vega - 39.41).abs() < 0.05,
        "{}",
        risk.valuation.greeks.vega
    );
}

#[test]
fn lsmc_greeks_are_in_the_quoted_equity_and_domestic_rate_coordinates() {
    let (c, mut m) = fixture(10.);
    let cfg = LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        ..Default::default()
    };
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.);
    m.discount_curve.discounts.fill(1.);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.25;
    let mut spec = c.spec.spec;
    spec.coupons.clear();
    spec.conversion.window_start = spec.maturity_date;
    let c = resolve_contract(
        spec.validate().unwrap(),
        &c.calendar,
        c.valuation_date,
        None,
    )
    .unwrap();
    let eval = |market: &ConvertibleMarketSnapshot| {
        evaluate_lsmc_pathwise_lr_greeks(&c, market, &cfg, &DiagnosticsRequest::default()).unwrap()
    };
    for floating_fx_parity in [true, false] {
        let terms = CrossCurrencyTerms {
            fixed_fx_rate: 1.,
            spot_fx_rate: 2.,
            floating_fx_parity,
            fx_volatility: 0.25,
            fx_equity_correlation: 0.5,
            // Equal to the quanto adjustment, so both versions have zero drift.
            foreign_interest_rate: 0.03125,
        };
        let fx = m.clone().with_cross_currency(terms);
        let mut equivalent = m.clone();
        equivalent.spot = fx.effective_spot();
        equivalent.equity_surface.as_mut().unwrap().spot = equivalent.spot;
        let sigma = terms.effective_volatility(0.25);
        equivalent.equity_surface.as_mut().unwrap().flat_volatility = sigma;
        let a = eval(&fx);
        let b = eval(&equivalent);
        // Same paths, same prices. Apply the quote Jacobian to the domestic estimators.
        let multiplier = terms.parity_fx_multiplier();
        let (vega, rho) = if floating_fx_parity {
            (b.pathwise_lr_vega * 0.375 / sigma, b.pathwise_rho)
        } else {
            // Fixed parity cancels domestic drift. Only discounting contributes to rho.
            (
                b.pathwise_lr_vega - 0.125 * (b.pathwise_rho + b.base_price),
                -b.base_price,
            )
        };
        assert_eq!(a.base_price, b.base_price);
        assert!((a.pathwise_delta - multiplier * b.pathwise_delta).abs() < 1e-10);
        assert!((a.lr_gamma - multiplier * multiplier * b.lr_gamma).abs() < 1e-10);
        assert!((a.pathwise_lr_vega - vega).abs() < 1e-10);
        assert!((a.pathwise_rho - rho).abs() < 1e-10);
        assert!((a.bump_rho - rho).abs() < 1e-5);
    }
}

#[test]
fn floating_fx_volatility_preserves_a_nearly_perfect_hedge_and_scale() {
    for sigma in [0.25_f64, 1e-200, 1e200] {
        let terms = CrossCurrencyTerms {
            fixed_fx_rate: 1.,
            spot_fx_rate: 1.,
            floating_fx_parity: true,
            fx_volatility: sigma,
            fx_equity_correlation: -1.,
            foreign_interest_rate: 0.,
        };
        let other = sigma.next_up();
        assert_eq!(terms.effective_volatility(other), other - sigma);
        let independent = CrossCurrencyTerms {
            fx_equity_correlation: 0.,
            ..terms
        };
        assert!(
            (independent.effective_volatility(sigma) / sigma - std::f64::consts::SQRT_2).abs()
                < 1e-14
        );
    }
}

#[test]
fn floating_fx_ift_greeks_are_in_raw_equity_spot_coordinates() {
    let (c, mut m) = fixture(11.0);
    m.spot = 5.0;
    m.equity_surface.as_mut().unwrap().spot = m.spot;
    m.cross_currency = Some(CrossCurrencyTerms {
        fixed_fx_rate: 1.0,
        spot_fx_rate: 2.0,
        fx_volatility: 0.0,
        fx_equity_correlation: 0.0,
        foreign_interest_rate: 0.03,
        floating_fx_parity: true,
    });
    let config = AfvPdeConfig {
        spot_nodes: 121,
        time_steps: 120,
        ..Default::default()
    };
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let risk = evaluate_afv_ift_cb_risk(&c, &m, &config, None, &diagnostics).unwrap();
    let parity = c.state.conversion_ratio * m.effective_spot() * 100.0 / c.spec.spec.face_per_unit;
    assert!((risk.valuation.parity - parity).abs() < 1e-12);
    assert!(
        (risk.valuation.premium
            - (risk.valuation.model_price * 100.0 / c.spec.spec.face_per_unit - parity))
            .abs()
            < 1e-12
    );
    let mut effective = m.clone();
    effective.cross_currency = None;
    effective.spot = m.effective_spot();
    effective.equity_surface.as_mut().unwrap().spot = effective.spot;
    let reference = price_afv_pde_with_ift_greeks(&c, &effective, &config, &diagnostics).unwrap();
    assert_eq!(risk.valuation.model_price, reference.pde_result.total_price);
    assert_eq!(risk.valuation.greeks.delta, 2.0 * reference.delta);
    assert_eq!(risk.valuation.greeks.gamma, 4.0 * reference.gamma);
    assert_eq!(
        risk.ift_greeks.bond_floor_delta,
        2.0 * reference.bond_floor_delta
    );
    let mut up = m.clone();
    let mut down = m.clone();
    up.spot += 1e-5;
    down.spot -= 1e-5;
    up.equity_surface.as_mut().unwrap().spot = up.spot;
    down.equity_surface.as_mut().unwrap().spot = down.spot;
    let fd = (price_afv_pde(&c, &up, &config, &diagnostics)
        .unwrap()
        .total_price
        - price_afv_pde(&c, &down, &config, &diagnostics)
            .unwrap()
            .total_price)
        / 2e-5;
    assert!(
        (risk.valuation.greeks.delta - fd).abs() < 1e-4,
        "{fd} vs {risk:?}"
    );
}

#[test]
fn factor_price_only_dispatch_matches_public_diagnostic_wrappers() {
    let (c, m) = fixture(11.0);
    let two_factor = TwoFactorCbConfig {
        spot_nodes: 31,
        time_steps: 24,
        rate_states: 3,
        ..Default::default()
    };
    let heston = HestonCbConfig {
        spot_nodes: 31,
        time_steps: 24,
        variance_states: 3,
        ..Default::default()
    };
    let two_factor_report = price_two_factor_cb(&c, &m, &two_factor).unwrap().report;
    let heston_report = price_heston_stochastic_vol_cb(&c, &m, &heston)
        .unwrap()
        .report;
    for (model, price, floor, diagnostics) in [
        (
            CbModel::TwoFactor(two_factor),
            two_factor_report.total_price,
            two_factor_report.bond_floor,
            two_factor_report.diagnostics,
        ),
        (
            CbModel::Heston(heston),
            heston_report.total_price,
            heston_report.bond_floor,
            heston_report.diagnostics,
        ),
    ] {
        let result = try_price_cb(&c, &m, &request(model, false)).unwrap();
        assert_eq!(result.model_price, price);
        assert_eq!(result.bond_floor, floor);
        assert_eq!(result.diagnostics, diagnostics);
    }
}

#[test]
fn valuation_cache_preserves_fifo_order_even_after_a_hit() {
    let (c, m) = fixture(11.0);
    let req = request(model(), false);
    let mut cache = CbValuationCache::new(2);
    let markets = [
        m.clone(),
        m.with_parallel_vol_shift(0.01).unwrap(),
        m.with_parallel_vol_shift(0.02).unwrap(),
    ];
    for market in &markets[..2] {
        assert!(!cache.price_cb_cached(&c, market, &req).unwrap().1);
    }
    assert!(cache.price_cb_cached(&c, &markets[0], &req).unwrap().1);
    assert!(!cache.price_cb_cached(&c, &markets[2], &req).unwrap().1);
    assert!(cache.price_cb_cached(&c, &markets[1], &req).unwrap().1);
    assert!(!cache.price_cb_cached(&c, &markets[0], &req).unwrap().1);
    assert_eq!(cache.len(), 2);
    assert_eq!((cache.hits(), cache.misses()), (2, 4));
}

#[test]
fn calibration_spectrum_is_scale_invariant_through_public_panel_fit() {
    let (c, m) = fixture(11.0);
    let target = value(&c, &m, model(), QuoteConvention::DirtyPrice);
    let mut reference = None;
    for scale in [1e-20, 1.0, 1e20] {
        for weight in [1e-20, 1.0, 1e20] {
            let rows = [QuoteConvention::Oas, QuoteConvention::DirtyPrice].map(|convention| {
                CbPanelObservationRow {
                    contract: &c,
                    market: &m,
                    quote: CalibrationQuote {
                        weight,
                        ..quote(
                            if convention == QuoteConvention::Oas {
                                0.0
                            } else {
                                target
                            },
                            convention,
                        )
                    },
                    quote_scale: scale,
                }
            });
            let fit = calibrate_cb_panel_joint(
                &rows,
                &CbPanelCalibrationConfig {
                    model: model(),
                    prior_weight: 1.0,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(fit.data_jacobian_rank, 2);
            let expected = *reference.get_or_insert(fit.condition_number);
            assert!((fit.condition_number / expected - 1.0).abs() < 1e-8);
        }
    }
}

#[test]
fn nonmonotone_calibration_finds_an_interior_bracket_via_public_quotes() {
    let (c, m) = fixture(11.0);
    let model = CbModel::AfvPde(AfvPdeConfig {
        spot_nodes: 61,
        time_steps: 60,
        jdcev: Some(JdcevParams::default()),
        ..Default::default()
    });
    let target = value(
        &c,
        &shifted(&m, 0.012, 0.0),
        model,
        QuoteConvention::DirtyPrice,
    );
    let residual = |shift| {
        value(
            &c,
            &shifted(&m, shift, 0.0),
            model,
            QuoteConvention::DirtyPrice,
        ) - target
    };
    assert!(residual(-0.5) > 0.0 && residual(0.5) > 0.0 && residual(0.1) < 0.0);
    let fit = CbCalibrator::implied_oas(
        &c,
        &m,
        model,
        &quote(target, QuoteConvention::DirtyPrice),
        &CbCalibrationObjective {
            convention: QuoteConvention::DirtyPrice,
            oas_shift_mode: OasShiftMode::CreditOnly,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit.residual.abs() < 1e-8);
    assert!(residual(fit.parameter).abs() < 1e-8);
    assert!(fit.parameter > -0.5 && fit.parameter < 0.5);
}

#[test]
fn huber_kink_declares_saturated_directional_curvature() {
    let (c, m) = fixture(1000.0);
    let rows = [-1.0, 1.0].map(|target| CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(target, QuoteConvention::Oas),
        quote_scale: 1.0,
    });
    let fit = calibrate_cb_panel_joint(
        &rows,
        &CbPanelCalibrationConfig {
            model: model(),
            huber_delta: Some(1.0),
            prior_weight: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit.converged);
    assert_eq!(fit.oas_shift, 0.0);
    assert_eq!(fit.standardized_residuals, vec![1.0, -1.0]);
    assert_eq!(fit.quote_sensitivities_doas_dy, vec![0.0, 0.0]);
    assert_eq!(fit.quote_sensitivities_dvol_dy, vec![0.0, 0.0]);
}

#[test]
fn joint_quote_ift_calibration_reuses_active_smile_tangents() {
    let (c, m) = fixture(11.0);
    let config = AfvPdeConfig {
        spot_nodes: 61,
        time_steps: 60,
        use_volatility_smile: true,
        ..Default::default()
    };
    let m = m.with_volatility_smile(EquityVolSmileSource::Svi(AdSviSmile::new(
        10.0, 1.0, 0.07, 0.05, -0.2, 0.0, 0.4,
    )));
    let target = value(
        &c,
        &shifted(&m, 0.012, 0.025),
        CbModel::AfvPde(config),
        QuoteConvention::DirtyPrice,
    );
    let fit = CbCalibrator::calibrate_joint_oas_and_volatility_afv_ift(
        &c,
        &m,
        config,
        &[
            quote(0.012, QuoteConvention::Oas),
            quote(target, QuoteConvention::DirtyPrice),
        ],
        &CbCalibrationObjective {
            oas_shift_mode: OasShiftMode::CreditOnly,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit.converged);
    assert!((fit.oas - 0.012).abs() < 1e-8);
    assert!((fit.volatility - 0.325).abs() < 1e-8);
    assert!(fit.residuals.iter().all(|r| r.abs() < 1e-7));
}

#[test]
fn constant_exercise_payoff_has_zero_data_rank_even_with_a_prior() {
    let (c, m) = fixture(1000.0);
    let mut terms = c.spec.spec.clone();
    terms.holder_puts.push(HolderPutWindow {
        start_date: c.valuation_date,
        end_date: c.valuation_date,
        price: 150.0,
        notice_days: 0,
        clean_price: false,
        trigger: None,
    });
    let c = resolve_contract(
        terms.validate().unwrap(),
        &c.calendar,
        c.valuation_date,
        None,
    )
    .unwrap();
    let rows = [CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(150.0, QuoteConvention::DirtyPrice),
        quote_scale: 1.0,
    }];
    let fit = calibrate_cb_panel_joint(
        &rows,
        &CbPanelCalibrationConfig {
            model: model(),
            prior_weight: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit.converged);
    assert_eq!(fit.data_jacobian_rank, 0);
    assert_eq!(fit.condition_number, f64::INFINITY);
}

#[test]
fn wave5_sabr_specialized_fit_uses_origin_vega_and_unclipped_hazard_bounds() {
    let (c, m) = fixture(11.0);
    let m = m.with_volatility_smile(EquityVolSmileSource::Sabr(AdSabrSmile::new(
        10.0, 1.0, 0.8, 0.6, -0.25, 1.2,
    )));
    let config = AfvPdeConfig {
        spot_nodes: 81,
        time_steps: 80,
        use_volatility_smile: true,
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        ..Default::default()
    };
    for (hazard, vol_shift) in [(0.018, 0.12), (-0.025, 0.03)] {
        let target = price_afv_pde(
            &c,
            &shifted(&m, hazard, vol_shift),
            &config,
            &request(CbModel::AfvPde(config), false).diagnostics,
        )
        .unwrap();
        let fit = calibrate_afv_joint_vol_hazard_with_ift(
            &c,
            &m,
            target.total_price,
            target.bond_floor,
            &AfvIftJointCalibrationConfig {
                afv_config: config,
                tolerance: 1e-8,
                max_iterations: 60,
                min_hazard_shift: -0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(fit.converged, "{fit:?}");
        assert!(fit.hazard_spread_shift >= -0.025);
        assert!((fit.hazard_spread_shift - hazard).abs() < 1e-7, "{fit:?}");
        assert!((fit.implied_volatility - 0.30 - vol_shift).abs() < 1e-7);
        let bump = 1e-5;
        let price = |shift: f64| {
            price_afv_pde(
                &c,
                &shifted(
                    &m,
                    fit.hazard_spread_shift,
                    fit.implied_volatility - 0.30 + shift,
                ),
                &config,
                &request(CbModel::AfvPde(config), false).diagnostics,
            )
            .unwrap()
            .total_price
        };
        let fd = (price(bump) - price(-bump)) / (2.0 * bump);
        assert!(
            (fit.ift_report.vega - fd).abs() < 2e-5,
            "{} vs {fd}",
            fit.ift_report.vega
        );
    }
    // A zero pillar, or absent credit, must forbid negative hazard shifts.
    for absent in [false, true] {
        let mut m = m.clone();
        if absent {
            m.credit_curve = None;
        } else {
            m.credit_curve.as_mut().unwrap().hazard_rates[0] = 0.0;
        }
        let target = price_afv_pde(
            &c,
            &m,
            &config,
            &request(CbModel::AfvPde(config), false).diagnostics,
        )
        .unwrap();
        assert!(matches!(
            calibrate_afv_joint_vol_hazard_with_ift(
                &c,
                &m,
                target.total_price,
                target.bond_floor,
                &AfvIftJointCalibrationConfig {
                    afv_config: config,
                    min_hazard_shift: -0.5,
                    max_hazard_shift: -0.01,
                    ..Default::default()
                }
            ),
            Err(CbPricingError::InvalidRequest(_))
        ));
        let fit = calibrate_afv_joint_vol_hazard_with_ift(
            &c,
            &m,
            target.total_price,
            target.bond_floor,
            &AfvIftJointCalibrationConfig {
                afv_config: config,
                min_hazard_shift: -0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(fit.converged && fit.hazard_spread_shift >= 0.0);
    }
}

#[allow(clippy::needless_range_loop)]
#[test]
fn wave5_panel_afv_ift_mixed_quotes_match_original_market_fd_and_reuse_solves() {
    let (c, m) = fixture_with_face(11.0, 250.0);
    let m = m.with_volatility_smile(EquityVolSmileSource::Sabr(AdSabrSmile::new(
        10.0, 1.0, 0.8, 0.6, -0.25, 1.2,
    )));
    let afv = AfvPdeConfig {
        spot_nodes: 61,
        time_steps: 60,
        use_volatility_smile: true,
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        ..Default::default()
    };
    let model = CbModel::AfvPde(afv);
    let target_h = 0.012;
    let target_v = 0.08;
    let conventions = [
        QuoteConvention::DirtyPrice,
        QuoteConvention::CleanPrice,
        QuoteConvention::Yield,
        QuoteConvention::Oas,
    ];
    let scales = [0.7, 1.3, 0.01, 0.02];
    let candidate = shifted(&m, target_h, target_v);
    let rows = std::array::from_fn::<_, 4, _>(|i| CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(
            if conventions[i] == QuoteConvention::Oas {
                target_h
            } else {
                value(&c, &candidate, model, conventions[i])
            },
            conventions[i],
        ),
        quote_scale: scales[i],
    });
    let config = CbPanelCalibrationConfig {
        model,
        tolerance: 1e-9,
        ..Default::default()
    };
    let fit = calibrate_cb_panel_joint(&rows, &config).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert!((fit.oas_shift - target_h).abs() < 1e-8, "{fit:?}");
    assert!((fit.volatility_shift - target_v).abs() < 1e-8, "{fit:?}");
    let quotes = std::array::from_fn::<_, 4, _>(|i| CalibrationQuote {
        weight: scales[i].powi(-2),
        ..rows[i].quote
    });
    let fd = CbCalibrator::calibrate_joint_oas_and_volatility_lm(
        &c,
        &m,
        model,
        &quotes,
        &CbCalibrationObjective {
            oas_shift_mode: OasShiftMode::CreditOnly,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fd.converged, "{fd:?}");
    assert!((fit.oas_shift - fd.oas).abs() < 1e-8);
    assert!((fit.volatility_shift + 0.30 - fd.volatility).abs() < 1e-8);
    let reverse = calibrate_cb_panel_joint(&[rows[3], rows[2], rows[1], rows[0]], &config).unwrap();
    assert_eq!(fit.oas_shift, reverse.oas_shift);
    assert_eq!(fit.volatility_shift, reverse.volatility_shift);
    for i in 0..4 {
        let bump = if i < 2 { 1e-4 } else { 1e-6 };
        let mut up = rows;
        let mut down = rows;
        up[i].quote.target += bump;
        down[i].quote.target -= bump;
        let high = calibrate_cb_panel_joint(&up, &config).unwrap();
        let low = calibrate_cb_panel_joint(&down, &config).unwrap();
        for (analytic, numeric) in [
            (
                fit.quote_sensitivities_doas_dy[i],
                (high.oas_shift - low.oas_shift) / (2.0 * bump),
            ),
            (
                fit.quote_sensitivities_dvol_dy[i],
                (high.volatility_shift - low.volatility_shift) / (2.0 * bump),
            ),
        ] {
            assert!(
                (analytic - numeric).abs() < 2e-4 * (1.0 + numeric.abs()),
                "row {i}: {analytic} vs {numeric}"
            );
        }
    }
    // At an exact starting solution, initial and final evaluations each need
    // one shared primal solve, not one solve per quote or five per FD Jacobian.
    let at_truth = calibrate_cb_panel_joint_with_hessian(
        &rows,
        &CbPanelCalibrationConfig {
            prior_oas_shift: target_h,
            prior_vol_shift: target_v,
            ..config
        },
        CbCalibrationHessian::GaussNewton,
    )
    .unwrap();
    assert!(at_truth.converged);
    assert_eq!(at_truth.pde_solves, 2);
    let mut fd_solves = 0;
    let mut fd_jacobian = [[0.0; 2]; 4];
    for k in 0..2 {
        let bump = 1e-5;
        let up = shifted(
            &m,
            target_h + if k == 0 { bump } else { 0.0 },
            target_v + if k == 1 { bump } else { 0.0 },
        );
        let down = shifted(
            &m,
            target_h - if k == 0 { bump } else { 0.0 },
            target_v - if k == 1 { bump } else { 0.0 },
        );
        let pv_up = try_price_cb(&c, &up, &request(model, false))
            .unwrap()
            .model_price;
        let pv_down = try_price_cb(&c, &down, &request(model, false))
            .unwrap()
            .model_price;
        fd_solves += 2;
        for i in 0..4 {
            fd_jacobian[i][k] = if i == 3 {
                if k == 0 { 1.0 / scales[i] } else { 0.0 }
            } else {
                (model_quote_value_with_market(&c, &up, pv_up, conventions[i]).unwrap()
                    - model_quote_value_with_market(&c, &down, pv_down, conventions[i]).unwrap())
                    / (2.0 * bump * scales[i])
            };
        }
    }
    assert!(fd_jacobian[0][1] > 0.0 && fd_jacobian[2][1] < 0.0);
    let a = fd_jacobian.iter().map(|j| j[0] * j[0]).sum::<f64>();
    let b = fd_jacobian.iter().map(|j| j[0] * j[1]).sum::<f64>();
    let d = fd_jacobian.iter().map(|j| j[1] * j[1]).sum::<f64>();
    for i in 0..4 {
        let [jh, jv] = fd_jacobian[i];
        let denom = (a * d - b * b) * scales[i];
        for (analytic, fd) in [
            (
                at_truth.quote_sensitivities_doas_dy[i],
                (d * jh - b * jv) / denom,
            ),
            (
                at_truth.quote_sensitivities_dvol_dy[i],
                (a * jv - b * jh) / denom,
            ),
        ] {
            assert!((analytic - fd).abs() < 1e-5 * (1.0 + fd.abs()));
        }
    }
    assert!(at_truth.pde_solves < fd_solves);
    // Equal contracts with different markets must not share a solve.
    let mut other = m.clone();
    other.spot *= 1.05;
    other.equity_surface.as_mut().unwrap().spot = other.spot;
    let other_candidate = shifted(&other, target_h, target_v);
    let mut distinct = rows;
    distinct[1].market = &other;
    distinct[1].quote.target = value(&c, &other_candidate, model, QuoteConvention::CleanPrice);
    let separate = calibrate_cb_panel_joint_with_hessian(
        &distinct,
        &CbPanelCalibrationConfig {
            prior_oas_shift: target_h,
            prior_vol_shift: target_v,
            ..config
        },
        CbCalibrationHessian::GaussNewton,
    )
    .unwrap();
    assert_eq!(separate.pde_solves, 4);
    let mut invalid_market = m.clone();
    invalid_market.valuation_date = invalid_market.valuation_date.add_days(1);
    let invalid = [CbPanelObservationRow {
        market: &invalid_market,
        ..rows[3]
    }];
    assert!(calibrate_cb_panel_joint(&invalid, &config).is_err());
}

#[test]
fn wave5_low_spot_recovery_boundary_and_ift_are_stable_at_zero_discount_plus_hazard() {
    let (c, mut m) = fixture(1000.0);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.2);
    let config = AfvPdeConfig {
        spot_nodes: 61,
        time_steps: 16,
        log_half_width: 0.3,
        smoothing_width: 0.0,
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        fallback_to_implicit: false,
        ..Default::default()
    };
    let diag = request(CbModel::AfvPde(config), false).diagnostics;
    let t = *c.event_grid.times.last().unwrap();
    let cash = c
        .events_on(*c.event_grid.dates.last().unwrap())
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon | EventKind::Redemption))
        .map(|e| e.cash_amount)
        .sum::<f64>();
    for a in [0.0_f64, 1e-10, -1e-10, 0.05] {
        let rate = a - 0.2;
        for (t, df) in m
            .discount_curve
            .times
            .iter()
            .zip(&mut m.discount_curve.discounts)
        {
            *df = (-rate * t).exp();
        }
        let ift = price_afv_pde_with_ift_greeks(&c, &m, &config, &diag).unwrap();
        let annuity = if a == 0.0 { t } else { -(-a * t).exp_m1() / a };
        let expected = (-a * t).exp() * cash + 8.0 * annuity;
        assert!((ift.pde_result.diagnostics.boundaries.lower_value - expected).abs() < 1e-10);
        for lane in 0..3 {
            let price = |shift: f64| {
                let mut bumped = m.clone();
                match lane {
                    0 => {
                        for (t, df) in bumped
                            .discount_curve
                            .times
                            .iter()
                            .zip(&mut bumped.discount_curve.discounts)
                        {
                            *df *= (-shift * t).exp();
                        }
                    }
                    1 => {
                        for h in &mut bumped.credit_curve.as_mut().unwrap().hazard_rates {
                            *h += shift;
                        }
                    }
                    _ => *bumped.credit_recovery.as_mut().unwrap() += shift,
                }
                price_afv_pde(&c, &bumped, &config, &diag)
                    .unwrap()
                    .total_price
            };
            let bump = 1e-5;
            let fd = (price(bump) - price(-bump)) / (2.0 * bump);
            let analytic = [ift.rho, ift.omicron_credit, ift.upsilon_recovery][lane];
            assert!(
                (analytic - fd).abs() < 2e-5,
                "a={a} lane={lane}: {analytic} vs {fd}"
            );
        }
    }
}

#[test]
fn wave5_event_rannacher_spatial_vanna_matches_log_spot_vega_fd_in_raw_fx_coordinates() {
    let (c, m) = fixture(11.0);
    let mut s = c.spec.spec.clone();
    s.conversion.window_start = s.maturity_date;
    let c = resolve_contract(s.validate().unwrap(), &c.calendar, c.valuation_date, None).unwrap();
    for fx in [false, true] {
        let mut m = m.clone();
        m.dividends.push(DiscreteDividend {
            date: c.valuation_date.add_days(150),
            amount: 0.1,
        });
        if fx {
            m.cross_currency = Some(CrossCurrencyTerms {
                fixed_fx_rate: 1.1,
                spot_fx_rate: 1.1,
                fx_volatility: 0.12,
                fx_equity_correlation: 0.3,
                foreign_interest_rate: 0.02,
                floating_fx_parity: true,
            });
        }
        let config = AfvPdeConfig {
            spot_nodes: 401,
            time_steps: 240,
            log_half_width: 2.0,
            smoothing_width: 0.0,
            scheme: AfvPdeScheme::CrankNicolsonRannacher,
            fallback_to_implicit: false,
            ..Default::default()
        };
        let diag = request(CbModel::AfvPde(config), false).diagnostics;
        let ift = price_afv_pde_with_ift_greeks(&c, &m, &config, &diag).unwrap();
        let dx = 2.0 * config.log_half_width / (config.spot_nodes - 1) as f64;
        let vega = |log_shift: f64| {
            let mut bumped = m.clone();
            bumped.spot *= log_shift.exp();
            bumped.equity_surface.as_mut().unwrap().spot = bumped.spot;
            let eps = 1e-5;
            let price = |vol_shift| {
                price_afv_pde(
                    &c,
                    &bumped.with_parallel_vol_shift(vol_shift).unwrap(),
                    &config,
                    &diag,
                )
                .unwrap()
                .total_price
            };
            (price(eps) - price(-eps)) / (2.0 * eps)
        };
        let fd = (vega(dx) - vega(-dx)) / (2.0 * dx * m.spot);
        assert!(ift.vanna.abs() > 0.01);
        assert!(
            (ift.vanna - fd).abs() < 1e-4,
            "fx={fx}: {} vs {fd}",
            ift.vanna
        );
    }
}

#[test]
fn wave6_copy_serde_dispatch_and_active_slv_vega() {
    fn is_copy<T: Copy>(_: T) {}
    let (mut c, m) = fixture(12.0);
    c.spec.spec.conversion.window_start = c.spec.spec.maturity_date;
    let lsmc = LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let hybrid = HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let compact = SlvLsmcCbConfig {
        v0: 0.09,
        kappa: 1.0,
        theta: 0.09,
        sigma_v: 0.15,
        rho: -0.4,
        mixing_fraction: 1.0,
        leverage_scale: 1.0,
        reference_volatility: 0.30,
        lsmc,
    };
    let slv = ql_models::CalibratedSlvModel {
        heston: ql_models::HestonParams {
            v0: compact.v0,
            kappa: compact.kappa,
            theta: compact.theta,
            sigma_v: compact.sigma_v,
            rho: compact.rho,
        },
        mixing_fraction: 1.0,
        slices: vec![ql_models::SlvLeverageSlice {
            time: 0.0,
            log_moneyness_grid: vec![0.0],
            leverage: vec![1.0],
        }],
    };
    for backend in [
        CbModel::HwHazardAmc {
            model: hybrid,
            lsmc,
        },
        CbModel::SlvLsmc(compact),
    ] {
        let req = request(backend, false);
        is_copy(backend);
        is_copy(req);
        let json = serde_json::to_string(&req).unwrap();
        assert_eq!(
            serde_json::from_str::<CbPricingRequest>(&json).unwrap(),
            req
        );
        let report = try_price_cb(&c, &m, &req).unwrap();
        let direct = match backend {
            CbModel::HwHazardAmc { model, lsmc } => {
                price_hybrid_amc_cb(&c, &m, &model, None, &lsmc).unwrap()
            }
            _ => price_lsmc_cb_with_slv(&c, &m, &lsmc, &slv).unwrap(),
        };
        assert_eq!(report.model_price, direct.total_price);
        assert_eq!(report.bond_floor, direct.bond_floor);
        let waterfall = decompose_cb_clause_attribution(&c, &m, &req).unwrap();
        assert_eq!(waterfall.total_model_price, report.model_price);
        assert_eq!(waterfall.downward_reset_value, 0.0);
        assert_eq!(waterfall.holder_put_value, 0.0);
        assert_eq!(waterfall.issuer_call_drag, 0.0);
        let mut bad = m.clone();
        bad.equity_smile = Some(EquityVolSmileSource::Flat(0.3));
        assert!(try_price_cb(&c, &bad, &req).is_err());
        assert!(matches!(
            evaluate_engine_capability(&c, &bad, &backend),
            ComputedEngineCapability::Unsupported { .. }
        ));
    }
    let req = request(CbModel::SlvLsmc(compact), true);
    let report = try_price_cb(&c, &m, &req).unwrap();
    let up = m.with_parallel_vol_shift(req.risk.vol_bump).unwrap();
    let down = m.with_parallel_vol_shift(-req.risk.vol_bump).unwrap();
    let fd = (try_price_cb(&c, &up, &request(req.model, false))
        .unwrap()
        .model_price
        - try_price_cb(&c, &down, &request(req.model, false))
            .unwrap()
            .model_price)
        / (2.0 * req.risk.vol_bump);
    assert!(report.greeks.vega > 1.0, "{}", report.greeks.vega);
    assert!((fd - report.greeks.vega).abs() < 1e-8);
    let adapted =
        price_resolved_with_calibrated_slv(&c, &m, &slv, 0.30, &lsmc, &req.risk, &req.diagnostics)
            .unwrap();
    assert_eq!(adapted.model_price, report.model_price);
    assert_eq!(adapted.greeks, report.greeks);
}

#[test]
fn wave6_implicit_zero_parallel_risks_and_contractual_recovery() {
    let (mut c, mut m) = fixture(12.0);
    c.spec.spec.default_terms.recovery_rate = 0.73;
    m.credit_recovery = None;
    let req = request(model(), true);
    let implicit = compute_extended_cb_greeks(&c, &m, &req).unwrap();
    let mut explicit = m.clone();
    explicit.credit_recovery = Some(0.73);
    let centered = compute_extended_cb_greeks(&c, &explicit, &req).unwrap();
    assert_eq!(implicit.upsilon_recovery, centered.upsilon_recovery);
    assert_eq!(
        evaluate_bucketed_credit_cs01(&c, &m, &req)
            .unwrap()
            .recovery_upsilon,
        centered.upsilon_recovery
    );
    explicit.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0],
        values: vec![0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let borrow = compute_extended_cb_greeks(&c, &explicit, &req).unwrap();
    assert_eq!(implicit.phi_dividend_borrow, borrow.phi_dividend_borrow);
    assert!(implicit.phi_dividend_borrow.abs() > 0.1);
    m.credit_curve = None;
    let absent = evaluate_bucketed_credit_cs01(&c, &m, &req).unwrap();
    assert!(absent.pillar_times.is_empty() && absent.key_rate_cs01.is_empty());
    assert!(
        (absent.parallel_cs01 - try_price_cb(&c, &m, &req).unwrap().greeks.cs01_per_bp()).abs()
            < 1e-10
    );
}

#[test]
fn wave6_sequential_residuals_all_use_the_final_parameter_pair() {
    let (c, m) = fixture(12.0);
    let backend = model();
    let p = try_price_cb(&c, &m, &request(backend, false))
        .unwrap()
        .model_price;
    let quotes = [
        quote(p, QuoteConvention::DirtyPrice),
        quote(p + 2.0, QuoteConvention::DirtyPrice),
        quote(0.015, QuoteConvention::Oas),
    ];
    let objective = CbCalibrationObjective {
        convention: QuoteConvention::DirtyPrice,
        oas_shift_mode: OasShiftMode::CreditOnly,
        ..Default::default()
    };
    assert!(matches!(
        CbCalibrator::joint_two_parameter(&c, &m, backend, &quotes, &objective),
        Err(CbPricingError::Solver(_))
    ));
    // Inconsistent quotes have a defined least-squares API, not an exact joint fit.
    let fitted = CbCalibrator::calibrate_cb_joint(&c, &m, backend, &quotes, &objective).unwrap();
    let final_market = shifted(&m, fitted.oas, fitted.volatility - 0.30);
    let final_price = try_price_cb(&c, &final_market, &request(backend, false))
        .unwrap()
        .model_price;
    assert!((fitted.residuals[0] - (final_price - p)).abs() < 1e-10);
    assert!((fitted.residuals[1] - (final_price - p - 2.0)).abs() < 1e-10);
    assert_eq!(fitted.residuals[2], fitted.oas - 0.015);
    assert!((fitted.residuals[0] - 1.0).abs() < 1e-5);
    let joint_quotes = [
        quote(0.0, QuoteConvention::Oas),
        quote(p, QuoteConvention::DirtyPrice),
    ];
    let alias =
        CbCalibrator::calibrate_cb_joint(&c, &m, backend, &joint_quotes, &objective).unwrap();
    assert_eq!(
        alias,
        CbCalibrator::calibrate_joint_oas_and_volatility_lm(
            &c,
            &m,
            backend,
            &joint_quotes,
            &objective
        )
        .unwrap()
    );
}

#[test]
fn wave6_theta_retains_the_borrow_origin_and_settles_terminal_cash() {
    let (c, mut m) = fixture(12.0);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 0.01, 0.05, 1.0],
        values: vec![0.0, 0.12, 0.02, 0.04],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let mut req = request(model(), true);
    req.risk.theta_days = 7.0;
    let theta = decompose_cb_theta(&c, &m, &req).unwrap();
    assert!(theta.shifted_model_price.is_finite());
    for days in [365.0, 400.0] {
        req.risk.theta_days = days;
        let report = try_price_cb(&c, &m, &req).unwrap();
        let decomposition = decompose_cb_theta(&c, &m, &req).unwrap();
        assert_eq!(decomposition.shifted_model_price, 0.0);
        assert_eq!(report.greeks.theta, -report.model_price / days);
        assert!(decomposition.crossed_coupon_cash > 100.0);
    }
}

#[test]
fn wave6_attribution_preserves_history_and_independent_principal_ratio() {
    let (mut c, m) = fixture(12.0);
    c.state.outstanding_principal = 65.0;
    c.state.conversion_ratio *= 0.72;
    c.state.principal_schedule = vec![(c.valuation_date.add_days(90), 40.0)];
    let req = request(model(), false);
    let report = decompose_cb_clause_attribution(&c, &m, &req).unwrap();
    assert_eq!(report.downward_reset_value, 0.0);
    assert_eq!(report.holder_put_value, 0.0);
    assert_eq!(report.issuer_call_drag, 0.0);
    assert_eq!(
        report.total_model_price,
        try_price_cb(&c, &m, &req).unwrap().model_price
    );
    let sum = report.risk_free_straight_bond
        + report.credit_default_drag
        + report.voluntary_conversion_value
        + report.holder_put_value
        + report.issuer_call_drag
        + report.downward_reset_value;
    assert!((sum - report.total_model_price).abs() < 1e-12);
    let mut debt = c.clone();
    debt.spec
        .spec
        .conversion
        .suspension_windows
        .push(ConversionSuspension {
            start_date: c.spec.spec.conversion.window_start,
            end_date: c.spec.spec.conversion.window_end,
        });
    assert!(
        (report.credit_risky_bond_floor - try_price_cb(&debt, &m, &req).unwrap().model_price).abs()
            < 1e-10
    );
}

#[test]
fn wave6_hybrid_and_slv_joint_calibrations_reprice_the_same_dispatcher() {
    let (mut c, m) = fixture(12.0);
    c.spec.spec.conversion.window_start = c.spec.spec.maturity_date;
    let lsmc = LsmcConfig {
        num_paths: 128,
        steps_per_year: 12,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let backends = [
        CbModel::HwHazardAmc {
            model: HwHazardCbModel {
                rate_volatility: 0.0,
                hazard_log_volatility: 0.0,
                ..Default::default()
            },
            lsmc,
        },
        CbModel::SlvLsmc(SlvLsmcCbConfig {
            v0: 0.09,
            kappa: 1.0,
            theta: 0.09,
            sigma_v: 0.1,
            rho: -0.3,
            mixing_fraction: 1.0,
            leverage_scale: 1.0,
            reference_volatility: 0.3,
            lsmc,
        }),
    ];
    for backend in backends {
        let target_market = shifted(&m, 0.002, 0.005);
        let target = try_price_cb(&c, &target_market, &request(backend, false))
            .unwrap()
            .model_price;
        let quotes = [
            quote(0.002, QuoteConvention::Oas),
            quote(target, QuoteConvention::DirtyPrice),
        ];
        let objective = CbCalibrationObjective {
            oas_shift_mode: OasShiftMode::CreditOnly,
            ..Default::default()
        };
        let fit = CbCalibrator::calibrate_cb_joint(&c, &m, backend, &quotes, &objective).unwrap();
        assert!(fit.converged, "{fit:?}");
        assert!((fit.oas - 0.002).abs() < 1e-8);
        assert!((fit.volatility - 0.305).abs() < 1e-6);
        let rows = [
            CbPanelObservationRow {
                contract: &c,
                market: &m,
                quote: quotes[0],
                quote_scale: 0.01,
            },
            CbPanelObservationRow {
                contract: &c,
                market: &m,
                quote: quotes[1],
                quote_scale: 1.0,
            },
        ];
        let panel = calibrate_cb_panel_joint(
            &rows,
            &CbPanelCalibrationConfig {
                model: backend,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(panel.converged, "{panel:?}");
        assert!((panel.volatility_shift - 0.005).abs() < 1e-6);
        assert!(panel.standardized_residuals.iter().all(|r| r.abs() < 1e-6));
    }
}
#[test]
fn wave6_borrow_roll_matches_the_remaining_exact_stock_carry() {
    let (mut c, mut m) = fixture(12.0);
    c.spec.spec.coupons.clear();
    c.coupons.clear();
    c.coupon_amounts.fill(0.0);
    c.event_book
        .events
        .retain(|e| !matches!(e.kind, EventKind::Coupon));
    m.credit_curve = None;
    m.credit_recovery = Some(0.0);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 0.01, 0.05, 1.0],
        values: vec![0.0, 0.12, 0.02, 0.04],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let req = CbPricingRequest {
        model: CbModel::TfLattice(TfLatticeConfig {
            steps_per_year: 48,
            include_convergence: false,
            mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
            ..Default::default()
        }),
        risk: RiskRequest {
            include_greeks: false,
            theta_days: 7.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let report = decompose_cb_theta(&c, &m, &req).unwrap();
    let t = 7.0 / 365.0;
    let maturity = *c.event_grid.times.last().unwrap();
    let expected = c.state.conversion_ratio
        * m.spot
        * (-m.average_borrow_rate(t, maturity) * (maturity - t)).exp();
    assert!(
        (report.shifted_model_price - expected).abs() < 1e-9,
        "{} vs {expected}",
        report.shifted_model_price
    );
}

fn w7_resolve_from(
    c: &ResolvedConvertibleBond,
    spec: ConvertibleBondSpec,
) -> ResolvedConvertibleBond {
    resolve_contract(
        spec.validate().unwrap(),
        &c.calendar,
        c.valuation_date,
        None,
    )
    .unwrap()
}
fn w7_cash_debt() -> (ResolvedConvertibleBond, ConvertibleMarketSnapshot) {
    let (c, mut m) = fixture(100.0);
    let mut s = c.spec.spec.clone();
    s.coupons.clear();
    s.conversion.suspension_windows = vec![ConversionSuspension {
        start_date: c.valuation_date,
        end_date: s.maturity_date,
    }];
    m.spot = 100.0;
    m.equity_surface.as_mut().unwrap().spot = 100.0;
    (w7_resolve_from(&c, s), m)
}
fn w7_afv_request(greeks: bool) -> CbPricingRequest {
    request(
        CbModel::AfvPde(AfvPdeConfig {
            spot_nodes: 61,
            time_steps: 80,
            smoothing_width: 0.0,
            ..Default::default()
        }),
        greeks,
    )
}

#[test]
fn w7_f13_signed_credit_greek_matches_positive_debt_hazard_sensitivity() {
    let (c, mut m) = w7_cash_debt();
    for (&t, d) in m
        .discount_curve
        .times
        .iter()
        .zip(&mut m.discount_curve.discounts)
    {
        *d = (-0.5 * t).exp();
    }
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.2);
    m.credit_recovery = Some(1.0);
    let result = compute_extended_cb_greeks(&c, &m, &w7_afv_request(true)).unwrap();
    assert!(result.base.cs01 > 0.0);
    assert!((result.omicron_credit - result.base.cs01).abs() < 1e-6);
}

#[test]
fn w7_f14_maturity_theta_is_per_day_and_ex_claim() {
    let (c, m) = fixture(10.0);
    let mut s = c.spec.spec.clone();
    s.coupons.clear();
    s.maturity_date = c.valuation_date.add_days(1);
    s.conversion.window_end = s.maturity_date;
    let c = w7_resolve_from(&c, s);
    let CbModel::AfvPde(cfg) = w7_afv_request(true).model else {
        unreachable!()
    };
    let ift = evaluate_afv_ift_cb_risk(&c, &m, &cfg, Some(1.0), &w7_afv_request(true).diagnostics)
        .unwrap();
    let fd = try_price_cb(&c, &m, &w7_afv_request(true)).unwrap();
    assert!((ift.valuation.greeks.theta + ift.valuation.model_price).abs() < 1e-10);
    assert!((ift.valuation.greeks.theta - fd.greeks.theta).abs() < 1e-10);
}

#[test]
fn w7_f15_cache_literals_preserve_numbers_escapes_and_unicode() {
    let (c, m) = fixture(10.0);
    let req = request(model(), false);
    for (a, b) in [
        ("X 1.0 Y", "X f64#3ff0000000000000 Y"),
        ("汉字 \\\" 1.0 '", "汉字 \\\" f64#3ff0000000000000 '"),
        ("-0.0", "0.0"),
    ] {
        let mut x = c.clone();
        let mut y = c.clone();
        x.state.event_version = EventLedgerVersion(a.into());
        y.state.event_version = EventLedgerVersion(b.into());
        assert_ne!(
            CbValuationCacheKey::from_inputs(&x, &m, &req),
            CbValuationCacheKey::from_inputs(&y, &m, &req)
        );
    }
    let mut x = m.clone();
    let mut y = m.clone();
    x.credit_recovery = Some(-0.0);
    y.credit_recovery = Some(0.0);
    assert_eq!(
        CbValuationCacheKey::from_inputs(&c, &x, &req),
        CbValuationCacheKey::from_inputs(&c, &y, &req)
    );
}

#[test]
fn w7_f16_f17_rank_precedes_convergence_and_quote_yield_is_a_yield() {
    let (c, m) = w7_cash_debt();
    let req = w7_afv_request(false);
    let price = try_price_cb(&c, &m, &req).unwrap().model_price;
    let q = quote(price, QuoteConvention::DirtyPrice);
    assert!(matches!(
        CbCalibrator::joint_two_parameter(
            &c,
            &m,
            req.model,
            &[q, q],
            &CbCalibrationObjective::default()
        ),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let CbModel::AfvPde(afv) = req.model else {
        unreachable!()
    };
    assert!(matches!(
        calibrate_afv_joint_vol_hazard_with_ift(
            &c,
            &m,
            price,
            price,
            &AfvIftJointCalibrationConfig {
                afv_config: afv,
                ..Default::default()
            }
        ),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let yield_value = model_quote_value(&c, 90.0, QuoteConvention::Yield);
    assert!(
        (yield_value
            - model_quote_value_with_market(&c, &m, 90.0, QuoteConvention::Yield).unwrap())
        .abs()
            < 1e-10
    );
    assert!((yield_value - 1.0 / 9.0).abs() < 1e-10);
    assert!(model_quote_value(&c, 90.0, QuoteConvention::Oas).is_nan());
    let (coupon, m) = fixture(10.0);
    assert!(
        (model_quote_value(&coupon, 97.0, QuoteConvention::Yield)
            - model_quote_value_with_market(&coupon, &m, 97.0, QuoteConvention::Yield).unwrap())
        .abs()
            < 1e-10
    );
}

#[test]
fn w7_f19_smooth_ad_small_width_is_finite_with_finite_derivatives() {
    let (c, mut m) = fixture(10.0);
    for spot in [1.0, 10.0, 100.0] {
        m.spot = spot;
        m.equity_surface.as_mut().unwrap().spot = spot;
        let r = smooth_ad_cb_greeks(&c, &m, 1e-5).unwrap();
        assert!(
            [
                r.approx_price,
                r.delta,
                r.vega,
                r.rho,
                r.omicron_credit,
                r.upsilon_recovery
            ]
            .iter()
            .all(|v| v.is_finite())
        );
    }
}

#[test]
fn w7_f20_par_exchange_does_not_amortize_to_fictitious_negative_exposure() {
    let (c, mut m) = w7_cash_debt();
    m.discount_curve.discounts.fill(1.0);
    m.credit_curve = None;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let xva = evaluate_cb_xva_exposure_profile(
        &c,
        &m,
        &CbXvaCounterpartySpec {
            counterparty_hazard_rate: 0.2,
            counterparty_lgd: 0.6,
            own_hazard_rate: 0.1,
            own_lgd: 0.6,
            funding_spread: 0.0,
            collateral_threshold: 0.0,
        },
        4,
        3,
    )
    .unwrap();
    assert!(
        xva.profile
            .iter()
            .all(|p| p.expected_positive_exposure.abs() < 1e-10
                && p.expected_negative_exposure.abs() < 1e-10),
        "{:?}",
        xva.profile
    );
    assert!(xva.cva.abs() < 1e-10 && xva.dva.abs() < 1e-10 && xva.fva.abs() < 1e-10);
}

#[test]
fn w7_f21_f22_surrogate_frozen_family_and_missing_credit_shocks() {
    let (c, mut m) = fixture(10.0);
    m.credit_curve = None;
    let p = CbScenarioPerturbation {
        spot_multiplier: 1.0,
        vol_shift: 0.0,
        rate_shift: 0.0,
        credit_spread_shift: 0.1,
    };
    let data =
        generate_cb_surrogate_dataset(&c, &m, &[p], model(), &request(model(), false).diagnostics)
            .unwrap();
    assert_eq!(data.records[0].hazard_rate_1y, 0.1);
    let scenarios = [0.9, 1.0, 1.1].map(|spot_multiplier| CbScenarioPerturbation {
        spot_multiplier,
        credit_spread_shift: 0.0,
        ..p
    });
    let data = generate_cb_surrogate_dataset(
        &c,
        &m,
        &scenarios,
        model(),
        &request(model(), false).diagnostics,
    )
    .unwrap();
    let surrogate =
        train_cb_chebyshev_surrogate(&data, &data.records, 1, 1e-8, 100.0, model()).unwrap();
    assert!(
        !price_cb_with_certified_surrogate(&surrogate, &c, &m, &request(model(), false))
            .unwrap()
            .fallback_triggered
    );
    for direction in 0..4 {
        let mut changed = m.clone();
        match direction {
            0 => {
                changed.borrow_curve = Some(CurveSnapshot {
                    times: vec![2.0],
                    values: vec![0.4],
                    extrapolation: CurveExtrapolation::FlatForward,
                })
            }
            1 => changed.dividends.push(DiscreteDividend {
                date: c.valuation_date.add_days(10),
                amount: 1.0,
            }),
            2 => changed.credit_recovery = Some(0.1),
            _ => changed.equity_smile = Some(EquityVolSmileSource::Flat(0.4)),
        }
        let result =
            price_cb_with_certified_surrogate(&surrogate, &c, &changed, &request(model(), false))
                .unwrap();
        assert!(result.fallback_triggered, "{direction}");
        assert_eq!(
            result.model_price,
            try_price_cb(&c, &changed, &request(model(), false))
                .unwrap()
                .model_price
        );
    }
}

#[test]
fn w7_f23_capital_structure_hedge_solves_both_equations() {
    let (c, m) = fixture(10.0);
    for elasticity in [0.0, 1.0, 3.0] {
        let r = evaluate_capital_structure_arbitrage_hedge(
            &c,
            &m,
            &w7_afv_request(true),
            &CapitalStructureArbSpec {
                cb_notional_units: 2.0,
                cds_running_spread_bps: 200.0,
                cds_risky_pv01: 3.0,
                cds_recovery_rate: 0.4,
                equity_credit_elasticity: elasticity,
                funding_rate_annual: 0.03,
                mode: CapitalStructureHedgeMode::DeltaAndJumpToDefaultNeutral,
            },
        )
        .unwrap();
        assert!(r.residual_spot_delta.abs() < 1e-10);
        assert!(r.residual_jump_to_default.abs() < 1e-10);
    }
}

#[test]
fn w7_f24_ascot_intrinsic_branch_uses_consistent_frozen_quote_delta() {
    let (c, m) = fixture(10.0);
    let spec = AscotTermSheetSpec {
        cb_market_dirty_price: 500.0,
        asset_swap_spread_bps: 100.0,
        equity_buyer_funding_spread_bps: 20.0,
        recall_penalty_amortization_power: 1.0,
        american_exercise_steps: 40,
    };
    let r = price_convertible_asset_swap_schedule(&c, &m, &spec).unwrap();
    assert!((r.model_ascot_american_option_value - r.intrinsic_ascot_option_value).abs() < 1e-10);
    assert_eq!(r.ascot_option_delta_per_unit, 0.0);
}

#[test]
fn w7_f28_willow_accrued_cash_scales_with_face() {
    let (c, m) = fixture_with_face(10.0, 1000.0);
    let r = price_willow_tree_cb(
        &c,
        &m,
        &WillowTreeConfig::default(),
        &request(model(), false).diagnostics,
    )
    .unwrap();
    let expected = accrued_interest_per_100(&c) * 10.0;
    assert!((r.total_price - r.clean_price - expected).abs() < 1e-10);
    assert!(expected > 0.0);
}

#[test]
fn w7_f29_suspended_legacy_ad_is_cash_debt() {
    let (c, mut m) = w7_cash_debt();
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().spot = 200.0;
    m.discount_curve.discounts.fill(1.0);
    m.credit_curve = None;
    let r = lattice_ad_cb_greeks(&c, &m, 40, 0.01).unwrap();
    assert!((r.total_price - 100.0).abs() < 1e-10);
    assert!(r.delta.abs() < 1e-10);
}

#[test]
fn w7_f30_future_action_reset_belongs_to_the_reset_attribution_leg() {
    let (c, mut m) = fixture(10.0);
    let mut s = c.spec.spec.clone();
    s.coupons.clear();
    s.conversion.window_start = s.maturity_date;
    s.corporate_actions.push(CorporateAction::DownwardReset {
        effective_date: c.valuation_date.add_days(10),
        new_price: 5.0,
        source_id: "w7-reset".into(),
    });
    let c = w7_resolve_from(&c, s);
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.01;
    m.credit_curve = None;
    m.discount_curve.discounts.fill(1.0);
    let r = decompose_cb_clause_attribution(&c, &m, &w7_afv_request(false)).unwrap();
    assert!(r.downward_reset_value > 90.0, "{}", r.downward_reset_value);
    assert!(
        r.voluntary_conversion_value < 2.0,
        "{}",
        r.voluntary_conversion_value
    );
}

fn w8_fit_config(
    parameters: Vec<JumpRiskParameter>,
    values: Vec<f64>,
    bounds: Vec<(f64, f64)>,
) -> JumpAfvCalibrationConfig {
    let n = parameters.len();
    JumpAfvCalibrationConfig {
        parameters,
        initial_values: values.clone(),
        bounds,
        scales: vec![1.0; n],
        prior_center: values,
        prior_precision: vec![1e-6; n],
        gradient_tolerance: 1e100,
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 61,
                time_steps: 24,
                smoothing_width: 0.0,
                ..Default::default()
            },
            diagnostics: DiagnosticsRequest {
                include_convergence: false,
                ..Default::default()
            },
            risk: RiskRequest {
                include_greeks: false,
                ..Default::default()
            },
            jump_nodes: 15,
            ..Default::default()
        },
        ..Default::default()
    }
}
#[test]
fn w8_k1_prepared_merton_jacobian_and_cash_lanes_match_the_same_box_map() {
    let (c, m) = fixture(12.0);
    let row = CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(100.0, QuoteConvention::DirtyPrice),
        quote_scale: 1.0,
    };
    let config = w8_fit_config(
        vec![
            JumpRiskParameter::FlatVolatility,
            JumpRiskParameter::ParallelRate,
            JumpRiskParameter::ParallelHazard,
            JumpRiskParameter::ParallelBorrow,
            JumpRiskParameter::Recovery,
            JumpRiskParameter::JumpIntensity,
            JumpRiskParameter::MertonMean,
            JumpRiskParameter::MertonStdDev,
        ],
        vec![0.27, 0.0, 0.0, 0.0, 0.4, 0.45, -0.12, 0.18],
        vec![
            (0.2, 0.4),
            (-0.01, 0.02),
            (-0.01, 0.03),
            (-0.02, 0.02),
            (0.0, 1.0),
            (0.0, 1.0),
            (-0.3, 0.1),
            (0.05, 0.3),
        ],
    );
    let base = calibrate_jump_afv_pide(&row, &config).unwrap();
    assert_eq!(base.primal_solves, 1);
    assert_eq!(base.data_jacobian_rank, 1);
    for lane in 0..config.parameters.len() {
        for eps in [1e-4, 1e-5] {
            let eval = |sign: f64| {
                let mut config = config.clone();
                config.initial_values[lane] += sign * eps;
                calibrate_jump_afv_pide(&row, &config).unwrap()
            };
            let up = eval(1.0);
            let down = eval(-1.0);
            let fd = (up.repriced_quotes[0] - down.repriced_quotes[0]) / (2.0 * eps);
            let cash = (up.cash_components[0] - down.cash_components[0]) / (2.0 * eps);
            assert!(
                (base.quote_jacobian[0][lane] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
                "lane={lane} AD={} FD={fd}",
                base.quote_jacobian[0][lane]
            );
            assert!(
                (base.cash_jacobian[0][lane] - cash).abs() < 1e-4 * (1.0 + cash.abs()),
                "cash lane={lane}"
            );
        }
    }
}
#[test]
fn w8_k1_frozen_kou_geometry_including_zero_side_mass() {
    let (c, m) = fixture(12.0);
    let row = CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(100.0, QuoteConvention::Yield),
        quote_scale: 0.01,
    };
    let mut cfg = w8_fit_config(
        vec![
            JumpRiskParameter::KouUpProbability,
            JumpRiskParameter::KouUpDecay,
            JumpRiskParameter::KouDownDecay,
        ],
        vec![0.3, 2.0, 3.0],
        vec![(0.0, 1.0), (1.2, 5.0), (0.5, 6.0)],
    );
    cfg.initial_model = CcbJumpModel::Kou {
        lambda: 0.5,
        p_up: 0.3,
        eta_up: 2.0,
        eta_down: 3.0,
    };
    for p in [0.0, 0.3, 1.0] {
        cfg.initial_values[0] = p;
        let base = calibrate_jump_afv_pide(&row, &cfg).unwrap();
        for lane in 0..3 {
            let eps = 1e-5;
            let mut low = cfg.clone();
            let mut high = cfg.clone();
            low.initial_values[lane] = (low.initial_values[lane] - eps).max(cfg.bounds[lane].0);
            high.initial_values[lane] = (high.initial_values[lane] + eps).min(cfg.bounds[lane].1);
            let down = calibrate_jump_afv_pide(&row, &low).unwrap();
            let up = calibrate_jump_afv_pide(&row, &high).unwrap();
            let fd = (up.repriced_quotes[0] - down.repriced_quotes[0])
                / (high.initial_values[lane] - low.initial_values[lane]);
            assert!(
                (base.quote_jacobian[0][lane] - fd).abs() < 2e-4 * (1.0 + fd.abs()),
                "p={p} lane={lane}"
            );
        }
    }
}
#[test]
fn w8_k1_rank_is_data_only_and_coordinate_boundaries_are_honest() {
    let (c, m) = fixture(12.0);
    let rows = [
        QuoteConvention::DirtyPrice,
        QuoteConvention::CleanPrice,
        QuoteConvention::Yield,
    ]
    .map(|convention| CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(
            if convention == QuoteConvention::Yield {
                0.03
            } else {
                100.0
            },
            convention,
        ),
        quote_scale: 1.0,
    });
    let mut cfg = w8_fit_config(
        vec![
            JumpRiskParameter::FlatVolatility,
            JumpRiskParameter::JumpIntensity,
        ],
        vec![0.3, 0.4],
        vec![(0.1, 0.6), (0.0, 1.0)],
    );
    let r = calibrate_cb_jump_panel_joint(&rows, &cfg).unwrap();
    assert_eq!(r.data_jacobian_rank, 1);
    assert!(r.prior_used);
    assert!(r.condition_number.is_infinite());
    cfg.prior_precision.fill(0.0);
    assert!(matches!(
        calibrate_cb_jump_panel_joint(&rows, &cfg),
        Err(CbPricingError::Solver(_))
    ));
    let mut zero = w8_fit_config(
        vec![
            JumpRiskParameter::JumpIntensity,
            JumpRiskParameter::MertonMean,
            JumpRiskParameter::MertonStdDev,
        ],
        vec![0.0, -0.1, 0.2],
        vec![(0.0, 1.0), (-0.3, 0.1), (0.0, 0.5)],
    );
    let r = calibrate_jump_afv_pide(&rows[0], &zero).unwrap();
    assert_eq!(r.data_jacobian_rank, 1);
    assert!(r.quote_jacobian[0][1].abs() < 1e-10 && r.quote_jacobian[0][2].abs() < 1e-10);
    assert!(r.active_bounds[0]);
    zero.parameters[2] = JumpRiskParameter::MertonMean;
    assert!(matches!(
        calibrate_jump_afv_pide(&rows[0], &zero),
        Err(CbPricingError::InvalidRequest(_))
    ));
}
#[test]
fn w8_k1_identifiable_panel_recovers_coordinates_and_preserves_row_order() {
    let contracts = [fixture(8.0), fixture(12.0), fixture(18.0)];
    let mut rows: Vec<_> = contracts
        .iter()
        .map(|(c, m)| CbPanelObservationRow {
            contract: c,
            market: m,
            quote: quote(100.0, QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        })
        .collect();
    let mut cfg = w8_fit_config(
        vec![
            JumpRiskParameter::FlatVolatility,
            JumpRiskParameter::JumpIntensity,
        ],
        vec![0.29, 0.6],
        vec![(0.1, 0.6), (0.0, 1.0)],
    );
    let truth = calibrate_cb_jump_panel_joint(&rows, &cfg).unwrap();
    for (row, target) in rows.iter_mut().zip(truth.repriced_quotes) {
        row.quote.target = target;
    }
    cfg.prior_precision.fill(0.0);
    cfg.initial_values = vec![0.22, 0.2];
    cfg.gradient_tolerance = 1e-7;
    cfg.max_iterations = 80;
    let fit = calibrate_cb_jump_panel_joint(&rows, &cfg).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert_eq!(fit.data_jacobian_rank, 2);
    assert!((fit.physical_values[0] - 0.29).abs() < 1e-6);
    assert!((fit.physical_values[1] - 0.6).abs() < 1e-5);
    assert!(fit.standardized_residuals.iter().all(|r| r.abs() < 1e-6));
    assert_eq!(fit.primal_solves % rows.len(), 0);
    rows.reverse();
    let reverse = calibrate_cb_jump_panel_joint(&rows, &cfg).unwrap();
    for j in 0..2 {
        assert!((reverse.physical_values[j] - fit.physical_values[j]).abs() < 1e-10);
    }
    let mut expected = fit.repriced_quotes.clone();
    expected.reverse();
    assert_eq!(expected, reverse.repriced_quotes);
    cfg.validate_refinement = true;
    let validated = calibrate_cb_jump_panel_joint(&rows, &cfg).unwrap();
    assert_eq!(validated.validation_solves, 6);
    assert_eq!(validated.primal_solves, reverse.primal_solves + 6);
    assert!(
        validated
            .refinement_price_changes
            .iter()
            .all(|x| x.is_finite())
    );
}
#[test]
fn w8_k1_scalar_inversion_and_native_oas_have_explicit_reference_semantics() {
    let (c, m) = fixture(12.0);
    let mut row = CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(100.0, QuoteConvention::DirtyPrice),
        quote_scale: 1.0,
    };
    let mut cfg = w8_fit_config(
        vec![JumpRiskParameter::JumpIntensity],
        vec![0.6],
        vec![(0.0, 1.0)],
    );
    row.quote.target = calibrate_jump_afv_pide(&row, &cfg).unwrap().repriced_quotes[0];
    cfg.initial_values[0] = 0.2;
    cfg.prior_precision[0] = 0.0;
    cfg.gradient_tolerance = 1e-8;
    let r = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    assert!(r.converged);
    assert!((r.physical_values[0] - 0.6).abs() < 1e-6);
    row.quote.convention = QuoteConvention::Oas;
    row.quote.target = 0.0;
    cfg.gradient_tolerance = 1e100;
    assert!(matches!(
        calibrate_jump_afv_pide(&row, &cfg),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    cfg.oas_reference = Some(JumpOasReference {
        model: cfg.initial_model,
        shift_mode: OasShiftMode::ParallelRatesAndCredit,
        bracket: (-0.1, 0.5),
    });
    let r = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    assert!(r.repriced_quotes[0].is_finite());
    assert!(r.primal_solves > 2);
}
#[test]
fn w8_f11_zero_hazard_lr_includes_recovery_and_none_equals_zero() {
    let (c, mut m) = w7_cash_debt();
    m.discount_curve.discounts.fill(1.0);
    let cfg = LsmcConfig {
        num_paths: 256,
        steps_per_year: 12,
        ..Default::default()
    };
    let t = (c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0;
    for recovery in [0.0, 0.4, 1.0] {
        m.credit_curve = None;
        m.credit_recovery = Some(recovery);
        let none =
            evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default()).unwrap();
        m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
            c.valuation_date,
            vec![0.5, 1.0],
            vec![0.0, 0.0],
        ));
        let zero =
            evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default()).unwrap();
        let oracle = 1e-4 * 100.0 * (recovery - 1.0) * t;
        assert!(
            (none.lr_cs01 - oracle).abs() < 1e-12,
            "{} {oracle}",
            none.lr_cs01
        );
        assert_eq!(none.lr_cs01, zero.lr_cs01);
        assert_eq!(none.bump_cs01, zero.bump_cs01);
    }
}

#[test]
fn w8_f11_weak_credit_risk_uses_discounted_future_cash_and_stopping_exposure() {
    let (c, mut m) = w7_cash_debt();
    m.credit_curve = None;
    m.credit_recovery = Some(0.4);
    let mut s = c.spec.spec.clone();
    let date = c.valuation_date.add_days(60);
    s.maturity_date = date;
    s.conversion.window_end = date;
    s.conversion.suspension_windows[0].end_date = date;
    s.coupons = vec![CouponPeriod {
        start_date: c.valuation_date,
        end_date: date,
        payment_date: date,
        kind: CouponKind::Fixed { rate: 0.05 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    }];
    let c = w7_resolve_from(&c, s);
    let cfg = LsmcConfig {
        num_paths: 512,
        steps_per_year: 12,
        ..Default::default()
    };
    let a = evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(
        &c,
        &m,
        &cfg,
        &DiagnosticsRequest::default(),
        1e-3,
    )
    .unwrap();
    let b = evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(
        &c,
        &m,
        &cfg,
        &DiagnosticsRequest::default(),
        1e-4,
    )
    .unwrap();
    assert_eq!(a.lr_cs01, b.lr_cs01);
    assert!(a.lr_cs01 < 0.0);
    m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        c.valuation_date,
        vec![0.05, 1.0],
        vec![0.0, 0.2],
    ));
    let mixed =
        evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &DiagnosticsRequest::default()).unwrap();
    assert!(mixed.lr_cs01.is_finite() && mixed.lr_cs01 < 0.0);
    let mut s = c.spec.spec.clone();
    s.holder_puts.push(HolderPutWindow {
        start_date: c.valuation_date,
        end_date: c.valuation_date,
        price: 120.0,
        notice_days: 0,
        clean_price: false,
        trigger: None,
    });
    let stopped = w7_resolve_from(&c, s);
    let p = evaluate_lsmc_pathwise_lr_greeks(&stopped, &m, &cfg, &DiagnosticsRequest::default())
        .unwrap();
    assert_eq!(p.lr_cs01, 0.0);
    assert!((p.base_price - 120.0).abs() < 1e-10);
}

#[test]
fn w8_k1_prepared_geometry_is_continuous_across_the_adaptive_support_ceiling() {
    let (c, mut m) = fixture(100.0);
    m.spot = 100.0;
    m.equity_surface.as_mut().unwrap().spot = 100.0;
    let threshold = 0.1 / (3.0 / 24.0_f64).sqrt();
    let mut cfg = w8_fit_config(
        vec![JumpRiskParameter::FlatVolatility],
        vec![threshold],
        vec![(0.25, 0.35)],
    );
    cfg.initial_model = CcbJumpModel::Merton {
        lambda: 0.37,
        mu_j: -0.13,
        sigma_j: 0.19,
    };
    cfg.pide.afv.log_half_width = 3.0;
    cfg.pide.afv.mandatory_terms = Some(MandatoryConversionTerms::Percs { cap_price: 110.0 });
    let row = CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(100.0, QuoteConvention::DirtyPrice),
        quote_scale: 1.0,
    };
    let base = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    let eps = 1e-7;
    cfg.initial_values[0] = threshold - eps;
    let low = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    cfg.initial_values[0] = threshold + eps;
    let high = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    assert!((high.repriced_quotes[0] - low.repriced_quotes[0]).abs() < 1e-4);
    let fd = (high.repriced_quotes[0] - low.repriced_quotes[0]) / (2.0 * eps);
    assert!((fd - base.quote_jacobian[0][0]).abs() < 1e-5);
    cfg.pide.diagnostics.include_convergence = true;
    let validated = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    assert_eq!(validated.adaptive_validation_prices.len(), 1);
    assert!(validated.validation_solves >= 2);
    assert_eq!(validated.primal_solves, 1 + validated.validation_solves);
}

fn w9_delivery_row_fixture(
    days: i32,
    lag: u32,
) -> (ResolvedConvertibleBond, ConvertibleMarketSnapshot) {
    let (c, mut m) = fixture(100.0);
    let mut s = c.spec.spec.clone();
    s.coupons.clear();
    s.maturity_date = c.valuation_date.add_days(days);
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.conversion_settlement.settlement_lag_days = lag;
    let c = resolve_contract(s.validate().unwrap(), &c.calendar, c.valuation_date, None).unwrap();
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.discount_curve.discounts.fill(1.0);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![1.0],
        values: vec![0.02],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    (c, m)
}
#[test]
fn w9_k1_two_spread_log_linear_oracle_rank_and_inverse_quotes() {
    use ccb::calibration::*;
    let (a, ma) = w9_delivery_row_fixture(2, 2);
    let (b, mb) = w9_delivery_row_fixture(7, 2);
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let spreads = DeliverySpreads {
        include_pending_share_oas: true,
        ..Default::default()
    };
    let loadings = [
        DeliveryParameterLoading {
            column: 0,
            parameter: DeliveryFitParameter::LiquidityOas,
            coefficient: 1.0,
        },
        DeliveryParameterLoading {
            column: 1,
            parameter: DeliveryFitParameter::DeliveryBorrow,
            coefficient: 1.0,
        },
    ];
    let z = -0.01;
    let borrow = 0.07;
    let target = |c: &ResolvedConvertibleBond| {
        let delivery =
            resolve_conversion_delivery(c, c.spec.spec.maturity_date, 1.0, 200.0, &policy).unwrap();
        let t = (delivery.settlement_date - c.valuation_date) as f64 / 365.0;
        let lag = (delivery.settlement_date - delivery.election_date) as f64 / 365.0;
        (200.0 * (-(0.02 + z) * t - borrow * lag).exp(), t, lag)
    };
    let (pa, ta, la) = target(&a);
    let (pb, tb, lb) = target(&b);
    let row = |contract, market, target| CbDeliveryPanelRow {
        contract,
        market,
        jumps: None,
        delivery: &policy,
        clauses: &clauses,
        claim: DeliveryPanelClaim::LiveConvertible,
        quote: DeliveryFitQuote::CashPerPosition {
            target,
            weight: 1.0,
            scale: 1.0,
        },
        spreads,
        loadings: &loadings,
        oas_reference: None,
    };
    let rows = [row(&a, &ma, pa), row(&b, &mb, pb)];
    let mut config = CbDeliveryOasBorrowConfig {
        initial: [0.0; 2],
        bounds: [(-0.1, 0.2); 2],
        gradient_tolerance: 1e-10,
        ..Default::default()
    };
    config.pide.afv.spot_nodes = 15;
    config.pide.afv.time_steps = 8;
    config.pide.afv.smoothing_width = 0.0;
    config.pide.risk.include_greeks = false;
    let fit = solve_cb_delivery_oas_and_implied_borrow(&rows, &config).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert!(fit.identifiable);
    assert_eq!(fit.effective_rank, 2);
    assert!((fit.liquidity_oas - z).abs() < 1e-7, "{fit:?}");
    assert!((fit.implied_delivery_borrow - borrow).abs() < 1e-7);
    let jac = [[-pa * ta, -pa * la], [-pb * tb, -pb * lb]];
    let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
    let inverse = [
        [jac[1][1] / det, -jac[1][0] / det],
        [-jac[0][1] / det, jac[0][0] / det],
    ];
    let sensitivity = fit.quote_sensitivities.unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((sensitivity[i][j] - inverse[i][j]).abs() < 1e-6);
        }
    }
    assert!(matches!(
        solve_cb_delivery_oas_and_implied_borrow(&rows[..1], &config),
        Err(CbPricingError::InvalidInput(_))
    ));
    assert!(solve_cb_delivery_oas_and_implied_borrow(&[rows[0], rows[0]], &config).is_err());
    let reverse = solve_cb_delivery_oas_and_implied_borrow(&[rows[1], rows[0]], &config).unwrap();
    assert!((reverse.liquidity_oas - z).abs() < 1e-7);
    config.fixed[1] = Some(borrow);
    let fixed = solve_cb_delivery_oas_and_implied_borrow(&rows[..1], &config).unwrap();
    assert!(fixed.converged);
    assert!((fixed.liquidity_oas - z).abs() < 1e-7);
    config.fixed = [Some(z), Some(borrow)];
    assert!(
        solve_cb_delivery_oas_and_implied_borrow(&rows, &config)
            .unwrap()
            .converged
    );
    let (zero, mzero) = w9_delivery_row_fixture(2, 0);
    let (pzero, _, _) = target(&zero);
    config.fixed = [None; 2];
    assert!(
        solve_cb_delivery_oas_and_implied_borrow(&[row(&zero, &mzero, pzero), rows[0]], &config)
            .is_ok()
    );
    assert!(
        solve_cb_delivery_oas_and_implied_borrow(&[row(&zero, &mzero, pzero)], &config).is_err()
    );
    let regularized = calibrate_cb_delivery_clause_panel_joint(
        &rows[..1],
        &CbDeliveryCalibrationConfig {
            initial_shifts: vec![z, borrow],
            bounds: config.bounds.to_vec(),
            scales: vec![1.0; 2],
            prior_center: vec![z, borrow],
            prior_precision: vec![0.0, 1.0],
            pide: config.pide,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(regularized.converged);
    assert!(!regularized.identifiable);
    assert_eq!(regularized.effective_rank, 1);
    assert!(regularized.prior_used);
}

#[test]
fn w9_f08_jump_condition_is_full_scaled_spectral_ratio() {
    use ccb::calibration::*;
    let (c, mut a) = fixture(10.0);
    let mut b = a.clone();
    a.spot = 10.0;
    b.spot = 10.01;
    b.equity_surface.as_mut().unwrap().spot = b.spot;
    let rows = [
        CbPanelObservationRow {
            contract: &c,
            market: &a,
            quote: quote(110.0, QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        },
        CbPanelObservationRow {
            contract: &c,
            market: &b,
            quote: quote(110.0, QuoteConvention::DirtyPrice),
            quote_scale: 1.0,
        },
    ];
    let mut config = JumpAfvCalibrationConfig {
        parameters: vec![
            JumpRiskParameter::FlatVolatility,
            JumpRiskParameter::ParallelHazard,
        ],
        initial_values: vec![0.3, 0.0],
        bounds: vec![(0.1, 0.5), (-0.01, 0.1)],
        scales: vec![1.0, 16.2],
        prior_center: vec![0.3, 0.0],
        prior_precision: vec![0.0; 2],
        gradient_tolerance: 1e10,
        ..Default::default()
    };
    config.pide.afv.spot_nodes = 31;
    config.pide.afv.time_steps = 16;
    let fit = calibrate_cb_jump_panel_joint(&rows, &config).unwrap();
    let j = &fit.quote_jacobian;
    let a = j[0][0];
    let b = j[0][1] * 16.2;
    let c = j[1][0];
    let d = j[1][1] * 16.2;
    let trace = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let expected = (trace + (trace * trace - 4.0 * det * det).sqrt()) / (2.0 * det);
    assert!(
        (fit.condition_number / expected - 1.0).abs() < 1e-8,
        "{} {expected}",
        fit.condition_number
    );
}

#[test]
fn w9_k1_frozen_pending_basis_cash_recovery_and_fixed_geometry_derivatives() {
    use ccb::calibration::*;
    let (c, mut m) = w9_delivery_row_fixture(2, 2);
    for (t, d) in m
        .discount_curve
        .times
        .iter()
        .zip(&mut m.discount_curve.discounts)
    {
        *d = (-0.03 * t).exp();
    }
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.12);
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.35),
        adjust_elected_shares_for_corporate_actions: true,
    };
    let claim = ResolvedConversionDelivery {
        election_date: c.valuation_date,
        settlement_date: c.valuation_date.add_days(6),
        shares: 1.0,
        fixed_cash: 10.0,
        election_value_for_recovery: 210.0,
    };
    let spreads = DeliverySpreads {
        liquidity_oas: 0.04,
        pending_borrow_shift: 0.07,
        include_pending_share_oas: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let parameters = [
        DeliveryFitParameter::LiquidityOas,
        DeliveryFitParameter::DeliveryBorrow,
        DeliveryFitParameter::PendingRecovery,
        DeliveryFitParameter::Market(JumpRiskParameter::ParallelHazard),
        DeliveryFitParameter::Market(JumpRiskParameter::ParallelRate),
    ];
    let loadings: Vec<_> = parameters
        .iter()
        .enumerate()
        .map(|(column, &parameter)| DeliveryParameterLoading {
            column,
            parameter,
            coefficient: 1.0,
        })
        .collect();
    let dt = 6.0 / 365.0_f64;
    let rate = 0.03 + 0.12 + 0.04;
    let df = (-rate * dt).exp();
    let annuity = -(-rate * dt).exp_m1() / rate;
    let annuity_derivative = (dt * df - annuity) / rate;
    let share = 200.0 * (-(0.02 + 0.07 + 0.04) * dt).exp();
    let cash = 10.0 * df + 0.35 * 210.0 * 0.12 * annuity;
    let target = share + cash;
    let row = CbDeliveryPanelRow {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &policy,
        clauses: &clauses,
        claim: DeliveryPanelClaim::FrozenDelivery(&claim),
        quote: DeliveryFitQuote::CashPerPosition {
            target,
            weight: 1.0,
            scale: 1.0,
        },
        spreads,
        loadings: &loadings,
        oas_reference: None,
    };
    let mut cfg = CbDeliveryCalibrationConfig {
        initial_shifts: vec![0.0; 5],
        bounds: vec![(-0.01, 0.01); 5],
        scales: vec![1.0; 5],
        prior_center: vec![0.0; 5],
        prior_precision: vec![1.0; 5],
        gradient_tolerance: 1e10,
        ..Default::default()
    };
    cfg.pide.afv.spot_nodes = 15;
    cfg.pide.afv.time_steps = 8;
    cfg.pide.afv.smoothing_width = 0.0;
    cfg.pide.risk.include_greeks = false;
    let r = calibrate_cb_delivery_clause_panel_joint(&[row], &cfg).unwrap();
    assert!((r.model_quotes[0] - target).abs() < 1e-9);
    assert!((r.cash_components[0] - cash).abs() < 1e-9);
    let expected = [
        -dt * (share + 10.0 * df) + 0.35 * 210.0 * 0.12 * annuity_derivative,
        -dt * share,
        210.0 * 0.12 * annuity,
        -dt * 10.0 * df + 0.35 * 210.0 * (annuity + 0.12 * annuity_derivative),
        -dt * 10.0 * df + 0.35 * 210.0 * 0.12 * annuity_derivative,
    ];
    for j in 0..5 {
        assert!(
            (r.quote_jacobian[0][j] - expected[j]).abs() < 1e-8,
            "{j}: {:?} {expected:?}",
            r.quote_jacobian
        );
        for epsilon in [1e-4, 1e-5, 1e-6] {
            let mut up = cfg.clone();
            let mut down = cfg.clone();
            up.initial_shifts[j] = epsilon;
            down.initial_shifts[j] = -epsilon;
            let high = calibrate_cb_delivery_clause_panel_joint(&[row], &up).unwrap();
            let low = calibrate_cb_delivery_clause_panel_joint(&[row], &down).unwrap();
            assert!(
                ((high.model_quotes[0] - low.model_quotes[0]) / (2.0 * epsilon)
                    - r.quote_jacobian[0][j])
                    .abs()
                    < 1e-6
            );
            assert!(
                ((high.cash_components[0] - low.cash_components[0]) / (2.0 * epsilon)
                    - r.cash_jacobian[0][j])
                    .abs()
                    < 1e-6
            );
        }
    }
    assert_eq!(r.effective_rank, 1);
    assert!(!r.identifiable);
    assert!(r.primal_rollbacks > 0 && r.transport_steps > 0);
    let excluded = CbDeliveryPanelRow {
        spreads: DeliverySpreads {
            include_pending_share_oas: false,
            ..spreads
        },
        ..row
    };
    let r = calibrate_cb_delivery_clause_panel_joint(&[excluded], &cfg).unwrap();
    assert!((r.quote_jacobian[0][0] - expected[4]).abs() < 1e-8);
    let mut bad = cfg.clone();
    bad.prior_precision.fill(0.0);
    assert!(calibrate_cb_delivery_clause_panel_joint(&[row], &bad).is_err());
    bad = cfg;
    bad.pide.afv.max_working_cells = 10;
    assert!(matches!(
        calibrate_cb_delivery_clause_panel_joint(&[row], &bad),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w9_k1_native_reference_oas_and_loading_domain_guards() {
    use ccb::calibration::*;
    let (c, m) = w9_delivery_row_fixture(2, 2);
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let spreads = DeliverySpreads {
        include_pending_share_oas: true,
        ..Default::default()
    };
    let loadings = [DeliveryParameterLoading {
        column: 0,
        parameter: DeliveryFitParameter::LiquidityOas,
        coefficient: 1.0,
    }];
    let row = CbDeliveryPanelRow {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &policy,
        clauses: &clauses,
        claim: DeliveryPanelClaim::LiveConvertible,
        quote: DeliveryFitQuote::Bond {
            quote: quote(-0.01, QuoteConvention::Oas),
            scale: 1.0,
        },
        spreads,
        loadings: &loadings,
        oas_reference: Some(DeliveryOasReference {
            market: &m,
            jumps: None,
            spreads,
            bracket: (-0.1, 0.2),
        }),
    };
    let mut cfg = CbDeliveryCalibrationConfig {
        initial_shifts: vec![0.0],
        bounds: vec![(-0.05, 0.1)],
        gradient_tolerance: 1e-9,
        ..Default::default()
    };
    cfg.pide.afv.spot_nodes = 15;
    cfg.pide.afv.time_steps = 8;
    cfg.pide.afv.smoothing_width = 0.0;
    let fit = calibrate_cb_delivery_clause_panel_joint(&[row], &cfg).unwrap();
    assert!(fit.converged, "{fit:?}");
    assert!((fit.fitted_shifts[0] + 0.01).abs() < 1e-7);
    assert!((fit.quote_jacobian[0][0] - 1.0).abs() < 1e-7);
    assert!(fit.primal_rollbacks > 10);
    assert!(
        calibrate_cb_delivery_clause_panel_joint(
            &[CbDeliveryPanelRow {
                oas_reference: None,
                ..row
            }],
            &cfg
        )
        .is_err()
    );
    let invalid = [DeliveryParameterLoading {
        column: 2,
        ..loadings[0]
    }];
    assert!(matches!(
        calibrate_cb_delivery_clause_panel_joint(
            &[CbDeliveryPanelRow {
                loadings: &invalid,
                ..row
            }],
            &cfg
        ),
        Err(CbPricingError::InvalidInput(_))
    ));
    let (mut c, mut m) = w9_delivery_row_fixture(2, 0);
    c.spec.spec.default_terms.accrued_coupon = false;
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.001);
    let cancel = [
        DeliveryParameterLoading {
            column: 0,
            parameter: DeliveryFitParameter::Market(JumpRiskParameter::ParallelHazard),
            coefficient: 1.0,
        },
        DeliveryParameterLoading {
            column: 0,
            parameter: DeliveryFitParameter::Market(JumpRiskParameter::HazardPillar(0)),
            coefficient: -1.0,
        },
    ];
    // Other pillars still move, so a box entering a negative hazard must reject.
    let bad = CbDeliveryPanelRow {
        contract: &c,
        market: &m,
        loadings: &cancel,
        quote: DeliveryFitQuote::CashPerPosition {
            target: 200.0,
            weight: 1.0,
            scale: 1.0,
        },
        ..row
    };
    assert!(calibrate_cb_delivery_clause_panel_joint(&[bad], &cfg).is_err());
}

#[test]
fn w10_k1_three_spread_identification_native_inverse_and_loading_order() {
    use ccb::calibration::*;
    let (base, mut m) = fixture(100.0);
    let today = base.valuation_date;
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.credit_curve = None;
    m.credit_recovery = Some(0.0);
    for (t, d) in m
        .discount_curve
        .times
        .iter()
        .zip(&mut m.discount_curve.discounts)
    {
        *d = (-0.04 * t).exp();
    }
    let foreign = ql_curves::DiscountCurve::new(today, vec![2.0], vec![(-0.025_f64 * 2.0).exp()]);
    let carry = CurveSnapshot {
        times: vec![2.0],
        values: vec![0.015],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 5,
        secondary_nodes: 5,
        time_steps: 8,
        axis_volatility_caps: [0.0; 2],
        ..Default::default()
    };
    let terms = [ResolvedHConversionTerms {
        effective_date: today,
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let contracts: Vec<_> = [180, 180, 180]
        .into_iter()
        .enumerate()
        .map(|(i, days)| {
            let mut s = base.spec.spec.clone();
            s.face_per_unit = if i == 1 { 250.0 } else { 100.0 };
            s.conversion.initial_ratio = s.face_per_unit / s.conversion.initial_price;
            s.coupons.clear();
            s.maturity_date = today.add_days(days);
            s.conversion.window_start = s.maturity_date;
            s.conversion.window_end = s.maturity_date;
            s.conversion.mandatory_conversion_date = Some(s.maturity_date);
            resolve_contract(s.validate().unwrap(), &base.calendar, today, None).unwrap()
        })
        .collect();
    let schedules: Vec<_> = [(180, 216), (180, 216), (180, 252)]
        .into_iter()
        .map(|(e, d)| ResolvedHybridDeliverySchedule {
            route: StockConnectRoute::Local,
            dates: vec![ResolvedDeliveryDates {
                election_date: today.add_days(e),
                share_delivery_date: today.add_days(d),
                first_sellable_date: today.add_days(d),
                cash_settlement_date: today.add_days(d),
            }],
        })
        .collect();
    let configs: Vec<_> = (0..3)
        .map(|i| AhDeliveryConfig {
            h_spot_hkd: 200.0,
            h_volatility: 0.0,
            h_carry_curve: &carry,
            hkd_discount_curve: &foreign,
            fx_spot_cny_per_hkd: 1.2,
            fx_volatility: 0.0,
            correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            h_conversion_terms: &terms,
            h_corporate_actions: &[],
            choice: AhDualConversionChoice::HOnly,
            h_fx_settlement: if i == 1 {
                DeliveryFxSettlement::ElectionSpotLocked
            } else {
                DeliveryFxSettlement::DeliveryDateFx
            },
            a_schedule: &schedules[i],
            h_schedule: &schedules[i],
            a_delivery: &policy,
            h_delivery: &policy,
            spreads: DeliverySpreads {
                include_pending_share_oas: true,
                ..Default::default()
            },
            h_delivery_borrow: 0.0,
            numerics: &numerics,
        })
        .collect();
    let loadings = [
        HybridDeliveryParameterLoading {
            column: 0,
            parameter: HybridDeliveryFitParameter::FxFundingBasis,
            coefficient: 1.0,
        },
        HybridDeliveryParameterLoading {
            column: 1,
            parameter: HybridDeliveryFitParameter::HDeliveryBorrow,
            coefficient: 1.0,
        },
        HybridDeliveryParameterLoading {
            column: 2,
            parameter: HybridDeliveryFitParameter::LiquidityOas,
            coefficient: 1.0,
        },
    ];
    let durations: [[f64; 3]; 3] = [
        [0.0, 36.0 / 365.0, 216.0 / 365.0],
        [36.0 / 365.0, 36.0 / 365.0, 216.0 / 365.0],
        [0.0, 72.0 / 365.0, 252.0 / 365.0],
    ];
    let rows: Vec<_> = (0..3)
        .map(|i| {
            let [basis, lag, d] = durations[i];
            let target = 240.0
                * (-0.015 * d - 0.04 * lag - 0.008 * d - (0.04 - 0.025 + 0.012) * basis).exp();
            CbHybridDeliveryPanelRow {
                contract: &contracts[i],
                market: &m,
                model: HybridDeliveryPanelModel::Ah {
                    config: &configs[i],
                },
                clauses: &clauses,
                quote: DeliveryFitQuote::CashPerPosition {
                    target,
                    weight: 1.0,
                    scale: 1.0,
                },
                loadings: &loadings,
                oas_reference: None,
            }
        })
        .collect();
    let cfg = CbHybridDeliveryDecompositionConfig {
        bounds: [(-0.05, 0.1); 3],
        ..Default::default()
    };
    let fit = solve_cb_delivery_fx_basis_h_borrow_and_oas(&rows, &cfg).unwrap();
    assert!(fit.fit.converged, "{:?}", fit.fit);
    for (x, y) in fit.fit.fitted_shifts.iter().zip([0.012, 0.04, 0.008]) {
        assert!((x - y).abs() < 1e-8, "{x} {y}");
    }
    let inverse = fit
        .quote_sensitivities
        .as_ref()
        .expect("smooth exact native inverse");
    for i in 0..3 {
        for j in 0..3 {
            let oracle = -fit.fit.model_quotes[i] * durations[i][j];
            assert!((fit.fit.quote_jacobian[i][j] - oracle).abs() < 1e-8);
            let product: f64 = (0..3)
                .map(|k| fit.fit.quote_jacobian[i][k] * inverse[j][k])
                .sum();
            assert!((product - f64::from(i == j)).abs() < 1e-9);
        }
    }
    assert!(
        solve_cb_delivery_fx_basis_h_borrow_and_oas(&[rows[0], rows[0], rows[2]], &cfg).is_err()
    );
    let fixed = solve_cb_delivery_fx_basis_h_borrow_and_oas(
        &[rows[0], rows[2]],
        &CbHybridDeliveryDecompositionConfig {
            fixed: [Some(0.012), None, None],
            ..cfg.clone()
        },
    )
    .unwrap();
    assert!(
        fixed
            .quote_sensitivities
            .unwrap()
            .iter()
            .all(|v| v[0] == 0.0)
    );
    let reversed =
        solve_cb_delivery_fx_basis_h_borrow_and_oas(&[rows[2], rows[1], rows[0]], &cfg).unwrap();
    for (x, y) in fit
        .fit
        .fitted_shifts
        .iter()
        .zip(&reversed.fit.fitted_shifts)
    {
        assert!((x - y).abs() < 1e-10);
    }
    // Unit changes leave the normalized inverse and rank unchanged.
    let scale = 1e12;
    let scaled = [
        HybridDeliveryParameterLoading {
            coefficient: 1.0 / scale,
            ..loadings[0]
        },
        loadings[1],
        loadings[2],
    ];
    let scaled_rows: Vec<_> = rows
        .iter()
        .map(|r| CbHybridDeliveryPanelRow {
            loadings: &scaled,
            ..*r
        })
        .collect();
    let scaled_fit = solve_cb_delivery_fx_basis_h_borrow_and_oas(
        &scaled_rows,
        &CbHybridDeliveryDecompositionConfig {
            initial: [0.012 * scale, 0.04, 0.008],
            bounds: [(-0.05 * scale, 0.1 * scale), cfg.bounds[1], cfg.bounds[2]],
            scales: [scale, 1.0, 1.0],
            gradient_tolerance: 1e-8,
            ..cfg.clone()
        },
    )
    .unwrap();
    assert!(scaled_fit.fit.identifiable);
    for (x, y) in scaled_fit.quote_sensitivities.unwrap().iter().zip(inverse) {
        for j in 0..3 {
            let ratio = if j == 0 { scale } else { 1.0 };
            assert!((x[j] / ratio - y[j]).abs() < 1e-8);
        }
    }

    let pinned = CbHybridDeliveryDecompositionConfig {
        fixed: [Some(0.0); 3],
        ..cfg.clone()
    };
    assert!(
        solve_cb_delivery_fx_basis_h_borrow_and_oas(
            &[rows[0]],
            &CbHybridDeliveryDecompositionConfig {
                bounds: [(f64::NAN, 0.1); 3],
                ..pinned.clone()
            }
        )
        .is_err()
    );
    for bracket in [(0.0, 0.2), (-0.2, 0.0)] {
        let q = CbHybridDeliveryPanelRow {
            quote: DeliveryFitQuote::Bond {
                quote: quote(0.0, QuoteConvention::Oas),
                scale: 1.0,
            },
            oas_reference: Some(HybridDeliveryOasReference {
                market: &m,
                model: rows[0].model,
                bracket,
            }),
            ..rows[0]
        };
        let endpoint = solve_cb_delivery_fx_basis_h_borrow_and_oas(&[q], &pinned).unwrap();
        assert_eq!(endpoint.fit.model_quotes, [0.0]);
        assert!((endpoint.fit.quote_jacobian[0][2] - 1.0).abs() < 1e-12);
    }
    let l = loadings[2];
    let duplicate = [
        HybridDeliveryParameterLoading {
            coefficient: 1e20,
            ..l
        },
        l,
        HybridDeliveryParameterLoading {
            coefficient: -1e20,
            ..l
        },
    ];
    let duplicated = CbHybridDeliveryPanelRow {
        loadings: &duplicate,
        ..rows[0]
    };
    let diagnostic = CbHybridDeliveryPanelRow {
        loadings: &[l],
        quote: DeliveryFitQuote::CashPerPosition {
            target: 1e200,
            weight: 0.0,
            scale: 1.0,
        },
        ..rows[0]
    };
    let joint = solve_cb_delivery_fx_basis_h_borrow_and_oas(
        &[duplicated, diagnostic],
        &CbHybridDeliveryDecompositionConfig {
            fixed: [Some(0.012), Some(0.04), Some(0.008)],
            ..cfg.clone()
        },
    )
    .unwrap()
    .fit;
    assert_eq!(joint.model_quotes[0], joint.model_quotes[1]);
    assert_eq!(joint.quote_jacobian[0], joint.quote_jacobian[1]);
    assert!((joint.quote_jacobian[0][2] + joint.model_quotes[0] * durations[0][2]).abs() < 1e-9);
    let prior = calibrate_cb_cross_currency_ah_delivery_panel_joint(
        &[rows[0], rows[2]],
        &CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.012, 0.04, 0.008],
            bounds: cfg.bounds.to_vec(),
            scales: vec![1.0; 3],
            prior_center: vec![0.012, 0.0, 0.0],
            prior_precision: vec![1.0, 0.0, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!prior.identifiable && prior.prior_used);
    for convention in [
        QuoteConvention::DirtyPrice,
        QuoteConvention::CleanPrice,
        QuoteConvention::Yield,
        QuoteConvention::Oas,
    ] {
        let native: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let [beta, lag, d] = durations[i];
                let target = if convention == QuoteConvention::Oas {
                    0.008 + 0.04 * lag / d + 0.012 * beta / d
                } else {
                    model_quote_value(row.contract, fit.fit.model_quotes[i], convention)
                };
                CbHybridDeliveryPanelRow {
                    quote: DeliveryFitQuote::Bond {
                        quote: CalibrationQuote {
                            convention,
                            target,
                            weight: 1.0,
                            bid: None,
                            ask: None,
                            stale: false,
                            limit_hit: false,
                        },
                        scale: 1.0,
                    },
                    oas_reference: Some(HybridDeliveryOasReference {
                        market: &m,
                        model: row.model,
                        bracket: (-0.5, 0.5),
                    }),
                    ..*row
                }
            })
            .collect();
        let r = solve_cb_delivery_fx_basis_h_borrow_and_oas(&native, &cfg).unwrap();
        for (x, y) in r.fit.fitted_shifts.iter().zip([0.012, 0.04, 0.008]) {
            assert!((x - y).abs() < 1e-8, "{convention:?}: {:?}", r.fit);
        }
        assert!(r.quote_sensitivities.is_some());
        if convention == QuoteConvention::Oas {
            let mut invalid = native.clone();
            invalid[0].oas_reference = None;
            assert!(solve_cb_delivery_fx_basis_h_borrow_and_oas(&invalid, &cfg).is_err());
        }
    }
    println!(
        "W10 K1 shifts={:?} residuals={:?} singular={:?} inverse={inverse:?}",
        fit.fit.fitted_shifts, fit.fit.standardized_residuals, fit.fit.data_singular_values
    );
}

#[test]
fn w11_raw_afx_joint_panel_recovers_three_spreads_and_native_jacobian() {
    let (base, mut m) = fixture(100.0);
    let mut s = base.spec.spec.clone();
    s.coupons.clear();
    s.maturity_date = base.valuation_date.add_days(2);
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve_contract(
        s.validate().unwrap(),
        &base.calendar,
        base.valuation_date,
        None,
    )
    .unwrap();
    m.spot = 200.0;
    m.equity_surface.as_mut().unwrap().spot = 200.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.credit_curve = None;
    m.credit_recovery = None;
    m.discount_curve =
        ql_curves::DiscountCurve::new(c.valuation_date, vec![1.0], vec![(-0.04_f64).exp()]);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![1.0],
        values: vec![0.015],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let foreign =
        ql_curves::DiscountCurve::new(c.valuation_date, vec![1.0], vec![(-0.025_f64).exp()]);
    let carry = m.borrow_curve.as_ref().unwrap();
    let terms = [ResolvedHConversionTerms {
        effective_date: c.valuation_date,
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let schedules: Vec<_> = [6, 6, 8]
        .into_iter()
        .map(|days| ResolvedHybridDeliverySchedule {
            route: StockConnectRoute::Local,
            dates: vec![ResolvedDeliveryDates {
                election_date: c.spec.spec.maturity_date,
                share_delivery_date: c.valuation_date.add_days(days),
                first_sellable_date: c.valuation_date.add_days(days),
                cash_settlement_date: c.valuation_date.add_days(days),
            }],
        })
        .collect();
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let n = AhRawAfxNumerics {
        nodes: [3; 3],
        time_steps_per_year: 8,
        ..Default::default()
    };
    let configs: Vec<_> = (0..3)
        .map(|i| AhRawAfxDeliveryConfig {
            h_spot_hkd: 200.0,
            h_volatility: 0.0,
            h_carry_curve: carry,
            hkd_discount_curve: &foreign,
            fx_spot_cny_per_hkd: 1.2,
            fx_volatility: 0.0,
            correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            h_conversion_terms: &terms,
            h_corporate_actions: &[],
            choice: AhDualConversionChoice::HOnly,
            h_fx_settlement: if i == 1 {
                DeliveryFxSettlement::ElectionSpotLocked
            } else {
                DeliveryFxSettlement::DeliveryDateFx
            },
            a_schedule: &schedules[i],
            h_schedule: &schedules[i],
            a_delivery: &policy,
            h_delivery: &policy,
            spreads: DeliverySpreads {
                include_pending_share_oas: true,
                ..Default::default()
            },
            h_delivery_borrow: 0.0,
            numerics: &n,
        })
        .collect();
    let loadings = [
        HybridDeliveryParameterLoading {
            column: 0,
            parameter: HybridDeliveryFitParameter::FxFundingBasis,
            coefficient: 1.0,
        },
        HybridDeliveryParameterLoading {
            column: 1,
            parameter: HybridDeliveryFitParameter::HDeliveryBorrow,
            coefficient: 1.0,
        },
        HybridDeliveryParameterLoading {
            column: 2,
            parameter: HybridDeliveryFitParameter::LiquidityOas,
            coefficient: 1.0,
        },
    ];
    let durations = [
        [0.0, 4.0 / 365.0, 6.0 / 365.0],
        [4.0 / 365.0, 4.0 / 365.0, 6.0 / 365.0],
        [0.0, 6.0 / 365.0, 8.0 / 365.0],
    ];
    let rows: Vec<_> = (0..3)
        .map(|i| {
            let [b, l, t] = durations[i];
            CbAhRawAfxPanelRow {
                contract: &c,
                market: &m,
                config: &configs[i],
                clauses: &clauses,
                quote: DeliveryFitQuote::CashPerPosition {
                    target: 240.0 * (-0.023_f64 * t - 0.04 * l - 0.027 * b).exp(),
                    weight: 1.0,
                    scale: 1.0,
                },
                loadings: &loadings,
                oas_reference: None,
            }
        })
        .collect();
    let fit = calibrate_cb_ah_raw_afx_delivery_panel_joint(
        &rows,
        &CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0; 3],
            bounds: vec![(-0.05, 0.1); 3],
            scales: vec![1.0; 3],
            prior_center: vec![0.0; 3],
            prior_precision: vec![0.0; 3],
            gradient_tolerance: 1e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit.converged);
    assert_eq!(fit.effective_rank, 3);
    for (x, y) in fit.fitted_shifts.iter().zip([0.012, 0.04, 0.008]) {
        assert!((x - y).abs() < 1e-7, "{x} != {y}");
    }
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (fit.quote_jacobian[i][j] + fit.model_quotes[i] * durations[i][j]).abs() < 1e-8
            );
        }
    }
}

#[test]
fn w12_eb_survival_panel_fixed_marginal_rank_and_box() {
    let (c, mut m) = fixture(100.0);
    m.credit_curve = None;
    m.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.3],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let loadings = [
        EbTwoNameParameterLoading {
            column: 0,
            parameter: EbTwoNameFitParameter::IssuerMarginalHazardPillar(0),
            coefficient: 1.0,
        },
        EbTwoNameParameterLoading {
            column: 1,
            parameter: EbTwoNameFitParameter::UnderlyingMarginalHazardPillar(0),
            coefficient: 1.0,
        },
        EbTwoNameParameterLoading {
            column: 2,
            parameter: EbTwoNameFitParameter::CoJumpHazardPillar(0),
            coefficient: 1.0,
        },
    ];
    let anchors = [
        EbTwoNameAnchor::Survival {
            name: EbCreditName::Issuer,
            time: 1.0,
        },
        EbTwoNameAnchor::Survival {
            name: EbCreditName::Underlying,
            time: 1.0,
        },
        EbTwoNameAnchor::JointSurvival { time: 1.0 },
    ];
    let targets = [(-0.27_f64).exp(), (-0.34_f64).exp(), (-0.545_f64).exp()];
    let rows: Vec<_> = anchors
        .into_iter()
        .zip(targets)
        .map(|(anchor, target)| EbTwoNameDeliveryPanelRow {
            contract: &c,
            market: &m,
            model: &model,
            delivery: &policy,
            pledge: None,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            instrument: EbTwoNamePanelInstrument::Anchor(anchor),
            quote: DeliveryFitQuote::CashPerPosition {
                target,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        })
        .collect();
    let mut cfg = EbTwoNameDeliveryCalibrationConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0; 3],
            bounds: vec![(-0.025, 0.025); 3],
            scales: vec![1.0; 3],
            prior_center: vec![0.0; 3],
            prior_precision: vec![0.0; 3],
            gradient_tolerance: 1e-12,
            ..Default::default()
        },
        numerics: EbTwoNamePideConfig {
            spot_nodes: 9,
            time_steps_per_year: 4,
            ..Default::default()
        },
    };
    let r = calibrate_eb_two_name_delivery_panel_joint(&rows, &cfg).unwrap();
    assert_eq!(r.effective_rank, 3);
    assert!(r.converged);
    eprintln!(
        "W12 K1 fitted={:?} quote-errors={:?}",
        r.fitted_shifts, r.standardized_residuals
    );
    let reversed: Vec<_> = rows.iter().rev().copied().collect();
    let permuted = calibrate_eb_two_name_delivery_panel_joint(&reversed, &cfg).unwrap();
    for (a, b) in r.fitted_shifts.iter().zip(&permuted.fitted_shifts) {
        assert!((a - b).abs() < 1e-10);
    }
    for (x, want) in r.fitted_shifts.iter().zip([0.02, -0.01, 0.015]) {
        assert!((x - want).abs() < 1e-8, "{r:?}");
    }
    assert!(calibrate_eb_two_name_delivery_panel_joint(&rows[..2], &cfg).is_err());
    cfg.solver.bounds[2] = (-0.025, 0.4);
    assert!(calibrate_eb_two_name_delivery_panel_joint(&rows, &cfg).is_err());
    // Thirty-two coordinates exercise affine extrema, not 2^32 corner enumeration.
    cfg.solver.initial_shifts = vec![0.0; 32];
    cfg.solver.bounds = vec![(0.0, 0.0); 32];
    cfg.solver.scales = vec![1.0; 32];
    cfg.solver.prior_center = vec![0.0; 32];
    cfg.solver.prior_precision = vec![0.0; 32];
    assert!(calibrate_eb_two_name_delivery_panel_joint(&rows, &cfg).is_ok());
}

#[test]
fn w12_eb_anchor_credit_and_forward_oracles() {
    let (_, mut m) = fixture(100.0);
    m.credit_curve = None;
    m.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.3],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.3,
        nondefault_jumps: Some(CcbJumpModel::Merton {
            lambda: 0.2,
            mu_j: -0.1,
            sigma_j: 0.2,
        }),
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let n = EbTwoNamePideConfig {
        spot_nodes: 15,
        time_steps_per_year: 4,
        ..Default::default()
    };
    let request = EbTwoNameTangentRequest {
        parameters: &[
            EbTwoNameRiskParameter::Spot,
            EbTwoNameRiskParameter::IssuerIntensityPillar(0),
            EbTwoNameRiskParameter::UnderlyingIntensityPillar(0),
            EbTwoNameRiskParameter::CommonIntensityPillar(0),
        ],
    };
    let r = price_eb_two_name_anchor_with_tangents(
        &m,
        &model,
        EbTwoNameAnchor::EquityForward { time: 1.0 },
        &n,
        &request,
    )
    .unwrap();
    assert!((r.dirty_value - m.spot).abs() < 1e-8, "{r:?}");
    assert!((r.sensitivities[0].price.unwrap() - 1.0).abs() < 1e-8);
    for s in &r.sensitivities[1..] {
        assert!(s.price.unwrap().abs() < 1e-8);
    }
    let r = price_eb_two_name_anchor_with_tangents(
        &m,
        &model,
        EbTwoNameAnchor::CreditZeroCoupon {
            name: EbCreditName::Issuer,
            time: 1.0,
            recovery: 0.4,
        },
        &n,
        &request,
    )
    .unwrap();
    let expected = (-0.28_f64).exp() + 0.1 * (1.0 - (-0.28_f64).exp()) / 0.28;
    assert!((r.dirty_value - expected).abs() < 1e-12, "{r:?}");
    assert!(r.sensitivities[2].price.unwrap().abs() < 1e-12);
}

#[test]
fn w12_eb_five_stage_basis_telescopes_on_frozen_row_geometry() {
    let (c, mut m) = fixture(100.0);
    m.credit_curve = None;
    m.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.3],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.1,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let pledge = EbPledgeCloseoutTerms {
        live_coverage: 1.0,
        liquidation_haircut: 0.2,
        pending_segregated_fraction: 0.4,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.4,
    };
    let clauses = DeliveryClauseConfig::default();
    let loadings = [
        EbTwoNameParameterLoading {
            column: 0,
            parameter: EbTwoNameFitParameter::Pledge(EbPledgeRiskParameter::LiveCoverage),
            coefficient: 1.0,
        },
        EbTwoNameParameterLoading {
            column: 1,
            parameter: EbTwoNameFitParameter::CoJumpHazardPillar(0),
            coefficient: 1.0,
        },
        EbTwoNameParameterLoading {
            column: 2,
            parameter: EbTwoNameFitParameter::LiquidityOas,
            coefficient: 1.0,
        },
    ];
    let mut rows = [EbTwoNameDeliveryPanelRow {
        contract: &c,
        market: &m,
        model: &model,
        delivery: &policy,
        pledge: Some(&pledge),
        clauses: &clauses,
        spreads: DeliverySpreads {
            liquidity_oas: 0.01,
            ..Default::default()
        },
        instrument: EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible),
        quote: DeliveryFitQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    }];
    let cfg = EbTwoNameBasisConfig {
        calibration: EbTwoNameDeliveryCalibrationConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![0.0; 3],
                bounds: vec![(0.0, 0.0); 3],
                scales: vec![1.0; 3],
                prior_center: vec![0.0; 3],
                prior_precision: vec![0.0; 3],
                ..Default::default()
            },
            numerics: EbTwoNamePideConfig {
                spot_nodes: 9,
                time_steps_per_year: 4,
                ..Default::default()
            },
        },
        pledge_axis: EbPledgeBasisAxis::LiveCoverage,
        quote_tolerance: 1e-9,
        attribution_oas_bracket: (-1.0, 2.0),
    };
    let prepared = calibrate_eb_two_name_delivery_panel_joint(&rows, &cfg.calibration).unwrap();
    rows[0].quote = DeliveryFitQuote::CashPerPosition {
        target: prepared.model_quotes[0],
        weight: 1.0,
        scale: 1.0,
    };
    let r = solve_eb_two_name_oas_pledge_and_cojump_basis(&rows, &cfg).unwrap();
    assert_eq!(r.attribution.len(), 1);
    let a = &r.attribution[0];
    assert!(a.price_identity_residual <= 1e-12);
    assert!(a.spread_identity_residual <= 1e-12);
    eprintln!(
        "W12 K1 price-residual={} spread-residual={}",
        a.price_identity_residual, a.spread_identity_residual
    );
    assert!(a.stage_values[2] >= a.stage_values[1]);
    assert!(a.stage_values[4] < a.stage_values[3]);
    assert!(r.quote_sensitivities.is_none());
    // The straight debt stage is live. A frozen election no longer owns bond coupons.
    let delivery = ResolvedConversionDelivery {
        election_date: c.valuation_date,
        settlement_date: c.valuation_date.add_days(30),
        shares: 0.0,
        fixed_cash: 100.0,
        election_value_for_recovery: 100.0,
    };
    let mut reference: Option<([f64; 5], [f64; 5])> = None;
    for rate in [0.0, 0.365] {
        let c = eb_opening_coupon(&c, rate);
        let mut rows = [EbTwoNameDeliveryPanelRow {
            contract: &c,
            instrument: EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::FrozenDelivery {
                delivery: &delivery,
                state: EbNameState::BothAlive,
            }),
            ..rows[0]
        }];
        let fit = calibrate_eb_two_name_delivery_panel_joint(&rows, &cfg.calibration).unwrap();
        rows[0].quote = DeliveryFitQuote::CashPerPosition {
            target: fit.model_quotes[0],
            weight: 1.0,
            scale: 1.0,
        };
        let basis = solve_eb_two_name_oas_pledge_and_cojump_basis(&rows, &cfg).unwrap();
        let a = &basis.attribution[0];
        if let Some((prices, spreads)) = reference {
            for i in 0..5 {
                let added = if i == 0 { 0.1 } else { 0.0 };
                assert!((a.stage_values[i] - prices[i] - added).abs() < 1e-10);
                assert!((a.stage_debt_equivalent_oas[i] - spreads[i]).abs() < 1e-10);
            }
        }
        reference = Some((a.stage_values, a.stage_debt_equivalent_oas));
    }
}

#[test]
fn w12_eb_immutable_native_oas_quote_jacobian() {
    let (c, mut m) = fixture(100.0);
    m.credit_curve = None;
    m.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.3],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.1,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let loadings = [EbTwoNameParameterLoading {
        column: 0,
        parameter: EbTwoNameFitParameter::LiquidityOas,
        coefficient: 1.0,
    }];
    let rows = [EbTwoNameDeliveryPanelRow {
        contract: &c,
        market: &m,
        model: &model,
        delivery: &policy,
        pledge: None,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        instrument: EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible),
        quote: DeliveryFitQuote::Bond {
            quote: quote(0.0, QuoteConvention::Oas),
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: Some(EbTwoNameOasReference {
            market: &m,
            model: &model,
            delivery: &policy,
            pledge: None,
            spreads: DeliverySpreads::default(),
            bracket: (-0.2, 0.2),
        }),
    }];
    let cfg = EbTwoNameDeliveryCalibrationConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0],
            bounds: vec![(0.0, 0.0)],
            scales: vec![1.0],
            prior_center: vec![0.0],
            prior_precision: vec![0.0],
            ..Default::default()
        },
        numerics: EbTwoNamePideConfig {
            spot_nodes: 9,
            time_steps_per_year: 4,
            ..Default::default()
        },
    };
    let r = calibrate_eb_two_name_delivery_panel_joint(&rows, &cfg).unwrap();
    assert!(r.model_quotes[0].abs() < 1e-12);
    assert!((r.quote_jacobian[0][0] - 1.0).abs() < 1e-10);
}

fn w13_panel_numerics() -> CbRollingDeliveryPideConfig {
    CbRollingDeliveryPideConfig {
        positive_spot_bounds: (40.0, 200.0),
        volatility_cap: 0.5,
        subgrid: CbRollingSubgrid::CellAverage,
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 9,
                time_steps: 2,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                max_working_cells: 80_000_000,
                ..Default::default()
            },
            max_jump_work: 2_000_000_000,
            ..Default::default()
        },
    }
}
#[test]
fn w13_rolling_panel_chunks_33_primitives_and_scaled_quote_inverse() {
    let (c, mut m) = fixture(100.0);
    m.spot = 100.0;
    m.equity_surface.as_mut().unwrap().spot = 100.0;
    m.credit_curve = Some(
        ql_credit::SurvivalProbabilityCurve::try_new(
            c.valuation_date,
            (1..=33).map(|i| i as f64 / 33.0).collect(),
            vec![0.2; 33],
        )
        .unwrap(),
    );
    m.credit_recovery = Some(0.4);
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::Zero,
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let numerics = w13_panel_numerics();
    for a in [1e-10, 1.0, 1e10] {
        let loadings: Vec<_> = (0..33)
            .flat_map(|i| {
                [0.25, 0.75].map(move |b| CbRollingPanelLoading {
                    column: 0,
                    parameter: CbRollingDeliveryRiskParameter::Market(
                        JumpRiskParameter::HazardPillar(i),
                    ),
                    coefficient: a * b,
                })
            })
            .collect();
        let rows = [CbRollingDeliveryPanelRow {
            contract: &c,
            market: &m,
            jumps: None,
            delivery: &policy,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            numerics: &numerics,
            future_sessions: &[],
            instrument: CbRollingPanelInstrument::Anchor(EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            }),
            quote: DeliveryFitQuote::CashPerPosition {
                target: (-0.21_f64).exp(),
                weight: 4.0,
                scale: 0.5,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let config = CbRollingClauseDeliveryBasisConfig {
            calibration: CbRollingPanelCalibrationConfig {
                solver: CbHybridDeliveryCalibrationConfig {
                    initial_shifts: vec![0.0],
                    bounds: vec![(-0.03 / a, 0.03 / a)],
                    scales: vec![1.0 / a],
                    gradient_tolerance: 1e-12,
                    ..Default::default()
                },
            },
            quote_tolerance: 1e-9,
            attribution_oas_bracket: (-5.0, 5.0),
        };
        let fit = solve_cb_rolling_clause_delivery_basis(&rows, &config).unwrap();
        assert!(fit.fit.converged);
        assert!((fit.fit.fitted_shifts[0] * a - 0.01).abs() < 1e-9);
        assert!(fit.fit.primal_rollbacks >= 2);
        let g = fit.quote_sensitivities.unwrap();
        assert!((fit.fit.quote_jacobian[0][0] * g[0][0] - 1.0).abs() < 1e-12);
        assert!((g[0][0] * a + 0.21_f64.exp()).abs() < 1e-9);
        let mut reversed = loadings.clone();
        reversed.reverse();
        let reordered = [CbRollingDeliveryPanelRow {
            loadings: &reversed,
            ..rows[0]
        }];
        let r = calibrate_cb_rolling_delivery_panel_joint(&reordered, &config.calibration).unwrap();
        assert_eq!(r.model_quotes, fit.fit.model_quotes);
        assert_eq!(r.quote_jacobian, fit.fit.quote_jacobian);
    }
}
#[test]
fn w13_rolling_future_thresholds_keep_history_and_validate_sessions() {
    let (base, mut m) = fixture(100.0);
    let d = base.valuation_date;
    let mut s = base.spec.spec.clone();
    s.coupons.clear();
    s.maturity_date = d.add_days(2);
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    s.issuer_calls.push(IssuerCallWindow {
        start_date: d.add_days(1),
        end_date: d.add_days(1),
        price: 90.0,
        notice_days: 0,
        hard_protection_until: None,
        clean_price: false,
        call_waivers: vec![],
        trigger: Some(TriggerRule {
            threshold: 1.0,
            required_days: 2,
            window_days: 3,
            direction: TriggerDirection::AtLeast,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
        }),
    });
    let mut c = resolve_contract(s.validate().unwrap(), &base.calendar, d, None).unwrap();
    c.state.trigger_counters = vec![TriggerCounterState {
        rule: c.spec.spec.issuer_calls[0].trigger.unwrap(),
        qualifying_days: 1,
        window_observations: 2,
        active: false,
        window_qualifying_mask: vec![2, 3],
        audit: vec![],
    }];
    m.spot = 100.0;
    m.equity_surface.as_mut().unwrap().spot = 100.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.credit_curve = None;
    m.credit_recovery = None;
    m.discount_curve = ql_curves::DiscountCurve::new(d, vec![1.0], vec![1.0]);
    m.borrow_curve = None;
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::Zero,
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    };
    let n = w13_panel_numerics();
    let loading = [CbRollingPanelLoading {
        column: 0,
        parameter: CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0),
        coefficient: 1.0,
    }];
    let mut row = CbRollingDeliveryPanelRow {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &policy,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        numerics: &n,
        future_sessions: &[],
        instrument: CbRollingPanelInstrument::Bond,
        quote: DeliveryFitQuote::CashPerPosition {
            target: 100.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loading,
        oas_reference: None,
    };
    let mut cfg = CbRollingPanelCalibrationConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.03],
            bounds: vec![(0.03, 0.03)],
            ..Default::default()
        },
    };
    let fitted = calibrate_cb_rolling_delivery_panel_joint(&[row], &cfg).unwrap();
    assert_ne!(fitted.quote_jacobian[0][0], 0.0);
    row.quote = DeliveryFitQuote::CashPerPosition {
        target: fitted.model_quotes[0],
        weight: 1.0,
        scale: 1.0,
    };
    let basis = solve_cb_rolling_clause_delivery_basis(
        &[row],
        &CbRollingClauseDeliveryBasisConfig {
            calibration: cfg,
            quote_tolerance: 1e-8,
            attribution_oas_bracket: (-100.0, 100.0),
        },
    )
    .unwrap();
    let a = &basis.attribution[0];
    assert!(a.price_identity_residual < 1e-12 && a.spread_identity_residual < 1e-12);
    assert_ne!(a.price_components[3], 0.0);
    assert!(basis.quote_sensitivities.is_none());
    cfg = CbRollingPanelCalibrationConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.03],
            bounds: vec![(0.03, 0.03)],
            ..Default::default()
        },
    };
    let suspended = [CbRollingObservationSession {
        date: d.add_days(1),
        status: ObservationStatus::Suspended,
    }];
    let nohit = calibrate_cb_rolling_delivery_panel_joint(
        &[CbRollingDeliveryPanelRow {
            future_sessions: &suspended,
            ..row
        }],
        &cfg,
    )
    .unwrap();
    assert_eq!(nohit.quote_jacobian[0][0], 0.0);
    assert!(nohit.model_quotes[0] > fitted.model_quotes[0]);
    for sessions in [
        vec![CbRollingObservationSession {
            date: d,
            status: ObservationStatus::Traded,
        }],
        vec![CbRollingObservationSession {
            date: d.add_days(3),
            status: ObservationStatus::Traded,
        }],
        vec![suspended[0], suspended[0]],
    ] {
        assert!(
            calibrate_cb_rolling_delivery_panel_joint(
                &[CbRollingDeliveryPanelRow {
                    future_sessions: &sessions,
                    ..row
                }],
                &cfg
            )
            .is_err()
        );
    }
}
#[test]
fn w13_eb_quote_ift_is_invariant_under_coordinate_units_and_row_permutations() {
    let (c, mut m) = fixture(100.0);
    m.credit_curve = None;
    m.credit_recovery = None;
    m.spot = 100.0;
    m.equity_surface.as_mut().unwrap().spot = 100.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.3],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let pledge = EbPledgeCloseoutTerms {
        live_coverage: 1.0,
        liquidation_haircut: 0.2,
        pending_segregated_fraction: 0.4,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.4,
    };
    let deliveries =
        [(30, 1.0, 5.0), (90, 2.0, 1.0), (180, 0.5, 30.0)].map(|(days, shares, fixed_cash)| {
            ResolvedConversionDelivery {
                election_date: c.valuation_date,
                settlement_date: c.valuation_date.add_days(days),
                shares,
                fixed_cash,
                election_value_for_recovery: 100.0 * shares + fixed_cash,
            }
        });
    let mut reference: Option<Vec<[f64; 3]>> = None;
    for a in [1.0, 1e-10, 1e10] {
        for reverse in [false, true] {
            let loads = [
                EbTwoNameParameterLoading {
                    column: 0,
                    parameter: EbTwoNameFitParameter::Pledge(
                        EbPledgeRiskParameter::PendingSegregatedFraction,
                    ),
                    coefficient: a,
                },
                EbTwoNameParameterLoading {
                    column: 1,
                    parameter: EbTwoNameFitParameter::CoJumpHazardPillar(0),
                    coefficient: 1.0,
                },
                EbTwoNameParameterLoading {
                    column: 2,
                    parameter: EbTwoNameFitParameter::LiquidityOas,
                    coefficient: 1.0,
                },
            ];
            let mut rows: Vec<_> = deliveries
                .iter()
                .map(|d| EbTwoNameDeliveryPanelRow {
                    contract: &c,
                    market: &m,
                    model: &model,
                    delivery: &policy,
                    pledge: Some(&pledge),
                    clauses: &clauses,
                    spreads: DeliverySpreads {
                        liquidity_oas: 0.01,
                        include_pending_share_oas: true,
                        ..Default::default()
                    },
                    instrument: EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::FrozenDelivery {
                        delivery: d,
                        state: EbNameState::BothAlive,
                    }),
                    quote: DeliveryFitQuote::CashPerPosition {
                        target: 100.0,
                        weight: 1.0,
                        scale: 1.0,
                    },
                    loadings: &loads,
                    oas_reference: None,
                })
                .collect();
            if reverse {
                rows.reverse();
            }
            let cfg = EbTwoNameBasisConfig {
                calibration: EbTwoNameDeliveryCalibrationConfig {
                    solver: CbHybridDeliveryCalibrationConfig {
                        initial_shifts: vec![0.0; 3],
                        bounds: vec![(-0.02 / a, 0.02 / a), (-0.02, 0.02), (-0.02, 0.02)],
                        scales: vec![1.0 / a, 1.0, 1.0],
                        prior_center: vec![0.0; 3],
                        prior_precision: vec![0.0; 3],
                        gradient_tolerance: 1e-11,
                        ..Default::default()
                    },
                    numerics: EbTwoNamePideConfig {
                        spot_nodes: 9,
                        time_steps_per_year: 4,
                        ..Default::default()
                    },
                },
                pledge_axis: EbPledgeBasisAxis::PendingSegregatedFraction,
                quote_tolerance: 1e-7,
                attribution_oas_bracket: (-5.0, 5.0),
            };
            let mut fixed = cfg.calibration.solver.clone();
            fixed.bounds = vec![(0.0, 0.0); 3];
            let base = calibrate_eb_two_name_delivery_panel_joint(
                &rows,
                &EbTwoNameDeliveryCalibrationConfig {
                    solver: fixed,
                    numerics: cfg.calibration.numerics.clone(),
                },
            )
            .unwrap();
            for (r, q) in rows.iter_mut().zip(base.model_quotes) {
                r.quote = DeliveryFitQuote::CashPerPosition {
                    target: q,
                    weight: 1.0,
                    scale: 1.0,
                };
            }
            let out = solve_eb_two_name_oas_pledge_and_cojump_basis(&rows, &cfg).unwrap();
            if a == 1.0 && !reverse {
                assert!(
                    solve_eb_two_name_oas_pledge_and_cojump_basis(&[rows[0]; 3], &cfg).is_err()
                );
                let regularized = EbTwoNameBasisConfig {
                    calibration: EbTwoNameDeliveryCalibrationConfig {
                        solver: CbHybridDeliveryCalibrationConfig {
                            prior_precision: vec![1.0; 3],
                            ..cfg.calibration.solver.clone()
                        },
                        numerics: cfg.calibration.numerics.clone(),
                    },
                    pledge_axis: cfg.pledge_axis,
                    quote_tolerance: cfg.quote_tolerance,
                    attribution_oas_bracket: cfg.attribution_oas_bracket,
                };
                let deficient =
                    solve_eb_two_name_oas_pledge_and_cojump_basis(&[rows[0]; 3], &regularized)
                        .unwrap();
                assert!(!deficient.fit.identifiable);
                assert!(deficient.quote_sensitivities.is_none());
            }
            let inv = out.quote_sensitivities.unwrap();
            let mut residual = 0.0_f64;
            for (k, g) in inv.iter().enumerate() {
                for (i, j) in out.fit.quote_jacobian.iter().enumerate() {
                    residual = residual.max(
                        (j.iter().zip(g).map(|(j, g)| j * g).sum::<f64>() - f64::from(k == i))
                            .abs(),
                    );
                }
            }
            assert!(residual < 1e-11, "a={a} inverse residual={residual}");
            let physical: Vec<_> = if reverse {
                inv.iter().rev().map(|g| [g[0] * a, g[1], g[2]]).collect()
            } else {
                inv.iter().map(|g| [g[0] * a, g[1], g[2]]).collect()
            };
            if let Some(ref r) = reference {
                for (x, y) in physical.iter().flatten().zip(r.iter().flatten()) {
                    assert!((x - y).abs() < 2e-6);
                }
            } else {
                reference = Some(physical);
            }
            eprintln!("W13 scaled IFT a={a:e} reversed={reverse} max|JG-I|={residual:e}");
        }
    }
}

#[test]
fn w13_rolling_attribution_put_reset_and_immutable_oas_stages() {
    let (base, mut m) = fixture(100.0);
    let d = base.valuation_date;
    m.spot = 100.0;
    m.equity_surface.as_mut().unwrap().spot = 100.0;
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    m.credit_curve = None;
    m.credit_recovery = None;
    m.borrow_curve = None;
    m.discount_curve = ql_curves::DiscountCurve::new(d, vec![1.0], vec![1.0]);
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::Zero,
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let n = w13_panel_numerics();
    for reset in [false, true] {
        let mut s = base.spec.spec.clone();
        s.coupons.clear();
        s.maturity_date = d.add_days(2);
        s.conversion.window_start = s.maturity_date;
        s.conversion.window_end = s.maturity_date;
        let trigger = Some(TriggerRule {
            threshold: 1.0,
            window_days: 1,
            required_days: 1,
            direction: TriggerDirection::AtMost,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
        });
        if reset {
            s.resets.push(ResetRule {
                effective_date: d.add_days(1),
                reset_price: 80.0,
                trigger,
                lower_bound: 1.0,
                upper_bound: None,
                floor_ratio: None,
                statutory_floor: None,
                source_id: "rolling-reset".into(),
            });
        } else {
            s.holder_puts.push(HolderPutWindow {
                start_date: d.add_days(1),
                end_date: d.add_days(1),
                price: 110.0,
                notice_days: 0,
                clean_price: false,
                trigger,
            });
        }
        let c = resolve_contract(s.validate().unwrap(), &base.calendar, d, None).unwrap();
        let loading = [CbRollingPanelLoading {
            column: 0,
            parameter: CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0),
            coefficient: 1.0,
        }];
        let mut row = CbRollingDeliveryPanelRow {
            contract: &c,
            market: &m,
            jumps: None,
            delivery: &policy,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            numerics: &n,
            future_sessions: &[],
            instrument: CbRollingPanelInstrument::Bond,
            quote: DeliveryFitQuote::CashPerPosition {
                target: 100.0,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loading,
            oas_reference: None,
        };
        let cfg = CbRollingPanelCalibrationConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![-0.03],
                bounds: vec![(-0.03, -0.03)],
                ..Default::default()
            },
        };
        let fit = calibrate_cb_rolling_delivery_panel_joint(&[row], &cfg).unwrap();
        row.quote = DeliveryFitQuote::CashPerPosition {
            target: fit.model_quotes[0],
            weight: 1.0,
            scale: 1.0,
        };
        let report = solve_cb_rolling_clause_delivery_basis(
            &[row],
            &CbRollingClauseDeliveryBasisConfig {
                calibration: cfg,
                quote_tolerance: 1e-9,
                attribution_oas_bracket: (-100.0, 100.0),
            },
        )
        .unwrap();
        let a = &report.attribution[0];
        assert!(a.price_components[2] > 0.0);
        assert_eq!(a.price_components[3], 0.0);
        assert_eq!(a.price_components[4], 0.0);
        assert!((a.stage_values[2] - fit.model_quotes[0]).abs() < 1e-10);
        assert!((a.stage_values[0] - 100.0).abs() < 1e-10);
    }
    let mut s = base.spec.spec.clone();
    s.coupons.clear();
    s.maturity_date = d.add_days(2);
    s.conversion.window_start = s.maturity_date;
    s.conversion.window_end = s.maturity_date;
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.conversion.settlement_lag_days = 2;
    let c = resolve_contract(s.validate().unwrap(), &base.calendar, d, None).unwrap();
    m.spot = 150.0;
    m.equity_surface.as_mut().unwrap().spot = 150.0;
    let loads = [CbRollingPanelLoading {
        column: 0,
        parameter: CbRollingDeliveryRiskParameter::LiquidityOas,
        coefficient: 1.0,
    }];
    let spreads = DeliverySpreads {
        include_pending_share_oas: true,
        ..Default::default()
    };
    let quote = DeliveryFitQuote::Bond {
        quote: CalibrationQuote {
            convention: QuoteConvention::Oas,
            target: 0.01,
            weight: 1.0,
            bid: None,
            ask: None,
            stale: false,
            limit_hit: false,
        },
        scale: 1.0,
    };
    let row = CbRollingDeliveryPanelRow {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &policy,
        clauses: &clauses,
        spreads,
        numerics: &n,
        future_sessions: &[],
        instrument: CbRollingPanelInstrument::Bond,
        quote,
        loadings: &loads,
        oas_reference: Some(CbRollingPanelOasReference {
            market: &m,
            jumps: None,
            delivery: &policy,
            clauses: &clauses,
            spreads,
            bracket: (-0.1, 0.1),
        }),
    };
    let cfg = CbRollingClauseDeliveryBasisConfig {
        calibration: CbRollingPanelCalibrationConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                bounds: vec![(-0.05, 0.05)],
                gradient_tolerance: 1e-12,
                ..Default::default()
            },
        },
        quote_tolerance: 1e-9,
        attribution_oas_bracket: (-100.0, 100.0),
    };
    let r = solve_cb_rolling_clause_delivery_basis(&[row], &cfg).unwrap();
    assert!((r.fit.fitted_shifts[0] - 0.01).abs() < 1e-9);
    assert!((r.quote_sensitivities.unwrap()[0][0] - 1.0).abs() < 1e-9);
    let a = &r.attribution[0];
    assert!((a.stage_values[0] - 100.0).abs() < 1e-9);
    assert!((a.stage_values[1] - 150.0).abs() < 1e-9);
    assert!(a.price_components[4] < 0.0);
}

#[test]
fn w14_r1_f03_ascot_post_amortization_notional_and_recall_strike() {
    let (base, mut market) = fixture_with_face(10.0, 100.0);
    let valuation = base.valuation_date;
    let mut spec = base.spec.spec.clone();
    spec.corporate_actions = vec![
        CorporateAction::PartialRedemption {
            effective_date: valuation,
            fraction: 0.5,
            source_id: "w14-historical-half".into(),
        },
        CorporateAction::PartialRedemption {
            effective_date: valuation.add_days(180),
            fraction: 0.5,
            source_id: "w14-future-half".into(),
        },
    ];
    let validated = spec.validate().unwrap();
    let actions = validated.spec.corporate_actions.clone();
    let historical = CbHistoricalState {
        closes: &[],
        corporate_actions: &actions,
        observed_at: Timestamp("2024-01-03T16:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Skip,
    };
    let contract =
        resolve_contract(validated, &base.calendar, valuation, Some(&historical)).unwrap();
    assert!((contract.state.outstanding_principal - 50.0).abs() < 1e-12);
    let future_redemptions: Vec<_> = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > valuation && matches!(event.kind, EventKind::Redemption))
        .collect();
    let partial = future_redemptions
        .iter()
        .find(|event| event.source_id == "w14-future-half")
        .expect("future partial redemption");
    assert!((partial.cash_amount - 25.0).abs() < 1e-12);

    market.discount_curve.discounts.fill(1.0);
    market.credit_curve = None;
    market.credit_recovery = None;
    market.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let report = price_convertible_asset_swap_schedule(
        &contract,
        &market,
        &AscotTermSheetSpec {
            cb_market_dirty_price: 120.0,
            asset_swap_spread_bps: 0.0,
            equity_buyer_funding_spread_bps: 0.0,
            recall_penalty_amortization_power: 1.0,
            american_exercise_steps: 16,
        },
    )
    .unwrap();
    let expected_strip = contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > valuation
                && matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        })
        .map(|event| event.cash_amount)
        .sum::<f64>();
    assert!((report.credit_strip_dirty_value - expected_strip).abs() < 1e-10);
    assert!(report.initial_recall_strike_price >= 50.0);
    assert!(report.initial_recall_strike_price < 100.0);
}

#[test]
fn w14_r1_f04_ascot_zero_and_tiny_volatility_exact_martingale() {
    let (contract, mut market) = fixture(10.0);
    market.discount_curve.discounts.fill((-0.03_f64).exp());
    market.borrow_curve = Some(CurveSnapshot {
        times: vec![1.0],
        values: vec![0.01],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let sheet = |cb_market_dirty_price| AscotTermSheetSpec {
        cb_market_dirty_price,
        asset_swap_spread_bps: 0.0,
        equity_buyer_funding_spread_bps: 0.0,
        recall_penalty_amortization_power: 1.0,
        american_exercise_steps: 32,
    };
    market.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
    let zero = price_convertible_asset_swap_schedule(&contract, &market, &sheet(110.0)).unwrap();
    market.equity_surface.as_mut().unwrap().flat_volatility = 1e-8;
    let tiny = price_convertible_asset_swap_schedule(&contract, &market, &sheet(110.0)).unwrap();
    assert!(
        (tiny.model_ascot_american_option_value - zero.model_ascot_american_option_value).abs()
            < 1e-7
    );
    assert!((tiny.ascot_option_delta_per_unit - zero.ascot_option_delta_per_unit).abs() < 1e-7);
    assert!(zero.model_ascot_american_option_value.is_finite());
    assert!(tiny.model_ascot_american_option_value.is_finite());
}

#[test]
fn w14_k1_eb_rolling_panel_joint_fit_transforms_ift_and_six_wedge_basis() {
    let (contract, mut market) = fixture(100.0);
    market.spot = 100.0;
    market.equity_surface.as_mut().unwrap().spot = 100.0;
    market.credit_curve = None;
    market.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.1],
            underlying_only: vec![0.1],
            common: vec![0.02],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let delivery = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let levels = [1.0];
    let collateral = EbRollingCollateralTerms {
        share_levels: &levels,
        initial_level: 0,
        observation_dates: &[],
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            window_days: 1,
            required_days: 1,
            direction: TriggerDirection::AtMost,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.0,
        liquidation_haircut: 0.1,
        pending_segregated_fraction: 0.2,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.4,
    };
    let clauses = DeliveryClauseConfig::default();
    let numerics = EbRollingPledgePideConfig {
        rolling: w13_panel_numerics(),
        poisson_tail_tolerance: 1e-10,
        max_uniformization_terms: 256,
        max_collateral_states: 4,
    };
    let loads0 = [EbRollingPanelLoading {
        column: 0,
        parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
            EbTwoNameRiskParameter::Spot,
        )),
        coefficient: 1.0,
    }];
    let loads1 = [EbRollingPanelLoading {
        column: 1,
        parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
            EbTwoNameRiskParameter::ParallelRate,
        )),
        coefficient: 1.0,
    }];
    let mut rows = [
        EbRollingPanelRow {
            row_id: "w14-dirty",
            contract: &contract,
            market: &market,
            model: &model,
            delivery: &delivery,
            collateral: &collateral,
            clauses: &clauses,
            future_sessions: &[],
            spreads: DeliverySpreads::default(),
            numerics: &numerics,
            instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::LiveConvertible),
            quote: DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loads0,
            oas_reference: None,
        },
        EbRollingPanelRow {
            row_id: "w14-cash",
            contract: &contract,
            market: &market,
            model: &model,
            delivery: &delivery,
            collateral: &collateral,
            clauses: &clauses,
            future_sessions: &[],
            spreads: DeliverySpreads::default(),
            numerics: &numerics,
            instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::LiveConvertible),
            quote: DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loads1,
            oas_reference: None,
        },
    ];
    let config = EbRollingPanelFitConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0, 0.0],
            bounds: vec![(-0.01, 0.01), (-0.01, 0.01)],
            scales: vec![1.0, 1.0],
            prior_center: vec![0.0, 0.0],
            prior_precision: vec![0.0, 0.0],
            gradient_tolerance: 1e-8,
            ..Default::default()
        },
        transforms: vec![
            EbRollingPanelTransform::LogAbove { floor: 0.0 },
            EbRollingPanelTransform::LogitBetween {
                lower: -0.1,
                upper: 0.1,
            },
        ],
        quote_risk_method: EbRollingPanelRiskMethod::ExactSquareIft,
        quote_tolerance: 1e-8,
        inverse_backward_tolerance: 1e-10,
        max_rows: 4,
        max_total_work: 100_000,
    };
    let prepared = prepare_eb_rolling_panel(&rows, &config).unwrap();
    let at_zero = evaluate_eb_rolling_panel(&prepared, &[1.0, 0.0]).unwrap();
    for (row, target) in rows.iter_mut().zip(at_zero.native_quotes) {
        row.quote = DeliveryFitQuote::CashPerPosition {
            target,
            weight: 1.0,
            scale: 1.0,
        };
    }
    let prepared = prepare_eb_rolling_panel(&rows, &config).unwrap();
    let fit = calibrate_eb_rolling_pledge_panel_joint(&prepared).unwrap();
    assert!(fit.fit.converged, "{:?}", fit.fit.termination);
    assert!(fit.quote_risk.relative_backward_residual < 1e-10);
    assert!(fit.quote_risk.by_quote.is_some());
    for method in [
        EbRollingPanelRiskMethod::ScaledWeightedPseudoinverse,
        EbRollingPanelRiskMethod::FrozenWeightGaussNewton { ridge: 1e-12 },
    ] {
        let mut risk_config = config.clone();
        risk_config.quote_risk_method = method;
        let risk_prepared = prepare_eb_rolling_panel(&rows, &risk_config).unwrap();
        let risk_fit = calibrate_eb_rolling_pledge_panel_joint(&risk_prepared).unwrap();
        let risk = checked_eb_rolling_panel_quote_risk(&risk_prepared, &risk_fit.fit).unwrap();
        assert!(risk.relative_backward_residual < 1e-8);
    }
    let basis = attribute_eb_rolling_pledge_panel_basis(&prepared, fit, (-0.5, 1.0));
    let basis = basis.unwrap();
    for attribution in basis.live_bond_attribution {
        assert!(attribution.price_identity_residual.abs() < 1e-15);
        assert!(attribution.spread_identity_residual.abs() < 1e-15);
        assert!(
            attribution
                .debt_equivalent_oas
                .windows(2)
                .any(|pair| pair[0].signum() != pair[1].signum() && pair[1].abs() > pair[0].abs())
        );
    }
}

#[test]
fn w14_k1_eb_rolling_panel_ridge_inverse_and_multiyear_anchor() {
    let (contract, mut market) = fixture(10.0);
    market.spot = 100.0;
    market.equity_surface.as_mut().unwrap().spot = 100.0;
    market.credit_curve = None;
    market.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0, 3.0],
            issuer_only: vec![0.1, 0.1],
            underlying_only: vec![0.1, 0.1],
            common: vec![0.02, 0.02],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let delivery = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let levels = [1.0];
    let collateral = EbRollingCollateralTerms {
        share_levels: &levels,
        initial_level: 0,
        observation_dates: &[],
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            window_days: 1,
            required_days: 1,
            direction: TriggerDirection::AtMost,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.0,
        liquidation_haircut: 0.1,
        pending_segregated_fraction: 0.2,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.4,
    };
    let clauses = DeliveryClauseConfig::default();
    let mut rolling = w13_panel_numerics();
    rolling.positive_spot_bounds = (1.0, 1_000.0);
    let numerics = EbRollingPledgePideConfig {
        rolling,
        poisson_tail_tolerance: 1e-10,
        max_uniformization_terms: 256,
        max_collateral_states: 4,
    };
    let risk_loadings = [
        EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::Spot,
            )),
            coefficient: 1.0,
        },
        EbRollingPanelLoading {
            column: 1,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::ParallelRate,
            )),
            coefficient: 1.0,
        },
    ];
    let make_risk_row = |row_id, quote| EbRollingPanelRow {
        row_id,
        contract: &contract,
        market: &market,
        model: &model,
        delivery: &delivery,
        collateral: &collateral,
        clauses: &clauses,
        future_sessions: &[],
        spreads: DeliverySpreads::default(),
        numerics: &numerics,
        instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::LiveConvertible),
        quote,
        loadings: &risk_loadings,
        oas_reference: None,
    };
    let rows = [
        make_risk_row(
            "w14-ridge-0",
            DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
        ),
        make_risk_row(
            "w14-ridge-1",
            DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 2.0,
                scale: 0.5,
            },
        ),
        make_risk_row(
            "w14-ridge-2",
            DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 3.0,
                scale: 2.0,
            },
        ),
    ];
    let config = EbRollingPanelFitConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0, 0.0],
            bounds: vec![(-1.0, 1.0); 2],
            scales: vec![1.0, 1.0],
            prior_center: vec![0.0, 0.0],
            prior_precision: vec![0.0, 0.0],
            ..Default::default()
        },
        transforms: vec![],
        quote_risk_method: EbRollingPanelRiskMethod::FrozenWeightGaussNewton { ridge: 1e-2 },
        quote_tolerance: 1e-12,
        inverse_backward_tolerance: 1e-11,
        max_rows: 4,
        max_total_work: 100,
    };
    let prepared = prepare_eb_rolling_panel(&rows, &config).unwrap();
    // Keep the risk regression independent of PIDE discretization noise.
    let jacobian = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let fit = CbDeliveryCalibrationReport {
        fitted_shifts: vec![0.0, 0.0],
        model_quotes: vec![0.0, 0.0, 0.0],
        standardized_residuals: vec![0.0, 0.0, 0.0],
        cash_components: vec![0.0, 0.0, 0.0],
        quote_jacobian: jacobian.clone(),
        cash_jacobian: vec![vec![0.0, 0.0]; 3],
        data_singular_values: vec![],
        effective_rank: 2,
        identifiable: true,
        condition_number: 1.0,
        active_bounds: vec![false, false],
        prior_used: false,
        branch_status: vec![DeliveryDerivativeStatus::SmoothBranch; 3],
        projected_gradient_inf_norm: 0.0,
        weighted_objective: 0.0,
        termination: JumpCalibrationTermination::ProjectedGradient,
        converged: true,
        iterations: 0,
        primal_rollbacks: 0,
        transport_steps: 0,
        validation_rollbacks: 0,
        refinement_quote_changes: vec![],
    };
    let risk = checked_eb_rolling_panel_quote_risk(&prepared, &fit).unwrap();
    assert_eq!(risk.status, EbRollingPanelRiskStatus::Available);
    assert!(
        risk.relative_backward_residual < 1e-11,
        "relative backward residual = {}",
        risk.relative_backward_residual
    );
    let inverse = risk.by_quote.as_ref().unwrap();
    let weights: [f64; 3] = [1.0, 2.0, 3.0];
    let scales: [f64; 3] = [1.0, 0.5, 2.0];
    let ridge = 1e-2;
    let objective_minimizer = |bump: &[f64; 3]| -> [f64; 2] {
        let mut lhs = [[ridge, 0.0], [0.0, ridge]];
        let mut rhs = [0.0, 0.0];
        for i in 0..3 {
            let w = weights[i] / scales[i].powi(2);
            for j in 0..2 {
                rhs[j] += w * jacobian[i][j] * bump[i];
                for k in 0..2 {
                    lhs[j][k] += w * jacobian[i][j] * jacobian[i][k];
                }
            }
        }
        let det = lhs[0][0] * lhs[1][1] - lhs[0][1] * lhs[1][0];
        [
            (rhs[0] * lhs[1][1] - lhs[0][1] * rhs[1]) / det,
            (lhs[0][0] * rhs[1] - rhs[0] * lhs[1][0]) / det,
        ]
    };
    for quote in 0..3 {
        let h = 1e-6;
        let mut up = [0.0; 3];
        let mut down = [0.0; 3];
        up[quote] = h;
        down[quote] = -h;
        let high = objective_minimizer(&up);
        let low = objective_minimizer(&down);
        for j in 0..2 {
            let finite_difference = (high[j] - low[j]) / (2.0 * h);
            assert!((finite_difference - inverse[quote][j]).abs() < 1e-9);
        }
    }

    let anchor_loadings = [EbRollingPanelLoading {
        column: 0,
        parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
            EbTwoNameRiskParameter::Spot,
        )),
        coefficient: 1.0,
    }];
    let atm_grid_strike = f64::from_bits(market.spot.to_bits() + 1);
    assert!((atm_grid_strike - market.spot).abs() <= 2.0 * f64::EPSILON * market.spot);
    let anchor_row = EbRollingPanelRow {
        row_id: "w14-multiyear-anchor",
        contract: &contract,
        market: &market,
        model: &model,
        delivery: &delivery,
        collateral: &collateral,
        clauses: &clauses,
        future_sessions: &[],
        spreads: DeliverySpreads::default(),
        numerics: &numerics,
        instrument: EbRollingPanelInstrument::Anchor(EbTwoNameAnchor::EquityCall {
            time: 2.5,
            // One ULP above spot is still the ATM grid node, but selects the
            // left payoff branch and therefore exposes the interpolation knot.
            strike: atm_grid_strike,
        }),
        quote: DeliveryFitQuote::CashPerPosition {
            target: 0.0,
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &anchor_loadings,
        oas_reference: None,
    };
    let anchor_config = EbRollingPanelFitConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0],
            bounds: vec![(-1.0, 1.0)],
            scales: vec![1.0],
            prior_center: vec![0.0],
            prior_precision: vec![1.0],
            ..Default::default()
        },
        transforms: vec![],
        quote_risk_method: EbRollingPanelRiskMethod::ScaledWeightedPseudoinverse,
        quote_tolerance: 1e-10,
        inverse_backward_tolerance: 1e-10,
        max_rows: 1,
        // Includes the second branch rollback and every started slab.
        max_total_work: 10_000,
    };
    let mut anchor_rows = [anchor_row];
    let native_quote = {
        let anchor_prepared = prepare_eb_rolling_panel(&anchor_rows, &anchor_config).unwrap();
        let evaluation = evaluate_eb_rolling_panel(&anchor_prepared, &[0.0]).unwrap();
        assert!(evaluation.native_quotes[0].is_finite());
        assert!(evaluation.quote_jacobian[0][0].is_finite());
        assert_eq!(
            evaluation.branch_status[0],
            DeliveryDerivativeStatus::InterpolationKnot
        );
        evaluation.native_quotes[0]
    };
    anchor_rows[0].quote = DeliveryFitQuote::CashPerPosition {
        target: native_quote,
        weight: 1.0,
        scale: 1.0,
    };
    let anchor_prepared = prepare_eb_rolling_panel(&anchor_rows, &anchor_config).unwrap();
    let fit = calibrate_eb_rolling_pledge_panel_joint(&anchor_prepared).unwrap();
    assert_eq!(fit.quote_risk.status, EbRollingPanelRiskStatus::Nonsmooth);
    assert!(fit.quote_risk.by_quote.is_none());
}

#[test]
fn w16_mutable_smile_is_validated_before_far_strike_or_tenor_queries() {
    let mut smile = AdSviSmile::try_new(100.0, 1.0, 0.01, 0.2, 0.0, 0.0, 0.1).unwrap();
    smile.a = -0.1;
    let source = EquityVolSmileSource::Svi(smile);
    assert!(source.implied_vol_at_strike(1_000.0).is_err());
    assert!(source.implied_vol_at(2.0, 1_000.0).is_err());
    let sabr =
        EquityVolSmileSource::Sabr(AdSabrSmile::try_new(100.0, 1.0, 0.2, 1.0, 0.0, 0.0).unwrap());
    assert!((sabr.implied_vol_at(0.0, 100.0).unwrap() - 0.2).abs() < 1e-14);
}
#[test]
fn w16_checked_borrow_carry_retains_requested_tenor() {
    let (_, mut m) = fixture(10.0);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 1.0],
        values: vec![0.01, 0.05],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    assert_eq!(
        m.borrow_view()
            .effective_carry_drain(1.0, 0.02, 0.3)
            .unwrap(),
        0.05
    );
}
#[test]
fn w16_scalar_condition_uses_analytic_local_slope_not_bracket_range() {
    assert_eq!(
        scalar_calibration_condition(Some(2.0)).unwrap(),
        ScalarCalibrationCondition::Available {
            spectral_condition: 1.0,
            absolute_inverse_response: 0.5
        }
    );
    assert_eq!(
        scalar_calibration_condition(None).unwrap(),
        ScalarCalibrationCondition::Unavailable
    );
    assert_eq!(
        scalar_calibration_condition(Some(0.0)).unwrap(),
        ScalarCalibrationCondition::Singular
    );
    assert!(scalar_calibration_condition(Some(f64::NAN)).is_err());
}

fn w16_eb_anchor(run: impl FnOnce(EbRollingPanelRow<'_>, EbRollingPanelFitConfig)) {
    let (contract, mut market) = fixture(100.0);
    market.spot = 100.0;
    market.equity_surface.as_mut().unwrap().spot = 100.0;
    market.credit_curve = None;
    market.credit_recovery = None;
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.1],
            underlying_only: vec![0.1],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.0 },
    };
    let delivery = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: false,
    };
    let collateral = EbRollingCollateralTerms {
        share_levels: &[1.0],
        initial_level: 0,
        observation_dates: &[],
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            window_days: 1,
            required_days: 1,
            direction: TriggerDirection::AtMost,
            missing_policy: MissingObservationPolicy::Skip,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.0,
        liquidation_haircut: 0.0,
        pending_segregated_fraction: 0.0,
        pending_unsecured_recovery: 0.0,
        pending_fixed_cash_recovery: 0.0,
    };
    let clauses = DeliveryClauseConfig::default();
    let numerics = EbRollingPledgePideConfig {
        rolling: w13_panel_numerics(),
        poisson_tail_tolerance: 1e-10,
        max_uniformization_terms: 32,
        max_collateral_states: 2,
    };
    let loadings = [EbRollingPanelLoading {
        column: 0,
        parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
            EbTwoNameRiskParameter::CommonIntensityPillar(0),
        )),
        coefficient: 1.0,
    }];
    let row = EbRollingPanelRow {
        row_id: "w16-anchor",
        contract: &contract,
        market: &market,
        model: &model,
        delivery: &delivery,
        collateral: &collateral,
        clauses: &clauses,
        future_sessions: &[],
        spreads: DeliverySpreads::default(),
        numerics: &numerics,
        instrument: EbRollingPanelInstrument::Anchor(EbTwoNameAnchor::Survival {
            name: EbCreditName::Issuer,
            time: 1.0,
        }),
        quote: DeliveryFitQuote::CashPerPosition {
            target: (-0.15_f64).exp(),
            weight: 1.0,
            scale: 1.0,
        },
        loadings: &loadings,
        oas_reference: None,
    };
    let config = EbRollingPanelFitConfig {
        solver: CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.0],
            bounds: vec![(-0.04, 0.04)],
            scales: vec![1.0],
            prior_center: vec![0.0],
            prior_precision: vec![0.0],
            ..Default::default()
        },
        transforms: vec![],
        quote_risk_method: EbRollingPanelRiskMethod::ExactSquareIft,
        quote_tolerance: 1e-8,
        inverse_backward_tolerance: 1e-10,
        max_rows: 4,
        max_total_work: 1_000_000,
    };
    run(row, config);
}
#[test]
fn w16_eb_quote_admission_and_unsupported_anchor_loading() {
    w16_eb_anchor(|mut row, cfg| {
        for (target, weight, scale) in [
            (f64::NAN, 1.0, 1.0),
            (1.0, f64::NAN, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 0.0),
        ] {
            row.quote = DeliveryFitQuote::CashPerPosition {
                target,
                weight,
                scale,
            };
            assert!(prepare_eb_rolling_panel(std::slice::from_ref(&row), &cfg).is_err());
        }
        row.quote = DeliveryFitQuote::CashPerPosition {
            target: 1.0,
            weight: 1.0,
            scale: 1.0,
        };
        let unsupported = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(
                EbRollingPledgeRiskParameter::MaintenanceThreshold,
            ),
            coefficient: 1.0,
        }];
        let row = EbRollingPanelRow {
            loadings: &unsupported,
            ..row
        };
        assert!(prepare_eb_rolling_panel(std::slice::from_ref(&row), &cfg).is_err());
    });
}
#[test]
fn w16_eb_charted_prior_and_refinement_are_not_identity_stubs() {
    w16_eb_anchor(|mut row, mut cfg| {
        cfg.transforms = vec![EbRollingPanelTransform::LogAbove { floor: 0.0 }];
        cfg.solver.initial_shifts = vec![-4.0];
        cfg.solver.bounds = vec![(-5.0, -3.0)];
        cfg.solver.prior_precision = vec![1.0];
        cfg.solver.validate_refinement = true;
        row.quote = DeliveryFitQuote::CashPerPosition {
            target: (-0.15_f64 - (-4.0_f64).exp()).exp(),
            weight: 1.0,
            scale: 1.0,
        };
        let rows = [row];
        let p = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
        let f = calibrate_eb_rolling_pledge_panel_joint(&p).unwrap();
        assert!(f.fit.fitted_shifts[0] < (-4.0_f64).exp());
        assert_eq!(f.fit.refinement_quote_changes, vec![0.0]);
        assert!(f.fit.validation_rollbacks > 0);
    });
}
#[test]
fn w16_eb_oas_identity_at_interior_and_both_endpoints() {
    w16_eb_anchor(|row, mut cfg| {
        let delivery = ResolvedConversionDelivery {
            election_date: row.contract.valuation_date,
            settlement_date: row.contract.valuation_date.add_days(2),
            shares: 0.0,
            fixed_cash: 100.0,
            election_value_for_recovery: 100.0,
        };
        let loads = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::LiquidityOas,
            )),
            coefficient: 1.0,
        }];
        let reference = EbRollingPanelOasReference {
            market: row.market,
            model: row.model,
            delivery: row.delivery,
            collateral: row.collateral,
            clauses: row.clauses,
            future_sessions: &[],
            spreads: DeliverySpreads::default(),
            bracket: (-0.02, 0.02),
        };
        let rows = [EbRollingPanelRow {
            instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::FrozenDelivery {
                delivery: &delivery,
                state: EbNameState::BothAlive,
                segregated_shares_at_election: 0.0,
            }),
            loadings: &loads,
            oas_reference: Some(&reference),
            quote: DeliveryFitQuote::Bond {
                quote: quote(0.0, QuoteConvention::Oas),
                scale: 1.0,
            },
            ..row
        }];
        cfg.solver.bounds = vec![(-0.02, 0.02)];
        let p = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
        for x in [-0.02, 0.0, 0.02] {
            let e = evaluate_eb_rolling_panel(&p, &[x]).unwrap();
            assert!((e.native_quotes[0] - x).abs() < 1e-11);
            assert!((e.quote_jacobian[0][0] - 1.0).abs() < 1e-10);
        }
    });
}

#[test]
fn w16_eb_cancelling_loadings_are_aggregated_before_affine_box_checks() {
    w16_eb_anchor(|row, cfg| {
        for coefficients in [[1e16, 1.0, -1e16], [-1e16, 1e16, 1.0], [1.0, -1e16, 1e16]] {
            let loadings = coefficients.map(|coefficient| EbRollingPanelLoading {
                coefficient,
                ..row.loadings[0]
            });
            let rows = [EbRollingPanelRow {
                loadings: &loadings,
                ..row
            }];
            let p = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
            let e = evaluate_eb_rolling_panel(&p, &[0.01]).unwrap();
            assert!((e.native_quotes[0] - (-0.16_f64).exp()).abs() < 1e-14);
        }
        let rate = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::ParallelRate,
            )),
            coefficient: 1.0,
        }];
        let rows = [EbRollingPanelRow {
            loadings: &rate,
            ..row
        }];
        let p = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
        assert_eq!(
            evaluate_eb_rolling_panel(&p, &[0.01])
                .unwrap()
                .quote_jacobian[0][0],
            0.0
        );
    });
}

#[test]
fn w16_eb_default_closeout_tie_withholds_only_the_affected_lane() {
    w16_eb_anchor(|row, _| {
        let mut model = row.model.clone();
        model.intensities.underlying_only.fill(0.0);
        model.intensities.common.fill(0.0);
        model.live_default = EbLiveDefaultSettlement::GreaterOfCashAndShares {
            cash_recovery: 0.4,
            fraction_of_conversion_shares: 0.4,
        };
        let mut market = row.market.clone();
        market.discount_curve.discounts.fill(1.0);
        market.borrow_curve = None;
        market.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
        let mut spec = row.contract.spec.spec.clone();
        spec.conversion.suspension_windows = vec![ConversionSuspension {
            start_date: row.contract.valuation_date,
            end_date: spec.maturity_date,
        }];
        let contract = resolve_contract(
            spec.validate().unwrap(),
            &row.contract.calendar,
            row.contract.valuation_date,
            None,
        )
        .unwrap();
        let parameters = [
            EbTwoNameRiskParameter::LiveCashRecovery,
            EbTwoNameRiskParameter::PendingBorrow,
        ];
        let report = price_eb_two_name_jump_delivery_with_tangents(
            &contract,
            &market,
            &model,
            EbTwoNameClaim::LiveConvertible,
            row.delivery,
            row.clauses,
            DeliverySpreads::default(),
            &EbTwoNamePideConfig {
                spot_nodes: 3,
                time_steps_per_year: 2,
                ..Default::default()
            },
            &EbTwoNameTangentRequest {
                parameters: &parameters,
            },
        )
        .unwrap();
        assert!(report.sensitivities[0].price.is_none());
        assert!(report.sensitivities[1].price.is_some());
    });
}

#[test]
fn smooth_ad_cb_par_scale_positive_otm_delta_forced_conversion_and_afv_agreement() {
    // 1. Par-scale pricing (~100, never ~200) and strictly non-negative equity delta across moneyness.
    let (contract, mut market) = fixture(10.0);
    for (spot, expected_lo, expected_hi) in [
        (3.0, 90.0, 105.0),   // deep OTM: near bond floor (~98), never ~200
        (7.0, 95.0, 110.0),   // OTM
        (10.0, 105.0, 120.0), // ATM: bond floor + call (~110), never ~200
        (15.0, 148.0, 165.0), // ITM
        (25.0, 248.0, 260.0), // deep ITM: tracks parity (~250)
    ] {
        market.spot = spot;
        market.equity_surface.as_mut().unwrap().spot = spot;
        let g = smooth_ad_cb_greeks(&contract, &market, 0.05).unwrap();
        assert!(
            (expected_lo..=expected_hi).contains(&g.approx_price),
            "spot={spot}: unexpected price {} not in [{expected_lo}, {expected_hi}]",
            g.approx_price
        );
        assert!(
            g.delta >= 0.0,
            "spot={spot}: OTM/ITM delta must be non-negative, got {}",
            g.delta
        );
        if spot >= 5.0 {
            assert!(
                g.delta > 0.0,
                "spot={spot}: delta must be strictly positive, got {}",
                g.delta
            );
        }
    }

    // 2. Forced conversion parity under issuer call: max(min(V, K_call), parity).
    let mut callable_spec = contract.spec.spec.clone();
    callable_spec.issuer_calls.push(IssuerCallWindow {
        start_date: contract.valuation_date.add_days(1),
        end_date: callable_spec.maturity_date.add_days(-1),
        price: 105.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    let callable = resolve_contract(
        callable_spec.validate().unwrap(),
        &contract.calendar,
        contract.valuation_date,
        None,
    )
    .unwrap();
    // Moderately ITM (parity = 102 < call = 105 < uncalled ~ 112): capped near 105.
    market.spot = 10.2;
    market.equity_surface.as_mut().unwrap().spot = 10.2;
    let capped = smooth_ad_cb_greeks(&callable, &market, 0.02).unwrap();
    assert!(
        (capped.approx_price - 105.0).abs() < 0.2,
        "callable cap mismatch: {}",
        capped.approx_price
    );
    assert!(capped.delta >= 0.0);

    // Forced conversion (parity = 140 > call = 105): holder converts for parity = 140!
    market.spot = 14.0;
    market.equity_surface.as_mut().unwrap().spot = 14.0;
    let forced = smooth_ad_cb_greeks(&callable, &market, 0.02).unwrap();
    assert!(
        (forced.approx_price - 140.0).abs() < 0.1,
        "forced conversion must track parity 140, got {}",
        forced.approx_price
    );
    assert!(
        (forced.delta - 10.0).abs() < 0.1,
        "forced conversion delta should approach conversion ratio 10, got {}",
        forced.delta
    );

    // 3. eval_smooth_tf_lattice (lattice_ad_cb_greeks) agreement with price_afv_pde
    // under high hazard when equity_loss == 1.0 (AFV jump-to-zero).
    let mut zc_spec = contract.spec.spec.clone();
    zc_spec.coupons.clear();
    zc_spec.conversion.window_start = zc_spec.maturity_date;
    let zc_contract = resolve_contract(
        zc_spec.validate().unwrap(),
        &contract.calendar,
        contract.valuation_date,
        None,
    )
    .unwrap();
    let (_, mut zc_market) = fixture(10.0);
    zc_market.spot = 11.5;
    zc_market.equity_surface.as_mut().unwrap().spot = 11.5;
    zc_market.equity_surface.as_mut().unwrap().flat_volatility = 0.30;
    // Exact zero-recovery AFV match at high hazard (h = 0.25): equity excess MUST be hazard-discounted!
    zc_market.credit_recovery = Some(0.0);
    zc_market
        .credit_curve
        .as_mut()
        .unwrap()
        .hazard_rates
        .fill(0.25);

    let afv_zero_rec = price_afv_pde(
        &zc_contract,
        &zc_market,
        &AfvPdeConfig {
            spot_nodes: 201,
            time_steps: 160,
            smoothing_width: 0.0,
            ..Default::default()
        },
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    let lat_zero_rec = lattice_ad_cb_greeks(&zc_contract, &zc_market, 160, 1e-4).unwrap();
    assert!(
        (lat_zero_rec.total_price - afv_zero_rec.total_price).abs() < 0.25,
        "zero-recovery AFV jump-to-zero mismatch: lattice={} vs afv={}",
        lat_zero_rec.total_price,
        afv_zero_rec.total_price
    );

    // Standard 40% recovery high-hazard agreement: close to AFV (not inflated by risk-free equity discounting).
    zc_market.credit_recovery = Some(0.40);
    let afv_rec = price_afv_pde(
        &zc_contract,
        &zc_market,
        &AfvPdeConfig {
            spot_nodes: 201,
            time_steps: 160,
            smoothing_width: 0.0,
            ..Default::default()
        },
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    let lat_rec = lattice_ad_cb_greeks(&zc_contract, &zc_market, 160, 1e-4).unwrap();
    assert!(
        (lat_rec.total_price - afv_rec.total_price).abs() < 0.25,
        "40%-recovery AFV mismatch: lattice={} vs afv={}",
        lat_rec.total_price,
        afv_rec.total_price
    );

    // 4. Seasoned CB: expired holder puts and expired/hard-protected issuer calls must not
    //    floor or cap smooth_ad_cb_greeks.
    let d = |y, m, d| Date::from_ymd(y, m, d).unwrap();
    let mut seasoned_spec = contract.spec.spec.clone();
    seasoned_spec.issue_date = d(2024, 1, 2);
    seasoned_spec.listing_date = d(2024, 1, 3);
    seasoned_spec.maturity_date = d(2025, 1, 2);
    seasoned_spec.coupons = vec![CouponPeriod {
        start_date: d(2024, 1, 2),
        end_date: d(2025, 1, 2),
        payment_date: d(2025, 1, 2),
        kind: CouponKind::Fixed { rate: 0.02 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    }];
    seasoned_spec.conversion.window_start = d(2024, 1, 3);
    seasoned_spec.conversion.window_end = d(2025, 1, 2);
    seasoned_spec.holder_puts.push(HolderPutWindow {
        start_date: d(2024, 2, 1),
        end_date: d(2024, 3, 29),
        price: 104.0,
        notice_days: 0,
        trigger: None,
        clean_price: false,
    });
    seasoned_spec.issuer_calls.push(IssuerCallWindow {
        start_date: d(2024, 2, 1),
        end_date: d(2024, 3, 29),
        price: 102.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    let seasoned = resolve_contract(
        seasoned_spec.validate().unwrap(),
        &contract.calendar,
        d(2024, 7, 1),
        None,
    )
    .unwrap();
    let mut seasoned_mkt = market.clone();
    seasoned_mkt.valuation_date = d(2024, 7, 1);
    seasoned_mkt.discount_curve.reference_date = d(2024, 7, 1);
    seasoned_mkt.credit_curve.as_mut().unwrap().reference_date = d(2024, 7, 1);
    seasoned_mkt.equity_surface.as_mut().unwrap().valuation_date = d(2024, 7, 1);
    seasoned_mkt.spot = 3.0;
    seasoned_mkt.equity_surface.as_mut().unwrap().spot = 3.0;
    let g_otm = smooth_ad_cb_greeks(&seasoned, &seasoned_mkt, 0.05).unwrap();
    assert!(
        g_otm.approx_price < 101.5 && g_otm.rho < -0.1,
        "expired put wrongly floored seasoned CB: price={}, rho={}",
        g_otm.approx_price,
        g_otm.rho
    );

    seasoned_mkt.spot = 10.5;
    seasoned_mkt.equity_surface.as_mut().unwrap().spot = 10.5;
    let g_itm = smooth_ad_cb_greeks(&seasoned, &seasoned_mkt, 0.05).unwrap();
    assert!(
        g_itm.approx_price > 106.0,
        "expired call wrongly capped seasoned CB: price={}",
        g_itm.approx_price
    );
}

#[test]
fn eb_rolling_diagnostic_quotes_and_fit_consistency() {
    w16_eb_anchor(|row, cfg| {
        let rows = [
            EbRollingPanelRow {
                row_id: "diagnostic",
                quote: DeliveryFitQuote::CashPerPosition {
                    target: 0.5,
                    weight: 0.0,
                    scale: 1.0,
                },
                ..row
            },
            row,
        ];
        let panel = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
        let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        let risk = checked_eb_rolling_panel_quote_risk(&panel, &fit).unwrap();
        assert_eq!(risk.status, EbRollingPanelRiskStatus::Available);
        let inverse = risk.by_quote.unwrap();
        assert_eq!(inverse[0], [0.0]);
        assert!((inverse[1][0] + 0.15_f64.exp()).abs() < 1e-13);
        for change in 0..4 {
            let mut bad = fit.clone();
            bad.primal_rollbacks = 0;
            match change {
                0 => bad.standardized_residuals[1] = 1.0,
                1 => bad.quote_jacobian[1][0] = 42.0,
                2 => {
                    bad.model_quotes[0] = 0.5;
                    bad.standardized_residuals[0] = 0.0;
                }
                _ => bad.branch_status[1] = DeliveryDerivativeStatus::InterpolationKnot,
            }
            assert!(checked_eb_rolling_panel_quote_risk(&panel, &bad).is_err());
        }
    });
}

#[test]
fn eb_rolling_duplicate_anchors_report_the_data_rank_even_with_a_prior() {
    w16_eb_anchor(|row, mut cfg| {
        cfg.solver.initial_shifts = vec![0.0; 2];
        cfg.solver.bounds = vec![(-0.01, 0.01); 2];
        cfg.solver.scales = vec![1.0; 2];
        cfg.solver.prior_center = vec![0.0; 2];
        cfg.solver.prior_precision = vec![0.0, 1.0];
        let loads = [
            row.loadings[0],
            EbRollingPanelLoading {
                column: 1,
                ..row.loadings[0]
            },
        ];
        let rows = [
            EbRollingPanelRow {
                loadings: &loads,
                ..row
            },
            EbRollingPanelRow {
                row_id: "duplicate",
                loadings: &loads,
                ..row
            },
        ];
        let panel = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
        let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap();
        assert_eq!(fit.fit.effective_rank, 1);
        assert_eq!(fit.quote_risk.effective_rank, 1);
        assert!(fit.quote_risk.by_quote.is_none());
    });
}

#[test]
fn eb_rolling_rejects_inconsistent_marked_hazard_shapes_and_pillars() {
    w16_eb_anchor(|row, cfg| {
        let mut model = row.model.clone();
        model.intensities.issuer_only.clear();
        let broken = [EbRollingPanelRow {
            model: &model,
            ..row
        }];
        assert!(prepare_eb_rolling_panel(&broken, &cfg).is_err());
        let loads = [EbRollingPanelLoading {
            parameter: EbRollingPanelParameter::CommonHazardAtFixedMarginalsPillar(1),
            ..row.loadings[0]
        }];
        let broken = [EbRollingPanelRow {
            loadings: &loads,
            ..row
        }];
        assert!(prepare_eb_rolling_panel(&broken, &cfg).is_err());
    });
}

#[test]
fn eb_rolling_joint_survival_combines_all_primitive_tangents_in_one_column() {
    w16_eb_anchor(|row, mut cfg| {
        cfg.solver.bounds[0] = (-1e-18, 1e-18);
        let mut loads = [
            EbRollingPanelLoading {
                parameter: EbRollingPanelParameter::IssuerMarginalHazardPillar(0),
                coefficient: 0.125,
                ..row.loadings[0]
            },
            EbRollingPanelLoading {
                parameter: EbRollingPanelParameter::UnderlyingMarginalHazardPillar(0),
                coefficient: -1e16,
                ..row.loadings[0]
            },
            EbRollingPanelLoading {
                coefficient: 1e16,
                ..row.loadings[0]
            },
        ];
        for _ in 0..3 {
            loads.rotate_left(1);
            let rows = [EbRollingPanelRow {
                instrument: EbRollingPanelInstrument::Anchor(EbTwoNameAnchor::JointSurvival {
                    time: 1.0,
                }),
                loadings: &loads,
                ..row
            }];
            let p = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
            let e = evaluate_eb_rolling_panel(&p, &[0.0]).unwrap();
            let expected = -0.125 * (-0.25_f64).exp();
            assert!((e.quote_jacobian[0][0] - expected).abs() < 1e-14);
            assert!((e.cash_jacobian[0][0] - expected).abs() < 1e-14);
        }
    });
}
fn with_w9_delivery_row(run: impl FnOnce(CbDeliveryPanelRow<'_>, CbDeliveryCalibrationConfig)) {
    let (c, m) = w9_delivery_row_fixture(2, 2);
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let mut cfg = CbDeliveryCalibrationConfig {
        initial_shifts: vec![0.01],
        bounds: vec![(0.01, 0.01)],
        ..Default::default()
    };
    cfg.pide.afv.spot_nodes = 15;
    cfg.pide.afv.time_steps = 8;
    cfg.pide.afv.smoothing_width = 0.0;
    run(
        CbDeliveryPanelRow {
            contract: &c,
            market: &m,
            jumps: None,
            delivery: &policy,
            clauses: &DeliveryClauseConfig::default(),
            claim: DeliveryPanelClaim::LiveConvertible,
            quote: DeliveryFitQuote::CashPerPosition {
                target: 200.0,
                weight: 1.0,
                scale: 1.0,
            },
            spreads: DeliverySpreads {
                include_pending_share_oas: true,
                ..Default::default()
            },
            loadings: &[],
            oas_reference: None,
        },
        cfg,
    )
}

#[test]
fn w9_delivery_rejects_malformed_discount_pillar_before_trial() {
    with_w9_delivery_row(|row, cfg| {
        let mut market = row.market.clone();
        market.discount_curve.discounts.pop();
        let loadings = [DeliveryParameterLoading {
            parameter: DeliveryFitParameter::Market(JumpRiskParameter::DiscountPillar(2)),
            column: 0,
            coefficient: 1.0,
        }];
        assert!(
            calibrate_cb_delivery_clause_panel_joint(
                &[CbDeliveryPanelRow {
                    market: &market,
                    loadings: &loadings,
                    ..row
                }],
                &cfg
            )
            .is_err()
        );
    });
}

#[test]
fn w9_delivery_loading_cancellation_keeps_the_price_and_derivative() {
    with_w9_delivery_row(|row, cfg| {
        let price = |coefficients: &[f64]| {
            let loadings: Vec<_> = coefficients
                .iter()
                .map(|&coefficient| DeliveryParameterLoading {
                    parameter: DeliveryFitParameter::LiquidityOas,
                    column: 0,
                    coefficient,
                })
                .collect();
            calibrate_cb_delivery_clause_panel_joint(
                &[CbDeliveryPanelRow {
                    loadings: &loadings,
                    ..row
                }],
                &cfg,
            )
            .unwrap()
        };
        let single = price(&[1.0]);
        for coefficients in [[1e16, 1.0, -1e16], [1e16, -1e16, 1.0], [-1e16, 1.0, 1e16]] {
            let grouped = price(&coefficients);
            assert_eq!(grouped.model_quotes, single.model_quotes);
            assert_eq!(grouped.quote_jacobian, single.quote_jacobian);
            assert_eq!(grouped.cash_jacobian, single.cash_jacobian);
        }
    });
}

#[test]
fn w9_delivery_cancels_parallel_and_pillar_shifts_before_exponentiation() {
    with_w9_delivery_row(|row, cfg| {
        let mut market = row.market.clone();
        market.discount_curve =
            ql_curves::DiscountCurve::new(row.contract.valuation_date, vec![1.0], vec![1.0]);
        let base = CbDeliveryPanelRow {
            market: &market,
            ..row
        };
        let loadings = [
            (JumpRiskParameter::ParallelRate, 1e6),
            (JumpRiskParameter::DiscountPillar(0), -1e6),
        ]
        .map(|(p, coefficient)| DeliveryParameterLoading {
            parameter: DeliveryFitParameter::Market(p),
            column: 0,
            coefficient,
        });
        let clean = calibrate_cb_delivery_clause_panel_joint(&[base], &cfg).unwrap();
        let fit = calibrate_cb_delivery_clause_panel_joint(
            &[CbDeliveryPanelRow {
                loadings: &loadings,
                ..base
            }],
            &cfg,
        )
        .unwrap();
        assert_eq!(clean.model_quotes, fit.model_quotes);
        assert_eq!(fit.quote_jacobian, vec![vec![0.0]]);
    })
}

#[test]
fn w9_delivery_immutable_oas_accepts_the_exact_reference_endpoint() {
    with_w9_delivery_row(|row, cfg| {
        let loadings = [DeliveryParameterLoading {
            parameter: DeliveryFitParameter::LiquidityOas,
            column: 0,
            coefficient: 1.0,
        }];
        let reference = DeliveryOasReference {
            market: row.market,
            jumps: None,
            spreads: row.spreads,
            bracket: (0.01, 0.20),
        };
        let base = CbDeliveryPanelRow {
            loadings: &loadings,
            ..row
        };
        let plain = calibrate_cb_delivery_clause_panel_joint(&[base], &cfg).unwrap();
        let fit = calibrate_cb_delivery_clause_panel_joint(
            &[CbDeliveryPanelRow {
                oas_reference: Some(reference),
                quote: DeliveryFitQuote::Bond {
                    quote: quote(0.01, QuoteConvention::Oas),
                    scale: 1.0,
                },
                ..base
            }],
            &cfg,
        )
        .unwrap();
        assert_eq!(fit.model_quotes, [0.01]);
        assert!((fit.quote_jacobian[0][0] - 1.0).abs() < 1e-12);
        assert!(fit.primal_rollbacks <= 4 * plain.primal_rollbacks);
    })
}

#[test]
fn w9_inexact_spread_fit_does_not_publish_an_inverse() {
    with_w9_delivery_row(|row, cfg| {
        let loadings = [DeliveryParameterLoading {
            parameter: DeliveryFitParameter::LiquidityOas,
            column: 0,
            coefficient: 1.0,
        }];
        let initial = calibrate_cb_delivery_clause_panel_joint(&[row], &cfg)
            .unwrap()
            .model_quotes[0];
        let spread = CbDeliveryOasBorrowConfig {
            max_iterations: 1,
            gradient_tolerance: 1e-30,
            quote_tolerance: 0.1,
            fixed: [None, Some(0.0)],
            pide: cfg.pide,
            ..Default::default()
        };
        let fit = solve_cb_delivery_oas_and_implied_borrow(
            &[CbDeliveryPanelRow {
                loadings: &loadings,
                quote: DeliveryFitQuote::CashPerPosition {
                    target: initial - 0.03,
                    weight: 1.0,
                    scale: 1.0,
                },
                ..row
            }],
            &spread,
        )
        .unwrap();
        assert!(!fit.converged);
        assert!(fit.quote_sensitivities.is_none(), "{fit:?}");
    })
}

#[test]
fn w9_delivery_inverse_tracks_the_scaled_parameter_units() {
    with_w9_delivery_row(|row, cfg| {
        let (long, market) = w9_delivery_row_fixture(7, 2);
        let other = CbDeliveryPanelRow {
            contract: &long,
            market: &market,
            ..row
        };
        let targets = calibrate_cb_delivery_clause_panel_joint(&[row, other], &cfg)
            .unwrap()
            .model_quotes;
        let solve = |units: f64| {
            let loadings = [
                DeliveryParameterLoading {
                    parameter: DeliveryFitParameter::LiquidityOas,
                    column: 0,
                    coefficient: units,
                },
                DeliveryParameterLoading {
                    parameter: DeliveryFitParameter::DeliveryBorrow,
                    column: 1,
                    coefficient: 1.0,
                },
            ];
            let rows = [row, other]
                .into_iter()
                .zip(&targets)
                .map(|(r, &target)| CbDeliveryPanelRow {
                    loadings: &loadings,
                    quote: DeliveryFitQuote::CashPerPosition {
                        target,
                        weight: 1.0,
                        scale: 1.0,
                    },
                    ..r
                })
                .collect::<Vec<_>>();
            let config = CheckedCbDeliveryOasBorrowConfig {
                base: CbDeliveryOasBorrowConfig {
                    bounds: [(-0.2 / units, 0.5 / units), (-0.2, 0.5)],
                    scales: [1.0 / units, 1.0],
                    pide: cfg.pide,
                    ..Default::default()
                },
                ..Default::default()
            };
            let fit = checked_solve_cb_delivery_oas_and_implied_borrow(&rows, &config).unwrap();
            assert!(fit.converged && fit.identifiable);
            fit.quote_sensitivities
                .expect("scaled, well-conditioned fit")
        };
        let base = solve(1.0);
        for units in [1e-10, 1e10] {
            for (shifted, original) in solve(units).iter().zip(&base) {
                assert!((shifted[0] * units - original[0]).abs() < 1e-10);
                assert!((shifted[1] - original[1]).abs() < 1e-10);
            }
        }
    })
}
#[test]
fn w13_rolling_cancellation_preserves_a_small_base_hazard() {
    with_w9_delivery_row(|row, _| {
        let mut market = row.market.clone();
        market.credit_curve = Some(
            ql_credit::SurvivalProbabilityCurve::try_new(
                market.valuation_date,
                vec![1.0],
                vec![0.2],
            )
            .unwrap(),
        );
        let loading = [
            (JumpRiskParameter::ParallelHazard, 1e16),
            (JumpRiskParameter::HazardPillar(0), -1e16),
        ]
        .map(|(p, coefficient)| CbRollingPanelLoading {
            parameter: CbRollingDeliveryRiskParameter::Market(p),
            column: 0,
            coefficient,
        });
        let config = CbRollingPanelCalibrationConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![1.0],
                bounds: vec![(1.0, 1.0)],
                ..Default::default()
            },
        };
        let target = (-0.2f64).exp();
        let numerics = w13_panel_numerics();
        let bond = CbRollingDeliveryPanelRow {
            market: &market,
            contract: row.contract,
            jumps: None,
            delivery: row.delivery,
            clauses: row.clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            numerics: &numerics,
            loadings: &loading,
            quote: DeliveryFitQuote::CashPerPosition {
                target,
                weight: 1.0,
                scale: 1.0,
            },
            instrument: CbRollingPanelInstrument::Anchor(EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            }),
            oas_reference: None,
        };
        let report = calibrate_cb_rolling_delivery_panel_joint(&[bond], &config).unwrap();
        assert!(
            (report.model_quotes[0] - target).abs() < 2e-14,
            "{report:?}"
        );
        assert_eq!(report.quote_jacobian, vec![vec![0.0]]);
    })
}

#[test]
fn w13_rolling_basis_excludes_opening_coupon_from_the_spread_clock() {
    with_w9_delivery_row(|row, _| {
        let mut spec = row.contract.spec.spec.clone();
        let today = row.contract.valuation_date;
        spec.conversion.mandatory_conversion_date = None;
        spec.coupons = vec![
            CouponPeriod {
                start_date: spec.issue_date,
                end_date: today,
                payment_date: today,
                kind: CouponKind::Fixed { rate: 0.365 },
                day_count: DayCountConvention::Act365Fixed,
                ex_coupon_days: 0,
                fixing_date: None,
            },
            CouponPeriod {
                start_date: today,
                end_date: spec.maturity_date,
                payment_date: spec.maturity_date,
                kind: CouponKind::Fixed { rate: 0.0 },
                day_count: DayCountConvention::Act365Fixed,
                ex_coupon_days: 0,
                fixing_date: None,
            },
        ];
        let c = resolve_contract(
            spec.validate().unwrap(),
            &row.contract.calendar,
            today,
            None,
        )
        .unwrap();
        let mut market = row.market.clone();
        market.spot = 50.0;
        market.equity_surface.as_mut().unwrap().spot = 50.0;
        market.borrow_curve = None;
        let numerics = w13_panel_numerics();
        let mut bond = CbRollingDeliveryPanelRow {
            market: &market,
            contract: &c,
            jumps: None,
            delivery: row.delivery,
            clauses: row.clauses,
            spreads: DeliverySpreads {
                liquidity_oas: 0.05,
                ..Default::default()
            },
            future_sessions: &[],
            numerics: &numerics,
            loadings: &[],
            quote: DeliveryFitQuote::CashPerPosition {
                target: 100.0,
                weight: 1.0,
                scale: 1.0,
            },
            instrument: CbRollingPanelInstrument::Bond,
            oas_reference: None,
        };
        let calibration = CbRollingPanelCalibrationConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![0.0],
                bounds: vec![(0.0, 0.0)],
                ..Default::default()
            },
        };
        let target = calibrate_cb_rolling_delivery_panel_joint(&[bond], &calibration)
            .unwrap()
            .model_quotes[0];
        bond.quote = DeliveryFitQuote::CashPerPosition {
            target,
            weight: 1.0,
            scale: 1.0,
        };
        let basis = solve_cb_rolling_clause_delivery_basis(
            &[bond],
            &CbRollingClauseDeliveryBasisConfig {
                calibration,
                quote_tolerance: 1e-8,
                attribution_oas_bracket: (-10.0, 10.0),
            },
        )
        .unwrap();
        let a = &basis.attribution[0];
        assert!(
            (a.stage_values[0] - 100.1).abs() < 1e-9,
            "{:?}",
            a.stage_values
        );
        for (&value, &oas) in a.stage_values.iter().zip(&a.stage_debt_equivalent_oas) {
            assert!((value - 0.1 - 100.0 * (-oas * 2.0 / 365.0).exp()).abs() < 1e-9);
        }
    })
}
#[test]
fn w9_zero_weight_diagnostics_do_not_overflow_the_loss() {
    with_w9_delivery_row(|row, cfg| {
        let diagnostic = CbDeliveryPanelRow {
            quote: DeliveryFitQuote::CashPerPosition {
                target: 1e200,
                weight: 0.0,
                scale: 1.0,
            },
            ..row
        };
        let single = calibrate_cb_delivery_clause_panel_joint(&[row], &cfg).unwrap();
        let both = calibrate_cb_delivery_clause_panel_joint(&[row, diagnostic], &cfg).unwrap();
        assert_eq!(single.weighted_objective, both.weighted_objective);
        assert_eq!(both.standardized_residuals[1], -1e200);
    })
}

#[test]
fn w9_fixed_spreads_still_validate_the_original_bounds() {
    with_w9_delivery_row(|row, cfg| {
        let config = CbDeliveryOasBorrowConfig {
            bounds: [(f64::NAN, 0.2), (-0.2, 0.2)],
            fixed: [Some(0.0), Some(0.0)],
            pide: cfg.pide,
            ..Default::default()
        };
        assert!(solve_cb_delivery_oas_and_implied_borrow(&[row], &config).is_err());
    })
}

#[test]
fn w9_one_fitted_column_spans_many_primitive_pillars() {
    with_w9_delivery_row(|row, cfg| {
        let mut market = row.market.clone();
        let n = 33;
        market.credit_curve = Some(
            ql_credit::SurvivalProbabilityCurve::try_new(
                market.valuation_date,
                (1..=n).map(|d| d as f64 / 365.0).collect(),
                vec![0.1; n],
            )
            .unwrap(),
        );
        let loadings: Vec<_> = (0..n)
            .map(|i| DeliveryParameterLoading {
                parameter: DeliveryFitParameter::Market(JumpRiskParameter::HazardPillar(i)),
                column: 0,
                coefficient: if i == 32 { 2.0 } else { 1.0 },
            })
            .collect();
        let claim = ResolvedConversionDelivery {
            election_date: market.valuation_date,
            settlement_date: market.valuation_date.add_days(n as i32),
            shares: 0.0,
            fixed_cash: 10.0,
            election_value_for_recovery: 10.0,
        };
        let pending = CbDeliveryPanelRow {
            market: &market,
            claim: DeliveryPanelClaim::FrozenDelivery(&claim),
            loadings: &loadings,
            ..row
        };
        let fit = calibrate_cb_delivery_clause_panel_joint(&[pending], &cfg).unwrap();
        let pv = 10.0 * (-(0.1f64 * 33.0 + 0.01 * 34.0) / 365.0).exp();
        assert!((fit.model_quotes[0] - pv).abs() < 2e-10);
        assert!((fit.quote_jacobian[0][0] + pv * 34.0 / 365.0).abs() < 2e-10);
        assert_eq!(fit.quote_jacobian, fit.cash_jacobian);
        assert_eq!(fit.primal_rollbacks, 2);
        assert_eq!(fit.transport_steps, 2 * n);
    })
}

#[test]
fn w9_inactive_prior_skips_unrepresentable_distance() {
    with_w9_delivery_row(|row, mut cfg| {
        let plain = calibrate_cb_delivery_clause_panel_joint(&[row], &cfg).unwrap();
        cfg.initial_shifts[0] = 1e308;
        cfg.bounds[0] = (1e308, 1e308);
        cfg.prior_center[0] = -1e308;
        let shifted = calibrate_cb_delivery_clause_panel_joint(&[row], &cfg).unwrap();
        assert_eq!(plain.weighted_objective, shifted.weighted_objective);
    })
}

#[test]
fn scalar_calibration_does_not_depend_on_the_common_quote_weight() {
    let (c, m) = fixture(10.0);
    let price = value(
        &c,
        &shifted(&m, 0.0, 0.04),
        model(),
        QuoteConvention::DirtyPrice,
    );
    for weight in [1.0, 1e-12, 1e-180, 1e200] {
        let oas_obj = CbCalibrationObjective {
            convention: QuoteConvention::Oas,
            ..Default::default()
        };
        let target = CalibrationQuote {
            weight,
            ..quote(0.01, QuoteConvention::Oas)
        };
        let oas = CbCalibrator::implied_oas(&c, &m, model(), &target, &oas_obj).unwrap();
        assert!((oas.parameter - 0.01).abs() < 1e-10, "{oas:?}");
        let vol_obj = CbCalibrationObjective {
            convention: QuoteConvention::DirtyPrice,
            ..Default::default()
        };
        let target = CalibrationQuote {
            weight,
            ..quote(price, QuoteConvention::DirtyPrice)
        };
        let vol = CbCalibrator::implied_volatility(&c, &m, model(), &target, &vol_obj).unwrap();
        let multi =
            CbCalibrator::implied_volatility_quotes(&c, &m, model(), &[target], &vol_obj).unwrap();
        assert!((vol.parameter - 0.34).abs() < 1e-9);
        assert!((multi.parameter - vol.parameter).abs() < 1e-10, "{multi:?}");
        assert!((multi.residual / weight - multi.diagnostics.residuals[0]).abs() < 1e-14);
    }
}

#[test]
fn oas_quote_slope_respects_small_interior_hazards_and_scaled_curvature() {
    let (c, mut m) = fixture(10.0);
    for (delta, hazard, weight, expected) in [
        (None, 0.025, 1.0, 0.5),
        (Some(1e-14), 0.025, 1.0, 0.5),
        (None, 1e-12, 1.0, 0.5),
        (None, 0.0, 1.0, 0.0),
        (None, 0.025, 1e180, 0.5),
        (None, 0.025, 1e-180, 0.5),
    ] {
        m.credit_curve.as_mut().unwrap().hazard_rates.fill(hazard);
        let row = CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote: CalibrationQuote {
                weight,
                ..quote(0.0, QuoteConvention::Oas)
            },
            quote_scale: 1.0,
        };
        let cfg = CbPanelCalibrationConfig {
            model: model(),
            prior_weight: weight,
            huber_delta: delta,
            ..Default::default()
        };
        let fit = calibrate_cb_panel_joint(&[row], &cfg).unwrap();
        assert!(fit.converged);
        assert_eq!(fit.data_jacobian_rank, 1);
        // The interior score is w(x−y)+wx, so dx/dy=1/2 for all positive w.
        assert!(
            (fit.quote_sensitivities_doas_dy[0] - expected).abs() < 1e-14,
            "{fit:?}"
        );
        assert_eq!(fit.quote_sensitivities_dvol_dy, [0.0]);
    }
}

#[test]
fn checked_native_quote_rejects_nonfinite_inputs_and_scales_before_overflow() {
    let (mut c, m) = fixture(10.0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for convention in [
            QuoteConvention::DirtyPrice,
            QuoteConvention::CleanPrice,
            QuoteConvention::Yield,
        ] {
            assert!(model_quote_value_with_market(&c, &m, bad, convention).is_err());
        }
    }
    c.spec.spec.face_per_unit = 1e308;
    assert_eq!(
        model_quote_value(&c, 1e308, QuoteConvention::DirtyPrice),
        100.0
    );
    assert_eq!(
        model_quote_value_with_market(&c, &m, 1e308, QuoteConvention::DirtyPrice).unwrap(),
        100.0
    );
    c.spec.spec.face_per_unit = 0.0;
    assert!(model_quote_value_with_market(&c, &m, 1.0, QuoteConvention::DirtyPrice).is_err());
}

#[test]
fn jump_panel_checks_malformed_curves_scaled_loss_and_reference_endpoints() {
    let (c, m) = fixture(12.0);
    let mut row = CbPanelObservationRow {
        contract: &c,
        market: &m,
        quote: quote(100.0, QuoteConvention::DirtyPrice),
        quote_scale: 1.0,
    };
    let mut cfg = w8_fit_config(
        vec![JumpRiskParameter::ParallelRate],
        vec![0.0],
        vec![(-0.2, 0.2)],
    );
    let mut malformed = m.clone();
    malformed.discount_curve.discounts.clear();
    let pillar = w8_fit_config(
        vec![JumpRiskParameter::DiscountPillar(0)],
        vec![0.0],
        vec![(-0.05, 0.05)],
    );
    assert!(
        calibrate_jump_afv_pide(
            &CbPanelObservationRow {
                market: &malformed,
                ..row
            },
            &pillar
        )
        .is_err()
    );
    row.quote.target = 1e200;
    assert!(matches!(
        calibrate_jump_afv_pide(&row, &cfg),
        Err(CbPricingError::NonFiniteResult)
    ));
    row.quote.weight = 1e-200;
    let f = calibrate_jump_afv_pide(&row, &cfg).unwrap();
    assert!((f.weighted_objective / 5e199 - 1.0).abs() < 1e-12);
    row.quote = quote(0.0, QuoteConvention::Oas);
    for bracket in [(0.0, 0.2), (-0.2, 0.0)] {
        cfg.oas_reference = Some(JumpOasReference {
            model: cfg.initial_model,
            shift_mode: OasShiftMode::ParallelRatesAndCredit,
            bracket,
        });
        let f = calibrate_jump_afv_pide(&row, &cfg).unwrap();
        assert_eq!(f.repriced_quotes, [0.0]);
        assert!((f.quote_jacobian[0][0] - 1.0).abs() < 1e-12);
    }
    cfg.pide.afv.spot_nodes = 13;
    cfg.pide.afv.time_steps = 5;
    cfg.pide.jump_nodes = 5;
    cfg.oas_reference.as_mut().unwrap().bracket = (-0.2, 0.2);
    for shift in [0.0, 0.075] {
        cfg.initial_values[0] = shift;
        let single = calibrate_jump_afv_pide(&row, &cfg).unwrap();
        let other = CbPanelObservationRow {
            quote: quote(0.01, QuoteConvention::Oas),
            quote_scale: 0.25,
            ..row
        };
        let panel = calibrate_cb_jump_panel_joint(&[row, other, row], &cfg).unwrap();
        assert_eq!(panel.primal_solves, single.primal_solves);
        assert_eq!(panel.repriced_quotes, [single.repriced_quotes[0]; 3]);
        assert!((panel.standardized_residuals[1] - (shift - 0.01) / 0.25).abs() < 1e-11);
        assert!(
            panel
                .quote_jacobian
                .iter()
                .all(|r| (r[0] - 1.0).abs() < 1e-11)
        );
        if shift == 0.0 {
            assert_eq!(panel.repriced_quotes[0], 0.0);
            assert!(panel.primal_solves <= 4);
        }
    }
    cfg.oas_reference.as_mut().unwrap().shift_mode = OasShiftMode::CreditOnly;
    // The lower endpoint now produces a negative hazard in the reference law.
    assert!(matches!(
        calibrate_jump_afv_pide(&row, &cfg),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn eb_rolling_verified_reports_reject_changed_data_and_basis_risk() {
    w16_eb_anchor(|row, cfg| {
        let rows = [row];
        let panel = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
        let mut fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap();
        for change in 0..7 {
            let mut bad = fit.fit.clone();
            match change {
                0 => bad.effective_rank = 0,
                1 => bad.data_singular_values[0] *= 2.0,
                2 => bad.condition_number = f64::NAN,
                3 => bad.identifiable = false,
                4 => bad.weighted_objective = 1.0,
                5 => bad.prior_used = true,
                _ => bad.projected_gradient_inf_norm = 1.0,
            }
            assert!(
                checked_eb_rolling_panel_quote_risk(&panel, &bad).is_err(),
                "risk {change}"
            );
        }
        fit.quote_risk.by_quote.as_mut().unwrap()[0][0] = 42.0;
        assert!(attribute_eb_rolling_pledge_panel_basis(&panel, fit, (-1.0, 1.0)).is_err());
    });
}

#[test]
fn joint_fit_keeps_the_solution_and_diagnostic_units_when_all_weights_change() {
    let (c, m) = fixture(10.0);
    let price = value(
        &c,
        &shifted(&m, 0.01, 0.04),
        model(),
        QuoteConvention::DirtyPrice,
    );
    for weight in [1.0, 1e-12, 1e-180, 1e180] {
        let q = [
            (0.01, QuoteConvention::Oas),
            (price, QuoteConvention::DirtyPrice),
        ]
        .map(|(target, kind)| CalibrationQuote {
            weight,
            ..quote(target, kind)
        });
        let rows = q.map(|quote| CbPanelObservationRow {
            contract: &c,
            market: &m,
            quote,
            quote_scale: 1.0,
        });
        let cfg = CbPanelCalibrationConfig {
            model: model(),
            ..Default::default()
        };
        let fit = calibrate_cb_panel_joint(&rows, &cfg).unwrap();
        assert!(fit.converged, "{fit:?}");
        assert!((fit.oas_shift - 0.01).abs() < 1e-8);
        assert!((fit.volatility_shift - 0.04).abs() < 1e-8);
        let one = calibrate_cb_panel_joint(
            &rows[..1],
            &CbPanelCalibrationConfig {
                prior_weight: weight,
                ..cfg
            },
        )
        .unwrap();
        assert!((one.oas_shift - 0.005).abs() < 1e-9);
        let report = CbCalibrator::calibrate_joint_oas_and_volatility_lm(
            &c,
            &m,
            model(),
            &q,
            &CbCalibrationObjective {
                oas_shift_mode: OasShiftMode::CreditOnly,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(report.converged);
        assert!((report.oas - 0.01).abs() < 1e-8 && (report.volatility - 0.34).abs() < 1e-8);
        let expected = report
            .residuals
            .iter()
            .map(|r| 0.5 * weight * r * r)
            .sum::<f64>();
        assert!(
            (report.weighted_objective - expected).abs() <= 1e-12 * expected.max(f64::MIN_POSITIVE)
        );
    }
}

#[test]
fn eb_duplicate_affine_loadings_and_diagnostic_quotes_preserve_survival() {
    w16_eb_anchor(|r, _| {
        let mut cfg = EbTwoNameDeliveryCalibrationConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![0.01],
                bounds: vec![(0.01, 0.01)],
                scales: vec![1.0],
                prior_center: vec![0.0],
                prior_precision: vec![0.0],
                ..Default::default()
            },
            numerics: EbTwoNamePideConfig {
                spot_nodes: 9,
                time_steps_per_year: 4,
                ..Default::default()
            },
        };
        let l = EbTwoNameParameterLoading {
            column: 0,
            parameter: EbTwoNameFitParameter::IssuerMarginalHazardPillar(0),
            coefficient: 1.0,
        };
        let duplicate = [
            EbTwoNameParameterLoading {
                coefficient: 1e20,
                ..l
            },
            l,
            EbTwoNameParameterLoading {
                coefficient: -1e20,
                ..l
            },
        ];
        let row = EbTwoNameDeliveryPanelRow {
            contract: r.contract,
            market: r.market,
            model: r.model,
            delivery: r.delivery,
            pledge: None,
            clauses: r.clauses,
            spreads: r.spreads,
            instrument: EbTwoNamePanelInstrument::Anchor(EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            }),
            quote: r.quote,
            loadings: &duplicate,
            oas_reference: None,
        };
        let f = calibrate_eb_two_name_delivery_panel_joint(&[row], &cfg).unwrap();
        assert!((f.model_quotes[0] - (-0.16_f64).exp()).abs() < 1e-14);
        assert!(
            (f.quote_jacobian[0][0] + f.model_quotes[0]).abs() < 1e-14,
            "{:?}",
            f.quote_jacobian
        );
        let diagnostic = EbTwoNameDeliveryPanelRow {
            quote: DeliveryFitQuote::CashPerPosition {
                target: 1e200,
                weight: 0.0,
                scale: 1.0,
            },
            ..row
        };
        let g = calibrate_eb_two_name_delivery_panel_joint(&[row, diagnostic], &cfg).unwrap();
        assert_eq!(f.weighted_objective, g.weighted_objective);
        let tiny = [EbTwoNameParameterLoading {
            coefficient: 1e-20,
            ..l
        }];
        cfg.solver.bounds[0] = (-2e19, 0.01);
        let invalid = EbTwoNameDeliveryPanelRow {
            loadings: &tiny,
            ..row
        };
        assert!(calibrate_eb_two_name_delivery_panel_joint(&[invalid], &cfg).is_err());
    });
}

fn eb_opening_coupon(c: &ResolvedConvertibleBond, rate: f64) -> ResolvedConvertibleBond {
    let today = c.valuation_date;
    let mut s = c.spec.spec.clone();
    s.coupons[0].start_date = today;
    s.coupons.insert(
        0,
        CouponPeriod {
            start_date: s.issue_date,
            end_date: today,
            payment_date: today,
            kind: CouponKind::Fixed { rate },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        },
    );
    resolve_contract(s.validate().unwrap(), &c.calendar, today, None).unwrap()
}

#[test]
fn eb_live_basis_treats_the_opening_coupon_as_immediate_cash() {
    w16_eb_anchor(|r, mut cfg| {
        cfg.solver.bounds[0] = (0.0, 0.0);
        let mut reference: Option<([f64; 7], [f64; 7])> = None;
        for rate in [0.0, 0.365] {
            let c = eb_opening_coupon(r.contract, rate);
            let rows = [EbRollingPanelRow {
                contract: &c,
                instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::LiveConvertible),
                ..r
            }];
            let panel = prepare_eb_rolling_panel(&rows, &cfg).unwrap();
            let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap();
            let result = attribute_eb_rolling_pledge_panel_basis(&panel, fit, (-1.0, 1.0)).unwrap();
            let a = &result.live_bond_attribution[0];
            if let Some((prices, spreads)) = reference {
                for i in 0..7 {
                    assert!((a.dirty_stage_values[i] - prices[i] - 0.1).abs() < 1e-10);
                    assert!((a.debt_equivalent_oas[i] - spreads[i]).abs() < 1e-11);
                }
            }
            reference = Some((a.dirty_stage_values, a.debt_equivalent_oas));
        }
    });
}

#[test]
fn afv_ift_recovers_joint_parameters_across_cash_denominations() {
    for face in [100.0, 1e-8, 1e85] {
        let (base, m) = fixture(11.0);
        let mut spec = base.spec.spec.clone();
        spec.face_per_unit = face;
        spec.conversion.initial_ratio = face / 11.;
        spec.conversion.window_start = spec.maturity_date;
        let c = resolve_contract(
            spec.validate().unwrap(),
            &base.calendar,
            base.valuation_date,
            None,
        )
        .unwrap();
        let afv_config = AfvPdeConfig {
            spot_nodes: 41,
            time_steps: 30,
            smoothing_width: face * 1e-7,
            ..Default::default()
        };
        let target = price_afv_pde(
            &c,
            &shifted(&m, 0.012, 0.025),
            &afv_config,
            &DiagnosticsRequest {
                include_convergence: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fit = calibrate_afv_joint_vol_hazard_with_ift(
            &c,
            &m,
            target.total_price,
            target.bond_floor,
            &AfvIftJointCalibrationConfig {
                afv_config,
                tolerance: face * 1e-9,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(fit.converged, "face={face:e}");
        assert!(
            (fit.implied_volatility - 0.325).abs() < 2e-7,
            "face={face:e} vol={}",
            fit.implied_volatility
        );
        assert!((fit.hazard_spread_shift - 0.012).abs() < 2e-7);
        assert_eq!(fit.pde_solves, fit.iterations + 1);
    }
}

#[test]
fn one_year_yield_preserves_unit_cash_at_tiny_face() {
    let (base, m) = fixture(11.0);
    for face in [100.0, 1e-307] {
        let mut spec = base.spec.spec.clone();
        spec.face_per_unit = face;
        spec.conversion.initial_ratio = face / 11.;
        spec.holder_puts.push(HolderPutWindow {
            start_date: spec.maturity_date,
            end_date: spec.maturity_date,
            price: face * 1.02,
            notice_days: 0,
            clean_price: false,
            trigger: None,
        });
        let c = resolve_contract(
            spec.validate().unwrap(),
            &base.calendar,
            base.valuation_date,
            None,
        )
        .unwrap();
        // One year remains. The full coupon accrued over the 366-day leap year.
        let coupon = 2.0 * 366.0 / 365.0;
        let expected = (100.0 + coupon) / 98.0 - 1.0;
        let p = face * 0.98;
        let q = model_quote_value(&c, p, QuoteConvention::Yield);
        let checked = model_quote_value_with_market(&c, &m, p, QuoteConvention::Yield).unwrap();
        let analytics = bond_yield_analytics(&c, &m, 98.0, None).unwrap();
        assert!((q - expected).abs() < 1e-12);
        assert!((checked - expected).abs() < 1e-12);
        assert!((analytics.modified_duration.unwrap() - 1.0 / (1.0 + expected)).abs() < 1e-12);
        assert!(
            (analytics.put_ytm_pre_tax.unwrap() - ((102.0 + coupon) / 98.0 - 1.0)).abs() < 1e-12
        );
    }
}
