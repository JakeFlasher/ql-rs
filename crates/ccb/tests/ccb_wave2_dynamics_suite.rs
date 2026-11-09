use ccb::*;
use ql_curves::DiscountCurve;

fn valuation() -> Date {
    Date::from_ymd(2024, 1, 3).unwrap()
}

fn spec(days: i32) -> ConvertibleBondSpec {
    let maturity = valuation().add_days(days);
    ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("wave2-dynamics").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation().add_days(-1),
        accrual_start_date: None,
        listing_date: valuation(),
        maturity_date: maturity,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: maturity,
            window_end: maturity,
            initial_ratio: 1.0,
            initial_price: 100.0,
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
    }
}

fn resolve(spec: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "wave2-weekdays".into(),
        venue: Venue::Sse,
        valid_from: valuation().add_days(-365),
        valid_to: valuation().add_days(365 * 8),
        release_date: valuation(),
        revision: 1,
        source: "test".into(),
    })
    .unwrap();
    resolve_contract(spec.validate().unwrap(), &calendar, valuation(), None).unwrap()
}

fn market(spot: f64, sigma: f64, rate: f64, borrow: f64) -> ConvertibleMarketSnapshot {
    ConvertibleMarketSnapshot::try_new(
        valuation(),
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation(),
            times: vec![0.25, 1.0, 6.0, 8.0],
            discounts: [0.25, 1.0, 6.0, 8.0].map(|t| (-rate * t).exp()).to_vec(),
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: valuation(),
            spot,
            flat_volatility: sigma,
            min_time: 0.0,
            max_time: 8.0,
        }),
        spot,
        vec![],
        Some(CurveSnapshot {
            times: vec![8.0],
            values: vec![borrow],
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        None,
    )
    .unwrap()
}

fn diagnostics() -> DiagnosticsRequest {
    DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    }
}

const STRATEGIES: [TfTreeStrategy; 5] = [
    TfTreeStrategy::TsiveriotisFernandesBinomial,
    TfTreeStrategy::CoxRossRubinstein,
    TfTreeStrategy::JarrowRudd,
    TfTreeStrategy::Trigeorgis,
    TfTreeStrategy::Tian,
];

#[test]
fn all_tree_strategies_pair_nodes_and_probabilities_to_the_stock_forward() {
    for strategy in STRATEGIES {
        for n in [8, 64, 256] {
            let dt = 1.0 / n as f64;
            let p = strategy.transition_probability(0.03, 0.30, dt);
            let u = strategy.node_spot(1.0, 0.30, dt, 1, 1);
            let d = strategy.node_spot(1.0, 0.30, dt, 1, 0);
            let discounted = 100.0 * (p * u + (1.0 - p) * d).powi(n) * (-0.03_f64).exp();
            assert!(
                (discounted - 100.0).abs() < 2e-10,
                "{strategy:?}: {discounted}"
            );
        }
    }
}

#[test]
fn lattice_stock_martingale_zero_vol_and_clustered_event_dates() {
    for irregular in [false, true] {
        let mut contract = resolve(spec(365));
        if irregular {
            // An event-grid-only observation exercises the exact clustered 0.01 / 1.0 case.
            let index = contract.event_grid.times.partition_point(|t| *t < 0.01);
            contract.event_grid.times.insert(index, 0.01);
            contract
                .event_grid
                .dates
                .insert(index, valuation().add_days(4));
        }
        for strategy in STRATEGIES {
            for sigma in [0.0, 1e-12, 0.30] {
                for borrow in [0.0, 0.02] {
                    for steps in [1, 64, 256] {
                        let result = price_tf_lattice(
                            &contract,
                            &market(100.0, sigma, 0.03, borrow),
                            &TfLatticeConfig {
                                strategy,
                                steps_per_year: steps,
                                max_steps: 600,
                                include_convergence: false,
                                mandatory_terms: Some(MandatoryConversionTerms::Percs {
                                    cap_price: 1e50,
                                }),
                                ..Default::default()
                            },
                            &diagnostics(),
                        )
                        .unwrap();
                        let expected = 100.0 * (-borrow).exp();
                        assert!(
                            (result.total_price - expected).abs() < 1e-8,
                            "{strategy:?} irregular={irregular} sigma={sigma} steps={steps}: {} != {expected}",
                            result.total_price
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn zero_vol_carry_integrates_a_nonflat_discount_and_borrow_curve() {
    let contract = resolve(spec(365));
    let mut m = market(100.0, 0.0, 0.03, 0.02);
    m.discount_curve = DiscountCurve::new(valuation(), vec![0.5, 1.0], vec![0.99, 0.93]);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 0.2, 0.8, 1.0],
        values: vec![0.01, 0.05, 0.02, 0.03],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let result = price_tf_lattice(
        &contract,
        &m,
        &TfLatticeConfig {
            steps_per_year: 1,
            include_convergence: false,
            mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!((result.total_price - 100.0 * (-0.032_f64).exp()).abs() < 1e-10);
}

#[test]
fn two_factor_six_year_zero_coupon_fits_flat_and_curved_markets() {
    let mut s = spec(6 * 365);
    s.transfer_restrictions.conversion_lockup_until = Some(s.maturity_date);
    let contract = resolve(s);
    for curved in [false, true] {
        let mut m = market(100.0, 0.2, 0.03, 0.0);
        if curved {
            m.discount_curve = DiscountCurve::new(
                valuation(),
                vec![0.5, 2.0, 4.0, 6.0, 8.0],
                vec![1.005, 0.97, 0.89, 0.78, 0.70],
            );
        }
        let t = *contract.event_grid.times.last().unwrap();
        let expected = 100.0 * m.discount_factor(t);
        for volatility in [0.0, 0.01, 0.02, 0.04] {
            let result = price_two_factor_cb(
                &contract,
                &m,
                &TwoFactorCbConfig {
                    spot_nodes: 31,
                    rate_states: 9,
                    time_steps: 72,
                    rate_volatility: volatility,
                    equity_credit_correlation: 0.0,
                    credit_rate_beta: 0.0,
                    equity_rate_correlation: -0.4,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                (result.report.total_price - expected).abs() < 1e-6,
                "curved={curved}, rate vol={volatility}: {} != {expected}",
                result.report.total_price
            );
            assert!((result.report.bond_floor - expected).abs() < 1e-6);
        }
    }
}

fn heston_call(rho: f64, kappa: f64, theta: f64) -> f64 {
    let m = market(100.0, 0.2, 0.03, 0.0);
    let contract = resolve(spec(365));
    let result = price_heston_stochastic_vol_cb(
        &contract,
        &m,
        &HestonCbConfig {
            spot_nodes: 255,
            variance_states: 31,
            time_steps: 500,
            grid_std_devs: 2.0,
            mean_reversion_kappa: kappa,
            long_run_variance_theta: theta,
            vol_of_vol_xi: 0.3,
            spot_vol_correlation_rho: rho,
            ..Default::default()
        },
    )
    .unwrap();
    result.report.total_price - 100.0 * m.discount_factor(1.0)
}

#[test]
fn heston_nonzero_covariance_converges_to_the_fourier_european_call() {
    use ql_instruments::equity::{
        CarrMadanHestonFourierOptionSpec, evaluate_carr_madan_heston_stochastic_vol_fourier_option,
    };
    for rho in [-0.6, 0.6] {
        let benchmark = evaluate_carr_madan_heston_stochastic_vol_fourier_option(
            &CarrMadanHestonFourierOptionSpec {
                spot_price: 100.0,
                strike_price: 100.0,
                expiry_years: 1.0,
                risk_free_rate: 0.03,
                dividend_yield: 0.0,
                initial_variance_v0: 0.04,
                mean_reversion_kappa: 1.5,
                long_run_variance_theta: 0.04,
                vol_of_vol_sigma: 0.3,
                spot_vol_correlation_rho: rho,
                damping_alpha: 1.5,
                integration_upper_bound_u: 150.0,
                quadrature_steps: 4096,
            },
        )
        .unwrap()
        .carr_madan_heston_call_price;
        let actual = heston_call(rho, 1.5, 0.04);
        assert!(
            (actual - benchmark).abs() < 0.35,
            "rho={rho}: {actual} vs {benchmark}"
        );
    }
}

#[test]
fn heston_variance_domain_includes_large_theta_and_small_initial_variance() {
    let contract = resolve(spec(365));
    for sigma in [0.0, 0.001, 0.01] {
        let result = price_heston_stochastic_vol_cb(
            &contract,
            &market(100.0, sigma, 0.03, 0.0),
            &HestonCbConfig {
                variance_states: 15,
                spot_nodes: 61,
                time_steps: 100,
                long_run_variance_theta: 0.25,
                vol_of_vol_xi: 0.3,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.variance_grid[0], 0.0);
        assert!(result.variance_grid.last().unwrap() > &0.625);
        assert!(result.variance_grid.windows(2).all(|w| w[0] < w[1]));
        assert!(result.report.total_price.is_finite());
        assert!(result.stochastic_vol_adjustment > 1.0);
    }
}

#[test]
fn off_event_suspension_blocks_pre_dividend_conversion() {
    let ex_date = valuation().add_days(100);
    let mut available_spec = spec(365);
    available_spec.conversion.window_start = ex_date;
    let mut suspended_spec = available_spec.clone();
    suspended_spec
        .conversion
        .suspension_windows
        .push(ConversionSuspension {
            start_date: ex_date,
            end_date: valuation().add_days(364),
        });
    let available = resolve(available_spec);
    let suspended = resolve(suspended_spec);
    assert!(!suspended.event_grid.dates.contains(&ex_date));
    for sigma in [0.0, 0.20] {
        let mut m = market(200.0, sigma, 0.0, 0.0);
        m.dividends.push(DiscreteDividend {
            date: ex_date,
            amount: 80.0,
        });
        let tree = TfLatticeConfig {
            steps_per_year: 200,
            include_convergence: false,
            dividend_policy: DiscreteDividendPolicy::JumpInterpolation,
            ..Default::default()
        };
        let pde = AfvPdeConfig {
            spot_nodes: 201,
            time_steps: 200,
            smoothing_width: 0.0,
            ..Default::default()
        };
        let tf_open = price_tf_lattice(&available, &m, &tree, &diagnostics()).unwrap();
        let tf_closed = price_tf_lattice(&suspended, &m, &tree, &diagnostics()).unwrap();
        let afv_open = price_afv_pde(&available, &m, &pde, &diagnostics()).unwrap();
        let afv_closed = price_afv_pde(&suspended, &m, &pde, &diagnostics()).unwrap();
        assert!(
            tf_open.total_price - tf_closed.total_price > 60.0,
            "{} / {}",
            tf_open.total_price,
            tf_closed.total_price
        );
        assert!(
            afv_open.total_price - afv_closed.total_price > 60.0,
            "{} / {}",
            afv_open.total_price,
            afv_closed.total_price
        );
        assert!(
            tf_closed
                .grid_times
                .iter()
                .any(|t| (*t - 100.0 / 365.0).abs() < 1e-12)
        );
        assert!(
            tf_closed
                .grid_times
                .iter()
                .any(|t| (*t - 364.0 / 365.0).abs() < 1e-12)
        );
    }
}

#[test]
fn sampled_dupire_flat_surface_matches_afv_and_skew_prices_cleanly() {
    let contract = resolve(spec(365));
    let m = market(100.0, 0.2, 0.03, 0.01);
    let times = [0.0, 0.1, 0.3, 0.7, 1.0];
    let log_spots = [50.0_f64, 80.0, 100.0, 120.0, 200.0].map(f64::ln);
    let tenors = vec![0.01, 0.5, 1.5];
    let forwards = tenors
        .iter()
        .map(|t| 100.0 * (0.02_f64 * t).exp())
        .collect::<Vec<_>>();
    let thetas = tenors.iter().map(|t| 0.04 * t).collect::<Vec<_>>();
    // SSVI's eta must be positive; this is flat to floating-point precision.
    let flat = ql_vol::SsviSurface::new(
        0.0,
        1e-14,
        0.0,
        tenors.clone(),
        forwards.clone(),
        thetas.clone(),
    )
    .unwrap();
    let sampled =
        sample_dupire_local_variance(&flat, 100.0, &m.discount_curve, 0.01, &times, &log_spots)
            .unwrap();
    assert!(sampled.variances.iter().all(|v| (v - 0.04).abs() < 1e-11));
    let config = AfvPdeConfig {
        spot_nodes: 101,
        time_steps: 100,
        ..Default::default()
    };
    let flat_price = price_afv_pde(&contract, &m, &config, &diagnostics()).unwrap();
    let sampled_price =
        price_afv_pde_with_local_variance(&contract, &m, &config, &sampled, &diagnostics())
            .unwrap();
    assert!((flat_price.total_price - sampled_price.total_price).abs() < 1e-8);
    assert!((flat_price.bond_floor - sampled_price.bond_floor).abs() < 1e-8);
    let skew = ql_vol::SsviSurface::new(-0.5, 0.4, 0.25, tenors, forwards, thetas).unwrap();
    let sampled =
        sample_dupire_local_variance(&skew, 100.0, &m.discount_curve, 0.01, &times, &log_spots)
            .unwrap();
    assert!(sampled.variances.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!((sampled.variance_at(0.7, 80.0) - sampled.variance_at(0.7, 120.0)).abs() > 1e-4);
    let price = price_afv_pde_with_local_variance(&contract, &m, &config, &sampled, &diagnostics())
        .unwrap();
    assert!(price.total_price.is_finite() && price.total_price >= price.bond_floor);
}

#[test]
fn local_variance_grid_interpolates_clamps_and_rejects_invalid_inputs() {
    let grid = LocalVarianceGrid {
        times: vec![0.0, 1.0],
        log_spots: vec![0.0, 2.0],
        variances: vec![0.01, 0.03, 0.05, 0.07],
    };
    grid.validate().unwrap();
    assert!((grid.variance_at(0.5, 1.0_f64.exp()) - 0.04).abs() < 1e-14);
    assert_eq!(grid.variance_at(-1.0, 0.1), 0.01);
    assert_eq!(grid.variance_at(2.0, 100.0), 0.07);
    assert!(grid.variance_at(0.5, f64::NAN).is_nan());
    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        let mut invalid = grid.clone();
        invalid.variances[0] = bad;
        assert!(invalid.validate().is_err());
        assert!(
            price_afv_pde_with_local_variance(
                &resolve(spec(365)),
                &market(100.0, 0.2, 0.03, 0.0),
                &AfvPdeConfig::default(),
                &invalid,
                &diagnostics()
            )
            .is_err()
        );
    }
    let mut invalid = grid.clone();
    invalid.times.reverse();
    assert!(invalid.validate().is_err());
    invalid = grid;
    invalid.variances.pop();
    assert!(invalid.validate().is_err());
}

#[test]
fn irregular_tree_variance_converges_to_a_european_call() {
    let mut contract = resolve(spec(365));
    let index = contract.event_grid.times.partition_point(|t| *t < 0.01);
    contract.event_grid.times.insert(index, 0.01);
    contract
        .event_grid
        .dates
        .insert(index, valuation().add_days(4));
    let market = market(100.0, 0.3, 0.03, 0.01);
    let expected = 100.0 * market.discount_factor(1.0)
        + ql_vol::black_scholes_price(100.0, 100.0, 0.3, 1.0, 0.03, 0.01, true);
    for strategy in STRATEGIES {
        let price = |steps| {
            price_tf_lattice(
                &contract,
                &market,
                &TfLatticeConfig {
                    strategy,
                    steps_per_year: steps,
                    max_steps: 1000,
                    include_convergence: false,
                    ..Default::default()
                },
                &diagnostics(),
            )
            .unwrap()
            .total_price
        };
        let coarse = price(32);
        let fine = price(512);
        assert!(
            (fine - expected).abs() < 0.025,
            "{strategy:?}: {fine} vs {expected}"
        );
        assert!((fine - expected).abs() < (coarse - expected).abs());
    }
}

#[test]
fn off_event_conversion_uses_the_prevailing_reset_terms() {
    let mut s = spec(365);
    s.conversion.window_start = valuation().add_days(120);
    s.resets.push(ResetRule {
        effective_date: valuation().add_days(90),
        lower_bound: 50.0,
        upper_bound: Some(100.0),
        reset_price: 50.0,
        trigger: None,
        floor_ratio: None,
        source_id: "wave2-reset".into(),
        statutory_floor: None,
    });
    let contract = resolve(s);
    let mut m = market(100.0, 0.0, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: valuation().add_days(180),
        amount: 60.0,
    });
    let pde = price_afv_pde(
        &contract,
        &m,
        &AfvPdeConfig {
            smoothing_width: 0.0,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!((pde.total_price - 200.0).abs() < 1e-8);
    for dividend_policy in [
        DiscreteDividendPolicy::PositiveShift,
        DiscreteDividendPolicy::JumpInterpolation,
    ] {
        let tf = price_tf_lattice(
            &contract,
            &m,
            &TfLatticeConfig {
                dividend_policy,
                include_convergence: false,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        assert!((tf.total_price - 200.0).abs() < 1e-8);
    }
}

#[test]
fn dupire_time_derivative_is_at_constant_forward_log_moneyness() {
    let rate = 0.15;
    let borrow = 0.03;
    let curve = DiscountCurve::new(
        valuation(),
        vec![0.25, 2.0],
        vec![(-rate * 0.25_f64).exp(), (-rate * 2.0_f64).exp()],
    );
    let surface = ql_vol::SsviSurface::new(
        -0.5,
        0.7,
        0.0,
        vec![0.25, 2.0],
        vec![
            100.0 * ((rate - borrow) * 0.25_f64).exp(),
            100.0 * ((rate - borrow) * 2.0_f64).exp(),
        ],
        vec![0.01, 0.08],
    )
    .unwrap();
    let times = [0.5, 1.0];
    let log_spots = [80.0_f64, 100.0, 120.0].map(f64::ln);
    let sampled =
        sample_dupire_local_variance(&surface, 100.0, &curve, borrow, &times, &log_spots).unwrap();
    for (i, &t) in times.iter().enumerate() {
        for (j, &x) in log_spots.iter().enumerate() {
            let k = x - 100.0_f64.ln() - (rate - borrow) * t;
            let theta = 0.04 * t;
            let rho = -0.5;
            let phi = 0.7;
            let root = ((phi * k + rho).powi(2) + 1.0 - rho * rho).sqrt();
            let w = 0.5 * theta * (1.0 + rho * phi * k + root);
            let wk = 0.5 * theta * phi * (rho + (phi * k + rho) / root);
            let wkk = 0.5 * theta * phi * phi * (1.0 - rho * rho) / root.powi(3);
            let denominator =
                (1.0 - k * wk / (2.0 * w)).powi(2) - 0.25 * (1.0 / w + 0.25) * wk * wk + 0.5 * wkk;
            let expected = (w / t) / denominator;
            assert!((sampled.variances[i * log_spots.len() + j] - expected).abs() < 2e-8);
        }
    }
    let mut invalid = curve;
    invalid.discounts.clear();
    assert!(
        sample_dupire_local_variance(&surface, 100.0, &invalid, borrow, &times, &log_spots)
            .is_err()
    );
}

#[test]
fn sampled_dupire_rejects_shifted_butterfly_arbitrage() {
    let theta = (0.2_f64 - 0.19).powi(2);
    // rho=0 eSSVI with fixed psi=0.39: a downshift of theta leaves a
    // negative density factor near k=0.001 despite finite positive parameters.
    let surface = ql_vol::SsviSurface::new(
        0.0,
        0.39 / theta,
        0.0,
        vec![1.0, 2.0],
        vec![100.0; 2],
        vec![theta, 2.0 * theta],
    )
    .unwrap();
    let curve = DiscountCurve::new(valuation(), vec![1.0, 2.0], vec![1.0; 2]);
    assert!(matches!(
        sample_dupire_local_variance(
            &surface,
            100.0,
            &curve,
            0.0,
            &[1.0],
            &[100.0_f64.ln() + 0.001],
        ),
        Err(CbPricingError::InvalidMarket(_))
    ));
    let zero = LocalVarianceGrid {
        times: vec![1.0],
        log_spots: vec![0.0],
        variances: vec![0.0],
    };
    zero.validate().unwrap();
}
