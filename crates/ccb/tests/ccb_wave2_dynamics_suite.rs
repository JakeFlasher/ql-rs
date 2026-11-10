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

fn wave5_credit(
    m: &mut ConvertibleMarketSnapshot,
    times: Vec<f64>,
    hazards: Vec<f64>,
    recovery: f64,
) {
    m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        valuation(),
        times,
        hazards,
    ));
    m.credit_recovery = Some(recovery);
}

fn wave5_debt(days: i32) -> ConvertibleBondSpec {
    let mut s = spec(days);
    s.conversion.initial_price = 1e9;
    s.conversion.initial_ratio = 1e-7;
    s
}

#[test]
fn wave5_exact_curve_integrals_cover_narrow_pillars_tails_and_underflow() {
    let mut m = market(1.0, 0.0, 0.0, 0.0);
    wave5_credit(
        &mut m,
        vec![0.1234, 0.1235, 1.0],
        vec![0.0, 100.0, 0.0],
        0.0,
    );
    assert!((m.average_hazard_rate(0.0, 1.0) - 0.01).abs() < 1e-12);
    assert_eq!(m.average_hazard_rate(0.1234, 0.1235), 100.0);
    assert_eq!(m.average_hazard_rate(0.5, 2.0), 0.0);
    assert_eq!(m.average_hazard_rate(0.12345, 0.12345), 100.0);
    assert!(m.average_hazard_rate(f64::NAN, 1.0).is_nan());
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 0.2, 0.8, 1.0],
        values: vec![0.01, 0.05, 0.02, 0.03],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    assert!((m.average_borrow_rate(0.0, 1.0) - 0.032).abs() < 1e-15);
    assert!((m.average_borrow_rate(0.1, 0.9) - 0.0340625).abs() < 1e-15);
    assert_eq!(m.average_borrow_rate(1.0, 2.0), 0.03);
    assert_eq!(m.average_borrow_rate(0.2, 0.2), 0.05);
    assert!(m.average_borrow_rate(0.0, f64::INFINITY).is_nan());
    assert_eq!(m.curve_knot_times(1.0), vec![0.1234, 0.1235, 0.2, 0.8]);
    wave5_credit(&mut m, vec![1.0, 2.0], vec![1_000.0, 2_000.0], 0.0);
    assert_eq!(m.survival_probability(1.0), 0.0);
    assert_eq!(m.survival_probability(2.0), 0.0);
    assert_eq!(m.average_hazard_rate(1.5, 2.5), 2_000.0);
    m.credit_curve = None;
    m.borrow_curve = None;
    assert_eq!(m.average_hazard_rate(0.0, 2.0), 0.0);
    assert_eq!(m.average_borrow_rate(0.0, 2.0), 0.0);
}

#[test]
fn wave5_narrow_hazard_bucket_is_not_missed_by_pde_or_trees() {
    let c = resolve(wave5_debt(365));
    let mut m = market(1.0, 0.0, 0.0, 0.0);
    wave5_credit(
        &mut m,
        vec![0.1234, 0.1235, 1.0],
        vec![0.0, 100.0, 0.0],
        0.0,
    );
    let expected = 100.0 * (-0.01_f64).exp();
    let config = AfvPdeConfig {
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        spot_nodes: 31,
        time_steps: 24,
        smoothing_width: 0.0,
        fallback_to_implicit: false,
        ..Default::default()
    };
    let ift = price_afv_pde_with_ift_greeks(&c, &m, &config, &diagnostics()).unwrap();
    let primal = price_afv_pde(&c, &m, &config, &diagnostics()).unwrap();
    assert_eq!(ift.pde_result, primal);
    assert!((primal.total_price - expected).abs() < 1e-5, "{primal:?}");
    assert!((ift.omicron_credit + expected).abs() < 1e-3);
    let tf = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            steps_per_year: 24,
            include_convergence: false,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    let willow = price_willow_tree_cb(
        &c,
        &m,
        &WillowTreeConfig {
            steps_per_year: 24,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!(tf.grid_times.contains(&0.1234) && tf.grid_times.contains(&0.1235));
    for actual in [
        tf.total_price,
        tf.bond_floor,
        willow.total_price,
        willow.bond_floor,
    ] {
        assert!((actual - expected).abs() < 1e-10, "{actual} vs {expected}");
    }
}

#[test]
fn wave5_amortization_recovery_uses_left_post_event_principal_in_all_engines() {
    let mut s = wave5_debt(365);
    // A Saturday is adjusted to the following Monday by the resolver.
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(178),
            fraction: 0.5,
            source_id: "half".into(),
        });
    let c = resolve(s);
    let a = c
        .event_book
        .events
        .iter()
        .find(|e| e.source_id == "half")
        .unwrap();
    let ta = (a.date - valuation()) as f64 / 365.0;
    let maturity = *c.event_grid.times.last().unwrap();
    for (rate, node_local) in [(0.0, false), (0.03, false), (0.0, true), (0.03, true)] {
        let jdcev = node_local.then_some(JdcevParams {
            reference_spot: 1.0,
            cev_exponent: 0.0,
            hazard_equity_elasticity: 0.0,
            compensate_default_drift: false,
            ..Default::default()
        });
        let mut m = market(1.0, 0.2, rate, 0.0);
        wave5_credit(&mut m, vec![2.0], vec![0.2], 0.4);
        let d = |t: f64| (-(rate + 0.2) * t).exp();
        let expected = 50.0 * d(ta)
            + 50.0 * d(maturity)
            + 0.2 * 0.4 / (rate + 0.2) * (100.0 * (1.0 - d(ta)) + 50.0 * (d(ta) - d(maturity)));
        let afv = AfvPdeConfig {
            spot_nodes: 61,
            time_steps: 360,
            smoothing_width: 0.0,
            jdcev,
            scheme: AfvPdeScheme::CrankNicolsonRannacher,
            ..Default::default()
        };
        let ift = price_afv_pde_with_ift_greeks(&c, &m, &afv, &diagnostics()).unwrap();
        assert_eq!(
            ift.pde_result,
            price_afv_pde(&c, &m, &afv, &diagnostics()).unwrap()
        );
        for actual in [ift.pde_result.total_price, ift.pde_result.bond_floor] {
            assert!(
                (actual - expected).abs() < 1e-4,
                "AFV: {actual} vs {expected}"
            );
        }
        assert!((ift.pde_result.diagnostics.boundaries.lower_value - expected).abs() < 1e-10);
        let bump = 1e-5;
        let price = |shift| {
            price_afv_pde(
                &c,
                &apply_oas_shift(&m, shift, OasShiftMode::CreditOnly),
                &afv,
                &diagnostics(),
            )
            .unwrap()
            .total_price
        };
        let fd = (price(bump) - price(-bump)) / (2.0 * bump);
        assert!((ift.omicron_credit - fd).abs() < 1e-6);
        let tf = price_tf_lattice(
            &c,
            &m,
            &TfLatticeConfig {
                steps_per_year: 180,
                include_convergence: false,
                jdcev,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        let willow = price_willow_tree_cb(
            &c,
            &m,
            &WillowTreeConfig {
                steps_per_year: 180,
                jdcev,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        // Trees intentionally settle default cash at each interval's right end.
        let discrete = tf
            .grid_times
            .windows(2)
            .map(|w| {
                let principal = if w[0] < ta { 100.0 } else { 50.0 };
                principal
                    * 0.4
                    * (-rate * w[1] - 0.2 * w[0]).exp()
                    * -(-0.2 * (w[1] - w[0])).exp_m1()
            })
            .sum::<f64>()
            + 50.0 * d(ta)
            + 50.0 * d(maturity);
        for actual in [
            tf.total_price,
            tf.bond_floor,
            willow.total_price,
            willow.bond_floor,
        ] {
            assert!(
                (actual - discrete).abs() < 1e-9,
                "tree: {actual} vs {discrete}"
            );
            assert!((actual - expected).abs() < 0.003);
        }
        let two = price_two_factor_cb(
            &c,
            &m,
            &TwoFactorCbConfig {
                spot_nodes: 31,
                rate_states: 3,
                time_steps: 360,
                rate_volatility: 0.0,
                equity_credit_correlation: 0.0,
                credit_rate_beta: 0.0,
                jdcev,
                ..Default::default()
            },
        )
        .unwrap();
        let heston = price_heston_stochastic_vol_cb(
            &c,
            &m,
            &HestonCbConfig {
                spot_nodes: 31,
                variance_states: 3,
                time_steps: 360,
                vol_of_vol_xi: 0.0,
                long_run_variance_theta: 0.04,
                jdcev,
                ..Default::default()
            },
        )
        .unwrap();
        for actual in [
            two.report.total_price,
            two.report.bond_floor,
            heston.report.total_price,
            heston.report.bond_floor,
        ] {
            assert!(
                (actual - expected).abs() < 0.01,
                "split PDE: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn wave5_scheduled_default_cash_survives_pricing_unchanged() {
    for day in [179, 180, 181] {
        let mut s = wave5_debt(365);
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: valuation().add_days(180),
                fraction: 0.5,
                source_id: "half".into(),
            });
        s.default_terms.default_date = Some(valuation().add_days(day));
        s.default_terms.recovery_rate = 0.4;
        let c = resolve(s);
        let amort = c
            .event_book
            .events
            .iter()
            .find(|e| e.source_id == "half")
            .unwrap();
        let default = c
            .event_book
            .events
            .iter()
            .find(|e| matches!(e.kind, EventKind::Default))
            .unwrap();
        let expected = if default.date <= amort.date {
            40.0
        } else {
            20.0
        };
        assert_eq!(default.cash_amount, expected);
        let before = c.clone();
        price_afv_pde(
            &c,
            &market(1.0, 0.2, 0.0, 0.0),
            &AfvPdeConfig {
                spot_nodes: 31,
                time_steps: 24,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        assert_eq!(c, before);
    }
}

#[test]
fn wave5_positive_shift_dividends_have_borrow_adjusted_forward_carry() {
    let c = resolve(spec(365));
    let terms = Some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
    for sigma in [0.0, 0.2] {
        for borrow in [0.0, 0.04] {
            let mut plain = market(1000.0, sigma, 0.1, borrow);
            // Keep Willow's numerical quadrature grid identical in both legs.
            plain.dividends = vec![DiscreteDividend {
                date: valuation().add_days(180),
                amount: 0.0,
            }];
            let mut m = plain.clone();
            m.dividends[0].amount = 20.0;
            let t = 180.0 / 365.0;
            let loss = 20.0 * (-0.1 * t - borrow * (1.0 - t)).exp();
            let tf = |m: &_| {
                price_tf_lattice(
                    &c,
                    m,
                    &TfLatticeConfig {
                        steps_per_year: 80,
                        include_convergence: false,
                        mandatory_terms: terms,
                        dividend_policy: DiscreteDividendPolicy::PositiveShift,
                        ..Default::default()
                    },
                    &diagnostics(),
                )
                .unwrap()
                .total_price
            };
            let willow = |m: &_| {
                price_willow_tree_cb(
                    &c,
                    m,
                    &WillowTreeConfig {
                        steps_per_year: 80,
                        mandatory_terms: terms,
                        ..Default::default()
                    },
                    &diagnostics(),
                )
                .unwrap()
                .total_price
            };
            let expected = 1000.0 * (-borrow).exp() - loss;
            assert!((tf(&m) - expected).abs() < 1e-8);
            assert!((willow(&plain) - willow(&m) - loss).abs() < 1e-8);
            if sigma == 0.0 {
                assert!((willow(&m) - expected).abs() < 1e-8);
            }
            // At the terminal ex-date the node is still pre-dividend.
            m.dividends[0].date = c.spec.spec.maturity_date;
            plain.dividends[0].date = c.spec.spec.maturity_date;
            assert!((tf(&m) - tf(&plain)).abs() < 1e-8);
            assert!((willow(&m) - willow(&plain)).abs() < 1e-8);
        }
    }
}

#[test]
fn wave5_curve_knots_and_rannacher_half_steps_count_toward_limits() {
    let c = resolve(wave5_debt(365));
    let mut m = market(1.0, 0.0, 0.0, 0.0);
    let be = AfvPdeConfig {
        spot_nodes: 15,
        time_steps: 8,
        max_working_cells: 15 * 8,
        smoothing_width: 0.0,
        ..Default::default()
    };
    price_afv_pde(&c, &m, &be, &diagnostics()).unwrap();
    let cn = AfvPdeConfig {
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        ..be
    };
    assert!(matches!(
        price_afv_pde(&c, &m, &cn, &diagnostics()),
        Err(CbPricingError::ResourceLimit(_))
    ));
    let count = price_afv_pde(
        &c,
        &m,
        &AfvPdeConfig {
            max_working_cells: 15 * 9,
            ..cn
        },
        &diagnostics(),
    )
    .unwrap();
    assert_eq!(count.diagnostics.convergence.time_steps, vec![9]);
    wave5_credit(&mut m, vec![0.1234, 0.1235, 1.0], vec![0.0, 1.0, 0.0], 0.0);
    assert!(matches!(
        price_afv_pde(&c, &m, &be, &diagnostics()),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(matches!(
        price_tf_lattice(
            &c,
            &m,
            &TfLatticeConfig {
                steps_per_year: 8,
                max_steps: 8,
                include_convergence: false,
                ..Default::default()
            },
            &diagnostics()
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(matches!(
        price_willow_tree_cb(
            &c,
            &m,
            &WillowTreeConfig {
                steps_per_year: 8,
                max_steps: 8,
                ..Default::default()
            },
            &diagnostics()
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn wave5_rannacher_restarts_after_events_not_after_numerical_knots_or_daily_obstacles() {
    let mut s = wave5_debt(365);
    s.coupons.push(CouponPeriod {
        start_date: s.issue_date,
        end_date: valuation().add_days(90),
        payment_date: valuation().add_days(90),
        kind: CouponKind::Fixed { rate: 0.05 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    s.resets.push(ResetRule {
        effective_date: valuation().add_days(160),
        lower_bound: 1e8,
        upper_bound: None,
        reset_price: 1e8,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "damping-reset".into(),
    });
    s.holder_puts.push(HolderPutWindow {
        start_date: valuation().add_days(210),
        end_date: valuation().add_days(240),
        price: 1.0,
        notice_days: 0,
        clean_price: false,
        trigger: None,
    });
    let c = resolve(s);
    let mut m = market(1.0, 0.0, 0.03, 0.03);
    wave5_credit(&mut m, vec![0.1234, 0.1235, 2.0], vec![0.2; 3], 0.4);
    let dividend_time = 130.0 / 365.0;
    m.dividends.push(DiscreteDividend {
        date: valuation().add_days(130),
        amount: 0.1,
    });
    let config = AfvPdeConfig {
        spot_nodes: 31,
        time_steps: 16,
        smoothing_width: 0.0,
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        enable_extended_clauses: true,
        fallback_to_implicit: false,
        ..Default::default()
    };
    let mut times = (0..=16).map(|i| i as f64 / 16.0).collect::<Vec<_>>();
    times.extend(c.event_grid.times.iter().copied());
    times.extend([0.1234, 0.1235, dividend_time]);
    times.sort_by(f64::total_cmp);
    times.dedup();
    let puts = c
        .event_book
        .events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::HolderPut { .. }))
        .collect::<Vec<_>>();
    let mut restarts = vec![
        1.0,
        dividend_time,
        (puts.first().unwrap().date - valuation()) as f64 / 365.0,
        (puts.last().unwrap().date - valuation()) as f64 / 365.0,
    ];
    restarts.extend(
        c.event_book
            .events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::Coupon | EventKind::Reset { .. }))
            .map(|e| (e.date - valuation()) as f64 / 365.0),
    );
    restarts.sort_by(f64::total_cmp);
    restarts.dedup();
    let mut expected = 100.0;
    for w in times.windows(2).rev() {
        let dt = w[1] - w[0];
        let (n, theta) = if restarts.contains(&w[1]) {
            (2, 1.0)
        } else {
            (1, 0.5)
        };
        let step = dt / n as f64;
        for _ in 0..n {
            expected = ((1.0 - (1.0 - theta) * 0.23 * step) * expected + 8.0 * step)
                / (1.0 + theta * 0.23 * step);
        }
        expected += c
            .event_book
            .events
            .iter()
            .filter(|e| {
                (e.date - valuation()) as f64 / 365.0 == w[0] && matches!(e.kind, EventKind::Coupon)
            })
            .map(|e| e.cash_amount)
            .sum::<f64>();
    }
    let ift = price_afv_pde_with_ift_greeks(&c, &m, &config, &diagnostics()).unwrap();
    assert_eq!(
        ift.pde_result,
        price_afv_pde(&c, &m, &config, &diagnostics()).unwrap()
    );
    assert!(
        (ift.pde_result.total_price - expected).abs() < 1e-10,
        "{} vs {expected}",
        ift.pde_result.total_price
    );
    let work = times.len() - 1 + restarts.len();
    assert_eq!(
        ift.pde_result.diagnostics.convergence.time_steps,
        vec![work]
    );
    assert!(matches!(
        price_afv_pde(
            &c,
            &m,
            &AfvPdeConfig {
                max_working_cells: 31 * (work - 1),
                ..config
            },
            &diagnostics()
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
    price_afv_pde(
        &c,
        &m,
        &AfvPdeConfig {
            max_working_cells: 31 * work,
            ..config
        },
        &diagnostics(),
    )
    .unwrap();
}

#[test]
fn wave5_historical_amortization_is_not_replayed_in_interval_principal() {
    let calendar = resolve(wave5_debt(365)).calendar;
    let mut s = wave5_debt(365);
    s.issue_date = valuation().add_days(-365);
    s.listing_date = valuation().add_days(-365);
    s.corporate_actions = vec![
        CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(-30),
            fraction: 0.25,
            source_id: "historical".into(),
        },
        CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(180),
            fraction: 0.5,
            source_id: "future".into(),
        },
    ];
    let actions = s.corporate_actions.clone();
    let closes = [DailyClose {
        date: valuation(),
        close: Some(1.0),
        observed_at: Timestamp("2024-01-03T15:00:00+08:00".into()),
        status: ObservationStatus::Traded,
        published_at: None,
        effective_at: None,
        revision_of: None,
    }];
    let history = CbHistoricalState {
        closes: &closes,
        corporate_actions: &actions,
        observed_at: Timestamp("2024-01-03T18:00:00+08:00".into()),
        missing_observation_policy: MissingObservationPolicy::Fail,
    };
    let c = resolve_contract(
        s.validate().unwrap(),
        &calendar,
        valuation(),
        Some(&history),
    )
    .unwrap();
    assert_eq!(c.state.outstanding_principal, 75.0);
    let ta = (c
        .event_book
        .events
        .iter()
        .find(|e| e.source_id == "future")
        .unwrap()
        .date
        - valuation()) as f64
        / 365.0;
    let mut m = market(1.0, 0.0, 0.0, 0.0);
    wave5_credit(&mut m, vec![2.0], vec![0.2], 0.4);
    let expected = 37.5 * ((-0.2 * ta).exp() + (-0.2_f64).exp())
        + 0.4 * (75.0 * (1.0 - (-0.2 * ta).exp()) + 37.5 * ((-0.2 * ta).exp() - (-0.2_f64).exp()));
    let tf = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            include_convergence: false,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    let willow =
        price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &diagnostics()).unwrap();
    let afv = price_afv_pde(
        &c,
        &m,
        &AfvPdeConfig {
            spot_nodes: 31,
            time_steps: 200,
            smoothing_width: 0.0,
            scheme: AfvPdeScheme::CrankNicolsonRannacher,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    for actual in [tf.total_price, willow.total_price, afv.total_price] {
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }
}

#[test]
fn wave5_narrow_curve_knots_next_to_cash_events_do_not_replay_them() {
    let mut s = wave5_debt(365);
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(180),
            fraction: 0.5,
            source_id: "half".into(),
        });
    let c = resolve(s);
    let event = c
        .event_book
        .events
        .iter()
        .find(|e| e.source_id == "half")
        .unwrap();
    let t = (event.date - valuation()) as f64 / 365.0;
    let mut m = market(1.0, 0.0, 0.0, 0.0);
    // Each numerical knot used to fall inside the event lookup's tolerance.
    wave5_credit(&mut m, vec![t - 5e-11, t + 5e-11, 2.0], vec![0.0; 3], 0.0);
    let afv = price_afv_pde(
        &c,
        &m,
        &AfvPdeConfig {
            spot_nodes: 31,
            time_steps: 24,
            smoothing_width: 0.0,
            scheme: AfvPdeScheme::CrankNicolsonRannacher,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    let tf = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            include_convergence: false,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    let willow =
        price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &diagnostics()).unwrap();
    for actual in [afv.total_price, tf.total_price, willow.total_price] {
        assert!((actual - 100.0).abs() < 1e-10, "{actual}");
    }
}

#[test]
fn wave5_interval_borrow_extrapolation_errors_are_not_silently_zeroed() {
    let c = resolve(wave5_debt(365));
    let mut m = market(1.0, 0.2, 0.03, 0.0);
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.2, 1.0],
        values: vec![0.01, 0.02],
        extrapolation: CurveExtrapolation::Reject,
    });
    assert!(m.average_borrow_rate(0.0, 1.0).is_nan());
    assert!(price_afv_pde(&c, &m, &AfvPdeConfig::default(), &diagnostics()).is_err());
    assert!(price_tf_lattice(&c, &m, &TfLatticeConfig::default(), &diagnostics()).is_err());
    assert!(price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &diagnostics()).is_err());
}

fn wave6_jump_config() -> JumpAfvPideConfig {
    JumpAfvPideConfig {
        afv: AfvPdeConfig {
            spot_nodes: 121,
            time_steps: 120,
            log_half_width: 3.0,
            smoothing_width: 0.0,
            ..Default::default()
        },
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        diagnostics: diagnostics(),
        ..Default::default()
    }
}
#[test]
fn wave6_jump_zero_identity_and_stock_moments() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.25, 0.03, 0.02);
    let mut cfg = wave6_jump_config();
    let base = price_afv_pde(&c, &m, &cfg.afv, &cfg.diagnostics).unwrap();
    for law in [
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: -0.1,
            sigma_j: 0.2,
        },
        CcbJumpModel::Merton {
            lambda: 20.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
    ] {
        let report = price_jump_diffusion_afv_pide(&c, &m, law, &cfg).unwrap();
        assert_eq!(report.valuation.model_price, base.total_price);
        assert_eq!(report.jump_convexity_uplift, 0.0);
        assert_eq!(report.clause_attribution.downward_reset_value, 0.0);
    }
    cfg.afv.mandatory_terms = Some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
    for law in [
        CcbJumpModel::Merton {
            lambda: 0.7,
            mu_j: -0.1,
            sigma_j: 0.2,
        },
        CcbJumpModel::Kou {
            lambda: 0.5,
            p_up: 0.35,
            eta_up: 8.0,
            eta_down: 5.0,
        },
    ] {
        let report = price_jump_diffusion_afv_pide(&c, &m, law, &cfg).unwrap();
        let expected = 100.0 * (-0.02_f64).exp();
        assert!(
            (report.valuation.model_price - expected).abs() < 2e-8,
            "{} vs {expected}",
            report.valuation.model_price
        );
        assert_eq!(report.valuation.bond_floor, 0.0);
    }
    cfg.max_jump_work = 1;
    assert!(matches!(
        price_jump_diffusion_afv_pide(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda: 1.0,
                mu_j: 0.1,
                sigma_j: 0.2
            },
            &cfg
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(
        price_jump_diffusion_afv_pide(
            &c,
            &m,
            CcbJumpModel::Kou {
                lambda: 1.0,
                p_up: 0.5,
                eta_up: 1.0,
                eta_down: 4.0
            },
            &wave6_jump_config()
        )
        .is_err()
    );
}
#[test]
fn wave6_jump_debt_has_exact_piecewise_survival_recovery_and_amortization() {
    let mut s = wave5_debt(365);
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(180),
            fraction: 0.4,
            source_id: "amortization".into(),
        });
    let c = resolve(s);
    let mut m = market(100.0, 0.3, 0.03, 0.01);
    wave5_credit(&mut m, vec![0.2, 0.6, 1.0], vec![0.1, 0.04, 0.2], 0.37);
    let mut times = m.curve_knot_times(1.0);
    times.extend([0.0, 1.0]);
    times.extend(
        c.state
            .principal_schedule
            .iter()
            .map(|(d, _)| (*d - valuation()) as f64 / 365.0),
    );
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut oracle = c
        .event_book
        .events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon | EventKind::Redemption))
        .map(|e| {
            let t = (e.date - valuation()) as f64 / 365.0;
            e.cash_amount * m.discount_factor(t) * m.survival_probability(t)
        })
        .sum::<f64>();
    for w in times.windows(2) {
        let dt = w[1] - w[0];
        let r = -(m.discount_factor(w[1]) / m.discount_factor(w[0])).ln() / dt;
        let h = m.average_hazard_rate(w[0], w[1]);
        oracle += m.discount_factor(w[0])
            * m.survival_probability(w[0])
            * h
            * 0.37
            * c.outstanding_principal_after_events_at(w[0])
            * (-(-(r + h) * dt).exp_m1())
            / (r + h);
    }
    let report = price_jump_diffusion_afv_pide(
        &c,
        &m,
        CcbJumpModel::Merton {
            lambda: 0.8,
            mu_j: -0.05,
            sigma_j: 0.2,
        },
        &wave6_jump_config(),
    )
    .unwrap();
    assert!(
        (report.valuation.model_price - oracle).abs() < 2e-8,
        "{} vs {oracle}",
        report.valuation.model_price
    );
}
#[test]
fn wave6_merton_european_price_refines_toward_poisson_oracle() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.2, 0.03, 0.0);
    let (lambda, mu, sj) = (0.4_f64, -0.08_f64, 0.18_f64);
    let kappa = (mu + 0.5 * sj * sj).exp() - 1.0;
    let mut weight = (-lambda).exp();
    let mut oracle = 100.0 * (-0.03_f64).exp();
    for n in 0..40 {
        if n > 0 {
            weight *= lambda / n as f64;
        }
        let spot = 100.0 * (-lambda * kappa + n as f64 * (mu + 0.5 * sj * sj)).exp();
        let vol = (0.04 + n as f64 * sj * sj).sqrt();
        oracle += weight * ql_vol::black_scholes_price(spot, 100.0, vol, 1.0, 0.03, 0.0, true);
    }
    let mut errors = vec![];
    for nodes in [121, 361] {
        let mut cfg = wave6_jump_config();
        cfg.afv.spot_nodes = nodes;
        cfg.afv.time_steps = 180;
        cfg.jump_nodes = 61;
        let r = price_jump_diffusion_afv_pide(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda,
                mu_j: mu,
                sigma_j: sj,
            },
            &cfg,
        )
        .unwrap();
        errors.push((r.valuation.model_price - oracle).abs());
    }
    assert!(errors[1] < errors[0], "{errors:?}");
    assert!(errors[1] < 0.20, "{errors:?}");
}
#[test]
fn wave6_terminal_dividend_limited_liability_and_ift_match() {
    let c = resolve(spec(30));
    let mut m = market(40.0, 0.0, 0.0, 0.0);
    let terminal = *c.event_grid.dates.last().unwrap();
    m.dividends.push(DiscreteDividend {
        date: terminal,
        amount: 50.0,
    });
    let cfg = AfvPdeConfig {
        spot_nodes: 61,
        time_steps: 30,
        smoothing_width: 0.0,
        mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
        ..Default::default()
    };
    let price = price_afv_pde(&c, &m, &cfg, &diagnostics()).unwrap();
    assert_eq!(
        price.total_price, 0.0,
        "{price:?} events={:?}",
        c.event_book.events
    );
    let tangent = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
    assert_eq!(tangent.delta, 0.0);
    let debt = resolve(wave5_debt(30));
    let plain = market(40.0, 0.0, 0.0, 0.0);
    let debt_cfg = AfvPdeConfig {
        mandatory_terms: None,
        ..cfg
    };
    assert_eq!(
        price_afv_pde(&debt, &m, &debt_cfg, &diagnostics())
            .unwrap()
            .total_price,
        price_afv_pde(&debt, &plain, &debt_cfg, &diagnostics())
            .unwrap()
            .total_price
    );
}
fn wave6_cross_config(foreign_rate: f64) -> CrossCurrencyCcbConfig {
    CrossCurrencyCcbConfig {
        foreign_discount_curve: DiscountCurve::new(
            valuation(),
            vec![1.0, 2.0],
            vec![(-foreign_rate).exp(), (-2.0 * foreign_rate).exp()],
        ),
        fx_spot_dom_per_for: 2.0,
        fx_volatility: 0.15,
        equity_fx_correlation: -0.3,
        conversion_mode: CrossCurrencyConversionMode::FixedConversionFxPhysicalDelivery {
            conversion_fx: 2.0,
        },
        steps_per_year: 24,
        max_steps: 500,
        max_nodes: 5_000_000,
        max_legal_states: 4096,
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        diagnostics: diagnostics(),
    }
}
fn wave6_mandatory(days: i32) -> ResolvedConvertibleBond {
    let mut s = spec(days);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    resolve(s)
}
#[test]
fn wave6_fx_physical_quanto_and_persistent_fixing_moments() {
    let c = wave6_mandatory(365);
    let m = market(100.0, 0.25, 0.03, 0.02);
    let mut cfg = wave6_cross_config(0.01);
    let physical = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    assert!(
        (physical.valuation.model_price - 100.0 * (-0.02_f64).exp()).abs() < 1e-9,
        "{physical:?}"
    );
    assert!((physical.fx_delta - physical.valuation.model_price / 2.0).abs() < 1e-9);
    cfg.conversion_mode = CrossCurrencyConversionMode::CashQuantoFixedFx {
        conversion_fx: 2.0,
        settlement_fx: 1.8,
    };
    let quanto = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    let carry: f64 = 0.01 - 0.03 - 0.02 - (-0.3 * 0.25 * 0.15);
    assert!(
        (quanto.valuation.model_price - 90.0 * carry.exp()).abs() < 1e-9,
        "{quanto:?}"
    );
    assert!(quanto.fx_delta.abs() < 1e-9);
    let fixing = valuation().add_days(180);
    cfg.conversion_mode = CrossCurrencyConversionMode::FloatingFxResetStrike {
        initial_fx_fixing: 1.7,
        fixing_dates: vec![fixing],
    };
    let floating = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    let expected = 100.0 * (-0.02_f64 + (0.01 - 0.03 + 0.3 * 0.25 * 0.15) * 180.0 / 365.0).exp();
    assert!(
        (floating.valuation.model_price - expected).abs() < 1e-8,
        "{} vs {expected}",
        floating.valuation.model_price
    );
    assert!(floating.fx_delta.abs() < 1e-8);
    cfg.max_legal_states = 1;
    assert!(matches!(
        price_cross_currency_ccb(&c, &m, &cfg),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
fn wave6_ah_config() -> AhDualListedCcbConfig {
    AhDualListedCcbConfig {
        h_spot: 100.0,
        h_volatility: 0.25,
        h_carry_curve: CurveSnapshot {
            times: vec![0.0],
            values: vec![0.02],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        hkd_discount_curve: DiscountCurve::new(
            valuation(),
            vec![1.0, 2.0],
            vec![(-0.01_f64).exp(), (-0.02_f64).exp()],
        ),
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.0,
        correlations: [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_ratio_multiplier: 1.0,
        rights: AhConversionRights::DualConversionRights,
        steps_per_year: 24,
        max_steps: 500,
        max_nodes: 5_000_000,
        max_legal_states: 4096,
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        diagnostics: diagnostics(),
        a_hedge_shares: 0.0,
        a_sellable_shares: 0.0,
        a_locked_shares: 10.0,
        h_min_shares: -0.5,
        h_max_shares: 0.5,
        h_locate_capacity_shares: 0.25,
    }
}
#[test]
fn wave6_ah_identical_legs_single_leg_independence_and_constrained_hedge() {
    let c = wave6_mandatory(365);
    let m = market(100.0, 0.25, 0.03, 0.02);
    let mut cfg = wave6_ah_config();
    let dual = price_ah_dual_listed_cb(&c, &m, &cfg).unwrap();
    assert!(
        (dual.valuation.model_price - 100.0 * (-0.02_f64).exp()).abs() < 1e-8,
        "{dual:?}"
    );
    cfg.rights = AhConversionRights::SingleALegWithHProxyHedge;
    let single = price_ah_dual_listed_cb(&c, &m, &cfg).unwrap();
    assert_eq!(single.secondary_equity_delta, Some(0.0));
    assert!(single.fx_delta.abs() < 1e-10);
    let hedge = single.proxy_hedge.unwrap();
    assert!(hedge.unconstrained_h_shares > 0.5);
    assert_eq!(hedge.constrained_h_shares, 0.25);
    cfg.h_spot *= 1.7;
    cfg.fx_volatility = 0.2;
    cfg.correlations = [[1.0, 0.3, 0.1], [0.3, 1.0, -0.2], [0.1, -0.2, 1.0]];
    let changed = price_ah_dual_listed_cb(&c, &m, &cfg).unwrap();
    assert_eq!(changed.valuation.model_price, single.valuation.model_price);
    cfg.correlations = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]];
    assert!(price_ah_dual_listed_cb(&c, &m, &cfg).is_err());
}

#[test]
fn wave6_half_day_conversion_does_not_activate_tomorrow() {
    let m = market(200.0, 0.0, 0.0, 0.2);
    for days in [1, 2] {
        let window_start = spec(days);
        let mut lockup = window_start.clone();
        lockup.conversion.window_start = valuation();
        lockup.transfer_restrictions.conversion_lockup_until =
            Some(lockup.maturity_date.add_days(-1));
        let mut suspension = window_start.clone();
        suspension.conversion.window_start = valuation();
        suspension
            .conversion
            .suspension_windows
            .push(ConversionSuspension {
                start_date: valuation(),
                end_date: suspension.maturity_date.add_days(-1),
            });
        for (restriction, s) in [
            ("window_start", window_start),
            ("lockup", lockup),
            ("suspension", suspension),
        ] {
            let c = resolve(s);
            for steps in [8, 12, 24] {
                let cfg = AfvPdeConfig {
                    spot_nodes: 41,
                    time_steps: steps,
                    log_half_width: 0.4,
                    smoothing_width: 0.0,
                    ..Default::default()
                };
                let only_terminal = AfvPdeConfig {
                    mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
                    ..cfg
                };
                let ordinary = price_afv_pde(&c, &m, &cfg, &diagnostics()).unwrap();
                let terminal = price_afv_pde(&c, &m, &only_terminal, &diagnostics()).unwrap();
                assert!(
                    (ordinary.total_price - terminal.total_price).abs() < 1e-11,
                    "{restriction} days={days} steps={steps}: {} vs {}",
                    ordinary.total_price,
                    terminal.total_price
                );
                let a = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
                let b =
                    price_afv_pde_with_ift_greeks(&c, &m, &only_terminal, &diagnostics()).unwrap();
                assert!((a.delta - b.delta).abs() < 1e-11);
            }
        }
    }
}
#[test]
fn wave6_coupled_terminal_obstacles_are_discounted_from_the_terminal_date() {
    for put in [false, true] {
        let mut s = wave5_debt(2);
        let mat = s.maturity_date;
        if put {
            s.holder_puts.push(HolderPutWindow {
                start_date: mat,
                end_date: mat,
                price: 105.0,
                notice_days: 0,
                clean_price: false,
                trigger: None,
            });
        } else {
            s.issuer_calls.push(IssuerCallWindow {
                start_date: mat,
                end_date: mat,
                price: 95.0,
                notice_days: 0,
                hard_protection_until: None,
                trigger: None,
                clean_price: false,
                call_waivers: vec![],
            });
        }
        let c = resolve(s);
        let m = market(1.0, 0.0, 0.15, 0.0);
        let r = price_coupled_clause_afv_pde(
            &c,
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
        let expected = if put { 105.0 } else { 95.0 } * m.discount_factor(2.0 / 365.0);
        assert!(
            (r.total_price - expected).abs() < 1e-5,
            "{} vs {expected}",
            r.total_price
        );
    }
}
#[test]
fn wave6_regular_local_vol_retains_stock_moment_and_changes_option_variance() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.25, 0.03, 0.01);
    let cfg = TfLatticeConfig {
        steps_per_year: 80,
        max_steps: 500,
        include_convergence: false,
        jdcev: Some(JdcevParams {
            cev_exponent: -0.3,
            reference_spot: 100.0,
            compensate_default_drift: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let stock = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
            ..cfg
        },
        &diagnostics(),
    )
    .unwrap();
    assert!((stock.total_price - 100.0 * (-0.01_f64).exp()).abs() < 1e-8);
    let varying = price_tf_lattice(&c, &m, &cfg, &diagnostics()).unwrap();
    let constant = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig { jdcev: None, ..cfg },
        &diagnostics(),
    )
    .unwrap();
    assert!((varying.total_price - constant.total_price).abs() > 0.01);
}

#[test]
fn wave6_cross_currency_rolling_history_and_zero_vol_dividend_are_not_flattened() {
    let mut s = wave5_debt(2);
    let rule = TriggerRule {
        required_days: 2,
        window_days: 2,
        threshold: 0.9,
        direction: TriggerDirection::AtMost,
        ..Default::default()
    };
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(1),
        end_date: valuation().add_days(1),
        price: 80.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(rule),
        clean_price: false,
        call_waivers: vec![],
    });
    let mut c = resolve(s);
    let m = market(1.0, 0.0, 0.0, 0.0);
    let mut cfg = wave6_cross_config(0.0);
    cfg.fx_volatility = 0.0;
    let unseeded = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    assert!((unseeded.valuation.model_price - 100.0).abs() < 1e-10);
    c.state.trigger_counters.push(TriggerCounterState {
        rule,
        qualifying_days: 1,
        window_observations: 1,
        active: false,
        window_qualifying_mask: vec![3],
        audit: vec![],
    });
    let seeded = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    assert!((seeded.valuation.model_price - 80.0).abs() < 1e-10);
    assert_eq!(seeded.clause_attribution.downward_reset_value, 0.0);
    assert!(seeded.clause_attribution.issuer_call_drag < -19.9);
    let stock = wave6_mandatory(30);
    let mut m = market(40.0, 0.0, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: valuation().add_days(15),
        amount: 50.0,
    });
    let exhausted = price_cross_currency_ccb(&stock, &m, &cfg).unwrap();
    assert_eq!(exhausted.valuation.model_price, 0.0);
}
