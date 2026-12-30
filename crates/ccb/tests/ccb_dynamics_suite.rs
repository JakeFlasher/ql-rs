mod common;

use ccb::*;
use common::{
    dynamics_market as market, dynamics_resolve as resolve, dynamics_spec as spec,
    dynamics_valuation as valuation,
};
use ql_curves::DiscountCurve;

fn build_vwap_sessions<'a>(
    dates: &[Date],
    volumes: &'a [Vec<CbVwapRollingVolumeSlice>],
    realized: Option<&[Option<CbVwapRollingRealizedSession>]>,
) -> Vec<CbVwapRollingSession<'a>> {
    dates
        .iter()
        .enumerate()
        .map(|(i, date)| CbVwapRollingSession {
            date: *date,
            realized: realized.and_then(|r| r[i]),
            future_volume: volumes[i].as_slice(),
        })
        .collect()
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
    assert_eq!(
        m.curve_knot_times(1.0),
        vec![0.1234, 0.1235, 0.2, 0.25, 0.8]
    );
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
        let expected = if default.date < amort.date {
            40.0
        } else {
            20.0
        };
        assert_eq!(default.cash_amount, expected);
        if default.date == amort.date {
            assert_eq!(amort.cash_amount + default.cash_amount, 70.0);
        }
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
    let mut m = market(100.0, 0.25, 0.03, 0.02);
    m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        valuation(),
        vec![8.0],
        vec![0.2],
    ));
    m.credit_recovery = Some(0.0);
    let mut cfg = wave6_jump_config();
    let base = price_jump_diffusion_afv_pide(
        &c,
        &m,
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: -0.1,
            sigma_j: 0.2,
        },
        &cfg,
    )
    .unwrap();
    for law in [
        CcbJumpModel::Merton {
            lambda: 1e-10,
            mu_j: -0.1,
            sigma_j: 0.2,
        },
        CcbJumpModel::Merton {
            lambda: 0.7,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
    ] {
        let report = price_jump_diffusion_afv_pide(&c, &m, law, &cfg).unwrap();
        assert!((report.valuation.model_price - base.valuation.model_price).abs() < 1e-7);
        assert_eq!(report.clause_attribution.downward_reset_value, 0.0);
    }
    cfg.afv.mandatory_terms = Some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
    for law in [
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: -0.1,
            sigma_j: 0.2,
        },
        CcbJumpModel::Merton {
            lambda: 0.7,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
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

fn w7_credit(m: &mut ConvertibleMarketSnapshot, h: f64, recovery: f64) {
    m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        valuation(),
        vec![8.0],
        vec![h],
    ));
    m.credit_recovery = Some(recovery);
}
fn w7_debt(days: i32) -> ResolvedConvertibleBond {
    let mut s = spec(days);
    s.conversion.suspension_windows.push(ConversionSuspension {
        start_date: valuation(),
        end_date: s.maturity_date,
    });
    resolve(s)
}
fn w7_policy(entitled: bool) -> ConversionDeliveryPolicy {
    ConversionDeliveryPolicy {
        dividend_entitlement: if entitled {
            PendingDividendEntitlement::FromElection
        } else {
            PendingDividendEntitlement::NoneBeforeDelivery
        },
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    }
}

#[test]
fn w7_f02_jump_convergence_retains_the_operator() {
    let c = resolve(spec(365));
    let mut m = market(100.0, 0.25, 0.03, 0.02);
    w7_credit(&mut m, 0.2, 0.0);
    let law = CcbJumpModel::Merton {
        lambda: 0.7,
        mu_j: -0.1,
        sigma_j: 0.3,
    };
    let mut cfg = wave6_jump_config();
    cfg.diagnostics.include_convergence = true;
    cfg.diagnostics.convergence_tolerance = 1e-14;
    let result = price_jump_diffusion_afv_pide(&c, &m, law, &cfg).unwrap();
    cfg.diagnostics.include_convergence = false;
    cfg.afv.spot_nodes = 61;
    cfg.afv.time_steps = 60;
    let coarse = price_jump_diffusion_afv_pide(&c, &m, law, &cfg).unwrap();
    assert_eq!(
        result.valuation.diagnostics.convergence.values[0],
        coarse.valuation.model_price
    );
    assert!(!result.valuation.diagnostics.convergence.fallback_used);
}

#[test]
fn w7_f03_ah_extinguished_primary_keeps_secondary_delivery() {
    let c = wave6_mandatory(30);
    let mut m = market(40.0, 0.1, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: valuation().add_days(15),
        amount: 1e10,
    });
    let mut cfg = wave6_ah_config();
    cfg.h_volatility = 0.0;
    cfg.h_carry_curve.values = vec![0.0];
    cfg.correlations = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let result = price_ah_dual_listed_cb(&c, &m, &cfg).unwrap();
    assert!(
        (result.valuation.model_price - 100.0).abs() < 1e-8,
        "{}",
        result.valuation.model_price
    );
}

#[test]
fn w7_f04_forced_default_absorbs_all_conversion_obstacles() {
    for day in [15, 30] {
        for mandatory in [false, true] {
            let mut s = spec(30);
            s.conversion.window_start = valuation();
            s.default_terms.default_date = Some(valuation().add_days(day));
            s.default_terms.recovery_rate = 0.4;
            let c = resolve(s);
            let m = market(200.0, 0.0, 0.0, 0.0);
            let terms = mandatory.then_some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
            // Restrict voluntary election until default, so no legitimate prior conversion can escape it.
            let mut c = c;
            c.spec.spec.conversion.window_start = valuation().add_days(day);
            let cfg = AfvPdeConfig {
                mandatory_terms: terms,
                ..wave6_jump_config().afv
            };
            let afv = price_afv_pde(&c, &m, &cfg, &diagnostics()).unwrap();
            let ift = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
            let tf = price_tf_lattice(
                &c,
                &m,
                &TfLatticeConfig {
                    mandatory_terms: terms,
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
                    mandatory_terms: terms,
                    ..Default::default()
                },
                &diagnostics(),
            )
            .unwrap();
            let two = price_two_factor_cb(
                &c,
                &m,
                &TwoFactorCbConfig {
                    spot_nodes: 31,
                    rate_states: 3,
                    time_steps: 32,
                    mandatory_terms: terms,
                    equity_credit_correlation: 0.0,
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
                    time_steps: 32,
                    mandatory_terms: terms,
                    ..Default::default()
                },
            )
            .unwrap();
            for value in [
                afv.total_price,
                ift.pde_result.total_price,
                tf.total_price,
                willow.total_price,
                two.report.total_price,
                heston.report.total_price,
            ] {
                assert!(
                    (value - 40.0).abs() < 1e-8,
                    "day={day}, mandatory={mandatory}, value={value}"
                );
            }
            assert_eq!(ift.delta, 0.0);
        }
    }
}

#[test]
fn w7_f05_recovery_lane_survives_exhausting_dividend_pullback() {
    for (amount, event_dividend) in [(0.0, false), (1.0, false), (10_000.0, false), (1.0, true)] {
        let mut s = spec(365);
        let mut m = market(100.0, 0.25, 0.03, 0.02);
        w7_credit(&mut m, 0.2, 0.4);
        if event_dividend {
            s.corporate_actions.push(CorporateAction::Dividend {
                ex_date: valuation().add_days(183),
                amount_per_share: amount,
                source_id: "recovery-dividend".into(),
            });
        } else if amount > 0.0 {
            m.dividends.push(DiscreteDividend {
                date: valuation().add_days(183),
                amount,
            });
        }
        let c = resolve(s);
        let cfg = wave6_jump_config().afv;
        let ift = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
        let mut up = m.clone();
        let mut down = m.clone();
        up.credit_recovery = Some(0.40001);
        down.credit_recovery = Some(0.39999);
        let fd = (price_afv_pde(&c, &up, &cfg, &diagnostics())
            .unwrap()
            .total_price
            - price_afv_pde(&c, &down, &cfg, &diagnostics())
                .unwrap()
                .total_price)
            / 0.00002;
        assert!(
            (ift.upsilon_recovery - fd).abs() < 1e-7,
            "amount={amount} event={event_dividend}: {} {fd}",
            ift.upsilon_recovery
        );
    }
}

#[test]
fn w7_f06_effective_lag_admission_is_consistent() {
    let m = market(100.0, 0.2, 0.0, 0.0);
    let cfg = wave6_jump_config();
    for (old, new) in [(0, 1), (1, 0), (1, 1), (1, 2)] {
        let mut c = resolve(spec(30));
        c.spec.spec.conversion.settlement_lag_days = old;
        c.spec.spec.conversion_settlement.settlement_lag_days = new;
        let results = [
            price_afv_pde(&c, &m, &cfg.afv, &diagnostics()).map(|_| ()),
            price_tf_lattice(&c, &m, &TfLatticeConfig::default(), &diagnostics()).map(|_| ()),
            price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &diagnostics()).map(|_| ()),
        ];
        for result in results {
            if old != 0 && new != 0 && old != new {
                assert!(matches!(result, Err(CbPricingError::InvalidRequest(_))));
            } else {
                assert!(matches!(result, Err(CbPricingError::UnsupportedClause(_))));
            }
        }
        let capability = evaluate_engine_capability(&c, &m, &CbModel::AfvPde(cfg.afv));
        if old != 0 && new != 0 && old != new {
            assert!(matches!(
                capability,
                ComputedEngineCapability::InvalidInput { .. }
            ));
        } else {
            assert!(matches!(
                capability,
                ComputedEngineCapability::Unsupported { .. }
            ));
        }
    }
}

#[test]
fn w7_f07_half_day_nodes_cannot_convert_tomorrow() {
    for days in [1, 2] {
        let c = resolve(spec(days));
        let m = market(200.0, 0.0, 0.0, 0.2);
        let expected = 200.0 * (-0.2 * days as f64 / 365.0).exp();
        let tf = price_tf_lattice(
            &c,
            &m,
            &TfLatticeConfig {
                steps_per_year: 730,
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
                steps_per_year: 730,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        let mut pair = wave6_cross_config(0.0);
        pair.fx_volatility = 0.0;
        pair.steps_per_year = 730;
        let cross = price_cross_currency_ccb(&c, &m, &pair).unwrap();
        for value in [
            tf.total_price,
            willow.total_price,
            cross.valuation.model_price,
        ] {
            assert!((value - expected).abs() < 1e-8, "{value} {expected}");
        }
    }
}

#[test]
fn w7_f08_dividend_schedule_drops_cash_once_for_all_tf_paths() {
    let mut s = spec(365);
    s.corporate_actions.push(CorporateAction::Dividend {
        ex_date: valuation().add_days(180),
        amount_per_share: 20.0,
        source_id: "w7-div".into(),
    });
    let c = resolve(s);
    for sigma in [0.0, 0.01] {
        for policy in [
            DiscreteDividendPolicy::JumpInterpolation,
            DiscreteDividendPolicy::PositiveShift,
        ] {
            let mut m = market(200.0, sigma, 0.0, 0.0);
            let cfg = TfLatticeConfig {
                dividend_policy: policy,
                include_convergence: false,
                ..Default::default()
            };
            let contract_only = price_tf_lattice(&c, &m, &cfg, &diagnostics()).unwrap();
            m.dividends.push(DiscreteDividend {
                date: valuation().add_days(180),
                amount: 20.0,
            });
            let both = price_tf_lattice(&c, &m, &cfg, &diagnostics()).unwrap();
            assert!(
                (both.total_price - 225.0).abs() < 0.01,
                "{sigma} {policy:?} {}",
                both.total_price
            );
            assert_eq!(contract_only.total_price, both.total_price);
        }
    }
}

#[test]
fn w7_f09_f10_compensated_stock_and_willow_smile_moments() {
    let c = resolve(spec(365));
    let terms = Some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
    let mut m = market(100.0, 0.2, 0.03, 0.02);
    w7_credit(&mut m, 0.2, 0.0);
    let expected = 100.0 * (-0.02_f64).exp();
    let tf = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            steps_per_year: 120,
            include_convergence: false,
            jdcev: Some(JdcevParams::default()),
            mandatory_terms: terms,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!(
        (tf.total_price - expected).abs() < 1e-6,
        "{}",
        tf.total_price
    );
    m.equity_smile = Some(EquityVolSmileSource::Flat(0.4));
    let willow = price_willow_tree_cb(
        &c,
        &m,
        &WillowTreeConfig {
            steps_per_year: 100,
            spatial_nodes: 81,
            jdcev: Some(JdcevParams::default()),
            mandatory_terms: terms,
            use_volatility_smile: true,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!(
        (willow.total_price - expected).abs() < 0.03,
        "{} {expected}",
        willow.total_price
    );
}

#[test]
fn w7_f11_cash_boundaries_are_spot_domain_independent() {
    let c = w7_debt(365);
    let mut m = market(100.0, 0.5, 0.03, 0.0);
    w7_credit(&mut m, 0.2, 0.4);
    let expected = 100.0 * (-0.23_f64).exp() + 8.0 * (1.0 - (-0.23_f64).exp()) / 0.23;
    for width in [0.1, 1.0, 3.0] {
        let cfg = AfvPdeConfig {
            log_half_width: width,
            time_steps: 1000,
            scheme: AfvPdeScheme::CrankNicolsonRannacher,
            ..wave6_jump_config().afv
        };
        let result = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
        assert!(
            (result.pde_result.total_price - expected).abs() < 0.002,
            "{width} {} {expected}",
            result.pde_result.total_price
        );
        assert!(result.delta.abs() < 1e-7);
    }
}

#[test]
fn w7_f12_outcomes_absorb_at_maturity_and_default() {
    let req = DiagnosticsRequest {
        include_probabilities: true,
        ..diagnostics()
    };
    let m = market(200.0, 0.0, 0.0, 0.0);
    let cfg = TfLatticeConfig {
        include_convergence: false,
        ..Default::default()
    };
    let c = resolve(spec(30));
    let result = price_tf_lattice(&c, &m, &cfg, &req).unwrap();
    assert!((result.conversion_probability - 1.0).abs() < 1e-12);
    let mut s = spec(30);
    s.default_terms.default_date = Some(valuation().add_days(15));
    let c = resolve(s);
    let result = price_tf_lattice(&c, &m, &cfg, &req).unwrap();
    assert!((result.diagnostics.probabilities.default - 1.0).abs() < 1e-12);
    assert!(
        price_tf_lattice(
            &c,
            &m,
            &cfg,
            &DiagnosticsRequest {
                include_probabilities: false,
                ..req
            }
        )
        .unwrap()
        .outcome_probabilities()
        .is_none()
    );
    let probabilities = result.outcome_probabilities().unwrap();
    assert!(probabilities.iter().all(|p| *p >= 0.0));
    assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn w7_f18_f27_preallocation_and_preflight_use_actual_geometry() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.2, 0.0, 0.0);
    assert!(matches!(
        price_tf_lattice(
            &c,
            &m,
            &TfLatticeConfig {
                steps_per_year: usize::MAX,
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
                steps_per_year: usize::MAX,
                ..Default::default()
            },
            &diagnostics()
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(matches!(
        price_two_factor_cb(
            &c,
            &m,
            &TwoFactorCbConfig {
                spot_nodes: 499_999,
                time_steps: 8,
                rate_states: 4097,
                ..Default::default()
            }
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
    let cfg = AfvPdeConfig {
        spot_nodes: 16,
        time_steps: 8,
        max_working_cells: 128,
        ..Default::default()
    };
    assert!(matches!(
        price_afv_pde(&c, &m, &cfg, &diagnostics()),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(matches!(
        evaluate_engine_capability(&c, &m, &CbModel::AfvPde(cfg)),
        ComputedEngineCapability::Unsupported { .. }
    ));
}

#[test]
fn w7_k1_affine_and_recovery_tangents_are_single_pass() {
    let c = resolve(spec(365));
    let mut m = market(100.0, 0.25, 0.03, 0.02);
    w7_credit(&mut m, 0.2, 0.0);
    let mut cfg = wave6_jump_config();
    cfg.afv.mandatory_terms = Some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
    let params = [
        JumpRiskParameter::FlatVolatility,
        JumpRiskParameter::ParallelRate,
        JumpRiskParameter::ParallelHazard,
        JumpRiskParameter::ParallelBorrow,
        JumpRiskParameter::JumpIntensity,
        JumpRiskParameter::MertonMean,
        JumpRiskParameter::MertonStdDev,
    ];
    let risk = JumpTangentRequest {
        parameters: &params,
        include_spatial_greeks: true,
        theta_days: None,
    };
    for lambda in [0.0, 0.7] {
        let r = price_jump_diffusion_afv_pide_with_tangents(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda,
                mu_j: -0.1,
                sigma_j: 0.2,
            },
            &cfg,
            &risk,
        )
        .unwrap();
        let expected = 100.0 * (-0.02_f64).exp();
        assert!((r.valuation.valuation.model_price - expected).abs() < 1e-8);
        assert!((r.spatial_delta - expected / 100.0).abs() < 1e-9);
        assert!(r.spatial_gamma.abs() < 1e-9);
        for (i, &g) in r.price_tangents.iter().enumerate() {
            if i == 3 {
                assert!((g + expected).abs() < 1e-7);
            } else {
                assert!(g.abs() < 1e-7, "{i} {g}");
            }
        }
        assert!(r.primal_rollbacks <= 5, "{}", r.primal_rollbacks);
    }
    let c = w7_debt(365);
    w7_credit(&mut m, 0.2, 0.4);
    cfg.afv.mandatory_terms = None;
    let params = [
        JumpRiskParameter::Recovery,
        JumpRiskParameter::ParallelHazard,
        JumpRiskParameter::JumpIntensity,
        JumpRiskParameter::KouUpDecay,
    ];
    let r = price_jump_diffusion_afv_pide_with_tangents(
        &c,
        &m,
        CcbJumpModel::Kou {
            lambda: 0.4,
            p_up: 0.3,
            eta_up: 1.8,
            eta_down: 4.0,
        },
        &cfg,
        &JumpTangentRequest {
            parameters: &params,
            include_spatial_greeks: true,
            theta_days: None,
        },
    )
    .unwrap();
    let expected = 20.0 * (1.0 - (-0.23_f64).exp()) / 0.23;
    assert!((r.price_tangents[0] - expected).abs() < 1e-8);
    assert!((r.cash_component_tangents[0] - expected).abs() < 1e-8);
    assert!(r.price_tangents[2].abs() < 1e-8 && r.price_tangents[3].abs() < 1e-8);
}

#[test]
fn w7_k2_delivery_calendar_dividends_default_and_pending_tail() {
    let mut s = spec(2);
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let mut m = market(200.0, 0.0, 0.0, 0.0);
    let cfg = wave6_jump_config();
    let election = c.spec.spec.maturity_date;
    let pending = resolve_conversion_delivery(&c, election, 1.0, 200.0, &w7_policy(false)).unwrap();
    assert_eq!(pending.settlement_date, valuation().add_days(6)); // Friday + two sessions = Tuesday.
    m.dividends.push(DiscreteDividend {
        date: election.add_days(3),
        amount: 20.0,
    });
    for entitled in [false, true] {
        let slices = price_conversion_delivery_slices(
            &c,
            &m,
            None,
            &cfg,
            &w7_policy(entitled),
            &[election, election],
            &[JumpRiskParameter::ParallelBorrow],
        )
        .unwrap();
        let i = slices.values[0].len() / 2;
        assert!((slices.values[0][i] - if entitled { 200.0 } else { 180.0 }).abs() < 1e-9);
        assert_eq!(slices.values[0], slices.values[1]);
    }
    let mut rolled = m.clone();
    rolled.valuation_date = election.add_days(1);
    rolled.discount_curve.reference_date = rolled.valuation_date;
    rolled.equity_surface.as_mut().unwrap().valuation_date = rolled.valuation_date;
    let (value, _) = price_resolved_conversion_delivery(
        &c,
        &rolled,
        &pending,
        None,
        &cfg,
        &w7_policy(false),
        &[],
    )
    .unwrap();
    assert!((value - 180.0).abs() < 1e-8);
    rolled.dividends.clear();
    rolled.valuation_date = pending.settlement_date;
    rolled.discount_curve.reference_date = rolled.valuation_date;
    rolled.equity_surface.as_mut().unwrap().valuation_date = rolled.valuation_date;
    assert_eq!(
        price_resolved_conversion_delivery(
            &c,
            &rolled,
            &pending,
            None,
            &cfg,
            &w7_policy(false),
            &[]
        )
        .unwrap()
        .0,
        0.0
    );
    m.dividends.clear();
    w7_credit(&mut m, 0.7, 0.4);
    m.borrow_curve.as_mut().unwrap().values = vec![0.2];
    let slices = price_conversion_delivery_slices(
        &c,
        &m,
        None,
        &cfg,
        &w7_policy(false),
        &[election],
        &[JumpRiskParameter::ParallelHazard],
    )
    .unwrap();
    let i = slices.values[0].len() / 2;
    let expected = 200.0 * (-0.2 * 4.0 / 365.0_f64).exp();
    assert!((slices.values[0][i] - expected).abs() < 1e-8);
    assert!(slices.tangents[0][0][i].abs() < 1e-8);
    m.credit_recovery = Some(0.0);
    let priced =
        price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &w7_policy(false)).unwrap();
    assert!(
        (priced.model_price - 200.0 * (-0.2 * 6.0 / 365.0_f64).exp()).abs() < 1e-8,
        "{}",
        priced.model_price
    );
}

#[test]
fn w7_f25_heston_fractional_trigger_matches_the_single_variance_limit() {
    let mut s = spec(30);
    s.conversion.suspension_windows = vec![ConversionSuspension {
        start_date: valuation(),
        end_date: s.maturity_date,
    }];
    s.issuer_calls.push(IssuerCallWindow {
        start_date: s.maturity_date,
        end_date: s.maturity_date,
        price: 80.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(TriggerRule {
            required_days: 1,
            window_days: 2,
            threshold: 1.0,
            direction: TriggerDirection::AtLeast,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
        }),
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(s);
    let m = market(100.0, 0.2, 0.0, 0.0);
    let afv = price_afv_pde(
        &c,
        &m,
        &AfvPdeConfig {
            spot_nodes: 81,
            time_steps: 80,
            log_half_width: 2.0,
            future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    let heston = price_heston_stochastic_vol_cb(
        &c,
        &m,
        &HestonCbConfig {
            spot_nodes: 81,
            time_steps: 80,
            variance_states: 5,
            long_run_variance_theta: 0.04,
            vol_of_vol_xi: 1e-6,
            spot_vol_correlation_rho: 0.0,
            future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        afv.total_price > 80.1 && afv.total_price < 99.9,
        "{}",
        afv.total_price
    );
    assert!(
        (heston.report.total_price - afv.total_price).abs() < 0.15,
        "{} {}",
        heston.report.total_price,
        afv.total_price
    );
}

#[test]
fn w7_f26_equal_rules_retain_positional_clause_histories() {
    let rule = TriggerRule {
        required_days: 2,
        window_days: 4,
        threshold: 1.0,
        direction: TriggerDirection::AtLeast,
        missing_policy: MissingObservationPolicy::CountAsNonQualifying,
    };
    let mut s = spec(2);
    for (price, day) in [(90.0, 2), (80.0, 1)] {
        s.issuer_calls.push(IssuerCallWindow {
            start_date: valuation().add_days(day),
            end_date: valuation().add_days(day),
            price,
            notice_days: 0,
            hard_protection_until: None,
            trigger: Some(rule),
            clean_price: false,
            call_waivers: vec![],
        });
    }
    let mut c = resolve(s);
    c.state.trigger_counters = vec![
        TriggerCounterState {
            rule,
            qualifying_days: 0,
            window_observations: 4,
            active: false,
            window_qualifying_mask: vec![2; 4],
            audit: vec![],
        },
        TriggerCounterState {
            rule,
            qualifying_days: 2,
            window_observations: 4,
            active: true,
            window_qualifying_mask: vec![2, 2, 3, 3],
            audit: vec![],
        },
    ];
    let m = market(1.0, 0.0, 0.0, 0.0);
    let mut cfg = wave6_cross_config(0.0);
    cfg.fx_volatility = 0.0;
    let result = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    assert!(
        (result.valuation.model_price - 80.0).abs() < 1e-10,
        "{}",
        result.valuation.model_price
    );
    c.state.trigger_counters.swap(0, 1);
    let result = price_cross_currency_ccb(&c, &m, &cfg).unwrap();
    assert!(
        (result.valuation.model_price - 90.0).abs() < 1e-10,
        "{}",
        result.valuation.model_price
    );

    // Both rules have the same threshold, but only one reset was triggered.
    let mut s = spec(6);
    s.conversion.window_start = valuation().add_days(1);
    for (days, reset_price) in [(1, 80.0), (2, 50.0)] {
        s.resets.push(ResetRule {
            effective_date: valuation().add_days(days),
            lower_bound: 1.0,
            upper_bound: None,
            reset_price,
            trigger: Some(rule),
            floor_ratio: None,
            statutory_floor: None,
            source_id: format!("reset-{days}"),
        });
    }
    let mut bond = resolve(s);
    bond.state.reset_active = true;
    bond.state.trigger_counters = c.state.trigger_counters;
    let last = Some(bond.spec.spec.maturity_date);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let config = TfLatticeConfig {
        future_trigger_mode: FutureTriggerMode::FrozenTriggerStatus,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let willow = WillowTreeConfig {
        future_trigger_mode: config.future_trigger_mode,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let request = CbPricingRequest {
        model: CbModel::TfLattice(config),
        risk: RiskRequest {
            theta_days: 2.0,
            ..Default::default()
        },
        ..Default::default()
    };
    for strike in [80.0, 50.0] {
        assert_eq!(
            try_conversion_terms_at(&bond, last, true).unwrap(),
            (strike, 100.0 / strike)
        );
        let parity = 100.0 / strike * m.spot;
        let theta = decompose_cb_theta(&bond, &m, &request).unwrap();
        let tree = price_willow_tree_cb(&bond, &m, &willow, &diagnostics()).unwrap();
        for value in [
            theta.base_model_price,
            theta.shifted_model_price,
            tree.total_price,
        ] {
            assert!((value - parity).abs() < 1e-10, "{value} vs {parity}");
        }
        bond.state.trigger_counters.swap(0, 1);
    }
}

#[test]
fn w7_f31_high_local_variance_widens_stencils_instead_of_capping_variance() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.2, 0.0, 0.0);
    let local = JdcevParams {
        reference_spot: 100.0,
        cev_exponent: -0.8,
        max_local_volatility: 2.0,
        compensate_default_drift: false,
        ..Default::default()
    };
    let reference = price_afv_pde(
        &c,
        &m,
        &AfvPdeConfig {
            spot_nodes: 241,
            time_steps: 400,
            log_half_width: 3.0,
            jdcev: Some(local),
            smoothing_width: 0.0,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    let tree = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            steps_per_year: 120,
            jdcev: Some(local),
            include_convergence: false,
            max_nodes: 4_000_000,
            ..Default::default()
        },
        &DiagnosticsRequest {
            include_lattice_summary: true,
            ..diagnostics()
        },
    )
    .unwrap();
    assert!(tree.node_counts.last().unwrap() > &(2 * (tree.grid_times.len() - 1) + 1));
    assert!(
        (tree.total_price - reference.total_price).abs() < 0.2,
        "{} {}",
        tree.total_price,
        reference.total_price
    );
}

#[test]
fn w7_k2_split_frozen_reset_and_election_value_default_recovery() {
    let mut s = spec(30);
    s.conversion.window_start = valuation();
    s.conversion_settlement.settlement_lag_days = 3;
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: valuation().add_days(1),
        factor: 2.0,
        source_id: "w7-split".into(),
    });
    s.corporate_actions.push(CorporateAction::DownwardReset {
        effective_date: valuation().add_days(2),
        new_price: 25.0,
        source_id: "w7-reset-pending".into(),
    });
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let cfg = wave6_jump_config();
    let slices = price_conversion_delivery_slices(
        &c,
        &m,
        None,
        &cfg,
        &w7_policy(false),
        &[valuation()],
        &[],
    )
    .unwrap();
    assert!((slices.values[0][slices.values[0].len() / 2] - 200.0).abs() < 1e-9);
    let mut c = c;
    c.spec.spec.default_terms.default_date = Some(valuation().add_days(2));
    let mut policy = w7_policy(false);
    policy.default_settlement = PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4);
    let slices = price_conversion_delivery_slices(
        &c,
        &m,
        None,
        &cfg,
        &policy,
        &[valuation()],
        &[JumpRiskParameter::Recovery],
    )
    .unwrap();
    let i = slices.values[0].len() / 2;
    assert!((slices.values[0][i] - 80.0).abs() < 1e-8);
    assert!((slices.tangents[0][0][i] - 200.0).abs() < 1e-8);
    assert!((slices.cash_components[0][i] - 80.0).abs() < 1e-8);
}

#[test]
fn w7_k1_market_jump_and_pillar_lanes_match_same_mesh_bumps() {
    let c = resolve(spec(365));
    let mut m = market(100.0, 0.27, 0.031, 0.018);
    w7_credit(&mut m, 0.11, 0.4);
    let mut cfg = wave6_jump_config();
    cfg.afv.spot_nodes = 61;
    cfg.afv.time_steps = 24;
    cfg.jump_nodes = 15;
    let law = CcbJumpModel::Merton {
        lambda: 0.37,
        mu_j: -0.13,
        sigma_j: 0.19,
    };
    let parameters = [
        JumpRiskParameter::Recovery,
        JumpRiskParameter::FlatVolatility,
        JumpRiskParameter::ParallelRate,
        JumpRiskParameter::ParallelHazard,
        JumpRiskParameter::ParallelBorrow,
        JumpRiskParameter::JumpIntensity,
        JumpRiskParameter::MertonMean,
        JumpRiskParameter::MertonStdDev,
        JumpRiskParameter::DiscountPillar(0),
        JumpRiskParameter::HazardPillar(0),
    ];
    let tangents = price_jump_diffusion_afv_pide_with_tangents(
        &c,
        &m,
        law,
        &cfg,
        &JumpTangentRequest {
            parameters: &parameters,
            include_spatial_greeks: true,
            theta_days: None,
        },
    )
    .unwrap();
    let base = price_jump_diffusion_afv_pide(&c, &m, law, &cfg).unwrap();
    assert!((tangents.valuation.valuation.model_price - base.valuation.model_price).abs() < 1e-10);
    for (index, parameter) in parameters.iter().enumerate() {
        let bumped = |shift: f64| {
            let mut m = m.clone();
            let mut lambda = 0.37;
            let mut mu_j = -0.13;
            let mut sigma_j = 0.19;
            match parameter {
                JumpRiskParameter::Recovery => m.credit_recovery = Some(0.4 + shift),
                JumpRiskParameter::FlatVolatility => {
                    m.equity_surface.as_mut().unwrap().flat_volatility += shift
                }
                JumpRiskParameter::ParallelRate => {
                    for (&t, p) in m
                        .discount_curve
                        .times
                        .iter()
                        .zip(&mut m.discount_curve.discounts)
                    {
                        *p *= (-shift * t).exp();
                    }
                }
                JumpRiskParameter::ParallelHazard => {
                    for h in &mut m.credit_curve.as_mut().unwrap().hazard_rates {
                        *h += shift;
                    }
                }
                JumpRiskParameter::ParallelBorrow => {
                    for q in &mut m.borrow_curve.as_mut().unwrap().values {
                        *q += shift;
                    }
                }
                JumpRiskParameter::JumpIntensity => lambda += shift,
                JumpRiskParameter::MertonMean => mu_j += shift,
                JumpRiskParameter::MertonStdDev => sigma_j += shift,
                JumpRiskParameter::DiscountPillar(i) => {
                    m.discount_curve.discounts[*i] *= (-shift * m.discount_curve.times[*i]).exp()
                }
                JumpRiskParameter::HazardPillar(i) => {
                    m.credit_curve.as_mut().unwrap().hazard_rates[*i] += shift
                }
                _ => unreachable!(),
            }
            price_jump_diffusion_afv_pide(
                &c,
                &m,
                CcbJumpModel::Merton {
                    lambda,
                    mu_j,
                    sigma_j,
                },
                &cfg,
            )
            .unwrap()
            .valuation
        };
        for bump in [1e-4, 1e-5] {
            let up = bumped(bump);
            let down = bumped(-bump);
            let fd = (up.model_price - down.model_price) / (2.0 * bump);
            let fd_cash = (up.bond_floor - down.bond_floor) / (2.0 * bump);
            assert!(
                (tangents.price_tangents[index] - fd).abs() < 2e-4 * (1.0 + fd.abs()),
                "{parameter:?}: {} {fd}",
                tangents.price_tangents[index]
            );
            assert!(
                (tangents.cash_component_tangents[index] - fd_cash).abs()
                    < 2e-4 * (1.0 + fd_cash.abs()),
                "cash {parameter:?}: {} {fd_cash}",
                tangents.cash_component_tangents[index]
            );
        }
    }
    // Fill every supported lane, with repeated/reordered parameters, and reuse
    // the finite-difference-checked price and cash tangents above as the oracle.
    let full_parameters: [_; 32] = std::array::from_fn(|j| parameters[(31 - j) % parameters.len()]);
    let full = price_jump_diffusion_afv_pide_with_tangents(
        &c,
        &m,
        law,
        &cfg,
        &JumpTangentRequest {
            parameters: &full_parameters,
            include_spatial_greeks: true,
            theta_days: None,
        },
    )
    .unwrap();
    assert_eq!(
        full.valuation.valuation.model_price,
        tangents.valuation.valuation.model_price
    );
    assert_eq!(full.price_tangents.len(), 32);
    assert_eq!(full.cash_component_tangents.len(), 32);
    for j in 0..32 {
        let original = (31 - j) % parameters.len();
        assert_eq!(full.price_tangents[j], tangents.price_tangents[original]);
        assert_eq!(
            full.cash_component_tangents[j],
            tangents.cash_component_tangents[original]
        );
    }
    let invalid = JumpTangentRequest {
        parameters: &[JumpRiskParameter::Recovery; 33],
        include_spatial_greeks: false,
        theta_days: None,
    };
    assert!(matches!(
        price_jump_diffusion_afv_pide_with_tangents(&c, &m, law, &cfg, &invalid),
        Err(CbPricingError::ResourceLimit(_))
    ));
    let invalid = JumpTangentRequest {
        parameters: &[JumpRiskParameter::KouUpDecay],
        include_spatial_greeks: false,
        theta_days: None,
    };
    assert!(matches!(
        price_jump_diffusion_afv_pide_with_tangents(&c, &m, law, &cfg, &invalid),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let invalid = JumpTangentRequest {
        parameters: &[JumpRiskParameter::DiscountPillar(99)],
        include_spatial_greeks: false,
        theta_days: None,
    };
    assert!(matches!(
        price_jump_diffusion_afv_pide_with_tangents(&c, &m, law, &cfg, &invalid),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn w7_k2_pending_theta_survives_maturity_and_policy_calibration_reprices() {
    let mut s = spec(2);
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let mut m = market(100.0, 0.25, 0.03, 0.02);
    let policy = w7_policy(false);
    let mut cfg = wave6_jump_config();
    cfg.afv.spot_nodes = 31;
    cfg.afv.time_steps = 16;
    cfg.jump_nodes = 7;
    for vol in [1e-4, 1.01e-4, 0.2, 3.0] {
        let candidate = m.with_parallel_vol_shift(vol - 0.25).unwrap();
        let quote_price =
            price_cb_with_conversion_delivery_policy(&c, &candidate, None, &cfg, &policy)
                .unwrap()
                .model_price;
        let fit = CbCalibrator::implied_volatility_with_conversion_delivery(
            &c,
            &m,
            None,
            &cfg,
            &policy,
            &CalibrationQuote {
                target: quote_price,
                bid: None,
                ask: None,
                weight: 1.0,
                convention: QuoteConvention::DirtyPrice,
                stale: false,
                limit_hit: false,
            },
            &CbCalibrationObjective {
                convention: QuoteConvention::DirtyPrice,
                ..Default::default()
            },
        )
        .unwrap();
        if vol == 1e-4 || vol == 3.0 {
            assert_eq!(fit.parameter, vol);
        } else {
            assert!(
                (fit.parameter - vol).abs() < 1e-8,
                "vol={vol} fit={}",
                fit.parameter
            );
        }
        assert!(fit.residual.abs() < 1e-8);
    }
    let election = c.spec.spec.maturity_date;
    let pending = resolve_conversion_delivery(&c, election, 1.0, 100.0, &policy).unwrap();
    m.valuation_date = election;
    m.discount_curve.reference_date = election;
    m.equity_surface.as_mut().unwrap().valuation_date = election;
    let risk = evaluate_conversion_delivery_risk(
        &c,
        &m,
        &pending,
        None,
        &cfg,
        &policy,
        &[JumpRiskParameter::ParallelHazard],
        Some(1),
    )
    .unwrap();
    assert!(risk.value > 99.0);
    assert!(risk.theta_per_day.unwrap() > 0.0);
    assert!(risk.parameter_tangents[0].abs() < 1e-9);
    let settled =
        evaluate_conversion_delivery_risk(&c, &m, &pending, None, &cfg, &policy, &[], Some(4))
            .unwrap();
    assert!((settled.theta_per_day.unwrap() + settled.value / 4.0).abs() < 1e-10);
}

#[test]
fn w7_f11_heston_cash_boundary_has_the_same_recovery_source_in_every_slice() {
    let c = w7_debt(365);
    let mut m = market(100.0, 0.5, 0.03, 0.0);
    w7_credit(&mut m, 0.2, 0.4);
    let mut prices = Vec::new();
    for width in [2.0, 4.0] {
        let r = price_heston_stochastic_vol_cb(
            &c,
            &m,
            &HestonCbConfig {
                spot_nodes: 61,
                variance_states: 5,
                time_steps: 160,
                grid_std_devs: width,
                long_run_variance_theta: 0.25,
                vol_of_vol_xi: 0.2,
                ..Default::default()
            },
        )
        .unwrap();
        prices.push(r.report.total_price);
    }
    assert!((prices[0] - prices[1]).abs() < 1e-9, "{prices:?}");
    let expected = 100.0 * (-0.23_f64).exp() + 8.0 * (1.0 - (-0.23_f64).exp()) / 0.23;
    assert!((prices[0] - expected).abs() < 0.02);
}

fn w8_config() -> JumpAfvPideConfig {
    let mut c = wave6_jump_config();
    c.afv.spot_nodes = 61;
    c.afv.time_steps = 24;
    c.jump_nodes = 15;
    c
}
fn w8_coupon(s: &mut ConvertibleBondSpec, date: Date) {
    s.coupons.push(CouponPeriod {
        start_date: valuation(),
        end_date: date,
        payment_date: date,
        kind: CouponKind::Fixed {
            rate: 365.0 / (100.0 * (date - valuation()) as f64),
        },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
}
#[allow(clippy::needless_range_loop)]
#[test]
fn w8_f01_nonlinear_kou_decay_tangents_follow_adaptive_endpoints() {
    let c = resolve(spec(60));
    let mut cfg = w8_config();
    for nodes in [7, 15, 41] {
        cfg.jump_nodes = nodes;
        for spot in [80.0, 120.0] {
            let m = market(spot, 0.27, 0.031, 0.018);
            let law = CcbJumpModel::Kou {
                lambda: 0.7,
                p_up: 0.3,
                eta_up: 2.0,
                eta_down: 3.0,
            };
            let ad = price_jump_diffusion_afv_pide_with_tangents(
                &c,
                &m,
                law,
                &cfg,
                &JumpTangentRequest {
                    parameters: &[
                        JumpRiskParameter::KouUpDecay,
                        JumpRiskParameter::KouDownDecay,
                    ],
                    include_spatial_greeks: false,
                    theta_days: None,
                },
            )
            .unwrap();
            for lane in 0..2 {
                for bump in [1e-4, 1e-5] {
                    let price = |x| {
                        price_jump_diffusion_afv_pide(
                            &c,
                            &m,
                            CcbJumpModel::Kou {
                                lambda: 0.7,
                                p_up: 0.3,
                                eta_up: 2.0 + if lane == 0 { x } else { 0.0 },
                                eta_down: 3.0 + if lane == 1 { x } else { 0.0 },
                            },
                            &cfg,
                        )
                        .unwrap()
                        .valuation
                        .model_price
                    };
                    let fd = (price(bump) - price(-bump)) / (2.0 * bump);
                    assert!(
                        (fd - ad.price_tangents[lane]).abs() < 2e-5 * (1.0 + fd.abs()),
                        "nodes={nodes} spot={spot} lane={lane} AD={} FD={fd}",
                        ad.price_tangents[lane]
                    );
                }
            }
        }
    }
}
#[test]
fn w8_f02_support_boundary_is_not_a_classical_derivative() {
    let c = resolve(spec(365));
    let mut cfg = w8_config();
    cfg.afv.mandatory_terms = Some(MandatoryConversionTerms::Percs { cap_price: 110.0 });
    let threshold = 0.1 / (3.0 / 24.0_f64).sqrt();
    let mut prices = Vec::new();
    for sigma in [threshold - 1e-9, threshold, threshold + 1e-9] {
        let mut m = market(100.0, sigma, 0.031, 0.018);
        w7_credit(&mut m, 0.11, 0.0);
        let r = price_jump_diffusion_afv_pide_with_tangents(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda: 0.37,
                mu_j: -0.13,
                sigma_j: 0.19,
            },
            &cfg,
            &JumpTangentRequest {
                parameters: &[JumpRiskParameter::FlatVolatility],
                include_spatial_greeks: false,
                theta_days: None,
            },
        )
        .unwrap();
        assert!(r.active_set_kink);
        prices.push(r.valuation.valuation.model_price);
    }
    assert!((prices[2] - prices[0]).abs() > 0.1);
    let m = market(137.0, 0.273, 0.031, 0.018);
    let r = price_jump_diffusion_afv_pide_with_tangents(
        &c,
        &m,
        CcbJumpModel::Merton {
            lambda: 0.37,
            mu_j: -0.13,
            sigma_j: 0.19,
        },
        &cfg,
        &JumpTangentRequest {
            parameters: &[JumpRiskParameter::JumpIntensity],
            include_spatial_greeks: false,
            theta_days: None,
        },
    )
    .unwrap();
    assert!(
        !r.active_set_kink,
        "a mandatory cap is not a voluntary conversion tie"
    );
}
#[test]
fn w8_f03_f12_delivery_default_is_absorbing_before_any_election_lookup() {
    for day in [0, 1, 2] {
        let mut s = spec(2);
        s.conversion.window_start = valuation();
        s.conversion.mandatory_conversion_date = Some(valuation().add_days(2));
        s.default_terms.default_date = Some(valuation().add_days(day));
        s.default_terms.recovery_rate = 0.4;
        s.default_terms.accrued_coupon = day == 2;
        s.conversion_settlement.settlement_lag_days = 2;
        let mat = s.maturity_date;
        w8_coupon(&mut s, mat);
        s.corporate_actions.push(CorporateAction::BonusOrSplit {
            source_id: "default-split".into(),
            effective_date: mat,
            factor: 2.0,
        });
        let c = resolve(s);
        let m = market(200.0, 0.0, 0.0, 0.0);
        let cfg = w8_config();
        let scalar =
            price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &w7_policy(false))
                .unwrap();
        let ad = price_cb_with_conversion_delivery_policy_and_tangents(
            &c,
            &m,
            None,
            &cfg,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            &DeliveryTangentRequest {
                parameters: &[DeliveryRiskParameter::Market(JumpRiskParameter::Recovery)],
                include_spatial_greeks: true,
            },
        )
        .unwrap();
        let expected = if day == 2 { 41.0 } else { 40.0 };
        assert!((scalar.model_price - expected).abs() < 1e-8);
        assert!((ad.valuation.model_price - expected).abs() < 1e-8);
        assert!((ad.valuation.bond_floor - expected).abs() < 1e-8);
        assert!(ad.spatial_delta.abs() < 1e-10);
        assert!(
            ad.price_tangents[0].abs() < 1e-10,
            "dated settlement is contractual, not a market recovery bump"
        );
    }
}
#[test]
fn w8_f04_f05_f12_post_action_and_forced_elections_keep_common_coupon() {
    for day in [1, 2] {
        for split in [false, true] {
            let mut s = spec(2);
            let election = valuation().add_days(day);
            s.conversion.mandatory_conversion_date = Some(election);
            s.conversion_settlement.settlement_lag_days = 2;
            w8_coupon(&mut s, election);
            if split {
                s.corporate_actions.push(CorporateAction::BonusOrSplit {
                    source_id: "split".into(),
                    effective_date: election,
                    factor: 2.0,
                });
            }
            let c = resolve(s);
            let mut m = market(200.0, 0.0, 0.0, 0.0);
            if !split {
                m.dividends.push(DiscreteDividend {
                    date: election,
                    amount: 20.0,
                });
            }
            let cfg = w8_config();
            let r = price_cb_with_conversion_delivery_policy_and_tangents(
                &c,
                &m,
                None,
                &cfg,
                &w7_policy(false),
                &DeliveryClauseConfig::default(),
                &DeliveryTangentRequest {
                    parameters: &[DeliveryRiskParameter::Market(JumpRiskParameter::Recovery)],
                    include_spatial_greeks: true,
                },
            )
            .unwrap();
            let expected = if split { 201.0 } else { 181.0 };
            assert!(
                (r.valuation.model_price - expected).abs() < 1e-8,
                "day={day} split={split}: {}",
                r.valuation.model_price
            );
            assert!((r.valuation.bond_floor - 1.0).abs() < 1e-8);
        }
    }
    let mut s = spec(365);
    s.conversion.mandatory_conversion_date = Some(valuation().add_days(2));
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.2);
    let r = price_cb_with_conversion_delivery_policy(&c, &m, None, &w8_config(), &w7_policy(false))
        .unwrap();
    let expected = 200.0 * (-0.2 * 6.0 / 365.0_f64).exp();
    assert!(
        (r.model_price - expected).abs() < 1e-8,
        "{} {expected}",
        r.model_price
    );
}
#[test]
fn w8_f06_passive_composition_is_reversed_as_a_whole_after_maturity() {
    for reverse in [false, true] {
        for entitled in [false, true] {
            let mut s = spec(2);
            let date = valuation().add_days(5);
            s.corporate_actions = vec![
                CorporateAction::Dividend {
                    source_id: "div".into(),
                    ex_date: date,
                    amount_per_share: 10.0,
                },
                CorporateAction::BonusOrSplit {
                    source_id: "split".into(),
                    effective_date: date,
                    factor: 2.0,
                },
            ];
            if reverse {
                s.corporate_actions.reverse();
            }
            // Pending-tail actions are supplied independently of the expired live bond.
            let actions = std::mem::take(&mut s.corporate_actions);
            let mut c = resolve(s);
            c.spec.spec.corporate_actions = actions;
            let m = market(200.0, 0.0, 0.0, 0.0);
            let pending = ResolvedConversionDelivery {
                election_date: valuation(),
                settlement_date: date,
                shares: 1.0,
                fixed_cash: 7.0,
                election_value_for_recovery: 207.0,
            };
            let r = price_resolved_conversion_delivery(
                &c,
                &m,
                &pending,
                None,
                &w8_config(),
                &w7_policy(entitled),
                &[],
            )
            .unwrap();
            assert!(
                (r.0 - if entitled { 207.0 } else { 197.0 }).abs() < 1e-8,
                "{}",
                r.0
            );
        }
    }
}
#[test]
fn w8_f07_no_subday_borrowing_of_tomorrows_reset_terms() {
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.corporate_actions.push(CorporateAction::DownwardReset {
        source_id: "tomorrow".into(),
        effective_date: s.maturity_date,
        new_price: 50.0,
    });
    let c = resolve(s);
    let m = market(100.0, 0.0, 0.0, 0.2);
    for steps in [365, 730] {
        let mut cfg = w8_config();
        cfg.afv.time_steps = steps;
        let r = price_jump_diffusion_afv_pide(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda: 0.0,
                mu_j: 0.0,
                sigma_j: 0.0,
            },
            &cfg,
        )
        .unwrap();
        let expected = 200.0 * (-0.2 * 2.0 / 365.0_f64).exp();
        assert!(
            (r.valuation.model_price - expected).abs() < 1e-8,
            "{} {expected}",
            r.valuation.model_price
        );
        let afv = price_afv_pde(&c, &m, &cfg.afv, &diagnostics()).unwrap();
        assert!((afv.total_price - expected).abs() < 0.02);
    }
    // An arbitrary epsilon in the floor would grant the split at this knot.
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        source_id: "narrow-split".into(),
        effective_date: s.maturity_date,
        factor: 2.0,
    });
    let c = resolve(s);
    let mut m = market(200.0, 0.0, 0.0, 0.0);
    m.borrow_curve.as_mut().unwrap().times = vec![2.0 / 365.0 - 1e-12, 8.0];
    m.borrow_curve.as_mut().unwrap().values = vec![0.0, 0.0];
    let p = price_jump_diffusion_afv_pide(
        &c,
        &m,
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
        &w8_config(),
    )
    .unwrap();
    assert!((p.valuation.model_price - 200.0).abs() < 1e-8);
}
#[test]
fn w8_f08_affine_and_capped_upper_boundaries_and_recovery_ift() {
    let c = resolve(spec(365));
    let mut m = market(100.0, 0.5, 0.03, 0.02);
    for width in [0.1, 1.0, 3.0] {
        let cfg = AfvPdeConfig {
            spot_nodes: 121,
            time_steps: 240,
            log_half_width: width,
            mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
            smoothing_width: 0.0,
            ..Default::default()
        };
        let p = price_afv_pde(&c, &m, &cfg, &diagnostics()).unwrap();
        assert!(
            (p.total_price - 100.0 * (-0.02_f64).exp()).abs() < 0.01,
            "width={width}: {}",
            p.total_price
        );
        let capped = price_afv_pde(
            &c,
            &m,
            &AfvPdeConfig {
                mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1.0 }),
                ..cfg
            },
            &diagnostics(),
        )
        .unwrap();
        assert!((capped.total_price - (-0.03_f64).exp()).abs() < 1e-5);
    }
    // The last physical pair straddles the cap; its secant is NOT the
    // admitted constant upper asymptote.
    let cap = 100.0 * 0.1_f64.exp() * (1.0 - 1e-5);
    let narrow = AfvPdeConfig {
        spot_nodes: 121,
        time_steps: 120,
        log_half_width: 0.1,
        mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: cap }),
        smoothing_width: 0.0,
        ..Default::default()
    };
    let p = price_afv_pde(&c, &m, &narrow, &diagnostics()).unwrap();
    assert!((p.diagnostics.boundaries.upper_value - cap * (-0.03_f64).exp()).abs() < 1e-9);
    let c = w7_debt(365);
    w7_credit(&mut m, 0.2, 0.4);
    let cfg = AfvPdeConfig {
        spot_nodes: 81,
        time_steps: 120,
        log_half_width: 0.2,
        smoothing_width: 0.0,
        ..Default::default()
    };
    let ad = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
    let mut up = m.clone();
    up.credit_recovery = Some(0.40001);
    let mut down = m.clone();
    down.credit_recovery = Some(0.39999);
    let fd = (price_afv_pde(&c, &up, &cfg, &diagnostics())
        .unwrap()
        .total_price
        - price_afv_pde(&c, &down, &cfg, &diagnostics())
            .unwrap()
            .total_price)
        / 2e-5;
    assert!((ad.upsilon_recovery - fd).abs() < 1e-6);
}
#[test]
fn w8_f12_mandatory_coupon_survives_in_afv_jump_and_cash_lanes() {
    for configured in [false, true] {
        let mut s = spec(2);
        let maturity = s.maturity_date;
        w8_coupon(&mut s, maturity);
        if !configured {
            s.conversion.mandatory_conversion_date = Some(maturity);
        }
        let c = resolve(s);
        let m = market(200.0, 0.0, 0.0, 0.0);
        let mut cfg = w8_config();
        if configured {
            cfg.afv.mandatory_terms = Some(MandatoryConversionTerms::Percs { cap_price: 1e50 });
        }
        let a = price_afv_pde_with_ift_greeks(&c, &m, &cfg.afv, &diagnostics()).unwrap();
        let j = price_jump_diffusion_afv_pide_with_tangents(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda: 0.0,
                mu_j: 0.0,
                sigma_j: 0.0,
            },
            &cfg,
            &JumpTangentRequest {
                parameters: &[JumpRiskParameter::ParallelRate],
                include_spatial_greeks: false,
                theta_days: None,
            },
        )
        .unwrap();
        assert!((a.pde_result.total_price - 201.0).abs() < 1e-8);
        assert!((a.pde_result.bond_floor - 1.0).abs() < 1e-8);
        assert!((j.valuation.valuation.model_price - 201.0).abs() < 1e-8);
        assert!((j.valuation.valuation.bond_floor - 1.0).abs() < 1e-8);
        assert!((j.cash_component_tangents[0] + 2.0 / 365.0).abs() < 1e-8);
    }
}
#[test]
fn w8_k2_zero_lag_identity_and_separate_pending_recovery_lane() {
    let c = resolve(spec(60));
    let m = market(113.0, 0.27, 0.031, 0.018);
    let cfg = w8_config();
    let law = CcbJumpModel::Merton {
        lambda: 0.4,
        mu_j: -0.12,
        sigma_j: 0.18,
    };
    let a = price_jump_diffusion_afv_pide_with_tangents(
        &c,
        &m,
        law,
        &cfg,
        &JumpTangentRequest {
            parameters: &[
                JumpRiskParameter::FlatVolatility,
                JumpRiskParameter::ParallelRate,
            ],
            include_spatial_greeks: true,
            theta_days: None,
        },
    )
    .unwrap();
    let b = price_cb_with_conversion_delivery_policy_and_tangents(
        &c,
        &m,
        Some(law),
        &cfg,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &[
                DeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility),
                DeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate),
            ],
            include_spatial_greeks: true,
        },
    )
    .unwrap();
    assert!(
        (a.valuation.valuation.model_price - b.valuation.model_price).abs() < 1e-9,
        "{} {}",
        a.valuation.valuation.model_price,
        b.valuation.model_price
    );
    for j in 0..2 {
        assert!((a.price_tangents[j] - b.price_tangents[j]).abs() < 1e-8);
    }
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let mut m = market(200.0, 0.0, 0.03, 0.02);
    w7_credit(&mut m, 0.7, 0.4);
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.35),
        ..w7_policy(false)
    };
    let params = [
        DeliveryRiskParameter::PendingRecovery,
        DeliveryRiskParameter::Market(JumpRiskParameter::Recovery),
        DeliveryRiskParameter::Market(JumpRiskParameter::ParallelHazard),
    ];
    let r = price_cb_with_conversion_delivery_policy_and_tangents(
        &c,
        &m,
        None,
        &cfg,
        &policy,
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &params,
            include_spatial_greeks: true,
        },
    )
    .unwrap();
    for j in 0..3 {
        let price = |sign: f64| {
            let mut mm = m.clone();
            let mut pp = policy;
            if j == 0 {
                pp.default_settlement =
                    PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(
                        0.35 + sign * 1e-5,
                    );
            }
            if j == 1 {
                mm.credit_recovery = Some(0.4 + sign * 1e-5);
            }
            if j == 2 {
                mm.credit_curve.as_mut().unwrap().hazard_rates[0] += sign * 1e-5;
            }
            price_cb_with_conversion_delivery_policy_and_clauses(
                &c,
                &mm,
                None,
                &cfg,
                &pp,
                &DeliveryClauseConfig::default(),
            )
            .unwrap()
        };
        let up = price(1.0);
        let down = price(-1.0);
        assert!(
            ((up.model_price - down.model_price) / 2e-5 - r.price_tangents[j]).abs() < 1e-5,
            "lane={j}"
        );
        assert!(
            ((up.bond_floor - down.bond_floor) / 2e-5 - r.cash_component_tangents[j]).abs() < 1e-5
        );
    }
    assert!((r.price_tangents[0] - r.price_tangents[1]).abs() > 0.1);
}
#[test]
fn w8_k2_notice_is_a_conditional_value_and_defaults_during_notice() {
    let mut s = spec(30);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation(),
        end_date: valuation(),
        price: 100.0,
        notice_days: 2,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(s.clone());
    let m = market(100.0, 0.3, 0.03, 0.02);
    let mut cfg = w8_config();
    cfg.afv.spot_nodes = 401;
    cfg.afv.log_half_width = 1.0;
    cfg.afv.time_steps = 240;
    let clauses = DeliveryClauseConfig {
        notice_clock: NoticeClock::ExchangeSessions,
        conversion_during_notice: false,
        ..Default::default()
    };
    let r = price_cb_with_conversion_delivery_policy_and_clauses(
        &c,
        &m,
        None,
        &cfg,
        &w7_policy(false),
        &clauses,
    )
    .unwrap();
    let t = 2.0 / 365.0_f64;
    let d1 = ((0.03 - 0.02 + 0.5 * 0.3 * 0.3) * t) / (0.3 * t.sqrt());
    let d2 = d1 - 0.3 * t.sqrt();
    let oracle = 100.0 * (-0.03 * t).exp() + 100.0 * (-0.02 * t).exp() * ql_math::norm_cdf(d1)
        - 100.0 * (-0.03 * t).exp() * ql_math::norm_cdf(d2);
    assert!(
        (r.model_price - oracle).abs() < 0.15,
        "{} {oracle}",
        r.model_price
    );
    assert!(r.model_price > 100.5);
    s.default_terms.default_date = Some(valuation().add_days(1));
    s.default_terms.recovery_rate = 0.4;
    let c = resolve(s);
    let r = price_cb_with_conversion_delivery_policy_and_clauses(
        &c,
        &m,
        None,
        &cfg,
        &w7_policy(false),
        &clauses,
    )
    .unwrap();
    assert!((r.model_price - 40.0 * (-0.03 / 365.0_f64).exp()).abs() < 1e-8);
}
#[test]
fn w8_k2_exact_short_masks_and_persistent_prescribed_reset() {
    let rule = TriggerRule {
        required_days: 2,
        window_days: 4,
        threshold: 1.0,
        direction: TriggerDirection::AtLeast,
        missing_policy: MissingObservationPolicy::CountAsNonQualifying,
    };
    let mut s = spec(2);
    s.conversion.suspension_windows.push(ConversionSuspension {
        start_date: valuation(),
        end_date: s.maturity_date,
    });
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(1),
        end_date: s.maturity_date,
        price: 70.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(rule),
        clean_price: false,
        call_waivers: vec![],
    });
    let mut c = resolve(s);
    let mut cfg = w8_config();
    cfg.afv.spot_nodes = 15;
    cfg.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
    for mask in 0..16usize {
        c.state.trigger_counters = vec![TriggerCounterState {
            rule,
            qualifying_days: mask.count_ones() as usize,
            window_observations: 4,
            active: mask.count_ones() >= 2,
            window_qualifying_mask: (0..4).rev().map(|j| 2 + ((mask >> j) & 1) as u8).collect(),
            audit: vec![],
        }];
        let mut next = mask;
        let mut called = false;
        for _ in 0..2 {
            next = (next << 1) & 15;
            called |= next.count_ones() >= 2;
        }
        let r = price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &market(1.0, 0.0, 0.0, 0.0),
            None,
            &cfg,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
        )
        .unwrap();
        assert!(
            (r.model_price - if called { 70.0 } else { 100.0 }).abs() < 1e-8,
            "mask={mask}: {}",
            r.model_price
        );
    }
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.resets.push(ResetRule {
        effective_date: valuation().add_days(1),
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: Some(TriggerRule {
            required_days: 1,
            window_days: 2,
            threshold: 0.7,
            ..rule
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "persistent".into(),
    });
    let c = resolve(s);
    let r = price_cb_with_conversion_delivery_policy_and_clauses(
        &c,
        &market(80.0, 0.0, 0.0, 0.0),
        None,
        &cfg,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
    )
    .unwrap();
    assert!((r.model_price - 160.0).abs() < 1e-8, "{}", r.model_price);
    cfg.max_legal_states = 4;
    assert!(matches!(
        price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &market(80.0, 0.0, 0.0, 0.0),
            None,
            &cfg,
            &w7_policy(false),
            &DeliveryClauseConfig::default()
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w8_f09_equal_rules_keep_call_reset_put_owner_slots_in_scalar_and_delivery_paths() {
    let rule = TriggerRule {
        required_days: 2,
        window_days: 4,
        threshold: 1.0,
        direction: TriggerDirection::AtLeast,
        missing_policy: MissingObservationPolicy::CountAsNonQualifying,
    };
    let counter = |active| TriggerCounterState {
        rule,
        qualifying_days: if active { 2 } else { 0 },
        window_observations: 4,
        active,
        window_qualifying_mask: if active { vec![2, 2, 3, 3] } else { vec![2; 4] },
        audit: vec![],
    };
    let call = |price, day, trigger| IssuerCallWindow {
        start_date: valuation().add_days(day),
        end_date: valuation().add_days(day),
        price,
        notice_days: 0,
        hard_protection_until: None,
        trigger,
        clean_price: false,
        call_waivers: vec![],
    };
    let mut s = spec(2);
    s.issuer_calls = vec![call(1000.0, 0, None), call(80.0, 1, Some(rule))];
    s.resets.push(ResetRule {
        effective_date: valuation().add_days(1),
        lower_bound: 80.0,
        upper_bound: None,
        reset_price: 80.0,
        trigger: Some(rule),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "owned-reset".into(),
    });
    s.holder_puts = vec![
        HolderPutWindow {
            start_date: valuation(),
            end_date: valuation(),
            price: 90.0,
            notice_days: 0,
            clean_price: false,
            trigger: None,
        },
        HolderPutWindow {
            start_date: valuation().add_days(2),
            end_date: valuation().add_days(2),
            price: 130.0,
            notice_days: 0,
            clean_price: false,
            trigger: Some(rule),
        },
    ];
    let mut c = resolve(s);
    c.state.trigger_counters = vec![counter(false), counter(false), counter(true)];
    let m = market(1.0, 0.0, 0.0, 0.0);
    let mut cfg = w8_config();
    cfg.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
    cfg.afv.enable_extended_clauses = true;
    for swap in [false, true] {
        if swap {
            c.state.trigger_counters.swap(0, 2);
        }
        // The opening 1000 call is nonbinding. The 90 put protects against
        // tomorrow's 80 call when only the call counter is active.
        let expected = if swap { 90.0 } else { 130.0 };
        let p = price_afv_pde(&c, &m, &cfg.afv, &diagnostics()).unwrap();
        assert!((p.total_price - expected).abs() < 1e-8, "{}", p.total_price);
        let p = price_afv_pde_with_ift_greeks(&c, &m, &cfg.afv, &diagnostics()).unwrap();
        assert!((p.pde_result.total_price - expected).abs() < 1e-8);
    }
    let mut unprotected = c.spec.spec.clone();
    unprotected.holder_puts.remove(0);
    let mut unprotected = resolve(unprotected);
    unprotected.state.trigger_counters = c.state.trigger_counters.clone();
    let p = price_afv_pde_with_ift_greeks(&unprotected, &m, &cfg.afv, &diagnostics()).unwrap();
    assert!((p.pde_result.total_price - 80.).abs() < 1e-8);
    // Two equal call rules retain independent masks in the exact delivery grid.
    let mut s = spec(2);
    s.issuer_calls = vec![call(90.0, 2, Some(rule)), call(80.0, 1, Some(rule))];
    let mut c = resolve(s);
    c.state.trigger_counters = vec![counter(false), counter(true)];
    cfg.afv.spot_nodes = 15;
    for swap in [false, true] {
        if swap {
            c.state.trigger_counters.swap(0, 1);
        }
        let j = price_jump_diffusion_afv_pide_with_tangents(
            &c,
            &m,
            CcbJumpModel::Merton {
                lambda: 0.0,
                mu_j: 0.0,
                sigma_j: 0.0,
            },
            &cfg,
            &JumpTangentRequest {
                parameters: &[JumpRiskParameter::ParallelRate],
                include_spatial_greeks: false,
                theta_days: None,
            },
        )
        .unwrap();
        assert!((j.valuation.valuation.model_price - if swap { 90.0 } else { 80.0 }).abs() < 1e-8);
        let p = price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &m,
            None,
            &cfg,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
        )
        .unwrap();
        assert!(
            (p.model_price - if swap { 90.0 } else { 80.0 }).abs() < 1e-8,
            "{}",
            p.model_price
        );
    }
}
#[test]
fn w8_f10_legacy_ad_rejects_unrepresented_events_and_rights() {
    let m = market(100.0, 0.2, 0.03, 0.0);
    assert!(lattice_ad_cb_greeks(&resolve(spec(30)), &m, 24, 1e-4).is_ok());
    for kind in 0..6 {
        let mut s = spec(30);
        match kind {
            0 => s.default_terms.default_date = Some(valuation().add_days(2)),
            1 => s.conversion.mandatory_conversion_date = Some(valuation().add_days(2)),
            2 => s.corporate_actions.push(CorporateAction::BonusOrSplit {
                source_id: "split".into(),
                effective_date: valuation().add_days(2),
                factor: 2.0,
            }),
            _ => {
                s.issuer_calls.push(IssuerCallWindow {
                    start_date: valuation().add_days(1),
                    end_date: valuation().add_days(2),
                    price: 100.0,
                    notice_days: if kind == 3 { 1 } else { 0 },
                    hard_protection_until: None,
                    trigger: if kind == 4 {
                        Some(TriggerRule {
                            required_days: 1,
                            window_days: 2,
                            ..Default::default()
                        })
                    } else {
                        None
                    },
                    clean_price: false,
                    call_waivers: vec![],
                });
                if kind == 5 {
                    s.issuer_calls.push(IssuerCallWindow {
                        start_date: valuation().add_days(5),
                        end_date: valuation().add_days(5),
                        price: 105.0,
                        ..s.issuer_calls[0].clone()
                    });
                }
            }
        }
        assert!(
            matches!(
                lattice_ad_cb_greeks(&resolve(s), &m, 24, 1e-4),
                Err(CbPricingError::UnsupportedClause(_))
            ),
            "kind={kind}"
        );
    }
    let mut dividends = m.clone();
    dividends.dividends.push(DiscreteDividend {
        date: valuation().add_days(2),
        amount: 10.0,
    });
    assert!(matches!(
        lattice_ad_cb_greeks(&resolve(spec(30)), &dividends, 24, 1e-4),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}
#[test]
fn w8_f12_partial_redemption_and_due_coupon_are_common_not_alternative_principal() {
    let mut s = spec(2);
    let d = valuation().add_days(1);
    w8_coupon(&mut s, d);
    s.conversion.mandatory_conversion_date = Some(d);
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            source_id: "half".into(),
            effective_date: d,
            fraction: 0.5,
        });
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let cfg = w8_config();
    let p = price_jump_diffusion_afv_pide(
        &c,
        &m,
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
        &cfg,
    )
    .unwrap();
    assert!(
        (p.valuation.model_price - 151.0).abs() < 1e-8,
        "{}",
        p.valuation.model_price
    );
    assert!((p.valuation.bond_floor - 51.0).abs() < 1e-8);
}

#[test]
fn w8_k2_market_pillars_and_jump_lanes_cross_notice_and_delivery_in_one_map() {
    let mut s = spec(30);
    s.conversion.window_start = valuation();
    s.conversion_settlement.settlement_lag_days = 2;
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(1),
        end_date: valuation().add_days(1),
        price: 90.0,
        notice_days: 3,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(s);
    let mut m = market(90.0, 0.27, 0.031, 0.018);
    w7_credit(&mut m, 0.11, 0.4);
    m.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        valuation(),
        vec![0.01, 8.0],
        vec![0.11, 0.08],
    ));
    let cfg = w8_config();
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.3),
        ..w7_policy(false)
    };
    let parameters = [
        JumpRiskParameter::FlatVolatility,
        JumpRiskParameter::ParallelRate,
        JumpRiskParameter::ParallelHazard,
        JumpRiskParameter::DiscountPillar(0),
        JumpRiskParameter::HazardPillar(0),
        JumpRiskParameter::HazardPillar(1),
        JumpRiskParameter::ParallelBorrow,
        JumpRiskParameter::Recovery,
        JumpRiskParameter::JumpIntensity,
        JumpRiskParameter::MertonMean,
        JumpRiskParameter::MertonStdDev,
    ];
    let directions: Vec<_> = parameters
        .iter()
        .copied()
        .map(DeliveryRiskParameter::Market)
        .chain([DeliveryRiskParameter::PendingRecovery])
        .collect();
    let law = CcbJumpModel::Merton {
        lambda: 0.4,
        mu_j: -0.1,
        sigma_j: 0.2,
    };
    let clauses = DeliveryClauseConfig::default();
    let ad = price_cb_with_conversion_delivery_policy_and_tangents(
        &c,
        &m,
        Some(law),
        &cfg,
        &policy,
        &clauses,
        &DeliveryTangentRequest {
            parameters: &directions,
            include_spatial_greeks: true,
        },
    )
    .unwrap();
    assert!(ad.primal_rollbacks > 1 && ad.transport_steps > 1);
    for lane in 0..directions.len() {
        let eps = 1e-5;
        let price = |shift: f64| {
            let mut m = m.clone();
            let mut p = policy;
            let mut lambda = 0.4;
            let mut mu_j = -0.1;
            let mut sigma_j = 0.2;
            match directions[lane] {
                DeliveryRiskParameter::PendingRecovery => {
                    p.default_settlement =
                        PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.3 + shift)
                }
                DeliveryRiskParameter::Market(parameter) => match parameter {
                    JumpRiskParameter::FlatVolatility => {
                        m.equity_surface.as_mut().unwrap().flat_volatility += shift
                    }
                    JumpRiskParameter::ParallelRate => {
                        for (&t, d) in m
                            .discount_curve
                            .times
                            .iter()
                            .zip(&mut m.discount_curve.discounts)
                        {
                            *d *= (-shift * t).exp();
                        }
                    }
                    JumpRiskParameter::DiscountPillar(i) => {
                        m.discount_curve.discounts[i] *= (-shift * m.discount_curve.times[i]).exp()
                    }
                    JumpRiskParameter::ParallelHazard => {
                        for h in &mut m.credit_curve.as_mut().unwrap().hazard_rates {
                            *h += shift;
                        }
                    }
                    JumpRiskParameter::HazardPillar(i) => {
                        m.credit_curve.as_mut().unwrap().hazard_rates[i] += shift
                    }
                    JumpRiskParameter::ParallelBorrow => {
                        m.borrow_curve.as_mut().unwrap().values[0] += shift
                    }
                    JumpRiskParameter::Recovery => *m.credit_recovery.as_mut().unwrap() += shift,
                    JumpRiskParameter::JumpIntensity => lambda += shift,
                    JumpRiskParameter::MertonMean => mu_j += shift,
                    JumpRiskParameter::MertonStdDev => sigma_j += shift,
                    _ => unreachable!(),
                },
            }
            price_cb_with_conversion_delivery_policy_and_clauses(
                &c,
                &m,
                Some(CcbJumpModel::Merton {
                    lambda,
                    mu_j,
                    sigma_j,
                }),
                &cfg,
                &p,
                &clauses,
            )
            .unwrap()
        };
        let up = price(eps);
        let down = price(-eps);
        let fd = (up.model_price - down.model_price) / (2.0 * eps);
        let cash = (up.bond_floor - down.bond_floor) / (2.0 * eps);
        assert!(
            (ad.price_tangents[lane] - fd).abs() < 2e-4 * (1.0 + fd.abs()),
            "lane={lane} AD={} FD={fd}",
            ad.price_tangents[lane]
        );
        assert!(
            (ad.cash_component_tangents[lane] - cash).abs() < 2e-4 * (1.0 + cash.abs()),
            "cash lane={lane} AD={} FD={cash}",
            ad.cash_component_tangents[lane]
        );
    }
    assert!(matches!(
        price_cb_with_conversion_delivery_policy_and_tangents(
            &c,
            &m,
            Some(law),
            &cfg,
            &policy,
            &clauses,
            &DeliveryTangentRequest {
                parameters: &[DeliveryRiskParameter::Market(JumpRiskParameter::Recovery); 33],
                include_spatial_greeks: false
            }
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
#[test]
fn w8_k2_pending_and_new_election_deltas_differ_by_the_recovery_basis() {
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.conversion.mandatory_conversion_date = Some(valuation());
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let mut m = market(200.0, 0.2, 0.03, 0.02);
    w7_credit(&mut m, 0.7, 0.4);
    let cfg = w8_config();
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.35),
        ..w7_policy(false)
    };
    let elected = resolve_conversion_delivery(&c, valuation(), 1.0, m.spot, &policy).unwrap();
    let new = price_cb_with_conversion_delivery_policy_and_tangents(
        &c,
        &m,
        None,
        &cfg,
        &policy,
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &[],
            include_spatial_greeks: true,
        },
    )
    .unwrap();
    let pv = |shift| {
        let mut m = m.clone();
        m.spot += shift;
        m.equity_surface.as_mut().unwrap().spot = m.spot;
        price_resolved_conversion_delivery(&c, &m, &elected, None, &cfg, &policy, &[])
            .unwrap()
            .0
    };
    let pending_delta = (pv(1e-3) - pv(-1e-3)) / 2e-3;
    let t = 2.0 / 365.0_f64;
    let g = 0.35 * 0.7 * (-(-0.73 * t).exp_m1()) / 0.73;
    assert!((new.spatial_delta - pending_delta - g).abs() < 1e-8);
    assert!((pending_delta - (-0.02 * t).exp()).abs() < 1e-8);
}

#[test]
fn w8_k2_notice_clocks_tail_authority_and_reset_rights_are_explicit() {
    let mut s = spec(30);
    let announcement = valuation().add_days(2);
    w8_coupon(&mut s, announcement);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: announcement,
        end_date: announcement,
        price: 100.0,
        notice_days: 2,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, -0.2);
    let cfg = w8_config();
    for (clock, days) in [
        (NoticeClock::ExchangeSessions, 6.0),
        (
            NoticeClock::CalendarDays {
                adjustment: ql_time::BusinessDayConvention::Following,
            },
            5.0,
        ),
    ] {
        let clauses = DeliveryClauseConfig {
            notice_clock: clock,
            conversion_during_notice: false,
            ..Default::default()
        };
        let p = price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &m,
            None,
            &cfg,
            &w7_policy(false),
            &clauses,
        )
        .unwrap();
        assert!(
            (p.model_price - 1.0 - 200.0 * (0.2 * days / 365.0_f64).exp()).abs() < 1e-8,
            "{}",
            p.model_price
        );
        assert!((p.bond_floor - 1.0).abs() < 1e-8);
    }
    let mut s = spec(2);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation(),
        end_date: valuation(),
        price: 100.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(s);
    let id = c
        .events_on(valuation())
        .iter()
        .find(|e| matches!(e.kind, EventKind::IssuerCall { .. }))
        .unwrap()
        .source_id
        .clone();
    let mut clauses = DeliveryClauseConfig {
        conversion_during_notice: false,
        resolved_deadlines: vec![(id, valuation().add_days(5))],
        ..Default::default()
    };
    let m = market(200.0, 0.0, 0.0, 0.2);
    assert!(matches!(
        price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &m,
            None,
            &cfg,
            &w7_policy(false),
            &clauses
        ),
        Err(CbPricingError::InvalidRequest(_))
    ));
    clauses.allow_post_maturity_deadlines = true;
    let p = price_cb_with_conversion_delivery_policy_and_clauses(
        &c,
        &m,
        None,
        &cfg,
        &w7_policy(false),
        &clauses,
    )
    .unwrap();
    assert!((p.model_price - 200.0 * (-0.2 * 5.0 / 365.0_f64).exp()).abs() < 1e-8);
    let mut s = spec(30);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation(),
        end_date: valuation(),
        price: 100.0,
        notice_days: 5,
        hard_protection_until: None,
        trigger: None,
        clean_price: false,
        call_waivers: vec![],
    });
    s.resets.push(ResetRule {
        effective_date: valuation().add_days(1),
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: Some(TriggerRule {
            required_days: 1,
            window_days: 2,
            threshold: 1.0,
            ..Default::default()
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "notice-reset".into(),
    });
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let mut cfg = cfg;
    cfg.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
    for reset in [false, true] {
        let clauses = DeliveryClauseConfig {
            conversion_during_notice: false,
            resets_during_notice: reset,
            ..Default::default()
        };
        let p = price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &m,
            None,
            &cfg,
            &w7_policy(false),
            &clauses,
        )
        .unwrap();
        assert!(
            (p.model_price - if reset { 400.0 } else { 200.0 }).abs() < 1e-8,
            "reset={reset}: {}",
            p.model_price
        );
    }
}

#[test]
fn w9_f01_passive_terminal_and_interior_order_has_one_post_action_election() {
    let m = market(200.0, 0.0, 0.0, 0.0);
    let cfg = w8_config();
    for mandatory in [false, true] {
        for terminal in [false, true] {
            let mut s = spec(2);
            let date = if terminal {
                s.maturity_date
            } else {
                valuation().add_days(1)
            };
            s.conversion.window_start = date;
            s.conversion.window_end = date;
            if mandatory {
                s.conversion.mandatory_conversion_date = Some(date);
            }
            s.corporate_actions.push(CorporateAction::BonusOrSplit {
                source_id: "split".into(),
                effective_date: date,
                factor: 2.0,
            });
            let c = resolve(s);
            let mut m = m.clone();
            m.dividends.push(DiscreteDividend { date, amount: 10.0 });
            let a = price_afv_pde_with_ift_greeks(&c, &m, &cfg.afv, &diagnostics()).unwrap();
            assert!(
                (a.pde_result.total_price - 190.0).abs() < 1e-8,
                "{mandatory} {terminal}: {a:?}"
            );
            let d = price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &w7_policy(false))
                .unwrap();
            assert!((d.model_price - 190.0).abs() < 1e-8, "{}", d.model_price);
        }
    }
    for rename in [false, true] {
        let mut s = spec(2);
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        s.corporate_actions = vec![
            CorporateAction::BonusOrSplit {
                source_id: if rename { "z-split" } else { "a-split" }.into(),
                effective_date: s.maturity_date,
                factor: 2.0,
            },
            CorporateAction::RightsIssue {
                source_id: if rename { "a-rights" } else { "z-rights" }.into(),
                effective_date: s.maturity_date,
                rights_ratio: 1.0,
                subscription_price: 10.0,
            },
        ];
        let d = price_cb_with_conversion_delivery_policy(
            &resolve(s),
            &m,
            None,
            &cfg,
            &w7_policy(false),
        )
        .unwrap();
        assert!((d.model_price - 175.0).abs() < 1e-8, "{}", d.model_price);
    }
}

#[test]
fn w9_f02_f07_common_cash_and_subpar_redemption_across_lattices() {
    for mandatory in [false, true] {
        let mut s = spec(2);
        let date = s.maturity_date;
        w8_coupon(&mut s, date);
        if mandatory {
            s.conversion.mandatory_conversion_date = Some(date);
        }
        let c = resolve(s);
        let m = market(200.0, 0.0, 0.0, 0.0);
        let tf = price_tf_lattice(
            &c,
            &m,
            &TfLatticeConfig {
                steps_per_year: 24,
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
        assert!((tf.total_price - 201.0).abs() < 1e-7, "{tf:?}");
        assert!((tf.bond_floor - 1.0).abs() < 1e-7);
        assert!((willow.total_price - 201.0).abs() < 1e-7, "{willow:?}");
        assert!((willow.bond_floor - 1.0).abs() < 1e-7);
        if !mandatory {
            let ad = lattice_ad_cb_greeks(&c, &m, 24, 1e-8).unwrap();
            assert!((ad.total_price - 201.0).abs() < 1e-6, "{ad:?}");
            assert!((ad.bond_floor - 1.0).abs() < 1e-6);
        }
    }
    for face in [100.0, 250.0] {
        for redemption in [80.0, 120.0] {
            let mut s = spec(2);
            s.face_per_unit = face;
            s.conversion.initial_ratio = face / 100.0;
            s.maturity_redemption_pct = redemption;
            s.conversion.suspension_windows.push(ConversionSuspension {
                start_date: valuation(),
                end_date: s.maturity_date,
            });
            let r =
                lattice_ad_cb_greeks(&resolve(s), &market(1.0, 0.0, 0.0, 0.0), 24, 1e-8).unwrap();
            assert!((r.total_price - redemption).abs() < 1e-7, "{r:?}");
        }
    }
}
fn w9_call(date: Date, trigger: Option<TriggerRule>) -> IssuerCallWindow {
    IssuerCallWindow {
        start_date: date,
        end_date: date,
        price: 70.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger,
        clean_price: false,
        call_waivers: vec![],
    }
}
#[test]
fn w9_f03_f04_f06_deadline_elections_observation_strike_and_typed_owner() {
    let cfg = w8_config();
    let policy = w7_policy(false);
    let date = valuation().add_days(1);
    for lag in [0, 2] {
        for explicit in [false, true] {
            let mut s = spec(2);
            s.conversion_settlement.settlement_lag_days = lag;
            s.issuer_calls.push(w9_call(date, None));
            let c = resolve(s);
            let mut clauses = DeliveryClauseConfig::default();
            if explicit {
                clauses.resolved_deadlines.push((
                    c.event_book
                        .events
                        .iter()
                        .find(|e| matches!(e.kind, EventKind::IssuerCall { .. }))
                        .unwrap()
                        .source_id
                        .clone(),
                    date,
                ));
            }
            let p = price_cb_with_conversion_delivery_policy_and_clauses(
                &c,
                &market(200.0, 0.0, 0.0, 0.0),
                None,
                &cfg,
                &policy,
                &clauses,
            )
            .unwrap();
            assert!((p.model_price - 200.0).abs() < 1e-8, "{}", p.model_price);
            clauses.conversion_at_call_deadline = false;
            let p = price_cb_with_conversion_delivery_policy_and_clauses(
                &c,
                &market(200.0, 0.0, 0.0, 0.0),
                None,
                &cfg,
                &policy,
                &clauses,
            )
            .unwrap();
            assert!((p.model_price - 70.0).abs() < 1e-8);
        }
    }
    let rule = TriggerRule {
        required_days: 1,
        window_days: 1,
        threshold: 1.0,
        direction: TriggerDirection::AtLeast,
        missing_policy: MissingObservationPolicy::CountAsNonQualifying,
    };
    for split in [false, true] {
        let mut s = spec(2);
        s.conversion.suspension_windows.push(ConversionSuspension {
            start_date: valuation(),
            end_date: s.maturity_date,
        });
        s.issuer_calls.push(w9_call(date, Some(rule)));
        if split {
            s.corporate_actions.push(CorporateAction::BonusOrSplit {
                source_id: "split".into(),
                effective_date: date,
                factor: 2.0,
            });
        } else {
            s.resets.push(ResetRule {
                source_id: "reset".into(),
                effective_date: date,
                reset_price: 50.0,
                lower_bound: 50.0,
                upper_bound: None,
                trigger: None,
                floor_ratio: None,
                statutory_floor: None,
            });
        }
        let mut exact = cfg;
        exact.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
        let p = price_cb_with_conversion_delivery_policy_and_clauses(
            &resolve(s),
            &market(if split { 150.0 } else { 80.0 }, 0.0, 0.0, 0.0),
            None,
            &exact,
            &policy,
            &DeliveryClauseConfig {
                conversion_at_call_deadline: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((p.model_price - 70.0).abs() < 1e-8, "{}", p.model_price);
    }
    for id in ["normal-reset", "issuer-call-0-", "holder-put-0-"] {
        let mut s = spec(2);
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        s.issuer_calls.push(w9_call(s.maturity_date, Some(rule)));
        s.resets.push(ResetRule {
            source_id: id.into(),
            effective_date: date,
            reset_price: 50.0,
            lower_bound: 50.0,
            upper_bound: None,
            trigger: Some(TriggerRule {
                direction: TriggerDirection::AtMost,
                ..rule
            }),
            floor_ratio: None,
            statutory_floor: None,
        });
        let mut exact = cfg;
        exact.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
        let p = price_cb_with_conversion_delivery_policy_and_clauses(
            &resolve(s),
            &market(80.0, 0.0, 0.0, 0.0),
            None,
            &exact,
            &policy,
            &DeliveryClauseConfig::default(),
        )
        .unwrap();
        assert!(
            (p.model_price - 160.0).abs() < 1e-8,
            "{id}: {}",
            p.model_price
        );
    }
    // Conditional downward reset must not test its own lower proposed strike.
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.resets.push(ResetRule {
        source_id: "not-self-triggered".into(),
        effective_date: date,
        reset_price: 50.0,
        lower_bound: 50.0,
        upper_bound: None,
        trigger: Some(rule),
        floor_ratio: None,
        statutory_floor: None,
    });
    let mut exact = cfg;
    exact.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
    let p = price_cb_with_conversion_delivery_policy(
        &resolve(s),
        &market(80.0, 0.0, 0.0, 0.0),
        None,
        &exact,
        &policy,
    )
    .unwrap();
    assert!((p.model_price - 80.0).abs() < 1e-8);
}
#[test]
fn w9_f05_f09_f10_theta_units_and_claim_aware_market_validation() {
    let mut s = spec(2);
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.1);
    let policy = w7_policy(false);
    let mut cfg = w8_config();
    cfg.risk.include_greeks = true;
    cfg.risk.theta_days = 2.0;
    assert!(price_cb_with_conversion_delivery_policy(&c, &m, None, &cfg, &policy).is_err());
    assert!(
        price_cb_with_conversion_delivery_policy_and_clauses(
            &c,
            &m,
            None,
            &cfg,
            &policy,
            &DeliveryClauseConfig::default()
        )
        .is_err()
    );
    assert!(
        price_cb_with_conversion_delivery_policy_and_tangents(
            &c,
            &m,
            None,
            &cfg,
            &policy,
            &DeliveryClauseConfig::default(),
            &DeliveryTangentRequest {
                parameters: &[],
                include_spatial_greeks: false
            }
        )
        .is_err()
    );
    cfg.risk.include_greeks = false;
    assert!(
        price_cb_with_conversion_delivery_policy_and_tangents(
            &c,
            &m,
            None,
            &cfg,
            &policy,
            &DeliveryClauseConfig::default(),
            &DeliveryTangentRequest {
                parameters: &[],
                include_spatial_greeks: false
            }
        )
        .is_ok()
    );
    let mut s = spec(30);
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let mut m = market(100.0, 0.3, 0.03, 0.02);
    w7_credit(&mut m, 0.1, 0.4);
    let directions = [
        DeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility),
        DeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate),
        DeliveryRiskParameter::Market(JumpRiskParameter::ParallelHazard),
    ];
    let p = price_cb_with_conversion_delivery_policy_and_tangents(
        &c,
        &m,
        None,
        &cfg,
        &policy,
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &directions,
            include_spatial_greeks: false,
        },
    )
    .unwrap();
    assert_eq!(
        [
            p.valuation.greeks.vega,
            p.valuation.greeks.rho,
            p.valuation.greeks.cs01
        ],
        p.price_tangents.as_slice()
    );
    let one = price_cb_with_conversion_delivery_policy_and_tangents(
        &c,
        &m,
        None,
        &cfg,
        &policy,
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &directions[..1],
            include_spatial_greeks: false,
        },
    )
    .unwrap();
    assert_eq!(one.valuation.greeks, p.valuation.greeks);
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.conversion_settlement.settlement_lag_days = 2;
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let claim = resolve_conversion_delivery(&c, valuation(), 1.0, m.spot, &policy).unwrap();
    for kind in 0..3 {
        let mut bad = m.clone();
        match kind {
            0 => bad.currency = Currency::Usd,
            1 => bad.venue = Venue::Szse,
            _ => bad.discount_curve.reference_date = valuation().add_days(-1),
        };
        assert!(
            price_resolved_conversion_delivery(&c, &bad, &claim, None, &cfg, &policy, &[]).is_err()
        );
        assert!(
            price_conversion_delivery_slices(&c, &bad, None, &cfg, &policy, &[valuation()], &[])
                .is_err()
        );
    }
    let mut rolled = m;
    rolled.valuation_date = valuation().add_days(1);
    rolled.discount_curve.reference_date = rolled.valuation_date;
    rolled.equity_surface.as_mut().unwrap().valuation_date = rolled.valuation_date;
    let p =
        price_resolved_conversion_delivery(&c, &rolled, &claim, None, &cfg, &policy, &[]).unwrap();
    assert!((p.0 - 200.0).abs() < 1e-8);
}

fn w9_schedule(e: Date, d: Date) -> ResolvedHybridDeliverySchedule {
    ResolvedHybridDeliverySchedule {
        route: StockConnectRoute::Local,
        dates: vec![ResolvedDeliveryDates {
            election_date: e,
            share_delivery_date: d,
            first_sellable_date: d.add_days(1),
            cash_settlement_date: d.add_days(2),
        }],
    }
}
#[test]
fn w9_k2_cross_currency_affine_quanto_identities_and_tangents() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let mut m = market(200.0, 0.22, 0.04, 0.015);
    w7_credit(&mut m, 0.12, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.025_f64).exp()]);
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 9,
        secondary_nodes: 9,
        time_steps: 8,
        axis_volatility_caps: [0.3, 0.2],
        ..Default::default()
    };
    let policy = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let parameters = [
        HybridDeliveryRiskParameter::FxSpot,
        HybridDeliveryRiskParameter::PrimaryVolatility,
        HybridDeliveryRiskParameter::FxVolatility,
        HybridDeliveryRiskParameter::EquityFxCorrelation,
        HybridDeliveryRiskParameter::ParallelHazard,
        HybridDeliveryRiskParameter::LiquidityOas,
        HybridDeliveryRiskParameter::PrimaryDeliveryBorrow,
    ];
    for rule in [
        DeliveryFxSettlement::DeliveryDateFx,
        DeliveryFxSettlement::ElectionSpotLocked,
        DeliveryFxSettlement::ContractualFixed {
            domestic_per_foreign: 1.3,
        },
    ] {
        let cfg = CrossCurrencyDeliveryConfig {
            foreign_discount_curve: &foreign,
            fx_spot_dom_per_for: 1.2,
            fx_volatility: 0.13,
            equity_fx_correlation: -0.2,
            conversion_fx_dom_per_for: 1.0,
            fx_settlement: rule,
            schedule: &schedule,
            spreads: DeliverySpreads {
                liquidity_oas: 0.01,
                pending_borrow_shift: 0.03,
                include_pending_share_oas: true,
            },
            numerics: &numerics,
        };
        let p = price_cross_currency_ccb_with_delivery_and_tangents(
            &c,
            &m,
            &cfg,
            &policy,
            &clauses,
            &HybridDeliveryTangentRequest {
                parameters: &parameters,
            },
        )
        .unwrap();
        let t = 2.0 / 365.0_f64;
        let lag = 4.0 / 365.0_f64;
        let quanto = -0.2 * 0.22 * 0.13;
        let extra = match rule {
            DeliveryFxSettlement::DeliveryDateFx => 0.0,
            DeliveryFxSettlement::ElectionSpotLocked => (0.04 - 0.025 + quanto) * lag,
            DeliveryFxSettlement::ContractualFixed { .. } => (0.04 - 0.025 + quanto) * (t + lag),
        };
        let fx = if matches!(rule, DeliveryFxSettlement::ContractualFixed { .. }) {
            1.3
        } else {
            1.2
        };
        let oracle = 200.0 * fx * (-(0.015 + 0.01) * (t + lag) - 0.03 * lag - extra).exp();
        assert!(
            (p.valuation.model_price - oracle).abs() < 1e-7,
            "{:?}: {} vs {oracle}",
            rule,
            p.valuation.model_price
        );
        assert!(
            (p.price_tangents[0]
                - if matches!(rule, DeliveryFxSettlement::ContractualFixed { .. }) {
                    0.0
                } else {
                    oracle / 1.2
                })
            .abs()
                < 1e-7
        );
        assert!(
            p.price_tangents[4].abs() < 1e-7,
            "hazard should cancel: {:?}",
            p.price_tangents
        );
        assert!((p.price_tangents[5] + oracle * (t + lag)).abs() < 1e-7);
        assert!((p.price_tangents[6] + oracle * lag).abs() < 1e-7);
        let duration = match rule {
            DeliveryFxSettlement::DeliveryDateFx => 0.0,
            DeliveryFxSettlement::ElectionSpotLocked => lag,
            _ => t + lag,
        };
        assert!((p.price_tangents[3] + oracle * 0.22 * 0.13 * duration).abs() < 1e-7);
    }
}
#[test]
fn w9_k2_ah_choice_is_at_election_full_psd_and_resource_guards() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let curve = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.1],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 9,
        secondary_nodes: 31,
        primary_log_half_width: 1.0,
        secondary_log_half_width: 1.0,
        time_steps: 8,
        ..Default::default()
    };
    let policy = w7_policy(false);
    let mut cfg = AhDeliveryConfig {
        h_spot_hkd: 400.0,
        h_volatility: 0.0,
        h_carry_curve: &carry,
        hkd_discount_curve: &curve,
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.0,
        correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::BestOfAOrH,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &numerics,
    };
    let request = HybridDeliveryTangentRequest {
        parameters: &[
            HybridDeliveryRiskParameter::HSpot,
            HybridDeliveryRiskParameter::FxSpot,
        ],
    };
    let p = price_ah_dual_listed_cb_with_delivery_and_tangents(
        &c,
        &m,
        &cfg,
        &DeliveryClauseConfig::default(),
        &request,
    )
    .unwrap();
    let expected = 400.0 * (-0.1 * 6.0 / 365.0_f64).exp();
    assert!(
        (p.valuation.model_price - expected).abs() < 1e-7,
        "{} {expected}",
        p.valuation.model_price
    );
    assert!((p.price_tangents[0] - expected / 400.0).abs() < 1e-7);
    cfg.choice = AhDualConversionChoice::AOnly;
    let p = price_ah_dual_listed_cb_with_delivery_and_tangents(
        &c,
        &m,
        &cfg,
        &DeliveryClauseConfig::default(),
        &request,
    )
    .unwrap();
    assert!((p.valuation.model_price - 200.0).abs() < 1e-7);
    assert!(p.price_tangents.iter().all(|x| x.abs() < 1e-7));
    cfg.correlations = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]];
    assert!(
        price_ah_dual_listed_cb_with_delivery_and_tangents(
            &c,
            &m,
            &cfg,
            &DeliveryClauseConfig::default(),
            &request
        )
        .is_err()
    );
    let tiny = HybridDeliveryPideConfig {
        max_working_cells: 100,
        ..numerics
    };
    cfg.numerics = &tiny;
    assert!(matches!(
        price_ah_dual_listed_cb_with_delivery_and_tangents(
            &c,
            &m,
            &cfg,
            &DeliveryClauseConfig::default(),
            &request
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w9_k2_nonlinear_terminal_product_and_exact_branchwise_risk() {
    let c = resolve(spec(30));
    let mut m = market(100.0, 0.25, 0.03, 0.02);
    w7_credit(&mut m, 0.08, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.01_f64).exp()]);
    let policy = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let schedule = w9_schedule(
        c.spec.spec.maturity_date,
        c.spec.spec.maturity_date.add_days(4),
    );
    let t = 30.0 / 365.0_f64;
    let lag = 4.0 / 365.0_f64;
    let variance = 0.25_f64.powi(2) + 0.1_f64.powi(2) + 2.0 * 0.2 * 0.25 * 0.1;
    let u = 100.0 * (-0.02 * (t + lag)).exp();
    let debt = 100.0 * (-(0.03 + 0.08) * t).exp();
    let sd = (variance * t).sqrt();
    let d1 = ((u / debt).ln() + 0.5 * sd * sd) / sd;
    let oracle = debt + u * ql_math::norm_cdf(d1) - debt * ql_math::norm_cdf(d1 - sd);
    let mut errors = Vec::new();
    for nodes in [21, 61] {
        let numerics = HybridDeliveryPideConfig {
            primary_nodes: nodes,
            secondary_nodes: nodes,
            primary_log_half_width: 0.8,
            secondary_log_half_width: 0.5,
            time_steps: 16,
            axis_volatility_caps: [0.3, 0.15],
            max_transport_work: 500_000_000,
            ..Default::default()
        };
        let cfg = CrossCurrencyDeliveryConfig {
            foreign_discount_curve: &foreign,
            fx_spot_dom_per_for: 1.0,
            fx_volatility: 0.1,
            equity_fx_correlation: 0.2,
            conversion_fx_dom_per_for: 1.0,
            fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
            schedule: &schedule,
            spreads: DeliverySpreads::default(),
            numerics: &numerics,
        };
        let p = price_cross_currency_ccb_with_delivery_and_tangents(
            &c,
            &m,
            &cfg,
            &policy,
            &clauses,
            &HybridDeliveryTangentRequest {
                parameters: &[
                    HybridDeliveryRiskParameter::PrimaryVolatility,
                    HybridDeliveryRiskParameter::PrimarySpot,
                    HybridDeliveryRiskParameter::FxSpot,
                ],
            },
        )
        .unwrap();
        errors.push((p.valuation.model_price - oracle).abs());
        if nodes == 21 {
            let no_risk = price_cross_currency_ccb_with_delivery_and_tangents(
                &c,
                &m,
                &cfg,
                &policy,
                &clauses,
                &HybridDeliveryTangentRequest { parameters: &[] },
            )
            .unwrap();
            assert_eq!(p.valuation.model_price, no_risk.valuation.model_price);
            let epsilon = 1e-5;
            let mut up = m.clone();
            let mut down = m.clone();
            up.spot += epsilon;
            down.spot -= epsilon;
            up.equity_surface.as_mut().unwrap().spot = up.spot;
            down.equity_surface.as_mut().unwrap().spot = down.spot;
            let eval = |m: &ConvertibleMarketSnapshot, cfg: &CrossCurrencyDeliveryConfig<'_>| {
                price_cross_currency_ccb_with_delivery_and_tangents(
                    &c,
                    m,
                    cfg,
                    &policy,
                    &clauses,
                    &HybridDeliveryTangentRequest { parameters: &[] },
                )
                .unwrap()
                .valuation
                .model_price
            };
            assert!(
                ((eval(&up, &cfg) - eval(&down, &cfg)) / (2.0 * epsilon) - p.price_tangents[1])
                    .abs()
                    < 1e-5
            );
            let up = CrossCurrencyDeliveryConfig {
                fx_spot_dom_per_for: 1.0 + epsilon,
                ..cfg
            };
            let down = CrossCurrencyDeliveryConfig {
                fx_spot_dom_per_for: 1.0 - epsilon,
                ..cfg
            };
            assert!(
                ((eval(&m, &up) - eval(&m, &down)) / (2.0 * epsilon) - p.price_tangents[2]).abs()
                    < 1e-4
            );

            for epsilon in [1e-4, 1e-5] {
                let mut up = m.clone();
                let mut down = m.clone();
                up.equity_surface.as_mut().unwrap().flat_volatility += epsilon;
                down.equity_surface.as_mut().unwrap().flat_volatility -= epsilon;
                let eval = |m: &ConvertibleMarketSnapshot| {
                    price_cross_currency_ccb_with_delivery_and_tangents(
                        &c,
                        m,
                        &cfg,
                        &policy,
                        &clauses,
                        &HybridDeliveryTangentRequest { parameters: &[] },
                    )
                    .unwrap()
                    .valuation
                    .model_price
                };
                assert!(
                    ((eval(&up) - eval(&down)) / (2.0 * epsilon) - p.price_tangents[0]).abs()
                        < 1e-4,
                    "{:?}",
                    p.price_tangents
                );
            }
        }
    }
    assert!(errors[1] < errors[0], "{errors:?}");
    assert!(errors[1] < 0.35, "{errors:?}");
}

#[test]
fn w9_k2_ah_exchange_oracle_uses_election_horizon_not_delivery_horizon() {
    let mut s = spec(30);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let mut m = market(100.0, 0.2, 0.03, 0.02);
    w7_credit(&mut m, 0.1, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.01_f64).exp()]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.03],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let a = w9_schedule(
        c.spec.spec.maturity_date,
        c.spec.spec.maturity_date.add_days(4),
    );
    let h = w9_schedule(
        c.spec.spec.maturity_date,
        c.spec.spec.maturity_date.add_days(10),
    );
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let policy = w7_policy(false);
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 61,
        secondary_nodes: 61,
        primary_log_half_width: 0.7,
        secondary_log_half_width: 0.7,
        axis_volatility_caps: [0.3, 0.35],
        time_steps: 16,
        max_transport_work: 1_000_000_000,
        ..Default::default()
    };
    let cfg = AhDeliveryConfig {
        h_spot_hkd: 100.0,
        h_volatility: 0.25,
        h_carry_curve: &carry,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.1,
        correlations: [[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::BestOfAOrH,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &a,
        h_schedule: &h,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads {
            liquidity_oas: 0.01,
            pending_borrow_shift: 0.02,
            include_pending_share_oas: true,
        },
        h_delivery_borrow: 0.04,
        numerics: &numerics,
    };
    let r = price_ah_dual_listed_cb_with_delivery_and_tangents(
        &c,
        &m,
        &cfg,
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest {
            parameters: &[HybridDeliveryRiskParameter::ParallelHazard],
        },
    )
    .unwrap();
    let t = 30.0 / 365.0_f64;
    let u = 100.0 * (-0.03 * (t + 4.0 / 365.0) - 0.02 * 4.0 / 365.0).exp();
    let v = 100.0 * (-0.04 * (t + 10.0 / 365.0) - 0.04 * 10.0 / 365.0).exp();
    let sd = ((0.04 + 0.0825 - 2.0 * 0.017) * t).sqrt();
    let d1 = ((u / v).ln() + 0.5 * sd * sd) / sd;
    let oracle = u * ql_math::norm_cdf(d1) + v * ql_math::norm_cdf(-d1 + sd);
    assert!(
        (r.valuation.model_price - oracle).abs() < 0.4,
        "{} {oracle}",
        r.valuation.model_price
    );
    assert!(r.price_tangents[0].abs() < 0.15, "{:?}", r.price_tangents);
}

#[test]
fn hybrid_delivery_keeps_elected_coupon_cash_in_domestic_units() {
    let mut s = spec(7);
    let date = valuation().add_days(2);
    s.conversion.window_start = date;
    s.conversion.window_end = date;
    s.conversion.accrued_interest = true;
    s.coupons.push(CouponPeriod {
        start_date: s.issue_date,
        end_date: s.maturity_date,
        payment_date: s.maturity_date,
        kind: CouponKind::Fixed { rate: 3.65 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s);
    let m = market(190., 0., 0., 0.);
    let curve = DiscountCurve::new(valuation(), vec![1.], vec![1.]);
    let carry = CurveSnapshot {
        times: vec![1.],
        values: vec![0.],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let schedule = w9_schedule(date, valuation().add_days(6));
    let n = HybridDeliveryPideConfig {
        primary_nodes: 9,
        secondary_nodes: 9,
        time_steps: 8,
        ..Default::default()
    };
    let raw = AhRawAfxNumerics {
        nodes: [5, 5, 5],
        time_steps_per_year: 8,
        ..Default::default()
    };
    let policy = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let request = HybridDeliveryTangentRequest { parameters: &[] };
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.,
        fixed_domestic_cash_per_unit: 5.,
    }];
    let corr = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let fixed = DeliveryFxSettlement::ContractualFixed {
        domestic_per_foreign: 2.,
    };
    let check = |r: &ConvertibleBondReport, total: f64, cash: f64| {
        assert!(
            (r.model_price - total).abs() < 1e-8,
            "price {} vs {total}",
            r.model_price
        );
        assert!(
            (r.bond_floor - cash).abs() < 1e-8,
            "cash {} vs {cash}",
            r.bond_floor
        );
    };
    // Two days after valuation, three after issue. One unit of coupon per day.
    let cross = price_cross_currency_ccb_with_delivery_and_tangents(
        &c,
        &m,
        &CrossCurrencyDeliveryConfig {
            foreign_discount_curve: &curve,
            fx_spot_dom_per_for: 2.,
            fx_volatility: 0.,
            equity_fx_correlation: 0.,
            conversion_fx_dom_per_for: 1.,
            fx_settlement: fixed,
            schedule: &schedule,
            spreads: DeliverySpreads::default(),
            numerics: &n,
        },
        &policy,
        &clauses,
        &request,
    )
    .unwrap();
    check(&cross.valuation, 383., 3.);
    for (choice, total, cash) in [
        (AhDualConversionChoice::AOnly, 193., 3.),
        (AhDualConversionChoice::HOnly, 208., 8.),
        (AhDualConversionChoice::BestOfAOrH, 208., 8.),
    ] {
        let p = price_ah_dual_listed_cb_with_delivery_and_tangents(
            &c,
            &m,
            &AhDeliveryConfig {
                h_spot_hkd: 100.,
                h_volatility: 0.,
                h_carry_curve: &carry,
                hkd_discount_curve: &curve,
                fx_spot_cny_per_hkd: 2.,
                fx_volatility: 0.,
                correlations: corr,
                h_conversion_terms: &terms,
                h_corporate_actions: &[],
                choice,
                h_fx_settlement: fixed,
                a_schedule: &schedule,
                h_schedule: &schedule,
                a_delivery: &policy,
                h_delivery: &policy,
                spreads: DeliverySpreads::default(),
                h_delivery_borrow: 0.,
                numerics: &n,
            },
            &clauses,
            &request,
        )
        .unwrap();
        check(&p.valuation, total, cash);
        let r = price_ah_raw_afx_delivery_with_tangents(
            &c,
            &m,
            &AhRawAfxDeliveryConfig {
                h_spot_hkd: 100.,
                h_volatility: 0.,
                h_carry_curve: &carry,
                hkd_discount_curve: &curve,
                fx_spot_cny_per_hkd: 2.,
                fx_volatility: 0.,
                correlations: corr,
                h_conversion_terms: &terms,
                h_corporate_actions: &[],
                choice,
                h_fx_settlement: fixed,
                a_schedule: &schedule,
                h_schedule: &schedule,
                a_delivery: &policy,
                h_delivery: &policy,
                spreads: DeliverySpreads::default(),
                h_delivery_borrow: 0.,
                numerics: &raw,
            },
            &clauses,
            &request,
        )
        .unwrap();
        check(&r.valuation, total, cash);
    }
}

#[test]
fn w9_k2_secondary_pending_actions_and_zero_primary_face_keep_h_property() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.corporate_actions.push(CorporateAction::Dividend {
        source_id: "extinguish-a".into(),
        ex_date: s.maturity_date,
        amount_per_share: 1500.0,
    });
    let c = resolve(s);
    let m = market(100.0, 0.0, 0.0, 0.0);
    let curve = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    // Deliberately supplied out of forward event order, after bond maturity.
    let actions = [
        CorporateAction::BonusOrSplit {
            source_id: "h-split".into(),
            effective_date: valuation().add_days(5),
            factor: 2.0,
        },
        CorporateAction::Dividend {
            source_id: "h-dividend".into(),
            ex_date: valuation().add_days(5),
            amount_per_share: 10.0,
        },
    ];
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 9,
        secondary_nodes: 9,
        time_steps: 8,
        ..Default::default()
    };
    let policy = w7_policy(false);
    let mut config = AhDeliveryConfig {
        h_spot_hkd: 200.0,
        h_volatility: 0.0,
        h_carry_curve: &carry,
        hkd_discount_curve: &curve,
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.0,
        correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &actions,
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::ContractualFixed {
            domestic_per_foreign: 1.0,
        },
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &numerics,
    };
    let request = HybridDeliveryTangentRequest {
        parameters: &[
            HybridDeliveryRiskParameter::HSpot,
            HybridDeliveryRiskParameter::PrimarySpot,
        ],
    };
    let p = price_ah_dual_listed_cb_with_delivery_and_tangents(
        &c,
        &m,
        &config,
        &DeliveryClauseConfig::default(),
        &request,
    )
    .unwrap();
    assert!(
        (p.valuation.model_price - 190.0).abs() < 1e-7,
        "{}",
        p.valuation.model_price
    );
    assert!((p.price_tangents[0] - 1.0).abs() < 1e-7);
    assert!(p.price_tangents[1].abs() < 1e-7);
    // The impossible A strike must still fail if the holder can elect A.
    config.choice = AhDualConversionChoice::BestOfAOrH;
    assert!(matches!(
        price_ah_dual_listed_cb_with_delivery_and_tangents(
            &c,
            &m,
            &config,
            &DeliveryClauseConfig::default(),
            &request
        ),
        Err(CbPricingError::InvalidSpec(_))
    ));
    config.choice = AhDualConversionChoice::HOnly;
    config.h_fx_settlement = DeliveryFxSettlement::DeliveryDateFx;
    assert!(matches!(
        price_ah_dual_listed_cb_with_delivery_and_tangents(
            &c,
            &m,
            &config,
            &DeliveryClauseConfig::default(),
            &request
        ),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

fn val_or(x: &Result<f64, CbPricingError>) -> f64 {
    *x.as_ref().unwrap()
}
fn w10_repair_engines(label: &str, c: &ResolvedConvertibleBond, m: &ConvertibleMarketSnapshot) {
    let mut cfg = w8_config();
    cfg.afv.future_trigger_mode = FutureTriggerMode::ExactDiscreteState;
    let p = price_cb_with_conversion_delivery_policy(c, m, None, &cfg, &w7_policy(false))
        .map(|r| r.model_price);
    let a = price_afv_pde(c, m, &cfg.afv, &diagnostics()).map(|r| r.total_price);
    let t = price_tf_lattice(
        c,
        m,
        &TfLatticeConfig {
            steps_per_year: 100,
            future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
            ..Default::default()
        },
        &diagnostics(),
    )
    .map(|r| r.total_price);
    let w = price_willow_tree_cb(
        c,
        m,
        &WillowTreeConfig {
            steps_per_year: 100,
            future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
            ..Default::default()
        },
        &diagnostics(),
    )
    .map(|r| r.total_price);
    let l = price_lsmc_cb(
        c,
        m,
        &LsmcConfig {
            num_paths: 256,
            steps_per_year: 365,
            enable_extended_clauses: true,
            ..Default::default()
        },
    )
    .map(|r| r.total_price);
    for estimator in [
        DeliveryPendingEstimator::PideBridge(w8_config()),
        DeliveryPendingEstimator::ConditionalRegression {
            training_paths: 64,
            seed: 3,
            basis_degree: 2,
        },
    ] {
        let r = price_cb_delivery_amc_with_tangents(
            c,
            m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &CbDeliveryAmcConfig {
                lsmc: LsmcConfig {
                    num_paths: 64,
                    steps_per_year: 365,
                    ..Default::default()
                },
                evaluation_paths: 64,
                pending_estimator: estimator,
                ..Default::default()
            },
            &DeliveryAmcTangentRequest {
                parameters: &[],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        assert!(
            (r.dirty_value - val_or(&p)).abs() < 1e-8,
            "{label}: {} vs {:?}",
            r.dirty_value,
            p
        );
    }
    println!("{label}: PIDE={p:?} AFV={a:?} TF={t:?} Willow={w:?} LSMC={l:?}");
    let val = |r: &Result<f64, CbPricingError>| *r.as_ref().unwrap();
    if label.starts_with("dividend_split") {
        assert!((val(&p) - 190.0).abs() < 1e-8);
        assert!((val(&a) - 190.0).abs() < 1e-8);
        assert!((val(&l) - 190.0).abs() < 1e-8);
        assert!((val(&t) - 190.0).abs() < 1e-8);
        assert!((val(&w) - 190.0).abs() < 1e-8);
    }
    if label.starts_with("conditional_reset") {
        assert!((val(&p) - 160.0).abs() < 1e-8);
        assert!(a.is_err());
        assert!((val(&t) - 160.0).abs() < 1e-8);
        assert!((val(&w) - 160.0).abs() < 1e-8);
        assert!((val(&l) - 160.0).abs() < 1e-8);
    }
    if label == "call_outside_window" {
        assert!((val(&p) - 200.0).abs() < 1e-8);
        for r in [&a, &t, &w, &l] {
            assert!((val(r) - 70.0).abs() < 1e-8);
        }
    }
    if label == "positive_lag" {
        assert!(a.is_err() && t.is_err() && w.is_err());
        assert!((val(&p) - 200.0 * (-0.2_f64 * 6.0 / 365.0).exp()).abs() < 1e-8);
        assert!(l.is_err());
    }
}
#[test]
fn w10_f01_f02_f03_f04_f07_event_oracles() {
    let m = market(200.0, 0.0, 0.0, 0.0);
    for terminal in [false, true] {
        let mut s = spec(2);
        let d = if terminal {
            s.maturity_date
        } else {
            valuation().add_days(1)
        };
        s.conversion.window_start = d;
        s.conversion.mandatory_conversion_date = Some(d);
        s.corporate_actions.push(CorporateAction::BonusOrSplit {
            source_id: "split".into(),
            effective_date: d,
            factor: 2.0,
        });
        let mut mm = m.clone();
        mm.dividends.push(DiscreteDividend {
            date: d,
            amount: 10.0,
        });
        w10_repair_engines(
            &format!("dividend_split terminal={terminal}"),
            &resolve(s),
            &mm,
        );
    }
}

#[test]
fn w16_willow_conditional_reset_and_delivery_event_oracles() {
    let m = market(200.0, 0.0, 0.0, 0.0);
    for date in [valuation().add_days(1), valuation().add_days(2)] {
        let mut s = spec(2);
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        s.resets.push(ResetRule {
            source_id: "reset".into(),
            effective_date: date,
            reset_price: 50.0,
            lower_bound: 50.0,
            upper_bound: None,
            trigger: Some(TriggerRule {
                required_days: 1,
                window_days: 1,
                threshold: 1.0,
                direction: TriggerDirection::AtMost,
                missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            }),
            floor_ratio: None,
            statutory_floor: None,
        });
        w10_repair_engines(
            &format!("conditional_reset date={date:?}"),
            &resolve(s),
            &market(80.0, 0.0, 0.0, 0.0),
        );
    }
    let mut s = spec(2);
    s.issuer_calls.push(w9_call(valuation().add_days(1), None));
    w10_repair_engines("call_outside_window", &resolve(s), &m);
    let mut s = spec(2);
    s.conversion_settlement.settlement_lag_days = 2;
    w10_repair_engines("positive_lag", &resolve(s), &market(200.0, 0.0, 0.0, 0.2));
}

fn ah_eval(
    dividend: f64,
    fixed_cash: f64,
    nodes: usize,
    vol: f64,
    rate: f64,
    carry_rate: f64,
) -> HybridDeliveryTangentReport {
    let mut s = spec(365);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let mut m = market(200.0, vol, rate, carry_rate);
    if dividend != 0.0 {
        m.dividends.push(DiscreteDividend {
            date: valuation().add_days(180),
            amount: dividend,
        });
    }
    let curve = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let schedule = w9_schedule(c.spec.spec.maturity_date, c.spec.spec.maturity_date);
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: fixed_cash,
    }];
    let policy = w7_policy(false);
    let n = HybridDeliveryPideConfig {
        primary_nodes: nodes,
        secondary_nodes: nodes,
        time_steps: 8,
        max_transport_work: 2_000_000_000,
        ..Default::default()
    };
    let cfg = AhDeliveryConfig {
        h_spot_hkd: 1.0,
        h_volatility: 0.0,
        h_carry_curve: &carry,
        hkd_discount_curve: &curve,
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.0,
        correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::AOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &n,
    };
    price_ah_dual_listed_cb_with_delivery_and_tangents(
        &c,
        &m,
        &cfg,
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest {
            parameters: &[
                HybridDeliveryRiskParameter::PrimarySpot,
                HybridDeliveryRiskParameter::PrimaryVolatility,
                HybridDeliveryRiskParameter::DomesticParallelRate,
                HybridDeliveryRiskParameter::PrimaryCarry,
            ],
        },
    )
    .unwrap()
}
#[allow(clippy::excessive_precision)]
#[test]
fn w10_f05_active_ah_homogeneity_oracle() {
    for nodes in [9, 21] {
        for vol in [0.0, 0.2] {
            let a = ah_eval(20.0, 0.0, nodes, vol, 0.1, 0.2);
            let b = ah_eval(20.0, 1e-9, nodes, vol, 0.1, 0.2);
            assert!((a.valuation.model_price - b.valuation.model_price).abs() < 1e-10);
            assert!((a.valuation.model_price - 146.543777570392564).abs() < 1e-9);
            println!(
                "AH_dividend nodes={nodes} vol={vol} homogeneous={:.15} nonhomogeneous={:.15} homogeneous_AD={:?} nonhomogeneous_AD={:?}",
                a.valuation.model_price,
                b.valuation.model_price,
                a.price_tangents,
                b.price_tangents
            );
        }
    }
    let a = ah_eval(20.0, 0.0, 9, 0.0, 0.1, 0.2);
    let expected = 200.0 * (-0.2_f64).exp()
        - 20.0 * (-0.1_f64 * 180.0 / 365.0 - 0.2_f64 * 185.0 / 365.0).exp();
    let mut fd = [0.0; 2];
    for (j, (dr, dq)) in [(1e-5, 0.0), (0.0, 1e-5)].into_iter().enumerate() {
        fd[j] = (ah_eval(20.0, 0.0, 9, 0.0, 0.1 + dr, 0.2 + dq)
            .valuation
            .model_price
            - ah_eval(20.0, 0.0, 9, 0.0, 0.1 - dr, 0.2 - dq)
                .valuation
                .model_price)
            / 2e-5;
    }
    assert!((a.valuation.model_price - expected).abs() < 1e-9);
    assert!((a.price_tangents[2] - 8.483362049689557).abs() < 1e-9);
    assert!((a.price_tangents[3] + 155.0271396200822).abs() < 1e-9);
    println!(
        "AH_oracle expected={expected:.15} actual={:.15} AD_rate_carry={:?} FD_rate_carry={fd:?} status={:?}",
        a.valuation.model_price,
        &a.price_tangents[2..],
        a.derivative_status
    );
}

#[test]
fn w10_f06_exact_rate_tangent_with_dividend() {
    let mut s = spec(365);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let mut m = market(200.0, 0.0, 0.1, 0.2);
    m.dividends.push(DiscreteDividend {
        date: valuation().add_days(180),
        amount: 20.0,
    });
    let cfg = LsmcConfig {
        num_paths: 256,
        steps_per_year: 365,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let g = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
    let expected =
        20.0 * (180.0 / 365.0) * (-0.1_f64 * 180.0 / 365.0 - 0.2_f64 * 185.0 / 365.0).exp();
    assert!(
        (g.pathwise_rho - expected).abs() < 1e-9
            && (g.bump_rho - expected).abs() < 1e-6
            && g.validated_within_tolerance,
        "{g:?}"
    );
    println!(
        "LSMC_dividend_rho price={:.15} pathwise={:.15} bump={:.15} oracle={expected:.15} se={:.15} validates={}",
        g.base_price, g.pathwise_rho, g.bump_rho, g.pathwise_rho_se, g.validated_within_tolerance
    );
    for h in [1e-3, 1e-4, 1e-5] {
        let mut a = market(200.0, 0.0, 0.1 + h, 0.2);
        let mut b = market(200.0, 0.0, 0.1 - h, 0.2);
        a.dividends = m.dividends.clone();
        b.dividends = m.dividends.clone();
        let x = price_lsmc_cb(&c, &a, &cfg).unwrap().total_price;
        let y = price_lsmc_cb(&c, &b, &cfg).unwrap().total_price;
        println!("LSMC_rho_ladder h={h:.6} fd={:.15}", (x - y) / (2.0 * h));
    }
}

#[test]
fn w10_f08_smooth_cross_currency_directional_jets() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let mut m = market(200.0, 0.22, 0.04, 0.015);
    w7_credit(&mut m, 0.12, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.025_f64).exp()]);
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 9,
        secondary_nodes: 9,
        time_steps: 8,
        axis_volatility_caps: [0.3, 0.2],
        ..Default::default()
    };
    let policy = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let parameters = [
        HybridDeliveryRiskParameter::FxSpot,
        HybridDeliveryRiskParameter::PrimaryVolatility,
        HybridDeliveryRiskParameter::FxVolatility,
        HybridDeliveryRiskParameter::EquityFxCorrelation,
        HybridDeliveryRiskParameter::ParallelHazard,
        HybridDeliveryRiskParameter::LiquidityOas,
        HybridDeliveryRiskParameter::PrimaryDeliveryBorrow,
    ];
    for rule in [
        DeliveryFxSettlement::DeliveryDateFx,
        DeliveryFxSettlement::ElectionSpotLocked,
        DeliveryFxSettlement::ContractualFixed {
            domestic_per_foreign: 1.3,
        },
    ] {
        let cfg = CrossCurrencyDeliveryConfig {
            foreign_discount_curve: &foreign,
            fx_spot_dom_per_for: 1.2,
            fx_volatility: 0.13,
            equity_fx_correlation: -0.2,
            conversion_fx_dom_per_for: 1.0,
            fx_settlement: rule,
            schedule: &schedule,
            spreads: DeliverySpreads {
                liquidity_oas: 0.01,
                pending_borrow_shift: 0.03,
                include_pending_share_oas: true,
            },
            numerics: &numerics,
        };
        let p = price_cross_currency_ccb_with_delivery_and_tangents(
            &c,
            &m,
            &cfg,
            &policy,
            &clauses,
            &HybridDeliveryTangentRequest {
                parameters: &parameters,
            },
        )
        .unwrap();
        assert!(
            p.derivative_status
                .iter()
                .all(|s| *s == DeliveryDerivativeStatus::SmoothBranch)
        );
        let t = 2.0 / 365.0_f64;
        let lag = 4.0 / 365.0_f64;
        let quanto = -0.2 * 0.22 * 0.13;
        let extra = match rule {
            DeliveryFxSettlement::DeliveryDateFx => 0.0,
            DeliveryFxSettlement::ElectionSpotLocked => (0.04 - 0.025 + quanto) * lag,
            DeliveryFxSettlement::ContractualFixed { .. } => (0.04 - 0.025 + quanto) * (t + lag),
        };
        let fx = if matches!(rule, DeliveryFxSettlement::ContractualFixed { .. }) {
            1.3
        } else {
            1.2
        };
        let oracle = 200.0 * fx * (-(0.015 + 0.01) * (t + lag) - 0.03 * lag - extra).exp();
        println!(
            "K2_cross rule={rule:?} value={:.15} oracle={oracle:.15} tangents={:?} status={:?}",
            p.valuation.model_price, p.price_tangents, p.derivative_status
        );
        assert!(
            (p.valuation.model_price - oracle).abs() < 1e-7,
            "{:?}: {} vs {oracle}",
            rule,
            p.valuation.model_price
        );
        assert!(
            (p.price_tangents[0]
                - if matches!(rule, DeliveryFxSettlement::ContractualFixed { .. }) {
                    0.0
                } else {
                    oracle / 1.2
                })
            .abs()
                < 1e-7
        );
        assert!(
            p.price_tangents[4].abs() < 1e-7,
            "hazard should cancel: {:?}",
            p.price_tangents
        );
        assert!((p.price_tangents[5] + oracle * (t + lag)).abs() < 1e-7);
        assert!((p.price_tangents[6] + oracle * lag).abs() < 1e-7);
        let duration = match rule {
            DeliveryFxSettlement::DeliveryDateFx => 0.0,
            DeliveryFxSettlement::ElectionSpotLocked => lag,
            _ => t + lag,
        };
        assert!((p.price_tangents[3] + oracle * 0.22 * 0.13 * duration).abs() < 1e-7);
    }
}

fn w10_amc_config(regression: bool, paths: usize) -> CbDeliveryAmcConfig {
    CbDeliveryAmcConfig {
        lsmc: LsmcConfig {
            num_paths: paths,
            steps_per_year: 365,
            basis_degree: 2,
            ..Default::default()
        },
        evaluation_paths: paths,
        pending_estimator: if regression {
            DeliveryPendingEstimator::ConditionalRegression {
                training_paths: paths,
                seed: 71,
                basis_degree: 2,
            }
        } else {
            DeliveryPendingEstimator::PideBridge(w8_config())
        },
        max_transport_work: 2_000_000_000,
        ..Default::default()
    }
}
const W10_RISK: [DeliveryAmcRiskParameter; 9] = [
    DeliveryAmcRiskParameter::Spot,
    DeliveryAmcRiskParameter::FlatVolatility,
    DeliveryAmcRiskParameter::ParallelRate,
    DeliveryAmcRiskParameter::ParallelHazard,
    DeliveryAmcRiskParameter::MarketRecovery,
    DeliveryAmcRiskParameter::PendingRecovery,
    DeliveryAmcRiskParameter::Carry,
    DeliveryAmcRiskParameter::PendingBorrow,
    DeliveryAmcRiskParameter::LiquidityOas,
];

#[test]
fn w10_k2_frozen_affine_bases_all_raw_tangents_and_hybrid_reduction() {
    for lag in [1, 2, 5, 20] {
        let mut s = spec(2);
        s.conversion.window_start = valuation();
        s.conversion_settlement.settlement_lag_days = lag;
        let c = resolve(s);
        let mut m = market(200.0, 0.0, 0.04, 0.015);
        w7_credit(&mut m, 0.12, 0.4);
        let mut policy = w7_policy(false);
        policy.default_settlement =
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.35);
        let mut frozen = resolve_conversion_delivery(&c, valuation(), 1.0, 200.0, &policy).unwrap();
        frozen.shares = 1.25;
        frozen.fixed_cash = 17.0;
        frozen.election_value_for_recovery = 267.0;
        let l = (frozen.settlement_date - valuation()) as f64 / 365.0;
        let spreads = DeliverySpreads {
            liquidity_oas: 0.008,
            pending_borrow_shift: 0.04,
            include_pending_share_oas: true,
        };
        let price = |r: f64, h: f64, q: f64, b: f64, z: f64, rp: f64, spot: f64| {
            let k = r + h + z;
            let ann = if k.abs() < 1e-12 {
                l
            } else {
                -(-k * l).exp_m1() / k
            };
            1.25 * spot * (-(q + b + z) * l).exp() + 17.0 * (-k * l).exp() + 267.0 * rp * h * ann
        };
        let expected = price(0.04, 0.12, 0.015, 0.04, 0.008, 0.35, 200.0);
        for regression in [false, true] {
            let cfg = w10_amc_config(regression, 64);
            let hybrid = HwHazardCbModel {
                rate_volatility: 0.0,
                hazard_log_volatility: 0.0,
                ..Default::default()
            };
            for model in [
                DeliveryAmcModel::Gbm,
                DeliveryAmcModel::HullWhiteHazard(&hybrid),
            ] {
                if !regression && matches!(model, DeliveryAmcModel::HullWhiteHazard(_)) {
                    continue;
                }
                for mode in [
                    DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                    DeliveryAmcDerivativeMode::DifferentiatedRegression,
                ] {
                    let r = price_cb_delivery_amc_with_tangents(
                        &c,
                        &m,
                        model,
                        DeliveryAmcClaim::FrozenDelivery(&frozen),
                        &policy,
                        &DeliveryClauseConfig::default(),
                        spreads,
                        &cfg,
                        &DeliveryAmcTangentRequest {
                            parameters: &W10_RISK,
                            mode,
                            validate_with_crn_bumps: true,
                        },
                    )
                    .unwrap();
                    assert!(
                        (r.dirty_value - expected).abs() < 1e-8,
                        "lag={lag} regression={regression}: {} vs {expected}",
                        r.dirty_value
                    );
                    let share = 250.0 * (-(0.015 + 0.04 + 0.008) * l).exp();
                    assert!((r.cash_component - (expected - share)).abs() < 1e-8);
                    for (i, greek) in r.sensitivities.iter().enumerate() {
                        let mut x = [0.04, 0.12, 0.015, 0.04, 0.008, 0.35, 200.0];
                        let coordinate = match i {
                            0 => Some(6),
                            2 => Some(0),
                            3 => Some(1),
                            5 => Some(5),
                            6 => Some(2),
                            7 => Some(3),
                            8 => Some(4),
                            _ => None,
                        };
                        let oracle = if let Some(j) = coordinate {
                            let h = 1e-5;
                            x[j] += h;
                            let a = price(x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
                            x[j] -= 2.0 * h;
                            let b = price(x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
                            (a - b) / (2.0 * h)
                        } else {
                            0.0
                        };
                        if i != 1 {
                            assert!(
                                (greek.value.unwrap() - oracle).abs() < 1e-7 + 1e-6 * oracle.abs(),
                                "{greek:?} vs {oracle}"
                            );
                        }
                        if i != 1 {
                            assert!(
                                (greek.value.unwrap() - greek.crn_validation_value.unwrap()).abs()
                                    < 1e-7 + 1e-6 * oracle.abs(),
                                "{greek:?}"
                            );
                        }
                    }
                    assert_eq!(r.last_delivery_date, frozen.settlement_date);
                }
            }
        }
    }
}

#[test]
fn w10_k2_zero_hazard_weak_derivative_annuity_limit_and_deadline_rights() {
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.conversion_settlement.settlement_lag_days = 5;
    let c = resolve(s);
    let mut policy = w7_policy(false);
    policy.default_settlement = PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4);
    let mut frozen = resolve_conversion_delivery(&c, valuation(), 1.0, 200.0, &policy).unwrap();
    frozen.fixed_cash = 10.0;
    frozen.election_value_for_recovery = 210.0;
    let m = market(200.0, 0.0, 0.0, 0.0);
    let l = (frozen.settlement_date - valuation()) as f64 / 365.0;
    for regression in [false, true] {
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::FrozenDelivery(&frozen),
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w10_amc_config(regression, 64),
            &DeliveryAmcTangentRequest {
                parameters: &[DeliveryAmcRiskParameter::ParallelHazard],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: true,
            },
        )
        .unwrap();
        assert!((r.dirty_value - 210.0).abs() < 1e-9);
        assert!((r.sensitivities[0].value.unwrap() - 74.0 * l).abs() < 1e-9);
        assert_eq!(
            r.sensitivities[0].status,
            DeliveryAmcDerivativeStatus::WeakDefault
        );
    }
    // Nonzero hazard with r+h+z exactly zero exercises the annuity limit,
    // rather than only the trivial zero-intensity corner.
    let mut zero_k = market(200.0, 0.0, -0.12, 0.0);
    w7_credit(&mut zero_k, 0.12, 0.4);
    for regression in [false, true] {
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &zero_k,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::FrozenDelivery(&frozen),
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w10_amc_config(regression, 64),
            &DeliveryAmcTangentRequest {
                parameters: &[
                    DeliveryAmcRiskParameter::ParallelRate,
                    DeliveryAmcRiskParameter::ParallelHazard,
                ],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: true,
            },
        )
        .unwrap();
        assert!((r.dirty_value - (210.0 + 10.08 * l)).abs() < 1e-9);
        assert!((r.sensitivities[0].value.unwrap() - (-10.0 * l - 5.04 * l * l)).abs() < 1e-9);
        assert!((r.sensitivities[1].value.unwrap() - (74.0 * l - 5.04 * l * l)).abs() < 1e-9);
    }
    for right in [false, true] {
        let mut s = spec(2);
        s.issuer_calls.push(w9_call(valuation().add_days(1), None));
        let c = resolve(s);
        let clauses = DeliveryClauseConfig {
            conversion_at_call_deadline: right,
            ..Default::default()
        };
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &clauses,
            DeliverySpreads::default(),
            &w10_amc_config(false, 64),
            &DeliveryAmcTangentRequest {
                parameters: &[],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        assert!((r.dirty_value - if right { 200.0 } else { 70.0 }).abs() < 1e-9);
    }
}

#[test]
fn w10_f02_legacy_lag_ingress_matrix_and_delivery_resource_guards() {
    let m = market(200.0, 0.0, 0.0, 0.0);
    let cfg = LsmcConfig {
        num_paths: 16,
        ..Default::default()
    };
    for (old, new) in [(2, 0), (0, 2), (2, 2), (1, 2)] {
        let mut s = spec(2);
        s.conversion.settlement_lag_days = old;
        s.conversion_settlement.settlement_lag_days = new;
        // Conflicting legacy fields are rejected either by resolution or common ingress.
        let validated = s.clone().validate();
        if validated.is_err() {
            assert_eq!((old, new), (1, 2));
            continue;
        }
        let c = resolve(s);
        assert!(price_lsmc_cb(&c, &m, &cfg).is_err());
        assert!(evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &diagnostics()).is_err());
        assert!(evaluate_lsmc_primal_dual_bounds(&c, &m, &cfg).is_err());
    }
    let c = resolve(spec(2));
    let mut config = w10_amc_config(false, 64);
    config.max_working_cells = 1;
    assert!(matches!(
        price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &config,
            &DeliveryAmcTangentRequest {
                parameters: &[],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false
            }
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w10_k2_hybrid_pending_tail_default_cash_and_gaussian_tangents() {
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.conversion_settlement.settlement_lag_days = 20;
    let c = resolve(s);
    let mut m = market(200.0, 0.15, 0.03, 0.02);
    w7_credit(&mut m, 0.15, 0.4);
    let mut policy = w7_policy(true);
    policy.default_settlement = PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4);
    let mut frozen = resolve_conversion_delivery(&c, valuation(), 1.0, 200.0, &policy).unwrap();
    frozen.fixed_cash = 20.0;
    frozen.election_value_for_recovery = 220.0;
    let model = HwHazardCbModel {
        rate_volatility: 0.02,
        hazard_log_volatility: 0.25,
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.1,
        rate_hazard_correlation: 0.1,
        ..Default::default()
    };
    let risk = [
        DeliveryAmcRiskParameter::ParallelRate,
        DeliveryAmcRiskParameter::ParallelHazard,
        DeliveryAmcRiskParameter::PendingRecovery,
    ];
    let reference_coarse = w10_independent_pending_hybrid_reference(&m, &model, &frozen, 365);
    let reference_fine = w10_independent_pending_hybrid_reference(&m, &model, &frozen, 730);
    // Predeclared refinement rule, using only independent reference estimates.
    let mesh_allowance = (reference_coarse.0 - reference_fine.0).abs()
        + 4.0 * reference_coarse.1.hypot(reference_fine.1);
    let mut estimates = vec![];
    for (paths, steps, seed) in [(128, 128, 91), (512, 365, 94), (2048, 730, 97)] {
        let mut cfg = w10_amc_config(true, paths);
        cfg.lsmc.steps_per_year = steps;
        cfg.evaluation_seed = seed;
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::HullWhiteHazard(&model),
            DeliveryAmcClaim::FrozenDelivery(&frozen),
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &cfg,
            &DeliveryAmcTangentRequest {
                parameters: &risk,
                mode: DeliveryAmcDerivativeMode::DifferentiatedRegression,
                validate_with_crn_bumps: true,
            },
        )
        .unwrap();
        assert!(r.last_delivery_date > c.spec.spec.maturity_date);
        for g in &r.sensitivities {
            assert!(
                (g.value.unwrap() - g.crn_validation_value.unwrap()).abs()
                    < 1e-5 + 1e-5 * g.value.unwrap().abs(),
                "{g:?}"
            );
        }
        estimates.push(r);
    }
    let l = (frozen.settlement_date - valuation()) as f64 / 365.0;
    let oracle = 200.0 * (-0.02 * l).exp()
        + 20.0 * (-0.18 * l).exp()
        + 220.0 * 0.4 * 0.15 * (-(-0.18 * l).exp_m1()) / 0.18;
    // Factor convexity and daily default quadrature allowance fixed before sampling.
    for r in &estimates {
        assert!(
            (r.dirty_value - oracle).abs() < 4.0 * r.standard_error + 0.03,
            "{} {} se={}",
            r.dirty_value,
            oracle,
            r.standard_error
        );
    }
    for r in &estimates {
        assert!(
            (r.dirty_value - reference_fine.0).abs()
                <= 4.0 * r.standard_error.hypot(reference_fine.1) + mesh_allowance
        );
        assert!(
            (r.cash_component - (r.dirty_value - 200.0 * (-0.02 * l).exp())).abs()
                < 4.0 * r.standard_error + 0.03
        );
    }
    println!(
        "independent hybrid pending references: coarse={reference_coarse:?}, fine={reference_fine:?}, mesh allowance={mesh_allowance}"
    );
    let mut later = m.clone();
    later.valuation_date = valuation().add_days(5);
    later.discount_curve.reference_date = later.valuation_date;
    later.credit_curve.as_mut().unwrap().reference_date = later.valuation_date;
    later.equity_surface.as_mut().unwrap().valuation_date = later.valuation_date;
    let tail = price_cb_delivery_amc_with_tangents(
        &c,
        &later,
        DeliveryAmcModel::HullWhiteHazard(&model),
        DeliveryAmcClaim::FrozenDelivery(&frozen),
        &policy,
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &w10_amc_config(true, 256),
        &DeliveryAmcTangentRequest {
            parameters: &risk,
            mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
            validate_with_crn_bumps: false,
        },
    )
    .unwrap();
    assert!(tail.cash_component > 19.0 && tail.sensitivities[2].value.unwrap() > 0.0);
    println!(
        "W10 hybrid tail values/SE={:?}, post-maturity cash={}",
        estimates
            .iter()
            .map(|r| (r.dirty_value, r.standard_error))
            .collect::<Vec<_>>(),
        tail.cash_component
    );
}

#[test]
fn w10_k2_frozen_entitlements_no_re_election_and_ex_claim_zero() {
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.conversion_settlement.settlement_lag_days = 5;
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        source_id: "pending-split".into(),
        effective_date: valuation().add_days(1),
        factor: 2.0,
    });
    s.resets.push(ResetRule {
        source_id: "later-reset".into(),
        effective_date: valuation().add_days(1),
        reset_price: 10.0,
        lower_bound: 10.0,
        upper_bound: None,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
    });
    let c = resolve(s);
    let policy = w7_policy(false);
    let claim = resolve_conversion_delivery(&c, valuation(), 1.0, 200.0, &policy).unwrap();
    for regression in [false, true] {
        for (date, spot, expected) in [
            (valuation(), 200.0, 200.0),
            (valuation().add_days(1), 100.0, 200.0),
            (claim.settlement_date, 100.0, 0.0),
        ] {
            let mut m = market(spot, 0.0, 0.0, 0.0);
            m.valuation_date = date;
            m.discount_curve.reference_date = date;
            m.equity_surface.as_mut().unwrap().valuation_date = date;
            let r = price_cb_delivery_amc_with_tangents(
                &c,
                &m,
                DeliveryAmcModel::Gbm,
                DeliveryAmcClaim::FrozenDelivery(&claim),
                &policy,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &w10_amc_config(regression, 64),
                &DeliveryAmcTangentRequest {
                    parameters: &[],
                    mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                    validate_with_crn_bumps: false,
                },
            )
            .unwrap();
            assert!(
                (r.dirty_value - expected).abs() < 1e-9,
                "{date:?}: {}",
                r.dirty_value
            );
        }
    }
}

#[test]
fn w10_k2_no_foresight_and_independent_stream_refinement() {
    let mut s = spec(2);
    s.conversion.window_start = valuation();
    s.conversion.window_end = valuation();
    s.conversion_settlement.settlement_lag_days = 20;
    let c = resolve(s);
    let m = market(100.0, 0.5, 0.0, 0.0);
    for regression in [false, true] {
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w10_amc_config(regression, 2048),
            &DeliveryAmcTangentRequest {
                parameters: &[],
                mode: DeliveryAmcDerivativeMode::DifferentiatedRegression,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        // The only election is today: both conditional choices are worth 100.
        // Ex-post selection max(S_delivery,100) would instead exceed 105.
        assert!((r.dirty_value - 100.0).abs() < 0.15, "{}", r.dirty_value);
    }
    let mut s = spec(30);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.conversion_settlement.settlement_lag_days = 5;
    let c = resolve(s);
    let m = market(200.0, 0.25, 0.03, 0.02);
    let policy = w7_policy(false);
    let d =
        resolve_conversion_delivery(&c, c.spec.spec.maturity_date, 1.0, 200.0, &policy).unwrap();
    let oracle = 200.0 * (-0.02 * (d.settlement_date - valuation()) as f64 / 365.0).exp();
    for (count, steps, seed) in [(128, 128, 83), (512, 365, 85), (2048, 730, 87)] {
        let mut cfg = w10_amc_config(false, count);
        cfg.lsmc.steps_per_year = steps;
        cfg.evaluation_seed = seed;
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &cfg,
            &DeliveryAmcTangentRequest {
                parameters: &[
                    DeliveryAmcRiskParameter::Spot,
                    DeliveryAmcRiskParameter::FlatVolatility,
                ],
                mode: DeliveryAmcDerivativeMode::DifferentiatedRegression,
                validate_with_crn_bumps: true,
            },
        )
        .unwrap();
        assert!(
            (r.dirty_value - oracle).abs() <= 4.0 * r.standard_error + 1e-8,
            "{} vs {oracle} se {}",
            r.dirty_value,
            r.standard_error
        );
        for g in &r.sensitivities {
            assert!(
                (g.value.unwrap() - g.crn_validation_value.unwrap()).abs() < 1e-5,
                "{g:?}"
            );
        }
    }
}

#[test]
fn w10_k2_notice_reset_policy_cash_and_rank_status() {
    let mut s = spec(2);
    let mut call = w9_call(valuation(), None);
    call.notice_days = 2;
    s.issuer_calls.push(call);
    s.conversion.window_start = valuation();
    s.resets.push(ResetRule {
        source_id: "notice-reset".into(),
        effective_date: valuation().add_days(1),
        reset_price: 50.0,
        lower_bound: 50.0,
        upper_bound: None,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
    });
    let c = resolve(s);
    let m = market(80.0, 0.0, 0.0, 0.0);
    for resets in [false, true] {
        let clauses = DeliveryClauseConfig {
            resets_during_notice: resets,
            ..Default::default()
        };
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &clauses,
            DeliverySpreads::default(),
            &w10_amc_config(false, 64),
            &DeliveryAmcTangentRequest {
                parameters: &[],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        assert!(
            (r.dirty_value - if resets { 160.0 } else { 80.0 }).abs() < 1e-8,
            "{}",
            r.dirty_value
        );
    }
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    w8_coupon(&mut s, valuation().add_days(2));
    let c = resolve(s);
    let m = market(200.0, 0.0, 0.0, 0.0);
    let r = price_cb_delivery_amc_with_tangents(
        &c,
        &m,
        DeliveryAmcModel::Gbm,
        DeliveryAmcClaim::LiveConvertible,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &w10_amc_config(true, 64),
        &DeliveryAmcTangentRequest {
            parameters: &[DeliveryAmcRiskParameter::FlatVolatility],
            mode: DeliveryAmcDerivativeMode::DifferentiatedRegression,
            validate_with_crn_bumps: false,
        },
    )
    .unwrap();
    assert!((r.dirty_value - 201.0).abs() < 1e-8 && (r.cash_component - 1.0).abs() < 1e-8);
    assert_eq!(
        r.sensitivities[0].status,
        DeliveryAmcDerivativeStatus::RegressionRankChange
    );
    assert!(r.sensitivities[0].value.is_none());
}

#[test]
fn w10_f06_multiple_cash_actions_extinction_and_amc_rho() {
    for extinguish in [false, true] {
        let mut s = spec(365);
        s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        s.corporate_actions.push(CorporateAction::BonusOrSplit {
            source_id: "rate-split".into(),
            effective_date: valuation().add_days(200),
            factor: 2.0,
        });
        let c = resolve(s);
        let mut m = market(200.0, 0.0, 0.1, 0.2);
        m.dividends = vec![
            DiscreteDividend {
                date: valuation().add_days(180),
                amount: if extinguish { 500.0 } else { 20.0 },
            },
            DiscreteDividend {
                date: valuation().add_days(270),
                amount: 10.0,
            },
        ];
        let config = LsmcConfig {
            num_paths: 64,
            steps_per_year: 365,
            enable_extended_clauses: true,
            ..Default::default()
        };
        let g = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &config, &diagnostics()).unwrap();
        let mut spot = 200.0;
        let mut u = 0.0;
        let mut prev = 0;
        for (day, cash, split) in [
            (180, if extinguish { 500.0 } else { 20.0 }, 1.0),
            (200, 0.0, 2.0),
            (270, 10.0, 1.0),
            (365, 0.0, 1.0),
        ] {
            let dt = (day - prev) as f64 / 365.0;
            let growth = (-0.1 * dt).exp();
            u = growth * (u + spot * dt);
            spot *= growth;
            if spot <= cash {
                spot = 0.0;
                u = 0.0;
            } else {
                spot -= cash;
            }
            spot /= split;
            u /= split;
            prev = day;
        }
        let expected = 2.0 * (-0.1_f64).exp() * (u - spot);
        assert!(
            (g.pathwise_rho - expected).abs() < 1e-8,
            "{g:?} oracle {expected}"
        );
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w10_amc_config(false, 64),
            &DeliveryAmcTangentRequest {
                parameters: &[DeliveryAmcRiskParameter::ParallelRate],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: true,
            },
        )
        .unwrap();
        assert!(
            (r.sensitivities[0].value.unwrap() - expected).abs() < 1e-8,
            "{:?} oracle {expected}",
            r.sensitivities
        );
    }
}

#[test]
fn w10_k1_nonlinear_mixed_panel_refinement_and_basis_bump_ladder() {
    use ccb::calibration::*;
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let m = market(100.0, 0.22, 0.04, 0.015);
    let policy = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.025_f64).exp()]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.02],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let coarse = HybridDeliveryPideConfig {
        primary_nodes: 9,
        secondary_nodes: 9,
        time_steps: 8,
        ..Default::default()
    };
    let fine = HybridDeliveryPideConfig {
        primary_nodes: 17,
        secondary_nodes: 17,
        time_steps: 16,
        ..coarse.clone()
    };
    let configs: Vec<_> = [
        AhDualConversionChoice::AOnly,
        AhDualConversionChoice::HOnly,
        AhDualConversionChoice::BestOfAOrH,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, choice)| AhDeliveryConfig {
        h_spot_hkd: 100.0,
        h_volatility: 0.2,
        h_carry_curve: &carry,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.1,
        correlations: [[1.0, 0.1, 0.0], [0.1, 1.0, -0.2], [0.0, -0.2, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice,
        h_fx_settlement: if i == 1 {
            DeliveryFxSettlement::ElectionSpotLocked
        } else {
            DeliveryFxSettlement::DeliveryDateFx
        },
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads {
            include_pending_share_oas: true,
            ..Default::default()
        },
        h_delivery_borrow: 0.0,
        numerics: &coarse,
    })
    .collect();
    let risk = HybridDeliveryTangentRequest {
        parameters: &[HybridDeliveryRiskParameter::LiquidityOas],
    };
    let mut mesh = 0.0_f64;
    let mut targets = vec![];
    for config in &configs {
        let trial = AhDeliveryConfig {
            spreads: DeliverySpreads {
                liquidity_oas: 0.01,
                ..config.spreads
            },
            ..*config
        };
        let a = price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &trial, &clauses, &risk)
            .unwrap();
        let trial = AhDeliveryConfig {
            numerics: &fine,
            ..trial
        };
        let b = price_ah_dual_listed_cb_with_delivery_and_tangents(&c, &m, &trial, &clauses, &risk)
            .unwrap();
        mesh = mesh.max((a.valuation.model_price - b.valuation.model_price).abs());
        targets.push(b.valuation.model_price);
    }
    let loadings = [HybridDeliveryParameterLoading {
        column: 0,
        parameter: HybridDeliveryFitParameter::LiquidityOas,
        coefficient: 1.0,
    }];
    let rows: Vec<_> = configs
        .iter()
        .zip(&targets)
        .map(|(config, &target)| CbHybridDeliveryPanelRow {
            contract: &c,
            market: &m,
            model: HybridDeliveryPanelModel::Ah { config },
            clauses: &clauses,
            quote: DeliveryFitQuote::CashPerPosition {
                target,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        })
        .collect();
    let fit = calibrate_cb_cross_currency_ah_delivery_panel_joint(
        &rows,
        &CbHybridDeliveryCalibrationConfig {
            initial_shifts: vec![0.01],
            bounds: vec![(-0.1, 0.2)],
            validate_refinement: true,
            ..Default::default()
        },
    )
    .unwrap();
    for (quote, target) in fit.model_quotes.iter().zip(&targets) {
        assert!(
            (quote - target).abs() <= 2.0 * mesh + 1e-8,
            "{fit:?} mesh {mesh}"
        );
    }
    assert_eq!(fit.refinement_quote_changes.len(), 3);
    assert!(fit.validation_rollbacks > 0);
    let basis = [HybridDeliveryRiskParameter::ForeignParallelRate];
    let target = price_ah_dual_listed_cb_with_delivery_and_tangents(
        &c,
        &m,
        &configs[1],
        &clauses,
        &HybridDeliveryTangentRequest { parameters: &basis },
    )
    .unwrap();
    let lag = 4.0 / 365.0;
    assert!((target.price_tangents[0] - lag * target.valuation.model_price).abs() < 1e-8);
    for bump in [1e-3, 1e-4, 1e-5] {
        let mut prices = vec![];
        for sign in [-1.0, 1.0] {
            let curve = DiscountCurve::new(
                valuation(),
                vec![1.0],
                vec![(-0.025_f64 + sign * bump).exp()],
            );
            let trial = AhDeliveryConfig {
                hkd_discount_curve: &curve,
                ..configs[1]
            };
            prices.push(
                price_ah_dual_listed_cb_with_delivery_and_tangents(
                    &c,
                    &m,
                    &trial,
                    &clauses,
                    &HybridDeliveryTangentRequest { parameters: &[] },
                )
                .unwrap()
                .valuation
                .model_price,
            );
        }
        assert!(
            ((prices[1] - prices[0]) / (2.0 * bump) + target.price_tangents[0]).abs()
                < 1e-7 + 1e-6 * target.price_tangents[0].abs()
        );
    }
}

#[test]
fn w10_k2_pending_cash_oas_scope_and_dated_default_payment() {
    for dated_default in [false, true] {
        let mut s = spec(7);
        s.conversion.window_start = valuation();
        s.conversion_settlement.settlement_lag_days = 5;
        s.corporate_actions.push(CorporateAction::BonusOrSplit {
            source_id: "pending-cash-split".into(),
            effective_date: valuation().add_days(2),
            factor: 2.0,
        });
        if dated_default {
            s.default_terms.default_date = Some(valuation().add_days(5));
        }
        let c = resolve(s);
        let mut m = market(200.0, 0.0, 0.03, 0.02);
        w7_credit(&mut m, 0.12, 0.4);
        m.dividends.push(DiscreteDividend {
            date: valuation().add_days(1),
            amount: 20.0,
        });
        let mut policy = w7_policy(true);
        policy.default_settlement =
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.35);
        let mut claim = resolve_conversion_delivery(&c, valuation(), 1.0, 200.0, &policy).unwrap();
        claim.fixed_cash = 17.0;
        claim.election_value_for_recovery = 217.0;
        let l = (claim.settlement_date - valuation()) as f64 / 365.0;
        let a = 1.0 / 365.0;
        let k: f64 = 0.03 + 0.12 + 0.01;
        let horizon = if dated_default { 5.0 / 365.0 } else { l };
        let dividend = 20.0 * (-k * a).exp();
        let recovery = 217.0
            * 0.35
            * (0.12 * (-(-k * horizon).exp_m1()) / k
                + if dated_default {
                    (-k * horizon).exp()
                } else {
                    0.0
                });
        let share = if dated_default {
            0.0
        } else {
            200.0 * (-0.06 * l).exp() - 20.0 * (-0.15 * a - 0.06 * (l - a)).exp()
        };
        let fixed = if dated_default {
            0.0
        } else {
            17.0 * (-k * l).exp()
        };
        let expected = share + fixed + dividend + recovery;
        for regression in [false, true] {
            let cfg = w10_amc_config(regression, 64);
            let spread = DeliverySpreads {
                liquidity_oas: 0.01,
                pending_borrow_shift: 0.04,
                include_pending_share_oas: false,
            };
            let r = price_cb_delivery_amc_with_tangents(
                &c,
                &m,
                DeliveryAmcModel::Gbm,
                DeliveryAmcClaim::FrozenDelivery(&claim),
                &policy,
                &DeliveryClauseConfig::default(),
                spread,
                &cfg,
                &DeliveryAmcTangentRequest {
                    parameters: &[DeliveryAmcRiskParameter::LiquidityOas],
                    mode: DeliveryAmcDerivativeMode::DifferentiatedRegression,
                    validate_with_crn_bumps: true,
                },
            )
            .unwrap();
            assert!(
                (r.dirty_value - expected).abs() < 1e-8,
                "default={dated_default} regression={regression}: {} {expected}",
                r.dirty_value
            );
            assert!((r.cash_component - (expected - share)).abs() < 1e-8);
            assert!(
                (r.sensitivities[0].value.unwrap()
                    - r.sensitivities[0].crn_validation_value.unwrap())
                .abs()
                    < 1e-7
            );
        }
    }
}

fn w10_independent_pending_hybrid_reference(
    market: &ConvertibleMarketSnapshot,
    model: &HwHazardCbModel,
    claim: &ResolvedConversionDelivery,
    steps: usize,
) -> (f64, f64) {
    // A separate reference instrument supplies only the public financial-law
    // sampler. The original CB's maturity and exercise rights are never changed.
    let reference = resolve(spec(claim.settlement_date - valuation()));
    let prepared = prepare_hybrid_cb_model(
        &reference,
        market,
        model,
        &LsmcConfig {
            num_paths: 4096,
            steps_per_year: steps,
            seed: 0x9051,
            ..Default::default()
        },
    )
    .unwrap();
    let rh = model.rate_hazard_correlation;
    let sr = model.equity_rate_correlation;
    let h2 = (1.0 - rh * rh).sqrt();
    let s2 = (model.equity_hazard_correlation - sr * rh) / h2;
    let sampler = HybridCbJointSampler::new(
        prepared.times(),
        &[1.0, 0.0, 0.0],
        vec![HybridCbJointIssuer {
            prepared: &prepared,
            loadings: vec![rh, h2, 0.0],
        }],
        vec![HybridCbJointEquity {
            prepared: &prepared,
            issuer_index: 0,
            loadings: vec![sr, s2, (1.0 - sr * sr - s2 * s2).sqrt()],
        }],
        HybridCbJointCounterparty {
            base_hazard: 0.0,
            mean_reversion: 0.5,
            log_volatility: 0.0,
            loadings: vec![0.0; 3],
        },
        0x9052,
    )
    .unwrap();
    let values: Vec<_> = (0..4096)
        .map(|i| {
            let path = sampler.sample_path(0x9053, i).unwrap();
            if let Some(default) = path.iter().find(|p| p.issuer_defaulted[0]) {
                default.discount * 0.4 * claim.election_value_for_recovery
            } else {
                let p = path.last().unwrap();
                p.discount * (claim.shares * p.equity_states[0].log_spot.exp() + claim.fixed_cash)
            }
        })
        .collect();
    let pairs: Vec<_> = values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0] + p[1]) * 0.5)
        .collect();
    let mean = pairs.iter().sum::<f64>() / pairs.len() as f64;
    let se = (pairs.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        / ((pairs.len() - 1) * pairs.len()) as f64)
        .sqrt();
    (mean, se)
}

fn persistent_reset_makewhole_credit_and_entitlements(
    reset_enabled: bool,
    credit_law: Option<usize>,
) {
    let inactive = || ResetRule {
        effective_date: valuation().add_days(1),
        lower_bound: 100.0,
        upper_bound: None,
        reset_price: 100.0,
        trigger: Some(TriggerRule {
            threshold: 1000.0,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtLeast,
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "inactive".into(),
    };
    let tf = TfLatticeConfig {
        steps_per_year: 12,
        enable_extended_clauses: true,
        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
        include_convergence: false,
        ..Default::default()
    };
    let willow = WillowTreeConfig {
        steps_per_year: 12,
        enable_extended_clauses: true,
        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
        ..Default::default()
    };
    for reset in [reset_enabled] {
        if credit_law.is_none() {
            let mut s = spec(2);
            s.conversion.window_start = valuation();
            s.make_whole = Some(MakeWholeRule {
                effective_date: valuation().add_days(1),
                knots: vec![MakeWholeKnot {
                    remaining_years: 0.0,
                    additional_ratio: 1.0,
                }],
                interpolation: InterpolationPolicy::Linear,
                extrapolation: ExtrapolationPolicy::Clamp,
                ratio_cap: None,
                source_id: "mw11".into(),
            });
            if reset {
                s.resets.push(inactive());
            }
            let c = resolve(s);
            let m = market(200.0, 0.0, 0.0, 0.0);
            for price in [
                price_tf_lattice(&c, &m, &tf, &diagnostics())
                    .unwrap()
                    .total_price,
                price_willow_tree_cb(&c, &m, &willow, &diagnostics())
                    .unwrap()
                    .total_price,
            ] {
                assert!((price - 400.0).abs() < 1e-9, "{price}");
            }
            let dilution = Some(DilutionTerms {
                existing_shares: 100.0,
                total_issue_units: 10.0,
                treasury_shares: 0.0,
                mode: DilutionMode::BlockDilution,
            });
            for price in [
                price_tf_lattice(&c, &m, &TfLatticeConfig { dilution, ..tf }, &diagnostics())
                    .unwrap()
                    .total_price,
                price_willow_tree_cb(
                    &c,
                    &m,
                    &WillowTreeConfig { dilution, ..willow },
                    &diagnostics(),
                )
                .unwrap()
                .total_price,
            ] {
                // Each of ten bonds issues one base and one make-whole share.
                assert!((price - 400.0 * 100. / 120.).abs() < 1e-9);
            }
            if reset {
                let mut action_spec = c.spec.spec.clone();
                action_spec
                    .corporate_actions
                    .push(CorporateAction::BonusOrSplit {
                        effective_date: valuation().add_days(1),
                        factor: 2.0,
                        source_id: "mw-split".into(),
                    });
                let action_contract = resolve(action_spec);
                for price in [
                    price_tf_lattice(&action_contract, &m, &tf, &diagnostics())
                        .unwrap()
                        .total_price,
                    price_willow_tree_cb(&action_contract, &m, &willow, &diagnostics())
                        .unwrap()
                        .total_price,
                ] {
                    assert!((price - 300.0).abs() < 1e-9, "post-split MakeWhole {price}");
                }
            }
        }
        if let Some(law) = credit_law {
            let mut s = spec(365);
            if reset {
                s.resets.push(inactive());
            }
            if law == 0 {
                s.credit_support.secured = true;
            }
            if law == 2 {
                s.default_terms.policy = DefaultResolutionPolicy::StockSettlement;
            }
            let mut m = market(1.0, 0.0, 0.0, 0.0);
            w7_credit(&mut m, 0.2, 0.4);
            let c = resolve(s);
            let jdcev = (law == 1).then_some(JdcevParams {
                reference_spot: 2.0,
                hazard_equity_elasticity: -1.0,
                compensate_default_drift: false,
                ..Default::default()
            });
            let expected = match law {
                0 => 55.0 + 45.0 * (-0.2_f64).exp(),
                1 => 40.0 + 60.0 * (-0.4_f64).exp(),
                _ => 100.0 * (-0.2_f64).exp(),
            };
            for price in [
                price_tf_lattice(&c, &m, &TfLatticeConfig { jdcev, ..tf }, &diagnostics())
                    .unwrap()
                    .total_price,
                price_willow_tree_cb(
                    &c,
                    &m,
                    &WillowTreeConfig { jdcev, ..willow },
                    &diagnostics(),
                )
                .unwrap()
                .total_price,
            ] {
                assert!(
                    (price - expected).abs() < 1e-8,
                    "law={law} reset={reset}: {price} != {expected}"
                );
            }
        }
    }
    if credit_law.is_some() {
        return;
    }
    let mut s = spec(2);
    let mut reset = inactive();
    reset.trigger = None;
    reset.lower_bound = 1.0;
    reset.reset_price = 7.4;
    s.resets.push(reset);
    s.conversion.fractional_cash_in_lieu = false;
    s.conversion_settlement.fractional_cash_in_lieu = false;
    let c = resolve(s);
    let d =
        resolve_conversion_delivery(&c, c.spec.spec.maturity_date, 37.0, 10.0, &w7_policy(false))
            .unwrap();
    assert_eq!((d.shares, d.fixed_cash), (500.0, 0.0));
    let mut s = spec(2);
    s.conversion.initial_price = 30.0;
    s.conversion.initial_ratio = 100.0 / 30.0;
    let c = resolve(s);
    let d =
        resolve_conversion_delivery(&c, c.spec.spec.maturity_date, 30.0, 10.0, &w7_policy(false))
            .unwrap();
    assert_eq!((d.shares, d.fixed_cash), (100.0, 0.0));
    let mut s = spec(6);
    let mut reset = inactive();
    reset.trigger = None;
    reset.lower_bound = 1.0;
    reset.reset_price = 7.4;
    s.resets.push(reset);
    s.corporate_actions = vec![
        CorporateAction::BonusOrSplit {
            effective_date: valuation().add_days(2),
            factor: 2.0,
            source_id: "exact-split".into(),
        },
        CorporateAction::PartialRedemption {
            effective_date: valuation().add_days(2),
            fraction: 0.5,
            source_id: "exact-half".into(),
        },
    ];
    let c = resolve(s);
    let d =
        resolve_conversion_delivery(&c, c.spec.spec.maturity_date, 37.0, 10.0, &w7_policy(false))
            .unwrap();
    assert_eq!((d.shares, d.fixed_cash), (500.0, 0.0));
}

#[test]
fn w11_repairs_persistent_reset_makewhole_credit_and_entitlements() {
    persistent_reset_makewhole_credit_and_entitlements(false, None);
    for law in 0..3 {
        persistent_reset_makewhole_credit_and_entitlements(false, Some(law));
    }
}
#[test]
fn w16_willow_persistent_reset_credit_and_entitlement_oracles() {
    persistent_reset_makewhole_credit_and_entitlements(true, None);
}

#[test]
fn w16_willow_persistent_secured_recovery() {
    persistent_reset_makewhole_credit_and_entitlements(true, Some(0));
}
#[test]
fn w16_willow_persistent_local_credit() {
    persistent_reset_makewhole_credit_and_entitlements(true, Some(1));
}
#[test]
fn w16_willow_persistent_stock_default() {
    persistent_reset_makewhole_credit_and_entitlements(true, Some(2));
}

#[test]
fn w11_scalar_afv_retains_executed_strike_and_ift_delta() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    s.resets.push(ResetRule {
        effective_date: valuation().add_days(1),
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: Some(TriggerRule {
            threshold: 1.0,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtMost,
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "persistent11".into(),
    });
    let c = resolve(s);
    let m = market(80.0, 0.0, 0.0, 0.0);
    let cfg = AfvPdeConfig {
        spot_nodes: 31,
        time_steps: 8,
        smoothing_width: 0.0,
        enable_extended_clauses: true,
        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
        ..Default::default()
    };
    let p = price_afv_pde(&c, &m, &cfg, &diagnostics()).unwrap();
    assert!((p.total_price - 160.0).abs() < 1e-10, "{}", p.total_price);
    let p = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
    assert!((p.pde_result.total_price - 160.0).abs() < 1e-10);
    assert!((p.delta - 2.0).abs() < 1e-10, "{}", p.delta);
}

#[test]
fn w11_amc_stock_default_and_below_grid_extinction() {
    for regression in [false, true] {
        let mut s = spec(365);
        s.default_terms.policy = DefaultResolutionPolicy::StockSettlement;
        let c = resolve(s);
        let mut m = market(1.0, 0.0, 0.0, 0.0);
        w7_credit(&mut m, 0.2, 0.4);
        let risk = DeliveryAmcTangentRequest {
            parameters: &[
                DeliveryAmcRiskParameter::Spot,
                DeliveryAmcRiskParameter::MarketRecovery,
            ],
            mode: DeliveryAmcDerivativeMode::DifferentiatedRegression,
            validate_with_crn_bumps: false,
        };
        let r = price_cb_delivery_amc_with_tangents(
            &c,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::LiveConvertible,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w10_amc_config(regression, 16),
            &risk,
        )
        .unwrap();
        assert!((r.dirty_value - 100.0 * (-0.2_f64).exp()).abs() < 1e-8);
        assert_eq!(r.sensitivities[1].value, Some(0.0));
        for (q, width, dividend) in [(3.0, 2.0, 10.0), (1.0, 0.5, 50.0)] {
            let mut s = spec(365);
            s.conversion.mandatory_conversion_date = Some(s.maturity_date);
            s.conversion.settlement_lag_days = 1;
            let c = resolve(s);
            let mut m = market(100.0, 0.0, 0.0, q);
            m.dividends = vec![DiscreteDividend {
                date: valuation().add_days(366),
                amount: dividend,
            }];
            let mut cfg = w10_amc_config(regression, 16);
            if let DeliveryPendingEstimator::PideBridge(p) = &mut cfg.pending_estimator {
                p.afv.log_half_width = width;
            }
            let r = price_cb_delivery_amc_with_tangents(
                &c,
                &m,
                DeliveryAmcModel::Gbm,
                DeliveryAmcClaim::LiveConvertible,
                &w7_policy(false),
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &cfg,
                &risk,
            )
            .unwrap();
            assert_eq!(r.dirty_value, 0.0);
            assert_eq!(r.sensitivities[0].value, Some(0.0));
        }
    }
}

#[test]
fn w11_raw_afx_affine_moments_dividends_and_tangents() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let m = market(200.0, 0.2, 0.04, 0.015);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.025_f64).exp()]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.015],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let policy = w7_policy(false);
    let n = AhRawAfxNumerics {
        nodes: [3; 3],
        time_steps_per_year: 8,
        max_transport_work: 100_000_000,
        ..Default::default()
    };
    let config = AhRawAfxDeliveryConfig {
        h_spot_hkd: 200.0,
        h_volatility: 0.2,
        h_carry_curve: &carry,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.2,
        fx_volatility: 0.2,
        correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &n,
    };
    let r = price_ah_raw_afx_delivery_with_tangents(
        &c,
        &m,
        &config,
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest {
            parameters: &[
                HybridDeliveryRiskParameter::HSpot,
                HybridDeliveryRiskParameter::FxSpot,
                HybridDeliveryRiskParameter::AhCorrelation,
                HybridDeliveryRiskParameter::AFxCorrelation,
                HybridDeliveryRiskParameter::HFxCorrelation,
            ],
        },
    )
    .unwrap();
    let expected = 240.0 * (-0.015_f64 * 6.0 / 365.0).exp();
    assert!(
        (r.valuation.model_price - expected).abs() < 1e-8,
        "{} != {expected}",
        r.valuation.model_price
    );
    assert!(r.max_moment_residual < 1e-11);
    assert!(r.min_transport_weight >= 0.0);
    assert!((r.sensitivities[0].price.unwrap() - expected / 200.0).abs() < 1e-8);
    assert!((r.sensitivities[1].price.unwrap() - expected / 1.2).abs() < 1e-8);
    for s in &r.sensitivities[2..] {
        assert!(s.price.unwrap().abs() < 1e-8);
    }
    assert_eq!(r.valuation.parity, 240.0);
    let action = [CorporateAction::Dividend {
        ex_date: c.spec.spec.maturity_date,
        amount_per_share: 10.0,
        source_id: "raw-h-cash".into(),
    }];
    let deterministic = market(200.0, 0.0, 0.0, 0.0);
    let zero = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let carry = CurveSnapshot {
        values: vec![0.0],
        ..carry.clone()
    };
    let config = AhRawAfxDeliveryConfig {
        h_corporate_actions: &action,
        hkd_discount_curve: &zero,
        h_carry_curve: &carry,
        h_volatility: 0.0,
        fx_volatility: 0.0,
        ..config
    };
    let r = price_ah_raw_afx_delivery_with_tangents(
        &c,
        &deterministic,
        &config,
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest {
            parameters: &[
                HybridDeliveryRiskParameter::HSpot,
                HybridDeliveryRiskParameter::FxSpot,
            ],
        },
    )
    .unwrap();
    assert!(
        (r.valuation.model_price - 228.0).abs() < 1e-9,
        "{}",
        r.valuation.model_price
    );
}

#[test]
fn w11_eb_two_name_debt_and_distinct_delivery_oracles() {
    let c = resolve(spec(365));
    let m = market(1.0, 0.0, 0.0, 0.0);
    let n = EbTwoNamePideConfig {
        spot_nodes: 81,
        time_steps_per_year: 4,
        max_transport_work: 300_000_000,
        ..Default::default()
    };
    let mut model = EbTwoNameJumpModel {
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
    let mut policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let risk = EbTwoNameTangentRequest {
        parameters: &[
            EbTwoNameRiskParameter::IssuerIntensityPillar(0),
            EbTwoNameRiskParameter::UnderlyingIntensityPillar(0),
            EbTwoNameRiskParameter::CommonIntensityPillar(0),
            EbTwoNameRiskParameter::LiveCashRecovery,
        ],
    };
    let r = price_eb_two_name_jump_delivery_with_tangents(
        &c,
        &m,
        &model,
        EbTwoNameClaim::LiveConvertible,
        &policy,
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &n,
        &risk,
    )
    .unwrap();
    let expected = 40.0 + 60.0 * (-0.25_f64).exp();
    assert!(
        (r.dirty_value - expected).abs() < 1e-9,
        "{} != {expected}",
        r.dirty_value
    );
    assert!((r.sensitivities[0].price.unwrap() + 60.0 * (-0.25_f64).exp()).abs() < 1e-8);
    assert!(r.sensitivities[1].price.unwrap().abs() < 1e-8);
    let d = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation().add_days(365),
        shares: 1.0,
        fixed_cash: 0.0,
        election_value_for_recovery: 100.0,
    };
    let m = market(100.0, 0.0, 0.0, 0.01);
    let risk = EbTwoNameTangentRequest {
        parameters: &[
            EbTwoNameRiskParameter::Spot,
            EbTwoNameRiskParameter::IssuerIntensityPillar(0),
            EbTwoNameRiskParameter::UnderlyingIntensityPillar(0),
            EbTwoNameRiskParameter::CommonIntensityPillar(0),
        ],
    };
    for segregated in [false, true] {
        if segregated {
            policy.issuer_default = EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery: 0.0,
            };
        }
        for state in [EbNameState::BothAlive, EbNameState::IssuerDefaulted] {
            if !segregated && state == EbNameState::IssuerDefaulted {
                continue;
            }
            let r = price_eb_two_name_jump_delivery_with_tangents(
                &c,
                &m,
                &model,
                EbTwoNameClaim::FrozenDelivery {
                    delivery: &d,
                    state,
                },
                &policy,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &n,
                &risk,
            )
            .unwrap();
            let expected = 100.0 * (-0.01_f64 - if segregated { 0.0 } else { 0.2 }).exp();
            assert!(
                (r.dirty_value - expected).abs() < 1e-8,
                "segregated={segregated} {state:?}: {} != {expected}",
                r.dirty_value
            );
            assert!((r.sensitivities[0].price.unwrap() - expected / 100.0).abs() < 1e-8);
            assert!(r.sensitivities[2].price.unwrap().abs() < 1e-8);
            assert!(r.sensitivities[3].price.unwrap().abs() < 1e-8);
        }
    }
    model.intensities.issuer_only[0] = 0.0;
    policy.issuer_default =
        EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 };
    let r = price_eb_two_name_jump_delivery_with_tangents(
        &c,
        &m,
        &model,
        EbTwoNameClaim::FrozenDelivery {
            delivery: &d,
            state: EbNameState::BothAlive,
        },
        &policy,
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &n,
        &risk,
    )
    .unwrap();
    assert!((r.sensitivities[1].price.unwrap() + 100.0 * (-0.01_f64).exp()).abs() < 1e-8);
}

#[test]
fn w11_zero_covariance_full_rollback_distinguishes_affine_and_nonlinear() {
    let m = market(110.0, 0.2, 0.02, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.01_f64).exp()]);
    let schedule = w9_schedule(valuation().add_days(365), valuation().add_days(365));
    let policy = w7_policy(false);
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 21,
        secondary_nodes: 21,
        primary_log_half_width: 1.0,
        secondary_log_half_width: 1.0,
        time_steps: 8,
        axis_volatility_caps: [0.3; 2],
        ..Default::default()
    };
    for mandatory in [false, true] {
        let mut s = spec(365);
        if mandatory {
            s.conversion.mandatory_conversion_date = Some(s.maturity_date);
        }
        let c = resolve(s);
        let price = |rho, request: &[HybridDeliveryRiskParameter]| {
            price_cross_currency_ccb_with_delivery_and_tangents(
                &c,
                &m,
                &CrossCurrencyDeliveryConfig {
                    foreign_discount_curve: &foreign,
                    fx_spot_dom_per_for: 1.2,
                    fx_volatility: 0.15,
                    equity_fx_correlation: rho,
                    conversion_fx_dom_per_for: 1.0,
                    fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
                    schedule: &schedule,
                    spreads: DeliverySpreads::default(),
                    numerics: &numerics,
                },
                &policy,
                &DeliveryClauseConfig::default(),
                &HybridDeliveryTangentRequest {
                    parameters: request,
                },
            )
            .unwrap()
        };
        let r = price(0.0, &[HybridDeliveryRiskParameter::EquityFxCorrelation]);
        let h = 1e-5;
        let left = (r.valuation.model_price - price(-h, &[]).valuation.model_price) / h;
        let right = (price(h, &[]).valuation.model_price - r.valuation.model_price) / h;
        if mandatory {
            assert_eq!(
                r.derivative_status[0],
                DeliveryDerivativeStatus::SmoothBranch
            );
            assert!((left - right).abs() < 1e-6);
        } else {
            assert_ne!(
                r.derivative_status[0],
                DeliveryDerivativeStatus::SmoothBranch
            );
            assert!((left - right).abs() > 0.05);
        }
    }
}

#[test]
fn w11_eb_lifted_upper_boundary_jumps_negative_rates_and_zero_face() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.2, -0.03, 0.01);
    let d = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation().add_days(365),
        shares: 1.0,
        fixed_cash: 0.0,
        election_value_for_recovery: 100.0,
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::SegregatedShares {
            fixed_cash_recovery: 0.4,
        },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let n = EbTwoNamePideConfig {
        spot_nodes: 15,
        time_steps_per_year: 4,
        ..Default::default()
    };
    for jump in [
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: -0.1,
            sigma_j: 0.15,
        },
        CcbJumpModel::Merton {
            lambda: 0.4,
            mu_j: -0.1,
            sigma_j: 0.15,
        },
        CcbJumpModel::Kou {
            lambda: 0.4,
            p_up: 0.4,
            eta_up: 5.0,
            eta_down: 4.0,
        },
    ] {
        let model = EbTwoNameJumpModel {
            intensities: EbMarkedIntensityCurve {
                end_times: vec![1.0],
                issuer_only: vec![0.2],
                underlying_only: vec![0.1],
                common: vec![0.05],
            },
            issuer_only_stock_loss: 0.3,
            nondefault_jumps: Some(jump),
            live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
        };
        let r = price_eb_two_name_jump_delivery_with_tangents(
            &c,
            &m,
            &model,
            EbTwoNameClaim::FrozenDelivery {
                delivery: &d,
                state: EbNameState::BothAlive,
            },
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbTwoNameTangentRequest {
                parameters: &[
                    EbTwoNameRiskParameter::JumpIntensity,
                    EbTwoNameRiskParameter::ParallelRate,
                    EbTwoNameRiskParameter::Carry,
                ],
            },
        )
        .unwrap();
        let expected = 100.0 * (-0.01_f64).exp();
        assert!((r.dirty_value - expected).abs() < 1e-8, "{}", r.dirty_value);
        assert!(
            r.max_martingale_residual < 1e-12,
            "{}",
            r.max_martingale_residual
        );
        assert!(r.sensitivities[0].price.unwrap().abs() < 1e-8);
        assert!(r.sensitivities[1].price.unwrap().abs() < 1e-8);
        assert!((r.sensitivities[2].price.unwrap() + expected).abs() < 1e-8);
        let mut dead = m.clone();
        dead.spot = 0.0;
        dead.equity_surface.as_mut().unwrap().spot = 0.0;
        let fixed = ResolvedConversionDelivery {
            fixed_cash: 20.0,
            ..d
        };
        let r = price_eb_two_name_jump_delivery_with_tangents(
            &c,
            &dead,
            &model,
            EbTwoNameClaim::FrozenDelivery {
                delivery: &fixed,
                state: EbNameState::UnderlyingDefaulted,
            },
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbTwoNameTangentRequest {
                parameters: &[EbTwoNameRiskParameter::Spot],
            },
        )
        .unwrap();
        let k = 0.22_f64;
        let exact = 20.0 * ((-k).exp() + 0.4 * 0.25 * (1.0 - (-k).exp()) / k);
        assert!((r.dirty_value - exact).abs() < 1e-8);
        assert_eq!(r.sensitivities[0].price, None);
        let mut ambiguous = m.clone();
        ambiguous.credit_recovery = Some(0.4);
        assert!(
            price_eb_two_name_jump_delivery_with_tangents(
                &c,
                &ambiguous,
                &model,
                EbTwoNameClaim::LiveConvertible,
                &policy,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &n,
                &EbTwoNameTangentRequest { parameters: &[] }
            )
            .is_err()
        );
    }
}

#[test]
fn w11_raw_h_cash_option_refines_and_preserves_moving_support_risk() {
    let mut s = spec(30);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let m = market(120.0, 0.2, 0.03, 0.01);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.02_f64).exp()]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.01],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let actions = [CorporateAction::Dividend {
        ex_date: c.spec.spec.maturity_date,
        amount_per_share: 100.0,
        source_id: "h-option".into(),
    }];
    let schedule = w9_schedule(c.spec.spec.maturity_date, c.spec.spec.maturity_date);
    let policy = w7_policy(false);
    let n = AhRawAfxNumerics {
        nodes: [3, 21, 5],
        log_half_widths: [1.0, 0.5, 0.5],
        time_steps_per_year: 32,
        max_transport_work: 3_000_000_000,
        ..Default::default()
    };
    let cfg = AhRawAfxDeliveryConfig {
        h_spot_hkd: 100.0,
        h_volatility: 0.3,
        h_carry_curve: &carry,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.2,
        fx_volatility: 0.15,
        correlations: [[1.0, 0.13, 0.07], [0.13, 1.0, 0.23], [0.07, 0.23, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &actions,
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &n,
    };
    let risk = HybridDeliveryTangentRequest {
        parameters: &[HybridDeliveryRiskParameter::HFxCorrelation],
    };
    let r = price_ah_raw_afx_delivery_with_tangents(
        &c,
        &m,
        &cfg,
        &DeliveryClauseConfig::default(),
        &risk,
    )
    .unwrap();
    let h = 1e-5;
    let mut up = cfg.correlations;
    up[1][2] += h;
    up[2][1] += h;
    let mut down = cfg.correlations;
    down[1][2] -= h;
    down[2][1] -= h;
    let p = |correlations| {
        price_ah_raw_afx_delivery_with_tangents(
            &c,
            &m,
            &AhRawAfxDeliveryConfig {
                correlations,
                ..cfg
            },
            &DeliveryClauseConfig::default(),
            &HybridDeliveryTangentRequest { parameters: &[] },
        )
        .unwrap()
        .valuation
        .model_price
    };
    let fd = (p(up) - p(down)) / (2.0 * h);
    assert!(
        (r.sensitivities[0].price.unwrap() - fd).abs() < 1e-5,
        "{fd} {:?}",
        r.sensitivities
    );
    let t = 30.0_f64 / 365.0;
    let std = 0.3 * t.sqrt();
    let d1 = (0.02 - 0.01 + 0.5 * 0.3 * 0.3) * t / std;
    let exact = 120.0
        * ((-0.01 * t).exp() * ql_math::norm_cdf(d1)
            - (-0.02 * t).exp() * ql_math::norm_cdf(d1 - std));
    let fine = AhRawAfxNumerics {
        nodes: [3, 41, 5],
        ..n
    };
    let refined = price_ah_raw_afx_delivery_with_tangents(
        &c,
        &m,
        &AhRawAfxDeliveryConfig {
            numerics: &fine,
            ..cfg
        },
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!(
        (refined.valuation.model_price - exact).abs()
            < (r.valuation.model_price - exact).abs() + 1e-5
    );
    assert!(
        (refined.valuation.model_price - exact).abs() < 0.5,
        "{} vs {exact}",
        refined.valuation.model_price
    );
}

#[test]
fn w12_eb_tail_ties_extinction_and_grid_derivatives() {
    let mut raw = spec(365);
    raw.conversion.mandatory_conversion_date = Some(raw.maturity_date);
    let mandatory = resolve(raw);
    let ordinary = resolve(spec(365));
    let mut model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.0],
            underlying_only: vec![0.0],
            common: vec![0.2],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::GreaterOfCashAndShares {
            cash_recovery: 0.4,
            fraction_of_conversion_shares: 1.0,
        },
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::SegregatedShares {
            fixed_cash_recovery: 0.0,
        },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let mut n = EbTwoNamePideConfig {
        spot_nodes: 3,
        time_steps_per_year: 4,
        ..Default::default()
    };
    let price = |c: &ResolvedConvertibleBond,
                 m: &ConvertibleMarketSnapshot,
                 model: &EbTwoNameJumpModel,
                 n: &EbTwoNamePideConfig,
                 claim,
                 risk: &[EbTwoNameRiskParameter]| {
        price_eb_two_name_jump_delivery_with_tangents(
            c,
            m,
            model,
            claim,
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            n,
            &EbTwoNameTangentRequest { parameters: risk },
        )
        .unwrap()
    };
    let r = price(
        &mandatory,
        &market(100.0, 0.0, 0.0, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[EbTwoNameRiskParameter::CommonIntensityPillar(0)],
    );
    assert!(
        (r.dirty_value - (100.0 + 40.0 * (1.0 - (-0.2_f64).exp()))).abs() < 1e-10,
        "{r:?}"
    );
    assert!((r.sensitivities[0].price.unwrap() - 40.0 * (-0.2_f64).exp()).abs() < 1e-9);
    model.intensities.common[0] = 0.0;
    model.live_default = EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 };
    n.spot_nodes = 9;
    let r = price(
        &ordinary,
        &market(100.0, 0.0, 0.0, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[EbTwoNameRiskParameter::Spot],
    );
    assert_eq!(
        r.sensitivities[0].status,
        DeliveryDerivativeStatus::ExerciseTie,
        "{r:?}"
    );
    assert_eq!(r.sensitivities[0].price, None);
    let r = price(
        &ordinary,
        &market(100.0, 0.2, 0.0, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[EbTwoNameRiskParameter::ParallelRate],
    );
    assert_eq!(
        r.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot,
        "{r:?}"
    );
    let h = 1e-6;
    let left = (r.dirty_value
        - price(
            &ordinary,
            &market(100.0, 0.2, -h, 0.0),
            &model,
            &n,
            EbTwoNameClaim::LiveConvertible,
            &[],
        )
        .dirty_value)
        / h;
    let right = (price(
        &ordinary,
        &market(100.0, 0.2, h, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[],
    )
    .dirty_value
        - r.dirty_value)
        / h;
    assert!((left - right).abs() > 1e-5);
    let affine = price(
        &mandatory,
        &market(100.0, 0.2, 0.0, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[EbTwoNameRiskParameter::ParallelRate],
    );
    assert_eq!(
        affine.sensitivities[0].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
    assert!(affine.sensitivities[0].price.unwrap().abs() < 1e-8);
    let s = 400.0 * (-2.0_f64).exp();
    let h = 1e-5;
    let at = price(
        &ordinary,
        &market(s, 0.2, 0.01, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[EbTwoNameRiskParameter::Spot],
    );
    let up = price(
        &ordinary,
        &market(s + h, 0.2, 0.01, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[],
    );
    let down = price(
        &ordinary,
        &market(s - h, 0.2, 0.01, 0.0),
        &model,
        &n,
        EbTwoNameClaim::LiveConvertible,
        &[],
    );
    assert!(
        (at.sensitivities[0].price.unwrap() - (up.dirty_value - down.dirty_value) / (2.0 * h))
            .abs()
            < 1e-6,
        "{at:?}"
    );
    let mut raw = spec(365);
    raw.corporate_actions.push(CorporateAction::Dividend {
        ex_date: valuation().add_days(5),
        amount_per_share: 100.0,
        source_id: "extinction".into(),
    });
    let c = resolve(raw);
    let d = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation().add_days(6),
        shares: 1.0,
        fixed_cash: 0.0,
        election_value_for_recovery: 100.0,
    };
    let claim = EbTwoNameClaim::FrozenDelivery {
        delivery: &d,
        state: EbNameState::BothAlive,
    };
    let r = price(
        &c,
        &market(100.0, 0.0, 0.0, 0.0),
        &model,
        &n,
        claim,
        &[EbTwoNameRiskParameter::Spot],
    );
    assert_eq!(
        r.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot,
        "{r:?}"
    );
    assert_eq!(r.sensitivities[0].price, None);
    let mut m = market(100.0, 0.0, 0.0, 0.0);
    m.equity_surface = None;
    assert!(matches!(
        price_eb_two_name_jump_delivery_with_tangents(
            &c,
            &m,
            &model,
            claim,
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbTwoNameTangentRequest { parameters: &[] }
        ),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn w12_rolling_exact_history_and_leibniz_threshold_signs() {
    let make = |threshold, window, required, direction| {
        let mut raw = spec(2);
        raw.issuer_calls.push(IssuerCallWindow {
            start_date: valuation().add_days(1),
            end_date: valuation().add_days(1),
            price: 90.0,
            notice_days: 0,
            hard_protection_until: None,
            clean_price: false,
            call_waivers: vec![],
            trigger: Some(TriggerRule {
                threshold,
                window_days: window,
                required_days: required,
                missing_policy: MissingObservationPolicy::CountAsNonQualifying,
                direction,
            }),
        });
        resolve(raw)
    };
    let config = CbRollingDeliveryPideConfig {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 7,
                time_steps: 2,
                max_working_cells: 20_000_000,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                smoothing_width: 0.0,
                ..Default::default()
            },
            ..Default::default()
        },
        positive_spot_bounds: (40.0, 160.0),
        volatility_cap: 0.3,
        subgrid: CbRollingSubgrid::HardNodes,
    };
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    };
    let price = |c: &ResolvedConvertibleBond,
                 m: &ConvertibleMarketSnapshot,
                 cfg: &CbRollingDeliveryPideConfig,
                 risk: &[CbRollingDeliveryRiskParameter]| {
        price_cb_rolling_window_jump_delivery_with_tangents(
            c,
            m,
            None,
            &policy,
            &clauses,
            DeliverySpreads::default(),
            cfg,
            &CbRollingDeliveryTangentRequest { parameters: risk },
        )
        .unwrap()
    };
    for (bits, expected) in [(vec![3, 2, 3], 100.0), (vec![2, 3, 3], 90.0)] {
        let mut c = make(1.3, 3, 2, TriggerDirection::AtLeast);
        c.state.trigger_counters = vec![TriggerCounterState {
            rule: c.spec.spec.issuer_calls[0].trigger.unwrap(),
            qualifying_days: 2,
            window_observations: 3,
            active: true,
            window_qualifying_mask: bits,
            audit: vec![],
        }];
        let r = price(&c, &market(80.0, 0.0, 0.0, 0.0), &config, &[]);
        assert!(
            (r.valuation.model_price - expected).abs() < 1e-10,
            "{}",
            r.valuation.model_price
        );
        assert!(r.owner_history_states[0].1 <= 8);
        assert!(r.max_transition_mass_error <= 1e-14);
    }
    let config = CbRollingDeliveryPideConfig {
        subgrid: CbRollingSubgrid::CellAverage,
        ..config
    };
    for (direction, sign) in [
        (TriggerDirection::AtLeast, 1.0),
        (TriggerDirection::AtMost, -1.0),
    ] {
        let c = make(1.03, 1, 1, direction);
        let m = market(100.0, 0.0, 0.0, 0.0);
        let r = price(
            &c,
            &m,
            &config,
            &[CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0)],
        );
        let h = 1e-6;
        let up = price(&make(1.03 + h, 1, 1, direction), &m, &config, &[]);
        let down = price(&make(1.03 - h, 1, 1, direction), &m, &config, &[]);
        let fd = (up.valuation.model_price - down.valuation.model_price) / (2.0 * h);
        let ad = r.sensitivities[0].price.unwrap();
        assert!((ad - fd).abs() < 1e-6, "AD={ad} FD={fd}");
        assert!(sign * ad > 0.0, "{ad}");
        assert!(r.max_transition_mass_error <= 1e-14);
        for threshold in [0.9, 1.1] {
            let edge = price(
                &make(threshold, 1, 1, direction),
                &m,
                &config,
                &[CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0)],
            );
            assert_eq!(edge.sensitivities[0].price, None);
            assert_eq!(
                edge.sensitivities[0].status,
                DeliveryDerivativeStatus::InterpolationKnot
            );
        }
        let node = price(
            &make(1.0, 1, 1, direction),
            &m,
            &config,
            &[CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0)],
        );
        let fd = (price(&make(1.0 + h, 1, 1, direction), &m, &config, &[])
            .valuation
            .model_price
            - price(&make(1.0 - h, 1, 1, direction), &m, &config, &[])
                .valuation
                .model_price)
            / (2.0 * h);
        assert!((node.sensitivities[0].price.unwrap() - fd).abs() < 1e-3);
    }
}

#[test]
fn w12_pledged_pending_endpoints_and_tangents() {
    let c = resolve(spec(365));
    let m = market(100.0, 0.0, 0.0, 0.0);
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.1],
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
    let d = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation().add_days(365),
        shares: 1.0,
        fixed_cash: 10.0,
        election_value_for_recovery: 110.0,
    };
    let claim = EbTwoNameClaim::FrozenDelivery {
        delivery: &d,
        state: EbNameState::BothAlive,
    };
    let n = EbTwoNamePideConfig {
        spot_nodes: 9,
        time_steps_per_year: 4,
        ..Default::default()
    };
    let price = |p: &EbPledgeCloseoutTerms, risks: &[EbPledgeRiskParameter]| {
        price_eb_two_name_pledged_delivery_with_tangents(
            &c,
            &m,
            &model,
            claim,
            &policy,
            p,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbTwoNameTangentRequest { parameters: &[] },
            risks,
        )
        .unwrap()
    };
    let mut p = EbPledgeCloseoutTerms {
        live_coverage: 1.0,
        liquidation_haircut: 0.2,
        pending_segregated_fraction: 0.4,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.5,
    };
    let r = price(
        &p,
        &[
            EbPledgeRiskParameter::PendingSegregatedFraction,
            EbPledgeRiskParameter::PendingUnsecuredRecovery,
            EbPledgeRiskParameter::PendingFixedCashRecovery,
        ],
    );
    let h = 1e-5;
    let mut up = p.clone();
    up.pending_segregated_fraction += h;
    let mut down = p.clone();
    down.pending_segregated_fraction -= h;
    let fd =
        (price(&up, &[]).pricing.dirty_value - price(&down, &[]).pricing.dirty_value) / (2.0 * h);
    assert!((r.pledge_sensitivities[0].price.unwrap() - fd).abs() < 1e-7);
    for gamma in [0.0, 1.0] {
        p.pending_segregated_fraction = gamma;
        p.pending_unsecured_recovery = 0.5;
        let legacy = EbTwoNameDeliveryPolicy {
            issuer_default: if gamma == 0.0 {
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.5 }
            } else {
                EbPendingIssuerDefault::SegregatedShares {
                    fixed_cash_recovery: 0.5,
                }
            },
            ..policy
        };
        let expected = price_eb_two_name_jump_delivery_with_tangents(
            &c,
            &m,
            &model,
            claim,
            &legacy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbTwoNameTangentRequest { parameters: &[] },
        )
        .unwrap();
        assert!((price(&p, &[]).pricing.dirty_value - expected.dirty_value).abs() < 1e-9);
    }
}

#[test]
fn w12_raw_pending_extinction_is_lane_aware() {
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let m = market(100.0, 0.0, 0.0, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let terms = [ResolvedHConversionTerms {
        effective_date: valuation(),
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let sched = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let p = w7_policy(false);
    let n = AhRawAfxNumerics {
        nodes: [3; 3],
        time_steps_per_year: 8,
        max_transport_work: 1_000_000_000,
        ..Default::default()
    };
    let action = [CorporateAction::Dividend {
        ex_date: valuation().add_days(5),
        amount_per_share: 100.0,
        source_id: "pending-100".into(),
    }];
    let cfg = AhRawAfxDeliveryConfig {
        h_spot_hkd: 100.0,
        h_volatility: 0.0,
        h_carry_curve: &carry,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.2,
        fx_volatility: 0.0,
        correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &action,
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &sched,
        h_schedule: &sched,
        a_delivery: &p,
        h_delivery: &p,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &n,
    };
    let r = price_ah_raw_afx_delivery_with_tangents(
        &c,
        &m,
        &cfg,
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest {
            parameters: &[
                HybridDeliveryRiskParameter::HSpot,
                HybridDeliveryRiskParameter::FxSpot,
            ],
        },
    )
    .unwrap();
    assert_eq!(r.sensitivities[0].price, None);
    assert_eq!(
        r.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
    assert_eq!(r.sensitivities[1].price, Some(0.0));
    assert_eq!(
        r.sensitivities[1].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
}

#[test]
fn w12_rolling_missing_history_policies_and_long_extreme_window() {
    let policy = w7_policy(false);
    let clauses = DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    };
    let config = CbRollingDeliveryPideConfig {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 3,
                time_steps: 2,
                max_working_cells: 40_000_000,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            ..Default::default()
        },
        positive_spot_bounds: (40.0, 120.0),
        volatility_cap: 0.3,
        subgrid: CbRollingSubgrid::HardNodes,
    };
    for (missing, code, expected) in [
        (MissingObservationPolicy::Skip, 0, Some(90.0)),
        (
            MissingObservationPolicy::CountAsNonQualifying,
            0,
            Some(100.0),
        ),
        (MissingObservationPolicy::Skip, 1, Some(100.0)),
        (MissingObservationPolicy::Fail, 0, None),
    ] {
        let mut raw = spec(2);
        let rule = TriggerRule {
            threshold: 1.3,
            window_days: 3,
            required_days: 2,
            missing_policy: missing,
            direction: TriggerDirection::AtLeast,
        };
        raw.issuer_calls.push(IssuerCallWindow {
            start_date: valuation().add_days(1),
            end_date: valuation().add_days(1),
            price: 90.0,
            notice_days: 0,
            hard_protection_until: None,
            trigger: Some(rule),
            clean_price: false,
            call_waivers: vec![],
        });
        let mut c = resolve(raw);
        c.state.trigger_counters = vec![TriggerCounterState {
            rule,
            qualifying_days: 2,
            window_observations: 3,
            active: true,
            window_qualifying_mask: vec![3, code, 3],
            audit: vec![],
        }];
        let r = price_cb_rolling_window_jump_delivery_with_tangents(
            &c,
            &market(80.0, 0.0, 0.0, 0.0),
            None,
            &policy,
            &clauses,
            DeliverySpreads::default(),
            &config,
            &CbRollingDeliveryTangentRequest { parameters: &[] },
        );
        if let Some(value) = expected {
            assert!((r.unwrap().valuation.model_price - value).abs() < 1e-10);
        } else {
            assert!(r.is_err());
        }
    }
    let mut raw = spec(2);
    raw.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(1),
        end_date: valuation().add_days(1),
        price: 90.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(TriggerRule {
            window_days: 30,
            required_days: 1,
            threshold: 1.3,
            ..Default::default()
        }),
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(raw);
    let r = price_cb_rolling_window_jump_delivery_with_tangents(
        &c,
        &market(80.0, 0.0, 0.0, 0.0),
        None,
        &policy,
        &clauses,
        DeliverySpreads::default(),
        &config,
        &CbRollingDeliveryTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert_eq!(r.owner_history_states[0].1, 31);
    assert!((r.valuation.model_price - 100.0).abs() < 1e-10);
}

#[test]
fn w12_eb_smooth_chart_refines_to_black_scholes_delta() {
    let c = resolve(spec(365));
    let s = 400.0 * (-2.0_f64).exp();
    let m = market(s, 0.2, 0.01, 0.0);
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.0],
            underlying_only: vec![0.0],
            common: vec![0.0],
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
    let oracle = ql_math::norm_cdf(((s / 100.0).ln() + 0.01 + 0.02) / 0.2);
    let mut errors = vec![];
    for nodes in [41, 161, 321] {
        let n = EbTwoNamePideConfig {
            spot_nodes: nodes,
            time_steps_per_year: 4,
            max_transport_work: 2_000_000_000,
            ..Default::default()
        };
        let price = |spot, risk: &[EbTwoNameRiskParameter]| {
            let mut m = m.clone();
            m.spot = spot;
            m.equity_surface.as_mut().unwrap().spot = spot;
            price_eb_two_name_jump_delivery_with_tangents(
                &c,
                &m,
                &model,
                EbTwoNameClaim::LiveConvertible,
                &policy,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &n,
                &EbTwoNameTangentRequest { parameters: risk },
            )
            .unwrap()
        };
        let r = price(s, &[EbTwoNameRiskParameter::Spot]);
        let ad = r.sensitivities[0].price.unwrap();
        let h = 1e-4;
        let fd = (price(s + h, &[]).dirty_value - price(s - h, &[]).dirty_value) / (2.0 * h);
        assert!((ad - fd).abs() < 1e-6, "nodes={nodes}: AD={ad} FD={fd}");
        assert!((price(s + 1e-7, &[]).dirty_value - price(s - 1e-7, &[]).dirty_value).abs() < 1e-6);
        errors.push((ad - oracle).abs());
    }
    assert!(errors[2] < errors[0], "{errors:?}");
    assert!(errors[2] < 2e-4, "{errors:?}");
}

#[test]
fn w12_pledge_live_liquidation_cap_and_zero_coverage() {
    let mut raw = spec(365);
    raw.conversion.mandatory_conversion_date = Some(raw.maturity_date);
    let c = resolve(raw);
    let m = market(50.0, 0.0, 0.0, 0.0);
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.0],
            common: vec![0.0],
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
    let n = EbTwoNamePideConfig {
        spot_nodes: 9,
        time_steps_per_year: 4,
        ..Default::default()
    };
    for (coverage, closeout) in [(0.0, 40.0), (1.0, 64.0), (2.5, 100.0), (3.0, 100.0)] {
        let pledge = EbPledgeCloseoutTerms {
            live_coverage: coverage,
            liquidation_haircut: 0.2,
            pending_segregated_fraction: 0.0,
            pending_unsecured_recovery: 0.0,
            pending_fixed_cash_recovery: 0.0,
        };
        let r = price_eb_two_name_pledged_delivery_with_tangents(
            &c,
            &m,
            &model,
            EbTwoNameClaim::LiveConvertible,
            &policy,
            &pledge,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &n,
            &EbTwoNameTangentRequest { parameters: &[] },
            &[EbPledgeRiskParameter::LiveCoverage],
        )
        .unwrap();
        let expected = 50.0 * (-0.2_f64).exp() + closeout * (1.0 - (-0.2_f64).exp());
        assert!(
            (r.pricing.dirty_value - expected).abs() < 1e-9,
            "coverage={coverage} {r:?}"
        );
        if coverage == 2.5 {
            assert_eq!(r.pledge_sensitivities[0].price, None);
            assert_eq!(
                r.pledge_sensitivities[0].status,
                DeliveryDerivativeStatus::InterpolationKnot
            );
        } else if coverage == 1.0 {
            assert!(
                (r.pledge_sensitivities[0].price.unwrap() - 24.0 * (1.0 - (-0.2_f64).exp())).abs()
                    < 1e-9
            );
        }
    }
}

#[test]
fn w12_rolling_persistent_reset_and_locked_notice_delivery() {
    let mut raw = spec(2);
    raw.conversion.mandatory_conversion_date = Some(raw.maturity_date);
    raw.resets.push(ResetRule {
        effective_date: valuation().add_days(1),
        lower_bound: 50.0,
        upper_bound: None,
        reset_price: 50.0,
        trigger: Some(TriggerRule {
            threshold: 1.0,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtMost,
        }),
        floor_ratio: None,
        statutory_floor: None,
        source_id: "rolling-reset".into(),
    });
    let c = resolve(raw);
    let cfg = CbRollingDeliveryPideConfig {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 5,
                time_steps: 2,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                max_working_cells: 30_000_000,
                ..Default::default()
            },
            ..Default::default()
        },
        positive_spot_bounds: (40.0, 120.0),
        volatility_cap: 0.3,
        subgrid: CbRollingSubgrid::HardNodes,
    };
    let r = price_cb_rolling_window_jump_delivery_with_tangents(
        &c,
        &market(80.0, 0.0, 0.0, 0.0),
        None,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &cfg,
        &CbRollingDeliveryTangentRequest {
            parameters: &[CbRollingDeliveryRiskParameter::Spot],
        },
    )
    .unwrap();
    assert!((r.valuation.model_price - 160.0).abs() < 1e-10);
    assert!((r.sensitivities[0].price.unwrap() - 2.0).abs() < 1e-10);
    assert_eq!(r.strike_layers, 2);
    let mut raw = spec(6);
    raw.conversion.window_start = valuation();
    raw.conversion.settlement_lag_days = 2;
    raw.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(1),
        end_date: valuation().add_days(1),
        price: 110.0,
        notice_days: 1,
        hard_protection_until: None,
        trigger: Some(TriggerRule {
            threshold: 1.0,
            required_days: 1,
            window_days: 1,
            ..Default::default()
        }),
        clean_price: false,
        call_waivers: vec![],
    });
    let c = resolve(raw);
    let cfg = CbRollingDeliveryPideConfig {
        positive_spot_bounds: (40.0, 200.0),
        ..cfg
    };
    let r = price_cb_rolling_window_jump_delivery_with_tangents(
        &c,
        &market(120.0, 0.0, 0.0, 0.0),
        None,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &cfg,
        &CbRollingDeliveryTangentRequest {
            parameters: &[CbRollingDeliveryRiskParameter::Spot],
        },
    )
    .unwrap();
    assert!((r.valuation.model_price - 120.0).abs() < 1e-9);
    assert!(r.notice_cohorts > 0 && r.pending_cohorts > 0);
}

#[test]
fn w12_rolling_merton_kou_affine_delivery_and_market_tangents() {
    let mut raw = spec(1);
    raw.conversion.mandatory_conversion_date = Some(raw.maturity_date);
    raw.conversion.settlement_lag_days = 2;
    let c = resolve(raw);
    let cfg = CbRollingDeliveryPideConfig {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 9,
                time_steps: 2,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                max_working_cells: 30_000_000,
                ..Default::default()
            },
            ..Default::default()
        },
        positive_spot_bounds: (20.0, 180.0),
        volatility_cap: 0.3,
        subgrid: CbRollingSubgrid::HardNodes,
    };
    let mut m = market(100.0, 0.2, 0.03, 0.01);
    m.credit_recovery = Some(0.0);
    m.credit_curve = Some(
        CreditCurveSnapshot {
            reference_date: valuation(),
            pillar_times: vec![1.0],
            hazard_rates: vec![0.2],
            recovery_rate: 0.0,
            extrapolation: CurveExtrapolation::FlatForward,
        }
        .validate()
        .unwrap(),
    );
    let risk = [
        CbRollingDeliveryRiskParameter::Spot,
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelBorrow),
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::JumpIntensity),
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelHazard),
    ];
    for jump in [
        CcbJumpModel::Merton {
            lambda: 0.3,
            mu_j: -0.1,
            sigma_j: 0.2,
        },
        CcbJumpModel::Kou {
            lambda: 0.3,
            p_up: 0.4,
            eta_up: 5.0,
            eta_down: 4.0,
        },
    ] {
        let r = price_cb_rolling_window_jump_delivery_with_tangents(
            &c,
            &m,
            Some(jump),
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &cfg,
            &CbRollingDeliveryTangentRequest { parameters: &risk },
        )
        .unwrap();
        let time = 5.0 / 365.0;
        let expected = 100.0 * (-0.01_f64 * time).exp();
        assert!(
            (r.valuation.model_price - expected).abs() < 1e-8,
            "{} != {expected}",
            r.valuation.model_price
        );
        assert!((r.sensitivities[0].price.unwrap() - expected / 100.0).abs() < 1e-9);
        assert!((r.sensitivities[1].price.unwrap() + time * expected).abs() < 1e-8);
        assert!(r.sensitivities[2].price.unwrap().abs() < 1e-8);
        assert!(r.sensitivities[3].price.unwrap().abs() < 1e-8);
        assert!(r.max_martingale_residual < 1e-10);
    }
    let mut zero = m.clone();
    zero.spot = 0.0;
    zero.equity_surface.as_mut().unwrap().spot = 0.0;
    let r = price_cb_rolling_window_jump_delivery_with_tangents(
        &c,
        &zero,
        None,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &cfg,
        &CbRollingDeliveryTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert_eq!(r.valuation.model_price, 0.0);
}

fn w13_rolling_config(subgrid: CbRollingSubgrid) -> CbRollingDeliveryPideConfig {
    CbRollingDeliveryPideConfig {
        positive_spot_bounds: (40.0, 160.0),
        volatility_cap: 0.3,
        subgrid,
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 7,
                time_steps: 2,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                max_working_cells: 80_000_000,
                ..Default::default()
            },
            max_legal_states: 4096,
            max_jump_work: 2_000_000_000,
            ..Default::default()
        },
    }
}
fn w13_model() -> EbTwoNameJumpModel {
    EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.1],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    }
}
fn w13_policy() -> EbTwoNameDeliveryPolicy {
    EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    }
}
fn w13_owners(alpha: f64, beta: f64) -> ResolvedConvertibleBond {
    let mut s = spec(2);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(1),
        end_date: valuation().add_days(1),
        price: 90.0,
        notice_days: 0,
        hard_protection_until: None,
        clean_price: false,
        call_waivers: vec![],
        trigger: Some(TriggerRule {
            threshold: alpha,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtLeast,
        }),
    });
    s.holder_puts.push(HolderPutWindow {
        start_date: valuation().add_days(1),
        end_date: valuation().add_days(1),
        price: 105.0,
        notice_days: 0,
        clean_price: false,
        trigger: Some(TriggerRule {
            threshold: beta,
            required_days: 1,
            window_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtMost,
        }),
    });
    resolve(s)
}
#[test]
fn w13_rolling_lanes_are_independent_and_primal_preserving() {
    use CbRollingDeliveryRiskParameter as R;
    let cfg = w13_rolling_config(CbRollingSubgrid::CellAverage);
    let clauses = DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    };
    let mut m = market(101.23, 0.1, 0.02, 0.01);
    wave5_credit(&mut m, vec![1.0], vec![0.2], 0.4);
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::Zero,
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let c = w13_owners(1.03, 0.97);
    let price =
        |c: &ResolvedConvertibleBond, m: &ConvertibleMarketSnapshot, spreads, parameters: &[R]| {
            price_cb_rolling_window_jump_delivery_with_tangents(
                c,
                m,
                None,
                &policy,
                &clauses,
                spreads,
                &cfg,
                &CbRollingDeliveryTangentRequest { parameters },
            )
            .unwrap()
        };
    let spreads = DeliverySpreads::default();
    let base = price(&c, &m, spreads, &[]);
    let parameters = [
        R::Spot,
        R::OwnerThresholdMultiplier(0),
        R::OwnerThresholdMultiplier(1),
        R::LiquidityOas,
        R::Market(JumpRiskParameter::FlatVolatility),
        R::Market(JumpRiskParameter::ParallelHazard),
    ];
    for lanes in [
        parameters[1..3].to_vec(),
        vec![R::Spot, R::LiquidityOas],
        parameters.to_vec(),
    ] {
        let joint = price(&c, &m, spreads, &lanes);
        assert!((joint.valuation.model_price - base.valuation.model_price).abs() < 1e-10);
        for (lane, &p) in lanes.iter().enumerate() {
            let single = price(&c, &m, spreads, &[p]);
            assert_eq!(
                joint.sensitivities[lane].status,
                single.sensitivities[0].status
            );
            let ad = joint.sensitivities[lane].price.unwrap();
            assert!((ad - single.sensitivities[0].price.unwrap()).abs() < 1e-9);
            let h = 1e-5;
            let bumped = |sign: f64| {
                let mut m = m.clone();
                let mut c = c.clone();
                let mut s = spreads;
                match p {
                    R::Spot => {
                        m.spot += sign * h;
                        m.equity_surface.as_mut().unwrap().spot = m.spot;
                    }
                    R::OwnerThresholdMultiplier(0) => c = w13_owners(1.03 + sign * h, 0.97),
                    R::OwnerThresholdMultiplier(1) => c = w13_owners(1.03, 0.97 + sign * h),
                    R::LiquidityOas => s.liquidity_oas += sign * h,
                    R::Market(JumpRiskParameter::FlatVolatility) => {
                        m.equity_surface.as_mut().unwrap().flat_volatility += sign * h
                    }
                    R::Market(JumpRiskParameter::ParallelHazard) => {
                        m.credit_curve.as_mut().unwrap().hazard_rates[0] += sign * h
                    }
                    _ => unreachable!(),
                }
                price(&c, &m, s, &[]).valuation.model_price
            };
            let fd = (bumped(1.0) - bumped(-1.0)) / (2.0 * h);
            assert!((ad - fd).abs() < 3e-6, "{p:?} AD={ad} FD={fd}");
        }
    }
}
#[test]
fn w13_short_rates_discount_knots_tiny_stock_and_recovery_domain() {
    for r in [-0.03_f64, 0.03] {
        let m = market(100.0, 0.0, r, 0.0);
        for t in [0.0, 1e-16, 1e-14, 1e-12, 1e-10, 0.1] {
            assert!(
                (m.discount_view(CurveExtrapolation::FlatForward)
                    .zero_rate(t)
                    .unwrap()
                    - r)
                    .abs()
                    < 3e-16
            );
            assert!(
                (m.forward_view(CurveExtrapolation::FlatForward)
                    .instantaneous_forward(0.0, t)
                    .unwrap()
                    - r)
                    .abs()
                    < 3e-16
            );
        }
    }
    let mut m = market(100.0, 0.0, 0.0, 0.0);
    m.discount_curve = DiscountCurve::new(
        valuation(),
        vec![0.5, 1.0, 8.0],
        vec![1.0, (-0.1_f64).exp(), (-1.5_f64).exp()],
    );
    for t in [0.5, 1.0, 8.0] {
        assert!(
            (m.forward_view(CurveExtrapolation::FlatForward)
                .instantaneous_forward(t, t)
                .unwrap()
                - 0.2)
                .abs()
                < 1e-15
        );
    }
    assert_eq!(m.curve_knot_times(1.0), vec![0.5]);
    let n = EbTwoNamePideConfig {
        spot_nodes: 9,
        time_steps_per_year: 4,
        ..Default::default()
    };
    let mut md = w13_model();
    md.intensities.issuer_only = vec![0.4];
    md.intensities.common = vec![0.0];
    for ends in [vec![1.0], vec![0.5, 1.0]] {
        md.intensities = EbMarkedIntensityCurve {
            issuer_only: vec![0.4; ends.len()],
            underlying_only: vec![0.0; ends.len()],
            common: vec![0.0; ends.len()],
            end_times: ends,
        };
        let p = price_eb_two_name_anchor_with_tangents(
            &m,
            &md,
            EbTwoNameAnchor::CreditZeroCoupon {
                name: EbCreditName::Issuer,
                time: 1.0,
                recovery: 1.0,
            },
            &n,
            &EbTwoNameTangentRequest { parameters: &[] },
        )
        .unwrap();
        assert!((p.dirty_value - 0.9292666355448839).abs() < 1e-14);
    }
    for recovery in [f64::NAN, -0.1, 1.1, 0.0, 0.4, 1.0] {
        let p = price_eb_two_name_anchor_with_tangents(
            &m,
            &md,
            EbTwoNameAnchor::CreditZeroCoupon {
                name: EbCreditName::Issuer,
                time: 0.0,
                recovery,
            },
            &n,
            &EbTwoNameTangentRequest {
                parameters: &[
                    EbTwoNameRiskParameter::ParallelRate,
                    EbTwoNameRiskParameter::IssuerIntensityPillar(0),
                ],
            },
        );
        if (0.0..=1.0).contains(&recovery) {
            let p = p.unwrap();
            assert_eq!(p.dirty_value, 1.0);
            assert!(p.sensitivities.iter().all(|s| s.price == Some(0.0)));
        } else {
            assert!(p.is_err());
        }
    }
    for s in [1e-12, 1e-10, 1e-8, 1e-6] {
        let m = market(s, 0.0, 0.01, 0.0);
        let md = w13_model();
        let p = price_eb_two_name_anchor_with_tangents(
            &m,
            &md,
            EbTwoNameAnchor::EquityForward { time: 0.01 },
            &n,
            &EbTwoNameTangentRequest {
                parameters: &[EbTwoNameRiskParameter::Spot],
            },
        )
        .unwrap();
        assert!(
            (p.dirty_value / s - 1.0).abs() < 1e-10,
            "S={s}: {}",
            p.dirty_value
        );
        assert!((p.sensitivities[0].price.unwrap() - 1.0).abs() < 1e-10);
    }
}

fn w13_collateral<'a>(levels: &'a [f64], dates: &'a [Date]) -> EbRollingCollateralTerms<'a> {
    EbRollingCollateralTerms {
        share_levels: levels,
        initial_level: 0,
        observation_dates: dates,
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            window_days: 1,
            required_days: 1,
            missing_policy: MissingObservationPolicy::CountAsNonQualifying,
            direction: TriggerDirection::AtMost,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.0,
        liquidation_haircut: 0.2,
        pending_segregated_fraction: 0.4,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.4,
    }
}
fn w13_pledge_config(subgrid: CbRollingSubgrid) -> EbRollingPledgePideConfig {
    EbRollingPledgePideConfig {
        rolling: w13_rolling_config(subgrid),
        poisson_tail_tolerance: 1e-12,
        max_uniformization_terms: 512,
        max_collateral_states: 8,
    }
}

fn w13_zero_intensity_model() -> EbTwoNameJumpModel {
    let mut model = w13_model();
    model.intensities.issuer_only[0] = 0.0;
    model.intensities.underlying_only[0] = 0.0;
    model.intensities.common[0] = 0.0;
    model
}

#[test]
fn delivery_and_collateral_keep_partial_cash_with_a_reused_redemption_label() {
    let mut raw = spec(2);
    let payment = valuation().add_days(1);
    raw.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: payment,
            fraction: 0.25,
            source_id: "redemption".into(),
        });
    let c = resolve(raw);
    let m = market(60.0, 0.0, 0.0, 0.0);
    let delivery =
        price_cb_with_conversion_delivery_policy(&c, &m, None, &w8_config(), &w7_policy(false))
            .unwrap();
    assert!((delivery.model_price - 100.0).abs() < 1e-10);

    let model = w13_zero_intensity_model();
    for (shares, expected) in [(5.0, 100.0), (0.0, 25.0 + 0.4 * 75.0)] {
        let r = price_eb_rolling_window_pledge_delivery_with_tangents(
            &c,
            &m,
            &model,
            EbRollingPledgeClaim::LiveConvertible,
            &w13_policy(),
            &w13_collateral(&[shares], &[payment]),
            &[],
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w13_pledge_config(CbRollingSubgrid::HardNodes),
            &EbRollingPledgeTangentRequest { parameters: &[] },
        )
        .unwrap();
        assert!((r.dirty_value - expected).abs() < 1e-10);
    }
}

#[test]
fn w13_finite_collateral_enumeration_seed_and_capacity() {
    let c = resolve(spec(2));
    let m = market(100.0, 0.0, 0.0, 0.0);
    let md = w13_zero_intensity_model();
    let cfg = w13_pledge_config(CbRollingSubgrid::HardNodes);
    let policy = w13_policy();
    let dates = [valuation().add_days(1)];
    for (levels, expected) in [
        (vec![0.5], 64.0),
        (vec![0.5, 1.5], 100.0),
        (vec![0.0], 40.0),
    ] {
        let mut terms = w13_collateral(&levels, &dates);
        let run = |terms: &EbRollingCollateralTerms<'_>| {
            price_eb_rolling_window_pledge_delivery_with_tangents(
                &c,
                &m,
                &md,
                EbRollingPledgeClaim::LiveConvertible,
                &policy,
                terms,
                &[],
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                &cfg,
                &EbRollingPledgeTangentRequest { parameters: &[] },
            )
            .unwrap()
        };
        let p = run(&terms);
        assert!(
            (p.dirty_value - expected).abs() < 1e-9,
            "{} != {expected}",
            p.dirty_value
        );
        assert_eq!(p.collateral_states, levels.len());
        assert!(p.max_transition_mass_error < 1e-12);
        assert!(p.max_martingale_residual < 1e-10);
        // Exhaust every seasoned two-observation history. A 2-of-3 breach
        // at tomorrow's low close depends on both age positions, not hit count.
        terms.maintenance_rule.window_days = 3;
        terms.maintenance_rule.required_days = 2;
        for mask in 0..8 {
            let bits = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
            let seeded = EbRollingCollateralTerms {
                initial_maintenance_history: Some(&bits),
                ..terms
            };
            let active = bits[1] || bits[2];
            let p = run(&seeded);
            let oracle = if active { expected } else { 100.0 };
            assert!(
                (p.dirty_value - oracle).abs() < 1e-9,
                "history={bits:?}: {} != {oracle}",
                p.dirty_value
            );
        }
    }
}
#[test]
fn w13_joint_collateral_cut_tangents_and_admission() {
    use EbRollingPledgeRiskParameter as R;
    let c = w13_owners(1.03, 0.97);
    let m = market(100.0, 0.0, 0.0, 0.0);
    let md = w13_zero_intensity_model();
    let cfg = w13_pledge_config(CbRollingSubgrid::CellAverage);
    let dates = [valuation().add_days(1)];
    let levels = [0.9, 1.25];
    let mut terms = w13_collateral(&levels, &dates);
    terms.maintenance_rule.threshold = 0.74;
    terms.restore_coverage = 1.05;
    let policy = w13_policy();
    let clauses = DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    };
    let run = |terms: &EbRollingCollateralTerms<'_>, lanes: &[R]| {
        price_eb_rolling_window_pledge_delivery_with_tangents(
            &c,
            &m,
            &md,
            EbRollingPledgeClaim::LiveConvertible,
            &policy,
            terms,
            &[],
            &clauses,
            DeliverySpreads::default(),
            &cfg,
            &EbRollingPledgeTangentRequest { parameters: lanes },
        )
    };
    let lanes = [
        R::MaintenanceThreshold,
        R::RestoreCoverage,
        R::Pledge(EbPledgeRiskParameter::LiquidationHaircut),
        R::OwnerThresholdMultiplier(0),
        R::OwnerThresholdMultiplier(1),
    ];
    let p = run(&terms, &lanes).unwrap();
    let base = run(&terms, &[]).unwrap();
    assert!((p.dirty_value - base.dirty_value).abs() < 1e-10);
    for (i, param) in lanes[..3].iter().enumerate() {
        let original = match param {
            R::MaintenanceThreshold => terms.maintenance_rule.threshold,
            R::RestoreCoverage => terms.restore_coverage,
            _ => terms.liquidation_haircut,
        };
        let mut prices = vec![];
        for sign in [-1.0, 1.0] {
            match param {
                R::MaintenanceThreshold => {
                    terms.maintenance_rule.threshold = original + sign * 1e-6
                }
                R::RestoreCoverage => terms.restore_coverage = original + sign * 1e-6,
                _ => terms.liquidation_haircut = original + sign * 1e-6,
            };
            prices.push(run(&terms, &[]).unwrap().dirty_value);
        }
        match param {
            R::MaintenanceThreshold => terms.maintenance_rule.threshold = original,
            R::RestoreCoverage => terms.restore_coverage = original,
            _ => terms.liquidation_haircut = original,
        };
        let fd = (prices[1] - prices[0]) / 2e-6;
        let ad = p.sensitivities[i].price.unwrap();
        assert!((ad - fd).abs() < 2e-5, "{param:?}: {ad} != {fd}");
    }
    for bad in [
        R::Pledge(EbPledgeRiskParameter::LiveCoverage),
        R::Market(EbTwoNameRiskParameter::PendingCashRecovery),
        R::Market(EbTwoNameRiskParameter::MertonMean),
        R::Market(EbTwoNameRiskParameter::IssuerIntensityPillar(9)),
    ] {
        assert!(run(&terms, &[bad]).is_err());
    }
    // Coincident owner/restoration cuts retain different velocities rather than
    // collapsing derivative identities with their equal primal positions.
    terms.maintenance_rule.threshold = 0.76;
    terms.restore_coverage = 1.03 * (1.0 - terms.liquidation_haircut) * levels[1];
    let tie = run(
        &terms,
        &[R::RestoreCoverage, R::OwnerThresholdMultiplier(0)],
    )
    .unwrap();
    assert!(tie.sensitivities.iter().any(|s| s.price.is_none()));
}

#[test]
fn w13_frozen_collateral_split_ledger_all_name_states_and_risk_matrix() {
    use EbRollingPledgeRiskParameter as R;
    let mut raw = spec(8);
    raw.corporate_actions = vec![
        CorporateAction::BonusOrSplit {
            effective_date: valuation(),
            factor: 2.0,
            source_id: "past-split".into(),
        },
        CorporateAction::BonusOrSplit {
            effective_date: valuation().add_days(1),
            factor: 3.0,
            source_id: "future-split".into(),
        },
    ];
    let c = resolve(raw);
    let policy = w13_policy();
    let md = w13_zero_intensity_model();
    let frozen = ResolvedConversionDelivery {
        election_date: valuation().add_days(-1),
        settlement_date: valuation().add_days(2),
        shares: 1.0,
        fixed_cash: 5.0,
        election_value_for_recovery: 205.0,
    };
    let levels = [0.5, 1.5];
    let mut terms = w13_collateral(&levels, &[]);
    terms.pending_segregated_fraction = 0.99;
    let cfg = w13_pledge_config(CbRollingSubgrid::HardNodes);
    let clauses = DeliveryClauseConfig::default();
    for (state, expected) in [
        (EbNameState::BothAlive, 205.0),
        (EbNameState::IssuerDefaulted, 80.0),
        (EbNameState::UnderlyingDefaulted, 5.0),
        (EbNameState::BothDefaulted, 0.0),
    ] {
        let mut m = market(100.0, 0.0, 0.0, 0.0);
        if matches!(
            state,
            EbNameState::UnderlyingDefaulted | EbNameState::BothDefaulted
        ) {
            m.spot = 0.0;
            m.equity_surface.as_mut().unwrap().spot = 0.0;
        }
        let claim = EbRollingPledgeClaim::FrozenDelivery {
            delivery: &frozen,
            state,
            segregated_shares_at_election: 0.4,
        };
        let run = |parameters: &[R]| {
            price_eb_rolling_window_pledge_delivery_with_tangents(
                &c,
                &m,
                &md,
                claim,
                &policy,
                &terms,
                &[],
                &clauses,
                DeliverySpreads::default(),
                &cfg,
                &EbRollingPledgeTangentRequest { parameters },
            )
        };
        let p = run(&[
            R::Pledge(EbPledgeRiskParameter::PendingUnsecuredRecovery),
            R::Pledge(EbPledgeRiskParameter::PendingFixedCashRecovery),
        ])
        .unwrap();
        assert!(
            (p.dirty_value - expected).abs() < 1e-9,
            "{state:?}: {} != {expected}",
            p.dirty_value
        );
        for bad in [
            R::Pledge(EbPledgeRiskParameter::LiveCoverage),
            R::Pledge(EbPledgeRiskParameter::LiquidationHaircut),
            R::Pledge(EbPledgeRiskParameter::PendingSegregatedFraction),
            R::OwnerThresholdMultiplier(0),
            R::MaintenanceThreshold,
            R::RestoreCoverage,
            R::Market(EbTwoNameRiskParameter::PendingCashRecovery),
            R::Market(EbTwoNameRiskParameter::LiveCashRecovery),
            R::Market(EbTwoNameRiskParameter::KouUpProbability),
        ] {
            assert!(run(&[bad]).is_err(), "{bad:?}");
        }
        // Legacy pledge transport is an independent public reduction with the
        // historical fraction, not today's 99% election policy.
        let legacy = EbPledgeCloseoutTerms {
            live_coverage: 0.5,
            liquidation_haircut: 0.2,
            pending_segregated_fraction: 0.4,
            pending_unsecured_recovery: 0.3,
            pending_fixed_cash_recovery: 0.4,
        };
        let old = price_eb_two_name_pledged_delivery_with_tangents(
            &c,
            &m,
            &md,
            EbTwoNameClaim::FrozenDelivery {
                delivery: &frozen,
                state,
            },
            &policy,
            &legacy,
            &clauses,
            DeliverySpreads::default(),
            &EbTwoNamePideConfig {
                spot_nodes: 9,
                time_steps_per_year: 4,
                ..Default::default()
            },
            &EbTwoNameTangentRequest { parameters: &[] },
            &[],
        )
        .unwrap();
        assert!((p.dirty_value - old.pricing.dirty_value).abs() < 1e-9);
    }
}
#[test]
fn w13_rolling_pledge_reduces_to_one_name_rolling_delivery() {
    let c = w13_owners(1.03, 0.97);
    let mut m = market(101.23, 0.1, 0.02, 0.01);
    let mut md = w13_model();
    md.issuer_only_stock_loss = 1.0;
    md.intensities.underlying_only[0] = 0.0;
    md.intensities.common[0] = 0.0;
    let cfg = w13_pledge_config(CbRollingSubgrid::CellAverage);
    let terms = w13_collateral(&[0.0], &[]);
    let clauses = DeliveryClauseConfig {
        conversion_at_call_deadline: false,
        ..Default::default()
    };
    let risk = [
        EbRollingPledgeRiskParameter::Market(EbTwoNameRiskParameter::Spot),
        EbRollingPledgeRiskParameter::OwnerThresholdMultiplier(0),
        EbRollingPledgeRiskParameter::OwnerThresholdMultiplier(1),
    ];
    let new = price_eb_rolling_window_pledge_delivery_with_tangents(
        &c,
        &m,
        &md,
        EbRollingPledgeClaim::LiveConvertible,
        &w13_policy(),
        &terms,
        &[],
        &clauses,
        DeliverySpreads::default(),
        &cfg,
        &EbRollingPledgeTangentRequest { parameters: &risk },
    )
    .unwrap();
    wave5_credit(&mut m, vec![1.0], vec![0.2], 0.4);
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::Zero,
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let old = price_cb_rolling_window_jump_delivery_with_tangents(
        &c,
        &m,
        None,
        &policy,
        &clauses,
        DeliverySpreads::default(),
        &cfg.rolling,
        &CbRollingDeliveryTangentRequest {
            parameters: &[
                CbRollingDeliveryRiskParameter::Spot,
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(0),
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(1),
            ],
        },
    )
    .unwrap();
    assert!(
        (new.dirty_value - old.valuation.model_price).abs() < 1e-9,
        "{} != {}",
        new.dirty_value,
        old.valuation.model_price
    );
    for (x, y) in new.sensitivities.iter().zip(&old.sensitivities) {
        assert!((x.price.unwrap() - y.price.unwrap()).abs() < 1e-8);
    }
}

#[test]
fn w14_r1_f01_cell_average_noop_sessions_preserve_payoff_kinks() {
    let c = resolve(spec(2));
    let mut m = market(100.0, 0.0, 0.0, 0.0);
    m.discount_curve.discounts.fill(1.0);
    let policy = ConversionDeliveryPolicy {
        default_settlement: PendingDefaultSettlement::Zero,
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let clauses = DeliveryClauseConfig::default();
    let config = w13_rolling_config(CbRollingSubgrid::CellAverage);
    let base = price_cb_rolling_window_jump_delivery_with_tangents(
        &c,
        &m,
        None,
        &policy,
        &clauses,
        DeliverySpreads::default(),
        &config,
        &CbRollingDeliveryTangentRequest { parameters: &[] },
    )
    .unwrap();
    let session = CbRollingObservationSession {
        date: valuation().add_days(1),
        status: ObservationStatus::Suspended,
    };
    let with_session = price_cb_rolling_window_jump_delivery_with_sessions_and_tangents(
        &c,
        &m,
        None,
        &policy,
        &clauses,
        DeliverySpreads::default(),
        &config,
        &[session],
        &CbRollingDeliveryTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!((base.valuation.model_price - 100.0).abs() < 1e-10);
    assert!((with_session.valuation.model_price - base.valuation.model_price).abs() < 1e-10);

    let levels = [2.0];
    let no_dates: [Date; 0] = [];
    let terms0 = w13_collateral(&levels, &no_dates);
    let maintenance_dates = [session.date];
    let terms1 = w13_collateral(&levels, &maintenance_dates);
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.0],
            underlying_only: vec![0.0],
            common: vec![0.0],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let pledge0 = price_eb_rolling_window_pledge_delivery_with_tangents(
        &c,
        &m,
        &model,
        EbRollingPledgeClaim::LiveConvertible,
        &w13_policy(),
        &terms0,
        &[],
        &clauses,
        DeliverySpreads::default(),
        &w13_pledge_config(CbRollingSubgrid::CellAverage),
        &EbRollingPledgeTangentRequest { parameters: &[] },
    )
    .unwrap();
    let pledge1 = price_eb_rolling_window_pledge_delivery_with_tangents(
        &c,
        &m,
        &model,
        EbRollingPledgeClaim::LiveConvertible,
        &w13_policy(),
        &terms1,
        &[],
        &clauses,
        DeliverySpreads::default(),
        &w13_pledge_config(CbRollingSubgrid::CellAverage),
        &EbRollingPledgeTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!((pledge1.dirty_value - pledge0.dirty_value).abs() < 1e-10);
}

#[test]
fn w14_r1_f02_pledged_closeout_tiny_collateral_continuity_and_jump_cap() {
    let c = resolve(spec(2));
    let m = market(100.0, 0.25, 0.02, 0.0);
    let clauses = DeliveryClauseConfig::default();
    let cfg = w13_pledge_config(CbRollingSubgrid::HardNodes);
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.5],
            underlying_only: vec![0.0],
            common: vec![0.0],
        },
        issuer_only_stock_loss: 0.0,
        nondefault_jumps: Some(CcbJumpModel::Merton {
            lambda: 0.2,
            mu_j: 1.5,
            sigma_j: 0.2,
        }),
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let policy = w13_policy();
    let price = |q: f64| {
        let shares = [q];
        let terms = w13_collateral(&shares, &[]);
        price_eb_rolling_window_pledge_delivery_with_tangents(
            &c,
            &m,
            &model,
            EbRollingPledgeClaim::LiveConvertible,
            &policy,
            &terms,
            &[],
            &clauses,
            DeliverySpreads::default(),
            &cfg,
            &EbRollingPledgeTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let v0 = price(0.0).dirty_value;
    for q in [1e-12, 1e-9, 1e-6, 1e-3] {
        let value = price(q).dirty_value;
        assert!(value >= v0 - 1e-12, "q={q}: {value} < {v0}");
        assert!(value - v0 <= 500.0 * q, "q={q}: {}", value - v0);
    }
    // The finite upper support is intentionally below the collateral cap for
    // a small but nonzero lot; the affine out-of-grid continuation must remain
    // continuous as that cap enters the support.
    let below_cap = price(0.20).dirty_value;
    let above_cap = price(0.21).dirty_value;
    assert!((above_cap - below_cap).abs() < 5.0);
    let capped_terms = w13_collateral(&[0.694], &[]);
    let capped = price_eb_rolling_window_pledge_delivery_with_tangents(
        &c,
        &m,
        &model,
        EbRollingPledgeClaim::LiveConvertible,
        &policy,
        &capped_terms,
        &[],
        &clauses,
        DeliverySpreads::default(),
        &cfg,
        &EbRollingPledgeTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!(capped.dirty_value >= 0.0);
}

#[test]
fn w14_k2_vwap_rolling_reset_streamed_pide_rebases_and_forward_tangents() {
    let mut raw = spec(365);
    let anchor = valuation().add_days(30);
    raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 50.0,
        upper_bound: Some(100.0),
        reset_price: 90.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-vwap-reset".into(),
    });
    let c = resolve(raw);
    let m = market(100.0, 0.2, 0.03, 0.0);
    let dates = [
        (2024, 1, 4),
        (2024, 1, 5),
        (2024, 1, 8),
        (2024, 1, 9),
        (2024, 1, 10),
        (2024, 1, 11),
        (2024, 1, 12),
        (2024, 1, 15),
        (2024, 1, 16),
        (2024, 1, 17),
        (2024, 1, 18),
        (2024, 1, 19),
        (2024, 1, 22),
        (2024, 1, 23),
        (2024, 1, 24),
        (2024, 1, 25),
        (2024, 1, 26),
        (2024, 1, 29),
        (2024, 1, 30),
        (2024, 1, 31),
    ]
    .map(|(y, m, d)| Date::from_ymd(y, m, d).unwrap());
    let slice_storage: Vec<Vec<CbVwapRollingVolumeSlice>> = dates
        .iter()
        .map(|date| {
            let day = (*date - valuation()) as f64 / 365.0;
            vec![CbVwapRollingVolumeSlice {
                start_time: (day - 1.0 / 365.0) + 0.1 / 365.0,
                end_time: (day - 1.0 / 365.0) + 0.2 / 365.0,
                volume_rate: 2.0,
            }]
        })
        .collect();
    let sessions = build_vwap_sessions(&dates, &slice_storage, None);
    let fixing = CbVwapRollingResetFixing {
        reset_index: 0,
        board_notice_date: valuation().add_days(1),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: anchor,
        },
        effective_date: anchor.add_days(1),
        sessions: &sessions,
        rebases: &[],
        audited_bps: 0.0,
        contractual_price_floor: 0.0,
        candidate: CbVwapRollingResetCandidate::AtFloor,
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval: CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
    };
    let delivery = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let problem = CbVwapRollingResetProblem {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&fixing),
    };
    let numerics = CbVwapRollingResetNumerics {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 9,
                time_steps: 4,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            ..Default::default()
        },
        positive_spot_bounds: (40.0, 160.0),
        volatility_cap: 0.5,
        numerator19_nodes: vec![0.0, 1_000.0, 4_000.0],
        numerator1_nodes: vec![0.0, 100.0, 400.0],
        strike_nodes: vec![50.0, 90.0, 100.0],
        frozen_floor_nodes: vec![0.0, 100.0, 200.0],
        projection: CbVwapRollingProjection::LinearInterp,
        poisson_tail_tolerance: 1e-10,
        max_uniformization_terms: 256,
        max_tangent_lanes: 16,
    };
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &numerics).unwrap();
    let request = CbVwapRollingResetTangentRequest {
        parameters: &[
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot),
            CbVwapRollingResetRiskParameter::InitialConversionPrice,
            CbVwapRollingResetRiskParameter::AuditedBps { fixing: 0 },
            CbVwapRollingResetRiskParameter::ContractualPriceFloor { fixing: 0 },
            CbVwapRollingResetRiskParameter::CandidateFraction { fixing: 0 },
            CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: 0 },
            CbVwapRollingResetRiskParameter::FutureVolumeScale {
                fixing: 0,
                session: 19,
            },
        ],
    };
    let report = price_cb_vwap_rolling_reset_with_tangents(&problem, &prepared, &request);
    let report = report.unwrap_or_else(|error| panic!("{error:?}"));
    assert!(report.dirty_value.is_finite());
    assert_eq!(report.sensitivities.len(), request.parameters.len());
    assert!(report.history_states >= 1);
    assert!(report.max_accumulator_moment_residual < 1e-13);
    assert!(report.max_mass_residual < 1e-13);
}

#[test]
fn w14_k2_vwap_rolling_reset_oracles() {
    let anchor = valuation().add_days(30);
    let dates = [
        (2024, 1, 4),
        (2024, 1, 5),
        (2024, 1, 8),
        (2024, 1, 9),
        (2024, 1, 10),
        (2024, 1, 11),
        (2024, 1, 12),
        (2024, 1, 15),
        (2024, 1, 16),
        (2024, 1, 17),
        (2024, 1, 18),
        (2024, 1, 19),
        (2024, 1, 22),
        (2024, 1, 23),
        (2024, 1, 24),
        (2024, 1, 25),
        (2024, 1, 26),
        (2024, 1, 29),
        (2024, 1, 30),
        (2024, 1, 31),
    ]
    .map(|(y, m, d)| Date::from_ymd(y, m, d).unwrap());
    let slices: Vec<Vec<CbVwapRollingVolumeSlice>> = dates
        .iter()
        .map(|date| {
            let day = (*date - valuation()) as f64 / 365.0;
            vec![CbVwapRollingVolumeSlice {
                start_time: day - 0.9 / 365.0,
                end_time: day - 0.8 / 365.0,
                volume_rate: 100.0,
            }]
        })
        .collect();
    let sessions = build_vwap_sessions(&dates, &slices, None);
    let price = |lower_bound: f64, audited_bps: f64, projection, partial: Option<&str>| {
        let mut raw = spec(365);
        if let Some(source_id) = partial {
            raw.corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date: raw.maturity_date,
                    fraction: 0.25,
                    source_id: source_id.into(),
                });
        }
        raw.conversion.initial_price = 10.0;
        raw.conversion.initial_ratio = 10.0;
        raw.resets.push(ResetRule {
            effective_date: anchor.add_days(1),
            lower_bound,
            upper_bound: Some(10.0),
            reset_price: 10.0,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w14-k2-oracle".into(),
        });
        let contract = resolve(raw);
        let market = market(10.0, 0.35, 0.0, 0.0);
        let fixing = CbVwapRollingResetFixing {
            reset_index: 0,
            board_notice_date: valuation().add_days(1),
            anchor: CbVwapRollingFixingAnchor::ContractualDate {
                fixing_date: anchor,
            },
            effective_date: anchor.add_days(1),
            sessions: &sessions,
            rebases: &[],
            audited_bps,
            contractual_price_floor: 0.0,
            candidate: CbVwapRollingResetCandidate::AtFloor,
            rounding: CbVwapRollingResetRounding::ContinuousModel,
            approval: CbVwapRollingResetApproval::Deterministic { approved: true },
        };
        let delivery = w7_policy(false);
        let clauses = DeliveryClauseConfig::default();
        let problem = CbVwapRollingResetProblem {
            contract: &contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&fixing),
        };
        let numerics = CbVwapRollingResetNumerics {
            pide: JumpAfvPideConfig {
                afv: AfvPdeConfig {
                    spot_nodes: 11,
                    time_steps: 8,
                    smoothing_width: 0.0,
                    future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                    ..Default::default()
                },
                ..Default::default()
            },
            positive_spot_bounds: (5.0, 15.0),
            volatility_cap: 0.8,
            numerator19_nodes: vec![0.0, 100.0, 300.0],
            numerator1_nodes: vec![0.0, 10.0, 30.0],
            strike_nodes: vec![4.0, 7.0, 10.0],
            frozen_floor_nodes: vec![0.0, 10.0, 20.0],
            projection,
            poisson_tail_tolerance: 1e-9,
            max_uniformization_terms: 128,
            max_tangent_lanes: 8,
        };
        let prepared = prepare_cb_vwap_rolling_reset(&problem, &numerics).unwrap();
        price_cb_vwap_rolling_reset_with_tangents(
            &problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let linear = CbVwapRollingProjection::LinearInterp;
    let partial = |source| price(10.0, 0.0, linear, Some(source)).dirty_value;
    assert_eq!(partial("partial"), partial("redemption"));
    let no_reset = price(10.0, 0.0, linear, None);
    let with_reset = price(4.0, 0.0, linear, None);
    let blocked = price(4.0, 15.0, linear, None);
    assert!(with_reset.dirty_value > no_reset.dirty_value + 2.0);
    assert!((blocked.dirty_value - no_reset.dirty_value).abs() < 1e-10);
    let cell_average = price(4.0, 0.0, CbVwapRollingProjection::CellAverage, None);
    assert!(cell_average.max_accumulator_moment_residual < 1e-13);
    assert!(cell_average.max_mass_residual < 1e-13);
}

#[test]
fn w14_k2_vwap_rolling_reset_frozen_prepared_all_tangent_fd_oracle() {
    use CbVwapRollingResetRiskParameter as P;

    let anchor = valuation().add_days(30);
    let dates = [
        (2023, 12, 26),
        (2023, 12, 27),
        (2023, 12, 28),
        (2023, 12, 29),
        (2024, 1, 2),
        (2024, 1, 4),
        (2024, 1, 5),
        (2024, 1, 8),
        (2024, 1, 9),
        (2024, 1, 10),
        (2024, 1, 11),
        (2024, 1, 12),
        (2024, 1, 15),
        (2024, 1, 16),
        (2024, 1, 17),
        (2024, 1, 18),
        (2024, 1, 19),
        (2024, 1, 22),
        (2024, 1, 23),
        (2024, 1, 24),
    ]
    .map(|(y, m, d)| Date::from_ymd(y, m, d).unwrap());
    let base_volumes: Vec<Vec<CbVwapRollingVolumeSlice>> = dates
        .iter()
        .enumerate()
        .map(|(i, date)| {
            if i < 5 {
                Vec::new()
            } else {
                let day = (*date - valuation()) as f64 / 365.0;
                vec![CbVwapRollingVolumeSlice {
                    start_time: day - 0.8 / 365.0,
                    end_time: day - 0.3 / 365.0,
                    volume_rate: 100.0,
                }]
            }
        })
        .collect();
    let base_realized: Vec<Option<CbVwapRollingRealizedSession>> = (0..20)
        .map(|i| {
            (i < 5).then_some(CbVwapRollingRealizedSession {
                turnover_amount: 100.0,
                traded_volume: 10.0,
            })
        })
        .collect();
    let numerics = CbVwapRollingResetNumerics {
        pide: JumpAfvPideConfig {
            max_jump_work: 2_000_000_000,
            afv: AfvPdeConfig {
                spot_nodes: 5,
                time_steps: 2,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            ..Default::default()
        },
        positive_spot_bounds: (5.0, 16.0),
        volatility_cap: 0.8,
        numerator19_nodes: vec![0.0, 250.0, 600.0, 900.0],
        numerator1_nodes: vec![0.0, 20.0, 60.0, 100.0],
        strike_nodes: vec![4.0, 8.0, 10.0, 12.0, 14.0],
        frozen_floor_nodes: vec![6.0, 10.0, 14.0, 18.0, 22.0],
        projection: CbVwapRollingProjection::LinearInterp,
        poisson_tail_tolerance: 1e-7,
        max_uniformization_terms: 64,
        max_tangent_lanes: 16,
    };
    let build_contract = |initial: f64| {
        let mut raw = spec(365);
        raw.conversion.initial_price = initial;
        raw.conversion.initial_ratio = 100.0 / initial;
        raw.resets.push(ResetRule {
            effective_date: anchor.add_days(2),
            lower_bound: 4.0,
            upper_bound: Some(initial),
            reset_price: initial,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w14-k2-fd".into(),
        });
        resolve(raw)
    };
    let base_contract = build_contract(11.3);
    let base_market = market(10.35, 0.35, 0.01, 0.0);
    let base_sessions = build_vwap_sessions(&dates, &base_volumes, Some(&base_realized));
    let base_fixing = CbVwapRollingResetFixing {
        reset_index: 0,
        board_notice_date: valuation().add_days(1),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: anchor,
        },
        effective_date: anchor.add_days(2),
        sessions: base_sessions.as_slice(),
        rebases: &[],
        audited_bps: 8.0,
        contractual_price_floor: 7.0,
        candidate: CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval: CbVwapRollingResetApproval::ExogenousProbability { probability: 0.60 },
    };
    let base_delivery = w7_policy(false);
    let base_clauses = DeliveryClauseConfig::default();
    let base_problem = CbVwapRollingResetProblem {
        contract: &base_contract,
        market: &base_market,
        jumps: None,
        delivery: &base_delivery,
        clauses: &base_clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&base_fixing),
    };
    let prepared = prepare_cb_vwap_rolling_reset(&base_problem, &numerics).unwrap();
    let parameters = [
        P::Rolling(CbRollingDeliveryRiskParameter::Spot),
        P::Rolling(CbRollingDeliveryRiskParameter::Market(
            JumpRiskParameter::FlatVolatility,
        )),
        P::Rolling(CbRollingDeliveryRiskParameter::Market(
            JumpRiskParameter::ParallelRate,
        )),
        P::InitialConversionPrice,
        P::AuditedBps { fixing: 0 },
        P::ContractualPriceFloor { fixing: 0 },
        P::CandidateFraction { fixing: 0 },
        P::ApprovalProbability { fixing: 0 },
        P::RealizedTurnover {
            fixing: 0,
            session: 0,
        },
        P::RealizedVolume {
            fixing: 0,
            session: 0,
        },
        P::FutureVolumeScale {
            fixing: 0,
            session: 19,
        },
    ];
    let base_report = price_cb_vwap_rolling_reset_with_tangents(
        &base_problem,
        &prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &parameters,
        },
    )
    .unwrap();
    let eval = |parameter: P, bump: f64| {
        let initial = if matches!(parameter, P::InitialConversionPrice) {
            11.3 + bump
        } else {
            11.3
        };
        let contract = build_contract(initial);
        let mut market = market(10.35, 0.35, 0.01, 0.0);
        match parameter {
            P::Rolling(CbRollingDeliveryRiskParameter::Spot) => {
                market.spot += bump;
                market.equity_surface.as_mut().unwrap().spot += bump;
            }
            P::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::FlatVolatility,
            )) => market.equity_surface.as_mut().unwrap().flat_volatility += bump,
            P::Rolling(CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate)) => {
                for (time, discount) in market
                    .discount_curve
                    .times
                    .iter()
                    .zip(&mut market.discount_curve.discounts)
                {
                    *discount *= (-bump * *time).exp();
                }
            }
            _ => {}
        }
        let mut realized = base_realized.clone();
        if matches!(parameter, P::RealizedTurnover { .. }) {
            realized[0].as_mut().unwrap().turnover_amount += bump;
        }
        if matches!(parameter, P::RealizedVolume { .. }) {
            realized[0].as_mut().unwrap().traded_volume += bump;
        }
        let mut volumes = base_volumes.clone();
        if matches!(parameter, P::FutureVolumeScale { .. }) {
            for slice in &mut volumes[19] {
                slice.volume_rate *= 1.0 + bump;
            }
        }
        let sessions = build_vwap_sessions(&dates, &volumes, Some(&realized));
        let fixing = CbVwapRollingResetFixing {
            reset_index: 0,
            board_notice_date: valuation().add_days(1),
            anchor: CbVwapRollingFixingAnchor::ContractualDate {
                fixing_date: anchor,
            },
            effective_date: anchor.add_days(2),
            sessions: sessions.as_slice(),
            rebases: &[],
            audited_bps: if matches!(parameter, P::AuditedBps { .. }) {
                8.0 + bump
            } else {
                8.0
            },
            contractual_price_floor: if matches!(parameter, P::ContractualPriceFloor { .. }) {
                7.0 + bump
            } else {
                7.0
            },
            candidate: CbVwapRollingResetCandidate::FractionOfCurrent {
                fraction: if matches!(parameter, P::CandidateFraction { .. }) {
                    0.85 + bump
                } else {
                    0.85
                },
            },
            rounding: CbVwapRollingResetRounding::ContinuousModel,
            approval: CbVwapRollingResetApproval::ExogenousProbability {
                probability: if matches!(parameter, P::ApprovalProbability { .. }) {
                    0.60 + bump
                } else {
                    0.60
                },
            },
        };
        let delivery = w7_policy(false);
        let clauses = DeliveryClauseConfig::default();
        let problem = CbVwapRollingResetProblem {
            contract: &contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&fixing),
        };
        let report = price_cb_vwap_rolling_reset_with_tangents(
            &problem,
            &prepared,
            &CbVwapRollingResetTangentRequest {
                parameters: std::slice::from_ref(&parameter),
            },
        )
        .unwrap();
        (report.dirty_value, report.cash_component)
    };
    let h = 1e-6;
    for (lane, parameter) in parameters.iter().copied().enumerate() {
        let plus = eval(parameter, h);
        let minus = eval(parameter, -h);
        let fd_dirty = (plus.0 - minus.0) / (2.0 * h);
        let fd_cash = (plus.1 - minus.1) / (2.0 * h);
        let sensitivity = &base_report.sensitivities[lane];
        assert_eq!(sensitivity.status, DeliveryDerivativeStatus::SmoothBranch);
        let ad_dirty = sensitivity.dirty_value.unwrap();
        let ad_cash = sensitivity.cash_component.unwrap();
        let dirty_residual = (ad_dirty - fd_dirty).abs();
        let cash_residual = (ad_cash - fd_cash).abs();
        assert!(
            dirty_residual < 5e-5 * (1.0 + fd_dirty.abs()),
            "{parameter:?} dirty AD={ad_dirty} FD={fd_dirty} residual={dirty_residual}"
        );
        assert!(
            cash_residual < 5e-5 * (1.0 + fd_cash.abs()),
            "{parameter:?} cash AD={ad_cash} FD={fd_cash} residual={cash_residual}"
        );
    }
}

fn w14_k2_calendar() -> ChinaExchangeCalendar {
    ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "wave2-weekdays".into(),
        venue: Venue::Sse,
        valid_from: valuation().add_days(-365),
        valid_to: valuation().add_days(365 * 8),
        release_date: valuation(),
        revision: 1,
        source: "test".into(),
    })
    .unwrap()
}

fn w14_k2_business_days_before(anchor: Date, count: usize) -> Vec<Date> {
    let calendar = w14_k2_calendar();
    let mut dates = Vec::with_capacity(count);
    let mut date = anchor.add_days(-1);
    while dates.len() < count {
        if calendar.is_business_day(date).unwrap() {
            dates.push(date);
        }
        date = date.add_days(-1);
    }
    dates.reverse();
    dates
}

fn w14_k2_business_days_after(start: Date, count: usize) -> Vec<Date> {
    let calendar = w14_k2_calendar();
    let mut dates = Vec::with_capacity(count);
    let mut date = start.add_days(1);
    while dates.len() < count {
        if calendar.is_business_day(date).unwrap() {
            dates.push(date);
        }
        date = date.add_days(1);
    }
    dates
}

#[test]
fn w14_k2_delayed_effective_approval_blend_linearity_and_floor_ratio_fd() {
    use CbVwapRollingResetRiskParameter as P;

    let anchor = valuation().add_days(30);
    let dates = w14_k2_business_days_before(anchor, 20);
    let volume_storage: Vec<Vec<CbVwapRollingVolumeSlice>> = dates
        .iter()
        .map(|date| {
            let day = (*date - valuation()) as f64 / 365.0;
            vec![CbVwapRollingVolumeSlice {
                start_time: day - 0.8 / 365.0,
                end_time: day - 0.3 / 365.0,
                volume_rate: 100.0,
            }]
        })
        .collect();
    let sessions = build_vwap_sessions(&dates, &volume_storage, None);

    let mut raw = spec(180);
    raw.conversion.window_start = valuation();
    raw.conversion.initial_price = 11.0;
    raw.conversion.initial_ratio = 100.0 / 11.0;
    raw.resets.push(ResetRule {
        effective_date: anchor.add_days(7),
        lower_bound: 4.0,
        upper_bound: Some(11.0),
        reset_price: 11.0,
        trigger: None,
        floor_ratio: Some(0.70),
        statutory_floor: None,
        source_id: "w14-k2-delayed-blend".into(),
    });
    let contract = resolve(raw.clone());
    let market = market(8.0, 0.20, 0.06, 0.0);
    let delivery = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let fixing_for_prepare = CbVwapRollingResetFixing {
        reset_index: 0,
        board_notice_date: valuation().add_days(1),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: anchor,
        },
        effective_date: anchor.add_days(7),
        sessions: &sessions,
        rebases: &[],
        audited_bps: 0.0,
        contractual_price_floor: 0.0,
        candidate: CbVwapRollingResetCandidate::AtFloor,
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval: CbVwapRollingResetApproval::ExogenousProbability { probability: 0.35 },
    };
    let numerics = CbVwapRollingResetNumerics {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 7,
                time_steps: 4,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            max_jump_work: 2_000_000_000,
            ..Default::default()
        },
        positive_spot_bounds: (5.0, 16.0),
        volatility_cap: 0.5,
        numerator19_nodes: vec![0.0, 100.0, 300.0],
        numerator1_nodes: vec![0.0, 10.0, 30.0],
        strike_nodes: vec![4.0, 7.0, 10.0, 12.0],
        frozen_floor_nodes: vec![0.0, 8.0, 16.0, 24.0],
        projection: CbVwapRollingProjection::LinearInterp,
        poisson_tail_tolerance: 1e-9,
        max_uniformization_terms: 128,
        max_tangent_lanes: 8,
    };
    let problem_for_prepare = CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&fixing_for_prepare),
    };
    let prepared = prepare_cb_vwap_rolling_reset(&problem_for_prepare, &numerics).unwrap();

    let eval_approval = |approval: CbVwapRollingResetApproval| {
        let fixing = CbVwapRollingResetFixing {
            approval,
            ..fixing_for_prepare
        };
        let problem = CbVwapRollingResetProblem {
            contract: &contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&fixing),
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &problem,
            &prepared,
            &CbVwapRollingResetTangentRequest {
                parameters: &[P::ApprovalProbability { fixing: 0 }],
            },
        )
        .unwrap()
    };
    let r0 = eval_approval(CbVwapRollingResetApproval::ExogenousProbability { probability: 0.0 });
    let r035 =
        eval_approval(CbVwapRollingResetApproval::ExogenousProbability { probability: 0.35 });
    let r1 = eval_approval(CbVwapRollingResetApproval::ExogenousProbability { probability: 1.0 });
    assert!((r035.dirty_value - (0.65 * r0.dirty_value + 0.35 * r1.dirty_value)).abs() < 1e-11);
    assert!(
        (r035.cash_component - (0.65 * r0.cash_component + 0.35 * r1.cash_component)).abs() < 1e-11
    );
    assert!(r1.dirty_value > r0.dirty_value + 0.5);
    assert!(
        (r035.sensitivities[0].dirty_value.unwrap() - (r1.dirty_value - r0.dirty_value)).abs()
            < 1e-10
    );
    assert!(
        (r035.sensitivities[0].cash_component.unwrap() - (r1.cash_component - r0.cash_component))
            .abs()
            < 1e-10
    );

    let mut fd_raw = raw.clone();
    fd_raw.resets[0].floor_ratio = Some(0.78);
    let fd_contract = resolve(fd_raw.clone());
    let fd_fixing = CbVwapRollingResetFixing {
        approval: CbVwapRollingResetApproval::Deterministic { approved: true },
        ..fixing_for_prepare
    };
    let fd_problem = CbVwapRollingResetProblem {
        contract: &fd_contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&fd_fixing),
    };
    let fd_prepared = prepare_cb_vwap_rolling_reset(&fd_problem, &numerics).unwrap();
    let fd_report = price_cb_vwap_rolling_reset_with_tangents(
        &fd_problem,
        &fd_prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::InitialConversionPrice],
        },
    )
    .unwrap();
    assert_eq!(
        fd_report.sensitivities[0].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
    let eval_initial = |initial_price: f64| {
        let mut bumped_raw = fd_raw.clone();
        bumped_raw.conversion.initial_price = initial_price;
        bumped_raw.conversion.initial_ratio = 100.0 / initial_price;
        let bumped_contract = resolve(bumped_raw);
        let problem = CbVwapRollingResetProblem {
            contract: &bumped_contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&fd_fixing),
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &problem,
            &fd_prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let h = 1e-6;
    let plus = eval_initial(11.0 + h);
    let minus = eval_initial(11.0 - h);
    let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
    let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
    let ad_dirty = fd_report.sensitivities[0].dirty_value.unwrap();
    let ad_cash = fd_report.sensitivities[0].cash_component.unwrap();
    assert!((ad_dirty - fd_dirty).abs() < 5e-5 * (1.0 + fd_dirty.abs()));
    assert!((ad_cash - fd_cash).abs() < 5e-5 * (1.0 + fd_cash.abs()));

    let mut triggered_raw = raw;
    triggered_raw.resets[0].trigger = Some(TriggerRule {
        threshold: 1.25,
        required_days: 1,
        window_days: 1,
        missing_policy: MissingObservationPolicy::Skip,
        direction: TriggerDirection::AtLeast,
    });
    let triggered_contract = resolve(triggered_raw);
    let triggered_fixing = CbVwapRollingResetFixing {
        approval: CbVwapRollingResetApproval::Deterministic { approved: false },
        ..fixing_for_prepare
    };
    let triggered_problem = CbVwapRollingResetProblem {
        contract: &triggered_contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&triggered_fixing),
    };
    let triggered_prepared = prepare_cb_vwap_rolling_reset(&triggered_problem, &numerics).unwrap();
    let triggered_report = price_cb_vwap_rolling_reset_with_tangents(
        &triggered_problem,
        &triggered_prepared,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();
    let no_trigger_fixing = CbVwapRollingResetFixing {
        approval: CbVwapRollingResetApproval::Deterministic { approved: false },
        ..fixing_for_prepare
    };
    let no_trigger_problem = CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&no_trigger_fixing),
    };
    let no_trigger_prepared =
        prepare_cb_vwap_rolling_reset(&no_trigger_problem, &numerics).unwrap();
    let no_trigger_report = price_cb_vwap_rolling_reset_with_tangents(
        &no_trigger_problem,
        &no_trigger_prepared,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();
    // Deterministic rejection is the unreset bond; a trigger must not change its
    // effective-date discounting path.
    assert!((triggered_report.dirty_value - no_trigger_report.dirty_value).abs() < 1e-10);
    assert!((triggered_report.cash_component - no_trigger_report.cash_component).abs() < 1e-10);
}

fn w14_k2_make_fixing<'a>(
    reset_index: usize,
    anchor: Date,
    effective_date: Date,
    sessions: &'a [CbVwapRollingSession<'a>],
    approval: CbVwapRollingResetApproval,
    candidate: CbVwapRollingResetCandidate,
) -> CbVwapRollingResetFixing<'a> {
    CbVwapRollingResetFixing {
        reset_index,
        board_notice_date: valuation().add_days(1),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: anchor,
        },
        effective_date,
        sessions,
        rebases: &[],
        audited_bps: 0.0,
        contractual_price_floor: 0.0,
        candidate,
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval,
    }
}

#[test]
fn w14_k2_two_cycle_non_overlapping_fixings_backward_induction_and_fd() {
    use CbVwapRollingResetRiskParameter as P;

    let anchor0 = valuation().add_days(29);
    let dates0 = w14_k2_business_days_before(anchor0, 20);
    let effective0 = anchor0.add_days(1);
    let dates1 = w14_k2_business_days_after(effective0, 20);
    let anchor1 = w14_k2_business_days_after(*dates1.last().unwrap(), 1)[0];
    let effective1 = anchor1.add_days(1);
    assert!(dates0.iter().all(|date| *date < anchor0));
    assert!(
        dates1
            .iter()
            .all(|date| *date > effective0 && *date < anchor1)
    );
    assert!(
        dates0
            .iter()
            .all(|date| dates1.binary_search(date).is_err())
    );

    let volumes0: Vec<Vec<CbVwapRollingVolumeSlice>> = dates0
        .iter()
        .map(|date| {
            let day = (*date - valuation()) as f64 / 365.0;
            vec![CbVwapRollingVolumeSlice {
                start_time: day - 0.8 / 365.0,
                end_time: day - 0.3 / 365.0,
                volume_rate: 100.0,
            }]
        })
        .collect();
    let volumes1: Vec<Vec<CbVwapRollingVolumeSlice>> = dates1
        .iter()
        .map(|date| {
            let day = (*date - valuation()) as f64 / 365.0;
            vec![CbVwapRollingVolumeSlice {
                start_time: day - 0.8 / 365.0,
                end_time: day - 0.3 / 365.0,
                volume_rate: 100.0,
            }]
        })
        .collect();
    let sessions0 = build_vwap_sessions(&dates0, &volumes0, None);
    let sessions1 = build_vwap_sessions(&dates1, &volumes1, None);

    let mut raw = spec(180);
    raw.conversion.window_start = valuation();
    raw.conversion.initial_price = 10.0;
    raw.conversion.initial_ratio = 10.0;
    raw.resets.extend([
        ResetRule {
            effective_date: effective0,
            lower_bound: 4.0,
            upper_bound: Some(20.0),
            reset_price: 10.0,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w14-k2-cycle-0".into(),
        },
        ResetRule {
            effective_date: effective1,
            lower_bound: 4.0,
            upper_bound: Some(20.0),
            reset_price: 10.0,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w14-k2-cycle-1".into(),
        },
    ]);
    let contract = resolve(raw.clone());
    let market = market(8.0, 0.50, 0.03, 0.0);
    let delivery = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let fixing0_false = w14_k2_make_fixing(
        0,
        anchor0,
        effective0,
        &sessions0,
        CbVwapRollingResetApproval::Deterministic { approved: false },
        CbVwapRollingResetCandidate::AtFloor,
    );
    let fixing1_false = w14_k2_make_fixing(
        1,
        anchor1,
        effective1,
        &sessions1,
        CbVwapRollingResetApproval::Deterministic { approved: false },
        CbVwapRollingResetCandidate::AtFloor,
    );
    let numerics = CbVwapRollingResetNumerics {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 5,
                time_steps: 4,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                ..Default::default()
            },
            max_jump_work: 2_000_000_000,
            ..Default::default()
        },
        positive_spot_bounds: (5.0, 16.0),
        volatility_cap: 0.5,
        numerator19_nodes: vec![0.0, 100.0, 300.0],
        numerator1_nodes: vec![0.0, 10.0, 30.0],
        strike_nodes: vec![4.0, 7.0, 10.0],
        frozen_floor_nodes: vec![0.0, 8.0, 16.0, 24.0],
        projection: CbVwapRollingProjection::LinearInterp,
        poisson_tail_tolerance: 1e-9,
        max_uniformization_terms: 128,
        max_tangent_lanes: 8,
    };
    let problem00 = CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[fixing0_false, fixing1_false],
    };
    let prepared_two = prepare_cb_vwap_rolling_reset(&problem00, &numerics).unwrap();
    let v_00 = price_cb_vwap_rolling_reset_with_tangents(
        &problem00,
        &prepared_two,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();

    let fixing0_false = w14_k2_make_fixing(
        0,
        anchor0,
        effective0,
        &sessions0,
        CbVwapRollingResetApproval::Deterministic { approved: false },
        CbVwapRollingResetCandidate::AtFloor,
    );
    let fixing1_true = w14_k2_make_fixing(
        1,
        anchor1,
        effective1,
        &sessions1,
        CbVwapRollingResetApproval::Deterministic { approved: true },
        CbVwapRollingResetCandidate::AtFloor,
    );
    let problem01 = CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[fixing0_false, fixing1_true],
    };
    let v_01 = price_cb_vwap_rolling_reset_with_tangents(
        &problem01,
        &prepared_two,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!(v_01.dirty_value > v_00.dirty_value + 1.0);

    let mut raw_only1 = raw.clone();
    raw_only1.resets.remove(0);
    let contract_only1 = resolve(raw_only1);
    let fixing_only1 = w14_k2_make_fixing(
        0,
        anchor1,
        effective1,
        &sessions1,
        CbVwapRollingResetApproval::Deterministic { approved: true },
        CbVwapRollingResetCandidate::AtFloor,
    );
    let problem_only1 = CbVwapRollingResetProblem {
        contract: &contract_only1,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&fixing_only1),
    };
    let prepared_only1 = prepare_cb_vwap_rolling_reset(&problem_only1, &numerics).unwrap();
    let v_only1 = price_cb_vwap_rolling_reset_with_tangents(
        &problem_only1,
        &prepared_only1,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!((v_01.dirty_value - v_only1.dirty_value).abs() < 1e-10);

    let numerics_half = CbVwapRollingResetNumerics {
        strike_nodes: vec![4.0, 6.0, 8.0, 10.0],
        ..numerics.clone()
    };
    let fixing0_half = w14_k2_make_fixing(
        0,
        anchor0,
        effective0,
        &sessions0,
        CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
    );
    let fixing1_half = w14_k2_make_fixing(
        1,
        anchor1,
        effective1,
        &sessions1,
        CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
    );
    let problem_half = CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[fixing0_half, fixing1_half],
    };
    let prepared_half = prepare_cb_vwap_rolling_reset(&problem_half, &numerics_half).unwrap();
    let v_half = price_cb_vwap_rolling_reset_with_tangents(
        &problem_half,
        &prepared_half,
        &CbVwapRollingResetTangentRequest {
            parameters: &[
                P::ApprovalProbability { fixing: 0 },
                P::ApprovalProbability { fixing: 1 },
                P::InitialConversionPrice,
            ],
        },
    )
    .unwrap();
    let v_half_initial = price_cb_vwap_rolling_reset_with_tangents(
        &problem_half,
        &prepared_half,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::InitialConversionPrice],
        },
    )
    .unwrap();
    assert!(v_half.dirty_value > v_00.dirty_value);

    let eval_half = |lane: P, bump: f64| {
        let mut bumped_raw = raw.clone();
        if lane == P::InitialConversionPrice {
            bumped_raw.conversion.initial_price += bump;
            bumped_raw.conversion.initial_ratio = 100.0 / bumped_raw.conversion.initial_price;
        }
        let bumped_contract = resolve(bumped_raw);
        let approval = |fixing: usize| {
            if lane == (P::ApprovalProbability { fixing }) {
                0.5 + bump
            } else {
                0.5
            }
        };
        let f0 = w14_k2_make_fixing(
            0,
            anchor0,
            effective0,
            &sessions0,
            CbVwapRollingResetApproval::ExogenousProbability {
                probability: approval(0),
            },
            CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
        );
        let f1 = w14_k2_make_fixing(
            1,
            anchor1,
            effective1,
            &sessions1,
            CbVwapRollingResetApproval::ExogenousProbability {
                probability: approval(1),
            },
            CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
        );
        let problem = CbVwapRollingResetProblem {
            contract: &bumped_contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: &[f0, f1],
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &problem,
            &prepared_half,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let h = 1e-6;
    for (lane, index) in [
        (P::ApprovalProbability { fixing: 0 }, 0usize),
        (P::ApprovalProbability { fixing: 1 }, 1usize),
    ] {
        let plus = eval_half(lane, h);
        let minus = eval_half(lane, -h);
        let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
        let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
        let sensitivity = &v_half.sensitivities[index];
        assert_eq!(sensitivity.status, DeliveryDerivativeStatus::SmoothBranch);
        assert!(sensitivity.dirty_value.is_some());
        assert!(sensitivity.cash_component.is_some());
        assert!(
            (sensitivity.dirty_value.unwrap() - fd_dirty).abs() < 1e-4 * (1.0 + fd_dirty.abs())
        );
        assert!(
            (sensitivity.cash_component.unwrap() - fd_cash).abs() < 1e-4 * (1.0 + fd_cash.abs())
        );
    }
    assert_eq!(
        v_half_initial.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
    assert_eq!(v_half_initial.sensitivities[0].dirty_value, None);
    assert_eq!(v_half_initial.sensitivities[0].cash_component, None);
    assert_eq!(
        v_half.sensitivities[2].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
    assert_eq!(v_half.sensitivities[2].dirty_value, None);
    assert_eq!(v_half.sensitivities[2].cash_component, None);
    assert_eq!(
        v_half.sensitivities[2].status,
        v_half_initial.sensitivities[0].status
    );
    assert_eq!(
        v_half.sensitivities[2].dirty_value,
        v_half_initial.sensitivities[0].dirty_value
    );
    assert_eq!(
        v_half.sensitivities[2].cash_component,
        v_half_initial.sensitivities[0].cash_component
    );

    let mut smooth_raw = raw.clone();
    smooth_raw.conversion.initial_price = 10.4;
    smooth_raw.conversion.initial_ratio = 100.0 / smooth_raw.conversion.initial_price;
    let smooth_contract = resolve(smooth_raw.clone());
    let smooth_numerics = CbVwapRollingResetNumerics {
        strike_nodes: vec![4.0, 6.0, 8.0, 10.0, 11.0],
        ..numerics.clone()
    };
    let smooth_fixing0 = w14_k2_make_fixing(
        0,
        anchor0,
        effective0,
        &sessions0,
        CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
    );
    let smooth_fixing1 = w14_k2_make_fixing(
        1,
        anchor1,
        effective1,
        &sessions1,
        CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
    );
    let smooth_problem = CbVwapRollingResetProblem {
        contract: &smooth_contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[smooth_fixing0, smooth_fixing1],
    };
    let smooth_prepared = prepare_cb_vwap_rolling_reset(&smooth_problem, &smooth_numerics).unwrap();
    let smooth_report = price_cb_vwap_rolling_reset_with_tangents(
        &smooth_problem,
        &smooth_prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::InitialConversionPrice],
        },
    )
    .unwrap();
    assert_eq!(
        smooth_report.sensitivities[0].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
    let eval_smooth = |bump: f64| {
        let mut bumped_raw = smooth_raw.clone();
        bumped_raw.conversion.initial_price += bump;
        bumped_raw.conversion.initial_ratio = 100.0 / bumped_raw.conversion.initial_price;
        let bumped_contract = resolve(bumped_raw);
        let f0 = w14_k2_make_fixing(
            0,
            anchor0,
            effective0,
            &sessions0,
            CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
            CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
        );
        let f1 = w14_k2_make_fixing(
            1,
            anchor1,
            effective1,
            &sessions1,
            CbVwapRollingResetApproval::ExogenousProbability { probability: 0.5 },
            CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
        );
        let bumped_problem = CbVwapRollingResetProblem {
            contract: &bumped_contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: &[f0, f1],
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &bumped_problem,
            &smooth_prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let plus = eval_smooth(h);
    let minus = eval_smooth(-h);
    let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
    let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
    assert!(
        (smooth_report.sensitivities[0].dirty_value.unwrap() - fd_dirty).abs()
            < 1e-4 * (1.0 + fd_dirty.abs())
    );
    assert!(
        (smooth_report.sensitivities[0].cash_component.unwrap() - fd_cash).abs()
            < 1e-4 * (1.0 + fd_cash.abs())
    );
}

#[test]
fn w14_k2_future_session_affine_rebases_invariance_and_tangent_fd() {
    use CbVwapRollingResetRiskParameter as P;

    let mut historical_dates = w14_k2_business_days_before(valuation().add_days(1), 5);
    let future_dates = w14_k2_business_days_after(valuation(), 15);
    historical_dates.extend(future_dates);
    let dates = historical_dates;
    let anchor = w14_k2_business_days_after(*dates.last().unwrap(), 1)[0];
    let rebase_date = dates[12];
    assert!(dates[11] < rebase_date && rebase_date <= dates[12]);
    assert!(dates[..5].iter().all(|date| *date <= valuation()));
    assert!(dates[5..].iter().all(|date| *date > valuation()));

    fn make_volumes(dates: &[Date], rate: f64) -> Vec<Vec<CbVwapRollingVolumeSlice>> {
        dates
            .iter()
            .enumerate()
            .map(|(i, date)| {
                if i < 5 || (i != 8 && i != 19) {
                    Vec::new()
                } else {
                    let day = (*date - valuation()) as f64 / 365.0;
                    vec![CbVwapRollingVolumeSlice {
                        start_time: day - 0.8 / 365.0,
                        end_time: day - 0.3 / 365.0,
                        volume_rate: rate,
                    }]
                }
            })
            .collect()
    }
    fn numerics(
        projection: CbVwapRollingProjection,
        numerator19_nodes: Vec<f64>,
    ) -> CbVwapRollingResetNumerics {
        CbVwapRollingResetNumerics {
            pide: JumpAfvPideConfig {
                afv: AfvPdeConfig {
                    spot_nodes: 5,
                    time_steps: 2,
                    smoothing_width: 0.0,
                    future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                    ..Default::default()
                },
                max_jump_work: 2_000_000_000,
                ..Default::default()
            },
            positive_spot_bounds: (4.0, 8.0),
            volatility_cap: 0.5,
            numerator19_nodes,
            numerator1_nodes: vec![0.0, 20.0, 60.0],
            strike_nodes: vec![4.0, 5.0, 6.0, 8.0, 10.0, 12.0],
            frozen_floor_nodes: vec![0.0, 4.0, 6.0, 8.0, 10.0, 14.0],
            projection,
            poisson_tail_tolerance: 1e-9,
            max_uniformization_terms: 32,
            max_tangent_lanes: 8,
        }
    }
    fn make_fixing<'a>(
        anchor: Date,
        effective_date: Date,
        sessions: &'a [CbVwapRollingSession<'a>],
        rebases: &'a [CbVwapRollingAffineRebase],
    ) -> CbVwapRollingResetFixing<'a> {
        CbVwapRollingResetFixing {
            reset_index: 0,
            board_notice_date: valuation().add_days(1),
            anchor: CbVwapRollingFixingAnchor::ContractualDate {
                fixing_date: anchor,
            },
            effective_date,
            sessions,
            rebases,
            audited_bps: 0.0,
            contractual_price_floor: 0.0,
            candidate: CbVwapRollingResetCandidate::AtFloor,
            rounding: CbVwapRollingResetRounding::ContinuousModel,
            approval: CbVwapRollingResetApproval::Deterministic { approved: true },
        }
    }

    let base_realized: Vec<Option<CbVwapRollingRealizedSession>> = (0..20)
        .map(|i| {
            (i < 5).then_some(CbVwapRollingRealizedSession {
                turnover_amount: 52.0,
                traded_volume: 10.0,
            })
        })
        .collect();
    let base_volumes = make_volumes(&dates, 100.0);
    let rebase = CbVwapRollingAffineRebase {
        effective_date: rebase_date,
        price_multiplier: 0.5,
        price_shift: 0.0,
        volume_multiplier: 2.0,
    };
    let mut raw = spec(180);
    raw.conversion.window_start = valuation();
    raw.conversion.initial_price = 5.5;
    raw.conversion.initial_ratio = 100.0 / 5.5;
    raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 4.0,
        upper_bound: Some(5.5),
        reset_price: 5.5,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-k2-affine-rebase".into(),
    });
    let contract = resolve(raw.clone());
    let base_market = market(5.15, 0.20, 0.03, 0.0);
    let delivery = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let volumes = base_volumes.clone();
    let realized = base_realized.clone();
    let sessions = build_vwap_sessions(&dates, &volumes, Some(&realized));
    let fixing = make_fixing(
        anchor,
        anchor.add_days(1),
        &sessions,
        std::slice::from_ref(&rebase),
    );
    let problem = CbVwapRollingResetProblem {
        contract: &contract,
        market: &base_market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&fixing),
    };
    let base_numerics = numerics(
        CbVwapRollingProjection::LinearInterp,
        vec![0.0, 200.0, 500.0, 800.0],
    );
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &base_numerics).unwrap();
    let parameters = [
        P::Rolling(CbRollingDeliveryRiskParameter::Spot),
        P::RealizedTurnover {
            fixing: 0,
            session: 0,
        },
        P::RealizedVolume {
            fixing: 0,
            session: 0,
        },
        P::FutureVolumeScale {
            fixing: 0,
            session: 8,
        },
        P::FutureVolumeScale {
            fixing: 0,
            session: 19,
        },
    ];
    let report = price_cb_vwap_rolling_reset_with_tangents(
        &problem,
        &prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &parameters,
        },
    )
    .unwrap();
    assert!(report.max_accumulator_moment_residual < 1e-13);
    assert!(report.max_mass_residual < 1e-13);

    let eval = |parameter: P, bump: f64| {
        let mut bumped_market = market(5.15, 0.20, 0.03, 0.0);
        if parameter == P::Rolling(CbRollingDeliveryRiskParameter::Spot) {
            bumped_market.spot += bump;
            bumped_market.equity_surface.as_mut().unwrap().spot += bump;
        }
        let mut bumped_realized = base_realized.clone();
        if matches!(parameter, P::RealizedTurnover { .. }) {
            bumped_realized[0].as_mut().unwrap().turnover_amount += bump;
        }
        if matches!(parameter, P::RealizedVolume { .. }) {
            bumped_realized[0].as_mut().unwrap().traded_volume += bump;
        }
        let mut bumped_volumes = base_volumes.clone();
        if let P::FutureVolumeScale { session: 8, .. } | P::FutureVolumeScale { session: 19, .. } =
            parameter
        {
            bumped_volumes[match parameter {
                P::FutureVolumeScale { session, .. } => session,
                _ => unreachable!(),
            }][0]
                .volume_rate *= 1.0 + bump;
        }
        let bumped_sessions = build_vwap_sessions(&dates, &bumped_volumes, Some(&bumped_realized));
        let bumped_fixing = make_fixing(
            anchor,
            anchor.add_days(1),
            &bumped_sessions,
            std::slice::from_ref(&rebase),
        );
        let bumped_problem = CbVwapRollingResetProblem {
            contract: &contract,
            market: &bumped_market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&bumped_fixing),
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &bumped_problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let h = 1e-6;
    for (lane, parameter) in parameters.iter().copied().enumerate() {
        let plus = eval(parameter, h);
        let minus = eval(parameter, -h);
        let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
        let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
        let sensitivity = &report.sensitivities[lane];
        assert_eq!(sensitivity.status, DeliveryDerivativeStatus::SmoothBranch);
        assert!(
            (sensitivity.dirty_value.unwrap() - fd_dirty).abs() < 5e-5 * (1.0 + fd_dirty.abs())
        );
        assert!(
            (sensitivity.cash_component.unwrap() - fd_cash).abs() < 5e-5 * (1.0 + fd_cash.abs())
        );
    }

    let shift_realized: Vec<Option<CbVwapRollingRealizedSession>> = (0..20)
        .map(|i| {
            (i < 5).then_some(CbVwapRollingRealizedSession {
                turnover_amount: 100.0,
                traded_volume: 10.0,
            })
        })
        .collect();
    let shift_volumes = make_volumes(&dates, 100.0);
    let price_with_shift = |price_shift: f64| {
        let rebase = CbVwapRollingAffineRebase {
            effective_date: rebase_date,
            price_multiplier: 1.0,
            price_shift,
            volume_multiplier: 1.0,
        };
        let mut shift_raw = spec(180);
        shift_raw.conversion.window_start = valuation();
        shift_raw.conversion.initial_price = 10.0;
        shift_raw.conversion.initial_ratio = 10.0;
        shift_raw.resets.push(ResetRule {
            effective_date: anchor.add_days(1),
            lower_bound: 4.0,
            upper_bound: Some(10.0),
            reset_price: 10.0,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w14-k2-cash-rebase".into(),
        });
        let shift_contract = resolve(shift_raw);
        let shift_sessions = build_vwap_sessions(&dates, &shift_volumes, Some(&shift_realized));
        let shift_fixing = make_fixing(
            anchor,
            anchor.add_days(1),
            &shift_sessions,
            std::slice::from_ref(&rebase),
        );
        let shift_market = market(8.0, 0.20, 0.03, 0.0);
        let shift_problem = CbVwapRollingResetProblem {
            contract: &shift_contract,
            market: &shift_market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&shift_fixing),
        };
        let shift_numerics = numerics(
            CbVwapRollingProjection::LinearInterp,
            vec![-100.0, 100.0, 400.0, 800.0],
        );
        let shift_prepared =
            prepare_cb_vwap_rolling_reset(&shift_problem, &shift_numerics).unwrap();
        price_cb_vwap_rolling_reset_with_tangents(
            &shift_problem,
            &shift_prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let zero_shift = price_with_shift(0.0);
    let lower_shift = price_with_shift(-0.6);
    assert!(lower_shift.dirty_value > zero_shift.dirty_value);

    let shift_rebase = CbVwapRollingAffineRebase {
        effective_date: rebase_date,
        price_multiplier: 1.0,
        price_shift: -0.6,
        volume_multiplier: 1.0,
    };
    let mut shift_raw = spec(180);
    shift_raw.conversion.window_start = valuation();
    shift_raw.conversion.initial_price = 10.0;
    shift_raw.conversion.initial_ratio = 10.0;
    shift_raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 4.0,
        upper_bound: Some(10.0),
        reset_price: 10.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-k2-cash-rebase".into(),
    });
    let shift_contract = resolve(shift_raw);
    let shift_sessions = build_vwap_sessions(&dates, &shift_volumes, Some(&shift_realized));
    let shift_fixing = make_fixing(
        anchor,
        anchor.add_days(1),
        &shift_sessions,
        std::slice::from_ref(&shift_rebase),
    );
    let shift_market = market(8.0, 0.20, 0.03, 0.0);
    let shift_problem = CbVwapRollingResetProblem {
        contract: &shift_contract,
        market: &shift_market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&shift_fixing),
    };
    let shift_numerics = numerics(
        CbVwapRollingProjection::LinearInterp,
        vec![-100.0, 100.0, 400.0, 800.0],
    );
    let shift_prepared = prepare_cb_vwap_rolling_reset(&shift_problem, &shift_numerics).unwrap();
    let shift_report = price_cb_vwap_rolling_reset_with_tangents(
        &shift_problem,
        &shift_prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::FutureVolumeScale {
                fixing: 0,
                session: 8,
            }],
        },
    )
    .unwrap();
    let eval_shift = |bump: f64| {
        let mut bumped_volumes = shift_volumes.clone();
        bumped_volumes[8][0].volume_rate *= 1.0 + bump;
        let bumped_sessions = build_vwap_sessions(&dates, &bumped_volumes, Some(&shift_realized));
        let bumped_fixing = make_fixing(
            anchor,
            anchor.add_days(1),
            &bumped_sessions,
            std::slice::from_ref(&shift_rebase),
        );
        let bumped_problem = CbVwapRollingResetProblem {
            contract: &shift_contract,
            market: &shift_market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&bumped_fixing),
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &bumped_problem,
            &shift_prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let plus = eval_shift(h);
    let minus = eval_shift(-h);
    let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
    let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
    assert_eq!(
        shift_report.sensitivities[0].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
    assert!(
        (shift_report.sensitivities[0].dirty_value.unwrap() - fd_dirty).abs()
            < 5e-5 * (1.0 + fd_dirty.abs())
    );
    assert!(
        (shift_report.sensitivities[0].cash_component.unwrap() - fd_cash).abs()
            < 5e-5 * (1.0 + fd_cash.abs())
    );
}

#[test]
fn w14_k2_non_nominal_ratio_multiplier_and_integer_share_knot_status() {
    use CbVwapRollingResetRiskParameter as P;

    let anchor = valuation().add_days(1);
    let dates = w14_k2_business_days_before(anchor, 20);
    let realized: Vec<Option<CbVwapRollingRealizedSession>> = (0..20)
        .map(|_| {
            Some(CbVwapRollingRealizedSession {
                turnover_amount: 60.0,
                traded_volume: 10.0,
            })
        })
        .collect();
    let volumes: Vec<Vec<CbVwapRollingVolumeSlice>> = (0..20).map(|_| Vec::new()).collect();
    let sessions = build_vwap_sessions(&dates, &volumes, Some(&realized));
    fn numerics() -> CbVwapRollingResetNumerics {
        CbVwapRollingResetNumerics {
            pide: JumpAfvPideConfig {
                afv: AfvPdeConfig {
                    spot_nodes: 5,
                    time_steps: 2,
                    smoothing_width: 0.0,
                    future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                    ..Default::default()
                },
                max_jump_work: 1_000_000_000,
                ..Default::default()
            },
            positive_spot_bounds: (8.0, 16.0),
            volatility_cap: 0.5,
            numerator19_nodes: vec![0.0, 10.0, 20.0],
            numerator1_nodes: vec![0.0, 10.0, 20.0],
            strike_nodes: vec![6.0, 8.0, 10.0, 12.0, 14.0],
            frozen_floor_nodes: vec![0.0, 8.0, 10.0, 14.0],
            projection: CbVwapRollingProjection::LinearInterp,
            poisson_tail_tolerance: 1e-8,
            max_uniformization_terms: 64,
            max_tangent_lanes: 4,
        }
    }
    fn fixing<'a>(
        anchor: Date,
        sessions: &'a [CbVwapRollingSession<'a>],
        contractual_price_floor: f64,
        candidate: CbVwapRollingResetCandidate,
    ) -> CbVwapRollingResetFixing<'a> {
        CbVwapRollingResetFixing {
            reset_index: 0,
            board_notice_date: valuation().add_days(-1),
            anchor: CbVwapRollingFixingAnchor::ContractualDate {
                fixing_date: anchor,
            },
            effective_date: anchor.add_days(1),
            sessions,
            rebases: &[],
            audited_bps: 0.0,
            contractual_price_floor,
            candidate,
            rounding: CbVwapRollingResetRounding::ContinuousModel,
            approval: CbVwapRollingResetApproval::ExogenousProbability { probability: 0.6 },
        }
    }
    let delivery = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();

    let mut raw = spec(90);
    raw.conversion.window_start = valuation();
    raw.conversion.initial_price = 11.3;
    raw.conversion.initial_ratio = 12.0;
    raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 4.0,
        upper_bound: Some(20.0),
        reset_price: 11.3,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-k2-nominal-ratio".into(),
    });
    let contract = resolve(raw.clone());
    let base_market = market(10.35, 0.20, 0.01, 0.0);
    let base_fixing = fixing(
        anchor,
        &sessions,
        0.0,
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.85 },
    );
    let problem = CbVwapRollingResetProblem {
        contract: &contract,
        market: &base_market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&base_fixing),
    };
    let base_numerics = numerics();
    let prepared = prepare_cb_vwap_rolling_reset(&problem, &base_numerics).unwrap();
    let parameters = [
        P::InitialConversionPrice,
        P::CandidateFraction { fixing: 0 },
    ];
    let report = price_cb_vwap_rolling_reset_with_tangents(
        &problem,
        &prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &parameters,
        },
    )
    .unwrap();
    let eval = |parameter: P, bump: f64| {
        let mut bumped_raw = raw.clone();
        if matches!(parameter, P::InitialConversionPrice) {
            bumped_raw.conversion.initial_price += bump;
        }
        let bumped_contract = resolve(bumped_raw);
        let candidate = if matches!(parameter, P::CandidateFraction { .. }) {
            0.85 + bump
        } else {
            0.85
        };
        let bumped_fixing = fixing(
            anchor,
            &sessions,
            0.0,
            CbVwapRollingResetCandidate::FractionOfCurrent {
                fraction: candidate,
            },
        );
        let bumped_problem = CbVwapRollingResetProblem {
            contract: &bumped_contract,
            market: &base_market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&bumped_fixing),
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &bumped_problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let h = 1e-6;
    for (lane, parameter) in parameters.iter().copied().enumerate() {
        let plus = eval(parameter, h);
        let minus = eval(parameter, -h);
        let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
        let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
        let sensitivity = &report.sensitivities[lane];
        assert_eq!(sensitivity.status, DeliveryDerivativeStatus::SmoothBranch);
        assert!(
            (sensitivity.dirty_value.unwrap() - fd_dirty).abs() < 5e-5 * (1.0 + fd_dirty.abs())
        );
        assert!(
            (sensitivity.cash_component.unwrap() - fd_cash).abs() < 5e-5 * (1.0 + fd_cash.abs())
        );
    }

    let mut smooth_raw = spec(30);
    smooth_raw.conversion.window_start = valuation();
    smooth_raw.conversion.initial_price = 11.0;
    smooth_raw.conversion.initial_ratio = 100.0 / 11.0;
    smooth_raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 4.0,
        upper_bound: Some(12.0),
        reset_price: 12.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-k2-share-knot".into(),
    });
    let smooth_contract = resolve(smooth_raw);
    let smooth_market = market(12.0, 0.2, 0.03, 0.0);
    let knot8_fixing = CbVwapRollingResetFixing {
        contractual_price_floor: 8.0,
        approval: CbVwapRollingResetApproval::Deterministic { approved: true },
        ..fixing(anchor, &sessions, 8.0, CbVwapRollingResetCandidate::AtFloor)
    };
    let smooth_problem = CbVwapRollingResetProblem {
        contract: &smooth_contract,
        market: &smooth_market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&knot8_fixing),
    };
    let smooth_numerics = numerics();
    let knot8_prepared = prepare_cb_vwap_rolling_reset(&smooth_problem, &smooth_numerics).unwrap();
    let knot8_report = price_cb_vwap_rolling_reset_with_tangents(
        &smooth_problem,
        &knot8_prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::ContractualPriceFloor { fixing: 0 }],
        },
    )
    .unwrap();
    assert_eq!(
        knot8_report.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
    assert_eq!(knot8_report.sensitivities[0].dirty_value, None);

    let smooth_fixing = CbVwapRollingResetFixing {
        contractual_price_floor: 8.5,
        ..fixing(anchor, &sessions, 8.5, CbVwapRollingResetCandidate::AtFloor)
    };
    let smooth_problem = CbVwapRollingResetProblem {
        contract: &smooth_contract,
        market: &smooth_market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&smooth_fixing),
    };
    let smooth_prepared = prepare_cb_vwap_rolling_reset(&smooth_problem, &smooth_numerics).unwrap();
    let smooth_report = price_cb_vwap_rolling_reset_with_tangents(
        &smooth_problem,
        &smooth_prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::ContractualPriceFloor { fixing: 0 }],
        },
    )
    .unwrap();
    assert_eq!(
        smooth_report.sensitivities[0].status,
        DeliveryDerivativeStatus::SmoothBranch
    );
    assert!(smooth_report.sensitivities[0].dirty_value.is_some());
    let eval_floor = |floor: f64| {
        let bumped_fixing = CbVwapRollingResetFixing {
            contractual_price_floor: floor,
            ..smooth_fixing
        };
        let bumped_problem = CbVwapRollingResetProblem {
            contract: &smooth_contract,
            market: &smooth_market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &[],
            fixings: std::slice::from_ref(&bumped_fixing),
        };
        price_cb_vwap_rolling_reset_with_tangents(
            &bumped_problem,
            &smooth_prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap()
    };
    let plus = eval_floor(8.5 + h);
    let minus = eval_floor(8.5 - h);
    let fd_dirty = (plus.dirty_value - minus.dirty_value) / (2.0 * h);
    let fd_cash = (plus.cash_component - minus.cash_component) / (2.0 * h);
    assert!(
        (smooth_report.sensitivities[0].dirty_value.unwrap() - fd_dirty).abs()
            < 5e-5 * (1.0 + fd_dirty.abs())
    );
    assert!(
        (smooth_report.sensitivities[0].cash_component.unwrap() - fd_cash).abs()
            < 5e-5 * (1.0 + fd_cash.abs())
    );

    let mut knot_raw = spec(30);
    knot_raw.conversion.window_start = valuation();
    knot_raw.conversion.initial_price = 11.0;
    knot_raw.conversion.initial_ratio = 100.0 / 11.0;
    knot_raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 4.0,
        upper_bound: Some(12.0),
        reset_price: 12.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-k2-share-knot".into(),
    });
    let knot_contract = resolve(knot_raw);
    let knot_market = market(13.0, 0.0, 0.0, 0.0);
    let knot_fixing = CbVwapRollingResetFixing {
        contractual_price_floor: 10.0,
        approval: CbVwapRollingResetApproval::Deterministic { approved: true },
        ..fixing(
            anchor,
            &sessions,
            10.0,
            CbVwapRollingResetCandidate::AtFloor,
        )
    };
    let knot_problem = CbVwapRollingResetProblem {
        contract: &knot_contract,
        market: &knot_market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: std::slice::from_ref(&knot_fixing),
    };
    let knot_numerics = numerics();
    let knot_prepared = prepare_cb_vwap_rolling_reset(&knot_problem, &knot_numerics).unwrap();
    let knot_report = price_cb_vwap_rolling_reset_with_tangents(
        &knot_problem,
        &knot_prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: &[P::ContractualPriceFloor { fixing: 0 }],
        },
    )
    .unwrap();
    assert_eq!(
        knot_report.sensitivities[0].status,
        DeliveryDerivativeStatus::InterpolationKnot
    );
    assert_eq!(knot_report.sensitivities[0].dirty_value, None);
}

#[test]
fn w14_k2_date_events_and_no_reset_parity_with_rolling_delivery() {
    use CbVwapRollingResetRiskParameter as P;

    let maturity = valuation().add_days(90);
    let anchor = valuation().add_days(1);
    let dates = w14_k2_business_days_before(anchor, 20);
    let realized: Vec<Option<CbVwapRollingRealizedSession>> = (0..20)
        .map(|_| {
            Some(CbVwapRollingRealizedSession {
                turnover_amount: 1_000.0,
                traded_volume: 10.0,
            })
        })
        .collect();
    // All twenty fixing sessions are historical, so no future volume rates are released (zero).
    let volumes: Vec<Vec<CbVwapRollingVolumeSlice>> = (0..20).map(|_| Vec::new()).collect();
    let sessions = build_vwap_sessions(&dates, &volumes, Some(&realized));
    let observation_sessions = [
        CbRollingObservationSession {
            date: valuation().add_days(1),
            status: ObservationStatus::Suspended,
        },
        CbRollingObservationSession {
            date: valuation().add_days(2),
            status: ObservationStatus::Traded,
        },
    ];

    let mut raw = spec(90);
    raw.maturity_date = maturity;
    raw.conversion.window_start = valuation().add_days(10);
    raw.conversion.window_end = maturity;
    raw.conversion.initial_price = 100.0;
    raw.conversion.initial_ratio = 1.0;
    w8_coupon(&mut raw, valuation().add_days(45));
    raw.issuer_calls.push(IssuerCallWindow {
        start_date: valuation().add_days(20),
        end_date: maturity,
        price: 102.0,
        notice_days: 0,
        hard_protection_until: None,
        trigger: Some(TriggerRule {
            window_days: 5,
            required_days: 3,
            threshold: 1.25,
            direction: TriggerDirection::AtLeast,
            missing_policy: MissingObservationPolicy::Skip,
        }),
        clean_price: false,
        call_waivers: vec![],
    });
    raw.resets.push(ResetRule {
        effective_date: anchor.add_days(1),
        lower_bound: 100.0,
        upper_bound: Some(100.0),
        reset_price: 100.0,
        trigger: None,
        floor_ratio: None,
        statutory_floor: None,
        source_id: "w14-k2-date-events".into(),
    });
    raw.conversion.fractional_cash_in_lieu = true;
    let contract = resolve(raw);
    let market = market(100.0, 0.0, 0.03, 0.0);
    let delivery = w7_policy(false);
    let clauses = DeliveryClauseConfig::default();
    let fixing = CbVwapRollingResetFixing {
        reset_index: 0,
        board_notice_date: valuation().add_days(-1),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: anchor,
        },
        effective_date: anchor.add_days(1),
        sessions: &sessions,
        rebases: &[],
        audited_bps: 0.0,
        contractual_price_floor: 0.0,
        candidate: CbVwapRollingResetCandidate::AtFloor,
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval: CbVwapRollingResetApproval::Deterministic { approved: false },
    };
    let make_vwap_numerics = |projection| CbVwapRollingResetNumerics {
        pide: JumpAfvPideConfig {
            afv: AfvPdeConfig {
                spot_nodes: 11,
                time_steps: 8,
                smoothing_width: 0.0,
                future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                max_working_cells: 80_000_000,
                ..Default::default()
            },
            max_jump_work: 2_000_000_000,
            ..Default::default()
        },
        positive_spot_bounds: (50.0, 160.0),
        volatility_cap: 0.0,
        numerator19_nodes: vec![0.0, 10.0],
        numerator1_nodes: vec![0.0, 10.0],
        strike_nodes: vec![90.0, 100.0],
        frozen_floor_nodes: vec![0.0, 100.0, 200.0],
        projection,
        poisson_tail_tolerance: 1e-6,
        max_uniformization_terms: 16,
        max_tangent_lanes: 8,
    };
    for (projection, subgrid) in [
        (
            CbVwapRollingProjection::LinearInterp,
            CbRollingSubgrid::HardNodes,
        ),
        (
            CbVwapRollingProjection::CellAverage,
            CbRollingSubgrid::CellAverage,
        ),
    ] {
        let vwap_numerics = make_vwap_numerics(projection);
        let vwap_problem = CbVwapRollingResetProblem {
            contract: &contract,
            market: &market,
            jumps: None,
            delivery: &delivery,
            clauses: &clauses,
            spreads: DeliverySpreads::default(),
            future_sessions: &observation_sessions,
            fixings: std::slice::from_ref(&fixing),
        };
        let prepared = prepare_cb_vwap_rolling_reset(&vwap_problem, &vwap_numerics).unwrap();
        let vwap = price_cb_vwap_rolling_reset_with_tangents(
            &vwap_problem,
            &prepared,
            &CbVwapRollingResetTangentRequest { parameters: &[] },
        )
        .unwrap();
        let vwap_initial_price = price_cb_vwap_rolling_reset_with_tangents(
            &vwap_problem,
            &prepared,
            &CbVwapRollingResetTangentRequest {
                parameters: &[P::InitialConversionPrice],
            },
        )
        .unwrap();
        assert!((vwap.dirty_value - vwap_initial_price.dirty_value).abs() < 1e-15);
        assert!((vwap.cash_component - vwap_initial_price.cash_component).abs() < 1e-15);
        let rolling_config = CbRollingDeliveryPideConfig {
            pide: vwap_numerics.pide,
            positive_spot_bounds: (50.0, 160.0),
            volatility_cap: 0.5,
            subgrid,
        };
        let rolling = price_cb_rolling_window_jump_delivery_with_sessions_and_tangents(
            &contract,
            &market,
            None,
            &delivery,
            &clauses,
            DeliverySpreads::default(),
            &rolling_config,
            &observation_sessions,
            &CbRollingDeliveryTangentRequest { parameters: &[] },
        )
        .unwrap();
        assert!((vwap.dirty_value - rolling.valuation.model_price).abs() < 1e-6);
        assert!((vwap.cash_component - rolling.valuation.bond_floor).abs() < 1e-6);
    }
}

#[test]
fn w16_suspended_close_uses_exchange_reference_not_last_numerical_substep() {
    let c = resolve(spec(2));
    let m = market(200.0, 0.3, 0.1, 0.0);
    let prices: Vec<_> = [365, 730]
        .into_iter()
        .map(|steps_per_year| {
            price_lsmc_cb(
                &c,
                &m,
                &LsmcConfig {
                    num_paths: 64,
                    steps_per_year,
                    daily_suspension_probability: Some(1.0 - f64::EPSILON),
                    ..Default::default()
                },
            )
            .unwrap()
            .total_price
        })
        .collect();
    let expected = 200.0 * (-0.1_f64 * 2.0 / 365.0).exp();
    for price in prices {
        assert!((price - expected).abs() < 1e-9, "{price} != {expected}");
    }
}

#[test]
fn w16_suspended_sessions_apply_ex_actions_once_and_keep_discounts() {
    let mut s = spec(5);
    s.corporate_actions = vec![
        CorporateAction::Dividend {
            ex_date: valuation().add_days(1),
            amount_per_share: 10.0,
            source_id: "dividend".into(),
        },
        CorporateAction::BonusOrSplit {
            effective_date: valuation().add_days(1),
            factor: 2.0,
            source_id: "split".into(),
        },
    ];
    let c = resolve(s);
    let mut m = market(200.0, 0.3, 0.1, 0.0);
    // Saturday is an ex-date substep inside the session ending at Monday's close.
    m.dividends = vec![DiscreteDividend {
        date: valuation().add_days(3),
        amount: 5.0,
    }];
    let expected = (100.0 / 45.0) * 90.0 * (-0.1_f64 * 5.0 / 365.0).exp();
    for steps_per_year in [365, 730] {
        let config = LsmcConfig {
            num_paths: 16,
            steps_per_year,
            daily_suspension_probability: Some(1.0 - f64::EPSILON),
            ..Default::default()
        };
        for jdcev in [
            None,
            Some(JdcevParams {
                cev_exponent: 0.4,
                reference_spot: 200.0,
                ..Default::default()
            }),
        ] {
            let price = price_lsmc_cb(&c, &m, &LsmcConfig { jdcev, ..config })
                .unwrap()
                .total_price;
            assert!((price - expected).abs() < 1e-9, "{price} != {expected}");
        }
        let price = price_hybrid_amc_cb(
            &c,
            &m,
            &HwHazardCbModel {
                rate_volatility: 0.0,
                hazard_log_volatility: 0.0,
                ..Default::default()
            },
            None,
            &config,
        )
        .unwrap()
        .total_price;
        assert!((price - expected).abs() < 1e-9, "{price} != {expected}");
    }
}

#[test]
fn w16_suspension_then_limited_session_is_substep_invariant() {
    let mut s = spec(2);
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: valuation().add_days(1),
        factor: 2.0,
        source_id: "split".into(),
    });
    let c = resolve(s);
    let seed = 2;
    let rng = ql_math::PhiloxRng::new(seed);
    // Both antithetic paths halt on Thursday and resume on Friday.
    assert!(rng.uniform4(0, 0xC001)[3] < 0.5);
    assert!(rng.uniform4(0, 0xC002)[3] > 0.5);
    let dt: f64 = 1.0 / 365.0;
    let limit: f64 = 0.03;
    let discount = (-0.1 * 2.0 * dt).exp();
    // The first two bridge coordinates fix both closes on either time grid.
    let [terminal_z, midpoint_z] = [2, 3].map(|prime| {
        let dimension = prime - 1;
        let digit = 1 + (rng.uniform4(1, dimension)[1] * (prime - 1) as f64) as u32;
        let uniform = (digit as f64 / prime as f64 + rng.uniform4(0, dimension)[0]).fract();
        ql_math::inv_norm_cdf_f64(uniform)
    });
    for sigma in [0.0, 0.3] {
        let mut m = market(200.0, sigma, 0.1, 0.0);
        m.dividends = vec![DiscreteDividend {
            date: valuation().add_days(1),
            amount: 10.0,
        }];
        for jdcev in [None, Some(JdcevParams::default())] {
            let prices = [365, 730].map(|steps_per_year| {
                price_lsmc_cb(
                    &c,
                    &m,
                    &LsmcConfig {
                        num_paths: 2,
                        steps_per_year,
                        seed,
                        jdcev,
                        sampling_method: LsmcSamplingMethod::HaltonBrownianBridge,
                        daily_suspension_probability: Some(0.5),
                        daily_stock_price_limit_pct: Some(limit),
                        ..Default::default()
                    },
                )
                .unwrap()
                .total_price
            });
            assert!((prices[0] - prices[1]).abs() < 1e-10, "{prices:?}");
            if sigma == 0.0 {
                let expected = 190.0 * (-0.1 * dt).exp();
                assert!((prices[0] - expected).abs() < 1e-9);
            } else {
                // Infer the adjusted mean from this interior antithetic pair, then
                // verify its clipped first moment uses only the resumed session.
                let shock = sigma * (0.5 * dt).sqrt() * (terminal_z - midpoint_z);
                let mean = (prices[0] / (190.0 * discount * shock.cosh())).ln();
                for sign in [-1.0, 1.0] {
                    assert!((1.0 - limit..1.0 + limit).contains(&(mean + sign * shock).exp()));
                }
                let sd = sigma * dt.sqrt();
                let lo = ((1.0 - limit).ln() - mean) / sd;
                let hi = ((1.0 + limit).ln() - mean) / sd;
                let moment = (1.0 - limit) * ql_math::norm_cdf(lo)
                    + (1.0 + limit) * ql_math::norm_cdf(-hi)
                    + (mean + 0.5 * sd * sd).exp()
                        * (ql_math::norm_cdf(hi - sd) - ql_math::norm_cdf(lo - sd));
                assert!((moment - (0.1 * dt).exp()).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn w16_ordinary_ift_exposes_lane_specific_encountered_ties() {
    let c = resolve(spec(2));
    let m = market(100.0, 0.0, 0.0, 0.0);
    let (_, ties) = price_afv_pde_with_ift_diagnostics(
        &c,
        &m,
        &AfvPdeConfig {
            spot_nodes: 17,
            time_steps: 2,
            smoothing_width: 0.0,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!(ties[0]);
    assert!(!ties[4]);
}

#[test]
fn w17_peclet_equality_marks_rate_lane_without_changing_primal() {
    // dx = 2 * log_half_width / (spot_nodes - 1) = 0.25. With sigma=.2,
    // choose r so mu = r - sigma²/2 = sigma²/dx, hence |advection|=diffusion.
    let c = resolve(spec(2));
    let m = market(100.0, 0.2, 0.18, 0.0);
    let config = AfvPdeConfig {
        spot_nodes: 17,
        time_steps: 2,
        log_half_width: 2.0,
        smoothing_width: 0.0,
        ..Default::default()
    };
    let primal = price_afv_pde(&c, &m, &config, &diagnostics()).unwrap();
    let (ift, ties) = price_afv_pde_with_ift_diagnostics(&c, &m, &config, &diagnostics()).unwrap();
    assert_eq!(ift.pde_result, primal);
    assert!(
        ties[2],
        "rate lane should be unavailable at Peclet equality"
    );
}

#[test]
fn tree_strategies_match_risk_neutral_moments_and_converge_to_black_scholes() {
    let rate = 0.08_f64;
    let sigma = 0.30_f64;
    let dt = 0.05_f64;
    let m = (rate * dt).exp();
    let v = (sigma * sigma * dt).exp();

    // 1. Moment verification for CRR, Jarrow-Rudd, Trigeorgis, and Tian.
    let (u_crr, d_crr, p_crr) = TfTreeStrategy::CoxRossRubinstein.step_parameters(rate, sigma, dt);
    let (u_jr, d_jr, p_jr) = TfTreeStrategy::JarrowRudd.step_parameters(rate, sigma, dt);
    let (u_tr, d_tr, p_tr) = TfTreeStrategy::Trigeorgis.step_parameters(rate, sigma, dt);
    let (u_ti, d_ti, p_ti) = TfTreeStrategy::Tian.step_parameters(rate, sigma, dt);

    // Trigeorgis must use true log-space dx = sqrt(sigma^2 dt + nu^2 dt^2), distinct from CRR.
    let nu = rate - 0.5 * sigma * sigma;
    let dx_expected = (sigma * sigma * dt + nu * nu * dt * dt).sqrt();
    assert!((u_tr.ln() - dx_expected).abs() < 1e-14);
    assert!((d_tr.ln() + dx_expected).abs() < 1e-14);
    assert!((u_tr - u_crr).abs() > 1e-6);

    // Jarrow-Rudd includes drift (r - 0.5 sigma^2) dt so p is ~0.5 independent of rate.
    let expected_u_jr = (nu * dt + sigma * dt.sqrt()).exp();
    let expected_d_jr = (nu * dt - sigma * dt.sqrt()).exp();
    assert!((u_jr - expected_u_jr).abs() < 1e-14);
    assert!((d_jr - expected_d_jr).abs() < 1e-14);
    assert!((p_jr - 0.5).abs() < 1e-4);
    let (_, _, p_jr_hi_rate) = TfTreeStrategy::JarrowRudd.step_parameters(0.15, sigma, dt);
    assert!((p_jr - p_jr_hi_rate).abs() < 1e-14);

    // Tian matches 1st, 2nd, AND 3rd risk-neutral moments exactly and has asymmetric u * d = M^2 v^2.
    assert!((u_ti * d_ti - m * m * v * v).abs() < 1e-13);
    assert!((p_ti * u_ti + (1.0 - p_ti) * d_ti - m).abs() < 1e-14);
    assert!((p_ti * u_ti * u_ti + (1.0 - p_ti) * d_ti * d_ti - m * m * v).abs() < 1e-13);
    assert!(
        (p_ti * u_ti.powi(3) + (1.0 - p_ti) * d_ti.powi(3) - m.powi(3) * v.powi(3)).abs() < 1e-13
    );
    // Multi-step Tian node_spot_with_rate equals S_0 * u^j * d^(n-j), not S_0 * u^(2j-n).
    let s_tian = TfTreeStrategy::Tian.node_spot_with_rate(100.0, rate, sigma, 4.0 * dt, 4, 2);
    assert!((s_tian - 100.0 * u_ti.powi(2) * d_ti.powi(2)).abs() < 1e-11);

    // All four strategies match 1st moment exactly and 2nd moment to O(dt^2).
    for (u, d, p) in [
        (u_crr, d_crr, p_crr),
        (u_jr, d_jr, p_jr),
        (u_tr, d_tr, p_tr),
        (u_ti, d_ti, p_ti),
    ] {
        assert!((p * u + (1.0 - p) * d - m).abs() < 1e-13);
        assert!((p * u * u + (1.0 - p) * d * d - m * m * v).abs() < 5e-4);
    }

    // 2. All four strategies converge to exact Black-Scholes in the pure European conversion limit.
    let mut s = spec(365);
    s.conversion.window_start = s.maturity_date;
    let contract = resolve(s);
    let spot = 105.0;
    let r = 0.04;
    let q = 0.015;
    let vol = 0.28;
    let mkt = market(spot, vol, r, q);
    let bs_call = ql_vol::black_scholes_price(spot, 100.0, vol, 1.0, r, q, true);
    let exact_bs_cb = 100.0 * (-r).exp() + bs_call;

    for strategy in [
        TfTreeStrategy::CoxRossRubinstein,
        TfTreeStrategy::JarrowRudd,
        TfTreeStrategy::Trigeorgis,
        TfTreeStrategy::Tian,
    ] {
        let res = price_tf_lattice(
            &contract,
            &mkt,
            &TfLatticeConfig {
                strategy,
                steps_per_year: 200,
                max_steps: 400,
                include_convergence: false,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        assert!(
            (res.total_price - exact_bs_cb).abs() < 0.05,
            "{strategy:?} failed Black-Scholes convergence: got {} vs exact {exact_bs_cb}",
            res.total_price
        );
    }
}

fn deterministic_cb_values(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    mandatory_terms: Option<MandatoryConversionTerms>,
) -> ([f64; 7], f64) {
    let d = diagnostics();
    let enable_extended_clauses = c.spec.spec.make_whole.is_some();
    let afv = price_afv_pde_with_ift_greeks(
        c,
        m,
        &AfvPdeConfig {
            enable_extended_clauses,
            mandatory_terms,
            smoothing_width: 0.,
            spot_nodes: 41,
            time_steps: 8,
            ..Default::default()
        },
        &d,
    )
    .unwrap();
    let prices = [
        afv.pde_result.total_price,
        price_tf_lattice(
            c,
            m,
            &TfLatticeConfig {
                enable_extended_clauses,
                mandatory_terms,
                include_convergence: false,
                ..Default::default()
            },
            &d,
        )
        .unwrap()
        .total_price,
        price_willow_tree_cb(
            c,
            m,
            &WillowTreeConfig {
                mandatory_terms,
                ..Default::default()
            },
            &d,
        )
        .unwrap()
        .total_price,
        price_ctmc_cb(
            c,
            m,
            &CtmcConfig {
                enable_extended_clauses,
                mandatory_terms,
                state_count: 41,
                time_steps: 8,
                ..Default::default()
            },
            &d,
        )
        .unwrap()
        .total_price,
        price_two_factor_cb(
            c,
            m,
            &TwoFactorCbConfig {
                mandatory_terms,
                rate_volatility: 0.,
                time_steps: 8,
                ..Default::default()
            },
        )
        .unwrap()
        .report
        .total_price,
        price_heston_stochastic_vol_cb(
            c,
            m,
            &HestonCbConfig {
                mandatory_terms,
                vol_of_vol_xi: 0.,
                long_run_variance_theta: 1e-14,
                time_steps: 8,
                ..Default::default()
            },
        )
        .unwrap()
        .report
        .total_price,
        price_lsmc_cb(
            c,
            m,
            &LsmcConfig {
                enable_extended_clauses,
                mandatory_terms,
                num_paths: 8,
                ..Default::default()
            },
        )
        .unwrap()
        .total_price,
    ];
    (prices, afv.delta)
}

#[test]
fn make_whole_only_enhances_a_voluntary_election() {
    let m = market(140., 0., 0., 0.);
    for explicit in [false, true] {
        for days in [7, 14] {
            let when = valuation().add_days(days);
            for early in [false, true] {
                let mut s = spec(14);
                s.conversion.window_start = valuation();
                let election = if early { valuation() } else { when };
                s.make_whole = Some(MakeWholeRule {
                    effective_date: election,
                    knots: vec![MakeWholeKnot {
                        remaining_years: f64::from(s.maturity_date - election) / 365.,
                        additional_ratio: 0.2,
                    }],
                    interpolation: InterpolationPolicy::Linear,
                    extrapolation: ExtrapolationPolicy::Reject,
                    ratio_cap: None,
                    source_id: "extra".into(),
                });
                if explicit {
                    s.conversion.mandatory_conversion_date = Some(when);
                }
                let maturity = if explicit { when } else { s.maturity_date };
                w8_coupon(&mut s, maturity);
                s.holder_puts
                    .push(common::holder_put(maturity, maturity, 200., false, None));
                let c = resolve(s);
                let terms = Some(MandatoryConversionTerms::Percs { cap_price: 80. });
                let (prices, delta) = deterministic_cb_values(&c, &m, terms);
                // No voluntary election in this capped payoff. The coupon survives.
                assert!(prices.iter().all(|p| (p - 81.).abs() < 1e-8), "{prices:?}");
                assert!(delta.abs() < 1e-9, "{delta}");
                if explicit {
                    let (prices, delta) = deterministic_cb_values(&c, &m, None);
                    // An earlier election forfeits the coupon and adds 0.2 shares.
                    let (expected, slope) = if early { (168., 1.2) } else { (141., 1.) };
                    assert!(
                        prices.iter().all(|p| (p - expected).abs() < 1e-8),
                        "{prices:?}"
                    );
                    assert!((delta - slope).abs() < 1e-9, "{delta}");
                }
            }
        }
    }
}

#[test]
fn ex_dividend_stock_jumps_use_market_totals_and_keep_contractual_terms() {
    let d = diagnostics();
    let lsmc = LsmcConfig {
        num_paths: 8,
        ..Default::default()
    };
    for days in [7, 14] {
        let date = valuation().add_days(days);
        for embedded in [true, false] {
            let mut s = spec(14);
            s.corporate_actions.push(if embedded {
                CorporateAction::EquityDistribution {
                    ex_date: date,
                    cash_dividend_per_share: 10.,
                    bonus_share_rate: 0.1,
                    new_share_rate: 0.,
                    new_share_price: 5.,
                    source_id: "cash".into(),
                }
            } else {
                CorporateAction::Dividend {
                    ex_date: date,
                    amount_per_share: 10.,
                    source_id: "cash".into(),
                }
            });
            let c = resolve(s);
            for cash in [None, Some(10.), Some(5.), Some(15.)] {
                let mut m = market(200., 0., 0., 0.);
                if let Some(amount) = cash {
                    m.dividends.push(DiscreteDividend { date, amount });
                }
                // K adjusts by the contractual amount in both cases. The
                // distribution's embedded cash precedes the bonus shares.
                let quote: f64 = cash.unwrap_or(10.);
                let (stock, strike, split) = if embedded {
                    (190. / 1.1 - (quote - 10.).max(0.), 81.8182, 1.1)
                } else {
                    (200. - quote, 90., 1.)
                };
                let expected = 100. * stock / strike;
                let slope = 100. / strike / split;
                let (prices, delta) = deterministic_cb_values(&c, &m, None);
                assert!(
                    prices.iter().all(|p| (p - expected).abs() < 1e-8),
                    "embedded={embedded}, day={days}, cash={cash:?}, expected={expected}, prices={prices:?}"
                );
                let greeks = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &lsmc, &d).unwrap();
                for actual in [delta, greeks.pathwise_delta, greeks.bump_delta] {
                    assert!((actual - slope).abs() < 1e-10, "{actual} vs {slope}");
                }
                if embedded && quote < 10. {
                    assert!(matches!(
                        price_tf_lattice(
                            &c,
                            &m,
                            &TfLatticeConfig {
                                dividend_policy: DiscreteDividendPolicy::StrictReject,
                                ..Default::default()
                            },
                            &d
                        ),
                        Err(CbPricingError::UnsupportedClause(_))
                    ));
                    assert!(
                        price_cb_with_conversion_delivery_policy(
                            &c,
                            &m,
                            None,
                            &w8_config(),
                            &w7_policy(false),
                        )
                        .is_err()
                    );
                }
            }
        }
    }
}

#[test]
fn fixed_quanto_adi_drift_uses_the_node_rate_and_instantaneous_equity_volatility() {
    let c = resolve(spec(365));
    let mut m = market(100., 0., 0.02, 0.);
    let fx = CrossCurrencyTerms {
        fixed_fx_rate: 1.,
        spot_fx_rate: 1.,
        foreign_interest_rate: 0.,
        fx_equity_correlation: 0.8,
        fx_volatility: 0.25,
        floating_fx_parity: false,
    };
    m.cross_currency = Some(fx);
    m.discount_curve = DiscountCurve::new(valuation(), vec![0.2, 0.6, 1.], vec![1.01, 0.975, 0.94]);
    let cash_pv = 100. * m.discount_factor(1.);
    // The shares are fixed at par, regardless of domestic rate shocks.
    let rate = price_two_factor_cb(
        &c,
        &m,
        &TwoFactorCbConfig {
            rate_volatility: 0.1,
            rate_states: 11,
            equity_rate_correlation: 0.,
            equity_credit_correlation: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((rate.report.total_price - cash_pv).abs() < 1e-10);
    // With zero vol-of-vol, integrate the *volatility* of the deterministic
    // CIR path independently. The uncapped mandatory claim pays one share.
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.1;
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0., 0.25, 0.5, 1.],
        values: vec![0.02, -0.01, 0.04, 0.03],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let int_sigma = (0..4096)
        .map(|i| {
            let t = (i as f64 + 0.5) / 4096.;
            (0.16 - 0.15 * (-2. * t).exp()).sqrt()
        })
        .sum::<f64>()
        / 4096.;
    let expected =
        cash_pv * (-0.0225 - fx.fx_equity_correlation * fx.fx_volatility * int_sigma).exp();
    let h = price_heston_stochastic_vol_cb(
        &c,
        &m,
        &HestonCbConfig {
            variance_states: 31,
            spot_nodes: 191,
            time_steps: 150,
            grid_std_devs: 3.,
            mean_reversion_kappa: 2.,
            long_run_variance_theta: 0.16,
            vol_of_vol_xi: 0.,
            mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: 1e50 }),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (h.report.total_price - expected).abs() < 0.25,
        "{h:?} vs {expected}"
    );
}

#[test]
fn floating_fx_notice_option_uses_the_same_parity_volatility_as_the_stock_grid() {
    let mut s = spec(365);
    let start = valuation();
    s.conversion.window_start = start;
    let mut call = common::issuer_call(start, start, 100., false, None);
    call.notice_days = 90;
    s.issuer_calls.push(call);
    s.holder_puts
        .push(common::holder_put(start, start, 160., false, None));
    let c = resolve(s);
    let mut m = market(100., 0.1, 0., 0.);
    m.cross_currency = Some(CrossCurrencyTerms {
        fixed_fx_rate: 1.,
        spot_fx_rate: 1.,
        foreign_interest_rate: 0.,
        fx_equity_correlation: 0.,
        fx_volatility: 0.3,
        floating_fx_parity: true,
    });
    let config = TwoFactorCbConfig {
        rate_volatility: 0.,
        ..Default::default()
    };
    let price = |m| {
        price_two_factor_cb(&c, m, &config)
            .unwrap()
            .report
            .total_price
    };
    let parity = market(100., 0.1_f64.hypot(0.3), 0., 0.);
    assert!((price(&m) - price(&parity)).abs() < 1e-9);
}

#[test]
fn opening_call_notice_option_greeks_include_the_delayed_settlement() {
    let mut s = spec(49);
    let at = valuation();
    s.conversion.window_start = at;
    let mut call = common::issuer_call(at, at, 100., false, None);
    call.notice_days = 21;
    s.issuer_calls.push(call);
    s.holder_puts
        .push(common::holder_put(at, at, 160., false, None));
    let c = resolve(s);
    let config = LsmcConfig {
        num_paths: 8,
        enable_extended_clauses: true,
        ..Default::default()
    };
    let (tau, rate, vol) = (21_f64 / 252., 0.02, 0.25);
    for fixed_fx in [false, true] {
        let mut m = market(100., vol, rate, 0.);
        m.cross_currency = fixed_fx.then_some(CrossCurrencyTerms {
            fixed_fx_rate: 1.,
            spot_fx_rate: 1.,
            foreign_interest_rate: 0.,
            fx_equity_correlation: 0.8,
            fx_volatility: 0.25,
            floating_fx_parity: false,
        });
        let g = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &config, &diagnostics()).unwrap();
        let q = if fixed_fx { rate + 0.2 * vol } else { 0. };
        let d1 = (rate - q + 0.5 * vol * vol) * tau.sqrt() / vol;
        let d2 = d1 - vol * tau.sqrt();
        let density = (-0.5 * d1 * d1).exp() / (2. * std::f64::consts::PI).sqrt();
        let delta = (-q * tau).exp() * ql_math::norm_cdf(d1);
        let gamma = (-q * tau).exp() * density / (100. * vol * tau.sqrt());
        let strike_pv = 100. * (-rate * tau).exp();
        let cash = strike_pv * ql_math::norm_cdf(-d2);
        let price = 100. * delta + cash;
        let rho = -tau * if fixed_fx { price } else { cash };
        let vega = 100. * (-q * tau).exp() * density * tau.sqrt()
            - if fixed_fx { 20. * tau * delta } else { 0. };
        for (actual, expected) in [
            (g.base_price, price),
            (g.pathwise_delta, delta),
            (g.lr_gamma, gamma),
            (g.pathwise_lr_vega, vega),
            (g.pathwise_rho, rho),
            (g.lr_cs01, -1e-4 * tau * strike_pv),
        ] {
            assert!(
                (actual - expected).abs() < 1e-10,
                "{actual} vs {expected}: {g:?}"
            );
        }
        assert!(g.validated_within_tolerance, "{g:?}");
    }
}

#[test]
fn put_notice_greeks_separate_pre_stop_default_from_delayed_payment() {
    for days in [0, 7] {
        let mut s = spec(49);
        s.conversion.window_start = valuation();
        let at = valuation().add_days(days);
        let mut put = common::holder_put(at, at, 160., false, None);
        put.notice_days = 21;
        s.holder_puts.push(put);
        let c = resolve(s);
        let m = market(50., 0., 0.02, 0.);
        let g = evaluate_lsmc_pathwise_lr_greeks(
            &c,
            &m,
            &LsmcConfig {
                num_paths: 8,
                steps_per_year: 1,
                enable_extended_clauses: true,
                ..Default::default()
            },
            &diagnostics(),
        )
        .unwrap();
        let t = f64::from(days) / 365.;
        let pay = t + 21. / 252.;
        let pv = 160. * (-0.02 * pay).exp();
        assert!((g.base_price - pv).abs() < 1e-10);
        assert!((g.pathwise_rho + pay * pv).abs() < 1e-10);
        // This fixture starts on Wednesday. Recovery is paid at the
        // next exchange close, including three days of weekend exposure.
        let recovery = [(1, 1), (2, 1), (5, 3), (6, 1), (7, 1)]
            .iter()
            .filter(|(day, _)| *day <= days)
            .map(|&(day, dt)| 40. * f64::from(dt) / 365. * (-0.02 * f64::from(day) / 365.).exp())
            .sum::<f64>();
        let credit = 1e-4 * (recovery - pay * pv);
        assert!((g.lr_cs01 - credit).abs() < 1e-12, "{g:?}");
    }
}

#[test]
fn reset_game_mandatory_conversion_extinguishes_current_and_later_puts() {
    let m = market(60., 0., 0., 0.);
    let game = LsmcBackwardResetGameConfig {
        base_config: LsmcConfig {
            num_paths: 64,
            steps_per_year: 12,
            basis_degree: 2,
            enable_extended_clauses: true,
            endogenous_reset: Some(EndogenousResetPolicy {
                normal_approval_probability: 1.,
                ..Default::default()
            }),
            ..Default::default()
        },
        issuer_dilution_cost_weight: 0.,
        min_put_counter_progress_for_reset: 0.,
        ..Default::default()
    };
    for (days, known_default) in [(7, false), (14, false), (28, false), (28, true)] {
        let mut s = spec(49);
        let mut config = game.clone();
        s.maturity_redemption_pct = 80.;
        if known_default {
            // Half the face is paid first. The scheduled default limits the
            // remaining cash floor to 20, even with 160% redemption terms.
            s.corporate_actions
                .push(CorporateAction::PartialRedemption {
                    effective_date: valuation().add_days(1),
                    fraction: 0.5,
                    source_id: "half".into(),
                });
            s.maturity_redemption_pct = 160.;
            s.default_terms.default_date = Some(valuation().add_days(35));
            config.issuer_dilution_cost_weight = 1.;
        }
        s.conversion.window_start = valuation().add_days(14);
        s.conversion.mandatory_conversion_date = Some(s.conversion.window_start);
        let put = valuation().add_days(days);
        s.holder_puts
            .push(common::holder_put(put, put, 160., false, None));
        s.resets.push(ResetRule {
            effective_date: s.maturity_date,
            lower_bound: 1.,
            upper_bound: Some(100.),
            reset_price: 100.,
            trigger: Some(TriggerRule {
                threshold: 0.85,
                required_days: 1,
                window_days: 1,
                direction: TriggerDirection::Less,
                missing_policy: MissingObservationPolicy::Skip,
            }),
            floor_ratio: None,
            statutory_floor: None,
            source_id: "reset".into(),
        });
        let result = evaluate_lsmc_backward_reset_game(&resolve(s), &m, &config).unwrap();
        if days < 14 {
            assert_eq!(result.base_report.total_price, 160.);
            assert_eq!(result.put_exercise_probability_with_reset, 1.);
        } else {
            // The one reset reprices K from 100 to the constant close of 60.
            assert_eq!(result.unreset_price, if known_default { 80. } else { 60. });
            assert_eq!(result.expected_reset_count, 1.);
            assert_eq!(result.base_report.total_price, 100.);
            assert_eq!(result.conversion_probability_with_reset, 1.);
        }
    }
}

#[test]
fn zero_share_value_is_absorbing_for_price_limits_and_collapsed_tree_jumps() {
    let mut s = spec(14);
    let date = valuation().add_days(7);
    let mut m = market(5., 0., 0., 0.);
    m.dividends.push(DiscreteDividend { date, amount: 5. });
    let config = LsmcConfig {
        num_paths: 8,
        daily_stock_price_limit_pct: Some(0.1),
        ..Default::default()
    };
    assert_eq!(
        price_lsmc_cb(&resolve(s.clone()), &m, &config)
            .unwrap()
            .total_price,
        100.
    );

    // A flat zero smile collapses all destination nodes, even with a
    // nonzero backbone. The issue increases S, which remains below K.
    s.corporate_actions
        .push(CorporateAction::EquityDistribution {
            ex_date: date,
            cash_dividend_per_share: 0.,
            bonus_share_rate: 0.,
            new_share_rate: 1.,
            new_share_price: 100.,
            source_id: "issue".into(),
        });
    let c = resolve(s);
    let mut m = market(5., 0.2, 0., 0.);
    m.equity_smile = Some(EquityVolSmileSource::Flat(0.));
    let tree = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig {
            use_volatility_smile: true,
            include_convergence: false,
            dividend_policy: DiscreteDividendPolicy::JumpInterpolation,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert_eq!((tree.total_price, tree.bond_floor), (100., 100.));
}

#[test]
fn ift_gamma_of_a_flat_cash_payoff_survives_extreme_spot_and_fx_units() {
    let c = resolve(spec(14));
    let afv = AfvPdeConfig {
        spot_nodes: 41,
        time_steps: 8,
        smoothing_width: 0.,
        ..Default::default()
    };
    for (stock, fx) in [(1e-200, 1.), (1e-200, 1e200), (1e200, 1e-200)] {
        let mut m = market(stock, 0., 0., 0.);
        if fx != 1. {
            m.cross_currency = Some(CrossCurrencyTerms {
                fixed_fx_rate: 1.,
                spot_fx_rate: fx,
                foreign_interest_rate: 0.,
                fx_equity_correlation: 0.,
                fx_volatility: 0.,
                floating_fx_parity: true,
            });
        }
        let r = price_afv_pde_with_ift_greeks(&c, &m, &afv, &diagnostics()).unwrap();
        assert_eq!((r.pde_result.total_price, r.delta, r.gamma), (100., 0., 0.));
    }
}

#[test]
fn mandatory_settlement_does_not_require_a_representable_share_count() {
    let large_price = MandatoryConversionTerms::Decs {
        lower_conversion_price: 1e240,
        upper_conversion_price: 2e240,
    };
    assert_eq!(
        large_price.mandatory_payoff(1e-120, 1., 1.5e240, None),
        1e-120
    );
    let tiny_price = MandatoryConversionTerms::Decs {
        lower_conversion_price: 1e-310,
        upper_conversion_price: 2e-310,
    };
    let price = 1e-310;
    for (m, cash) in [(0.5, 50.), (1., 100.), (1.5, 100.), (2., 100.), (3., 150.)] {
        assert!((tiny_price.mandatory_payoff(100., 1., price * m, None) - cash).abs() < 4e-11);
    }
    let diluted = DilutionTerms {
        existing_shares: 100.,
        total_issue_units: price,
        treasury_shares: 0.,
        mode: DilutionMode::BlockDilution,
    };
    // 100 shares + 100 of newly issued stock in the same units.
    assert!((tiny_price.mandatory_payoff(100., 1., price, Some(&diluted)) - 50.).abs() < 1e-12);
    let cap = MandatoryConversionTerms::Percs { cap_price: 1e-160 };
    assert_eq!(cap.mandatory_payoff(1., 1., 1e165, None), 1e-160);
}

#[test]
fn capped_shares_retain_the_small_dilution_delta() {
    let spot = 140.;
    let cap = 110.;
    let c = resolve(spec(2));
    let m = market(spot, 0., 0., 0.);
    for issue in [1e-12, 1e-7, 0.1, 1., 10.] {
        let cfg = AfvPdeConfig {
            spot_nodes: 41,
            time_steps: 8,
            smoothing_width: 0.,
            mandatory_terms: Some(MandatoryConversionTerms::Percs { cap_price: cap }),
            dilution: Some(DilutionTerms {
                existing_shares: 100.,
                total_issue_units: issue,
                treasury_shares: 0.,
                mode: DilutionMode::BlockDilution,
            }),
            ..Default::default()
        };
        let report = price_afv_pde_with_ift_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
        // Settlement value is C S / (S + C M/N).
        let added = cap * issue / 100.;
        let expected = cap * added / (spot + added).powi(2);
        assert!(
            (report.delta / expected - 1.).abs() < 5e-14,
            "{issue} {} {expected}",
            report.delta
        );
    }
}

#[test]
fn decs_settlement_is_continuous_in_the_share_unit() {
    let terms = MandatoryConversionTerms::Decs {
        lower_conversion_price: 1e-13,
        upper_conversion_price: 2e-13,
    };
    assert_eq!(terms.mandatory_payoff(60., 1., 1.5e-13, None), 60.);
    for scale in [1., 1e-14, 1e-100] {
        let terms = MandatoryConversionTerms::Decs {
            lower_conversion_price: 10. * scale,
            upper_conversion_price: 20. * scale,
        };
        for s in [5_f64, 10., 10.00001, 15., 19.99999, 20., 30.] {
            assert!(
                (terms.mandatory_payoff(70., 1., s * scale, None) - 70. * s / s.clamp(10., 20.))
                    .abs()
                    < 1e-12
            );
        }
    }
}

#[test]
fn decs_uses_the_balance_after_amortization_even_on_the_conversion_date() {
    let mandatory_terms = Some(MandatoryConversionTerms::Decs {
        lower_conversion_price: 80.,
        upper_conversion_price: 120.,
    });
    for (days, amortized) in [(None, 0.4), (Some(7), 0.4), (Some(14), 0.4), (None, 1.)] {
        let mut s = spec(14);
        s.conversion.window_start = valuation();
        s.conversion.mandatory_conversion_date = days.map(|n| valuation().add_days(n));
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: valuation().add_days(7),
                fraction: amortized,
                source_id: "amortization".into(),
            });
        let c = resolve(s);
        let paid = 100. * amortized;
        let balance = 100. - paid;
        for spot in [40_f64, 100., 180.] {
            let m = market(spot, 0., 0., 0.);
            let expected = paid + balance * spot / spot.clamp(80., 120.);
            let slope = if spot < 80. {
                balance / 80.
            } else if spot > 120. {
                balance / 120.
            } else {
                0.
            };
            let (prices, delta) = deterministic_cb_values(&c, &m, mandatory_terms);
            assert!((delta - slope).abs() < 1e-10, "S={spot} delta={delta}");
            assert!(
                prices.iter().all(|p| (p - expected).abs() < 1e-9),
                "S={spot}, day={days:?}, expected={expected}, prices={prices:?}"
            );
        }
    }
}

#[test]
fn heston_rejects_missing_variance_and_disabled_guarantee_support() {
    let mut s = spec(14);
    s.credit_support.guarantor = Some("secured".into());
    let c = resolve(s);
    let mut m = market(100., 0.2, 0., 0.);
    let cfg = HestonCbConfig {
        enable_extended_clauses: false,
        ..Default::default()
    };
    assert!(matches!(
        evaluate_engine_capability(&c, &m, &CbModel::Heston(cfg)),
        ComputedEngineCapability::Unsupported { .. }
    ));
    assert!(matches!(
        price_heston_stochastic_vol_cb(&c, &m, &cfg),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    assert!(price_heston_stochastic_vol_cb(&c, &m, &HestonCbConfig::default()).is_ok());
    m.equity_surface = None;
    assert!(matches!(
        price_heston_stochastic_vol_cb(&c, &m, &HestonCbConfig::default()),
        Err(CbPricingError::Market(CbMarketError::MissingMarketInput(_)))
    ));
}

#[test]
fn concentrated_ctmc_checks_work_before_allocating_a_grid() {
    let c = resolve(spec(14));
    let m = market(100., 0.2, 0., 0.);
    let cfg = CtmcConfig {
        state_count: usize::MAX,
        grid_concentration: Some(0.5),
        ..Default::default()
    };
    assert!(matches!(
        price_ctmc_cb(&c, &m, &cfg, &diagnostics()),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
#[test]
fn jump_diffusion_retains_small_variance_on_a_narrow_grid() {
    let contract = resolve(spec(1));
    let sigma = 1e-7f64;
    let market = market(100.0, sigma, 0.0, 0.0);
    let mut cfg = w8_config();
    cfg.afv.spot_nodes = 17;
    cfg.afv.time_steps = 8;
    cfg.afv.log_half_width = 1e-6;
    let dx = cfg.afv.log_half_width / 8.0;
    // Enumerate all eight-step paths and price only the excess over par.
    let time_value = |vol: f64| {
        let v = (vol * vol / (8.0 * 365.0)).exp_m1();
        let up = dx.exp_m1();
        let down = (-dx).exp_m1();
        let pu = v / (up * (up - down));
        let pd = v / (down * (down - up));
        let mut value = 0.0;
        for mut path in 0..3_usize.pow(8) {
            let mut weight = 1.0;
            let mut displacement = 0;
            for _ in 0..8 {
                let step = path % 3;
                path /= 3;
                displacement += step as i32 - 1;
                weight *= [pd, 1.0 - pu - pd, pu][step];
            }
            if displacement > 0 {
                value += weight * 100.0 * (dx * displacement as f64).exp_m1();
            }
        }
        value
    };
    let expected = time_value(sigma);
    let vega = (time_value(sigma + 1e-12) - time_value(sigma - 1e-12)) / 2e-12;
    let policy = w7_policy(false);
    let result = price_cb_with_conversion_delivery_policy_and_tangents(
        &contract,
        &market,
        None,
        &cfg,
        &policy,
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &[DeliveryRiskParameter::Market(
                JumpRiskParameter::FlatVolatility,
            )],
            include_spatial_greeks: false,
        },
    )
    .unwrap();
    let plain =
        price_cb_with_conversion_delivery_policy(&contract, &market, None, &cfg, &policy).unwrap();
    assert!(
        (plain.model_price - 100.0 - expected).abs() < 2e-12,
        "{} vs {}",
        plain.model_price,
        100.0 + expected
    );
    assert!((result.valuation.model_price - 100.0 - expected).abs() < 2e-12);
    assert!(
        (result.price_tangents[0] - vega).abs() < 1e-7,
        "{} vs {vega}",
        result.price_tangents[0]
    );
}
#[test]
fn jump_merton_adaptive_bins_keep_both_positive_tails() {
    let contract = resolve(spec(1));
    let m = market(100.0, 0.02, 0.0, 0.0);
    let mut cfg = w8_config();
    cfg.afv.spot_nodes = 15;
    cfg.afv.time_steps = 8;
    cfg.jump_tail_tolerance = 1.0e-14;
    let model = CcbJumpModel::Merton {
        lambda: 0.1,
        mu_j: -0.01,
        sigma_j: 0.0001,
    };
    let coarse = price_jump_diffusion_afv_pide(&contract, &m, model, &cfg).unwrap();
    cfg.jump_nodes = 10001;
    let fine = price_jump_diffusion_afv_pide(&contract, &m, model, &cfg).unwrap();
    assert!((fine.valuation.model_price - coarse.valuation.model_price).abs() < 1e-7);
}

#[test]
fn jump_merton_large_finite_multiplier_preserves_affine_delivery() {
    let mut terms = spec(1);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    let contract = resolve(terms);
    let m = market(100.0, 0.0, 0.0, 0.0);
    let cfg = w8_config();
    for lambda in [0.0, 1e-173] {
        let model = CcbJumpModel::Merton {
            lambda,
            mu_j: 400.0,
            sigma_j: 0.0,
        };
        let r = price_cb_with_conversion_delivery_policy_and_tangents(
            &contract,
            &m,
            Some(model),
            &cfg,
            &w7_policy(false),
            &DeliveryClauseConfig::default(),
            &DeliveryTangentRequest {
                parameters: &[DeliveryRiskParameter::Market(JumpRiskParameter::MertonMean)],
                include_spatial_greeks: false,
            },
        )
        .unwrap();
        assert!((r.valuation.model_price - 100.0).abs() < 1e-8);
        assert!(r.price_tangents[0].abs() < 1e-8);
    }
}
#[test]
fn amc_frozen_validation_zeroes_settled_vol_without_a_surface() {
    let contract = resolve(spec(1));
    let mut m = market(100.0, 0.0, 0.0, 0.0);
    m.equity_surface = None;
    let claim = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation(),
        shares: 1.0,
        fixed_cash: 0.0,
        election_value_for_recovery: 100.0,
    };
    let r = price_cb_delivery_amc_with_tangents(
        &contract,
        &m,
        DeliveryAmcModel::Gbm,
        DeliveryAmcClaim::FrozenDelivery(&claim),
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &w10_amc_config(true, 8),
        &DeliveryAmcTangentRequest {
            parameters: &[DeliveryAmcRiskParameter::FlatVolatility],
            mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
            validate_with_crn_bumps: true,
        },
    )
    .unwrap();
    assert_eq!(r.dirty_value, 0.0);
    assert_eq!(r.sensitivities[0].value, Some(0.0));
    assert_eq!(r.sensitivities[0].crn_validation_value, Some(0.0));
    assert_eq!(r.validation_rollbacks, 0);
}
#[test]
fn amc_frozen_validation_respects_positive_spot_domain() {
    let contract = resolve(spec(1));
    let m = market(1.0e-9, 0.0, 0.0, 0.0);
    let claim = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation().add_days(1),
        shares: 2.0,
        fixed_cash: 0.0,
        election_value_for_recovery: 2e-9,
    };
    let r = price_cb_delivery_amc_with_tangents(
        &contract,
        &m,
        DeliveryAmcModel::Gbm,
        DeliveryAmcClaim::FrozenDelivery(&claim),
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &w10_amc_config(true, 8),
        &DeliveryAmcTangentRequest {
            parameters: &[DeliveryAmcRiskParameter::Spot],
            mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
            validate_with_crn_bumps: true,
        },
    )
    .unwrap();
    assert!((r.dirty_value - 2.0 * m.spot).abs() < 1e-22);
    assert_eq!(r.sensitivities[0].value, Some(2.0));
    assert!((r.sensitivities[0].crn_validation_value.unwrap() - 2.0).abs() < 1e-9);
    assert_eq!(r.validation_rollbacks, 2);
}
#[test]
fn delivery_spatial_cash_greeks_have_zero_slope_at_a_tiny_spot() {
    let contract = resolve(spec(1));
    let m = market(1.0e-190, 0.0, 0.0, 0.0);
    let result = price_cb_with_conversion_delivery_policy_and_tangents(
        &contract,
        &m,
        None,
        &w8_config(),
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &[],
            include_spatial_greeks: true,
        },
    )
    .unwrap();
    assert_eq!(result.valuation.model_price, 100.0);
    assert_eq!(result.spatial_delta, 0.0);
    assert_eq!(result.spatial_gamma, 0.0);
}
#[test]
fn delivery_rejects_unrepresentable_spot_grid() {
    let contract = resolve(spec(1));
    let m = market(100.0, 0.0, 0.0, 0.0);
    let mut cfg = w8_config();
    cfg.afv.log_half_width = 1e-22;
    let result = price_cb_with_conversion_delivery_policy_and_tangents(
        &contract,
        &m,
        None,
        &cfg,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        &DeliveryTangentRequest {
            parameters: &[],
            include_spatial_greeks: true,
        },
    );
    assert!(result.is_err());
}
#[test]
fn delivery_grids_check_overflow_before_allocation() {
    let contract = resolve(spec(1));
    let m = market(100.0, 0.0, 0.0, 0.0);
    for (spots, steps) in [(usize::MAX, 8), (15, usize::MAX)] {
        let mut cfg = w8_config();
        cfg.afv.max_working_cells = usize::MAX;
        cfg.afv.spot_nodes = spots;
        cfg.afv.time_steps = steps;
        let result =
            price_cb_with_conversion_delivery_policy(&contract, &m, None, &cfg, &w7_policy(false));
        assert!(matches!(result, Err(CbPricingError::ResourceLimit(_))));
    }
}
fn amc_notice_price(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    clauses: &DeliveryClauseConfig,
) -> Result<CbDeliveryAmcReport, CbPricingError> {
    price_cb_delivery_amc_with_tangents(
        c,
        m,
        DeliveryAmcModel::Gbm,
        DeliveryAmcClaim::LiveConvertible,
        &w7_policy(false),
        clauses,
        DeliverySpreads::default(),
        &w10_amc_config(true, 8),
        &DeliveryAmcTangentRequest {
            parameters: &[DeliveryAmcRiskParameter::ParallelRate],
            mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
            validate_with_crn_bumps: true,
        },
    )
}
fn compare_notice_to_cash(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    amount: f64,
    days: f64,
) {
    let clauses = DeliveryClauseConfig::default();
    let expected = amount * (-0.04 * days / 365.0).exp();
    let p = price_cb_with_conversion_delivery_policy_and_tangents(
        c,
        m,
        None,
        &w8_config(),
        &w7_policy(false),
        &clauses,
        &DeliveryTangentRequest {
            parameters: &[DeliveryRiskParameter::Market(
                JumpRiskParameter::ParallelRate,
            )],
            include_spatial_greeks: false,
        },
    )
    .unwrap();
    assert!(
        (p.valuation.model_price - expected).abs() < 1e-8,
        "pide {} vs {}",
        p.valuation.model_price,
        expected
    );
    let r = amc_notice_price(c, m, &clauses).unwrap();
    assert!(
        (r.dirty_value - expected).abs() < 1e-8,
        "amc {} vs {}",
        r.dirty_value,
        expected
    );
    assert!((r.cash_component - expected).abs() < 1e-8);
    let g = &r.sensitivities[0];
    assert!((g.value.unwrap() + days / 365.0 * expected).abs() < 1e-8);
    assert!((g.crn_validation_value.unwrap() + days / 365.0 * expected).abs() < 1e-7);
}
#[test]
fn amc_deferred_put_default_recovers_against_the_frozen_price() {
    let m = market(40.0, 0.0, 0.04, 0.0);
    let mut terms = spec(7);
    let at = valuation();
    let mut put = common::holder_put(at, at, 160.0, false, None);
    put.notice_days = 2;
    terms.holder_puts = vec![put];
    terms.default_terms.default_date = Some(at.add_days(1));
    compare_notice_to_cash(&resolve(terms), &m, 64.0, 1.0);
}
#[test]
fn amc_contractual_default_extinguishes_later_mandatory_election() {
    let m = market(40.0, 0.0, 0.04, 0.0);
    let mut terms = spec(7);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    terms.default_terms.default_date = Some(valuation().add_days(1));
    compare_notice_to_cash(&resolve(terms), &m, 40.0, 1.0);
}
#[test]
fn amc_rejects_unowned_deadlines() {
    let c = resolve(spec(7));
    let m = market(40.0, 0.0, 0.04, 0.0);
    let clauses = DeliveryClauseConfig {
        resolved_deadlines: vec![("missing".into(), valuation())],
        ..Default::default()
    };
    assert!(matches!(
        amc_notice_price(&c, &m, &clauses),
        Err(CbPricingError::InvalidRequest(_))
    ));
}
#[test]
fn delivery_put_notice_rejects_an_invalid_untriggered_owner() {
    let mut terms = spec(7);
    let at = valuation();
    terms
        .holder_puts
        .push(common::holder_put(at, at, 140.0, false, None));
    let mut c = resolve(terms);
    c.spec.spec.holder_puts.clear();
    let m = market(40.0, 0.0, 0.04, 0.0);
    assert!(matches!(
        price_cb_with_conversion_delivery_policy(&c, &m, None, &w8_config(), &w7_policy(false)),
        Err(CbPricingError::InvalidRequest(_))
    ));
}
#[test]
fn amc_small_hazard_recovery_keeps_the_rate_derivative() {
    let contract = resolve(spec(1));
    let mut m = market(100.0, 0.0, 0.0, 0.0);
    let x = 1.1e-5_f64;
    let dt = 1.0 / 365.0;
    w7_credit(&mut m, x / dt, 0.4);
    let claim = ResolvedConversionDelivery {
        election_date: valuation(),
        settlement_date: valuation().add_days(1),
        shares: 0.0,
        fixed_cash: 0.0,
        election_value_for_recovery: 100.0,
    };
    let mut policy = w7_policy(false);
    policy.default_settlement = PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4);
    // At zero interest, recovery = 40(1 - exp(-x)). Its rate derivative
    // weights default by the time at which it occurs during the day.
    let recovery = 40.0 * (-(-x).exp_m1());
    let rho = -40.0 * dt * x * (0.5 - x / 3.0 + x * x / 8.0 - x * x * x / 30.0);
    for regression in [true, false] {
        let r = price_cb_delivery_amc_with_tangents(
            &contract,
            &m,
            DeliveryAmcModel::Gbm,
            DeliveryAmcClaim::FrozenDelivery(&claim),
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &w10_amc_config(regression, 8),
            &DeliveryAmcTangentRequest {
                parameters: &[DeliveryAmcRiskParameter::ParallelRate],
                mode: DeliveryAmcDerivativeMode::FrozenPolicyWeak,
                validate_with_crn_bumps: false,
            },
        )
        .unwrap();
        let value = r.sensitivities[0].value.unwrap();
        assert!((value - rho).abs() < 2e-16, "{value} vs {rho}");
        assert!((r.dirty_value - recovery).abs() < 1e-18);
    }
}
#[test]
fn eb_credit_anchor_cancelling_rate_and_hazard_keep_recovery_slope() {
    let time = 0.125;
    let x = 1.1e-6_f64;
    let hazard = 0.2;
    let m = market(100.0, 0.0, x / time - hazard, 0.0);
    let mut model = w13_model();
    model.intensities.common = vec![0.0];
    let recovery = 0.4;
    let p = price_eb_two_name_anchor_with_tangents(
        &m,
        &model,
        EbTwoNameAnchor::CreditZeroCoupon {
            name: EbCreditName::Issuer,
            time,
            recovery,
        },
        &EbTwoNamePideConfig::default(),
        &EbTwoNameTangentRequest {
            parameters: &[
                EbTwoNameRiskParameter::ParallelRate,
                EbTwoNameRiskParameter::IssuerIntensityPillar(0),
            ],
        },
    )
    .unwrap();
    let annuity = -time * (-x).exp_m1() / x;
    let price = (-x).exp() + hazard * recovery * annuity;
    let rho = -time * ((-x).exp() + hazard * recovery * time * (0.5 - x / 3.0 + x * x / 8.0));
    let rate = p.sensitivities[0].price.unwrap();
    assert!((rate - rho).abs() < 2e-14, "{rate} vs {rho}");
    assert!((p.dirty_value - price).abs() < 2e-14);
    assert!((p.sensitivities[1].price.unwrap() - rho - recovery * annuity).abs() < 2e-14);
}
#[test]
fn dupire_rejects_an_isolated_calendar_reversal_even_with_positive_centered_slope() {
    // At fixed log-forward moneyness, both adjacent differences must have
    // the correct sign. The centered difference alone is positive here.
    for center in [0.039, 0.042] {
        let surface = |t: f64, _: f64| {
            Ok(if t < 1.0 {
                0.04
            } else if t > 1.0 {
                0.041
            } else {
                center
            })
        };
        assert!(matches!(
            ccb::__internal_test_hooks::afv_dupire_variance_at(&surface, 1.0, 0.0),
            Err(CbPricingError::InvalidMarket(_))
        ));
    }
}
#[test]
fn public_local_variance_queries_treat_malformed_grids_as_unavailable() {
    let grid = LocalVarianceGrid {
        times: vec![0.0, 1.0],
        log_spots: vec![0.0, 1.0],
        variances: vec![0.01; 4],
    };
    for bad in [
        LocalVarianceGrid {
            times: vec![1.0, 0.0],
            ..grid.clone()
        },
        LocalVarianceGrid {
            log_spots: vec![0.0, f64::NAN],
            ..grid.clone()
        },
        LocalVarianceGrid {
            variances: vec![-0.1; 4],
            ..grid.clone()
        },
    ] {
        assert!(bad.variance_at(0.5, 1.0).is_nan());
    }
}
#[test]
fn public_local_variance_time_interpolation_stays_inside_finite_endpoints() {
    let grid = LocalVarianceGrid {
        times: vec![0.0, 10.0],
        log_spots: vec![0.0],
        variances: vec![0.0, 1e308],
    };
    grid.validate().unwrap();
    assert_eq!(grid.variance_at(5.0, 1.0), 5e307);
}
#[test]
fn willow_checked_price_moments_are_invariant_to_share_units() {
    for unit in [1.0, 1e-10, 1e-130, 1e130, 5e153] {
        let nodes = [unit, 2.0 * unit, 3.0 * unit];
        let row = try_willow_price_moment_row(&nodes, 2.0 * unit, 4.5 * unit * unit).unwrap();
        assert_eq!(row.len(), 3);
        for ((i, p), expected) in row.into_iter().zip([0.25, 0.5, 0.25]) {
            assert!((p - expected).abs() < 2e-14, "unit={unit} index={i}: {p}");
        }
        assert!(try_willow_price_moment_row(&nodes, 2.0 * unit, 6.0 * unit * unit).is_err());
    }
    let nodes = [1.0 - 1e-7, 1.0, 1.0 + 1e-7];
    let variance = 20.0 * f64::EPSILON;
    let row = try_willow_price_moment_row(&nodes, 1.0, 1.0 + variance).unwrap();
    let realized: f64 = row.iter().map(|(i, p)| p * (nodes[*i] - 1.0).powi(2)).sum();
    assert!((realized / variance - 1.0).abs() < 1e-14);
    // This variance exceeds the grid's maximum despite a nearby raw second moment.
    assert!(try_willow_price_moment_row(&nodes, 1.0, 1.0 + 4.0 * variance).is_err());
}
#[test]
fn two_factor_correlation_bounds_are_open_on_both_sides() {
    let c = resolve(spec(7));
    let m = market(100.0, 0.2, 0.03, 0.0);
    for boundary in [-0.99, 0.99] {
        for cfg in [
            TwoFactorCbConfig {
                equity_rate_correlation: boundary,
                ..Default::default()
            },
            TwoFactorCbConfig {
                equity_credit_correlation: boundary,
                ..Default::default()
            },
        ] {
            assert!(matches!(
                price_two_factor_cb(&c, &m, &cfg),
                Err(CbPricingError::InvalidRequest(_))
            ));
        }
    }
}
#[test]
fn coupled_grid_rejects_an_unrepresentable_time_axis() {
    let config = CoupledClausePdeConfig {
        time_steps_per_year: usize::MAX,
        max_time_steps: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        price_coupled_clause_afv_pde(&resolve(spec(365)), &market(100.0, 0.2, 0.0, 0.0), &config),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
#[test]
fn scalar_product_lattice_can_match_a_tiny_feasible_covariance() {
    let mut terms = spec(2);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    let c = resolve(terms);
    let m = market(200.0, 1e-8, 0.0, 0.0);
    for rho in [0.2, -0.2] {
        let config = CrossCurrencyCcbConfig {
            foreign_discount_curve: DiscountCurve::new(valuation(), vec![1.0], vec![1.0]),
            fx_spot_dom_per_for: 1.2,
            fx_volatility: 1e-8,
            equity_fx_correlation: rho,
            conversion_mode: CrossCurrencyConversionMode::FixedConversionFxPhysicalDelivery {
                conversion_fx: 1.0,
            },
            steps_per_year: 365,
            max_steps: 64,
            max_nodes: 100_000,
            max_legal_states: 10,
            risk: RiskRequest {
                include_greeks: false,
                ..Default::default()
            },
            diagnostics: diagnostics(),
        };
        let report = price_cross_currency_ccb(&c, &m, &config).unwrap();
        assert!((report.valuation.model_price - 240.0).abs() < 2e-10);
        assert!((report.fx_delta - 200.0).abs() < 1e-8);
    }
}
fn hybrid_product_probe(
    sigma: f64,
    rho: f64,
    parameters: &[HybridDeliveryRiskParameter],
) -> Result<HybridDeliveryTangentReport, CbPricingError> {
    let mut terms = spec(2);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    let c = resolve(terms);
    let m = market(200.0, sigma, 0.0, 0.0);
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 5,
        secondary_nodes: 5,
        time_steps: 8,
        axis_volatility_caps: [sigma * 1.5; 2],
        ..Default::default()
    };
    let cfg = CrossCurrencyDeliveryConfig {
        foreign_discount_curve: &foreign,
        fx_spot_dom_per_for: 1.2,
        fx_volatility: sigma,
        equity_fx_correlation: rho,
        conversion_fx_dom_per_for: 1.0,
        fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        schedule: &schedule,
        spreads: DeliverySpreads::default(),
        numerics: &numerics,
    };
    price_cross_currency_ccb_with_delivery_and_tangents(
        &c,
        &m,
        &cfg,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest { parameters },
    )
}
#[test]
fn hybrid_delivery_preserves_domestic_product_at_tiny_volatility() {
    use HybridDeliveryRiskParameter::*;
    for (sigma, rho) in [(1e-7, 0.2), (1e-7, -0.2), (1e-9, 0.2), (1e-9, -0.2)] {
        let p = hybrid_product_probe(
            sigma,
            rho,
            &[PrimaryVolatility, FxVolatility, EquityFxCorrelation],
        )
        .unwrap();
        assert!((p.valuation.model_price - 240.0).abs() < 2e-10);
        assert!(
            p.price_tangents.iter().all(|d| d.abs() < 1e-10),
            "{:?}",
            p.price_tangents
        );
    }
}
#[test]
fn hybrid_delivery_reports_the_actual_root_and_both_covariance_passes() {
    let single = hybrid_product_probe(0.1, 0.0, &[]).unwrap();
    let both = hybrid_product_probe(
        0.1,
        0.0,
        &[HybridDeliveryRiskParameter::EquityFxCorrelation],
    )
    .unwrap();
    assert_eq!(both.primal_rollbacks, 2 * single.primal_rollbacks);
    assert_eq!(both.transport_steps, 2 * single.transport_steps);
    assert_eq!(
        both.valuation.diagnostics.convergence.values,
        [both.valuation.model_price]
    );
}
#[test]
fn rolling_delivery_reports_the_interpolated_root() {
    let mut terms = spec(1);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    let p = price_cb_rolling_window_jump_delivery_with_tangents(
        &resolve(terms),
        &market(101.0, 0.2, 0.0, 0.0),
        None,
        &w7_policy(false),
        &DeliveryClauseConfig::default(),
        DeliverySpreads::default(),
        &w13_rolling_config(CbRollingSubgrid::HardNodes),
        &CbRollingDeliveryTangentRequest { parameters: &[] },
    )
    .unwrap();
    assert!((p.valuation.model_price - 101.0).abs() < 1e-9);
    assert_eq!(
        p.valuation.diagnostics.convergence.values,
        [p.valuation.model_price]
    );
}
#[test]
fn hybrid_delivery_discounts_pending_cash_separately_and_advances_both_legs_once() {
    let mut terms = spec(2);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    let c = resolve(terms);
    let mut m = market(200.0, 0.0, 0.0, 0.0);
    m.dividends.push(DiscreteDividend {
        date: valuation().add_days(4),
        amount: 20.0,
    });
    let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![1.0]);
    let schedule = w9_schedule(c.spec.spec.maturity_date, valuation().add_days(6));
    let numerics = HybridDeliveryPideConfig {
        primary_nodes: 5,
        secondary_nodes: 5,
        time_steps: 8,
        ..Default::default()
    };
    let z = 0.1;
    for include_pending_share_oas in [false, true] {
        let cfg = CrossCurrencyDeliveryConfig {
            foreign_discount_curve: &foreign,
            fx_spot_dom_per_for: 1.2,
            fx_volatility: 0.0,
            equity_fx_correlation: 0.0,
            conversion_fx_dom_per_for: 1.0,
            fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
            schedule: &schedule,
            spreads: DeliverySpreads {
                liquidity_oas: z,
                include_pending_share_oas,
                ..Default::default()
            },
            numerics: &numerics,
        };
        let report = price_cross_currency_ccb_with_delivery_and_tangents(
            &c,
            &m,
            &cfg,
            &w7_policy(true),
            &DeliveryClauseConfig::default(),
            &HybridDeliveryTangentRequest {
                parameters: &[HybridDeliveryRiskParameter::LiquidityOas],
            },
        )
        .unwrap();
        let td = 4.0 / 365.0;
        let ts = if include_pending_share_oas {
            6.0 / 365.0
        } else {
            2.0 / 365.0
        };
        let dividend = 24.0 * (-z * td).exp();
        let shares = 216.0 * (-z * ts).exp();
        assert!((report.valuation.bond_floor - dividend).abs() < 2e-10);
        assert!((report.valuation.equity_value - shares).abs() < 2e-10);
        assert!((report.cash_component_tangents[0] + td * dividend).abs() < 1e-10);
        assert!((report.price_tangents[0] + td * dividend + ts * shares).abs() < 1e-10);
        // Eight live intervals, then two delivery intervals split by the ex-date.
        assert_eq!(report.transport_steps, 10);
    }
}

fn short_lsmc_config() -> LsmcConfig {
    LsmcConfig {
        num_paths: 16,
        steps_per_year: 1,
        ..Default::default()
    }
}

#[test]
fn lsmc_earlier_delisting_precedes_a_scheduled_default() {
    let m = market(0.5, 0.0, 0.0, 0.0);
    let cfg = LsmcConfig {
        face_value_delisting: Some(FaceValueDelistingRule {
            consecutive_trading_days: 1,
            ..Default::default()
        }),
        ..short_lsmc_config()
    };
    for (scheduled, expected) in [(None, 15.0), (Some(1), 40.0), (Some(2), 15.0)] {
        let mut terms = spec(7);
        terms.default_terms.default_date = scheduled.map(|d| valuation().add_days(d));
        let p = price_lsmc_cb(&resolve(terms), &m, &cfg).unwrap();
        assert_eq!((p.model_price, p.bond_floor), (expected, expected));
        assert_eq!(p.exercise_summary.prob_default, 1.0);
    }
}

#[test]
fn lsmc_mandatory_conversion_stops_both_bounds() {
    let mut terms = spec(7);
    terms.conversion.mandatory_conversion_date = Some(valuation().add_days(1));
    let b = evaluate_lsmc_primal_dual_bounds(
        &resolve(terms),
        &market(10.0, 0.0, 0.0, 0.0),
        &short_lsmc_config(),
    )
    .unwrap();
    assert_eq!((b.primal_lower_bound, b.dual_upper_bound), (10.0, 10.0));
    assert_eq!(b.bond_floor, 100.0);
}

#[test]
fn lsmc_credit_and_dual_preserve_small_positive_discounts() {
    let mut c = resolve(spec(365));
    c.future_exchange_dates.clear();
    let m = market(1.0, 0.0, 32.0, 32.0);
    let g = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &short_lsmc_config(), &diagnostics()).unwrap();
    // One year, no hazard. A default replaces a 100 redemption with 40 recovery.
    assert!((g.lr_cs01 / (-32f64).exp() + 0.006).abs() < 2e-13);
    let cfg = LsmcConfig {
        steps_per_year: 2,
        ..short_lsmc_config()
    };
    let b = evaluate_lsmc_primal_dual_bounds(&c, &market(1.0, 0.0, 64.0, 64.0), &cfg).unwrap();
    for pv in [b.primal_lower_bound, b.dual_upper_bound] {
        assert!((pv / (-64f64).exp() - 100.0).abs() < 1e-10);
    }
}

#[test]
fn lsmc_bond_control_keeps_both_rare_cashflow_branches() {
    let cfg = LsmcConfig {
        use_bond_floor_control_variate: true,
        ..short_lsmc_config()
    };
    for (hazard, redemption) in [(1e-18_f64, 1e-16), (40.0, 1e20)] {
        let mut terms = spec(365);
        terms.maturity_redemption_pct = redemption;
        let mut c = resolve(terms);
        c.future_exchange_dates.clear();
        let m = common::flat_market(valuation(), vec![1.0], 0.0, Some(hazard), 1e-40, 0.0, None);
        let p = price_lsmc_cb(&c, &m, &cfg).unwrap();
        let q = (-hazard).exp();
        let expected = q * redemption - (-hazard).exp_m1() * 40.0;
        assert!((p.bond_floor / expected - 1.0).abs() < 1e-13);
        if hazard == 40.0 {
            assert_eq!(p.exercise_summary.prob_default, 1.0);
            let g = evaluate_lsmc_pathwise_lr_greeks(&c, &m, &cfg, &diagnostics()).unwrap();
            assert!((g.lr_cs01 / q - 40e-4).abs() < 1e-14);
        }
    }
}

#[test]
fn afv_grid_storage_must_fit_even_with_unbounded_work() {
    let c = resolve(spec(1));
    let m = market(1.0, 0.2, 0.0, 0.0);
    // The node count times eight fits in usize. The allocation exceeds isize::MAX bytes.
    let cfg = AfvPdeConfig {
        spot_nodes: usize::MAX / 8,
        time_steps: 8,
        max_working_cells: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        price_afv_pde(&c, &m, &cfg, &diagnostics()),
        Err(CbPricingError::ResourceLimit(_))
    ));
    let chain = CtmcConfig {
        state_count: cfg.spot_nodes,
        time_steps: cfg.time_steps,
        max_working_cells: cfg.max_working_cells,
        grid_concentration: Some(0.5),
        ..Default::default()
    };
    assert!(matches!(
        price_ctmc_cb(&c, &m, &chain, &diagnostics()),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn afv_grids_reject_collapsed_stock_nodes() {
    let c = resolve(spec(1));
    let m = market(1.0, 0.2, 0.0, 0.0);
    let cfg = CoupledClausePdeConfig {
        x_max: 1e-22,
        spot_nodes: 21,
        soft_call_buckets: 1,
        put_buckets: 1,
        strike_layers: 1,
        ..Default::default()
    };
    assert!(matches!(
        price_coupled_clause_afv_pde(&c, &m, &cfg),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let config = AfvPdeConfig {
        log_half_width: cfg.x_max,
        spot_nodes: 15,
        time_steps: 8,
        ..Default::default()
    };
    assert!(matches!(
        price_afv_pde(&c, &m, &config, &diagnostics()),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let subnormal = market(f64::from_bits(1), 0.2, 0.0, 0.0);
    assert!(price_heston_stochastic_vol_cb(&c, &subnormal, &HestonCbConfig::default()).is_err());
    assert!(price_two_factor_cb(&c, &subnormal, &TwoFactorCbConfig::default()).is_err());
}

#[test]
fn ctmc_transition_diagnostics_use_the_actual_discount_knot() {
    let c = resolve(spec(1));
    let mut m = market(100.0, 0.2, 0.0, 0.0);
    // The short rate is 15% for one tenth of a nominal interval, then zero.
    let knot = 1.0 / (365.0 * 80.0);
    let df = (-0.15_f64 * knot).exp();
    m.discount_curve = DiscountCurve::new(valuation(), vec![knot, 1.0], vec![df, df]);
    let cfg = CtmcConfig {
        state_count: 15,
        time_steps: 8,
        ..Default::default()
    };
    let p = price_ctmc_cb(&c, &m, &cfg, &diagnostics()).unwrap();
    let dx = 2.0 * cfg.log_half_width / 14.0;
    let mu = -df.ln() / knot - 0.02;
    let down = 0.02 / (dx * dx) - mu / (2.0 * dx);
    assert!((p.min_transition_rate - down).abs() < 2e-10);
    let request = DiagnosticsRequest {
        include_convergence: true,
        ..diagnostics()
    };
    let both = price_ctmc_cb(&c, &m, &cfg, &request).unwrap();
    assert_eq!(p.diagnostics.convergence.time_steps, [10]);
    assert_eq!(both.diagnostics.convergence.time_steps, [10, 10]);
    assert_eq!(both.diagnostics.convergence.values, [p.total_price; 2]);
}

#[test]
fn tian_factors_preserve_small_and_large_variances() {
    let dt = 1.0 / 365.0;
    let vol = 2e-8_f64;
    let strategy = TfTreeStrategy::Tian;
    let (u, d, p) = strategy.step_parameters(0.0, vol, dt);
    assert!(p.is_finite() && u > 1.0 && d < 1.0);
    let variance = p * (u - 1.0).powi(2) + (1.0 - p) * (d - 1.0).powi(2);
    assert!((variance / (vol * vol * dt) - 1.0).abs() < 1e-6);
    let tf = price_tf_lattice(
        &resolve(spec(1)),
        &market(100.0, vol, 0.0, 0.0),
        &TfLatticeConfig {
            strategy,
            ..Default::default()
        },
        &diagnostics(),
    )
    .unwrap();
    assert!((tf.total_price - 100.0 - 50.0 * vol * dt.sqrt()).abs() < 1e-12);

    let (u, d, p) = strategy.step_parameters(0.0, 5.0, 1.0);
    assert_eq!(strategy.transition_probability(0.0, 5.0, 1.0), p);
    let v = 25.0_f64.exp();
    assert!((u * d / (v * v) - 1.0).abs() < 1e-12);
    for (n, expected) in [(1, 1.0), (2, v), (3, v.powi(3))] {
        assert!(((p * u.powi(n) + (1.0 - p) * d.powi(n)) / expected - 1.0).abs() < 1e-12);
    }
}

#[test]
fn irregular_tree_preserves_tiny_variance_in_nonzero_carry() {
    let dt = 1.0 / 365.0;
    let r = 3.0_f64;
    let sigma = 2e-8_f64;
    let mut t = spec(1);
    t.maturity_redemption_pct = 100.0 * (r * dt).exp();
    let m = market(100.0, sigma, r, 0.0);
    let p = price_tf_lattice(&resolve(t), &m, &TfLatticeConfig::default(), &diagnostics()).unwrap();
    // Only the upper branch pays excess over par, with limiting mass 1/6.
    let expected = 100.0 + 100.0 * sigma * (3.0 * dt).sqrt() / 6.0;
    assert!((p.total_price - expected).abs() < 2e-12);
}

#[test]
fn trees_capture_tiny_default_probability() {
    let mut t = spec(1);
    t.maturity_redemption_pct = 1e-18;
    t.conversion.suspension_windows.push(ConversionSuspension {
        start_date: t.maturity_date,
        end_date: t.maturity_date,
    });
    let c = resolve(t);
    let h = 1e-18;
    let m = common::flat_market(valuation(), vec![1.0], 0.0, Some(h), 1.0, 0.0, None);
    let d = DiagnosticsRequest {
        include_probabilities: true,
        ..diagnostics()
    };
    let f = price_tf_lattice(&c, &m, &TfLatticeConfig::default(), &d).unwrap();
    let w = price_willow_tree_cb(&c, &m, &WillowTreeConfig::default(), &d).unwrap();
    let p = h / 365.0;
    assert!((f.outcome_probabilities().unwrap()[3] / p - 1.0).abs() < 1e-13);
    for value in [f.total_price, w.total_price, f.bond_floor, w.bond_floor] {
        assert!((value / (1e-18 + 40.0 * p) - 1.0).abs() < 1e-13);
    }
}

#[test]
fn willow_resolves_the_five_quantile_one_day_atm_law() {
    let c = resolve(spec(1));
    let sigma = 2e-8_f64;
    let m = market(100.0, sigma, 0.0, 0.0);
    let cfg = WillowTreeConfig {
        spatial_nodes: 5,
        ..Default::default()
    };
    let p = price_willow_tree_cb(&c, &m, &cfg, &diagnostics()).unwrap();
    // The central node and two extremes are the only feasible centered triple.
    let a = ql_math::inv_norm_cdf(0.1_f64).abs();
    let b = ql_math::inv_norm_cdf(0.3_f64).abs();
    let outer = a * (2.5 / (a * a + b * b)).sqrt();
    let expected = 100.0 + 100.0 * sigma / 365_f64.sqrt() / (2.0 * outer);
    assert!((p.total_price - expected).abs() < 2e-12);
}

#[test]
fn willow_rejects_nonfinite_mandatory_payoffs() {
    let mut t = spec(1);
    t.conversion.initial_price = 1.0;
    t.conversion.initial_ratio = 100.0;
    t.conversion.mandatory_conversion_date = Some(t.maturity_date);
    let r = price_willow_tree_cb(
        &resolve(t),
        &market(f64::MAX * 0.1, 0.0, 0.0, 0.0),
        &WillowTreeConfig::default(),
        &diagnostics(),
    );
    assert!(matches!(r, Err(CbPricingError::NonFiniteResult)));
}
