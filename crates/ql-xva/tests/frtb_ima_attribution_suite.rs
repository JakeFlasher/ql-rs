//! Integration tests for Basel III `MAR30–MAR33` `FRTB-IMA` capital (`frtb_ima`) and
//! single-reverse-pass DAG attribution, Bland-Simplex Clarke subdifferential vertex filtering,
//! Scaringi–Bianchetti stratified antithetic Shapley allocation, and selective interval `ES`
//! repricing (`frtb_ima_attribution`).

use ql_ad::Dual;
use ql_xva::{
    BaselFrtbImaError, BaselFrtbImaSpec, BlandSimplexStatus, DEFAULT_IMA_CONFIDENCE,
    DEFAULT_RHO_IMCC, DEFAULT_RHO_SES, Ima90BlockScenarioSet, ImaDagScenarioBook,
    ImaDeskBacktestPlatInput, ImaDeskClassification, ImaDeskCoalitionSlice, ImaLiquidityHorizon,
    ImaLiveHistoricalDay, ImaMultiDeskBook, ImaPeriodSet, ImaRiskClass, ImaRollingHistoryMode,
    ImaScope, NmrfStressBucket, PlatZone, ShapleyAllocationMode, TradeNmrfContribution,
    allocate_frtb_ima_shapley_stratified, analyze_es_clarke_subdifferential,
    assess_desk_backtest_and_plat, attribute_frtb_ima_acr_dag, basel_backtesting_multiplier,
    basel_backtesting_plus_factor, compute_basel_frtb_ima, compute_empirical_es_975,
    compute_empirical_es_acerbi_tasche, compute_imcc_90_blocks, compute_nmrf_ses,
    compute_spearman_rank_correlation, compute_two_sample_ks_statistic,
    enclose_es_selective_interval, evaluate_frtb_ima_acr_from_dag_book, evaluate_rfet_eligibility,
    evaluate_rfet_eligibility_as_of, filter_realizable_clarke_es_vertices,
    solve_lp_two_phase_bland, try_compute_basel_frtb_ima, try_compute_basel_frtb_ima_with_joint_sa,
    try_compute_nmrf_ses,
};

fn make_250d_desk(desk_id: &str, sa_cap: f64, mode: &str) -> ImaDeskBacktestPlatInput {
    let mut hpl = Vec::with_capacity(250);
    let mut rtpl = Vec::with_capacity(250);
    let mut var_99 = vec![2.8_f64; 250];
    let var_975 = vec![2.1_f64; 250];

    for t in 0..250 {
        let base = ((t as f64) - 125.0) * 0.01;
        match mode {
            "green" => {
                // r_S == 1.0 > 0.80 and KS == 5/250 == 0.02 < 0.09 -> Green
                hpl.push(base);
                rtpl.push(base + 0.05);
            }
            "amber" => {
                // r_S == 1.0 > 0.80 and KS == 26/250 == 0.104 in [0.09, 0.12] -> Amber
                hpl.push(base);
                rtpl.push(base + 0.26);
            }
            "red" => {
                // r_S == -1.0 < 0.70 -> Red
                hpl.push(base);
                rtpl.push(-base);
            }
            "disqualified" => {
                hpl.push(base);
                rtpl.push(base);
                if t < 15 {
                    hpl[t] = -4.0;
                    rtpl[t] = -4.0;
                    var_99[t] = 2.5;
                }
            }
            _ => unreachable!("unknown desk test mode"),
        }
    }

    ImaDeskBacktestPlatInput {
        desk_id: desk_id.to_owned(),
        standalone_sa_capital: sa_cap,
        apl_250d: Some(hpl.clone()),
        hpl_250d: hpl,
        rtpl_250d: rtpl,
        var_99_250d: var_99,
        var_975_250d: var_975,
    }
}

fn make_synthetic_90_blocks(scale: f64, rc_to_fc_ratio: f64) -> Ima90BlockScenarioSet {
    Ima90BlockScenarioSet::from_fn(|scope, horizon, period| {
        let c = scope.index() as f64;
        let j = horizon.index() as f64;
        let period_mult = match period {
            ImaPeriodSet::FullCurrent => 1.0,
            ImaPeriodSet::ReducedCurrent => rc_to_fc_ratio,
            ImaPeriodSet::ReducedStressed => 1.45,
        };
        let scope_mult = if scope == ImaScope::All {
            2.2
        } else {
            0.55 + 0.08 * c
        };
        let hor_mult = 1.0 - 0.08 * j;
        (0..250)
            .map(|s| {
                let sf = s as f64;
                let tail_bump = if s < 10 {
                    4.5 - 0.35 * sf
                } else {
                    -0.5 + (sf * 0.13).sin()
                };
                scale
                    * period_mult
                    * scope_mult
                    * hor_mult
                    * (1.2 + tail_bump + 0.017 * c * (sf * 0.29).cos())
            })
            .collect()
    })
}

fn build_dag_book(
    rolling_history: ImaRollingHistoryMode,
    include_amber: bool,
    include_red: bool,
) -> ImaDagScenarioBook {
    let m_trades = 5;
    let s_len = 100;

    let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|k| {
        std::array::from_fn(|j| {
            std::array::from_fn(|p| {
                let h_scale = 1.0 / (1.0 + 0.14 * (j as f64));
                let kf = (k + 1) as f64;
                let jf = j as f64;
                (0..s_len)
                    .map(|s| {
                        let sf = s as f64;
                        let f_core = 2.8 * (0.37 * sf + 0.53 * kf + 0.21 * jf).sin()
                            + 0.9 * (0.19 * sf + 0.41 * kf).cos();
                        let f_basis = 0.95 * (0.61 * sf + 0.29 * kf + 0.13 * jf).cos();
                        let f_stress = 4.1 * (0.43 * sf + 0.31 * kf + 0.17 * jf).sin()
                            + 1.3 * (0.23 * sf + 0.37 * kf).cos();
                        (0..m_trades)
                            .map(|m| {
                                let mf = m as f64;
                                let beta_core = 0.35 * (0.70 + 0.25 * mf) * h_scale;
                                let beta_basis = 0.35
                                    * (if m % 2 == 0 { 0.45 } else { -0.20 })
                                    * (1.0 + 0.08 * kf)
                                    * h_scale;
                                match p {
                                    // FullCurrent includes both core and basis factors
                                    0 => beta_core * f_core + beta_basis * f_basis,
                                    // ReducedCurrent omits basis factor and scales core to ~85% coverage
                                    1 => 0.85 * beta_core * f_core,
                                    // ReducedStressed evaluates reduced set on stressed shocks
                                    2 => beta_core * f_stress,
                                    _ => unreachable!(),
                                }
                            })
                            .collect()
                    })
                    .collect()
            })
        })
    });

    let nmrf_buckets = vec![
        TradeNmrfContribution::IdiosyncraticCsr(vec![1.2, 0.4, -0.2, 0.8, 0.3]),
        TradeNmrfContribution::IdiosyncraticCsr(vec![0.5, 1.1, 0.6, -0.1, 0.4]),
        TradeNmrfContribution::IdiosyncraticEquity(vec![0.9, 0.3, 1.4, 0.2, -0.1]),
        TradeNmrfContribution::NonIdiosyncratic(vec![1.5, 0.7, 0.9, 1.1, 0.5]),
        TradeNmrfContribution::NonIdiosyncratic(vec![0.6, 1.3, 0.4, 0.8, 1.0]),
    ];

    let mut desks = vec![ImaDeskClassification {
        desk_id: "rates_green".to_owned(),
        zone: PlatZone::Green,
    }];
    if include_amber {
        desks.push(ImaDeskClassification {
            desk_id: "credit_amber".to_owned(),
            zone: PlatZone::Amber,
        });
    }
    if include_red {
        desks.push(ImaDeskClassification {
            desk_id: "exotics_red".to_owned(),
            zone: PlatZone::Red,
        });
    }

    let d_len = desks.len();
    // Large standalone SA ensures SA_{G U A} > C_A so the Amber PLAT surcharge H > 0 is strictly active!
    let trade_desk_sa: Vec<Vec<f64>> = (0..m_trades)
        .map(|m| {
            (0..d_len)
                .map(|d| match d {
                    0 => 42.0 + 5.5 * (m as f64),
                    1 => 36.0 + 4.0 * ((m * 2) as f64),
                    _ => 12.0 + 2.5 * (m as f64),
                })
                .collect()
        })
        .collect();

    let trade_drc_ima = vec![3.4, 2.1, 4.7, 1.9, 2.8];

    ImaDagScenarioBook {
        num_trades: m_trades,
        trade_weights: None,
        risk_class_blocks,
        all_scope_blocks: None,
        nmrf_buckets,
        desks,
        trade_desk_sa,
        trade_drc_ima,
        bank_wide_var_99_exceptions: 6, // m_c = 1.76
        rolling_history,
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    }
}

#[test]
fn empirical_shortfall_preserves_positive_tail_mass_and_finite_extreme_losses() {
    let losses: Vec<_> = (0..20).map(|i| i as f64).collect();
    let alpha = 1.0_f64.next_down();
    let es = compute_empirical_es_acerbi_tasche(&losses, alpha).unwrap();
    assert_eq!(es.es, 19.);
    assert!(es.tail_fractional_weight > 0.0);
    for level in [1e308, -1e308, f64::MAX, -f64::MAX, f64::from_bits(1)] {
        let losses = [level; 200];
        assert_eq!(compute_empirical_es_975(&losses).unwrap(), level);
        let enclosure =
            enclose_es_selective_interval(&[(level, level); 200], DEFAULT_IMA_CONFIDENCE).unwrap();
        assert!(enclosure.es_lo.is_finite() && enclosure.es_hi.is_finite());
        assert!(enclosure.es_lo <= level && level <= enclosure.es_hi);
        assert_eq!(
            enclosure
                .reprice_exact_es_selectively(|s| losses[s])
                .unwrap(),
            level
        );
        assert!(matches!(
            enclosure.reprice_exact_es_selectively(|_| f64::NAN),
            Err(BaselFrtbImaError::NonFiniteInput(_))
        ));
    }
}

#[test]
fn signed_tail_and_zero_confidence_are_consistent_between_es_paths() {
    let mut x = vec![-1e26; 20];
    x[0] = 1e26;
    x[1] = 1.;
    let es = compute_empirical_es_acerbi_tasche(&x, 0.85).unwrap();
    assert_eq!(es.es, 1. / 3.);
    let intervals: Vec<_> = x.iter().map(|&v| (v, v)).collect();
    let box_es = enclose_es_selective_interval(&intervals, 0.85).unwrap();
    assert_eq!(
        box_es.reprice_exact_es_selectively(|i| x[i]).unwrap(),
        es.es
    );
    assert!(box_es.es_lo <= es.es && es.es <= box_es.es_hi);
    let mut ties = [-1.; 40];
    ties[0] = -0.;
    ties[1] = 0.;
    let es = compute_empirical_es_acerbi_tasche(&ties, 0.975).unwrap();
    assert_eq!(&es.sorted_scenario_indices[..2], &[0, 1]);
    for alpha in [0., 1., -0., f64::NAN] {
        assert!(compute_empirical_es_acerbi_tasche(&x, alpha).is_err());
        assert!(enclose_es_selective_interval(&intervals, alpha).is_err());
    }
}

#[test]
fn nmrf_hessian_vanishes_for_parallel_stresses_and_keeps_transverse_curvature() {
    use ql_ad::{Dual2, TapeScope, TapeVar};
    let n = 2_f64.powi(-640);
    let scale = Dual2::<2>::variable(n, 0);
    let shift = Dual2::variable(0., 1);
    let buckets = [
        NmrfStressBucket::IdiosyncraticCsr(scale * 3. + shift),
        NmrfStressBucket::IdiosyncraticCsr(scale * 4.),
    ];
    let x = try_compute_nmrf_ses(&buckets, 0.6).unwrap().total_ses;
    assert_eq!(x.val / n, 5.);
    assert_eq!(x.d1, [5., 0.6]);
    assert_eq!(x.d2[0], [0., 0.]);
    assert!((x.d2[1][1] * n - 16. / 125.).abs() < 1e-14);

    let guard = TapeScope::guard_with_hessian();
    let k: TapeVar<f64> = TapeScope::with_active(|t| t.input(n));
    let sys = [
        NmrfStressBucket::NonIdiosyncratic(k * 2.),
        NmrfStressBucket::NonIdiosyncratic(k * 3.),
        NmrfStressBucket::NonIdiosyncratic(k * 4.),
    ];
    let value = try_compute_nmrf_ses(&sys, 0.6).unwrap().total_ses;
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&value, &[k]);
    let expected = (0.36_f64 * 81. + 0.64 * 29.).sqrt();
    assert!((g[0] - expected).abs() < 1e-14);
    assert_eq!(h[0][0], 0.);
}

#[test]
fn liquidity_cascade_and_dag_are_homogeneous_across_market_units() {
    for size in [1.0, 1e160, 1e-170] {
        let losses = |p: ImaPeriodSet| {
            if p == ImaPeriodSet::ReducedCurrent {
                0.8 * size
            } else {
                size
            }
        };
        let scenarios = Ima90BlockScenarioSet::from_fn(|scope, _, p| {
            let mult = if scope == ImaScope::All { 5.0 } else { 1.0 };
            vec![mult * losses(p); 40]
        });
        let result = compute_imcc_90_blocks(&scenarios, DEFAULT_IMA_CONFIDENCE, 0.5, true).unwrap();
        let expected = 5. * 12.0_f64.sqrt() * 1.25;
        assert!((result.imcc_total / size - expected).abs() < 1e-12);
        assert!((result.reduced_set_coverage_ratio - 0.8).abs() < 1e-14);
        assert!(
            result
                .stress_ratios
                .iter()
                .all(|r| (r - 1.25).abs() < 1e-14)
        );

        let mut book = build_dag_book(ImaRollingHistoryMode::StationaryCurrentDay, false, false);
        book.num_trades = 1;
        book.bank_wide_var_99_exceptions = 0;
        book.trade_desk_sa = vec![vec![0.]];
        book.trade_drc_ima = vec![0.];
        book.nmrf_buckets = vec![TradeNmrfContribution::IdiosyncraticCsr(vec![size])];
        book.risk_class_blocks = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                std::array::from_fn(|p| vec![vec![losses(ImaPeriodSet::ALL[p])]; 40])
            })
        });
        let attr = attribute_frtb_ima_acr_dag(&book).unwrap();
        assert!((attr.imcc_current / size - expected).abs() < 1e-12);
        assert!((attr.trade_acr_attributions[0] / size - (1.5 * expected + 1.)).abs() < 1e-12);
        assert!((attr.euler_conservation_residual / size).abs() < 1e-12);
        assert!(
            attr.scope_ratio_cancellation_residuals
                .iter()
                .all(|v| v / size < 1e-12)
        );
        assert!(
            attr.scenario_date_adjoints
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .all(|v| v.is_finite())
        );
    }
    let huge = Ima90BlockScenarioSet::from_fn(|_, _, _| vec![f64::MAX; 40]);
    assert!(matches!(
        compute_imcc_90_blocks(&huge, DEFAULT_IMA_CONFIDENCE, 0.5, true),
        Err(BaselFrtbImaError::NonFiniteInput(_))
    ));
}

#[test]
fn aggregate_systematic_nmrf_gradients_are_scale_invariant() {
    let mut book = build_dag_book(ImaRollingHistoryMode::StationaryCurrentDay, false, false);
    book.num_trades = 1;
    book.bank_wide_var_99_exceptions = 0;
    book.trade_desk_sa = vec![vec![0.]];
    book.trade_drc_ima = vec![0.];
    book.risk_class_blocks = std::array::from_fn(|_| {
        std::array::from_fn(|_| std::array::from_fn(|_| vec![vec![0.]; 40]))
    });
    let size = 1e308;
    book.nmrf_buckets = vec![TradeNmrfContribution::NonIdiosyncratic(vec![size]); 2];
    let expected = (2. + 2. * book.rho_ses * book.rho_ses).sqrt();
    let r = attribute_frtb_ima_acr_dag(&book).unwrap();
    assert!((r.acr_total / size - expected).abs() < 2e-14);
    assert!((r.trade_acr_attributions[0] / size - expected).abs() < 2e-14);
}

#[test]
fn historical_means_preserve_extreme_but_finite_charges() {
    let size = 4e306;
    let prior = vec![(size, size); 59];
    let mut book = build_dag_book(
        ImaRollingHistoryMode::FrozenPrior59Days(prior.clone()),
        false,
        false,
    );
    book.bank_wide_var_99_exceptions = 7;
    book.trade_drc_ima.fill(0.);
    let spec = BaselFrtbImaSpec {
        imcc_scenarios: make_synthetic_90_blocks(1., 1.),
        nmrf_buckets: vec![],
        desks: vec![make_250d_desk("g", 10., "green")],
        joint_eligible_sa_override: None,
        drc_ima: 0.,
        bank_wide_var_99_exceptions: 7,
        prior_59_days_imcc_ses: Some(prior),
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    };
    let expected = (59. / 60.) * (1.83 + 1.);
    let scalar = try_compute_basel_frtb_ima(&spec).unwrap();
    let dag = attribute_frtb_ima_acr_dag(&book).unwrap();
    assert!((scalar.acr_total / size - expected).abs() < 2e-14);
    assert!((dag.acr_total / size - expected).abs() < 2e-14);
    assert!(dag.euler_conservation_residual / size < 2e-14);
}

#[test]
fn mar32_18_uses_the_worse_series_and_counts_unavailable_actuals() {
    let mut desk = make_250d_desk("rates", 100., "green");
    // Disjoint outliers count separately in each series. The larger
    // count is the regulatory result, even if the outlier days differ.
    desk.apl_250d.as_mut().unwrap()[..12].fill(-3.);
    desk.hpl_250d[12..17].fill(-3.);
    desk.rtpl_250d[12..17].fill(-3.);
    let r = assess_desk_backtest_and_plat(&desk).unwrap();
    assert_eq!((r.var_99_exceptions, r.var_975_exceptions), (12, 12));
    assert_eq!(r.zone, PlatZone::Green);
    desk.apl_250d.as_mut().unwrap()[12] = -3.;
    assert_eq!(
        assess_desk_backtest_and_plat(&desk).unwrap().zone,
        PlatZone::BacktestDisqualified
    );
    desk.apl_250d = None;
    let r = assess_desk_backtest_and_plat(&desk).unwrap();
    assert_eq!((r.var_99_exceptions, r.var_975_exceptions), (250, 250));
    assert_eq!(r.zone, PlatZone::BacktestDisqualified);
    assert!(!r.ima_eligible);

    let spec = BaselFrtbImaSpec {
        imcc_scenarios: make_synthetic_90_blocks(1., 1.),
        nmrf_buckets: vec![],
        desks: vec![desk],
        joint_eligible_sa_override: None,
        drc_ima: 5.,
        bank_wide_var_99_exceptions: 7,
        prior_59_days_imcc_ses: None,
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    };
    let report = try_compute_basel_frtb_ima(&spec).unwrap();
    assert_eq!(report.sa_fallback, 100.);
    assert_eq!(report.acr_total, 100.);
}

#[test]
fn mar33_joint_sa_matches_each_single_desk_group() {
    let mut missing = make_250d_desk("missing", 80., "green");
    missing.apl_250d = None;
    let mut spec = BaselFrtbImaSpec {
        imcc_scenarios: Ima90BlockScenarioSet::from_fn(|_, _, _| vec![0.; 250]),
        nmrf_buckets: vec![],
        desks: vec![missing.clone()],
        joint_eligible_sa_override: None,
        drc_ima: 0.,
        bank_wide_var_99_exceptions: 7,
        prior_59_days_imcc_ses: None,
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    };
    let joint = try_compute_basel_frtb_ima_with_joint_sa;
    assert_eq!(joint(&spec, 80., 80.).unwrap().acr_total, 80.);
    assert!(matches!(
        joint(&spec, 0., 0.),
        Err(BaselFrtbImaError::InvalidParameter(_))
    ));

    spec.desks[0] = make_250d_desk("amber", 120., "amber");
    assert_eq!(joint(&spec, 0., 120.).unwrap().acr_total, 60.);
    spec.joint_eligible_sa_override = Some(0.);
    assert!(matches!(
        joint(&spec, 0., 0.),
        Err(BaselFrtbImaError::InvalidParameter(_))
    ));

    // Each group still has one desk, while all-desk SA can diversify.
    spec.desks.push(missing);
    spec.joint_eligible_sa_override = Some(120.);
    assert_eq!(joint(&spec, 80., 125.).unwrap().acr_total, 125.);
    assert!(joint(&spec, 80_f64.next_down(), 125.).is_err());
    spec.joint_eligible_sa_override = Some(120_f64.next_up());
    assert!(joint(&spec, 80., 125.).is_err());
}

#[test]
fn mar32_constant_rank_series_cannot_qualify_for_ima() {
    let variable = [1., 2., 2.];
    let flat = [0., -0., 0.];
    for (a, b) in [(flat, flat), (flat, variable), (variable, flat)] {
        assert!(matches!(
            compute_spearman_rank_correlation(&a, &b),
            Err(BaselFrtbImaError::InvalidParameter(_))
        ));
    }

    let mut desk = make_250d_desk("flat", 1e6, "green");
    desk.hpl_250d.fill(0.);
    desk.rtpl_250d.fill(0.);
    assert!(matches!(
        assess_desk_backtest_and_plat(&desk),
        Err(BaselFrtbImaError::InvalidParameter(_))
    ));
    // Tied observations with positive rank variance remain valid.
    desk.hpl_250d[0] = 1.;
    desk.rtpl_250d[0] = 1.;
    assert_eq!(
        assess_desk_backtest_and_plat(&desk).unwrap().zone,
        PlatZone::Green
    );
}

#[test]
fn mar32_bank_wide_exceptions_are_bounded_by_trading_days() {
    let mut spec = BaselFrtbImaSpec {
        imcc_scenarios: make_synthetic_90_blocks(1., 1.),
        nmrf_buckets: vec![],
        desks: vec![make_250d_desk("g", 10., "green")],
        joint_eligible_sa_override: None,
        drc_ima: 0.,
        bank_wide_var_99_exceptions: 250,
        prior_59_days_imcc_ses: None,
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    };
    assert_eq!(try_compute_basel_frtb_ima(&spec).unwrap().m_c, 2.);
    let mut book = build_dag_book(ImaRollingHistoryMode::StationaryCurrentDay, false, false);
    for count in [251, usize::MAX] {
        spec.bank_wide_var_99_exceptions = count;
        book.bank_wide_var_99_exceptions = count;
        assert!(matches!(
            try_compute_basel_frtb_ima(&spec),
            Err(BaselFrtbImaError::InvalidParameter(_))
        ));
        assert!(matches!(
            evaluate_frtb_ima_acr_from_dag_book(&book),
            Err(BaselFrtbImaError::InvalidParameter(_))
        ));
    }
}

#[test]
fn mar32_42_exact_ks_boundary_keeps_the_desk_eligible() {
    let mut desk = make_250d_desk("boundary", 70.0, "green");
    desk.hpl_250d = (0..250).map(f64::from).collect();
    for (shift, zone) in [
        (22, PlatZone::Green),
        (23, PlatZone::Amber),
        (29, PlatZone::Amber),
        (30, PlatZone::Amber),
        (31, PlatZone::Red),
    ] {
        desk.rtpl_250d = desk.hpl_250d.iter().map(|x| x + f64::from(shift)).collect();
        let assessed = assess_desk_backtest_and_plat(&desk).unwrap();
        assert_eq!(assessed.ks_statistic, f64::from(shift) / 250.);
        assert_eq!(assessed.zone, zone);
        assert_eq!(assessed.ima_eligible, zone != PlatZone::Red);
    }
    assert_eq!(
        compute_two_sample_ks_statistic(&[1., 2., 3.], &[1., 1., 3., 3.]).unwrap(),
        1. / 6.
    );
}

#[test]
fn rfet_counts_distinct_days_across_every_ninety_day_window() {
    let repeated = evaluate_rfet_eligibility(&[100; 100]);
    assert_eq!(
        (
            repeated.observation_count_in_window,
            repeated.distinct_day_count
        ),
        (100, 1)
    );
    assert!(!repeated.is_modellable);
    let recent: Vec<u32> = (0..24).collect();
    assert!(!evaluate_rfet_eligibility(&recent).passes_standard_24_rule);

    // Every 90-day window contains at least four prices despite the 40-day gap.
    let spread: Vec<u32> = (0..=360)
        .step_by(10)
        .filter(|x| !(161..200).contains(x))
        .collect();
    let r = evaluate_rfet_eligibility(&spread);
    assert_eq!(r.max_consecutive_gap_days, 40);
    assert!(r.passes_standard_24_rule);
    let mut at_boundary: Vec<_> = (0..99).map(|d| u32::MAX - d).collect();
    at_boundary.push(u32::MAX - 365);
    let outside = evaluate_rfet_eligibility(&at_boundary);
    assert_eq!(outside.observation_count_in_window, 99);
    assert!(!outside.passes_seasonal_100_rule);
    at_boundary.push(u32::MAX - 364);
    assert!(evaluate_rfet_eligibility(&at_boundary).passes_seasonal_100_rule);
}

#[test]
fn rfet_as_of_matches_direct_enumeration_of_all_windows() {
    use std::collections::BTreeSet;
    let mut seed = 0x1435_3491_u32;
    for n in 0..512 {
        let as_of = [0, 90, 364, 366, 500, u32::MAX][n % 6];
        let days: Vec<_> = (0..n % 170)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                as_of.saturating_sub(390).saturating_add(seed % 450)
            })
            .collect();
        let start = as_of as i64 - 364;
        let in_window: Vec<_> = days
            .iter()
            .map(|&d| d as i64)
            .filter(|d| (start..=as_of as i64).contains(d))
            .collect();
        let dates: BTreeSet<_> = in_window.iter().copied().collect();
        let gap = if in_window.len() < 2 {
            365
        } else {
            dates
                .iter()
                .zip(dates.iter().skip(1))
                .map(|(a, b)| b - a)
                .max()
                .unwrap_or(0) as u32
        };
        let all_windows = (start..=start + 275).all(|d| dates.range(d..d + 90).count() >= 4);
        let got = evaluate_rfet_eligibility_as_of(&days, as_of);
        assert_eq!(got.observation_count_in_window, in_window.len());
        assert_eq!(got.distinct_day_count, dates.len());
        assert_eq!(got.max_consecutive_gap_days, gap);
        assert_eq!(
            got.passes_standard_24_rule,
            dates.len() >= 24 && all_windows
        );
        assert_eq!(got.passes_seasonal_100_rule, dates.len() >= 100);
    }
    let regular: Vec<_> = (0..24).map(|i| i * 15).collect();
    assert!(evaluate_rfet_eligibility(&regular).is_modellable);
    assert!(!evaluate_rfet_eligibility_as_of(&regular, 435).is_modellable);
}

#[test]
fn amber_surcharge_subtracts_drc_in_each_shapley_coalition() {
    let make = |name: &str, zone, sa, drc| ImaDeskCoalitionSlice {
        desk_id: name.to_owned(),
        zone,
        standalone_sa_capital: sa,
        drc_ima_contribution: drc,
        imcc_scenarios: Ima90BlockScenarioSet::from_fn(|_, _, _| vec![0.; 40]),
        nmrf_buckets: vec![],
    };
    let book = ImaMultiDeskBook {
        desks: vec![
            make("g", PlatZone::Green, 60., 10.),
            make("a", PlatZone::Amber, 40., 20.),
        ],
        bank_wide_var_99_exceptions: 7,
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
    };
    let exact =
        allocate_frtb_ima_shapley_stratified(&book, ShapleyAllocationMode::ExactBitmask).unwrap();
    // Singleton charges 10 and 30. Joint charge 30 + 0.5 * 0.4 * (100 - 30).
    assert_eq!(exact.grand_coalition_acr, 44.);
    assert_eq!(exact.shapley_allocations, vec![12., 32.]);
}

#[test]
fn basel_mar30_mar33_full_capital_engine_rfet_plat_and_rolling_acr() {
    assert_eq!(ImaRiskClass::ALL.len(), 5);
    let expected_w_sq = [1.0, 1.0, 2.0, 2.0, 6.0];
    for (hor, w_sq_ref) in ImaLiquidityHorizon::ALL.into_iter().zip(expected_w_sq) {
        assert!((hor.cascade_weight().powi(2) - w_sq_ref).abs() < 1e-14);
    }

    // 1. Exact S = 250, alpha = 0.975 Acerbi-Tasche ES check: 250 * 0.025 = 6.25 -> (sum_{i=1}^6 L_(i) + 0.25 L_(7)) / 6.25
    let mut losses: Vec<f64> = (0..250).map(|i| (i as f64) * 0.2 - 60.0).collect();
    // Make top 8 values explicitly known and test deterministic tie-breaking:
    losses[10] = 100.0;
    losses[20] = 95.0;
    losses[30] = 90.0;
    losses[40] = 85.0;
    losses[50] = 80.0;
    losses[60] = 75.0;
    losses[70] = 72.0;
    losses[80] = 72.0; // tie at rank 7 & 8
    let es_res = compute_empirical_es_acerbi_tasche(&losses, DEFAULT_IMA_CONFIDENCE).unwrap();
    let expected_es = (100.0 + 95.0 + 90.0 + 85.0 + 80.0 + 75.0 + 0.25 * 72.0) / 6.25;
    assert!((es_res.es - expected_es).abs() < 1e-13);
    assert!((compute_empirical_es_975(&losses).unwrap() - expected_es).abs() < 1e-13);
    assert_eq!(es_res.tail_full_count, 6);
    assert!((es_res.tail_fractional_weight - 0.25).abs() < 1e-15);
    assert_eq!(es_res.sorted_scenario_indices[6], 70);
    assert_eq!(es_res.sorted_scenario_indices[7], 80);

    // 2. MAR31.13 RFET eligibility checks
    let obs_24_valid: Vec<u32> = (0..24).map(|k| k * 15).collect();
    let rfet_ok = evaluate_rfet_eligibility(&obs_24_valid);
    assert!(rfet_ok.is_modellable);
    assert!(rfet_ok.passes_standard_24_rule);
    assert_eq!(rfet_ok.max_consecutive_gap_days, 15);

    let mut obs_24_gap45: Vec<u32> = (0..12).map(|k| k * 10).collect();
    obs_24_gap45.extend((0..12).map(|k| 110 + 45 + k * 10));
    let rfet_gap_fail = evaluate_rfet_eligibility(&obs_24_gap45);
    assert_eq!(rfet_gap_fail.observation_count_in_window, 24);
    assert_eq!(rfet_gap_fail.max_consecutive_gap_days, 45);
    assert!(!rfet_gap_fail.passes_standard_24_rule);
    assert!(!rfet_gap_fail.is_modellable);

    let mut obs_105_gap45: Vec<u32> = (0..55).map(|k| k * 2).collect();
    obs_105_gap45.extend((0..50).map(|k| 108 + 45 + k * 2));
    let rfet_seasonal_pass = evaluate_rfet_eligibility(&obs_105_gap45);
    assert_eq!(rfet_seasonal_pass.observation_count_in_window, 105);
    assert_eq!(rfet_seasonal_pass.max_consecutive_gap_days, 45);
    assert!(!rfet_seasonal_pass.passes_standard_24_rule);
    assert!(rfet_seasonal_pass.passes_seasonal_100_rule);
    assert!(rfet_seasonal_pass.is_modellable);

    // 3. MAR33.12 75% reduced-set gate rejection when ES_RC(All)/ES_FC(All) < 0.75
    let low_coverage_blocks = make_synthetic_90_blocks(10.0, 0.68);
    let err = compute_imcc_90_blocks(
        &low_coverage_blocks,
        DEFAULT_IMA_CONFIDENCE,
        DEFAULT_RHO_IMCC,
        true,
    )
    .unwrap_err();
    match err {
        BaselFrtbImaError::InsufficientReducedSetCoverage { ratio } => {
            assert!((ratio - 0.68).abs() < 1e-12);
        }
        other => panic!("expected InsufficientReducedSetCoverage, got {other:?}"),
    }

    // 4. NMRF SES (rho_SES = 0.6) + Dual AD check
    let nmrf = vec![
        NmrfStressBucket::IdiosyncraticCsr(3.0_f64),
        NmrfStressBucket::IdiosyncraticCsr(4.0_f64),
        NmrfStressBucket::IdiosyncraticEquity(5.0_f64),
        NmrfStressBucket::IdiosyncraticEquity(12.0_f64),
        NmrfStressBucket::NonIdiosyncratic(6.0_f64),
        NmrfStressBucket::NonIdiosyncratic(10.0_f64),
    ];
    let ses_rep = try_compute_nmrf_ses(&nmrf, DEFAULT_RHO_SES).unwrap();
    let expected_non_id = (0.36 * 16.0_f64.powi(2) + 0.64 * (36.0 + 100.0)).sqrt();
    assert!((ses_rep.idiosyncratic_csr_ses - 5.0).abs() < 1e-14);
    assert!((ses_rep.idiosyncratic_equity_ses - 13.0).abs() < 1e-14);
    assert!((ses_rep.non_idiosyncratic_ses - expected_non_id).abs() < 1e-14);
    assert!((ses_rep.total_ses - (18.0 + expected_non_id)).abs() < 1e-13);

    let nmrf_dual = vec![
        NmrfStressBucket::NonIdiosyncratic(Dual::<2>::variable(6.0, 0)),
        NmrfStressBucket::NonIdiosyncratic(Dual::<2>::variable(10.0, 1)),
    ];
    let ses_dual = compute_nmrf_ses(&nmrf_dual, DEFAULT_RHO_SES);
    assert!((ses_dual.val - expected_non_id).abs() < 1e-14);
    let expected_d0 = (0.36 * 16.0 + 0.64 * 6.0) / expected_non_id;
    assert!((ses_dual.d[0] - expected_d0).abs() < 1e-13);

    // 5. MAR32 Spearman mid-rank tie handling, KS statistic, traffic-light zones, and m_c table
    let tied_x = [1.0, 2.0, 2.0, 4.0, 5.0, 5.0, 5.0, 8.0];
    let tied_y = [10.0, 20.0, 20.0, 40.0, 50.0, 50.0, 50.0, 80.0];
    assert!((compute_spearman_rank_correlation(&tied_x, &tied_y).unwrap() - 1.0).abs() < 1e-14);
    assert!(compute_two_sample_ks_statistic(&tied_x, &tied_x).unwrap() < 1e-15);

    let expected_mc = [
        (0, 1.50),
        (4, 1.50),
        (5, 1.70),
        (6, 1.76),
        (7, 1.83),
        (8, 1.88),
        (9, 1.92),
        (10, 2.00),
        (15, 2.00),
    ];
    for (exc, mc_ref) in expected_mc {
        let mc = basel_backtesting_multiplier(exc);
        let k_bt = basel_backtesting_plus_factor(exc);
        assert!((mc - mc_ref).abs() < 1e-15);
        assert!((1.5 + k_bt - mc_ref).abs() < 1e-15);
    }

    let d_green = make_250d_desk("desk_green", 180.0, "green");
    let d_amber = make_250d_desk("desk_amber", 120.0, "amber");
    let d_red = make_250d_desk("desk_red", 75.0, "red");
    let d_disq = make_250d_desk("desk_disq", 55.0, "disqualified");

    assert_eq!(
        assess_desk_backtest_and_plat(&d_green).unwrap().zone,
        PlatZone::Green
    );
    assert_eq!(
        assess_desk_backtest_and_plat(&d_amber).unwrap().zone,
        PlatZone::Amber
    );
    assert_eq!(
        assess_desk_backtest_and_plat(&d_red).unwrap().zone,
        PlatZone::Red
    );
    assert_eq!(
        assess_desk_backtest_and_plat(&d_disq).unwrap().zone,
        PlatZone::BacktestDisqualified
    );

    // 6. Full BaselFrtbImaSpec with 60-day rolling window, Amber surcharge H > 0, and SA fallback
    let valid_blocks = make_synthetic_90_blocks(2.0, 0.82);
    let prior_59 = vec![(85.0, 30.0); 59];
    let spec = BaselFrtbImaSpec {
        imcc_scenarios: valid_blocks,
        nmrf_buckets: nmrf,
        desks: vec![d_green, d_amber, d_red, d_disq],
        joint_eligible_sa_override: None,
        drc_ima: 24.0,
        bank_wide_var_99_exceptions: 7, // m_c = 1.83
        prior_59_days_imcc_ses: Some(prior_59),
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    };
    let report = try_compute_basel_frtb_ima(&spec).unwrap();
    assert_eq!(report, compute_basel_frtb_ima(&spec));
    assert_eq!(report.k_bt, 0.33);
    assert!((report.m_c - 1.83).abs() < 1e-15);
    assert!(report.rolling_branch_active);
    assert!((report.sa_fallback - (75.0 + 55.0)).abs() < 1e-13);
    assert!((report.x_amber - (120.0 / 300.0)).abs() < 1e-14);
    assert!(report.amber_plat_surcharge_h > 0.0);
    let expected_h = 0.5 * 0.4 * (300.0 - (report.c_a + 24.0));
    assert!((report.amber_plat_surcharge_h - expected_h).abs() < 1e-12);
    assert!((report.acr_total - (report.c_a + expected_h + 24.0 + 130.0)).abs() < 1e-12);

    // Joint SA can diversify within each group and across all desks.
    assert!(try_compute_basel_frtb_ima_with_joint_sa(&spec, 95., 162.).is_err());
    let mut capped = spec.clone();
    capped.joint_eligible_sa_override = Some(275.);
    let cap = try_compute_basel_frtb_ima_with_joint_sa(&capped, 95., 162.).unwrap();
    let ima = report.c_a + 24.;
    assert_eq!(cap.sa_fallback, 95.);
    assert_eq!(cap.x_amber, 0.4);
    assert!((cap.amber_plat_surcharge_h - 0.2 * (275. - ima)).abs() < 1e-12);
    assert_eq!(cap.acr_total, 162.);
    // The excess of IMA over joint eligible SA is added outside the cap.
    capped.joint_eligible_sa_override = Some(ima - 12.);
    let correction = try_compute_basel_frtb_ima_with_joint_sa(&capped, 95., 162.).unwrap();
    assert_eq!(correction.amber_plat_surcharge_h, 0.);
    assert!((correction.acr_total - 174.).abs() < 1e-12);
    for (ineligible, all) in [(f64::NAN, 0.), (0., f64::INFINITY), (-1., 0.), (0., -1.)] {
        assert!(try_compute_basel_frtb_ima_with_joint_sa(&capped, ineligible, all).is_err());
    }
}

fn signed_dag_book(row: [f64; 3]) -> ImaDagScenarioBook {
    let empty = || vec![vec![0.; 3]; 40];
    ImaDagScenarioBook {
        num_trades: 3,
        trade_weights: None,
        desks: vec![ImaDeskClassification {
            desk_id: "X".into(),
            zone: PlatZone::Green,
        }],
        trade_desk_sa: vec![vec![0.]; 3],
        trade_drc_ima: vec![0.; 3],
        risk_class_blocks: std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| empty()))
        }),
        all_scope_blocks: Some(std::array::from_fn(|j| {
            std::array::from_fn(|_| {
                if j == 0 {
                    vec![row.to_vec(); 40]
                } else {
                    empty()
                }
            })
        })),
        nmrf_buckets: vec![],
        rolling_history: ImaRollingHistoryMode::StationaryCurrentDay,
        bank_wide_var_99_exceptions: 0,
        confidence: 0.975,
        rho_imcc: 1.,
        rho_ses: 0.6,
        enforce_75pct_gate: true,
    }
}

#[test]
fn dag_keeps_small_residuals_and_a_finite_price_when_only_the_derivative_overflows() {
    for (outer, middle) in [(1e26, 1.), (1e308, 1e308)] {
        let book = signed_dag_book([outer, middle, -outer]);
        let r = attribute_frtb_ima_acr_dag(&book).unwrap();
        assert_eq!(r.imcc_current, middle);
        assert_eq!(r.acr_total / middle, 1.5);
        assert_eq!(r.euler_conservation_residual, 0.);
        assert_eq!(
            evaluate_frtb_ima_acr_from_dag_book(&book).unwrap(),
            r.acr_total
        );
    }
    let book = signed_dag_book([1.5e308, -1.5e308, 1.]);
    assert_eq!(evaluate_frtb_ima_acr_from_dag_book(&book).unwrap(), 1.5);
    assert!(matches!(
        attribute_frtb_ima_acr_dag(&book),
        Err(BaselFrtbImaError::NonFiniteInput(_))
    ));
}

#[test]
fn dag_rejects_negative_totals_in_all_units_and_invalid_shapes_before_allocating() {
    for n in [1., 1e-22] {
        let mut book = signed_dag_book([1., 0., 0.]);
        book.trade_drc_ima = vec![0., -n, 0.];
        assert!(evaluate_frtb_ima_acr_from_dag_book(&book).is_err());
        book.trade_drc_ima.fill(0.);
        book.trade_desk_sa[0][0] = -n;
        assert!(evaluate_frtb_ima_acr_from_dag_book(&book).is_err());
        book.trade_desk_sa[0][0] = 0.;
        book.nmrf_buckets = vec![TradeNmrfContribution::NonIdiosyncratic(vec![0., -n, 0.])];
        assert!(evaluate_frtb_ima_acr_from_dag_book(&book).is_err());
    }
    let mut book = signed_dag_book([1., 0., 0.]);
    book.num_trades = usize::MAX;
    assert!(matches!(
        attribute_frtb_ima_acr_dag(&book),
        Err(BaselFrtbImaError::InvalidDimension(_))
    ));
}

#[test]
fn single_reverse_pass_dag_acr_euler_ratio_cancellation_and_finite_differences() {
    // Regime A: Current-day dominant (IMCC_{t-1} + SES_{t-1} > m_c * IMCC_60 + SES_60)
    let book_current_dom = build_dag_book(
        ImaRollingHistoryMode::FrozenPrior59Days(vec![(5.0, 2.0); 59]),
        true,
        true,
    );
    let rep_curr = attribute_frtb_ima_acr_dag(&book_current_dom).unwrap();
    assert!(!rep_curr.rolling_branch_active);
    assert!(rep_curr.amber_plat_surcharge_h > 0.0);
    let green: f64 = book_current_dom
        .trade_desk_sa
        .iter()
        .map(|row| row[0])
        .sum();
    let amber: f64 = book_current_dom
        .trade_desk_sa
        .iter()
        .map(|row| row[1])
        .sum();
    let half_share = 0.5 * amber / (green + amber);
    let h = half_share * (green + amber - rep_curr.c_a - rep_curr.drc_ima);
    assert!((rep_curr.amber_plat_surcharge_h - h).abs() < 1e-12);
    let mut bump = book_current_dom.clone();
    bump.trade_drc_ima[0] += 1.0;
    let bumped = attribute_frtb_ima_acr_dag(&bump).unwrap();
    assert!((bumped.acr_total - rep_curr.acr_total - (1.0 - half_share)).abs() < 1e-12);
    assert_eq!(rep_curr.frozen_prior_history_acr, 0.0);
    assert!(
        rep_curr.euler_conservation_residual < 1e-12,
        "Euler residual in current-day dominant regime = {}",
        rep_curr.euler_conservation_residual
    );
    for (c, &res) in rep_curr
        .scope_ratio_cancellation_residuals
        .iter()
        .enumerate()
    {
        let ratio_norm: f64 = rep_curr.scope_ratio_trade_attributions[c]
            .iter()
            .map(|x| x.abs())
            .sum();
        assert!(
            ratio_norm > 1e-3,
            "scope {c} ratio sensitivity should be non-trivial"
        );
        assert!(res < 1e-12, "scope {c} ratio cancellation residual = {res}");
    }

    // Regime B: 60-day rolling-average dominant with frozen prior 59 days (R^{frozen} > 0)
    let book_rolling_frozen = build_dag_book(
        ImaRollingHistoryMode::FrozenPrior59Days(vec![
            (
                rep_curr.imcc_current * 1.05,
                rep_curr.ses_current * 1.05
            );
            59
        ]),
        true,
        true,
    );
    let rep_roll = attribute_frtb_ima_acr_dag(&book_rolling_frozen).unwrap();
    assert!(rep_roll.rolling_branch_active);
    assert!(rep_roll.amber_plat_surcharge_h > 0.0);
    assert!(rep_roll.frozen_prior_history_acr > 0.0);
    assert!(
        rep_roll.euler_conservation_residual < 1e-12,
        "Euler residual in frozen rolling regime = {}",
        rep_roll.euler_conservation_residual
    );
    for &res in &rep_roll.scope_ratio_cancellation_residuals {
        assert!(res < 1e-12);
    }

    // Regime C: All 60 days carry live trade tensors -> R^{frozen} == 0 and sum_m A_m^{ACR} == ACR
    let live_day = ImaLiveHistoricalDay {
        risk_class_blocks: book_rolling_frozen.risk_class_blocks.clone(),
        all_scope_blocks: None,
        nmrf_buckets: book_rolling_frozen.nmrf_buckets.clone(),
    };
    let book_rolling_live = build_dag_book(
        ImaRollingHistoryMode::LivePrior59Days(vec![live_day; 59]),
        true,
        true,
    );
    let rep_live = attribute_frtb_ima_acr_dag(&book_rolling_live).unwrap();
    assert!(rep_live.rolling_branch_active);
    assert_eq!(rep_live.frozen_prior_history_acr, 0.0);
    assert!(rep_live.euler_conservation_residual < 1e-12);

    // Central finite-difference verification (w_m = 1 +/- 1e-6) in both current-dominant and rolling-dominant regimes
    let eps = 1e-6_f64;
    for (book, rep) in [
        (&book_current_dom, &rep_curr),
        (&book_rolling_frozen, &rep_roll),
    ] {
        for m in 0..book.num_trades {
            let mut b_up = book.clone();
            let mut w_up = vec![1.0_f64; book.num_trades];
            w_up[m] += eps;
            b_up.trade_weights = Some(w_up);

            let mut b_dn = book.clone();
            let mut w_dn = vec![1.0_f64; book.num_trades];
            w_dn[m] -= eps;
            b_dn.trade_weights = Some(w_dn);

            let acr_up = evaluate_frtb_ima_acr_from_dag_book(&b_up).unwrap();
            let acr_dn = evaluate_frtb_ima_acr_from_dag_book(&b_dn).unwrap();
            let fd = (acr_up - acr_dn) / (2.0 * eps);
            let diff = (rep.trade_acr_attributions[m] - fd).abs();
            assert!(
                diff < 1e-7,
                "trade {m} DAG attribution {} vs FD {fd} (diff={diff})",
                rep.trade_acr_attributions[m]
            );
        }
    }
}

#[test]
fn selective_tail_validates_indices_before_repricing() {
    let mut enc = enclose_es_selective_interval(&[(1., 1.); 40], 0.975).unwrap();
    let mut calls = 0;
    for forged in [40, 1] {
        enc.straddling_scenario_indices[0] = forged;
        assert!(
            enc.reprice_exact_es_selectively(|_| {
                calls += 1;
                0.
            })
            .is_err()
        );
    }
    assert_eq!(calls, 0);
}

#[test]
fn clarke_vertices_ignore_remote_bulk_and_preserve_finite_large_normals() {
    for bulk in [-10., -1e26, -1e308] {
        let mat = [vec![1., 0.], vec![0., 1.], vec![bulk, 0.]];
        let x = analyze_es_clarke_subdifferential(&mat, &[1., 1.], 2. / 3., 0.).unwrap();
        assert_eq!(x.realizable_vertices, [vec![1., 0.], vec![0., 1.]]);
        assert_eq!(x.directional_derivative(&[0., 1.]).unwrap(), 1.);
        assert_eq!(
            filter_realizable_clarke_es_vertices(&mat, &[1., 1.], 2. / 3., 0.)
                .unwrap()
                .len(),
            2
        );
    }
    let mat = [vec![1e308], vec![1e308], vec![0.], vec![0.]];
    let x = analyze_es_clarke_subdifferential(&mat, &[1.], 0.5, 0.).unwrap();
    assert_eq!(x.es_value, 1e308);
    assert_eq!(x.realizable_vertices, [vec![1e308]]);
    assert!(x.directional_derivative(&[2.]).is_err());
    assert!(analyze_es_clarke_subdifferential(&mat, &[2.], 0.5, 0.).is_err());
}

#[test]
fn bland_simplex_status_is_invariant_to_constraint_and_cost_units() {
    for unit in [1., 1e-14, 1e-150, 1e150] {
        for cost in [unit, 1.] {
            let r = solve_lp_two_phase_bland(&[vec![unit]], &[unit], &[cost], 100).unwrap();
            assert_eq!(r.status, BlandSimplexStatus::Optimal);
            assert_eq!(r.primal, [1.]);
            assert_eq!(r.objective, cost);
        }
        let infeasible = solve_lp_two_phase_bland(&[vec![unit]], &[-unit], &[0.], 100).unwrap();
        assert_eq!(infeasible.status, BlandSimplexStatus::Infeasible);
        let unbounded = solve_lp_two_phase_bland(&[], &[], &[unit], 100).unwrap();
        assert_eq!(unbounded.status, BlandSimplexStatus::Unbounded);
    }
}

#[test]
fn shapley_and_public_coalition_evaluation_validate_masks_and_keep_large_means() {
    use ql_xva::evaluate_desk_coalition_acr;
    let desk = |name: &str, sa| ImaDeskCoalitionSlice {
        desk_id: name.to_owned(),
        zone: PlatZone::Red,
        standalone_sa_capital: sa,
        drc_ima_contribution: 0.,
        imcc_scenarios: Ima90BlockScenarioSet::from_fn(|_, _, _| vec![]),
        nmrf_buckets: vec![],
    };
    let mut book = ImaMultiDeskBook {
        desks: vec![desk("d", 1e308), desk("e", 1e307)],
        bank_wide_var_99_exceptions: 7,
        confidence: 0.975,
        rho_imcc: 0.5,
        rho_ses: 0.6,
    };
    for mode in [
        ShapleyAllocationMode::ExactBitmask,
        ShapleyAllocationMode::StratifiedAntithetic {
            strata_samples_per_size: 10,
            seed: 42,
        },
        ShapleyAllocationMode::NaivePermutationMc {
            num_permutations: 10,
            seed: 42,
        },
    ] {
        let a = allocate_frtb_ima_shapley_stratified(&book, mode).unwrap();
        for (x, y) in a.shapley_allocations.iter().zip([1e308, 1e307]) {
            assert!((*x / y - 1.).abs() < 1e-14, "{a:?}");
        }
        assert!(a.efficiency_residual.is_finite());
    }
    assert!(evaluate_desk_coalition_acr(&book, 4).is_err());
    book.bank_wide_var_99_exceptions = 251;
    assert!(matches!(
        evaluate_desk_coalition_acr(&book, 1),
        Err(BaselFrtbImaError::InvalidParameter(_))
    ));
    book.bank_wide_var_99_exceptions = 7;
    book.desks[0].standalone_sa_capital = -1.;
    assert!(evaluate_desk_coalition_acr(&book, 1).is_err());
    book.desks = (0..65).map(|d| desk(&d.to_string(), 1.)).collect();
    assert!(evaluate_desk_coalition_acr(&book, 1).is_err());
}

#[test]
fn clarke_lp_realizable_vertex_filter_bland_simplex_and_directional_derivatives() {
    // Also exercise Phase-I of Bland Simplex directly on an LP with negative RHS constraints:
    // max x0 + 2 x1 s.t. -x0 - x1 <= -2 (i.e. x0 + x1 >= 2), x0 <= 3, x1 <= 3 -> (x0, x1) = (3, 3), obj = 9.
    let lp_sol = solve_lp_two_phase_bland(
        &[vec![-1.0, -1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
        &[-2.0, 3.0, 3.0],
        &[1.0, 2.0],
        1_000,
    )
    .unwrap();
    assert_eq!(lp_sol.status, BlandSimplexStatus::Optimal);
    assert!(lp_sol.phase1_pivots >= 1);
    assert!((lp_sol.objective - 9.0).abs() < 1e-12);

    // Case 1: Crafted 4-scenario / 2-trade collinear tie at VaR cutoff with C(4, 2) = 6 candidates!
    // At w_0 = (1, 1), all 4 scenarios tie at loss = 20.0:
    // L_s = (10 + t_s, 10 - t_s) for t = [-3, -1, +1, +3].
    // Only {0, 1} (d_1 < d_2) and {2, 3} (d_1 > d_2) are geometrically realizable;
    // the 4 middle/mixed subsets {0,2}, {0,3}, {1,2}, {1,3} have LP margin == 0!
    let losses_4x2 = vec![
        vec![7.0, 13.0],
        vec![9.0, 11.0],
        vec![11.0, 9.0],
        vec![13.0, 7.0],
    ];
    let w0 = [1.0_f64, 1.0_f64];
    let alpha_half = 0.50; // S * (1 - alpha) = 2 -> C(4, 2) = 6 candidates
    let analysis_4x2 =
        analyze_es_clarke_subdifferential(&losses_4x2, &w0, alpha_half, 1e-12).unwrap();
    assert_eq!(analysis_4x2.total_algebraic_candidates, 6);
    assert!(!analysis_4x2.is_differentiable);
    assert_eq!(
        analysis_4x2.realizable_subsets,
        vec![vec![0, 1], vec![2, 3]]
    );

    let filtered_4x2 =
        filter_realizable_clarke_es_vertices(&losses_4x2, &w0, alpha_half, 1e-12).unwrap();
    assert_eq!(filtered_4x2.len(), 2);

    // Case 2: C(3, 1) = 3 collinear tie at S = 4, alpha = 0.75 (tail mass = 1, 3 scenarios tied at 20.0, 1 bulk at 5.0)
    let losses_3_tie = vec![
        vec![8.0, 12.0],
        vec![10.0, 10.0], // middle collinear combination -> strictly non-realizable!
        vec![12.0, 8.0],
        vec![2.5, 2.5],
    ];
    let analysis_3_tie =
        analyze_es_clarke_subdifferential(&losses_3_tie, &w0, 0.75, 1e-12).unwrap();
    assert_eq!(analysis_3_tie.total_algebraic_candidates, 3);
    assert_eq!(analysis_3_tie.realizable_subsets, vec![vec![0], vec![2]]);
    assert!(analysis_3_tie.candidate_vertices[1].realizability_margin < 1e-12);
    assert!(!analysis_3_tie.candidate_vertices[1].is_realizable);

    // Verify exact directional derivative D^+ ES(w_0; delta_w) across 16 unit directions on both cases!
    let eps = 1e-4_f64;
    for k in 0..16 {
        let theta = 2.0 * std::f64::consts::PI * (k as f64) / 16.0;
        let dw = [theta.cos(), theta.sin()];
        let w_pert = [w0[0] + eps * dw[0], w0[1] + eps * dw[1]];

        for (mat, alpha, analysis) in [
            (&losses_4x2, alpha_half, &analysis_4x2),
            (&losses_3_tie, 0.75, &analysis_3_tie),
        ] {
            let mut pert_scen: Vec<f64> = mat
                .iter()
                .map(|r| r[0] * w_pert[0] + r[1] * w_pert[1])
                .collect();
            pert_scen.sort_by(|a, b| b.total_cmp(a));
            let tail_k = ((mat.len() as f64) * (1.0 - alpha)).round() as usize;
            let es_pert = pert_scen[..tail_k].iter().sum::<f64>() / (tail_k as f64);
            let fd_dir = (es_pert - analysis.es_value) / eps;
            let clarke_dir = analysis.directional_derivative(&dw).unwrap();
            assert!(
                (clarke_dir - fd_dir).abs() < 1e-8,
                "dir {k}: Clarke {clarke_dir} vs forward FD {fd_dir}"
            );
        }
    }
}

#[test]
fn scaringi_bianchetti_stratified_antithetic_shapley_variance_and_efficiency() {
    // Build a D = 6 desk book with strong cross-desk ES & NMRF diversification plus an Amber desk
    let desks: Vec<ImaDeskCoalitionSlice> = (0..6)
        .map(|d| {
            let df = d as f64;
            let zone = match d {
                4 => PlatZone::Amber,
                5 => PlatZone::Red,
                _ => PlatZone::Green,
            };
            let imcc_scenarios = Ima90BlockScenarioSet::from_fn(|scope, horizon, period| {
                let c = scope.index() as f64;
                let j = horizon.index() as f64;
                let p_mult = match period {
                    ImaPeriodSet::FullCurrent => 1.15,
                    ImaPeriodSet::ReducedCurrent => 0.90,
                    ImaPeriodSet::ReducedStressed => 1.40,
                };
                let s_mult = if scope == ImaScope::All {
                    1.8
                } else {
                    0.5 + 0.05 * c
                };
                (0..30)
                    .map(|s| {
                        let sf = s as f64;
                        let phase = 0.43 * sf + 1.15 * df + 0.27 * c + 0.19 * j;
                        p_mult
                            * s_mult
                            * (1.0 - 0.06 * j)
                            * (3.2 * phase.sin() + 1.1 * (2.0 * phase).cos())
                    })
                    .collect()
            });
            ImaDeskCoalitionSlice {
                desk_id: format!("desk_{d}"),
                zone,
                standalone_sa_capital: 85.0 + 12.0 * df,
                drc_ima_contribution: 4.0 + df,
                imcc_scenarios,
                nmrf_buckets: vec![
                    NmrfStressBucket::IdiosyncraticCsr(2.5 + 0.4 * df),
                    NmrfStressBucket::NonIdiosyncratic(3.0 + 0.5 * df),
                ],
            }
        })
        .collect();

    let book = ImaMultiDeskBook {
        desks,
        bank_wide_var_99_exceptions: 5, // m_c = 1.70
        confidence: 0.90,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
    };

    let exact =
        allocate_frtb_ima_shapley_stratified(&book, ShapleyAllocationMode::ExactBitmask).unwrap();
    assert_eq!(exact.unique_coalitions_evaluated, 64);
    assert!(exact.efficiency_residual < 1e-12);
    // Red fallback desk (d = 5) is purely additive across all coalitions -> exact Shapley == standalone SA!
    assert!((exact.shapley_allocations[5] - (85.0 + 12.0 * 5.0)).abs() < 1e-12);

    // Compare empirical MSE across 32 independent seeds at matched marginal evaluation budget:
    // StratifiedAntithetic with strata_samples_per_size = 4 uses 2 + 4*4 = 18 marginal evals/desk;
    // NaivePermutationMc with num_permutations = 18 also uses 18 marginal evals/desk!
    let n_trials = 32_usize;
    let mut mse_strat = 0.0_f64;
    let mut mse_naive = 0.0_f64;

    for trial in 0..n_trials {
        let seed = 10_000 + (trial as u64) * 977;
        let strat = allocate_frtb_ima_shapley_stratified(
            &book,
            ShapleyAllocationMode::StratifiedAntithetic {
                strata_samples_per_size: 4,
                seed,
            },
        )
        .unwrap();
        assert!(
            strat.efficiency_residual < 1e-12,
            "efficiency residual = {}",
            strat.efficiency_residual
        );

        let naive = allocate_frtb_ima_shapley_stratified(
            &book,
            ShapleyAllocationMode::NaivePermutationMc {
                num_permutations: 18,
                seed: seed ^ 0x55AA_55AA,
            },
        )
        .unwrap();

        for d in 0..6 {
            let err_s = strat.shapley_allocations[d] - exact.shapley_allocations[d];
            let err_n = naive.shapley_allocations[d] - exact.shapley_allocations[d];
            mse_strat += err_s * err_s;
            mse_naive += err_n * err_n;
        }
    }

    mse_strat /= (n_trials * 6) as f64;
    mse_naive /= (n_trials * 6) as f64;
    let variance_reduction_ratio = mse_naive / mse_strat.max(1e-30);
    assert!(
        variance_reduction_ratio > 4.0,
        "expected > 4x variance reduction, got {variance_reduction_ratio:.2}x (mse_strat={mse_strat:.6}, mse_naive={mse_naive:.6})"
    );

    // Tight convergence check on a StratifiedAntithetic run
    let accurate = allocate_frtb_ima_shapley_stratified(
        &book,
        ShapleyAllocationMode::StratifiedAntithetic {
            strata_samples_per_size: 128,
            seed: 42,
        },
    )
    .unwrap();
    assert!(accurate.efficiency_residual < 1e-12);
    for d in 0..6 {
        assert!(
            (accurate.shapley_allocations[d] - exact.shapley_allocations[d]).abs() < 1.5,
            "desk {d}: strat {} vs exact {}",
            accurate.shapley_allocations[d],
            exact.shapley_allocations[d]
        );
    }
}

#[test]
fn selective_outward_rounded_interval_es_enclosure_and_bulk_skip_repricing() {
    // 250 scenarios over a 4-dimensional hedge sub-cube x in [-1, 1]^4
    let s_count = 250_usize;
    let base_losses: Vec<f64> = (0..s_count)
        .map(|s| {
            let sf = s as f64;
            if s < 5 {
                42.0 - 1.8 * sf
            } else if s < 18 {
                24.5 - 0.45 * (sf - 5.0)
            } else {
                12.0 - 0.12 * sf + 2.0 * (0.31 * sf).sin()
            }
        })
        .collect();

    let hedge_sens: Vec<[f64; 4]> = (0..s_count)
        .map(|s| {
            let sf = (s + 1) as f64;
            [
                0.65 * (0.19 * sf).sin(),
                0.55 * (0.27 * sf).cos(),
                0.45 * (0.41 * sf).sin(),
                0.35 * (0.53 * sf).cos(),
            ]
        })
        .collect();

    // Exact interval bounds [L_s^{lo}, L_s^{hi}] over x in [-1, 1]^4: base_s +/- ||sens_s||_1
    let intervals: Vec<(f64, f64)> = (0..s_count)
        .map(|s| {
            let radius: f64 = hedge_sens[s].iter().map(|v| v.abs()).sum();
            (base_losses[s] - radius, base_losses[s] + radius)
        })
        .collect();

    let enc = enclose_es_selective_interval(&intervals, DEFAULT_IMA_CONFIDENCE).unwrap();
    assert!(enc.es_lo <= enc.es_hi);
    assert!(!enc.sure_tail_indices.is_empty());
    assert!(!enc.straddling_scenario_indices.is_empty());
    assert!(
        enc.strictly_safe_bulk_count > 200,
        "expected > 200 strictly safe bulk scenarios skipped, got {}",
        enc.strictly_safe_bulk_count
    );
    assert_eq!(
        enc.sure_tail_indices.len()
            + enc.straddling_scenario_indices.len()
            + enc.strictly_safe_bulk_count,
        s_count
    );

    let mut is_active_scenario = vec![false; s_count];
    for &s in enc
        .sure_tail_indices
        .iter()
        .chain(enc.straddling_scenario_indices.iter())
    {
        is_active_scenario[s] = true;
    }

    // Verify ES^{lo} <= ES(x) <= ES^{hi} and exact selective repricing across 200 interior states x in [-1, 1]^4
    for state_idx in 0..200_usize {
        let u = state_idx as f64;
        let x = if state_idx == 0 {
            [-1.0, -1.0, -1.0, -1.0]
        } else if state_idx == 1 {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            [
                (0.37 * u).sin(),
                (0.61 * u).cos(),
                (0.83 * u + 0.4).sin(),
                (1.13 * u - 0.2).cos(),
            ]
        };

        let full_losses: Vec<f64> = (0..s_count)
            .map(|s| {
                base_losses[s]
                    + hedge_sens[s]
                        .iter()
                        .zip(x.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
            })
            .collect();
        let exact_full_es = compute_empirical_es_975(&full_losses).unwrap();

        assert!(
            enc.es_lo <= exact_full_es && exact_full_es <= enc.es_hi,
            "state {state_idx}: exact ES {exact_full_es} outside [{}, {}]",
            enc.es_lo,
            enc.es_hi
        );

        let mut repriced_calls = 0_usize;
        let selective_es = enc
            .reprice_exact_es_selectively(|s| {
                assert!(
                    is_active_scenario[s],
                    "selective repricer touched strictly safe bulk scenario {s}"
                );
                repriced_calls += 1;
                base_losses[s]
                    + hedge_sens[s]
                        .iter()
                        .zip(x.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
            })
            .unwrap();

        assert_eq!(
            repriced_calls,
            enc.sure_tail_indices.len() + enc.straddling_scenario_indices.len()
        );
        assert!(
            (selective_es - exact_full_es).abs() < 1e-13,
            "state {state_idx}: selective ES {selective_es} != full ES {exact_full_es}"
        );
    }

    // Degenerate zero-width interval check: outward IEEE-754 rounding still brackets exact ES
    let point_intervals: Vec<(f64, f64)> = base_losses.iter().map(|&v| (v, v)).collect();
    let point_enc =
        enclose_es_selective_interval(&point_intervals, DEFAULT_IMA_CONFIDENCE).unwrap();
    let exact_base_es = compute_empirical_es_975(&base_losses).unwrap();
    assert!(point_enc.es_lo <= exact_base_es && exact_base_es <= point_enc.es_hi);
    assert!((point_enc.es_hi - point_enc.es_lo) < 1e-12);
}

#[test]
fn clarke_es_duplicate_tied_rows_equivalence_classes_and_deduplication() {
    let w0 = [1.0_f64, 1.0_f64];
    let eps = 1e-4_f64;

    // Case 1: [[1,0],[1,0],[0,1],[0,0]] at alpha = 0.75 (theta = 0, duplicate class {0,1} vs singleton {2}).
    let dup_1 = vec![
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, 0.0],
    ];
    let an_1 = analyze_es_clarke_subdifferential(&dup_1, &w0, 0.75, 1e-12).unwrap();
    assert!(!an_1.is_differentiable);
    assert_eq!(an_1.realizable_vertices.len(), 2);
    assert_eq!(
        filter_realizable_clarke_es_vertices(&dup_1, &w0, 0.75, 1e-12)
            .unwrap()
            .len(),
        2
    );

    // Case 2: [[1,0],[1,0],[0,1],[0,1],[0,0]] at alpha = 0.80 (theta = 0, two duplicate classes).
    let dup_2 = vec![
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        vec![0.0, 0.0],
    ];
    let an_2 = analyze_es_clarke_subdifferential(&dup_2, &w0, 0.80, 1e-12).unwrap();
    assert!(!an_2.is_differentiable);
    assert_eq!(an_2.realizable_vertices.len(), 2);
    assert_eq!(
        filter_realizable_clarke_es_vertices(&dup_2, &w0, 0.80, 1e-12)
            .unwrap()
            .len(),
        2
    );

    // Case 3: Fractional theta > 0 with duplicate classes (alpha = 0.70 -> k=1, theta=0.5; alpha = 0.50 -> k=2, theta=0.5).
    let an_3a = analyze_es_clarke_subdifferential(&dup_2, &w0, 0.70, 1e-12).unwrap();
    assert!(!an_3a.is_differentiable);
    assert_eq!(an_3a.realizable_vertices.len(), 2);

    let an_3b = analyze_es_clarke_subdifferential(&dup_2, &w0, 0.50, 1e-12).unwrap();
    assert!(!an_3b.is_differentiable);
    assert_eq!(an_3b.realizable_vertices.len(), 2);

    // Verify exact directional derivative D^+ ES(w_0; dw) across 16 unit directions for all cases.
    for k in 0..16 {
        let ang = 2.0 * std::f64::consts::PI * (k as f64) / 16.0;
        let dw = [ang.cos(), ang.sin()];
        let w_pert = [w0[0] + eps * dw[0], w0[1] + eps * dw[1]];

        for (mat, alpha, analysis) in [
            (&dup_1, 0.75, &an_1),
            (&dup_2, 0.80, &an_2),
            (&dup_2, 0.70, &an_3a),
            (&dup_2, 0.50, &an_3b),
        ] {
            let mut pert: Vec<f64> = mat
                .iter()
                .map(|r| r[0] * w_pert[0] + r[1] * w_pert[1])
                .collect();
            pert.sort_by(|a, b| b.total_cmp(a));
            let tail_mass = (mat.len() as f64) * (1.0 - alpha);
            let k_tail = tail_mass.floor() as usize;
            let theta = (tail_mass - k_tail as f64).max(0.0);
            let mut sum_tail: f64 = pert.iter().take(k_tail).sum();
            if theta > 1e-12 && k_tail < pert.len() {
                sum_tail += theta * pert[k_tail];
            }
            let es_pert = sum_tail / tail_mass;
            let fd_dir = (es_pert - analysis.es_value) / eps;
            let clarke_dir = analysis.directional_derivative(&dw).unwrap();
            assert!(
                (clarke_dir - fd_dir).abs() < 1e-8,
                "alpha={alpha} dir={k}: clarke={clarke_dir} vs fd={fd_dir}"
            );
        }
    }
}

#[test]
fn simm_6_risk_classes_propagates_nonfinite_ad_lanes_and_preserves_zero_scale_derivatives() {
    use ql_ad::{Dual2, Real, TapeScope};
    use ql_xva::compute_isda_simm_6_risk_classes;

    let nan_at_zero = [
        Dual::<1> {
            val: 0.0,
            d: [f64::NAN],
        },
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
    ];
    assert!(!compute_isda_simm_6_risk_classes(&nan_at_zero).all_lanes_finite());

    let inf_at_zero = [
        Dual::<1> {
            val: 0.0,
            d: [f64::INFINITY],
        },
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
    ];
    assert!(!compute_isda_simm_6_risk_classes(&inf_at_zero).all_lanes_finite());

    let nan_d2_at_zero = [
        Dual2::<1> {
            val: 0.0,
            d1: [0.0],
            d2: [[f64::NAN]],
        },
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
    ];
    assert!(!compute_isda_simm_6_risk_classes(&nan_d2_at_zero).all_lanes_finite());

    let nan_at_pos = [
        Dual::<1> {
            val: 10.0,
            d: [f64::NAN],
        },
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
    ];
    assert!(!compute_isda_simm_6_risk_classes(&nan_at_pos).all_lanes_finite());

    // Zero primal with active TapeVar must not short-circuit to a detached constant.
    let _guard = TapeScope::guard();
    let z_tv = TapeScope::with_active(|t| t.input(0.0));
    let before = TapeScope::with_active(|t| t.len());
    let out_tv = compute_isda_simm_6_risk_classes(&[
        z_tv,
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.0),
    ]);
    assert!(out_tv.has_nonzero_derivative_lanes());
    assert!(TapeScope::with_active(|t| t.len()) > before);
}

#[test]
fn frtb_sec_ctp_and_simm_mva_tape_rollback_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_xva::{
        FrtbCtpDrcSpec, FrtbCtpInstrumentKind, FrtbCtpPosition, FrtbSecNonCtpDrcSpec,
        FrtbSecNonCtpPosition, FrtbSecSbmBucket, FrtbSecSbmRiskClass, FrtbSecSbmSpec,
        SecErbaRating, SecIrbaPoolSegment, SecTrancheCapitalApproach, SimmMvaSensitivitySpec,
        SimmRiskClassBucketSpec, SimmRiskClassConfig, compute_sec_tranche_risk_weight,
        compute_simm_mva_from_sensitivities, evaluate_ctp_drc_and_sbm_at_lots,
        try_compute_frtb_ctp_drc, try_compute_frtb_sec_non_ctp_drc, try_compute_frtb_sec_sbm,
    };

    let _guard = TapeScope::guard();
    let tv_a = TapeScope::with_active(|t| t.input(0.05));
    let tv_d = TapeScope::with_active(|t| t.input(0.15));
    let tv_mat = TapeScope::with_active(|t| t.input(3.0));
    let tv_bad = TapeScope::with_active(|t| t.input(-0.5));
    let tv_notional = TapeScope::with_active(|t| t.input(1_000.0));

    // 1. compute_sec_tranche_risk_weight: mid-computation error after clamping maturity & computing thickness.
    let bad_irba = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: tv_bad,
        pool_lgd: TapeVar::from_f64(0.45),
        effective_pool_n: TapeVar::from_f64(50.0),
        is_senior: true,
        is_stc: false,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(compute_sec_tranche_risk_weight(tv_a, tv_d, tv_mat, &bad_irba).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. try_compute_frtb_sec_non_ctp_drc: valid first position pushes tape ops, second fails.
    let good_erba = SecTrancheCapitalApproach::SecErba {
        rating: SecErbaRating::A,
        is_senior: true,
        is_stc: false,
    };
    let non_ctp_spec = FrtbSecNonCtpDrcSpec {
        positions: vec![
            FrtbSecNonCtpPosition {
                position_id: "p1".into(),
                pool_id: "pool1".into(),
                bucket_id: 1,
                is_long: true,
                attachment: tv_a,
                detachment: tv_d,
                pool_notional: tv_notional,
                market_value: tv_notional,
                maturity_years: 1.0,
                approach: good_erba,
            },
            FrtbSecNonCtpPosition {
                position_id: "p2".into(),
                pool_id: "pool1".into(),
                bucket_id: 99, // invalid bucket after p1 wrote tape ops
                is_long: true,
                attachment: tv_a,
                detachment: tv_d,
                pool_notional: tv_notional,
                market_value: tv_notional,
                maturity_years: 1.0,
                approach: good_erba,
            },
        ],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sec_non_ctp_drc(&non_ctp_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. try_compute_frtb_ctp_drc: valid first position writes tape ops, second fails.
    let ctp_spec = FrtbCtpDrcSpec {
        positions: vec![
            FrtbCtpPosition {
                position_id: "c1".into(),
                bucket_id: 1,
                pool_id: "cdx".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: tv_a,
                    detachment: tv_d,
                    pool_notional: tv_notional,
                    market_value: tv_notional,
                    approach: good_erba,
                },
            },
            FrtbCtpPosition {
                position_id: "c2".into(),
                bucket_id: 0, // invalid bucket_id after c1 wrote tape ops
                pool_id: "cdx".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: tv_a,
                    detachment: tv_d,
                    pool_notional: tv_notional,
                    market_value: tv_notional,
                    approach: good_erba,
                },
            },
        ],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_ctp_drc(&ctp_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. try_compute_frtb_sec_sbm & evaluate_ctp_drc_and_sbm_at_lots rollback on error.
    let bad_sbm = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![FrtbSecSbmBucket {
            bucket_id: 1,
            delta_sensitivities: vec![TapeScope::with_active(|t| t.input(f64::MAX))],
            delta_risk_weights: vec![1e10],
            vega_sensitivities: Vec::new(),
            vega_risk_weights: Vec::new(),
            curvature_up_pnl: Vec::new(),
            curvature_down_pnl: Vec::new(),
            curvature_shock_weights: Vec::new(),
            intra_bucket_corr: vec![vec![1.0]],
            vega_intra_bucket_corr: None,
        }],
        custom_inter_bucket_corr: None,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sec_sbm(&bad_sbm).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let ok_ctp = FrtbCtpDrcSpec {
        positions: vec![ctp_spec.positions[0].clone()],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(evaluate_ctp_drc_and_sbm_at_lots(&ok_ctp, &bad_sbm, &[], &[]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 5. compute_simm_mva_from_sensitivities rollback on mid-computation error (slice 0 succeeds, slice 1 fails).
    let one_factor_cfg = SimmRiskClassConfig {
        buckets: vec![SimmRiskClassBucketSpec {
            risk_weights: vec![1.0],
            concentration_threshold: 1e9,
            intra_corr: vec![vec![1.0]],
        }],
        inter_bucket_corr: vec![vec![1.0]],
    };
    let risk_classes = std::array::from_fn(|_| one_factor_cfg.clone());
    let slice_ok: [Vec<TapeVar>; 6] = std::array::from_fn(|_| vec![tv_notional]);
    let mut slice_bad: [Vec<TapeVar>; 6] = std::array::from_fn(|_| vec![tv_notional]);
    slice_bad[5] = vec![]; // dimension mismatch on slice 1 after slice 0 wrote tape ops
    let simm_spec = SimmMvaSensitivitySpec {
        times: vec![0.5, 1.0],
        risk_classes,
        slice_sensitivities: vec![slice_ok, slice_bad],
        ir_zero_to_par_jacobians: None,
        risk_free_rate: tv_a,
        cpty_hazard_rate: tv_a,
        bank_hazard_rate: tv_a,
        im_funding_spread: tv_a,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(compute_simm_mva_from_sensitivities(&simm_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn clarke_es_subdifferential_split_class_and_scale_invariance() {
    // (a) Never promote split_other_class candidate [0, 1]; recover both true extreme vertices.
    let scenarios_a = vec![
        vec![1.0, 0.0],
        vec![1.0 + 2e-10, -2e-10],
        vec![1.0, 0.0],
        vec![-10.0, -10.0],
    ];
    let res_a = analyze_es_clarke_subdifferential(&scenarios_a, &[1.0, 1.0], 0.625, 0.0).unwrap();
    assert_eq!(res_a.realizable_subsets.len(), 2);
    assert!(!res_a.is_differentiable);
    assert!(!res_a.realizable_subsets.contains(&vec![0, 1]));
    assert!(res_a.realizable_subsets.contains(&vec![0, 2]));
    assert!(res_a.realizable_subsets.contains(&vec![1, 0]));

    // (b) $100M notional 1-ULP duplicate rows merge cleanly without discarding the [2e8, 0] vertex.
    let scenarios_b = vec![
        vec![2e8, 0.0],
        vec![2e8 + 3e-8, -3e-8],
        vec![0.0, 2e8],
        vec![-5e8, -5e8],
    ];
    let res_b = analyze_es_clarke_subdifferential(&scenarios_b, &[1.0, 1.0], 0.625, 1e-6).unwrap();
    assert_eq!(res_b.realizable_vertices.len(), 2);
    assert!(!res_b.is_differentiable);
    assert!(
        res_b
            .realizable_vertices
            .iter()
            .any(|g| (g[0] - 2e8).abs() < 1e-2 && g[1].abs() < 1e-2)
    );

    // (c) Scale invariance across 1e-14 .. 1e14 for both analyze and filter APIs.
    let base = [[2.0, 0.0], [0.0, 2.0], [-5.0, -5.0]];
    for scale in [1e-14_f64, 1e-10, 1.0, 1e10, 1e14] {
        let scaled: Vec<Vec<f64>> = base
            .iter()
            .map(|r| r.iter().map(|&v| v * scale).collect())
            .collect();
        let res = analyze_es_clarke_subdifferential(&scaled, &[1.0, 1.0], 0.5, 0.0).unwrap();
        assert_eq!(
            res.realizable_vertices.len(),
            2,
            "scale={scale:e} collapsed vertices"
        );
        assert!(!res.is_differentiable);
        let filtered =
            filter_realizable_clarke_es_vertices(&scaled, &[1.0, 1.0], 0.5, 0.0).unwrap();
        assert_eq!(filtered.len(), 2, "scale={scale:e} filtered len");
    }
}

#[test]
fn nmrf_ses_scaling_overflow_guard_and_tape_rollback() {
    use ql_ad::{Dual2, Real, TapeScope};

    // 1e200 inputs must not overflow v*v prematurely.
    let rep_big = try_compute_nmrf_ses(
        &[
            NmrfStressBucket::NonIdiosyncratic(1e200_f64),
            NmrfStressBucket::NonIdiosyncratic(1e200_f64),
        ],
        0.6,
    )
    .unwrap();
    let expected = 2.72_f64.sqrt() * 1e200;
    assert!(rep_big.total_ses.is_finite());
    assert!(((rep_big.non_idiosyncratic_ses - expected) / expected).abs() < 1e-14);

    // Dual2 exact gradient/Hessian at 1e200 and 1e-160.
    let x = Dual2::<1>::variable(1e200, 0);
    let rep_d2 = try_compute_nmrf_ses(
        &[
            NmrfStressBucket::NonIdiosyncratic(x),
            NmrfStressBucket::NonIdiosyncratic(Dual2::from_f64(1e200)),
        ],
        0.6,
    )
    .unwrap();
    assert!(rep_d2.total_ses.all_lanes_finite());
    assert!((rep_d2.non_idiosyncratic_ses.d1[0] - (1.36 / 2.72_f64.sqrt())).abs() < 1e-12);

    // Genuine overflow (> f64::MAX) must return Err and roll back the AD tape.
    let _guard = TapeScope::guard();
    let huge = TapeScope::with_active(|t| t.input(1.5e308));
    let before = TapeScope::with_active(|t| t.len());
    let err = try_compute_nmrf_ses(
        &[
            NmrfStressBucket::NonIdiosyncratic(huge),
            NmrfStressBucket::NonIdiosyncratic(huge),
        ],
        0.6,
    );
    assert!(matches!(err, Err(BaselFrtbImaError::NonFiniteInput(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn weighted_hedges_preserve_exact_tail_ties_and_source_order_adjoints() {
    // The hedge and direct loss both leave 32 before a non-unit loading.
    for hedge_first in [true, false] {
        let mut b = signed_dag_book([0.; 3]);
        b.trade_weights = Some(vec![1.1; 3]);
        for rows in &mut b.all_scope_blocks.as_mut().unwrap()[0] {
            rows[usize::from(!hedge_first)] = vec![1e17, 0., -1e17 + 32.];
            rows[usize::from(hedge_first)] = vec![0., 32., 0.];
        }
        let report = attribute_frtb_ima_acr_dag(&b).unwrap();
        assert_eq!(report.imcc_current, 32. * 1.1);
        assert_eq!(
            evaluate_frtb_ima_acr_from_dag_book(&b).unwrap(),
            report.acr_total
        );
        let stressed = &report.scenario_date_adjoints[0][0][ImaPeriodSet::ReducedStressed.index()];
        assert!((stressed[0] - 1.5).abs() < 1e-14);
        assert_eq!(stressed[1], 0.);
    }
}

#[test]
fn bland_column_units_preserve_bounds_costs_and_infeasibility() {
    for shift in [-420, -64, 0, 64, 420] {
        let scale = 2_f64.powi(shift);
        // x + y / scale <= 1. The unique optimum is (0, scale).
        let bounded =
            solve_lp_two_phase_bland(&[vec![1., 1. / scale]], &[1.], &[0., 1.], 100).unwrap();
        assert_eq!(bounded.status, BlandSimplexStatus::Optimal);
        assert_eq!(bounded.primal, [0., scale]);
        // Both caps bind. The economic contribution of the second column is 100.
        let both = solve_lp_two_phase_bland(
            &[vec![1., 0.], vec![0., 1.]],
            &[1., scale],
            &[1., 100. / scale],
            100,
        )
        .unwrap();
        assert_eq!(both.primal, [1., scale]);
        assert_eq!(both.objective, 101.);
        // y's units cannot turn 2 <= x <= 1 into a feasible system.
        let bad = solve_lp_two_phase_bland(
            &[vec![-1., 0.], vec![1., 0.], vec![0., 1.]],
            &[-2., 1., scale],
            &[0., 1.],
            100,
        )
        .unwrap();
        assert_eq!(bad.status, BlandSimplexStatus::Infeasible);
    }
}

#[test]
fn zero_weight_trade_keeps_both_clarke_directions_beside_a_large_position() {
    for unit in [1., 1e-100, 1e100] {
        let rows = [vec![1e24, unit], vec![1e24, -unit]];
        let r = analyze_es_clarke_subdifferential(&rows, &[1., 0.], 0.5, 0.).unwrap();
        assert!(!r.is_differentiable);
        for sign in [1., -1.] {
            assert_eq!(r.directional_derivative(&[0., sign]).unwrap(), unit);
        }
    }
}

#[test]
fn fallback_and_default_charges_are_additive_in_every_shapley_sampler() {
    let desk = |id: &str, zone, amount| ImaDeskCoalitionSlice {
        desk_id: id.into(),
        zone,
        standalone_sa_capital: amount,
        drc_ima_contribution: amount,
        imcc_scenarios: Ima90BlockScenarioSet::from_fn(|_, _, _| vec![0.; 40]),
        nmrf_buckets: vec![],
    };
    for small in [1., 1e-100] {
        for zone in [PlatZone::Green, PlatZone::Red] {
            let b = ImaMultiDeskBook {
                desks: vec![desk("large", zone, 1e16), desk("small", zone, small)],
                bank_wide_var_99_exceptions: 0,
                confidence: 0.975,
                rho_imcc: 0.5,
                rho_ses: 0.6,
            };
            for mode in [
                ShapleyAllocationMode::ExactBitmask,
                ShapleyAllocationMode::StratifiedAntithetic {
                    strata_samples_per_size: 1,
                    seed: 42,
                },
                ShapleyAllocationMode::NaivePermutationMc {
                    num_permutations: 8,
                    seed: 42,
                },
            ] {
                let r = allocate_frtb_ima_shapley_stratified(&b, mode).unwrap();
                assert_eq!(r.shapley_allocations, [1e16, small]);
                assert_eq!(r.raw_unbridged_allocations, r.shapley_allocations);
            }
        }
    }
}

#[test]
fn desk_and_synthesized_scope_contract_weighted_offsets_before_rounding() {
    let mut b = signed_dag_book([0.; 3]);
    b.desks[0].zone = PlatZone::Red;
    b.trade_weights = Some(vec![1.1; 3]);
    b.trade_desk_sa = vec![vec![1e17], vec![0.], vec![-1e17 + 32.]];
    assert_eq!(evaluate_frtb_ima_acr_from_dag_book(&b).unwrap(), 1.1 * 32.);

    let mut b = signed_dag_book([0.; 3]);
    b.all_scope_blocks = None;
    for p in 0..3 {
        b.risk_class_blocks[0][0][p][0] = vec![1e17, 0., -1e17];
        b.risk_class_blocks[1][0][p][0] = vec![1., 0., 0.];
    }
    let r = attribute_frtb_ima_acr_dag(&b).unwrap();
    assert_eq!(r.acr_total, 1.5);
    assert_eq!(r.scenario_date_adjoints[0][0][2][0], 1.5);
    assert_eq!(evaluate_frtb_ima_acr_from_dag_book(&b).unwrap(), 1.5);

    let mut b = signed_dag_book([0.; 3]);
    b.trade_weights = Some(vec![0.5, 0.5, 1.]);
    b.trade_drc_ima = vec![f64::from_bits(1), f64::from_bits(1), 0.];
    assert_eq!(
        evaluate_frtb_ima_acr_from_dag_book(&b).unwrap(),
        f64::from_bits(1)
    );
}

#[test]
fn euler_uses_signed_drc_at_zero_and_combines_offsetting_branches_once() {
    let mut b = signed_dag_book([1e17, -1e17, 1.]);
    b.trade_drc_ima = vec![-1.5e17, 1.5e17, 0.];
    let r = attribute_frtb_ima_acr_dag(&b).unwrap();
    assert_eq!(r.trade_acr_attributions, [0., 0., 1.5]);

    let mut b = signed_dag_book([2., 0., 0.]);
    b.trade_drc_ima = vec![1e17, -1e17, 1.];
    b.nmrf_buckets = vec![TradeNmrfContribution::IdiosyncraticCsr(vec![
        -1e17, 1e17, 1.,
    ])];
    let r = attribute_frtb_ima_acr_dag(&b).unwrap();
    assert_eq!(r.acr_total, 5.);
    assert_eq!(r.trade_acr_attributions, [3., 0., 2.]);
    assert_eq!(r.euler_conservation_residual, 0.);
}
