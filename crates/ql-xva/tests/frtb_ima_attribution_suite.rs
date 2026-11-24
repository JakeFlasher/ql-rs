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
    filter_realizable_clarke_es_vertices, solve_lp_two_phase_bland, try_compute_basel_frtb_ima,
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
        apl_250d: None,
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

    // 2. MAR31.12 RFET eligibility checks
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
        (7, 1.81),
        (8, 1.85),
        (9, 1.89),
        (10, 2.00),
        (15, 2.00),
    ];
    for (exc, mc_ref) in expected_mc {
        let mc = basel_backtesting_multiplier(exc);
        let k_bt = basel_backtesting_plus_factor(exc);
        assert!((mc - mc_ref).abs() < 1e-15);
        assert!((1.5 * (1.0 + k_bt) - mc_ref).abs() < 1e-15);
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
        bank_wide_var_99_exceptions: 7, // m_c = 1.81
        prior_59_days_imcc_ses: Some(prior_59),
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: true,
    };
    let report = try_compute_basel_frtb_ima(&spec).unwrap();
    assert_eq!(report, compute_basel_frtb_ima(&spec));
    assert!((report.m_c - 1.81).abs() < 1e-15);
    assert!(report.rolling_branch_active);
    assert!((report.sa_fallback - (75.0 + 55.0)).abs() < 1e-13);
    assert!((report.x_amber - (120.0 / 300.0)).abs() < 1e-14);
    assert!(report.amber_plat_surcharge_h > 0.0);
    let expected_h = 0.5 * 0.4 * (300.0 - report.c_a);
    assert!((report.amber_plat_surcharge_h - expected_h).abs() < 1e-12);
    assert!((report.acr_total - (report.c_a + expected_h + 24.0 + 130.0)).abs() < 1e-12);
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
