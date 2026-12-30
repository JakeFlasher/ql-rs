use ql_portfolio::MultiCurveMarketSnapshot;
use ql_terminal::prelude::{
    BaselTrafficLightZone, CamAmcCubeConfig, CgXvaConfig, CgXvaEngine, CgXvaHazardCurveSpec,
    CgXvaMarketInputs, CgXvaTradeSpec, CgXvaZeroCurveSpec, InstitutionalOreaDesk,
    InstitutionalOreaError, InstitutionalOreaSnapshot, OreaStructuredQuotes,
    OreaXvaConservationCheck, OreaZeroToParSummary, SimmVersion, XvaAllocationMethod,
};
use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};

#[test]
fn prelude_and_tab_151_exports_and_tab_count() {
    assert_eq!(TabId::TAB_COUNT, 155);
    assert_eq!(TabId::ALL.len(), 155);
    assert_eq!(
        TabId::ALL[150],
        TabId::OreaSimmCrifCgXvaPnlBacktestStructuredDesk
    );
    assert_eq!(
        TabId::OreaSimmCrifCgXvaPnlBacktestStructuredDesk.label(),
        "151 OREA-CRIF-SIMM / Euler-XVA-Alloc / CG-XVA-AAD / PnL-Explain / VaR-ES-Backtest / DSF-RPA"
    );

    let _ = std::any::type_name::<InstitutionalOreaDesk>();
    let _ = std::any::type_name::<InstitutionalOreaSnapshot>();
    let _ = std::any::type_name::<InstitutionalOreaError>();
    let _ = std::any::type_name::<OreaZeroToParSummary>();
    let _ = std::any::type_name::<OreaXvaConservationCheck>();
    let _ = std::any::type_name::<OreaStructuredQuotes>();
}

#[test]
fn all_scenarios_evaluate_and_satisfy_financial_invariants() {
    let mut desk = InstitutionalOreaDesk::new()
        .with_amc_config(
            CamAmcCubeConfig::default()
                .with_paths(48, 24)
                .with_seeds(910, 911),
        )
        .with_cg_config(CgXvaConfig::default().with_paths(48).with_seed(912));

    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
        ScenarioKind::CurveInversion,
    ];

    let mut snaps = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        desk.set_scenario(scenario);
        assert!(desk.snapshot().is_none());
        let snap = desk
            .evaluate()
            .expect("OREA desk evaluation should succeed");
        snap.validate().expect("OREA snapshot invariants must hold");
        assert_eq!(snap.ref_date().ymd(), (2026, 2, 2));
        assert_eq!(snap.scenario(), scenario);

        // 1. CRIF SIMM v2.8 vs BCBS-IOSCO IM Schedule
        assert_eq!(snap.simm_report().version, SimmVersion::V2_8);
        assert_eq!(snap.simm_report().calc_ccy, "USD");
        assert!(snap.simm_report().call.total_im > 0.0);
        assert!(snap.simm_report().post.total_im > 0.0);
        assert!(snap.im_schedule_report().call.schedule_im > 0.0);
        assert!(snap.im_schedule_report().post.schedule_im > 0.0);
        assert!(snap.im_schedule_report().ngr >= 0.0 && snap.im_schedule_report().ngr <= 1.0);
        let frame = snap.render_frame().unwrap();
        assert!(frame.lines().all(|row| row.len() == 96));
        for (side, simm, schedule) in [
            (
                "Call",
                snap.simm_report().call.total_im,
                snap.im_schedule_report().call.schedule_im,
            ),
            (
                "Post",
                snap.simm_report().post.total_im,
                snap.im_schedule_report().post.schedule_im,
            ),
        ] {
            let row = frame
                .lines()
                .find(|line| line.contains(&format!("{side} SIMM:")))
                .unwrap();
            let diff = simm - schedule;
            let order = if diff < 0. {
                "SIMM<SCHED"
            } else {
                "SCHED<=SIMM"
            };
            assert!(row.contains(&format!("{diff:+.2} ({order})")), "{row}");
        }

        // 2. CSA Collateral + Pykhtin-Rosen Euler XVA Trade Conservation
        assert_eq!(
            snap.xva_allocation().method,
            XvaAllocationMethod::MarginalPykhtinRosen
        );
        assert_eq!(snap.xva_allocation().trade_allocations.len(), 3);
        let ns = snap.xva_allocation().netting_set_xva;
        let cons = snap.xva_conservation();
        let scale = 1.0 + ns.cva.abs() + ns.dva.abs() + ns.fca.abs() + ns.fba.abs();
        assert!(
            cons.max_abs_diff <= 1e-10 * scale,
            "Euler XVA conservation residual too large: {cons:?}"
        );

        // 3. CG-XVA AAD Greeks
        assert!(snap.cg_xva_report().tape_ops > 0);
        assert!(snap.cg_xva_report().valuation.cva > 0.0);
        assert!(snap.cg_cpty_cs01_1bp() > 0.0);
        assert!(snap.cg_funding_borrow_1bp() > 0.0);

        // 4. MultiCurve DAG + P&L Explain + Zero-to-Par + MarketRiskBacktester
        assert_eq!(snap.zero_to_par().dim, 4);
        assert!(snap.zero_to_par().round_trip_max_error < 1e-10);
        assert_eq!(snap.var_es_backtest().observations, 250);
        assert!(snap.var_es_backtest().acerbi_szekely.is_some());
        assert_eq!(snap.bilateral_simm_backtest().observations, 250);

        // 5. Structured Quotes
        let sq = snap.structured_quotes();
        assert!(sq.dsf_discounting.quoted_price > 90.0 && sq.dsf_discounting.quoted_price < 110.0);
        assert!(sq.dsf_lgm.quoted_price > 90.0 && sq.dsf_lgm.quoted_price < 110.0);
        assert!(sq.dsf_lgm.convexity_adjustment.abs() > 0.0);
        assert!(sq.rpa_valuation.protection_leg_npv > 0.0);
        assert!(sq.rpa_valuation.fair_fee_rate.expect("RPA fair fee") > 0.0);
        let imp_repo = sq
            .bond_repo_discounting
            .implied_repo_rate
            .expect("implied repo rate");
        assert!(imp_repo > 0.0 && imp_repo < 0.25);
        assert!(
            sq.bond_repo_discounting
                .specialness_spread_over_ois
                .expect("OIS specialness")
                < 0.0
        );
        assert!(sq.pairwise_variance_swap.fair_basket_strike > 0.0);
        assert_eq!(sq.pairwise_variance_swap.realized_observations, 1);
        assert_eq!(sq.pairwise_variance_swap.total_observations, 6);

        snaps.push(snap);
    }

    let normal = &snaps[0];
    let rates_up = &snaps[1];
    let eq_crash = &snaps[2];
    let credit_wide = &snaps[3];
    let stagflation = &snaps[4];

    // Normal 1-day move Taylor P&L explain matches full reval tightly.
    let explained_ratio = normal
        .pnl_explain()
        .portfolio
        .explained_ratio
        .expect("normal 1-day move should have non-zero clean P&L");
    assert!(
        (explained_ratio - 1.0).abs() < 0.02,
        "expected tight second-order Taylor P&L explain on 1-day move, got ratio {explained_ratio}"
    );
    assert_eq!(
        normal.var_es_backtest().basel.zone,
        BaselTrafficLightZone::Green
    );

    // Economic comparative statics across scenarios:
    // Rates +50bp decreases receiver DSF quoted price.
    assert!(
        rates_up.structured_quotes().dsf_lgm.quoted_price
            < normal.structured_quotes().dsf_lgm.quoted_price,
        "receiver DSF price must fall when rates rise"
    );
    // Credit widening increases CVA (both Euler & CG-XVA) and RPA protection PV.
    assert!(
        credit_wide.xva_allocation().netting_set_xva.cva
            > normal.xva_allocation().netting_set_xva.cva
    );
    assert!(credit_wide.cg_xva_report().valuation.cva > normal.cg_xva_report().valuation.cva);
    assert!(
        credit_wide
            .structured_quotes()
            .rpa_valuation
            .protection_leg_npv
            > normal.structured_quotes().rpa_valuation.protection_leg_npv
    );
    // Equity crash (+35% eq vol) raises pairwise variance swap fair basket strike.
    assert!(
        eq_crash
            .structured_quotes()
            .pairwise_variance_swap
            .fair_basket_strike
            > normal
                .structured_quotes()
                .pairwise_variance_swap
                .fair_basket_strike
    );
    // Stagflation stress degrades VaR backtest exceptions and Basel multiplier.
    assert!(
        stagflation.var_es_backtest().exceptions > normal.var_es_backtest().exceptions
            && stagflation.var_es_backtest().basel.capital_multiplier
                > normal.var_es_backtest().basel.capital_multiplier
    );
}

#[test]
fn stressed_pnl_uses_the_base_market_for_changes_outside_the_quote_vector() {
    use ql_ad::{Real, ScaledJetCoeff};
    use ql_portfolio::MultiCurvePortfolioDag;

    let mut desk = InstitutionalOreaDesk::new()
        .with_amc_config(CamAmcCubeConfig::default().with_paths(16, 8))
        .with_cg_config(CgXvaConfig::default().with_paths(16));
    let base = desk.base_market().clone();
    let normal = desk.evaluate().unwrap();
    let mut reversion = base.clone();
    reversion.ir_lgm_reversions[0] = 0.28;
    let daily = desk.evaluate_market(&reversion).unwrap();
    assert_ne!(
        daily.pnl_explain().portfolio.base_npv,
        normal.dag_total_npv()
    );

    desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    let unchanged = desk.evaluate_market(&base).unwrap();
    assert_eq!(unchanged.pnl_explain(), normal.pnl_explain());

    let mut accrual = base.clone();
    for instrument in &mut accrual.curve_groups[0].instruments {
        if let ql_portfolio::MultiCurveInstrument::DiscountedIrs {
            fixed_day_counter, ..
        } = instrument
        {
            *fixed_day_counter = ql_time::DayCounter::Act360;
        }
    }
    for market in [reversion, accrual] {
        let stressed = desk.evaluate_market(&market).unwrap();
        let pnl = &stressed.pnl_explain().portfolio;
        assert_eq!(pnl.base_npv, normal.dag_total_npv());
        assert_eq!(pnl.target_clean_npv, stressed.dag_total_npv());
        assert!(
            stressed
                .pnl_explain()
                .factor_shifts
                .iter()
                .all(|&x| x == 0.)
        );
        // Reprice each trade cold. Taking the difference of the displayed
        // book totals rounds away some of the change before netting.
        let mut marks = Vec::new();
        for trade in desk.trades() {
            for (sign, snapshot) in [(1., &market), (-1., &base)] {
                let price = MultiCurvePortfolioDag::new()
                    .evaluate_portfolio(std::slice::from_ref(trade), snapshot)
                    .unwrap()
                    .total_npv;
                marks.push((ScaledJetCoeff::from_f64(sign), [price]));
            }
        }
        let change = f64::sum_products(&marks);
        assert_ne!(change, 0.0);
        assert_eq!(pnl.full_reval_clean_pnl, change);
        assert_eq!(pnl.unexplained_pnl, change);
    }

    let mut aged = base;
    aged.ref_date = aged.ref_date.add_days(1);
    let error = desk.evaluate_market(&aged).unwrap_err();
    assert!(error.message().contains("target_snapshot.ref_date"));
}

#[test]
fn cg_xva_aad_greeks_match_central_finite_differences() {
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(4242);
    let mut desk = InstitutionalOreaDesk::new().with_cg_config(cfg.clone());
    let snap = desk.evaluate().expect("desk evaluation");
    let rep = snap.cg_xva_report();

    // Reconstruct the exact CG-XVA market inputs from a direct engine check on the desk's pillars
    // via central finite differences on funding borrow spread and counterparty hazard.
    let engine = CgXvaEngine::new(cfg);
    let as_of = snap.ref_date();
    let market = CgXvaMarketInputs {
        reference_date: as_of,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".to_string(),
                pillar_times: vec![0.5, 1.0, 2.0],
                zero_rates: vec![0.044, 0.0435, 0.0425],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".to_string(),
                pillar_times: vec![0.5, 1.0, 2.0],
                zero_rates: vec![0.028, 0.0275, 0.0270],
            },
        ],
        ir_reversions: vec![0.03, 0.025],
        ir_vols: vec![0.0085, 0.0075],
        fx_spots: vec![1.085],
        fx_vols: vec![0.105],
        correlation: vec![
            vec![1.0, 0.35, -0.18],
            vec![0.35, 1.0, 0.22],
            vec![-0.18, 0.22, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0],
            hazard_rates: vec![0.020, 0.0216],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0],
            hazard_rates: vec![0.012, 0.0126],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.0080,
        funding_lend_spread: 0.0030,
        im_funding_spread: 0.0040,
        csa_threshold: Some(25_000.0),
    };
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(ql_terminal::prelude::CamVanillaSwap {
            ccy_idx: 0,
            notional: 1_000_000.0,
            fixed_rate: 0.0445,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accruals: vec![0.5; 4],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxForward(ql_terminal::prelude::CamFxForward::from_strike(
            1, 800_000.0, 1.095, 1.5, true,
        )),
    ];
    let grid = snap.exposure_times();
    let aad = engine
        .try_compute_cg_xva_aad_greeks(&market, &trades, grid)
        .expect("AAD greeks");

    let eps = 1e-5;
    // 1. USD 2Y zero-rate delta
    let mut mp = market.clone();
    let mut mm = market.clone();
    mp.zero_curves[0].zero_rates[2] += eps;
    mm.zero_curves[0].zero_rates[2] -= eps;
    let fd_ir = (engine
        .try_evaluate_cg_xva(&mp, &trades, grid)
        .unwrap()
        .total_xva
        - engine
            .try_evaluate_cg_xva(&mm, &trades, grid)
            .unwrap()
            .total_xva)
        / (2.0 * eps);
    let aad_ir = aad.total_xva_gradients.d_zero_rates[0][2];
    assert!(
        (aad_ir - fd_ir).abs() <= 1e-3 * (1.0 + fd_ir.abs()),
        "IR delta mismatch: aad={aad_ir} vs fd={fd_ir}"
    );

    // 2. FX spot delta
    let mut mp = market.clone();
    let mut mm = market.clone();
    mp.fx_spots[0] += 1e-4;
    mm.fx_spots[0] -= 1e-4;
    let fd_fx = (engine
        .try_evaluate_cg_xva(&mp, &trades, grid)
        .unwrap()
        .total_xva
        - engine
            .try_evaluate_cg_xva(&mm, &trades, grid)
            .unwrap()
            .total_xva)
        / 2e-4;
    let aad_fx = aad.total_xva_gradients.d_fx_spots[0];
    assert!(
        (aad_fx - fd_fx).abs() <= 1e-3 * (1.0 + fd_fx.abs()),
        "FX delta mismatch: aad={aad_fx} vs fd={fd_fx}"
    );

    // 3. Counterparty hazard CS01
    let mut mp = market.clone();
    let mut mm = market.clone();
    mp.cpty_hazard.hazard_rates[1] += eps;
    mm.cpty_hazard.hazard_rates[1] -= eps;
    let fd_cs = (engine
        .try_evaluate_cg_xva(&mp, &trades, grid)
        .unwrap()
        .total_xva
        - engine
            .try_evaluate_cg_xva(&mm, &trades, grid)
            .unwrap()
            .total_xva)
        / (2.0 * eps);
    let aad_cs = aad.total_xva_gradients.d_cpty_hazard_rates[1];
    assert!(
        (aad_cs - fd_cs).abs() <= 1e-3 * (1.0 + fd_cs.abs()),
        "Cpty hazard sensi mismatch: aad={aad_cs} vs fd={fd_cs}"
    );

    // 4. Funding borrow spread sensitivity
    let mut mp = market.clone();
    let mut mm = market.clone();
    mp.funding_borrow_spread += eps;
    mm.funding_borrow_spread -= eps;
    let fd_fund = (engine
        .try_evaluate_cg_xva(&mp, &trades, grid)
        .unwrap()
        .total_xva
        - engine
            .try_evaluate_cg_xva(&mm, &trades, grid)
            .unwrap()
            .total_xva)
        / (2.0 * eps);
    let aad_fund = aad.total_xva_gradients.d_funding_borrow_spread;
    assert!(
        (aad_fund - fd_fund).abs() <= 1e-4 * (1.0 + fd_fund.abs()),
        "Funding borrow sensi mismatch: aad={aad_fund} vs fd={fd_fund}"
    );

    // Desk's own AAD report also exposes finite IR/FX/CS01/Funding gradients.
    assert_eq!(rep.total_xva_gradients.d_zero_rates.len(), 2);
    assert_eq!(rep.total_xva_gradients.d_fx_spots.len(), 1);
    assert_eq!(rep.total_xva_gradients.d_cpty_hazard_rates.len(), 2);
}

#[test]
fn render_frame_is_deterministic_plain_ascii_and_box_aligned() {
    let mut desk = InstitutionalOreaDesk::new()
        .with_amc_config(
            CamAmcCubeConfig::default()
                .with_paths(32, 16)
                .with_seeds(301, 302),
        )
        .with_cg_config(CgXvaConfig::default().with_paths(32).with_seed(303));

    let uncached = desk
        .render_frame()
        .expect("uncached render_frame should succeed");
    let snap = desk.evaluate().expect("evaluate should succeed");
    let cached = desk
        .render_frame()
        .expect("cached render_frame should succeed");
    let snap_frame = snap
        .render_frame()
        .expect("snapshot render_frame should succeed");

    assert_eq!(uncached, cached);
    assert_eq!(cached, snap_frame);
    assert!(cached.is_ascii(), "frame must be strictly plain ASCII");
    assert!(!cached.contains('\x1b'));
    assert!(!cached.contains("NaN") && !cached.contains("inf"));

    for token in [
        "INSTITUTIONAL OREA DESK",
        "AS-OF 2026-02-02",
        "SCENARIO: NORMAL",
        "[1] ISDA CRIF SIMM v2.8 vs BCBS-IOSCO IM SCHEDULE",
        "[2] CSA COLLATERAL ACCOUNT & PYKHTIN-ROSEN EULER XVA ALLOCATION",
        "[3] COMPUTATION-GRAPH REVERSE-MODE AAD XVA GREEKS (CgXvaEngine)",
        "[4] MULTICURVE DAG / P&L EXPLAIN / ZERO-TO-PAR / MARKET RISK BACKTEST",
        "[5] LIVE STRUCTURED DESK QUOTES",
        "DSF 2Y Recv",
        "RPA 2Y Swap",
        "Bond Repo 3M",
        "Pairwise VarSwp",
    ] {
        assert!(
            cached.contains(token),
            "missing `{token}` in rendered frame:\n{cached}"
        );
    }

    let widths: Vec<usize> = cached.lines().map(str::len).collect();
    assert!(widths.len() >= 20);
    assert!(
        widths.iter().all(|&w| w == widths[0]),
        "misaligned ASCII border widths: {widths:?}\n{cached}"
    );

    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let stressed = desk.render_frame().expect("stressed render_frame");
    assert!(stressed.contains("SCENARIO: CREDIT +100BP"));
    assert_ne!(cached, stressed);
}

#[test]
fn desk_workstation_tab_151_live_metric_reacts_smoothly_and_invalid_inputs_return_err() {
    let mut ws = DeskWorkstation::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];
    let mut values = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        ws.set_scenario(scenario);
        let frame = ws.step_tick();
        let val = frame
            .tab_live_metric(TabId::OreaSimmCrifCgXvaPnlBacktestStructuredDesk)
            .expect("Tab 151 metric must be populated");
        assert!(
            val.is_finite(),
            "Tab 151 live metric must be finite in {scenario:?}"
        );
        values.push(val);
    }
    // Every scenario must produce a distinct finite reaction on Tab 151.
    for i in 0..values.len() {
        for j in (i + 1)..values.len() {
            assert!(
                (values[i] - values[j]).abs() > 1e-9,
                "Tab 151 live metric did not react between {:?} ({}) and {:?} ({})",
                scenarios[i],
                values[i],
                scenarios[j],
                values[j]
            );
        }
    }

    // Malformed market inputs must return Err cleanly without panicking.
    let mut desk = InstitutionalOreaDesk::new();
    let base: MultiCurveMarketSnapshot = desk.scenario_market();

    let mut bad_fx = base.clone();
    bad_fx.fx_spots.clear();
    assert!(desk.evaluate_market(&bad_fx).is_err());

    let mut nan_quote = base.clone();
    nan_quote.curve_groups[0].quotes[0] = f64::NAN;
    assert!(desk.evaluate_market(&nan_quote).is_err());

    let mut neg_vol = base.clone();
    neg_vol.eq_vols[0] = -0.10;
    assert!(desk.evaluate_market(&neg_vol).is_err());

    let mut bad_corr = base;
    bad_corr.correlations[0] = 1.25;
    assert!(desk.evaluate_market(&bad_corr).is_err());
}
