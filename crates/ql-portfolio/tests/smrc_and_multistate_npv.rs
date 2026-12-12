use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_portfolio::{
    MultiStateCsaSpec, MultiStateNettingSetConfig, MultiStateNpvAggregator,
    MultiStatePortfolioCube, MultiStateTradeValuation, MultiStateTransitionInput, SmrcAssetClass,
    SmrcCapitalCalculator, SmrcCapitalConfig, SmrcNettingRule, SmrcTradeInput, SmrcTradeKind,
    smrc_supervisory_risk_weight,
};
use std::collections::BTreeMap;

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

#[test]
fn smrc_all_eight_trade_types_maturity_weights_and_breakdown_conservation() {
    // Verify ORE SMRC supervisory maturity-band weights across all 8 trade kinds.
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::IrSwap, 0.10, "USD", None, true),
        0.0,
        1e-14,
        1e-14,
        "IR <3m",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::IrSwap, 4.0, "USD", None, true),
        0.03,
        1e-14,
        1e-14,
        "IR 3y-5y",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::IrSwap, 7.5, "USD", None, true),
        0.04,
        1e-14,
        1e-14,
        "IR 5y-10y",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::IrSwap, 30.0, "USD", None, true),
        0.06,
        1e-14,
        1e-14,
        "IR >=25y",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::FxForward, 1.0, "EUR", Some("USD"), true),
        0.06,
        1e-14,
        1e-14,
        "FX major",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::FxOption, 1.0, "BRL", Some("USD"), true),
        0.20,
        1e-14,
        1e-14,
        "FX minor",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::EquityForward, 1.0, "USD", None, true),
        0.25,
        1e-14,
        1e-14,
        "EquityForward",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::EquityOption, 2.0, "USD", None, true),
        0.25,
        1e-14,
        1e-14,
        "EquityOption",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::CommodityForward, 1.0, "USD", None, true),
        0.20,
        1e-14,
        1e-14,
        "CommodityForward",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::CommoditySwap, 3.0, "USD", None, true),
        0.20,
        1e-14,
        1e-14,
        "CommoditySwap",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::CreditDefaultSwap, 5.0, "USD", None, true),
        0.07,
        1e-14,
        1e-14,
        "CDS IG 5y-10y",
    );
    assert_close(
        smrc_supervisory_risk_weight(SmrcTradeKind::CreditDefaultSwap, 5.0, "USD", None, false),
        0.12,
        1e-14,
        1e-14,
        "CDS HY",
    );

    let mut fx_usd = BTreeMap::new();
    fx_usd.insert("EUR".to_string(), 1.10_f64);
    fx_usd.insert("GBP".to_string(), 1.25_f64);
    fx_usd.insert("BRL".to_string(), 0.20_f64);

    let trades = vec![
        SmrcTradeInput::new(
            "T_IRS",
            "NS_A",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            10_000_000.0,
            "USD",
            7.0,
        )
        .with_npv(120_000.0, "USD"),
        SmrcTradeInput::new(
            "T_FXF",
            "NS_A",
            SmrcTradeKind::FxForward,
            "EURUSD",
            5_000_000.0,
            "EUR",
            1.0,
        )
        .with_secondary_ccy("USD")
        .with_npv(-35_000.0, "EUR"),
        SmrcTradeInput::new(
            "T_FXO",
            "NS_A",
            SmrcTradeKind::FxOption,
            "BRLUSD",
            4_000_000.0,
            "BRL",
            0.5,
        )
        .with_secondary_ccy("USD"),
        SmrcTradeInput::new(
            "T_EQF",
            "NS_B",
            SmrcTradeKind::EquityForward,
            "SPX",
            2_000_000.0,
            "USD",
            1.5,
        ),
        SmrcTradeInput::new(
            "T_EQO",
            "NS_B",
            SmrcTradeKind::EquityOption,
            "SPX",
            -1_200_000.0,
            "USD",
            1.5,
        ),
        SmrcTradeInput::new(
            "T_COMF",
            "NS_B",
            SmrcTradeKind::CommodityForward,
            "WTI",
            3_000_000.0,
            "USD",
            2.0,
        ),
        SmrcTradeInput::new(
            "T_COMS",
            "NS_B",
            SmrcTradeKind::CommoditySwap,
            "WTI",
            -1_000_000.0,
            "USD",
            2.0,
        ),
        SmrcTradeInput::new(
            "T_CDS_IG",
            "NS_A",
            SmrcTradeKind::CreditDefaultSwap,
            "ACME",
            6_000_000.0,
            "GBP",
            4.0,
        )
        .with_investment_grade(true),
        SmrcTradeInput::new(
            "T_CDS_HY",
            "NS_B",
            SmrcTradeKind::CreditDefaultSwap,
            "BETA",
            2_500_000.0,
            "USD",
            5.0,
        )
        .with_investment_grade(false),
    ];

    let calc = SmrcCapitalCalculator::try_new(SmrcCapitalConfig::default()).expect("smrc calc");
    let rep = calc.try_evaluate(&trades, &fx_usd).expect("smrc eval");

    // Verify all 5 asset classes populated.
    assert_eq!(rep.asset_class_capital.len(), 5);
    assert_eq!(rep.netting_sets.len(), 2);

    // Exact accounting conservation across buckets, netting sets, and asset classes.
    let sum_buckets: f64 = rep.buckets.iter().map(|b| b.capital_charge).sum();
    let sum_ns: f64 = rep.netting_sets.values().map(|n| n.total_capital).sum();
    let sum_ac: f64 = rep.asset_class_capital.values().sum();
    assert_close(
        sum_buckets,
        rep.total_capital,
        1e-14,
        1e-10,
        "sum buckets == total",
    );
    assert_close(
        sum_ns,
        rep.total_capital,
        1e-14,
        1e-10,
        "sum netting sets == total",
    );
    assert_close(
        sum_ac,
        rep.total_capital,
        1e-14,
        1e-10,
        "sum asset classes == total",
    );
    assert_close(
        rep.total_rwa,
        12.5 * rep.total_capital,
        1e-14,
        1e-10,
        "RWA == 12.5 * capital",
    );

    // Verify exact Equity bucket (NS_B, SPX): +2M and -1.2M at 25% -> Gross=0.8M, Net=0.2M,
    // Capital = 0.4 * 0.2M + 0.6 * 0.8M = 0.08M + 0.48M = 0.56M.
    assert_close(
        rep.asset_class_capital[&SmrcAssetClass::Equity],
        560_000.0,
        1e-14,
        1e-8,
        "exact SPX directional offset capital",
    );
}

#[test]
fn smrc_directional_hedge_offset_regulatory_floor_and_currency_scaling_invariance() {
    let fx_usd: BTreeMap<String, f64> = [
        ("EUR".to_string(), 1.15),
        ("GBP".to_string(), 1.28),
        ("JPY".to_string(), 1.0 / 150.0),
    ]
    .into_iter()
    .collect();

    // Equal-and-opposite IR swaps in same netting set & maturity band (5y-10y -> rw = 0.04).
    let hedged_pair = vec![
        SmrcTradeInput::new(
            "LONG",
            "NS_1",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            10_000_000.0,
            "USD",
            7.0,
        ),
        SmrcTradeInput::new(
            "SHORT",
            "NS_1",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            -10_000_000.0,
            "USD",
            7.0,
        ),
    ];
    let unhedged_pair = vec![
        SmrcTradeInput::new(
            "LONG1",
            "NS_1",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            10_000_000.0,
            "USD",
            7.0,
        ),
        SmrcTradeInput::new(
            "LONG2",
            "NS_1",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            10_000_000.0,
            "USD",
            7.0,
        ),
    ];
    // Opposite trades across DIFFERENT netting sets cannot offset.
    let split_ns_pair = vec![
        SmrcTradeInput::new(
            "LONG",
            "NS_1",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            10_000_000.0,
            "USD",
            7.0,
        ),
        SmrcTradeInput::new(
            "SHORT",
            "NS_2",
            SmrcTradeKind::IrSwap,
            "USD-SOFR",
            -10_000_000.0,
            "USD",
            7.0,
        ),
    ];

    let calc_default = SmrcCapitalCalculator::try_new(SmrcCapitalConfig::default()).unwrap();
    let rep_hedged = calc_default.try_evaluate(&hedged_pair, &fx_usd).unwrap();
    let rep_unhedged = calc_default.try_evaluate(&unhedged_pair, &fx_usd).unwrap();
    let rep_split = calc_default.try_evaluate(&split_ns_pair, &fx_usd).unwrap();

    // Gross = 2 * 0.04 * 10M = 800,000.
    // Equal-and-opposite: Net = 0, Capital = 0.6 * 800,000 = 480,000 (reduced charge, floor preserved!).
    assert_close(
        rep_hedged.total_gross_charge,
        800_000.0,
        1e-14,
        1e-8,
        "hedged gross",
    );
    assert_close(rep_hedged.total_net_charge, 0.0, 1e-14, 1e-12, "hedged net");
    assert_close(
        rep_hedged.total_capital,
        480_000.0,
        1e-14,
        1e-8,
        "hedged floor 0.6*Gross",
    );
    assert!(
        rep_hedged.total_capital > 0.0 && rep_hedged.total_capital < rep_unhedged.total_capital
    );
    assert_close(
        rep_unhedged.total_capital,
        800_000.0,
        1e-14,
        1e-8,
        "unhedged == Gross",
    );
    assert_close(
        rep_split.total_capital,
        800_000.0,
        1e-14,
        1e-8,
        "cross-NS no netting",
    );

    // SupervisoryOffset { gross_floor: 0.4 } -> 0.4 * Gross + 0.6 * Net = 320,000 on hedged pair.
    let calc_sup = SmrcCapitalCalculator::try_new(SmrcCapitalConfig {
        netting_rule: SmrcNettingRule::SupervisoryOffset { gross_floor: 0.4 },
        ..SmrcCapitalConfig::default()
    })
    .unwrap();
    let rep_sup = calc_sup.try_evaluate(&hedged_pair, &fx_usd).unwrap();
    assert_close(
        rep_sup.total_capital,
        320_000.0,
        1e-14,
        1e-8,
        "supervisory floor 0.4*Gross",
    );

    // Currency scaling invariance across USD, EUR, GBP base currencies.
    let multi_ccy_trades = vec![
        SmrcTradeInput::new(
            "T1",
            "NS1",
            SmrcTradeKind::IrSwap,
            "EUR-ESTR",
            8_000_000.0,
            "EUR",
            6.0,
        ),
        SmrcTradeInput::new(
            "T2",
            "NS1",
            SmrcTradeKind::IrSwap,
            "EUR-ESTR",
            -3_000_000.0,
            "EUR",
            6.0,
        ),
        SmrcTradeInput::new(
            "T3",
            "NS1",
            SmrcTradeKind::EquityOption,
            "FTSE",
            4_000_000.0,
            "GBP",
            1.0,
        ),
        SmrcTradeInput::new(
            "T4",
            "NS2",
            SmrcTradeKind::CommoditySwap,
            "GOLD",
            500_000_000.0,
            "JPY",
            2.0,
        ),
        SmrcTradeInput::new(
            "T5",
            "NS2",
            SmrcTradeKind::CreditDefaultSwap,
            "CORP",
            5_000_000.0,
            "USD",
            5.0,
        ),
    ];
    let rep_usd = calc_default
        .try_evaluate(&multi_ccy_trades, &fx_usd)
        .unwrap();

    let eur_usd = fx_usd["EUR"];
    let fx_eur: BTreeMap<String, f64> = [
        ("USD".to_string(), 1.0 / eur_usd),
        ("GBP".to_string(), fx_usd["GBP"] / eur_usd),
        ("JPY".to_string(), fx_usd["JPY"] / eur_usd),
    ]
    .into_iter()
    .collect();
    let calc_eur = SmrcCapitalCalculator::try_new(SmrcCapitalConfig {
        base_currency: "EUR".to_string(),
        ..SmrcCapitalConfig::default()
    })
    .unwrap();
    let rep_eur = calc_eur.try_evaluate(&multi_ccy_trades, &fx_eur).unwrap();

    assert_close(
        rep_eur.total_capital * eur_usd,
        rep_usd.total_capital,
        1e-13,
        1e-8,
        "SMRC currency scaling invariance USD vs EUR",
    );
    for (ac, &cap_usd) in &rep_usd.asset_class_capital {
        assert_close(
            rep_eur.asset_class_capital[ac] * eur_usd,
            cap_usd,
            1e-13,
            1e-8,
            &format!("SMRC asset class {ac:?} currency invariance"),
        );
    }
}

#[test]
fn multistate_npv_probability_conservation_zero_migration_csa_var_es_and_euler() {
    // 1. Probability conservation and config validation.
    assert!(MultiStateNpvAggregator::<f64>::try_new(1, 0.99, None, None).is_err());
    assert!(MultiStateNpvAggregator::<f64>::try_new(4, 1.0, None, None).is_err());
    assert!(MultiStateNpvAggregator::<f64>::try_new(4, 0.0, None, None).is_err());

    let agg = MultiStateNpvAggregator::<f64>::try_new(
        4,
        0.95,
        Some(vec!["A".into(), "BBB".into(), "BB".into(), "D".into()]),
        None,
    )
    .expect("aggregator");

    let trade_dummy =
        MultiStateTradeValuation::from_full_states("T1", "NS1", vec![100.0, 95.0, 80.0, 40.0]);

    // Non-conserving probabilities must fail.
    for bad_probs in [
        vec![0.80, 0.10, 0.05, 0.01],  // sums to 0.96
        vec![0.80, 0.15, 0.05, 0.02],  // sums to 1.02
        vec![0.85, 0.20, -0.06, 0.01], // negative probability
    ] {
        let mut cfgs = BTreeMap::new();
        cfgs.insert(
            "NS1".to_string(),
            MultiStateNettingSetConfig {
                initial_state: 0,
                transition: MultiStateTransitionInput::ProbabilityVector(bad_probs),
                csa: None,
            },
        );
        assert!(
            agg.try_aggregate_snapshot(std::slice::from_ref(&trade_dummy), &cfgs)
                .is_err()
        );
    }

    // Non-absorbing default row in transition matrix must fail.
    let bad_matrix = vec![
        vec![0.88, 0.08, 0.03, 0.01],
        vec![0.05, 0.85, 0.08, 0.02],
        vec![0.01, 0.06, 0.85, 0.08],
        vec![0.00, 0.00, 0.10, 0.90], // not absorbing!
    ];
    let mut bad_mat_cfgs = BTreeMap::new();
    bad_mat_cfgs.insert(
        "NS1".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::TransitionMatrix(bad_matrix),
            csa: None,
        },
    );
    assert!(
        agg.try_aggregate_snapshot(&[trade_dummy], &bad_mat_cfgs)
            .is_err()
    );

    // 2. Zero-migration-loss invariant when all states have identical NPVs.
    let valid_mat = vec![
        vec![0.88, 0.08, 0.03, 0.01],
        vec![0.05, 0.84, 0.08, 0.03],
        vec![0.01, 0.06, 0.85, 0.08],
        vec![0.00, 0.00, 0.00, 1.00],
    ];
    let flat_trades = vec![
        MultiStateTradeValuation::from_full_states("FLAT_1", "NS1", vec![500.0; 4]),
        MultiStateTradeValuation::from_non_default_and_recovery(
            "FLAT_2",
            "NS1",
            vec![300.0; 3],
            1.0, // R = 1.0 makes default state identical to 300.0
        ),
    ];
    let mut cfgs = BTreeMap::new();
    cfgs.insert(
        "NS1".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::TransitionMatrix(valid_mat.clone()),
            csa: None,
        },
    );
    let flat_rep = agg.try_aggregate_snapshot(&flat_trades, &cfgs).unwrap();
    let ns_flat = &flat_rep.netting_sets["NS1"];
    assert_close(
        ns_flat.expected_migration_adjustment,
        0.0,
        1e-14,
        1e-13,
        "flat EMVA == 0",
    );
    assert_close(ns_flat.migration_var, 0.0, 1e-14, 1e-13, "flat VaR == 0");
    assert_close(
        ns_flat.migration_expected_shortfall,
        0.0,
        1e-14,
        1e-13,
        "flat ES == 0",
    );
    for tr_attr in &ns_flat.trade_attributions {
        assert_close(
            tr_attr.expected_migration_adjustment,
            0.0,
            1e-14,
            1e-13,
            "flat trade EMVA",
        );
        assert_close(tr_attr.var_attribution, 0.0, 1e-14, 1e-13, "flat trade VaR");
        assert_close(
            tr_attr.expected_shortfall_attribution,
            0.0,
            1e-14,
            1e-13,
            "flat trade ES",
        );
    }

    // 3. Exact closed-form discrete migration VaR, ES, and trade Euler attribution.
    // Initial state s_0 = 1 ("BBB"), transition row p = [0.05, 0.84, 0.08, 0.03].
    // Trade 1 (explicit): [110, 100, 85, 40]  (default recovery = 40)
    // Trade 2 (recovery R=0.5 on s_0=60): [64, 60, 50, 30]
    // Netting set raw state NPVs: [174, 160, 135, 70]
    // Migration P&L Delta V: [+14, 0, -25, -90]
    // Migration Loss L = -Delta V: [-14, 0, +25, +90]
    // Sorted by loss:
    //   m=0: state 0 (L=-14, p=0.05, F=0.05)
    //   m=1: state 1 (L=  0, p=0.84, F=0.89)
    //   m=2: state 2 (L= 25, p=0.08, F=0.97)  <-- alpha = 0.95 hits here!
    //   m=3: state 3 (L= 90, p=0.03, F=1.00)
    // Exact VaR_0.95 = 25.0
    // Exact ES_0.95 = ((0.97 - 0.95)*25 + 0.03*90) / 0.05 = (0.5 + 2.7) / 0.05 = 64.0
    // Exact EMVA = 0.05*(14) + 0.84*(0) + 0.08*(-25) + 0.03*(-90) = 0.7 - 2.0 - 2.7 = -4.0
    let trades = vec![
        MultiStateTradeValuation::from_full_states("T1", "NS1", vec![110.0, 100.0, 85.0, 40.0]),
        MultiStateTradeValuation::from_non_default_and_recovery(
            "T2",
            "NS1",
            vec![64.0, 60.0, 50.0],
            0.5,
        ),
    ];
    let rep = agg.try_aggregate_snapshot(&trades, &cfgs).unwrap();
    let ns = &rep.netting_sets["NS1"];

    assert_close(
        ns.initial_state_npv,
        160.0,
        1e-14,
        1e-12,
        "initial_state_npv",
    );
    assert_close(
        ns.expected_migration_adjustment,
        -4.0,
        1e-14,
        1e-12,
        "exact EMVA",
    );
    assert_close(
        ns.expected_npv,
        156.0,
        1e-14,
        1e-12,
        "expected_npv conservation",
    );
    assert_close(
        ns.migration_var,
        25.0,
        1e-14,
        1e-12,
        "exact discrete VaR_0.95",
    );
    assert_close(
        ns.migration_expected_shortfall,
        64.0,
        1e-14,
        1e-12,
        "exact discrete ES_0.95",
    );

    // Exact trade Euler additivity:
    // T1: L_1 = [-10, 0, 15, 60] -> ES_1 = 0.4 * 15 + 0.6 * 60 = 6 + 36 = 42.0
    // T2: L_2 = [ -4, 0, 10, 30] -> ES_2 = 0.4 * 10 + 0.6 * 30 = 4 + 18 = 22.0
    assert_close(
        ns.trade_attributions[0].expected_shortfall_attribution,
        42.0,
        1e-14,
        1e-12,
        "T1 ES Euler",
    );
    assert_close(
        ns.trade_attributions[1].expected_shortfall_attribution,
        22.0,
        1e-14,
        1e-12,
        "T2 ES Euler",
    );
    let sum_emva: f64 = ns
        .trade_attributions
        .iter()
        .map(|t| t.expected_migration_adjustment)
        .sum();
    let sum_var: f64 = ns
        .trade_attributions
        .iter()
        .map(|t| t.var_attribution)
        .sum();
    let sum_es: f64 = ns
        .trade_attributions
        .iter()
        .map(|t| t.expected_shortfall_attribution)
        .sum();
    assert_close(
        sum_emva,
        ns.expected_migration_adjustment,
        1e-14,
        1e-12,
        "Euler EMVA sum",
    );
    assert_close(sum_var, ns.migration_var, 1e-14, 1e-12, "Euler VaR sum");
    assert_close(
        sum_es,
        ns.migration_expected_shortfall,
        1e-14,
        1e-12,
        "Euler ES sum",
    );

    // 4. CSA threshold/MTA collateralization mitigates default loss while preserving additivity.
    let mut cfgs_csa = BTreeMap::new();
    cfgs_csa.insert(
        "NS1".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::TransitionMatrix(valid_mat.clone()),
            csa: Some(MultiStateCsaSpec::new(30.0, 30.0, 10.0, 0.0)), // H+MTA = 40 -> C0 = 120, uncoll = 40/160 = 0.25
        },
    );
    let rep_csa = agg.try_aggregate_snapshot(&trades, &cfgs_csa).unwrap();
    let ns_csa = &rep_csa.netting_sets["NS1"];
    assert_close(
        ns_csa.collateral_held,
        120.0,
        1e-14,
        1e-12,
        "CSA collateral held",
    );
    assert_close(
        ns_csa.uncollateralized_default_ratio,
        0.25,
        1e-14,
        1e-12,
        "CSA uncoll ratio",
    );
    // Mitigated default loss = 0.25 * 90 = 22.5 -> state 3 loss drops from 90 to 22.5 (< state 2 loss 25!).
    assert_close(
        ns_csa.migration_loss_by_state[3],
        22.5,
        1e-14,
        1e-12,
        "CSA mitigated default loss",
    );
    assert!(ns_csa.migration_expected_shortfall < ns.migration_expected_shortfall);
    let sum_es_csa: f64 = ns_csa
        .trade_attributions
        .iter()
        .map(|t| t.expected_shortfall_attribution)
        .sum();
    assert_close(
        sum_es_csa,
        ns_csa.migration_expected_shortfall,
        1e-14,
        1e-12,
        "CSA trade ES additivity",
    );

    // 5. Multi-horizon MultiStatePortfolioCube evaluation.
    let cube = MultiStatePortfolioCube::try_new(
        vec![0.5, 1.0, 2.0],
        4,
        Some(vec!["A".into(), "BBB".into(), "BB".into(), "D".into()]),
        vec![trades.clone(), trades.clone(), trades],
    )
    .expect("portfolio cube");
    let cube_rep = agg
        .try_aggregate_cube(&cube, &[cfgs.clone(), cfgs_csa, cfgs])
        .expect("cube aggregation");
    assert_eq!(cube_rep.horizons.len(), 3);
    assert_close(
        cube_rep.sum_expected_shortfall_profile[0],
        64.0,
        1e-14,
        1e-12,
        "cube h0 ES",
    );
    assert!(
        cube_rep.sum_expected_shortfall_profile[1] < cube_rep.sum_expected_shortfall_profile[0]
    );

    // 6. Tied-state permutation symmetry and exact discrete ES boundary splitting.
    let tie_agg = MultiStateNpvAggregator::<f64>::try_new(4, 0.90, None, None).unwrap();
    let tie_trades_a = vec![
        MultiStateTradeValuation::from_full_states("A", "NS", vec![100.0, 94.0, 92.0, 70.0]),
        MultiStateTradeValuation::from_full_states("B", "NS", vec![50.0, 46.0, 48.0, 30.0]),
    ];
    // Swap states 1 and 2 (both have total netting-set loss = 10.0, p = [0.80, 0.12, 0.04, 0.04]).
    let tie_trades_b = vec![
        MultiStateTradeValuation::from_full_states("A", "NS", vec![100.0, 92.0, 94.0, 70.0]),
        MultiStateTradeValuation::from_full_states("B", "NS", vec![50.0, 48.0, 46.0, 30.0]),
    ];
    let mut tie_cfg_a = BTreeMap::new();
    tie_cfg_a.insert(
        "NS".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 0,
            transition: MultiStateTransitionInput::ProbabilityVector(vec![0.80, 0.12, 0.04, 0.04]),
            csa: None,
        },
    );
    let mut tie_cfg_b = BTreeMap::new();
    tie_cfg_b.insert(
        "NS".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 0,
            transition: MultiStateTransitionInput::ProbabilityVector(vec![0.80, 0.04, 0.12, 0.04]),
            csa: None,
        },
    );
    let ra = tie_agg
        .try_aggregate_snapshot(&tie_trades_a, &tie_cfg_a)
        .unwrap();
    let rb = tie_agg
        .try_aggregate_snapshot(&tie_trades_b, &tie_cfg_b)
        .unwrap();
    let nsa = &ra.netting_sets["NS"];
    let nsb = &rb.netting_sets["NS"];
    // Exact ES_0.90 = (0.06 * 10 + 0.04 * 50) / 0.10 = 26.0.
    assert_close(nsa.migration_var, 10.0, 1e-14, 1e-12, "tied VaR");
    assert_close(
        nsa.migration_expected_shortfall,
        26.0,
        1e-14,
        1e-12,
        "tied ES",
    );
    assert_close(
        nsa.migration_expected_shortfall,
        nsb.migration_expected_shortfall,
        1e-14,
        1e-12,
        "tied ES permutation symmetry",
    );
    for i in 0..2 {
        assert_close(
            nsa.trade_attributions[i].expected_shortfall_attribution,
            nsb.trade_attributions[i].expected_shortfall_attribution,
            1e-14,
            1e-12,
            &format!("tied trade {i} ES attribution permutation symmetry"),
        );
    }
}

#[test]
fn smrc_and_multistate_dual1_arena_tape_vs_central_fd_and_rollback() {
    // --- Part A: SMRC Dual<1> & ArenaTape sensitivities vs central FD ---
    // Params: [0] swap1_notional, [1] swap2_notional, [2] eq_notional, [3] fx_eur_usd
    let smrc_base = [12_000_000.0_f64, -4_500_000.0, 3_000_000.0, 1.14];

    fn eval_smrc<T: Real>(p: [T; 4]) -> T {
        let mut fx = BTreeMap::new();
        fx.insert("EUR".to_string(), p[3]);
        let trades = vec![
            SmrcTradeInput::new(
                "S1",
                "NS1",
                SmrcTradeKind::IrSwap,
                "EUR-ESTR",
                p[0],
                "EUR",
                7.0,
            ),
            SmrcTradeInput::new(
                "S2",
                "NS1",
                SmrcTradeKind::IrSwap,
                "EUR-ESTR",
                p[1],
                "EUR",
                7.0,
            ),
            SmrcTradeInput::new(
                "E1",
                "NS1",
                SmrcTradeKind::EquityOption,
                "SX5E",
                p[2],
                "EUR",
                1.0,
            ),
        ];
        let calc = SmrcCapitalCalculator::try_new(SmrcCapitalConfig::default()).unwrap();
        calc.try_evaluate(&trades, &fx).unwrap().total_capital
    }

    let mut smrc_fd = [0.0_f64; 4];
    for i in 0..4 {
        let h = 1e-5 * smrc_base[i].abs().max(1.0);
        let mut up = smrc_base;
        let mut dn = smrc_base;
        up[i] += h;
        dn[i] -= h;
        let fd = (eval_smrc(up) - eval_smrc(dn)) / (2.0 * h);
        smrc_fd[i] = fd;

        let mut dp = smrc_base.map(Dual::<1>::from_value);
        dp[i] = Dual::<1>::variable(smrc_base[i], 0);
        let out = eval_smrc(dp);
        assert_close(
            out.d[0],
            fd,
            1e-7,
            1e-5,
            &format!("SMRC Dual<1> param {i} vs FD"),
        );
    }

    // Smooth abs at exact zero net exposure stays finite and differentiable!
    let smooth_calc = SmrcCapitalCalculator::try_new(SmrcCapitalConfig {
        smooth_abs_eps: 1e-3,
        ..SmrcCapitalConfig::default()
    })
    .unwrap();
    let d_notional = Dual::<1>::variable(10_000_000.0, 0);
    let smooth_rep = smooth_calc
        .try_evaluate(
            &[
                SmrcTradeInput::new(
                    "L",
                    "NS",
                    SmrcTradeKind::IrSwap,
                    "USD-SOFR",
                    d_notional,
                    "USD",
                    7.0,
                ),
                SmrcTradeInput::new(
                    "S",
                    "NS",
                    SmrcTradeKind::IrSwap,
                    "USD-SOFR",
                    Dual::<1>::from_value(-10_000_000.0),
                    "USD",
                    7.0,
                ),
            ],
            &BTreeMap::new(),
        )
        .unwrap();
    assert!(smooth_rep.total_capital.all_lanes_finite());

    // Exact Euler theorem verification: d(ES)/d(trade_multiplier_i) == expected_shortfall_attribution!
    let euler_agg = MultiStateNpvAggregator::<Dual<1>>::try_new(4, 0.95, None, None).unwrap();
    let euler_probs = vec![
        Dual::<1>::from_value(0.05),
        Dual::<1>::from_value(0.84),
        Dual::<1>::from_value(0.08),
        Dual::<1>::from_value(0.03),
    ];
    let mut euler_cfgs = BTreeMap::new();
    euler_cfgs.insert(
        "NS1".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(euler_probs),
            csa: None,
        },
    );
    for trade_idx in 0..2 {
        let m0 = if trade_idx == 0 {
            Dual::<1>::variable(1.0, 0)
        } else {
            Dual::<1>::from_value(1.0)
        };
        let m1 = if trade_idx == 1 {
            Dual::<1>::variable(1.0, 0)
        } else {
            Dual::<1>::from_value(1.0)
        };
        let euler_trades = vec![
            MultiStateTradeValuation::from_full_states(
                "T1",
                "NS1",
                vec![
                    Dual::<1>::from_value(110.0),
                    Dual::<1>::from_value(100.0),
                    Dual::<1>::from_value(85.0),
                    Dual::<1>::from_value(40.0),
                ],
            )
            .with_multiplier(m0),
            MultiStateTradeValuation::from_non_default_and_recovery(
                "T2",
                "NS1",
                vec![
                    Dual::<1>::from_value(64.0),
                    Dual::<1>::from_value(60.0),
                    Dual::<1>::from_value(50.0),
                ],
                Dual::<1>::from_value(0.5),
            )
            .with_multiplier(m1),
        ];
        let er = euler_agg
            .try_aggregate_snapshot(&euler_trades, &euler_cfgs)
            .unwrap();
        let ns_e = &er.netting_sets["NS1"];
        assert_close(
            ns_e.migration_expected_shortfall.d[0],
            ns_e.trade_attributions[trade_idx]
                .expected_shortfall_attribution
                .val(),
            1e-13,
            1e-12,
            &format!("Euler theorem ES partial derivative trade {trade_idx}"),
        );
        assert_close(
            ns_e.migration_var.d[0],
            ns_e.trade_attributions[trade_idx].var_attribution.val(),
            1e-13,
            1e-12,
            &format!("Euler theorem VaR partial derivative trade {trade_idx}"),
        );
        assert_close(
            ns_e.expected_migration_adjustment.d[0],
            ns_e.trade_attributions[trade_idx]
                .expected_migration_adjustment
                .val(),
            1e-13,
            1e-12,
            &format!("Euler theorem EMVA partial derivative trade {trade_idx}"),
        );
    }

    // --- Part B: MultiStateNpvAggregator Dual<1> & ArenaTape sensitivities vs central FD ---
    // Params: [0] T1_s1 (BBB), [1] T1_s2 (BB), [2] T2_recovery, [3] CSA_threshold, [4] p_default
    // With p = [0.05, 0.87 - p_default, 0.08, p_default] so sum p_s = 1 identically along perturbations!
    let ms_base = [100.0_f64, 82.0, 0.45, 35.0, 0.03];

    fn eval_ms<T: Real>(p: [T; 5]) -> (T, T) {
        let agg = MultiStateNpvAggregator::<T>::try_new(4, 0.95, None, None).unwrap();
        let trades = vec![
            MultiStateTradeValuation::from_full_states(
                "T1",
                "NS1",
                vec![T::from_f64(112.0), p[0], p[1], T::from_f64(42.0)],
            ),
            MultiStateTradeValuation::from_non_default_and_recovery(
                "T2",
                "NS1",
                vec![T::from_f64(68.0), T::from_f64(60.0), T::from_f64(48.0)],
                p[2],
            ),
        ];
        let probs = vec![
            T::from_f64(0.05),
            T::from_f64(0.87) - p[4],
            T::from_f64(0.08),
            p[4],
        ];
        let mut cfgs = BTreeMap::new();
        cfgs.insert(
            "NS1".to_string(),
            MultiStateNettingSetConfig {
                initial_state: 1,
                transition: MultiStateTransitionInput::ProbabilityVector(probs),
                csa: Some(MultiStateCsaSpec::new(
                    p[3],
                    T::from_f64(30.0),
                    T::from_f64(10.0),
                    T::zero(),
                )),
            },
        );
        let rep = agg.try_aggregate_snapshot(&trades, &cfgs).unwrap();
        let ns = &rep.netting_sets["NS1"];
        (
            ns.expected_migration_adjustment,
            ns.migration_expected_shortfall,
        )
    }

    let mut ms_fd_emva = [0.0_f64; 5];
    let mut ms_fd_es = [0.0_f64; 5];
    for i in 0..5 {
        let h = 1e-5 * ms_base[i].abs().max(0.01);
        let mut up = ms_base;
        let mut dn = ms_base;
        up[i] += h;
        dn[i] -= h;
        let (eu, su) = eval_ms(up);
        let (ed, sd) = eval_ms(dn);
        ms_fd_emva[i] = (eu - ed) / (2.0 * h);
        ms_fd_es[i] = (su - sd) / (2.0 * h);

        let mut dp = ms_base.map(Dual::<1>::from_value);
        dp[i] = Dual::<1>::variable(ms_base[i], 0);
        let (d_emva, d_es) = eval_ms(dp);
        assert_close(
            d_emva.d[0],
            ms_fd_emva[i],
            1e-6,
            1e-6,
            &format!("MultiState EMVA Dual<1> param {i} vs FD"),
        );
        assert_close(
            d_es.d[0],
            ms_fd_es[i],
            1e-6,
            1e-6,
            &format!("MultiState ES Dual<1> param {i} vs FD"),
        );
    }

    // --- Part C: ArenaTape reverse-mode gradients & rollback_on_err zero-leak checks ---
    let guard = TapeScope::guard();

    let tv_smrc: [TapeVar<f64>; 4] = smrc_base.map(|v| TapeScope::with_active(|t| t.input(v)));
    let tv_cap = eval_smrc(tv_smrc);
    let g_smrc = TapeScope::gradient_from(tv_cap);
    for i in 0..4 {
        assert_close(
            g_smrc.gradient(tv_smrc[i]),
            smrc_fd[i],
            1e-7,
            1e-5,
            &format!("SMRC ArenaTape param {i} vs FD"),
        );
    }

    let tv_ms: [TapeVar<f64>; 5] = ms_base.map(|v| TapeScope::with_active(|t| t.input(v)));
    let (tv_emva, tv_es) = eval_ms(tv_ms);
    let g_emva = TapeScope::gradient_from(tv_emva);
    let g_es = TapeScope::gradient_from(tv_es);
    for i in 0..5 {
        assert_close(
            g_emva.gradient(tv_ms[i]),
            ms_fd_emva[i],
            1e-6,
            1e-6,
            &format!("MultiState EMVA ArenaTape param {i} vs FD"),
        );
        assert_close(
            g_es.gradient(tv_ms[i]),
            ms_fd_es[i],
            1e-6,
            1e-6,
            &format!("MultiState ES ArenaTape param {i} vs FD"),
        );
    }

    // Zero-leak rollback check on SMRC error after valid trade pushes ops onto tape.
    let smrc_calc = SmrcCapitalCalculator::try_new(SmrcCapitalConfig::default()).unwrap();
    let mut tv_fx = BTreeMap::new();
    tv_fx.insert("EUR".to_string(), tv_smrc[3]);
    let bad_smrc_trades = vec![
        SmrcTradeInput::new(
            "GOOD",
            "NS1",
            SmrcTradeKind::IrSwap,
            "EUR-ESTR",
            tv_smrc[0],
            "EUR",
            7.0,
        ),
        SmrcTradeInput::new(
            "BAD",
            "NS1",
            SmrcTradeKind::IrSwap,
            "GBP-SONIA",
            tv_smrc[1],
            "GBP",
            7.0,
        ),
    ];
    let len_before_smrc = TapeScope::with_active(|t| t.len());
    assert!(smrc_calc.try_evaluate(&bad_smrc_trades, &tv_fx).is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before_smrc,
        "SmrcCapitalCalculator::try_evaluate must roll back ArenaTape on error"
    );

    // Zero-leak rollback check on MultiStateNpvAggregator error after NS1 pushes ops onto tape.
    let tv_agg = MultiStateNpvAggregator::<TapeVar<f64>>::try_new(4, 0.95, None, None).unwrap();
    let bad_ms_trades = vec![
        MultiStateTradeValuation::from_full_states(
            "GOOD_T",
            "NS1",
            vec![
                TapeVar::from_f64(110.0),
                tv_ms[0],
                tv_ms[1],
                TapeVar::from_f64(40.0),
            ],
        ),
        MultiStateTradeValuation::from_full_states(
            "BAD_NS",
            "NS2",
            vec![TapeVar::from_f64(50.0); 4],
        ),
    ];
    let mut partial_cfgs = BTreeMap::new();
    partial_cfgs.insert(
        "NS1".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(vec![
                TapeVar::from_f64(0.05),
                TapeVar::from_f64(0.84),
                TapeVar::from_f64(0.08),
                TapeVar::from_f64(0.03),
            ]),
            csa: None,
        },
    );
    // Missing NS2 triggers error after NS1 already accumulated ops on the tape!
    let len_before_ms = TapeScope::with_active(|t| t.len());
    assert!(
        tv_agg
            .try_aggregate_snapshot(&bad_ms_trades, &partial_cfgs)
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before_ms,
        "MultiStateNpvAggregator::try_aggregate_snapshot must roll back ArenaTape on error"
    );

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn multistate_netting_set_closeout_before_recovery_and_signed_collateral() {
    let agg = MultiStateNpvAggregator::<f64>::try_new(4, 0.95, None, None).unwrap();
    let probs = vec![0.05, 0.84, 0.08, 0.03];

    // 1. Two equal-and-opposite trades (+100 and -100, R = 0.4) in the same netting set:
    //    ISDA close-out nets E_NS = 0 BEFORE recovery -> zero default loss!
    let offsetting = vec![
        MultiStateTradeValuation::from_non_default_and_recovery(
            "LONG",
            "NS_NET",
            vec![105.0, 100.0, 95.0],
            0.4,
        ),
        MultiStateTradeValuation::from_non_default_and_recovery(
            "SHORT",
            "NS_NET",
            vec![-105.0, -100.0, -95.0],
            0.4,
        ),
    ];
    let mut cfg_uncoll = BTreeMap::new();
    cfg_uncoll.insert(
        "NS_NET".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs.clone()),
            csa: None,
        },
    );
    let rep_off = agg
        .try_aggregate_snapshot(&offsetting, &cfg_uncoll)
        .unwrap();
    let ns_off = &rep_off.netting_sets["NS_NET"];
    assert_close(
        ns_off.raw_state_npvs[3],
        0.0,
        1e-14,
        1e-12,
        "offsetting trades raw default NPV == 0",
    );
    assert_close(
        ns_off.state_npvs[3],
        0.0,
        1e-14,
        1e-12,
        "offsetting trades eff default NPV == 0",
    );
    assert_close(
        ns_off.migration_loss_by_state[3],
        0.0,
        1e-14,
        1e-12,
        "offsetting trades default loss == 0",
    );
    assert_close(
        ns_off.expected_migration_adjustment,
        0.0,
        1e-14,
        1e-12,
        "offsetting EMVA == 0",
    );
    assert_close(
        ns_off.migration_expected_shortfall,
        0.0,
        1e-14,
        1e-12,
        "offsetting ES == 0",
    );

    // 2. Partially offsetting trades with heterogeneous recoveries (+100 @ R=0.4, -60 @ R=0.6):
    //    E_NS = 40, W_NS = 160, eff_lgd = (100*0.6 + 60*0.4)/160 = 0.525, loss = 21.0, V_def = 19.0.
    //    Verify both exact accounting additivity and exact Euler partial derivatives in Dual<1>!
    let partial_trades_f64 = vec![
        MultiStateTradeValuation::from_non_default_and_recovery(
            "POS",
            "NS_NET",
            vec![108.0, 100.0, 90.0],
            0.4,
        ),
        MultiStateTradeValuation::from_non_default_and_recovery(
            "NEG",
            "NS_NET",
            vec![-64.0, -60.0, -54.0],
            0.6,
        ),
    ];
    let rep_part = agg
        .try_aggregate_snapshot(&partial_trades_f64, &cfg_uncoll)
        .unwrap();
    let ns_part = &rep_part.netting_sets["NS_NET"];
    assert_close(
        ns_part.state_npvs[3],
        19.0,
        1e-14,
        1e-12,
        "partially offsetting close-out default NPV",
    );
    assert_close(
        ns_part.migration_loss_by_state[3],
        21.0,
        1e-14,
        1e-12,
        "partially offsetting close-out default loss",
    );
    let sum_part_es: f64 = ns_part
        .trade_attributions
        .iter()
        .map(|t| t.expected_shortfall_attribution)
        .sum();
    let sum_part_var: f64 = ns_part
        .trade_attributions
        .iter()
        .map(|t| t.var_attribution)
        .sum();
    let sum_part_emva: f64 = ns_part
        .trade_attributions
        .iter()
        .map(|t| t.expected_migration_adjustment)
        .sum();
    assert_close(
        sum_part_es,
        ns_part.migration_expected_shortfall,
        1e-14,
        1e-12,
        "partial offsetting ES additivity",
    );
    assert_close(
        sum_part_var,
        ns_part.migration_var,
        1e-14,
        1e-12,
        "partial offsetting VaR additivity",
    );
    assert_close(
        sum_part_emva,
        ns_part.expected_migration_adjustment,
        1e-14,
        1e-12,
        "partial offsetting EMVA additivity",
    );

    // Exact Euler partial derivative verification on mixed-sign heterogeneous-recovery netting set.
    let euler_agg = MultiStateNpvAggregator::<Dual<1>>::try_new(4, 0.95, None, None).unwrap();
    let mut euler_cfgs = BTreeMap::new();
    euler_cfgs.insert(
        "NS_NET".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(
                probs.iter().copied().map(Dual::<1>::from_value).collect(),
            ),
            csa: None,
        },
    );
    for idx in 0..2 {
        let m0 = if idx == 0 {
            Dual::<1>::variable(1.0, 0)
        } else {
            Dual::<1>::from_value(1.0)
        };
        let m1 = if idx == 1 {
            Dual::<1>::variable(1.0, 0)
        } else {
            Dual::<1>::from_value(1.0)
        };
        let trades_d = vec![
            MultiStateTradeValuation::from_non_default_and_recovery(
                "POS",
                "NS_NET",
                vec![
                    Dual::<1>::from_value(108.0),
                    Dual::<1>::from_value(100.0),
                    Dual::<1>::from_value(90.0),
                ],
                Dual::<1>::from_value(0.4),
            )
            .with_multiplier(m0),
            MultiStateTradeValuation::from_non_default_and_recovery(
                "NEG",
                "NS_NET",
                vec![
                    Dual::<1>::from_value(-64.0),
                    Dual::<1>::from_value(-60.0),
                    Dual::<1>::from_value(-54.0),
                ],
                Dual::<1>::from_value(0.6),
            )
            .with_multiplier(m1),
        ];
        let er = euler_agg
            .try_aggregate_snapshot(&trades_d, &euler_cfgs)
            .unwrap();
        let ns_e = &er.netting_sets["NS_NET"];
        assert_close(
            ns_e.migration_expected_shortfall.d[0],
            ns_e.trade_attributions[idx]
                .expected_shortfall_attribution
                .val(),
            1e-13,
            1e-12,
            &format!("mixed-sign Euler ES derivative trade {idx}"),
        );
        assert_close(
            ns_e.expected_migration_adjustment.d[0],
            ns_e.trade_attributions[idx]
                .expected_migration_adjustment
                .val(),
            1e-13,
            1e-12,
            &format!("mixed-sign Euler EMVA derivative trade {idx}"),
        );
    }

    // 3. Signed negative collateral_held (unsegregated VM posted by bank):
    //    pre_def_val = 50.0, C0 = -30.0, R = 0.4 -> U_NS = (50 - (-30))^+ = 80.0,
    //    default loss = 0.6 * 80 = 48.0, V_def = 50 - 48 = 2.0, uncoll_ratio = 80/50 = 1.6.
    let single_rec = vec![MultiStateTradeValuation::from_non_default_and_recovery(
        "T1",
        "NS_NEG_C",
        vec![55.0, 50.0, 45.0],
        0.4,
    )];
    let single_exp = vec![MultiStateTradeValuation::from_full_states(
        "T1",
        "NS_NEG_C",
        vec![55.0, 50.0, 45.0, 20.0],
    )];
    let mut cfg_neg_c = BTreeMap::new();
    cfg_neg_c.insert(
        "NS_NEG_C".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs.clone()),
            csa: Some(MultiStateCsaSpec::new(0.0, 0.0, 0.0, 0.0).with_initial_collateral(-30.0)),
        },
    );
    for (label, trs) in [("recovery", &single_rec), ("explicit", &single_exp)] {
        let rep_nc = agg.try_aggregate_snapshot(trs, &cfg_neg_c).unwrap();
        let ns_nc = &rep_nc.netting_sets["NS_NEG_C"];
        assert_close(
            ns_nc.collateral_held,
            -30.0,
            1e-14,
            1e-12,
            &format!("{label} signed collateral_held"),
        );
        assert_close(
            ns_nc.uncollateralized_default_ratio,
            1.6,
            1e-14,
            1e-12,
            &format!("{label} negative C0 uncoll ratio 80/50"),
        );
        assert_close(
            ns_nc.migration_loss_by_state[3],
            48.0,
            1e-14,
            1e-12,
            &format!("{label} negative C0 default loss == 48"),
        );
        assert_close(
            ns_nc.state_npvs[3],
            2.0,
            1e-14,
            1e-12,
            &format!("{label} negative C0 default NPV == 2"),
        );
    }

    // 4. Over-collateralization (C0 = +80 > E_NS = 50) yields U_NS = 0 and zero default loss.
    let mut cfg_over_c = BTreeMap::new();
    cfg_over_c.insert(
        "NS_NEG_C".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs.clone()),
            csa: Some(MultiStateCsaSpec::new(0.0, 0.0, 0.0, 0.0).with_initial_collateral(80.0)),
        },
    );
    let rep_oc = agg
        .try_aggregate_snapshot(&single_rec, &cfg_over_c)
        .unwrap();
    let ns_oc = &rep_oc.netting_sets["NS_NEG_C"];
    assert_close(
        ns_oc.uncollateralized_default_ratio,
        0.0,
        1e-14,
        1e-12,
        "over-collateralized ratio == 0",
    );
    assert_close(
        ns_oc.migration_loss_by_state[3],
        0.0,
        1e-14,
        1e-12,
        "over-collateralized default loss == 0",
    );

    // 5. Flat zero-MTM netting set (+100 and -100, R = 0.4) with bank-posted VM C0 = -30:
    //    U_NS = (0 - (-30))^+ = 30 -> default loss = 18.0, trade attributions sum to 18.0.
    let mut cfg_flat_neg_c = BTreeMap::new();
    cfg_flat_neg_c.insert(
        "NS_NET".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs.clone()),
            csa: Some(MultiStateCsaSpec::new(0.0, 0.0, 0.0, 0.0).with_initial_collateral(-30.0)),
        },
    );
    let rep_fn = agg
        .try_aggregate_snapshot(&offsetting, &cfg_flat_neg_c)
        .unwrap();
    let ns_fn = &rep_fn.netting_sets["NS_NET"];
    assert_close(
        ns_fn.migration_loss_by_state[3],
        18.0,
        1e-14,
        1e-12,
        "flat NS + posted VM C0=-30 default loss == 18",
    );
    let sum_fn_es: f64 = ns_fn
        .trade_attributions
        .iter()
        .map(|t| t.expected_shortfall_attribution)
        .sum();
    assert_close(
        sum_fn_es,
        ns_fn.migration_expected_shortfall,
        1e-14,
        1e-12,
        "flat NS + posted VM ES additivity",
    );

    // 6. Dual<1> sensitivity wrt signed C0 = -30 matches analytical d(loss)/d(C0) = -(1 - R) = -0.6.
    let c0_d = Dual::<1>::variable(-30.0, 0);
    let mut cfg_d = BTreeMap::new();
    cfg_d.insert(
        "NS_NEG_C".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(
                probs.iter().copied().map(Dual::<1>::from_value).collect(),
            ),
            csa: Some(
                MultiStateCsaSpec::new(
                    Dual::<1>::from_value(0.0),
                    Dual::<1>::from_value(0.0),
                    Dual::<1>::from_value(0.0),
                    Dual::<1>::from_value(0.0),
                )
                .with_initial_collateral(c0_d),
            ),
        },
    );
    let rep_c0_d = euler_agg
        .try_aggregate_snapshot(
            &[MultiStateTradeValuation::from_non_default_and_recovery(
                "T1",
                "NS_NEG_C",
                vec![
                    Dual::<1>::from_value(55.0),
                    Dual::<1>::from_value(50.0),
                    Dual::<1>::from_value(45.0),
                ],
                Dual::<1>::from_value(0.4),
            )],
            &cfg_d,
        )
        .unwrap();
    assert_close(
        rep_c0_d.netting_sets["NS_NEG_C"].migration_loss_by_state[3].d[0],
        -0.6,
        1e-13,
        1e-13,
        "d(default_loss)/d(C0) == -(1 - R) at negative C0",
    );
}

#[test]
fn discrete_es_exact_boundary_clarke_subgradient_and_weight_conservation() {
    // 1. Exact boundary where 0.10 * (1.0 / (1.0 - 0.90)) = 1.0000000000000002 > 1.0:
    //    losses = [-14, 0, 25, 90], alpha = 0.90, probs = [0.05, 0.85 - p3, 0.10, p3] at p3 = 0.10.
    //    True Clarke subdifferential of ES_0.90 wrt p3 at p3 = 0.10 is [0, (90 - 25) / 0.10] = [0, 650].
    let agg_90 = MultiStateNpvAggregator::<Dual<1>>::try_new(4, 0.90, None, None).unwrap();
    let p3 = Dual::<1>::variable(0.10, 0);
    let probs_90 = vec![
        Dual::<1>::from_value(0.05),
        Dual::<1>::from_value(0.85) - p3,
        Dual::<1>::from_value(0.10),
        p3,
    ];
    let trade_90 = MultiStateTradeValuation::from_full_states(
        "T1",
        "NS",
        vec![
            Dual::<1>::from_value(114.0),
            Dual::<1>::from_value(100.0),
            Dual::<1>::from_value(75.0),
            Dual::<1>::from_value(10.0),
        ],
    );
    let mut cfg_90 = BTreeMap::new();
    cfg_90.insert(
        "NS".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs_90),
            csa: None,
        },
    );
    let rep_90 = agg_90.try_aggregate_snapshot(&[trade_90], &cfg_90).unwrap();
    let ns_90 = &rep_90.netting_sets["NS"];
    let w_sum_90 = ns_90
        .es_state_weights
        .iter()
        .fold(Dual::<1>::zero(), |a, &b| a + b);
    assert_close(
        w_sum_90.val(),
        1.0,
        1e-14,
        1e-14,
        "alpha=0.90 sum(w_ES) == 1",
    );
    assert_close(
        w_sum_90.d[0],
        0.0,
        1e-14,
        1e-14,
        "alpha=0.90 d(sum(w_ES))/dp3 == 0",
    );
    assert_close(
        ns_90.migration_expected_shortfall.val(),
        90.0,
        1e-14,
        1e-12,
        "alpha=0.90 ES == 90",
    );
    assert!(
        (0.0..=650.0).contains(&ns_90.migration_expected_shortfall.d[0]),
        "d(ES)/dp3={} must lie inside Clarke subdifferential [0, 650]",
        ns_90.migration_expected_shortfall.d[0]
    );
    assert_close(
        ns_90.migration_expected_shortfall.d[0],
        0.0,
        1e-14,
        1e-14,
        "alpha=0.90 right-sided Clarke subgradient == 0",
    );

    // 2. Exact dyadic boundary where rem_raw.val() == 0.0 (alpha = 0.75, p3 = 0.25).
    let agg_75 = MultiStateNpvAggregator::<Dual<1>>::try_new(4, 0.75, None, None).unwrap();
    let p3_75 = Dual::<1>::variable(0.25, 0);
    let probs_75 = vec![
        Dual::<1>::from_value(0.05),
        Dual::<1>::from_value(0.85) - p3_75,
        Dual::<1>::from_value(0.10),
        p3_75,
    ];
    let mut cfg_75 = BTreeMap::new();
    cfg_75.insert(
        "NS".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs_75),
            csa: None,
        },
    );
    let rep_75 = agg_75
        .try_aggregate_snapshot(
            &[MultiStateTradeValuation::from_full_states(
                "T1",
                "NS",
                vec![
                    Dual::<1>::from_value(114.0),
                    Dual::<1>::from_value(100.0),
                    Dual::<1>::from_value(75.0),
                    Dual::<1>::from_value(10.0),
                ],
            )],
            &cfg_75,
        )
        .unwrap();
    let ns_75 = &rep_75.netting_sets["NS"];
    let w_sum_75 = ns_75
        .es_state_weights
        .iter()
        .fold(Dual::<1>::zero(), |a, &b| a + b);
    assert_close(
        w_sum_75.val(),
        1.0,
        1e-14,
        1e-14,
        "alpha=0.75 sum(w_ES) == 1",
    );
    assert_close(
        w_sum_75.d[0],
        0.0,
        1e-14,
        1e-14,
        "alpha=0.75 d(sum(w_ES))/dp3 == 0",
    );
    assert_close(
        ns_75.migration_expected_shortfall.d[0],
        0.0,
        1e-14,
        1e-14,
        "alpha=0.75 right-sided Clarke subgradient == 0",
    );

    // 3. Multi-state strict tail at exact boundary (alpha = 0.75, losses = [-10, 0, 20, 50, 90],
    //    probs = [0.05, 0.70 - p4, 0.10, 0.15, p4] at p4 = 0.10 -> p3 + p4 = 0.25 = 1 - alpha).
    //    Clarke subdifferential wrt p4 is [160, 280]; exact right derivative is +160.0.
    let agg_5 = MultiStateNpvAggregator::<Dual<1>>::try_new(5, 0.75, None, None).unwrap();
    let p4 = Dual::<1>::variable(0.10, 0);
    let probs_5 = vec![
        Dual::<1>::from_value(0.05),
        Dual::<1>::from_value(0.70) - p4,
        Dual::<1>::from_value(0.10),
        Dual::<1>::from_value(0.15),
        p4,
    ];
    let mut cfg_5 = BTreeMap::new();
    cfg_5.insert(
        "NS".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(probs_5),
            csa: None,
        },
    );
    let rep_5 = agg_5
        .try_aggregate_snapshot(
            &[MultiStateTradeValuation::from_full_states(
                "T1",
                "NS",
                vec![
                    Dual::<1>::from_value(110.0),
                    Dual::<1>::from_value(100.0),
                    Dual::<1>::from_value(80.0),
                    Dual::<1>::from_value(50.0),
                    Dual::<1>::from_value(10.0),
                ],
            )],
            &cfg_5,
        )
        .unwrap();
    let ns_5 = &rep_5.netting_sets["NS"];
    let w_sum_5 = ns_5
        .es_state_weights
        .iter()
        .fold(Dual::<1>::zero(), |a, &b| a + b);
    assert_close(w_sum_5.val(), 1.0, 1e-14, 1e-14, "5-state sum(w_ES) == 1");
    assert_close(
        w_sum_5.d[0],
        0.0,
        1e-14,
        1e-14,
        "5-state d(sum(w_ES))/dp4 == 0",
    );
    assert_close(
        ns_5.migration_expected_shortfall.val(),
        66.0,
        1e-14,
        1e-12,
        "5-state boundary ES == 66",
    );
    assert_close(
        ns_5.migration_expected_shortfall.d[0],
        160.0,
        1e-13,
        1e-12,
        "5-state boundary right-sided Clarke subgradient == 160",
    );

    // 4. Reverse-mode ArenaTape verification at the alpha = 0.90 boundary.
    let guard = TapeScope::guard();
    let tv_p3 = TapeScope::with_active(|t| t.input(0.10));
    let tv_agg = MultiStateNpvAggregator::<TapeVar<f64>>::try_new(4, 0.90, None, None).unwrap();
    let mut tv_cfg = BTreeMap::new();
    tv_cfg.insert(
        "NS".to_string(),
        MultiStateNettingSetConfig {
            initial_state: 1,
            transition: MultiStateTransitionInput::ProbabilityVector(vec![
                TapeVar::from_f64(0.05),
                TapeVar::from_f64(0.85) - tv_p3,
                TapeVar::from_f64(0.10),
                tv_p3,
            ]),
            csa: None,
        },
    );
    let tv_rep = tv_agg
        .try_aggregate_snapshot(
            &[MultiStateTradeValuation::from_full_states(
                "T1",
                "NS",
                vec![
                    TapeVar::from_f64(114.0),
                    TapeVar::from_f64(100.0),
                    TapeVar::from_f64(75.0),
                    TapeVar::from_f64(10.0),
                ],
            )],
            &tv_cfg,
        )
        .unwrap();
    let grad = TapeScope::gradient_from(tv_rep.netting_sets["NS"].migration_expected_shortfall);
    assert_close(
        grad.gradient(tv_p3),
        0.0,
        1e-14,
        1e-14,
        "ArenaTape alpha=0.90 boundary Clarke subgradient == 0",
    );
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn extreme_confidence_keeps_rare_loss_and_cube_labels() {
    let tail = f64::EPSILON / 2.0;
    let agg = MultiStateNpvAggregator::try_new(2, 1.0 - tail, None, None).unwrap();
    let trade = MultiStateTradeValuation::from_full_states("T", "NS", vec![90.0, 0.0]);
    let cfg = MultiStateNettingSetConfig {
        initial_state: 0,
        transition: MultiStateTransitionInput::ProbabilityVector(vec![
            1.0 - 8.0 * tail,
            8.0 * tail,
        ]),
        csa: None,
    };
    let cube = MultiStatePortfolioCube::try_new(
        vec![1.0],
        2,
        Some(vec!["AA".into(), "Default".into()]),
        vec![vec![trade]],
    )
    .unwrap();
    let report = agg
        .try_aggregate_cube(&cube, &[BTreeMap::from([("NS".into(), cfg)])])
        .unwrap();
    assert_eq!(report.sum_var_profile, [90.0]);
    assert_eq!(report.sum_expected_shortfall_profile, [90.0]);
    assert_eq!(report.horizons[0].state_labels, report.state_labels);
}

#[test]
fn zero_mass_between_var_and_strict_tail_preserves_es_tangent_sum() {
    let agg = MultiStateNpvAggregator::try_new(3, 0.75, None, None).unwrap();
    let p = Dual::<1>::variable(0.0, 0);
    let cfg = MultiStateNettingSetConfig {
        initial_state: 0,
        transition: MultiStateTransitionInput::ProbabilityVector(vec![
            Dual::from_value(0.75) - p,
            p,
            Dual::from_value(0.25),
        ]),
        csa: None,
    };
    let trade = MultiStateTradeValuation::from_full_states(
        "T",
        "NS",
        vec![
            Dual::from_value(100.0),
            Dual::from_value(80.0),
            Dual::zero(),
        ],
    );
    let report = agg
        .try_aggregate_snapshot(&[trade], &BTreeMap::from([("NS".into(), cfg)]))
        .unwrap();
    let ns = &report.netting_sets["NS"];
    assert_eq!(ns.migration_expected_shortfall.val(), 100.0);
    assert_eq!(ns.migration_expected_shortfall.d[0], 0.0);
    assert_eq!(ns.es_state_weights.iter().map(|w| w.d[0]).sum::<f64>(), 0.0);
}

#[test]
fn smrc_rejects_nonfinite_converted_npv_and_ambiguous_fx_quotes() {
    let calc = SmrcCapitalCalculator::try_new(SmrcCapitalConfig::default()).unwrap();
    let trade = SmrcTradeInput::new("T", "NS", SmrcTradeKind::IrSwap, "SOFR", 100.0, "USD", 1.0)
        .with_npv(f64::MAX, "EUR");
    assert!(
        calc.try_evaluate(&[trade], &BTreeMap::from([("EUR".into(), 2.0)]))
            .is_err()
    );
    let fx = BTreeMap::from([("eur".into(), 1.1), (" EUR ".into(), 1.2)]);
    assert!(calc.try_evaluate(&[], &fx).is_err());
}

#[test]
fn default_is_absorbing_for_direct_rows_and_totals_must_be_finite() {
    let agg = MultiStateNpvAggregator::try_new(2, 0.95, None, None).unwrap();
    let row = |p| MultiStateNettingSetConfig {
        initial_state: 1,
        transition: MultiStateTransitionInput::ProbabilityVector(vec![p, 1.0 - p]),
        csa: None,
    };
    let trades = ["A", "B"]
        .map(|ns| MultiStateTradeValuation::from_full_states(ns, ns, vec![f64::MAX, f64::MAX]));
    let single =
        |p| agg.try_aggregate_snapshot(&trades[..1], &BTreeMap::from([("A".into(), row(p))]));
    assert!(single(0.1).is_err());
    assert_eq!(
        single(0.0).unwrap().total_expected_migration_adjustment,
        0.0
    );
    let cfg = BTreeMap::from([("A".into(), row(0.0)), ("B".into(), row(0.0))]);
    assert!(agg.try_aggregate_snapshot(&trades, &cfg).is_err());
}
