use ql_portfolio::{
    CapitalMarginBnbSpecV15, CapitalMarginDecisionV15, CapitalMarginSearchStatusV15,
    capital_margin_interval_lower_bound_v15, capital_margin_subrange_interval_v15,
    solve_capital_margin_bnb_v15, solve_capital_margin_exhaustive_v15,
};
use ql_xva::sa_ccr_capital::{
    FrtbJumpToDefaultPositionV15, RegulatoryProfileV15, SaCcrAssetClassV15, SaCcrCapitalCapsV15,
    SaCcrCapitalV15Spec, SaCcrMarginAgreementV15, SaCcrNettingSetSpecV15, SaCcrOptionKindV15,
    SaCcrTradeV15, try_evaluate_sa_ccr_capital_v15,
};

fn spec() -> SaCcrCapitalV15Spec<f64> {
    SaCcrCapitalV15Spec {
        profile: RegulatoryProfileV15::BaselIII2023,
        capital_ratio_requirement: 0.08,
        kva_hurdle_rate: 0.0,
        kva_horizon_years: 0.0,
        kva_discount_factor: 1.0,
        netting_sets: vec![SaCcrNettingSetSpecV15 {
            netting_set_id: "csa".into(),
            counterparty_id: "cp".into(),
            cva_bucket_risk_weight: 0.02,
            counterparty_rw_ccr: 0.65,
            effective_maturity_years: 1.0,
            margin: None,
            trades: vec![SaCcrTradeV15 {
                trade_id: "trade".into(),
                netting_set_id: "csa".into(),
                asset_class: SaCcrAssetClassV15::ForeignExchange,
                hedging_set: "CNY/USD".into(),
                risk_factor_id: "rf".into(),
                credit_or_equity_rating_bucket: 0,
                adjusted_notional_reporting: 1_000_000.0,
                supervisory_delta_sign: 1.0,
                option_kind: SaCcrOptionKindV15::Linear,
                option_underlying_price: 1.0,
                option_strike: 1.0,
                option_volatility_override: None,
                start_years: 0.0,
                end_years: 1.0,
                mtm_reporting: 20_000.0,
            }],
        }],
        frtb_positions: Vec::new(),
        caps: SaCcrCapitalCapsV15 {
            max_total_ead: None,
            max_total_rwa: None,
            max_leverage_exposure: None,
        },
    }
}

#[test]
fn checked_reports_reject_broken_winners_counts_and_capital_rows() {
    let decision = CapitalMarginDecisionV15 {
        objective_total: 17.,
        mixed_radix_rank: 73,
        ..Default::default()
    };
    let problem = CapitalMarginBnbSpecV15::new(vec![spec()], vec![decision], 1);
    let report = solve_capital_margin_bnb_v15(&problem).unwrap();
    report.validate().unwrap();
    let reject = |edit: fn(&mut ql_portfolio::CapitalMarginReportV15)| {
        let mut bad = report.clone();
        edit(&mut bad);
        assert!(bad.validate().is_err(), "{bad:?}");
        assert!(bad.try_per_csa_kva().is_err());
        assert!(bad.validate_against(&bad).is_err());
    };
    reject(|r| r.winning_decision = None);
    reject(|r| r.winning_decision.as_mut().unwrap().objective_total += 1.);
    reject(|r| r.cap_status.1 = false);
    reject(|r| {
        r.total_points = usize::MAX;
        r.pruned_points = usize::MAX;
    });
    reject(|r| {
        r.per_csa_lower_bounds.clear();
        r.per_csa_capital.clear();
    });
    reject(|r| r.total_ead = f64::NAN);
    reject(|r| r.kva_charge = f64::INFINITY);
    reject(|r| r.market_rwa = 1.);
    reject(|r| r.total_rc += 1.);
    reject(|r| r.netting_sets[0].net_collateral_c = f64::NAN);
    reject(|r| r.netting_sets[0].ccr_rwa *= 2.);
    reject(|r| r.netting_sets[0].multiplier = -1.);
    reject(|r| r.netting_sets[0].netting_set_id.clear());

    let mut empty = problem;
    empty.max_evaluations = 0;
    let mut no_winner = solve_capital_margin_bnb_v15(&empty).unwrap();
    no_winner.validate().unwrap();
    no_winner.winning_decision = Some(Default::default());
    assert!(no_winner.validate().is_err());
}

#[test]
fn interval_encloses_leaf_and_bnb_matches_exhaustive() {
    let capital_spec = spec();
    let interval = capital_margin_interval_lower_bound_v15(&capital_spec).unwrap();
    let decisions = (0..4)
        .map(|rank| CapitalMarginDecisionV15 {
            csa_id: "csa".into(),
            objective_total: [100.0, 1.0, 50.0, 25.0][rank],
            mixed_radix_rank: rank,
            ..CapitalMarginDecisionV15::default()
        })
        .collect::<Vec<_>>();
    let problem =
        CapitalMarginBnbSpecV15::new(vec![capital_spec.clone(); decisions.len()], decisions, 4);
    let exhaustive = solve_capital_margin_exhaustive_v15(&problem).unwrap();
    let bnb = solve_capital_margin_bnb_v15(&problem).unwrap();
    assert!(interval.contains(exhaustive.scalar_leaf_capital.unwrap()));
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert!(bnb.pruned_points > 0);
    assert!(bnb.interval_proof.contains(bnb.objective_total.unwrap()));
    bnb.validate().unwrap();
    exhaustive.validate().unwrap();
}

#[test]
fn capital_proofs_cover_exact_and_near_variation_margin_offsets() {
    for scale in [1e-80, 1., 1e80] {
        let mut specs = Vec::new();
        let mut objectives = Vec::new();
        for mtm in [-20_000_f64 * scale, 0., 20_000. * scale] {
            for collateral in [mtm, mtm.next_up(), mtm.next_down()] {
                let mut s = spec();
                let set = &mut s.netting_sets[0];
                set.trades[0].mtm_reporting = mtm;
                set.trades[0].adjusted_notional_reporting *= scale;
                set.margin = Some(SaCcrMarginAgreementV15 {
                    margined: true,
                    collateral_held_reporting: collateral,
                    threshold_reporting: 0.,
                    mta_reporting: 0.,
                    nica_reporting: 0.,
                    mpor_business_days: 10,
                });
                let checked = try_evaluate_sa_ccr_capital_v15(&s).unwrap();
                let charge = checked.required_capital;
                assert!(
                    capital_margin_interval_lower_bound_v15(&s)
                        .unwrap()
                        .contains(charge)
                );
                objectives.push(charge);
                specs.push(s);
            }
        }
        let decisions = vec![CapitalMarginDecisionV15::default(); specs.len()];
        let enclosure = capital_margin_subrange_interval_v15(&specs, &decisions);
        assert!(objectives.iter().all(|v| enclosure.contains(*v)));
        let (rank, charge) = objectives
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let grid = CapitalMarginBnbSpecV15::new(specs, decisions, usize::MAX);
        for solve in [
            solve_capital_margin_exhaustive_v15,
            solve_capital_margin_bnb_v15,
        ] {
            let report = solve(&grid).unwrap();
            report.validate().unwrap();
            assert_eq!(report.winning_rank, Some(rank));
            assert_eq!(report.objective_total, Some(*charge));
        }
    }

    let mut offset = spec();
    let mut opposite = offset.netting_sets[0].trades[0].clone();
    opposite.trade_id = "offset".into();
    opposite.mtm_reporting *= -1.;
    offset.netting_sets[0].trades.push(opposite);
    let grid = CapitalMarginBnbSpecV15::new(vec![offset], vec![Default::default()], 1);
    solve_capital_margin_bnb_v15(&grid)
        .unwrap()
        .validate()
        .unwrap();
}

#[test]
fn pruning_cannot_hide_a_nonfinite_capital_leaf() {
    let mut overflow = spec();
    overflow.netting_sets[0].trades[0].mtm_reporting = 1e308;
    overflow.netting_sets[0].counterparty_rw_ccr = 2.;
    let mut decisions = vec![CapitalMarginDecisionV15::default(); 2];
    decisions[1].objective_total = 1e6;
    let mut kva_overflow = spec();
    kva_overflow.kva_hurdle_rate = f64::MAX / 2.;
    kva_overflow.kva_horizon_years = 1.;
    let mut mtm_overflow = spec();
    let trades = &mut mtm_overflow.netting_sets[0].trades;
    trades[0].mtm_reporting = -f64::MAX;
    let mut other = trades[0].clone();
    other.trade_id = "second".into();
    trades.push(other);
    for bad in [overflow, kva_overflow, mtm_overflow] {
        let grid = CapitalMarginBnbSpecV15::new(vec![spec(), bad], decisions.clone(), 2);
        assert_eq!(
            solve_capital_margin_bnb_v15(&grid).unwrap_err(),
            solve_capital_margin_exhaustive_v15(&grid).unwrap_err()
        );
    }

    // Even an infeasible cap does not make an overflowing objective valid.
    let mut excessive = spec();
    excessive.capital_ratio_requirement = 1e303;
    excessive.caps.max_total_ead = Some(1.);
    let decision = CapitalMarginDecisionV15 {
        objective_total: 1.5e308,
        ..Default::default()
    };
    let grid = CapitalMarginBnbSpecV15::new(vec![excessive], vec![decision; 2], 2);
    assert_eq!(
        solve_capital_margin_bnb_v15(&grid).unwrap_err(),
        solve_capital_margin_exhaustive_v15(&grid).unwrap_err()
    );
}

#[test]
fn wide_bucket_norms_preserve_checked_values_and_interval_enclosures() {
    for class in [
        SaCcrAssetClassV15::InterestRate,
        SaCcrAssetClassV15::CreditSingleName,
        SaCcrAssetClassV15::EquityIndex,
        SaCcrAssetClassV15::Commodity,
    ] {
        let mut specs = vec![];
        let mut expected = vec![];
        for size in [1e-200, 1e-100, 1., 1e100, 1e155] {
            let mut s = spec();
            let trades = &mut s.netting_sets[0].trades;
            let t = &mut trades[0];
            t.asset_class = class;
            t.adjusted_notional_reporting = size;
            t.mtm_reporting = 0.;
            t.end_years = 2.;
            let mut norm = size;
            if class == SaCcrAssetClassV15::InterestRate {
                let mut hedge = t.clone();
                hedge.trade_id = "long-bucket".into();
                hedge.end_years = 7.;
                hedge.supervisory_delta_sign = -1.;
                trades.push(hedge);
                // Adjacent offsetting buckets have variance 2 - 2*0.7.
                norm *= 0.6_f64.sqrt();
            }
            let checked = try_evaluate_sa_ccr_capital_v15(&s).unwrap();
            let target = norm * s.profile.supervisory_factor(class, 0);
            assert!((checked.total_pfe / target - 1.).abs() < 2e-14);
            assert!(checked.ba_cva_capital > 0.);
            let one = CapitalMarginBnbSpecV15::new(vec![s.clone()], vec![Default::default()], 1);
            let report = solve_capital_margin_bnb_v15(&one).unwrap();
            report.validate().unwrap();
            assert_checked_financial_bits(&report, &checked);
            expected.push(checked.required_capital);
            specs.push(s);
        }
        let decisions = vec![CapitalMarginDecisionV15::default(); specs.len()];
        let bounds = capital_margin_subrange_interval_v15(&specs, &decisions);
        assert!(expected.iter().all(|&value| bounds.contains(value)));
        let grid = CapitalMarginBnbSpecV15::new(specs, decisions, usize::MAX);
        let report = solve_capital_margin_bnb_v15(&grid).unwrap();
        assert!(report.financial_bits_equal(&solve_capital_margin_exhaustive_v15(&grid).unwrap()));
        assert_eq!(report.winning_rank, Some(0));
    }
}

#[test]
fn uncertified_winner_cannot_be_reported_as_a_grid_proof() {
    let decision = CapitalMarginDecisionV15 {
        objective_total: f64::MAX,
        ..Default::default()
    };
    let grid = CapitalMarginBnbSpecV15::new(vec![spec()], vec![decision], 1);
    for solve in [
        solve_capital_margin_bnb_v15,
        solve_capital_margin_exhaustive_v15,
    ] {
        assert!(matches!(
            solve(&grid),
            Err(ql_portfolio::CapitalMarginErrorV15::Capital(_))
        ));
    }
}

#[test]
fn basel_caps_whole_set_ead_and_retains_the_binding_components() {
    let mut specs = vec![];
    let mut charges = vec![];
    for (end, threshold, nica) in [
        (1., 100_000., 0.),
        (1., 100_000., -5_000.),
        (1., 100_000., 5_000.),
        (0.04, 0., 0.),
        (1., 0., 0.),
        (1., 38_000_f64.next_down(), 0.),
        (1., 38_000., 0.),
        (1., 38_000_f64.next_up(), 0.),
    ] {
        let mut s = spec();
        let set = &mut s.netting_sets[0];
        set.trades[0].mtm_reporting = 10_000.;
        set.trades[0].start_years = end * 0.96;
        set.trades[0].end_years = end;
        set.margin = Some(SaCcrMarginAgreementV15 {
            margined: true,
            collateral_held_reporting: 1_000.,
            threshold_reporting: threshold,
            mta_reporting: 0.,
            nica_reporting: nica,
            mpor_business_days: 10,
        });
        // Both candidate net MTMs are positive, so PFE equals the FX add-on.
        // The end-paid forward has remaining maturity M = end, independent of start.
        let rc = (threshold - nica).max(9000.);
        let margined = 1.4 * (rc + 1_000_000. * (1.5 * 0.04_f64.sqrt()) * 0.04);
        let unmargined = 1.4 * ((10_000. - nica) + 1_000_000. * end.sqrt() * 0.04);
        let capped = unmargined < margined;
        let checked = try_evaluate_sa_ccr_capital_v15(&s).unwrap();
        let grid = CapitalMarginBnbSpecV15::new(vec![s.clone()], vec![Default::default()], 1);
        let actual = solve_capital_margin_bnb_v15(&grid).unwrap();
        let r = &actual.netting_sets[0];
        assert_eq!(r.ead, margined.min(unmargined));
        assert_eq!(r.net_collateral_c, if capped { nica } else { 1_000. });
        assert_eq!(r.replacement_cost, if capped { 10_000. - nica } else { rc });
        assert_eq!(r.non_differentiable, margined == unmargined);
        assert_checked_financial_bits(&actual, &checked);
        actual.validate().unwrap();
        charges.push(checked.required_capital);
        specs.push(s);
    }
    let decisions = vec![CapitalMarginDecisionV15::default(); specs.len()];
    let enclosure = capital_margin_subrange_interval_v15(&specs, &decisions);
    assert!(charges.iter().all(|v| enclosure.contains(*v)));
    let grid = CapitalMarginBnbSpecV15::new(specs, decisions, usize::MAX);
    let expected = solve_capital_margin_exhaustive_v15(&grid).unwrap();
    let actual = solve_capital_margin_bnb_v15(&grid).unwrap();
    assert!(actual.financial_bits_equal(&expected));
    assert_eq!(actual.winning_rank, Some(3));
}

#[test]
fn multi_spec_subrange_box_is_finite_and_prunes_without_shortcuts() {
    let capital_spec = spec();
    let decisions = (0..32)
        .map(|rank| CapitalMarginDecisionV15 {
            csa_id: "csa".into(),
            compression_lots: vec![(rank % 4) as u32],
            novation_lots: vec![((rank / 4) % 3) as u32],
            objective_total: (rank as f64 - 17.0).powi(2) * 10_000.0,
            mixed_radix_rank: rank,
            ..CapitalMarginDecisionV15::default()
        })
        .collect::<Vec<_>>();
    let specs = (0..decisions.len())
        .map(|rank| {
            let mut capital_spec = capital_spec.clone();
            capital_spec.netting_sets[0].trades[0].mtm_reporting += rank as f64 * 1_000.0;
            capital_spec.netting_sets[0].trades[0].adjusted_notional_reporting +=
                rank as f64 * 10_000.0;
            capital_spec
        })
        .collect::<Vec<_>>();
    let interval = capital_margin_subrange_interval_v15(&specs, &decisions);
    let (lo, hi) = match interval {
        ql_portfolio::CapitalCertifiedIntervalV15::Finite { lo, hi } => (lo, hi),
        ql_portfolio::CapitalCertifiedIntervalV15::Uncertified => {
            panic!("32-spec subrange must be certified")
        }
    };
    assert!(lo > 0.0);
    assert!(hi - lo < 1.0e8);
    let exhaustive = solve_capital_margin_exhaustive_v15(&CapitalMarginBnbSpecV15::new(
        specs.clone(),
        decisions.clone(),
        decisions.len(),
    ))
    .unwrap();
    for (capital_spec, decision) in specs.iter().zip(&decisions) {
        let capital = try_evaluate_sa_ccr_capital_v15(capital_spec)
            .unwrap()
            .required_capital;
        assert!(interval.contains(capital + decision.objective_total));
    }
    let problem = CapitalMarginBnbSpecV15::new(specs, decisions, 32);
    let bnb = solve_capital_margin_bnb_v15(&problem).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert!(bnb.pruned_points > 0);
    assert_eq!(bnb.uncertified_nodes, 0);
}

#[test]
fn cap_infeasibility_rejects_leaves_and_ties_use_frozen_lexicographic_order() {
    let mut capped = spec();
    capped.caps.max_total_ead = Some(1.0);
    capped.caps.max_total_rwa = Some(1.0);
    capped.caps.max_leverage_exposure = Some(1.0);
    let decisions = (0..4)
        .map(|rank| CapitalMarginDecisionV15 {
            csa_id: "csa".into(),
            objective_total: 0.0,
            mixed_radix_rank: rank,
            ..CapitalMarginDecisionV15::default()
        })
        .collect::<Vec<_>>();
    let capped_problem = CapitalMarginBnbSpecV15::new(
        vec![capped; decisions.len()],
        decisions.clone(),
        decisions.len(),
    );
    let exhaustive = solve_capital_margin_exhaustive_v15(&capped_problem).unwrap();
    let bnb = solve_capital_margin_bnb_v15(&capped_problem).unwrap();
    assert_eq!(
        exhaustive.status,
        CapitalMarginSearchStatusV15::InfeasibleGrid
    );
    assert_eq!(bnb.status, CapitalMarginSearchStatusV15::InfeasibleGrid);
    assert!(exhaustive.winning_rank.is_none());
    assert!(bnb.winning_rank.is_none());
    assert_eq!(exhaustive.priced_leaves, decisions.len());

    let tie_decisions = vec![
        CapitalMarginDecisionV15 {
            novation_lots: vec![1],
            compression_lots: vec![0],
            mixed_radix_rank: 0,
            ..CapitalMarginDecisionV15::default()
        },
        CapitalMarginDecisionV15 {
            novation_lots: vec![0],
            compression_lots: vec![2],
            mixed_radix_rank: 1,
            ..CapitalMarginDecisionV15::default()
        },
        CapitalMarginDecisionV15 {
            novation_lots: vec![0],
            compression_lots: vec![1],
            mixed_radix_rank: 10,
            ..CapitalMarginDecisionV15::default()
        },
        CapitalMarginDecisionV15 {
            novation_lots: vec![0],
            compression_lots: vec![1],
            mixed_radix_rank: 5,
            ..CapitalMarginDecisionV15::default()
        },
    ];
    let tie_problem =
        CapitalMarginBnbSpecV15::new(vec![spec(); tie_decisions.len()], tie_decisions, 4);
    let exhaustive = solve_capital_margin_exhaustive_v15(&tie_problem).unwrap();
    let bnb = solve_capital_margin_bnb_v15(&tie_problem).unwrap();
    assert_eq!(exhaustive.winning_rank, Some(3));
    assert_eq!(bnb.winning_rank, Some(3));
}

#[test]
fn frtb_box_and_winner_proof_enclose_capital() {
    let mut capital_spec = spec();
    capital_spec
        .frtb_positions
        .push(FrtbJumpToDefaultPositionV15 {
            position_id: "jtd".into(),
            obligor_id: "obligor".into(),
            bucket_risk_weight: 0.35,
            lgd: 0.6,
            notional_or_face: 2_000_000.0,
            market_value: 50_000.0,
            is_long_credit_exposure: true,
            rrao_notional: 100_000.0,
            rrao_exotic_weight: 0.001,
        });
    let decisions = vec![CapitalMarginDecisionV15::default()];
    let problem = CapitalMarginBnbSpecV15::new(vec![capital_spec], decisions, 1);
    let exhaustive = solve_capital_margin_exhaustive_v15(&problem).unwrap();
    let bnb = solve_capital_margin_bnb_v15(&problem).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert!(bnb.interval_proof.contains(bnb.objective_total.unwrap()));
    assert!(
        bnb.per_csa_lower_bounds
            .iter()
            .zip(&bnb.per_csa_capital)
            .all(|(bound, value)| bound.contains(*value))
    );
}

fn rank_varying_complex_spec(rank: usize) -> SaCcrCapitalV15Spec<f64> {
    let mut capital_spec = spec();
    let rank_value = rank as f64;
    let base_trade = &mut capital_spec.netting_sets[0].trades[0];
    base_trade.option_kind = SaCcrOptionKindV15::BoughtCall;
    base_trade.option_underlying_price = 1.05 + 0.005 * rank_value;
    base_trade.option_strike = 0.95 + 0.003 * rank_value;
    base_trade.option_volatility_override = Some(0.18 + 0.002 * rank_value);
    base_trade.end_years = 0.75 + 0.08 * rank_value;
    base_trade.adjusted_notional_reporting += 25_000.0 * rank_value;
    base_trade.mtm_reporting += 1_500.0 * rank_value;

    let trades = &mut capital_spec.netting_sets[0].trades;
    for (trade_id, end_years, risk_factor_id) in [
        ("ir-short", 0.5, "ir-short-rf"),
        ("ir-medium", 3.0, "ir-medium-rf"),
        ("ir-long", 7.0, "ir-long-rf"),
    ] {
        trades.push(SaCcrTradeV15 {
            trade_id: trade_id.into(),
            netting_set_id: "csa".into(),
            asset_class: SaCcrAssetClassV15::InterestRate,
            hedging_set: "USD-IR".into(),
            risk_factor_id: risk_factor_id.into(),
            credit_or_equity_rating_bucket: 0,
            adjusted_notional_reporting: 700_000.0 + 10_000.0 * rank_value,
            supervisory_delta_sign: if rank % 2 == 0 { 1.0 } else { -1.0 },
            option_kind: SaCcrOptionKindV15::Linear,
            option_underlying_price: 1.0,
            option_strike: 1.0,
            option_volatility_override: None,
            start_years: 0.0,
            end_years,
            mtm_reporting: 5_000.0 - 300.0 * rank_value,
        });
    }
    for (trade_id, risk_factor_id, asset_class, hedging_set) in [
        (
            "credit-a",
            "credit-a-rf",
            SaCcrAssetClassV15::CreditSingleName,
            "CREDIT-HS",
        ),
        (
            "credit-b",
            "credit-b-rf",
            SaCcrAssetClassV15::CreditSingleName,
            "CREDIT-HS",
        ),
        (
            "equity-a",
            "equity-a-rf",
            SaCcrAssetClassV15::EquityIndex,
            "EQUITY-HS",
        ),
        (
            "equity-b",
            "equity-b-rf",
            SaCcrAssetClassV15::EquityIndex,
            "EQUITY-HS",
        ),
    ] {
        trades.push(SaCcrTradeV15 {
            trade_id: trade_id.into(),
            netting_set_id: "csa".into(),
            asset_class,
            hedging_set: hedging_set.into(),
            risk_factor_id: risk_factor_id.into(),
            credit_or_equity_rating_bucket: 0,
            adjusted_notional_reporting: 400_000.0 + 8_000.0 * rank_value,
            supervisory_delta_sign: if trade_id.ends_with('b') { -1.0 } else { 1.0 },
            option_kind: SaCcrOptionKindV15::Linear,
            option_underlying_price: 1.0,
            option_strike: 1.0,
            option_volatility_override: None,
            start_years: 0.0,
            end_years: 2.0 + 0.02 * rank_value,
            mtm_reporting: -2_000.0 + 250.0 * rank_value,
        });
    }
    capital_spec.frtb_positions = vec![
        FrtbJumpToDefaultPositionV15 {
            position_id: "jtd-long".into(),
            obligor_id: "shared-obligor".into(),
            bucket_risk_weight: 0.35,
            lgd: 0.6,
            notional_or_face: 1_500_000.0 + 15_000.0 * rank_value,
            market_value: 50_000.0 + 500.0 * rank_value,
            is_long_credit_exposure: true,
            rrao_notional: 100_000.0 + 1_000.0 * rank_value,
            rrao_exotic_weight: 0.001,
        },
        FrtbJumpToDefaultPositionV15 {
            position_id: "jtd-short".into(),
            obligor_id: "shared-obligor".into(),
            bucket_risk_weight: 0.4,
            lgd: 0.55,
            notional_or_face: 900_000.0 + 10_000.0 * rank_value,
            market_value: 20_000.0 + 250.0 * rank_value,
            is_long_credit_exposure: false,
            rrao_notional: 60_000.0 + 500.0 * rank_value,
            rrao_exotic_weight: 0.001,
        },
    ];
    capital_spec
}

#[test]
fn compiled_grid_handles_rank_varying_option_buckets_entities_and_frtb() {
    let decisions = (0..16)
        .map(|rank| CapitalMarginDecisionV15 {
            csa_id: "csa".into(),
            objective_total: (rank as f64 - 7.0).powi(2) * 25_000.0,
            mixed_radix_rank: rank,
            ..CapitalMarginDecisionV15::default()
        })
        .collect::<Vec<_>>();
    let specs = (0..decisions.len())
        .map(rank_varying_complex_spec)
        .collect::<Vec<_>>();
    let problem = CapitalMarginBnbSpecV15::new(specs.clone(), decisions.clone(), decisions.len());
    let exhaustive = solve_capital_margin_exhaustive_v15(&problem).unwrap();
    let bnb = solve_capital_margin_bnb_v15(&problem).unwrap();
    assert!(bnb.financial_bits_equal(&exhaustive));
    assert!(bnb.pruned_points > 0);
    for (start, end) in [(0, 16), (0, 8), (4, 12), (8, 16)] {
        let interval =
            capital_margin_subrange_interval_v15(&specs[start..end], &decisions[start..end]);
        assert!(interval.is_certified());
        for (capital_spec, decision) in specs[start..end].iter().zip(&decisions[start..end]) {
            let capital = try_evaluate_sa_ccr_capital_v15(capital_spec)
                .unwrap()
                .required_capital;
            assert!(interval.contains(capital + decision.objective_total));
        }
    }
}

#[test]
fn interval_exp_certifies_only_exact_zero_and_fails_open_elsewhere() {
    use ql_portfolio::CapitalCertifiedIntervalV15 as Iv;
    let tiny = f64::from_bits(1);
    assert_eq!(Iv::point(0.0).exp(), Iv::point(1.0));
    assert_eq!(Iv::point(-0.0).exp(), Iv::point(1.0));
    for x in [-f64::MAX, -1000.0, -746.0, -745.0, -744.0, -709.0] {
        assert!(Iv::point(x).exp().is_uncertified());
    }
    for x in [-708.0_f64, -1.0, -tiny, tiny, 0.5, 1.0, 700.0, 709.0] {
        assert!(Iv::point(x).exp().is_uncertified());
    }
    for interval in [
        Iv::raw(-746.0, 0.0),
        Iv::point(f64::MAX.ln()),
        Iv::point(710.0),
        Iv::point(f64::MAX),
        Iv::Uncertified,
        Iv::Finite {
            lo: f64::NEG_INFINITY,
            hi: 0.0,
        },
        Iv::Finite {
            lo: 0.0,
            hi: f64::INFINITY,
        },
        Iv::Finite {
            lo: f64::NAN,
            hi: 1.0,
        },
        Iv::Finite {
            lo: 0.0,
            hi: f64::NAN,
        },
        Iv::Finite { lo: 1.0, hi: -1.0 },
    ] {
        assert!(interval.exp().is_uncertified());
    }
}

#[test]
fn interval_products_and_quotients_round_all_endpoints_including_signed_underflow() {
    use ql_portfolio::CapitalCertifiedIntervalV15 as Iv;
    let tiny = f64::from_bits(1);
    for (x, y) in [(tiny, 0.5), (-tiny, -0.5)] {
        assert_eq!(Iv::point(x) * Iv::point(y), Iv::raw(0.0, tiny));
        assert_eq!(Iv::point(x) / Iv::point(1.0 / y), Iv::raw(0.0, tiny));
    }
    for (x, y) in [(-tiny, 0.5), (tiny, -0.5)] {
        assert_eq!(Iv::point(x) * Iv::point(y), Iv::raw(-tiny, 0.0));
        assert_eq!(Iv::point(x) / Iv::point(1.0 / y), Iv::raw(-tiny, 0.0));
    }
    for zero in [0.0, -0.0] {
        assert_eq!(Iv::point(zero) * Iv::raw(-1.0, 1.0), Iv::point(0.0));
        assert_eq!(Iv::point(zero) / Iv::raw(1.0, 2.0), Iv::point(0.0));
    }
    assert_eq!(
        Iv::raw(-3.0, 2.0) * Iv::raw(-4.0, 5.0),
        Iv::raw((-15.0_f64).next_down(), 12.0_f64.next_up())
    );
    assert_eq!(
        Iv::raw(-3.0, 2.0) / Iv::raw(0.25, 2.0),
        Iv::raw((-12.0_f64).next_down(), 8.0_f64.next_up())
    );
    for divisor in [Iv::raw(-1.0, 1.0), Iv::point(0.0), Iv::raw(-1.0, -0.0)] {
        assert!((Iv::point(1.0) / divisor).is_uncertified());
    }
    for x in [f64::MAX, -f64::MAX] {
        assert!((Iv::point(x) * Iv::point(2.0)).is_uncertified());
        assert!((Iv::point(x) / Iv::point(0.5)).is_uncertified());
    }
    let invalid = Iv::Finite {
        lo: f64::NAN,
        hi: 1.0,
    };
    assert!((invalid * Iv::point(0.0)).is_uncertified());
    assert!((invalid / Iv::point(1.0)).is_uncertified());
    let profile = RegulatoryProfileV15::BaselIII2023;
    for (mtm, expected) in [(-tiny, profile.pfe_floor()), (0.0, 1.0), (tiny, 1.0)] {
        assert_eq!(
            ql_portfolio::pfe_multiplier_interval_v15(
                profile,
                Iv::point(mtm),
                Iv::point(0.0),
                Iv::point(0.0)
            ),
            Iv::point(expected)
        );
    }
}

fn assert_checked_financial_bits(
    actual: &ql_portfolio::CapitalMarginReportV15,
    checked: &ql_xva::sa_ccr_capital::SaCcrCapitalV15Report<f64>,
) {
    assert_eq!(actual.profile, checked.profile);
    assert_eq!(
        actual.cap_status,
        (
            checked.cap_status.ead_ok,
            checked.cap_status.rwa_ok,
            checked.cap_status.leverage_ok
        )
    );
    let left = [
        actual.total_rc,
        actual.total_pfe,
        actual.total_ead,
        actual.ccr_rwa,
        actual.ba_cva_capital,
        actual.cva_rwa,
        actual.frtb_drc_capital,
        actual.frtb_rrao_capital,
        actual.market_rwa,
        actual.required_capital,
        actual.kva_charge,
        actual.leverage_exposure,
    ];
    let right = [
        checked.total_rc,
        checked.total_pfe,
        checked.total_ead,
        checked.ccr_rwa,
        checked.ba_cva_capital,
        checked.cva_rwa,
        checked.frtb_drc_capital,
        checked.frtb_rrao_capital,
        checked.market_rwa,
        checked.required_capital,
        checked.kva_charge,
        checked.leverage_exposure,
    ];
    assert_eq!(left.map(f64::to_bits), right.map(f64::to_bits));
    assert_eq!(actual.netting_sets.len(), checked.netting_sets.len());
    for (a, b) in actual.netting_sets.iter().zip(&checked.netting_sets) {
        assert_eq!(a.netting_set_id, b.netting_set_id);
        assert_eq!(a.non_differentiable, b.non_differentiable);
        let values = |s: &ql_xva::sa_ccr_capital::SaCcrNettingSetReportV15<f64>| {
            [
                s.net_mtm_v,
                s.net_collateral_c,
                s.replacement_cost,
                s.addon_aggregate,
                s.multiplier,
                s.pfe,
                s.ead,
                s.ccr_rwa,
            ]
            .map(f64::to_bits)
        };
        assert_eq!(values(a), values(b));
    }
}

#[test]
fn prepared_tables_match_checked_engine_bits_and_nfra_weights() {
    use ql_portfolio::{
        prepare_capital_margin_grid_v15, solve_capital_margin_bnb_prepared_v15,
        solve_capital_margin_exhaustive_prepared_v15,
    };
    for profile in [
        RegulatoryProfileV15::BaselIII2023,
        RegulatoryProfileV15::NfraOrder4_2023,
    ] {
        for (rank, (ccr, cva)) in [
            (0.65, 0.02),
            (0.30, 0.005),
            (0.75, 0.03),
            (0.40, 0.025),
            (0.31, 0.026),
            (0.0, 0.0),
        ]
        .into_iter()
        .enumerate()
        {
            let mut capital = rank_varying_complex_spec(rank);
            capital.profile = profile;
            capital.netting_sets[0].counterparty_rw_ccr = ccr;
            capital.netting_sets[0].cva_bucket_risk_weight = cva;
            capital.kva_hurdle_rate = 0.08;
            capital.kva_horizon_years = 2.3;
            capital.kva_discount_factor = 0.97;
            capital.netting_sets[0].trades[0].option_kind = [
                SaCcrOptionKindV15::BoughtCall,
                SaCcrOptionKindV15::SoldCall,
                SaCcrOptionKindV15::BoughtPut,
                SaCcrOptionKindV15::SoldPut,
                SaCcrOptionKindV15::Linear,
                SaCcrOptionKindV15::BoughtCall,
            ][rank];
            if rank % 2 == 1 {
                capital.netting_sets[0].margin =
                    Some(ql_xva::sa_ccr_capital::SaCcrMarginAgreementV15 {
                        margined: true,
                        collateral_held_reporting: 300_000.0,
                        threshold_reporting: 20_000.0,
                        mta_reporting: 1000.0,
                        nica_reporting: 2000.0,
                        mpor_business_days: 20,
                    });
            }
            let mut second = capital.netting_sets[0].clone();
            second.netting_set_id = "second-csa".into();
            if ccr == 0.0 {
                second.counterparty_rw_ccr = -0.0;
            }
            if rank % 2 == 0 {
                second.counterparty_id = "different-cp".into();
            }
            for trade in &mut second.trades {
                trade.trade_id.push_str("-second");
                trade.netting_set_id = second.netting_set_id.clone();
                trade.asset_class = match trade.asset_class {
                    SaCcrAssetClassV15::CreditSingleName => SaCcrAssetClassV15::CreditIndex,
                    SaCcrAssetClassV15::EquityIndex => SaCcrAssetClassV15::EquitySingleName,
                    SaCcrAssetClassV15::ForeignExchange => SaCcrAssetClassV15::Commodity,
                    class => class,
                };
                trade.credit_or_equity_rating_bucket = 1;
            }
            capital.netting_sets.push(second);
            let checked = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
            let problem = CapitalMarginBnbSpecV15::new(
                vec![capital],
                vec![CapitalMarginDecisionV15::default()],
                1,
            );
            let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
            let exhaustive =
                solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
            let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
            assert!(exhaustive.financial_bits_equal(&bnb));
            assert_checked_financial_bits(&exhaustive, &checked);
            assert!(exhaustive.interval_proof.contains(checked.required_capital));
        }
    }
}

#[test]
fn shared_preparation_preserves_every_candidate_and_rejects_stale_or_invalid_inputs() {
    use ql_portfolio::{
        prepare_capital_margin_grid_v15, solve_capital_margin_bnb_prepared_v15,
        solve_capital_margin_exhaustive_prepared_v15,
    };
    let specs: Vec<_> = (0..8).map(rank_varying_complex_spec).collect();
    for winner in 0..specs.len() {
        let decisions = (0..specs.len())
            .map(|rank| CapitalMarginDecisionV15 {
                objective_total: if rank == winner { 0.0 } else { 1e9 },
                mixed_radix_rank: rank,
                ..CapitalMarginDecisionV15::default()
            })
            .collect();
        let problem = CapitalMarginBnbSpecV15::new(specs.clone(), decisions, specs.len());
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        assert_eq!(bnb.winning_rank, Some(winner));
        assert!(bnb.pruned_points > 0);
        assert!(bnb.financial_bits_equal(&exhaustive));
        assert_checked_financial_bits(
            &bnb,
            &try_evaluate_sa_ccr_capital_v15(&specs[winner]).unwrap(),
        );
        let mut changed = problem.clone();
        changed.capital_specs[winner].netting_sets[0].trades[0].mtm_reporting += 1.0;
        assert!(solve_capital_margin_bnb_prepared_v15(&changed, &prepared).is_err());
        assert!(solve_capital_margin_exhaustive_prepared_v15(&changed, &prepared).is_err());
    }
    let mut heterogeneous = specs;
    heterogeneous[1].profile = RegulatoryProfileV15::NfraOrder4_2023;
    let decisions = vec![CapitalMarginDecisionV15::default(); heterogeneous.len()];
    let problem = CapitalMarginBnbSpecV15::new(heterogeneous, decisions, 8);
    let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
    let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
    let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
    assert!(bnb.financial_bits_equal(&exhaustive));
    let mut invalid = problem;
    invalid.capital_specs[7].netting_sets[0].trades[0].adjusted_notional_reporting = -1.0;
    assert!(prepare_capital_margin_grid_v15(&invalid).is_err());
}

#[test]
fn prepared_binding_preserves_scalar_bits_and_unused_linear_strikes() {
    use ql_portfolio::{
        prepare_capital_margin_grid_v15, solve_capital_margin_exhaustive_prepared_v15,
    };
    let mut capital = spec();
    capital.capital_ratio_requirement = 0.0;
    capital.netting_sets[0].trades[0].option_strike = f64::NAN;
    let checked = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
    let mut problem =
        CapitalMarginBnbSpecV15::new(vec![capital], vec![CapitalMarginDecisionV15::default()], 1);
    let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
    let report = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
    assert_checked_financial_bits(&report, &checked);
    problem.capital_specs[0].capital_ratio_requirement = -0.0;
    assert!(solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).is_err());
}

#[test]
fn per_csa_cva_and_frtb_attribution_conserves_totals_and_handles_zero_ead() {
    let mut capital = rank_varying_complex_spec(2);
    capital.kva_hurdle_rate = 0.09;
    capital.kva_horizon_years = 2.;
    let mut second = capital.netting_sets[0].clone();
    second.netting_set_id = "second-csa".into();
    second.counterparty_id = "second-cp".into();
    second.cva_bucket_risk_weight *= 2.0;
    second.effective_maturity_years = 2.0;
    for trade in &mut second.trades {
        trade.netting_set_id = second.netting_set_id.clone();
        trade.trade_id.push_str("-second");
        trade.mtm_reporting *= 2.0;
    }
    capital.netting_sets.push(second);
    let solve = |capital| {
        solve_capital_margin_exhaustive_v15(&CapitalMarginBnbSpecV15::new(
            vec![capital],
            vec![CapitalMarginDecisionV15::default()],
            1,
        ))
        .unwrap()
    };
    let report = solve(capital.clone());
    report.validate().unwrap();
    let kva = report.try_per_csa_kva().unwrap();
    assert!(report.kva_charge > 0.);
    assert!((kva.iter().sum::<f64>() / report.kva_charge - 1.).abs() < 1e-15);
    let weights: Vec<_> = report
        .netting_sets
        .iter()
        .zip(&capital.netting_sets)
        .map(|(set, ns)| {
            set.ead
                * ns.cva_bucket_risk_weight
                * ns.effective_maturity_years
                * RegulatoryProfileV15::cva_maturity_discount_factor(ns.effective_maturity_years)
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    for (i, weight) in weights.iter().enumerate() {
        assert!(report.per_csa_cva_capital[i] > 0.0);
        assert!(report.per_csa_frtb_capital[i] > 0.0);
        let basis = report.per_csa_capital[i]
            + (report.per_csa_cva_capital[i] + report.per_csa_frtb_capital[i])
                * (12.5 * report.capital_ratio_requirement);
        assert!((kva[i] / report.kva_charge - basis / report.required_capital).abs() < 1e-15);
        assert!(
            (report.per_csa_cva_capital[i] / report.ba_cva_capital - weight / sum).abs() < 1e-15
        );
        assert!(
            (report.per_csa_frtb_capital[i] / (report.frtb_drc_capital + report.frtb_rrao_capital)
                - report.netting_sets[i].ead / report.total_ead)
                .abs()
                < 1e-15
        );
    }
    for set in &mut capital.netting_sets {
        set.cva_bucket_risk_weight = 0.0;
        for trade in &mut set.trades {
            trade.adjusted_notional_reporting = 0.0;
            trade.mtm_reporting = -1.0;
        }
    }
    let zero_ead = solve(capital.clone());
    zero_ead.validate().unwrap();
    assert_eq!(zero_ead.total_ead, 0.0);
    assert_eq!(zero_ead.per_csa_cva_capital, vec![0.0, 0.0]);
    assert_eq!(
        zero_ead.per_csa_frtb_capital[0],
        zero_ead.per_csa_frtb_capital[1]
    );
    capital.netting_sets.clear();
    let frtb_only = solve(capital);
    frtb_only.validate().unwrap();
    assert!(frtb_only.per_csa_cva_capital.is_empty());
    assert!(frtb_only.per_csa_frtb_capital.is_empty());
    assert!(frtb_only.kva_charge > 0.);
    assert!(frtb_only.try_per_csa_kva().unwrap().is_empty());
    assert!(frtb_only.market_rwa > 0.0);
}

#[test]
fn malformed_interval_variants_cannot_recover_certificates() {
    use ql_portfolio::{CapitalCertifiedIntervalV15 as I, ConvertibleCertifiedInterval as C};
    for (lo, hi) in [
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (2.0, 1.0),
        (f64::NEG_INFINITY, 0.0),
        (0.0, f64::INFINITY),
    ] {
        let x = I::Finite { lo, hi };
        assert!(!x.is_certified() && x.is_uncertified() && !x.contains(0.0));
        assert_eq!((x.lo(), x.hi()), (None, None));
        for result in [
            x.abs_interval(),
            x.max_zero(),
            x.sqrt(),
            x.hull(I::point(0.0)),
            x + I::point(0.0),
            x * I::point(0.0),
            x / I::point(1.0),
        ] {
            assert!(result.is_uncertified());
        }
        let x = C::Enclosure {
            lower: lo,
            upper: hi,
        };
        assert_eq!(x.plus(C::point(0.0)), C::Uncertified);
        assert_eq!(x.minus(C::point(0.0)), C::Uncertified);
        assert_eq!(x.times(C::point(0.0)), C::Uncertified);
    }
    assert_eq!(
        I::raw(-1.0, 0.0).abs_interval().lo().unwrap().to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(I::point(0.0).sqrt(), I::point(0.0));
    let eta = f64::from_bits(1);
    assert_eq!(I::point(eta) / I::point(2.0), I::raw(0.0, eta));
    assert_eq!(I::point(-eta) / I::point(2.0), I::raw(-eta, 0.0));
    assert!((I::point(f64::MAX) * I::point(2.0)).is_uncertified());
}

#[test]
fn every_prefix_budget_validates_suffix_and_reports_no_incumbent_honestly() {
    let decisions: Vec<_> = (0..4)
        .map(|mixed_radix_rank| CapitalMarginDecisionV15 {
            mixed_radix_rank,
            ..Default::default()
        })
        .collect();
    let mut specs = vec![spec(); 4];
    for input in &mut specs[..3] {
        input.caps.max_total_ead = Some(0.0);
    }
    for budget in 0..=4 {
        let problem = CapitalMarginBnbSpecV15::new(specs.clone(), decisions.clone(), budget);
        let a = solve_capital_margin_exhaustive_v15(&problem).unwrap();
        let b = solve_capital_margin_bnb_v15(&problem).unwrap();
        a.validate().unwrap();
        b.validate().unwrap();
        assert!(a.financial_bits_equal(&b));
        assert_eq!(
            a.status,
            if budget < 4 {
                CapitalMarginSearchStatusV15::BudgetLimitedBestFound
            } else {
                CapitalMarginSearchStatusV15::GlobalGridOptimum
            }
        );
        assert_eq!(a.winning_rank, if budget < 4 { None } else { Some(3) });
        assert_eq!(b.priced_leaves + b.pruned_points, budget);
    }
    specs[3].netting_sets[0].trades[0].adjusted_notional_reporting = f64::NAN;
    for budget in [0, 1] {
        assert!(
            solve_capital_margin_bnb_v15(&CapitalMarginBnbSpecV15::new(
                specs.clone(),
                decisions.clone(),
                budget
            ))
            .is_err()
        );
    }
}

#[test]
fn compiled_mixed_family_and_conflicting_entity_have_independent_oracles() {
    let mut input = spec();
    let first = &mut input.netting_sets[0].trades[0];
    first.asset_class = SaCcrAssetClassV15::EquitySingleName;
    first.adjusted_notional_reporting =
        1.0 / input.profile.supervisory_factor(first.asset_class, 0);
    let mut second = first.clone();
    second.trade_id = "index".into();
    second.risk_factor_id = "index".into();
    second.asset_class = SaCcrAssetClassV15::EquityIndex;
    second.adjusted_notional_reporting =
        1.0 / input.profile.supervisory_factor(second.asset_class, 0);
    input.netting_sets[0].trades.push(second);
    let report = solve_capital_margin_exhaustive_v15(&CapitalMarginBnbSpecV15::new(
        vec![input.clone()],
        vec![Default::default()],
        1,
    ))
    .unwrap();
    assert!((report.netting_sets[0].addon_aggregate - 2.8f64.sqrt()).abs() < 1e-14);
    input.netting_sets[0].trades[1].risk_factor_id = "rf".into();
    assert!(
        solve_capital_margin_exhaustive_v15(&CapitalMarginBnbSpecV15::new(
            vec![input],
            vec![Default::default()],
            1
        ))
        .is_err()
    );
}

#[test]
fn compiled_trade_groups_apply_the_factor_to_the_remaining_notional() {
    use SaCcrAssetClassV15::{Commodity, CreditSingleName, EquitySingleName};
    for (class, factor) in [
        (Commodity, 0.18),
        (CreditSingleName, 0.0038),
        (EquitySingleName, 0.32),
    ] {
        let mut input = spec();
        let first = &mut input.netting_sets[0].trades[0];
        first.asset_class = class;
        first.adjusted_notional_reporting = 1e16;
        first.mtm_reporting = 0.;
        let mut hedge = first.clone();
        hedge.trade_id = "offset".into();
        hedge.adjusted_notional_reporting -= 2.;
        hedge.supervisory_delta_sign = -1.;
        input.netting_sets[0].trades.push(hedge);
        let grid = |v| CapitalMarginBnbSpecV15::new(vec![v], vec![Default::default()], 1);
        let checked = try_evaluate_sa_ccr_capital_v15(&input).unwrap();
        assert!((checked.total_ead - 1.4 * 2. * factor).abs() < 2e-15);
        let problem = grid(input.clone());
        let opt = solve_capital_margin_bnb_v15(&problem).unwrap();
        let ex = solve_capital_margin_exhaustive_v15(&problem).unwrap();
        assert!(opt.financial_bits_equal(&ex));
        assert_eq!(opt.total_ead, checked.total_ead);
        assert!(opt.interval_proof.contains(checked.required_capital));

        if class != EquitySingleName {
            input.netting_sets[0].trades[1].credit_or_equity_rating_bucket = 1;
            assert!(try_evaluate_sa_ccr_capital_v15(&input).is_err());
            assert!(solve_capital_margin_bnb_v15(&grid(input)).is_err());
        }
    }
}

#[test]
fn compiled_grid_preserves_cash_offsets_and_short_option_timing() {
    let mut cases = Vec::new();
    for (margined, extra, mta) in [(false, 1., 0.), (true, 0., 1.)] {
        let mut input = spec();
        let s = &mut input.netting_sets[0];
        s.trades[0].mtm_reporting = 1e16;
        s.trades[0].adjusted_notional_reporting = 100.;
        let mut second = s.trades[0].clone();
        second.trade_id = "second".into();
        second.mtm_reporting = extra;
        second.adjusted_notional_reporting = 0.;
        s.trades.push(second);
        s.margin = Some(SaCcrMarginAgreementV15 {
            margined,
            collateral_held_reporting: 1e16,
            threshold_reporting: 1e16,
            mta_reporting: mta,
            nica_reporting: 1e16,
            mpor_business_days: 10,
        });
        cases.push((input, 1.4 * (1. + if margined { 1.2 } else { 4. })));
    }
    let mut input = spec();
    let t = &mut input.netting_sets[0].trades[0];
    t.mtm_reporting = 0.;
    t.adjusted_notional_reporting = 100.;
    t.option_kind = SaCcrOptionKindV15::BoughtCall;
    t.end_years = 1. / 250.;
    t.option_strike = 1.04;
    // Delta at one day, maturity factor at ten business days.
    cases.push((input, 2.036049554210567e-5));

    for (candidate, expected) in &cases {
        let problem =
            CapitalMarginBnbSpecV15::new(vec![candidate.clone()], vec![Default::default()], 1);
        let result = solve_capital_margin_bnb_v15(&problem).unwrap();
        assert!((result.total_ead / expected - 1.).abs() < 1e-13);
        assert_eq!(
            try_evaluate_sa_ccr_capital_v15(candidate)
                .unwrap()
                .total_ead,
            result.total_ead
        );
    }
    let decisions = vec![CapitalMarginDecisionV15::default(); cases.len()];
    let problem =
        CapitalMarginBnbSpecV15::new(cases.into_iter().map(|(s, _)| s).collect(), decisions, 3);
    let ex = solve_capital_margin_exhaustive_v15(&problem).unwrap();
    let opt = solve_capital_margin_bnb_v15(&problem).unwrap();
    assert!(ex.financial_bits_equal(&opt));
    assert_eq!(opt.winning_rank, Some(2));
}

#[test]
fn compiled_drc_cancellation_and_option_zero_volatility_are_not_reference_probes() {
    for (kind, forward, expected) in [
        (SaCcrOptionKindV15::BoughtCall, 0.5, 0.0),
        (SaCcrOptionKindV15::SoldPut, 0.5, 1.0),
        (SaCcrOptionKindV15::BoughtCall, 1.0, 0.5),
        (SaCcrOptionKindV15::BoughtPut, 2.0, 0.0),
    ] {
        let mut input = spec();
        let trade = &mut input.netting_sets[0].trades[0];
        trade.option_kind = kind;
        trade.option_volatility_override = Some(0.0);
        trade.option_underlying_price = forward;
        let report = solve_capital_margin_exhaustive_v15(&CapitalMarginBnbSpecV15::new(
            vec![input],
            vec![Default::default()],
            1,
        ))
        .unwrap();
        assert_eq!(
            report.netting_sets[0].addon_aggregate,
            1_000_000.0 * expected * 0.04
        );
        if forward == 1.0 {
            assert!(report.netting_sets[0].non_differentiable);
        }
    }
}

#[test]
fn proportional_csa_capital_survives_extreme_relative_weights() {
    let mut capital = spec();
    capital.kva_hurdle_rate = 0.1;
    capital.kva_horizon_years = 1.;
    let mut second = capital.netting_sets[0].clone();
    second.netting_set_id = "second".into();
    second.counterparty_id = "second".into();
    second.trades[0].netting_set_id = "second".into();
    second.trades[0].trade_id = "other".into();
    capital.netting_sets.push(second);
    for set in &mut capital.netting_sets {
        set.trades[0].adjusted_notional_reporting = 0.;
    }
    capital.netting_sets[0].trades[0].mtm_reporting = 1e-200;
    let run = |other: f64| {
        let mut s = capital.clone();
        s.netting_sets[1].trades[0].mtm_reporting = other;
        s.frtb_positions.push(FrtbJumpToDefaultPositionV15 {
            position_id: "X".into(),
            obligor_id: "O".into(),
            bucket_risk_weight: 0.1,
            lgd: 0.5,
            notional_or_face: other,
            market_value: 0.,
            is_long_credit_exposure: true,
            rrao_notional: 0.,
            rrao_exotic_weight: 0.,
        });
        let p = CapitalMarginBnbSpecV15::new(vec![s], vec![Default::default()], 1);
        let ex = solve_capital_margin_exhaustive_v15(&p).unwrap();
        let opt = solve_capital_margin_bnb_v15(&p).unwrap();
        assert!(opt.financial_bits_equal(&ex));
        [
            opt.per_csa_cva_capital[0],
            opt.per_csa_frtb_capital[0],
            opt.try_per_csa_kva().unwrap()[0],
        ]
    };
    for (small, expected) in run(1e200).into_iter().zip(run(1.)) {
        assert!(expected > 0. && (small / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn signed_mtm_and_effective_notionals_match_the_direct_hedge_residual() {
    use SaCcrAssetClassV15::*;
    for class in [
        ForeignExchange,
        InterestRate,
        CreditSingleName,
        EquitySingleName,
        Commodity,
    ] {
        let run = |large: f64| {
            let mut s = spec();
            let set = &mut s.netting_sets[0];
            let t = set.trades[0].clone();
            set.trades = [large, 1., -large]
                .into_iter()
                .enumerate()
                .map(|(i, a)| {
                    let mut t = t.clone();
                    t.trade_id = format!("trade{i}");
                    t.asset_class = class;
                    t.mtm_reporting = a;
                    t.adjusted_notional_reporting = a.abs();
                    t.supervisory_delta_sign = if i == 2 { -1. } else { 1. };
                    t
                })
                .collect();
            let reference = try_evaluate_sa_ccr_capital_v15(&s).unwrap();
            let p = CapitalMarginBnbSpecV15::new(vec![s], vec![Default::default()], 1);
            let ex = solve_capital_margin_exhaustive_v15(&p).unwrap();
            let bnb = solve_capital_margin_bnb_v15(&p).unwrap();
            assert!(bnb.financial_bits_equal(&ex));
            assert_eq!(reference.required_capital, bnb.required_capital);
            assert!(bnb.interval_proof.contains(reference.required_capital));
            bnb
        };
        let direct = run(0.);
        for large in [1e17, 1e280] {
            let hedged = run(large);
            assert_eq!(hedged.netting_sets[0].net_mtm_v, 1.);
            assert_eq!(hedged.required_capital, direct.required_capital);
            if class == ForeignExchange {
                assert_eq!(hedged.total_ead, 1.456);
            }
        }
    }
}
