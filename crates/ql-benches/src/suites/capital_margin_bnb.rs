//! Suite 164: cross-currency SA-CCR capital and certified interval BnB.

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_portfolio::{
    CapitalCertifiedIntervalV15, CapitalMarginBnbSpecV15, CapitalMarginDecisionV15,
    PreparedCapitalMarginGridV15, XcyCurrencyV15, cross_currency_forward_v15,
    pfe_multiplier_interval_v15, prepare_capital_margin_grid_v15,
    solve_capital_margin_bnb_prepared_v15, solve_capital_margin_exhaustive_prepared_v15,
};
use ql_xva::sa_ccr_capital_v15::{
    FrtbJumpToDefaultPositionV15, RegulatoryProfileV15, SaCcrAssetClassV15, SaCcrCapitalCapsV15,
    SaCcrCapitalV15Spec, SaCcrMarginAgreementV15, SaCcrNettingSetSpecV15, SaCcrOptionKindV15,
    SaCcrTradeV15,
};

#[derive(Clone)]
struct Fixture {
    problem: CapitalMarginBnbSpecV15,
    prepared: PreparedCapitalMarginGridV15,
}

fn stratified_coordinates(rank: usize) -> ([u32; 4], [u32; 4], [usize; 6]) {
    let block = rank / 16;
    let fine = rank % 16;
    // Fine compression digits identify each point within a homogeneous regime.
    // Forward/option coordinates encode the block without repeating candidates.
    let compression = [fine % 4, fine / 4, block % 4, (block / 2) % 4].map(|x| x as u32);
    let novation = std::array::from_fn(|lane| ((block + lane) % 3) as u32);
    let hedges = [
        block % 3,
        block / 5,
        (block + 1) % 3,
        (block + 2) % 3,
        (block / 2) % 3,
        block % 5,
    ];
    (compression, novation, hedges)
}

fn spec_for(rank: usize) -> SaCcrCapitalV15Spec<f64> {
    let currencies = [
        XcyCurrencyV15::Cny,
        XcyCurrencyV15::Cnh,
        XcyCurrencyV15::Hkd,
        XcyCurrencyV15::Usd,
    ];
    let set_names = ["csa-cny", "csa-cnh", "csa-hkd", "csa-usd"];
    let pairs = ["CNY/USD", "CNH/USD", "HKD/USD", "USD/CNY"];
    let classes = [
        SaCcrAssetClassV15::ForeignExchange,
        SaCcrAssetClassV15::InterestRate,
        SaCcrAssetClassV15::CreditSingleName,
        SaCcrAssetClassV15::EquityIndex,
    ];
    let (compression, novation, hedges) = stratified_coordinates(rank);
    let option_kind = match hedges[5] {
        0 => SaCcrOptionKindV15::Linear,
        1 => SaCcrOptionKindV15::BoughtCall,
        2 => SaCcrOptionKindV15::BoughtPut,
        3 => SaCcrOptionKindV15::SoldCall,
        _ => SaCcrOptionKindV15::SoldPut,
    };
    let netting_sets = (0..4)
        .map(|set| {
            let compression_lots = compression[set] as f64;
            let novation_lots = novation[set] as f64;
            let hedge_mix = hedges
                .iter()
                .enumerate()
                .map(|(lane, value)| (lane + 1) as f64 * *value as f64)
                .sum::<f64>();
            let adjusted_notional = 8_000_000.0
                + 125_000.0 * compression_lots
                + 90_000.0 * novation_lots
                + 35_000.0 * hedge_mix
                + 20_000.0 * set as f64;
            let mtm_sign = if (set + hedges[0]) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            let mtm = mtm_sign
                * (100_000.0
                    + 15_000.0 * compression_lots
                    + 11_000.0 * novation_lots
                    + 4_000.0 * hedge_mix
                    + 2_500.0 * set as f64);
            SaCcrNettingSetSpecV15 {
                netting_set_id: set_names[set].into(),
                counterparty_id: format!("cp-{}", currencies[set].code()),
                cva_bucket_risk_weight: 0.02 + 0.002 * set as f64,
                counterparty_rw_ccr: 0.55 + 0.05 * set as f64,
                effective_maturity_years: 1.0 + 0.25 * (set + hedges[2]) as f64,
                margin: Some(SaCcrMarginAgreementV15 {
                    margined: true,
                    collateral_held_reporting: if set % 2 == 0 {
                        50_000.0 + 3_000.0 * hedges[3] as f64
                    } else {
                        -15_000.0 + 2_000.0 * hedges[3] as f64
                    },
                    threshold_reporting: 2_000.0 + 500.0 * compression_lots,
                    mta_reporting: 1_000.0 + 250.0 * novation_lots,
                    nica_reporting: 500.0 * hedges[4] as f64,
                    mpor_business_days: 10 + set,
                }),
                trades: vec![SaCcrTradeV15 {
                    trade_id: format!("{}-trade", set_names[set]),
                    netting_set_id: set_names[set].into(),
                    asset_class: classes[set],
                    hedging_set: pairs[set].into(),
                    risk_factor_id: format!("rf-{set}"),
                    credit_or_equity_rating_bucket: (set % 4) as u8,
                    adjusted_notional_reporting: adjusted_notional,
                    supervisory_delta_sign: mtm_sign,
                    option_kind,
                    option_underlying_price: 1.0 + 0.02 * hedges[5] as f64,
                    option_strike: 1.0 + 0.01 * (set + 1) as f64,
                    option_volatility_override: if matches!(option_kind, SaCcrOptionKindV15::Linear)
                    {
                        None
                    } else {
                        Some(0.12 + 0.01 * hedges[5] as f64)
                    },
                    start_years: 0.0,
                    end_years: 1.0 + 0.5 * (set + hedges[2]) as f64,
                    mtm_reporting: mtm,
                }],
            }
        })
        .collect();

    let frtb_positions = (0..4)
        .map(|position| {
            let notional = 1_500_000.0
                + 50_000.0 * compression[position] as f64
                + 30_000.0 * novation[position] as f64
                + 2_000.0
                    * hedges
                        .iter()
                        .enumerate()
                        .map(|(lane, value)| (lane + 1) as f64 * *value as f64)
                        .sum::<f64>();
            let mark = if (position + hedges[0]) % 2 == 0 {
                75_000.0
                    + 1_000.0
                        * hedges
                            .iter()
                            .enumerate()
                            .map(|(lane, value)| (lane + 1) as f64 * *value as f64)
                            .sum::<f64>()
            } else {
                -35_000.0
                    - 500.0
                        * hedges
                            .iter()
                            .enumerate()
                            .map(|(lane, value)| (lane + 1) as f64 * *value as f64)
                            .sum::<f64>()
            };
            FrtbJumpToDefaultPositionV15 {
                position_id: format!("jtd-{position}"),
                obligor_id: format!("obligor-{position}"),
                bucket_risk_weight: 0.35 + 0.03 * position as f64,
                lgd: 0.6 + 0.02 * (position % 3) as f64,
                notional_or_face: notional,
                market_value: mark,
                is_long_credit_exposure: position % 2 == 0,
                rrao_notional: 100_000.0
                    + 2_000.0
                        * hedges
                            .iter()
                            .enumerate()
                            .map(|(lane, value)| (lane + 1) as f64 * *value as f64)
                            .sum::<f64>(),
                rrao_exotic_weight: if position == 3 { 0.001 } else { 0.0 },
            }
        })
        .collect();
    SaCcrCapitalV15Spec {
        profile: RegulatoryProfileV15::BaselIII2023,
        capital_ratio_requirement: 0.08,
        kva_hurdle_rate: 0.05,
        kva_horizon_years: 1.0,
        kva_discount_factor: 1.0,
        netting_sets,
        frtb_positions,
        caps: SaCcrCapitalCapsV15 {
            max_total_ead: Some(1.0e12),
            max_total_rwa: Some(1.0e12),
            max_leverage_exposure: Some(1.0e12),
        },
    }
}

fn fixture(scale: usize) -> Fixture {
    let parity_forward =
        cross_currency_forward_v15(7.2, 0.97, 0.98, 0.001, 1.0).expect("Suite 164 parity fixture");
    assert!(parity_forward.is_finite() && parity_forward > 0.0);

    let count = 96usize.saturating_mul(scale.max(1));
    let target = count / 2;
    let mut decisions = Vec::with_capacity(count);
    let mut capital_specs = Vec::with_capacity(count);
    for rank in 0..count {
        let (compression, novation, hedges) = stratified_coordinates(rank);
        // This is an execution/hedge cost, not a parity override.  Its broad
        // quadratic term keeps the optimum at an interior rank while every
        // hedge, compression and novation coordinate remains observable.
        let execution_cost = 1_000_000.0
            + 4_000.0 * compression.iter().map(|x| *x as f64).sum::<f64>()
            + 6_000.0 * novation.iter().map(|x| *x as f64).sum::<f64>()
            + hedges
                .iter()
                .enumerate()
                .map(|(lane, value)| (lane as f64 + 1.0) * 2_500.0 * *value as f64)
                .sum::<f64>()
            + 1.0e10 * (rank as f64 - target as f64).powi(2);
        decisions.push(CapitalMarginDecisionV15 {
            csa_id: ["csa-cny", "csa-cnh", "csa-hkd", "csa-usd"][rank % 4].into(),
            compression_lots: compression.to_vec(),
            novation_lots: novation.to_vec(),
            fx_hedge_index: hedges[0],
            forward_hedge_index: hedges[1],
            basis_hedge_index: hedges[2],
            cds_hedge_index: hedges[3],
            irs_hedge_index: hedges[4],
            option_hedge_index: hedges[5],
            objective_total: execution_cost,
            mixed_radix_rank: rank,
        });
        capital_specs.push(spec_for(rank));
    }
    assert_eq!(capital_specs.len(), decisions.len());
    let problem = CapitalMarginBnbSpecV15::new(capital_specs, decisions, count);
    let prepared = prepare_capital_margin_grid_v15(&problem).expect("Suite 164 shared preparation");
    assert_eq!(prepared.compiled_grid_count(), 1);
    Fixture { problem, prepared }
}

pub fn benchmark_capital_margin_bnb_v15(scale: usize) -> ComparisonRow {
    benchmark_capital_margin_bnb_v15_ordered(scale, false)
}

pub fn benchmark_capital_margin_bnb_v15_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    let fixture = fixture(scale.max(1));
    assert_eq!(
        fixture.problem.capital_specs.len(),
        fixture.problem.decisions.len()
    );
    let cfg = BenchConfig {
        warmup_iters: configured_counts(2, 7).0,
        samples: configured_counts(2, 7).1,
        iters_per_sample: 1,
    };
    let exhaustive_check =
        solve_capital_margin_exhaustive_prepared_v15(&fixture.problem, &fixture.prepared)
            .expect("Suite 164 exhaustive fixture");
    let bnb_check = solve_capital_margin_bnb_prepared_v15(&fixture.problem, &fixture.prepared)
        .expect("Suite 164 BnB fixture");
    assert!(exhaustive_check.financial_bits_equal(&bnb_check));
    assert_eq!(exhaustive_check.parity_diff, 0.0);
    assert_eq!(bnb_check.parity_diff, 0.0);
    assert!(bnb_check.pruned_points > 0);
    assert!(exhaustive_check.winning_rank.is_some());
    let winning_rank = exhaustive_check.winning_rank.expect("Suite 164 winner");
    assert!(0 < winning_rank && winning_rank < exhaustive_check.total_points - 1);
    assert!(exhaustive_check.per_csa_capital.len() >= 4);
    assert!(
        exhaustive_check
            .per_csa_capital
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    );
    let multiplier_interval = pfe_multiplier_interval_v15(
        RegulatoryProfileV15::BaselIII2023,
        CapitalCertifiedIntervalV15::finite(-1.0, 1.0),
        CapitalCertifiedIntervalV15::point(0.0),
        CapitalCertifiedIntervalV15::finite(0.1, 0.2),
    );
    // A continuum exponential has no portable ULP certificate: split/evaluate.
    assert!(!multiplier_interval.is_certified());
    let baseline = || {
        let report =
            solve_capital_margin_exhaustive_prepared_v15(&fixture.problem, &fixture.prepared)
                .expect("Suite 164 baseline");
        assert_eq!(report.priced_leaves, report.total_points);
        assert!(report.winning_rank.is_some());
        std::hint::black_box(&report);
        report.objective_total.unwrap_or(f64::NAN)
    };
    let optimized = || {
        let report = solve_capital_margin_bnb_prepared_v15(&fixture.problem, &fixture.prepared)
            .expect("Suite 164 BnB");
        assert!(report.winning_rank.is_some());
        assert!(report.pruned_points > 0);
        std::hint::black_box(&report);
        report.objective_total.unwrap_or(f64::NAN)
    };
    let mut row = run_comparison_ordered(
        "164_xcy_curve_quote_sa_ccr_capital_bnb_v15",
        "Prepared CNY/CNH/HKD/USD SA-CCR/BA-CVA and market-capital proxies with outward-rounded interval BnB",
        cfg,
        0.0,
        reversed,
        baseline,
        optimized,
    );
    row.category = "8".into();
    row
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_xva::sa_ccr_capital_v15::try_evaluate_sa_ccr_capital_v15;
    use std::collections::BTreeSet;

    #[test]
    fn stratified_candidates_cover_every_axis_without_duplicates() {
        for scale in [1, 5] {
            let fixture = fixture(scale);
            let problem = &fixture.problem;
            let count = 96 * scale;
            assert_eq!(problem.capital_specs.len(), count);
            let coordinates: Vec<_> = (0..count).map(stratified_coordinates).collect();
            assert_eq!(coordinates.iter().collect::<BTreeSet<_>>().len(), count);
            for (rank, decision) in problem.decisions.iter().enumerate() {
                let (compression, novation, hedges) = coordinates[rank];
                assert_eq!(decision.compression_lots, compression);
                assert_eq!(decision.novation_lots, novation);
                assert_eq!(
                    [
                        decision.fx_hedge_index,
                        decision.forward_hedge_index,
                        decision.basis_hedge_index,
                        decision.cds_hedge_index,
                        decision.irs_hedge_index,
                        decision.option_hedge_index,
                    ],
                    hedges
                );
                assert_eq!(decision.mixed_radix_rank, rank);
                assert_eq!(
                    rank,
                    16 * (5 * hedges[1] + hedges[5])
                        + compression[0] as usize
                        + 4 * compression[1] as usize
                );
                assert!(!problem.capital_specs[..rank].contains(&problem.capital_specs[rank]));
            }
            for lane in 0..4 {
                assert!(
                    coordinates
                        .iter()
                        .map(|c| c.0[lane])
                        .collect::<BTreeSet<_>>()
                        .len()
                        >= 2
                );
                assert!(
                    coordinates
                        .iter()
                        .map(|c| c.1[lane])
                        .collect::<BTreeSet<_>>()
                        .len()
                        >= 2
                );
            }
            for lane in 0..6 {
                assert!(
                    coordinates
                        .iter()
                        .map(|c| c.2[lane])
                        .collect::<BTreeSet<_>>()
                        .len()
                        >= if lane == 5 { 5 } else { 2 }
                );
            }
            let kinds: BTreeSet<_> = problem
                .capital_specs
                .iter()
                .flat_map(|spec| &spec.netting_sets)
                .flat_map(|set| &set.trades)
                .map(|trade| trade.option_kind as u8)
                .collect();
            assert_eq!(
                kinds,
                [
                    SaCcrOptionKindV15::Linear,
                    SaCcrOptionKindV15::BoughtCall,
                    SaCcrOptionKindV15::BoughtPut,
                    SaCcrOptionKindV15::SoldCall,
                    SaCcrOptionKindV15::SoldPut,
                ]
                .map(|kind| kind as u8)
                .into_iter()
                .collect()
            );
            for block in problem.capital_specs.as_chunks::<16>().0 {
                let kind = block[0].netting_sets[0].trades[0].option_kind;
                assert!(
                    block
                        .iter()
                        .flat_map(|spec| &spec.netting_sets)
                        .flat_map(|set| &set.trades)
                        .all(|trade| trade.option_kind == kind)
                );
            }
            for block in coordinates.as_chunks::<16>().0 {
                assert!(block.iter().all(|c| c.1 == block[0].1 && c.2 == block[0].2));
            }
        }
    }

    #[test]
    fn opposite_exposures_do_not_net_across_csas() {
        let mut capital = spec_for(0);
        capital.netting_sets.truncate(2);
        capital.frtb_positions.clear();
        for (set, sign) in capital.netting_sets.iter_mut().zip([1.0, -1.0]) {
            set.counterparty_id = "same-counterparty".into();
            set.margin = None;
            let trade = &mut set.trades[0];
            trade.asset_class = SaCcrAssetClassV15::ForeignExchange;
            trade.hedging_set = "CNY/USD".into();
            trade.risk_factor_id = "same-risk-factor".into();
            trade.adjusted_notional_reporting = 1_000_000.0;
            trade.end_years = 1.0;
            trade.supervisory_delta_sign = sign;
            trade.mtm_reporting = sign * 100_000.0;
        }
        let decisions = (0..3)
            .map(|rank| CapitalMarginDecisionV15 {
                mixed_radix_rank: rank,
                ..CapitalMarginDecisionV15::default()
            })
            .collect();
        let problem = CapitalMarginBnbSpecV15::new(vec![capital.clone()], decisions, 3);
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        assert!(exhaustive.financial_bits_equal(&bnb));
        assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
        assert_eq!(bnb.total_rc, 100_000.0);
        assert!(bnb.netting_sets.iter().all(|set| set.pfe > 0.0));

        let mut offsetting = capital.netting_sets.pop().unwrap().trades.remove(0);
        offsetting.netting_set_id = capital.netting_sets[0].netting_set_id.clone();
        capital.netting_sets[0].trades.push(offsetting);
        let incorrectly_netted = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
        assert_eq!(incorrectly_netted.total_ead, 0.0);
        assert!(bnb.total_ead > incorrectly_netted.total_ead);
    }

    #[test]
    fn shared_preparation_matches_checked_capital_and_prunes() {
        for scale in [1, 5] {
            let fixture = fixture(scale);
            let exhaustive =
                solve_capital_margin_exhaustive_prepared_v15(&fixture.problem, &fixture.prepared)
                    .unwrap();
            let bnb =
                solve_capital_margin_bnb_prepared_v15(&fixture.problem, &fixture.prepared).unwrap();
            exhaustive.validate_against(&bnb).unwrap();
            assert!(exhaustive.financial_bits_equal(&bnb));
            assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
            assert!(bnb.pruned_points > 0);
            assert!(bnb.priced_leaves < exhaustive.priced_leaves);
            let checked = try_evaluate_sa_ccr_capital_v15(
                &fixture.problem.capital_specs[bnb.winning_rank.unwrap()],
            )
            .unwrap();
            let actual = [
                bnb.total_rc,
                bnb.total_pfe,
                bnb.total_ead,
                bnb.ccr_rwa,
                bnb.ba_cva_capital,
                bnb.cva_rwa,
                bnb.frtb_drc_capital,
                bnb.frtb_rrao_capital,
                bnb.market_rwa,
                bnb.required_capital,
                bnb.kva_charge,
                bnb.leverage_exposure,
            ];
            let expected = [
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
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
            assert!(bnb.per_csa_cva_capital.iter().all(|v| *v > 0.0));
            assert!(bnb.per_csa_frtb_capital.iter().all(|v| *v > 0.0));
        }
    }
}
