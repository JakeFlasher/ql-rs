use ccb::*;
fn factor_bond(i: usize, bucket: usize, z: f64, w: f64) -> CbMultiFactorCandidateSpec {
    CbMultiFactorCandidateSpec {
        bond_id: format!("cb-{i}"),
        industry_bucket: bucket,
        clean_price_100: 100.,
        model_fair_price_100: 100.,
        conversion_premium_rate: 0.,
        equity_momentum_score: z,
        clause_asymmetry_score: 0.,
        liquidity_flow_score: 0.,
        benchmark_weight: w,
        call_redemption_announced: false,
    }
}
fn config(max: f64, dev: f64, lambda: f64) -> CbMultiFactorPortfolioConfig {
    CbMultiFactorPortfolioConfig {
        valuation_weight: 0.,
        equity_momentum_weight: 1.,
        clause_asymmetry_weight: 0.,
        liquidity_flow_weight: 0.,
        max_single_bond_weight: max,
        max_industry_active_deviation: dev,
        risk_aversion_lambda: lambda,
    }
}
fn ranked_bond(i: usize, s: &str, low: bool) -> CbSectorCreditCappedCandidateSpec {
    CbSectorCreditCappedCandidateSpec {
        bond_id: format!("cb-{i}"),
        sector_code: s.into(),
        is_sub_aa_low_rating_tier: low,
        alpha_ranking_score: 5. - i as f64,
        expected_annualized_return: 0.1,
        clean_price_100: 100.,
        conversion_premium_ratio: 0.,
    }
}
// With quarter-unit right hand sides, the portfolio polytope has quarter-unit
// vertices. The constraints form transportation networks through sector nodes.
fn grid() -> impl Iterator<Item = [f64; 4]> {
    (0..81)
        .map(|mut n| {
            std::array::from_fn(|_| {
                let v = n % 3;
                n /= 3;
                v as f64 / 4.
            })
        })
        .filter(|weights: &[f64; 4]| weights.iter().sum::<f64>() == 1.)
}
fn sectors(w: [f64; 4], b: [usize; 4]) -> [f64; 4] {
    let mut x = [0.; 4];
    for i in 0..4 {
        x[b[i]] += w[i];
    }
    x
}
const GROUPS: [[usize; 4]; 3] = [[0, 0, 1, 1], [0, 1, 0, 0], [0, 1, 2, 3]];

#[test]
fn active_tilt_cannot_be_improved_in_any_feasible_direction() {
    for buckets in GROUPS {
        let bench = sectors([0.25; 4], buckets);
        for dev in [0., 0.25] {
            let within = |w| {
                sectors(w, buckets)
                    .iter()
                    .zip(bench)
                    .all(|(a, b)| (a - b).abs() <= dev + 1e-12)
            };
            for banned in [0, 1, 3] {
                let live = |i: usize| banned & (1 << i) == 0;
                let vertices = grid()
                    .filter(|w| within(*w) && (0..4).all(|i| live(i) || w[i] == 0.))
                    .collect::<Vec<_>>();
                for mut scores in 0..81 {
                    let bonds = (0..4)
                        .map(|i| {
                            let mut bond = factor_bond(i, buckets[i], (scores % 3) as f64, 0.25);
                            scores /= 3;
                            bond.call_redemption_announced = !live(i);
                            bond
                        })
                        .collect::<Vec<_>>();
                    for lambda in [0.7, 3.] {
                        let p =
                            build_cb_multifactor_alpha_portfolio(&bonds, &config(0.5, dev, lambda));
                        if vertices.is_empty() {
                            assert!(p.is_err());
                            continue;
                        }
                        let mut rows = p.unwrap().ranked_candidates;
                        rows.sort_by(|l, r| l.bond_id.cmp(&r.bond_id));
                        let w = std::array::from_fn(|i| rows[i].optimal_portfolio_weight);
                        assert!(within(w));
                        assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-12);
                        for (i, &weight) in w.iter().enumerate() {
                            assert!((0.0..=0.5).contains(&weight));
                            if !live(i) {
                                assert_eq!(weight, 0.);
                            }
                        }
                        // Strictly concave utility. Nonpositive directional derivatives
                        // towards every vertex certify global optimality.
                        for v in &vertices {
                            let gain = (0..4)
                                .map(|i| {
                                    (rows[i].composite_alpha_score - lambda * (w[i] - 0.25))
                                        * (v[i] - w[i])
                                })
                                .sum::<f64>();
                            assert!(
                                gain <= 1e-12,
                                "{buckets:?} {w:?} towards {v:?} gives {gain}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn industry_labels_and_score_units_cannot_change_active_weights() {
    for ids in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
        for scale in [1., 1e200, 1e-200] {
            let names = (0..3)
                .map(|i| factor_bond(i, ids[i], scale * i as f64, 1. / 3.))
                .collect::<Vec<_>>();
            for lambda in [1., 1e-310] {
                let r = build_cb_multifactor_alpha_portfolio(&names, &config(0.65, 0.5, lambda))
                    .unwrap();
                let w = r
                    .ranked_candidates
                    .iter()
                    .map(|x| x.optimal_portfolio_weight)
                    .collect::<Vec<_>>();
                for (x, y) in w.iter().zip([0.65, 0.35, 0.]) {
                    assert!((x - y).abs() < 2e-15, "{ids:?} {w:?}");
                }
            }
        }
    }
}

#[test]
fn an_industry_bound_one_ulp_above_its_bond_cap_is_safe() {
    let bonds = [
        factor_bond(0, 0, 0., 0.4f64.next_up()),
        factor_bond(1, 1, 0., 0.3),
        factor_bond(2, 1, 0., 0.3),
    ];
    let r = build_cb_multifactor_alpha_portfolio(&bonds, &config(0.4, 0., 1.)).unwrap();
    assert_eq!(r.ranked_candidates[0].optimal_portfolio_weight, 0.4);
    assert!(r.max_observed_industry_active_deviation <= f64::EPSILON);
}

#[test]
fn credit_caps_reserve_room_for_lower_ranked_sectors() {
    for buckets in GROUPS {
        for mask in 0..16 {
            let low = |i: usize| mask & (1 << i) != 0;
            for cap in [0.25, 0.5] {
                for sector in [0.5, 0.75, 1.] {
                    for rating in [0., 0.25, 0.5, 0.75, 1.] {
                        let expected = grid()
                            .filter(|w| {
                                w.iter().all(|x| *x <= cap)
                                    && sectors(*w, buckets).iter().all(|x| *x <= sector)
                                    && (0..4).filter(|i| low(*i)).map(|i| w[i]).sum::<f64>()
                                        <= rating
                            })
                            .max_by(|a, b| a.partial_cmp(b).unwrap());
                        // IDs break score ties. Supply the candidates in reverse order.
                        let candidates = (0..4)
                            .rev()
                            .map(|i| {
                                let mut c = ranked_bond(i, &buckets[i].to_string(), low(i));
                                c.alpha_ranking_score = 1.;
                                c
                            })
                            .collect();
                        let actual = evaluate_cb_sector_and_credit_capped_portfolio_allocation(
                            &CbSectorCreditCappedPortfolioSpec {
                                candidates,
                                max_single_bond_weight: cap,
                                max_single_sector_weight: sector,
                                max_sub_aa_total_weight: rating,
                            },
                        );
                        match expected {
                            Some(w) => {
                                let rows = actual.unwrap().allocations;
                                for (i, (r, e)) in rows.iter().zip(w.iter().rev()).enumerate() {
                                    assert_eq!(r.bond_id, format!("cb-{}", 3 - i));
                                    assert_eq!(r.capped_weight, *e);
                                }
                            }
                            None => assert!(actual.is_err()),
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_fully_invested_barbell_must_have_a_feasible_drawdown_budget() {
    let sleeve = CbBarbellSleeveSpec {
        clean_price_100: 100.,
        pure_bond_floor_100: 70.,
        ytm_to_maturity_annualized: 0.,
        equity_delta_ratio: 0.4,
        equity_gamma_100_per_10pct_move: 0.,
    };
    let trade = CbBarbellPortfolioAllocationSpec {
        defensive_debt_sleeve: sleeve,
        offensive_equity_sleeve: CbBarbellSleeveSpec {
            equity_delta_ratio: 0.8,
            ..sleeve
        },
        equity_bear_shock_return: -0.5,
        equity_bull_rally_return: 0.3,
        holding_horizon_years: 1.,
        max_acceptable_portfolio_drawdown_ratio: 0.1,
    };
    assert!(matches!(
        evaluate_cb_barbell_defensive_offensive_allocation(&trade),
        Err(ccb::errors::CcbError::InvalidMarketData(_))
    ));
    let boundary =
        evaluate_cb_barbell_defensive_offensive_allocation(&CbBarbellPortfolioAllocationSpec {
            max_acceptable_portfolio_drawdown_ratio: 0.2,
            ..trade
        })
        .unwrap();
    assert_eq!(boundary.offensive_sleeve_weight, 0.);
    assert_eq!(boundary.portfolio_expected_bear_drawdown_ratio, 0.2);
}

#[test]
fn cash_lock_means_no_risky_allocation_even_with_a_residual_cushion() {
    let trade = CbFixedIncomePlusCppiAllocatorSpec {
        current_portfolio_nav: 0.9500005,
        rolling_high_watermark_nav: 1.,
        mandate_max_drawdown_tolerance: 0.05,
        remaining_horizon_years: 1.,
        core_straight_bond_carry_yield: 0.,
        cb_sleeve_distance_to_bond_floor_pct: 0.1,
        cb_credit_migration_stress_haircut_pct: 0.,
        mandate_max_cb_weight_cap: 0.3,
    };
    let r = evaluate_cb_fixed_income_plus_cppi_convexity_budget(&trade).unwrap();
    assert!(r.is_cash_lock_deleveraged);
    assert_eq!(r.optimal_cb_sleeve_weight, 0.);
    assert_eq!(r.optimal_straight_bond_weight, 1.);
    let r =
        evaluate_cb_fixed_income_plus_cppi_convexity_budget(&CbFixedIncomePlusCppiAllocatorSpec {
            current_portfolio_nav: 0.950002,
            ..trade
        })
        .unwrap();
    assert!(!r.is_cash_lock_deleveraged && r.optimal_cb_sleeve_weight > 0.);
}

#[test]
fn proportional_factor_weights_and_price_units_preserve_the_same_tilt() {
    let mut inputs = [factor_bond(0, 0, -1., 0.5), factor_bond(1, 0, 1., 0.5)];
    inputs[0].model_fair_price_100 = 75.;
    inputs[1].model_fair_price_100 = 125.;
    let mut cfg = config(1., 1., 5.);
    cfg.valuation_weight = 1.;
    let base = build_cb_multifactor_alpha_portfolio(&inputs, &cfg).unwrap();
    cfg.valuation_weight = f64::MAX;
    cfg.equity_momentum_weight = f64::MAX;
    let large = build_cb_multifactor_alpha_portfolio(&inputs, &cfg).unwrap();
    assert_eq!(base, large);
    // Multiplying every theoretical-to-market ratio by the same positive
    // factor preserves z-scores even when the ratios exceed binary64.
    for x in &mut inputs {
        x.clean_price_100 = 1e-310;
    }
    let wide = build_cb_multifactor_alpha_portfolio(&inputs, &cfg).unwrap();
    assert_eq!(base, wide);
}

#[test]
fn identity_checks_ignore_padding_and_reports_keep_original_labels() {
    let mut bonds = [factor_bond(0, 0, -1., 0.5), factor_bond(1, 0, 1., 0.5)];
    bonds[1].bond_id = format!(" {} ", bonds[0].bond_id);
    assert!(build_cb_multifactor_alpha_portfolio(&bonds, &config(0.5, 0., 1.)).is_err());
    let s = CbSectorCreditCappedPortfolioSpec {
        candidates: vec![
            ranked_bond(0, "A", false),
            ranked_bond(1, "A ", false),
            ranked_bond(2, "B", false),
        ],
        max_single_bond_weight: 0.5,
        max_single_sector_weight: 0.5,
        max_sub_aa_total_weight: 0.,
    };
    let p = evaluate_cb_sector_and_credit_capped_portfolio_allocation(&s).unwrap();
    assert_eq!(p.allocations[1].sector_code, "A ");
    assert_eq!(p.allocations[1].capped_weight, 0.);
    assert_eq!(p.allocations[2].capped_weight, 0.5);
}

#[test]
fn valuation_tilt_survives_a_common_premium_and_tiny_ratios() {
    // All bonds share the same premium. The additive intercept drops
    // out, leaving relative model/market ratios 1:2:3.
    let mut cfg = config(1., 1., 10.);
    cfg.equity_momentum_weight = 0.;
    cfg.valuation_weight = 1.;
    for clean in [1., 1e200] {
        let inputs = (0..3)
            .map(|i| {
                let mut x = factor_bond(i, 0, 0., 1. / 3.);
                x.conversion_premium_rate = 0.1;
                x.clean_price_100 = clean;
                x.model_fair_price_100 = 1e-200 * (i + 1) as f64;
                x
            })
            .collect::<Vec<_>>();
        let p = build_cb_multifactor_alpha_portfolio(&inputs, &cfg).unwrap();
        for (x, z) in p
            .ranked_candidates
            .iter()
            .zip([1.5_f64.sqrt(), 0., -1.5_f64.sqrt()])
        {
            assert!((x.valuation_z_score - z).abs() < 1e-14);
            assert!((x.optimal_portfolio_weight - 1. / 3. - z / 10.).abs() < 1e-14);
        }
    }
}
