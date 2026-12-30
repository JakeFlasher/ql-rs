use ql_ad::TapeScope;
use ql_curves::{DiscountCurve, FixingPolicy, IndexFixings, RateIndex, YieldTermStructure};
use ql_instruments::{
    DatedOvernightFuture, DatedOvernightFutureRateHelper, OvernightFutureConvexity,
    SofrFutureTenor, SwapType,
};
use ql_portfolio::{
    DslScenarioSpec, MultiCurveGroupSpec, MultiCurveInstrument, MultiCurveMarketSnapshot,
    MultiCurvePortfolioDag, MultiCurvePortfolioError, MultiCurveTrade, XccyBasisFloatMultiHelper,
    XccyLegKind, XccyLegSpec,
};
use ql_scripting::{HistoricalFixings, compile_dsl_fuzzy, parse_script_dsl};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

/// Build a 2-currency market snapshot:
/// - Group 0 (USD): Curve 0 = USD SOFR OIS (1M & 3M `DatedOvernightFutureRateHelper`s + 1Y/2Y OIS);
///   Curve 1 = USD 3M Forwarding (1Y/2Y Discounted IRS).
/// - Group 1 (EUR): Curve 0 = EUR ESTR OIS (6M Depo + 1Y/2Y OIS);
///   Curve 1 = EURIBOR 6M Forwarding (1Y/2Y Discounted IRS);
///   Curve 2 = EUR/USD XCCY CSA Discount (1Y/2Y XCCY Basis Float).
fn build_two_currency_snapshot() -> MultiCurveMarketSnapshot {
    let as_of = d(2026, 2, 2);
    let dc = DayCounter::Act365Fixed;

    let sofr = Arc::new(RateIndex::sofr());
    let fixings = Arc::new(IndexFixings::empty(&sofr));
    let policy = FixingPolicy::default();
    let hw_conv = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.05,
        sigma: 0.009,
    };

    let fut_1m = DatedOvernightFuture::sofr(2026, 3, SofrFutureTenor::Monthly).unwrap();
    let fut_3m = DatedOvernightFuture::sofr(2026, 6, SofrFutureTenor::Quarterly).unwrap();

    let h_fut_1m = DatedOvernightFutureRateHelper::try_with_policy(
        fut_1m,
        as_of,
        Arc::clone(&fixings),
        policy,
        dc.clone(),
        95.65,
        hw_conv,
    )
    .unwrap();
    let h_fut_3m = DatedOvernightFutureRateHelper::try_with_policy(
        fut_3m,
        as_of,
        fixings,
        policy,
        dc.clone(),
        95.45,
        hw_conv,
    )
    .unwrap();

    let tight_opts = ql_curves::GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..ql_curves::GlobalBootstrapOptions::default()
    };
    let usd_group = MultiCurveGroupSpec::new("USD_SOFR_3M", 2)
        .with_options(tight_opts.clone())
        // Curve 0: USD SOFR OIS (futures + OIS swaps)
        .with_instrument(
            MultiCurveInstrument::OvernightFuture {
                curve_idx: 0,
                helper: h_fut_1m,
            },
            95.65,
        )
        .with_instrument(
            MultiCurveInstrument::OvernightFuture {
                curve_idx: 0,
                helper: h_fut_3m,
            },
            95.45,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0445,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0430,
        )
        // Curve 1: USD 3M Forwarding discounted on USD SOFR OIS
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0470,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0455,
        );

    let eur_group = MultiCurveGroupSpec::new("EUR_ESTR_6M_XCCY", 3)
        .with_options(tight_opts)
        // Curve 0: EUR ESTR OIS
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Months(6), false),
                day_counter: dc.clone(),
            },
            0.0290,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0285,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0275,
        )
        // Curve 1: EURIBOR 6M Forwarding discounted on EUR ESTR
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Semiannual),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0315,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Semiannual),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0305,
        )
        // Curve 2: EUR/USD XCCY CSA Discount Curve calibrated from EURIBOR 6M + XCCY basis spread
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 2,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0022,
        )
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 2,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0028,
        );

    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd_group, eur_group],
        fx_spots: vec![1.085],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.105],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![100.0, 120.0],
        eq_vols: vec![0.20, 0.22],
    }
}

/// Build an 8-trade multi-currency portfolio exercising all 5 trade families.
/// Uses O(1) normalized notionals so both absolute and relative finite-difference checks
/// operate cleanly without float cancellation amplification.
fn build_full_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;

    // Smooth C^2 Savine DSL script (domestic USD note on eq[0])
    let dom_dsl_src = r#"
        var coupon = 0.0;
        event 0.5 {
            if (spot(0) >= 102.0) {
                coupon = 0.04;
            } else {
                coupon = 0.01;
            }
            pay(coupon, 0.5);
        }
        event 1.5 {
            pay(1.0 + 0.008 * (spot(0) - 95.0) * smooth_step(spot(0), 96.0, 12.0), 1.5);
        }
    "#;
    let dom_dsl = compile_dsl_fuzzy(
        &parse_script_dsl(dom_dsl_src).unwrap(),
        8.0,
        HistoricalFixings::default(),
    )
    .unwrap();

    // Multi-currency USD + EUR Savine DSL note paying in currency 0 (USD) and currency 1 (EUR)
    let xccy_dsl_src = r#"
        event 1.0 {
            if (spot(1) >= 118.0) {
                pay_ccy(0.60 + 0.005 * (spot(1) - 110.0), 1, 1.0);
            } else {
                pay_ccy(0.25, 1, 1.0);
            }
            pay_ccy(0.40 + 0.004 * (spot(0) - 95.0), 0, 1.0);
        }
    "#;
    let xccy_dsl = compile_dsl_fuzzy(
        &parse_script_dsl(xccy_dsl_src).unwrap(),
        10.0,
        HistoricalFixings::default(),
    )
    .unwrap();

    vec![
        // Trade 1: Domestic USD SOFR OIS Swap (Group 0 only)
        MultiCurveTrade::domestic_ois_swap(
            1,
            2.0,
            0.0410,
            as_of,
            as_of.add_period(Period::Months(18), false),
            Frequency::Semiannual,
            dc.clone(),
            SwapType::Payer,
        ),
        // Trade 2: Domestic USD 3M Off-Pillar 18M Multi-Curve IRS (Group 0 only)
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 2,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 1.5,
            fixed_rate: 0.0440,
            start: as_of,
            end: as_of.add_period(Period::Months(18), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Receiver,
        },
        // Trade 3: Foreign EUR 6M IRS discounted on EUR XCCY CSA curve (Group 1 + FX 0)
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 3,
            curve_group: 1,
            disc_curve_idx: 2,
            proj_curve_idx: 1,
            fx_index: Some(0),
            notional: 2.0,
            fixed_rate: 0.0280,
            start: as_of,
            end: as_of.add_period(Period::Years(2), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Semiannual,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        // Trade 4: Constant-Notional EUR Fixed vs USD 3M Float XCCY Swap (Group 0 + Group 1 + FX 0)
        MultiCurveTrade::ConstNotionalXccyFixedFloat {
            id: 4,
            domestic_leg: XccyLegSpec {
                curve_group: 0,
                disc_curve_idx: 0,
                notional: 1.8,
                kind: XccyLegKind::Floating {
                    proj_curve_idx: 1,
                    spread: 0.0010,
                },
                frequency: Frequency::Quarterly,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            foreign_leg: XccyLegSpec {
                curve_group: 1,
                disc_curve_idx: 2,
                notional: 1.6,
                kind: XccyLegKind::Fixed { fixed_rate: 0.0320 },
                frequency: Frequency::Annual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            fx_index: 0,
            start: as_of,
            end: as_of.add_period(Period::Years(2), false),
            receive_foreign: true,
        },
        // Trade 5: EUR/USD Outright FX Forward (Group 0 + Group 1 + FX 0)
        MultiCurveTrade::FxForward {
            id: 5,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 2,
            fx_index: 0,
            foreign_notional: 1.25,
            strike_rate: 1.10,
            maturity_date: as_of.add_period(Period::Months(18), false),
            curve_dc: dc.clone(),
            long_foreign: true,
        },
        // Trade 6: EUR/USD Coupled Cross-Currency LGM FX Call Option (Group 0 + Group 1 + FX + Vols)
        MultiCurveTrade::CcLgmFxOption {
            id: 6,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 2,
            fx_index: 0,
            dom_lgm_idx: 0,
            for_lgm_idx: 1,
            fx_vol_idx: 0,
            corr_dom_for_idx: 0,
            corr_dom_fx_idx: 1,
            corr_for_fx_idx: 2,
            notional: 2.5,
            strike: 1.11,
            expiry: 1.5,
            is_call: true,
        },
        // Trade 7: Domestic USD Savine DSL Note (Group 0 + EQ 0 + EQ vol 0; independent of Group 1)
        MultiCurveTrade::SavineDslNote {
            id: 7,
            compiled: dom_dsl,
            currency_curves: vec![(0, 0)],
            currency_fx_indices: vec![None],
            horizon_override: None,
            notional: 1.0,
            scenario: DslScenarioSpec::GbmMonteCarlo {
                n_paths: 16,
                seed: 20260202,
                eq_indices: vec![0],
                asset_currencies: vec![0],
                dividend_yields: vec![0.015],
            },
        },
        // Trade 8: Multi-Currency USD + EUR Savine DSL Note (Group 0 + Group 1 + FX 0 + EQ 0/1)
        MultiCurveTrade::SavineDslNote {
            id: 8,
            compiled: xccy_dsl,
            currency_curves: vec![(0, 0), (1, 2)],
            currency_fx_indices: vec![None, Some(0)],
            horizon_override: Some(1.0),
            notional: 1.0,
            scenario: DslScenarioSpec::GbmMonteCarlo {
                n_paths: 16,
                seed: 9901,
                eq_indices: vec![0, 1],
                asset_currencies: vec![0, 1],
                dividend_yields: vec![0.01, 0.02],
            },
        },
    ]
}

fn perturb_snapshot_factor(
    base: &MultiCurveMarketSnapshot,
    factor_idx: usize,
    delta: f64,
) -> MultiCurveMarketSnapshot {
    let mut s = base.clone();
    let layout = base.risk_factor_layout();
    for g in 0..s.curve_groups.len() {
        let range = layout.curve_quote_range(g);
        if range.contains(&factor_idx) {
            s.curve_groups[g].quotes[factor_idx - range.start] += delta;
            return s;
        }
    }
    if factor_idx < layout.fx_spot_offset + layout.num_fx_spots {
        s.fx_spots[factor_idx - layout.fx_spot_offset] += delta;
    } else if factor_idx < layout.eq_spot_offset + layout.num_eq_spots {
        s.eq_spots[factor_idx - layout.eq_spot_offset] += delta;
    } else if factor_idx < layout.ir_lgm_alpha_offset + layout.num_ir_lgm {
        s.ir_lgm_alphas[factor_idx - layout.ir_lgm_alpha_offset] += delta;
    } else if factor_idx < layout.fx_vol_offset + layout.num_fx_vols {
        s.fx_vols[factor_idx - layout.fx_vol_offset] += delta;
    } else if factor_idx < layout.eq_vol_offset + layout.num_eq_vols {
        s.eq_vols[factor_idx - layout.eq_vol_offset] += delta;
    } else {
        s.correlations[factor_idx - layout.correlation_offset] += delta;
    }
    s
}

fn factor_fd_step(base: &MultiCurveMarketSnapshot, factor_idx: usize) -> f64 {
    let layout = base.risk_factor_layout();
    for (g, group) in base.curve_groups.iter().enumerate() {
        let range = layout.curve_quote_range(g);
        if range.contains(&factor_idx) {
            let local = factor_idx - range.start;
            return match group.instruments[local] {
                MultiCurveInstrument::OvernightFuture { .. } => 1e-2, // price points (~95.5)
                _ => 1e-4,                                            // decimal rates (~0.03)
            };
        }
    }
    if factor_idx >= layout.eq_spot_offset
        && factor_idx < layout.eq_spot_offset + layout.num_eq_spots
    {
        1e-2
    } else if factor_idx >= layout.ir_lgm_alpha_offset
        && factor_idx < layout.ir_lgm_alpha_offset + layout.num_ir_lgm
    {
        1e-5
    } else {
        1e-4
    }
}

#[test]
fn incremental_cache_invariants_and_bit_for_bit_scratch_parity() {
    let base = build_two_currency_snapshot();
    let trades = build_full_portfolio(base.ref_date);

    // Verify exact dependency masks on every trade family.
    let m1 = trades[0].dependency_mask(&base);
    assert_eq!(m1.curve_groups_mask, 0b01);
    assert_eq!(m1.fx_indices_mask, 0);
    assert_eq!(m1.eq_indices_mask, 0);
    assert_eq!(m1.vol_mask, 0);

    let m3 = trades[2].dependency_mask(&base);
    assert_eq!(m3.curve_groups_mask, 0b10);
    assert_eq!(m3.fx_indices_mask, 0b1);

    let m4 = trades[3].dependency_mask(&base);
    assert_eq!(m4.curve_groups_mask, 0b11);
    assert_eq!(m4.fx_indices_mask, 0b1);

    let m6 = trades[5].dependency_mask(&base);
    assert_eq!(m6.curve_groups_mask, 0b11);
    assert_eq!(m6.fx_indices_mask, 0b1);
    assert_ne!(m6.vol_mask, 0);

    let m7 = trades[6].dependency_mask(&base);
    assert_eq!(m7.curve_groups_mask, 0b01);
    assert_eq!(m7.fx_indices_mask, 0);
    assert_eq!(m7.eq_indices_mask, 0b01);
    assert_ne!(m7.vol_mask, 0);

    let m8 = trades[7].dependency_mask(&base);
    assert_eq!(m8.curve_groups_mask, 0b11);
    assert_eq!(m8.fx_indices_mask, 0b1);
    assert_eq!(m8.eq_indices_mask, 0b11);

    // 1. Initial evaluation rebuilds both curve groups and all 8 trades.
    let mut dag = MultiCurvePortfolioDag::new();
    let r0 = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(r0.last_curve_groups_rebuilt, 2);
    assert_eq!(r0.last_trades_recomputed, 8);
    assert_eq!(dag.total_curve_groups_rebuilt(), 2);
    assert_eq!(dag.total_trades_recomputed(), 8);
    assert_eq!(dag.cached_trade_count(), 8);

    // 2. Identical snapshot: 0 curve group rebuilds, 0 trade recomputes, bit-exact match.
    let r1 = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(r1.last_curve_groups_rebuilt, 0);
    assert_eq!(r1.last_trades_recomputed, 0);
    assert_eq!(r1.total_npv.to_bits(), r0.total_npv.to_bits());
    assert_eq!(r1.quote_deltas, r0.quote_deltas);
    assert_eq!(r1.quote_hessian, r0.quote_hessian);

    // 3. Bump EUR quote in Group 1: rebuilds ONLY Group 1 and recomputes ONLY the 5 EUR/XCCY trades
    //    (Trades 3, 4, 5, 6, 8); matches fresh scratch DAG bit-for-bit on NPV, Delta, and Cross-Gamma!
    let mut eur_bumped = base.clone();
    eur_bumped.curve_groups[1].quotes[5] += 0.0005; // +5bp bump on 1Y EUR/USD XCCY basis
    let r_eur = dag
        .evaluate_with_quote_hessian(&trades, &eur_bumped)
        .unwrap();
    assert_eq!(r_eur.last_curve_groups_rebuilt, 1);
    assert_eq!(r_eur.last_trades_recomputed, 5);
    assert_eq!(dag.total_curve_groups_rebuilt(), 3);
    assert_eq!(dag.total_trades_recomputed(), 13);

    let mut scratch = MultiCurvePortfolioDag::new();
    let r_scratch = scratch
        .evaluate_with_quote_hessian(&trades, &eur_bumped)
        .unwrap();
    assert_eq!(r_eur.total_npv.to_bits(), r_scratch.total_npv.to_bits());
    assert_eq!(r_eur.quote_deltas.len(), r_scratch.quote_deltas.len());
    for i in 0..r_eur.quote_deltas.len() {
        assert_eq!(
            r_eur.quote_deltas[i].to_bits(),
            r_scratch.quote_deltas[i].to_bits(),
            "delta[{i}] bit mismatch vs scratch DAG"
        );
        for j in 0..r_eur.quote_deltas.len() {
            assert_eq!(
                r_eur.quote_hessian[(i, j)].to_bits(),
                r_scratch.quote_hessian[(i, j)].to_bits(),
                "hessian[({i}, {j})] bit mismatch vs scratch DAG"
            );
        }
    }

    // 4. Bump USD SOFR future quote in Group 0: rebuilds ONLY Group 0 and recomputes ONLY the 7 USD-dependent trades
    //    (Trade 3 EUR-only IRS is untouched!).
    let mut usd_bumped = eur_bumped.clone();
    usd_bumped.curve_groups[0].quotes[1] -= 0.15; // -15bp in 3M Jun SOFR future price
    let r_usd = dag
        .evaluate_with_quote_hessian(&trades, &usd_bumped)
        .unwrap();
    assert_eq!(r_usd.last_curve_groups_rebuilt, 1);
    assert_eq!(r_usd.last_trades_recomputed, 7);

    let mut scratch_usd = MultiCurvePortfolioDag::new();
    let r_usd_scratch = scratch_usd
        .evaluate_with_quote_hessian(&trades, &usd_bumped)
        .unwrap();
    assert_eq!(r_usd.total_npv.to_bits(), r_usd_scratch.total_npv.to_bits());
    for i in 0..r_usd.quote_deltas.len() {
        assert_eq!(
            r_usd.quote_deltas[i].to_bits(),
            r_usd_scratch.quote_deltas[i].to_bits()
        );
        for j in 0..r_usd.quote_deltas.len() {
            assert_eq!(
                r_usd.quote_hessian[(i, j)].to_bits(),
                r_usd_scratch.quote_hessian[(i, j)].to_bits()
            );
        }
    }

    // 5. Bump ONLY eq_spots[0]: 0 curve rebuilds, only the 2 DSL notes recompute!
    let mut eq_bumped = usd_bumped.clone();
    eq_bumped.eq_spots[0] += 1.25;
    let r_eq = dag
        .evaluate_with_quote_hessian(&trades, &eq_bumped)
        .unwrap();
    assert_eq!(r_eq.last_curve_groups_rebuilt, 0);
    assert_eq!(r_eq.last_trades_recomputed, 2);

    // 6. First-order call after Hessian call hits cache completely (0 rebuilds, 0 recomputes).
    let r_fo = dag.evaluate_portfolio(&trades, &eq_bumped).unwrap();
    assert_eq!(r_fo.last_curve_groups_rebuilt, 0);
    assert_eq!(r_fo.last_trades_recomputed, 0);
    assert_eq!(r_fo.total_npv.to_bits(), r_eq.total_npv.to_bits());
    assert_eq!(r_fo.quote_deltas, r_eq.quote_deltas);

    // 7. First-order-first then Hessian upgrade reuses calibrated curves (0 curve rebuilds).
    let mut dag2 = MultiCurvePortfolioDag::new();
    let fo_first = dag2.evaluate_portfolio(&trades, &base).unwrap();
    assert_eq!(fo_first.last_curve_groups_rebuilt, 2);
    assert_eq!(fo_first.last_trades_recomputed, 8);
    let hess_upgrade = dag2.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(hess_upgrade.last_curve_groups_rebuilt, 0);
    assert_eq!(hess_upgrade.last_trades_recomputed, 8);
    assert_eq!(hess_upgrade.total_npv.to_bits(), r0.total_npv.to_bits());
}

#[test]
fn full_portfolio_delta_and_hessian_match_central_finite_differences() {
    let base = build_two_currency_snapshot();
    let trades = build_full_portfolio(base.ref_date);
    let mut dag = MultiCurvePortfolioDag::new();
    let res = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    let layout = &res.layout;
    let d_total = layout.total_factors;

    // 6 USD + 7 EUR + 1 FX + 2 EQ + 2 LGM alpha + 1 FX vol + 2 EQ vol + 3 corr = 24 factors
    assert_eq!(d_total, 24);
    assert_eq!(res.quote_deltas.len(), d_total);
    assert_eq!(res.quote_hessian.nrows(), d_total);
    assert_eq!(res.quote_hessian.ncols(), d_total);

    // Verify exact matrix symmetry.
    for i in 0..d_total {
        for j in (i + 1)..d_total {
            assert_eq!(res.quote_hessian[(i, j)], res.quote_hessian[(j, i)]);
        }
    }

    // Helper: primal-only portfolio NPV on a perturbed snapshot (reusing a dedicated DAG so
    // untouched groups stay cached while bumped factors re-evaluate freshly).
    let mut fd_dag = MultiCurvePortfolioDag::new();
    let mut eval_npv = |snap: &MultiCurveMarketSnapshot| -> f64 {
        fd_dag.evaluate_portfolio(&trades, snap).unwrap().total_npv
    };

    // 1. Verify EVERY first-order quote_deltas[i] against Richardson central finite differences to < 1e-10!
    //    (Using only primal NPVs: (8*(f(h)-f(-h)) - (f(2h)-f(-2h))) / (12*h) removes O(h^2) truncation.)
    for (i, &ad_delta) in res.quote_deltas.iter().enumerate() {
        let h = factor_fd_step(&base, i);
        let fp1 = eval_npv(&perturb_snapshot_factor(&base, i, h));
        let fm1 = eval_npv(&perturb_snapshot_factor(&base, i, -h));
        let fp2 = eval_npv(&perturb_snapshot_factor(&base, i, 2.0 * h));
        let fm2 = eval_npv(&perturb_snapshot_factor(&base, i, -2.0 * h));
        let fd_delta = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h);
        let err = (ad_delta - fd_delta).abs();
        let scale = ad_delta.abs().max(1.0);
        assert!(
            err < 1e-10 * scale,
            "quote_deltas[{i}] mismatch: ad={ad_delta:.15e}, fd={fd_delta:.15e}, err={err:.3e}"
        );
    }

    // 2. Verify EVERY entry of the full 24x24 quote_hessian against central finite differences to < 1e-7!
    //    - Diagonal entries: Richardson central 2nd difference on primal NPVs.
    //    - Off-diagonal entries: central difference of exact analytical deltas (cross-checked by
    //      4-corner primal stencil on key cross-blocks below!).
    for i in 0..d_total {
        // Optimal step for 4th-order 5-point primal 2nd derivative: balances O(h^4) truncation
        // against O(eps_solver / h^2) bootstrap polish noise.
        let h = 5.0 * factor_fd_step(&base, i);
        let fp1 = eval_npv(&perturb_snapshot_factor(&base, i, h));
        let fm1 = eval_npv(&perturb_snapshot_factor(&base, i, -h));
        let fp2 = eval_npv(&perturb_snapshot_factor(&base, i, 2.0 * h));
        let fm2 = eval_npv(&perturb_snapshot_factor(&base, i, -2.0 * h));
        let fd_d2 = (-fp2 + 16.0 * fp1 - 30.0 * res.total_npv + 16.0 * fm1 - fm2) / (12.0 * h * h);
        let err = (res.quote_hessian[(i, i)] - fd_d2).abs();
        let scale = res.quote_hessian[(i, i)].abs().max(1.0);
        assert!(
            err < 1e-7 * scale,
            "quote_hessian[({i}, {i})] mismatch: ad={:.12e}, fd={:.12e}, err={:.3e}",
            res.quote_hessian[(i, i)],
            fd_d2,
            err
        );
    }

    // Off-diagonal check across ALL 24x24 pairs using central difference of the independently
    // validated first-order delta vector, PLUS pure 4-corner primal FD verification on all
    // key multi-currency / futures / cross-gamma blocks!
    let mut grad_dag = MultiCurvePortfolioDag::new();
    for i in 0..d_total {
        let h = factor_fd_step(&base, i);
        let gp1 = grad_dag
            .evaluate_portfolio(&trades, &perturb_snapshot_factor(&base, i, h))
            .unwrap()
            .quote_deltas;
        let gm1 = grad_dag
            .evaluate_portfolio(&trades, &perturb_snapshot_factor(&base, i, -h))
            .unwrap()
            .quote_deltas;
        let gp2 = grad_dag
            .evaluate_portfolio(&trades, &perturb_snapshot_factor(&base, i, 2.0 * h))
            .unwrap()
            .quote_deltas;
        let gm2 = grad_dag
            .evaluate_portfolio(&trades, &perturb_snapshot_factor(&base, i, -2.0 * h))
            .unwrap()
            .quote_deltas;
        for j in 0..d_total {
            let fd_hij = (8.0 * (gp1[j] - gm1[j]) - (gp2[j] - gm2[j])) / (12.0 * h);
            let err = (res.quote_hessian[(i, j)] - fd_hij).abs();
            let scale = res.quote_hessian[(i, j)].abs().max(1.0);
            assert!(
                err < 1e-8 * scale,
                "quote_hessian[({i}, {j})] mismatch: ad={:.12e}, fd={:.12e}, err={:.3e}",
                res.quote_hessian[(i, j)],
                fd_hij,
                err
            );
        }
    }

    // 3. Pure primal 4-corner central FD cross-check on the signature non-zero curvatures:
    //    - DatedOvernightFutureRateHelper 1M & 3M quote curvatures and future x OIS cross-gamma
    //    - S_FX x q_EUR mixed cross-gamma (EUR ESTR, EURIBOR 6M, EUR/USD XCCY basis!)
    //    - S_FX x q_USD mixed cross-gamma (from CcLgmFxOption)
    //    - q_USD x q_EUR inter-group cross-gamma (from CcLgmFxOption)
    //    - S_FX x S_FX Gamma & S_FX x fx_vol Vanna
    let idx_fut_1m = layout.curve_quote_index(0, 0);
    let idx_fut_3m = layout.curve_quote_index(0, 1);
    let idx_usd_ois_1y = layout.curve_quote_index(0, 2);
    let idx_usd_ois_2y = layout.curve_quote_index(0, 3);
    let idx_usd_3m_1y = layout.curve_quote_index(0, 4);
    let idx_eur_ois_2y = layout.curve_quote_index(1, 2);
    let idx_eur_6m_2y = layout.curve_quote_index(1, 4);
    let idx_eur_xccy_2y = layout.curve_quote_index(1, 6);
    let idx_fx = layout.fx_spot_index(0);
    let idx_fx_vol = layout.fx_vol_index(0);

    let key_pairs = [
        ("fut_1m x fut_3m", idx_fut_1m, idx_fut_3m, 1e-7),
        ("fut_3m x usd_ois_1y", idx_fut_3m, idx_usd_ois_1y, 1e-7),
        (
            "usd_3m_1y x usd_ois_1y",
            idx_usd_3m_1y,
            idx_usd_ois_1y,
            1e-3,
        ),
        (
            "usd_ois_1y x usd_ois_2y",
            idx_usd_ois_1y,
            idx_usd_ois_2y,
            1e-3,
        ),
        ("S_FX x eur_6m_2y", idx_fx, idx_eur_6m_2y, 1e-3),
        ("S_FX x eur_xccy_2y", idx_fx, idx_eur_xccy_2y, 1e-3),
        ("S_FX x eur_ois_2y", idx_fx, idx_eur_ois_2y, 1e-4),
        ("S_FX x usd_ois_2y", idx_fx, idx_usd_ois_2y, 1e-3),
        (
            "usd_ois_2y x eur_xccy_2y",
            idx_usd_ois_2y,
            idx_eur_xccy_2y,
            1e-3,
        ),
        ("S_FX x fx_vol", idx_fx, idx_fx_vol, 1e-2),
    ];

    for (label, a, b, min_mag) in key_pairs {
        let ha0 = 2.5 * factor_fd_step(&base, a);
        let hb0 = 2.5 * factor_fd_step(&base, b);
        let mut stencil = |scale_h: f64| -> f64 {
            let ha = scale_h * ha0;
            let hb = scale_h * hb0;
            let mut corner = |sa: f64, sb: f64| -> f64 {
                let s1 = perturb_snapshot_factor(&base, a, sa * ha);
                let s2 = perturb_snapshot_factor(&s1, b, sb * hb);
                eval_npv(&s2)
            };
            (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0) + corner(-1.0, -1.0))
                / (4.0 * ha * hb)
        };
        // Richardson-extrapolated 4-corner primal central difference removes O(h^2) truncation.
        let fd_4corner = (4.0 * stencil(1.0) - stencil(2.0)) / 3.0;
        let ad_val = res.quote_hessian[(a, b)];
        let err = (ad_val - fd_4corner).abs();
        let scale = ad_val.abs().max(1.0);
        assert!(
            ad_val.abs() > min_mag,
            "expected strictly non-zero mixed curvature for {label} (> {min_mag:.1e}), got {ad_val:.3e}"
        );
        assert!(
            err < 1e-7 * scale,
            "4-corner primal FD mismatch for {label}: ad={ad_val:.12e}, fd={fd_4corner:.12e}, err={err:.3e}"
        );
    }

    // Confirm DatedOvernightFutureRateHelper diagonal curvatures are non-zero.
    assert!(res.quote_hessian[(idx_fut_1m, idx_fut_1m)].abs() > 1e-8);
    assert!(res.quote_hessian[(idx_fut_3m, idx_fut_3m)].abs() > 1e-8);
    assert!(res.quote_hessian[(idx_fx, idx_fx)].abs() > 1e-4);
}

#[test]
fn dsl_legacy_horizon_is_validated_while_discounting_each_payment() {
    let market = build_two_currency_snapshot();
    let note = |h| {
        let mut note = build_full_portfolio(market.ref_date).remove(6);
        if let MultiCurveTrade::SavineDslNote {
            horizon_override, ..
        } = &mut note
        {
            *horizon_override = h;
        }
        note
    };
    let mut dag = MultiCurvePortfolioDag::new();
    let expected = MultiCurvePortfolioDag::new()
        .evaluate_with_quote_hessian(&[note(None)], &market)
        .unwrap();
    for h in [0.01, 1e-16, 1e-308, 5.] {
        let actual = dag
            .evaluate_with_quote_hessian(&[note(Some(h))], &market)
            .unwrap();
        assert_eq!(actual.total_npv, expected.total_npv);
        assert_eq!(actual.quote_deltas, expected.quote_deltas);
        assert_eq!(actual.quote_hessian, expected.quote_hessian);
    }
    for h in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(matches!(
            dag.evaluate_portfolio(&[note(Some(h))], &market),
            Err(MultiCurvePortfolioError::InvalidTrade { .. })
        ));
    }
    let hit = dag
        .evaluate_with_quote_hessian(&[note(Some(5.))], &market)
        .unwrap();
    assert_eq!(hit.last_trades_recomputed, 0);
    assert_eq!(hit.quote_hessian, expected.quote_hessian);
}

#[test]
fn scripted_note_validates_settlement_before_replacing_a_cached_mark() {
    let mut market = build_two_currency_snapshot();
    market.eq_vols[0] = 0.;
    let note = |src: &str, simulated| MultiCurveTrade::SavineDslNote {
        id: 7,
        compiled: compile_dsl_fuzzy(
            &parse_script_dsl(src).unwrap(),
            0.,
            HistoricalFixings::default(),
        )
        .unwrap(),
        currency_curves: vec![(0, 0)],
        currency_fx_indices: vec![None],
        horizon_override: None,
        notional: 1.,
        scenario: if simulated {
            DslScenarioSpec::GbmMonteCarlo {
                n_paths: 2,
                seed: 7,
                eq_indices: vec![0],
                asset_currencies: vec![0],
                dividend_yields: Vec::new(),
            }
        } else {
            DslScenarioSpec::DeterministicScenarios {
                eq_indices: vec![0],
                scenarios: vec![(1., vec![1.])],
            }
        },
    };
    for simulated in [true, false] {
        let mut dag = MultiCurvePortfolioDag::new();
        let same_day = dag
            .evaluate_portfolio(&[note("event 1 { pay(spot(),1); }", simulated)], &market)
            .unwrap();
        if simulated {
            assert!((same_day.total_npv - market.eq_spots[0]).abs() < 1e-12);
        }
        let delayed = note("event 1 { pay(spot(),1.5); }", simulated);
        let price = dag
            .evaluate_with_quote_hessian(std::slice::from_ref(&delayed), &market)
            .unwrap();
        assert!(price.total_npv < same_day.total_npv);
        for src in [
            "event 1 { pay(spot(),0.5); }",
            "event 1 { autocall(spot(),80,0,spot(),0.5); }",
            "event 1 { if spot()>0 { pay(spot(),1); } else { pay(spot(),0.5); } }",
            "event 1 { exercise(spot(),0.5 | spot()); }",
        ] {
            let bad = note(src, simulated);
            for result in [
                dag.evaluate_portfolio(std::slice::from_ref(&bad), &market)
                    .map(|_| ()),
                dag.evaluate_with_quote_hessian(&[bad], &market).map(|_| ()),
            ] {
                assert!(
                    matches!(
                        result,
                        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 7, .. })
                    ),
                    "{src}"
                );
            }
        }
        let hit = dag
            .evaluate_with_quote_hessian(&[delayed], &market)
            .unwrap();
        assert_eq!(hit.last_trades_recomputed, 0);
        assert_eq!(hit.quote_hessian, price.quote_hessian);
    }
}

#[test]
fn fx_settlement_today_has_no_rate_exposure() {
    let market = build_two_currency_snapshot();
    let mut forward = build_full_portfolio(market.ref_date).remove(4);
    if let MultiCurveTrade::FxForward {
        maturity_date,
        curve_dc,
        ..
    } = &mut forward
    {
        *maturity_date = market.ref_date;
        *curve_dc = DayCounter::Act360IncludeLast;
    }
    let value = MultiCurvePortfolioDag::new()
        .evaluate_portfolio(&[forward], &market)
        .unwrap();
    assert!((value.total_npv - 1.25 * (market.fx_spots[0] - 1.1)).abs() < 1e-14);
    assert!(
        value.quote_deltas[..market.risk_factor_layout().total_curve_quotes]
            .iter()
            .all(|&x| x == 0.)
    );
}

#[test]
fn malformed_risk_indices_and_path_sizes_fail_before_valuation() {
    let base = build_two_currency_snapshot();
    let mut trades = build_full_portfolio(base.ref_date);
    let mut dag = MultiCurvePortfolioDag::new();
    dag.evaluate_portfolio(&trades[..1], &base).unwrap();
    if let MultiCurveTrade::CcLgmFxOption { fx_vol_idx, .. } = &mut trades[5] {
        *fx_vol_idx = usize::MAX;
    }
    if let MultiCurveTrade::SavineDslNote { compiled, .. } = &mut trades[6] {
        compiled.num_assets = usize::MAX;
    }
    for (i, id) in [(5, 6), (6, 7)] {
        let err = dag.evaluate_portfolio(&trades[i..=6], &base).unwrap_err();
        assert!(
            matches!(err, MultiCurvePortfolioError::InvalidTrade { trade_id, .. } if trade_id == id)
        );
        assert_eq!(dag.cached_trade_count(), 1);
        assert!(dag.cached_trade_valuation(1).is_some());
    }
}

#[test]
fn cache_tracks_reordered_contracts_and_only_their_market_dependencies() {
    let mut market = build_two_currency_snapshot();
    let mut trades = build_full_portfolio(market.ref_date);
    let mut dag = MultiCurvePortfolioDag::new();
    // Unused fixing slots can contain missing data. Their NaN payload is immaterial.
    if let MultiCurveTrade::SavineDslNote { compiled, .. } = &mut trades[6] {
        compiled.historical = HistoricalFixings::new(vec![vec![f64::NAN]]);
    }
    dag.evaluate_portfolio(&trades, &market).unwrap();
    trades.reverse();
    if let MultiCurveTrade::SavineDslNote { compiled, .. } = &mut trades[1] {
        compiled.historical.values[0][0] = -f64::NAN;
    }
    for expected in [0, 1, 2] {
        if expected == 1 {
            market.ir_lgm_reversions[1] += 0.01;
        } else if expected == 2 {
            if let MultiCurveTrade::SavineDslNote { compiled, .. } = &mut trades[1] {
                compiled.half_width += 1.0;
            }
            if let MultiCurveTrade::FxForward { strike_rate, .. } = &mut trades[3] {
                *strike_rate += 0.05;
            }
        }
        let hit = dag.evaluate_portfolio(&trades, &market).unwrap();
        let fresh = MultiCurvePortfolioDag::new()
            .evaluate_portfolio(&trades, &market)
            .unwrap();
        assert_eq!(hit.last_trades_recomputed, expected);
        assert_eq!(hit.total_npv.to_bits(), fresh.total_npv.to_bits());
        assert_eq!(hit.quote_deltas, fresh.quote_deltas);
    }
}

#[test]
fn signed_zero_canonical_cache_hit_and_error_handling() {
    let mut base = build_two_currency_snapshot();
    // Set an explicit +0.0 correlation and +0.0 XCCY basis spread to test -0.0 vs +0.0 canonical hits.
    base.correlations[1] = 0.0_f64;
    base.curve_groups[1].quotes[5] = 0.0_f64;
    let trades = build_full_portfolio(base.ref_date);

    let mut dag = MultiCurvePortfolioDag::new();
    let r0 = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(r0.last_curve_groups_rebuilt, 2);
    assert_eq!(r0.last_trades_recomputed, 8);

    // Replace +0.0 with -0.0 across curve quotes and model parameters -> must be a 100% cache hit!
    let mut neg_zero_snap = base.clone();
    neg_zero_snap.correlations[1] = -0.0_f64;
    neg_zero_snap.curve_groups[1].quotes[5] = -0.0_f64;
    assert!(base.same_snapshot(&neg_zero_snap));
    assert!(base.same_curve_group(&neg_zero_snap, 1));

    let r1 = dag
        .evaluate_with_quote_hessian(&trades, &neg_zero_snap)
        .unwrap();
    assert_eq!(r1.last_curve_groups_rebuilt, 0);
    assert_eq!(r1.last_trades_recomputed, 0);
    assert_eq!(r1.total_npv.to_bits(), r0.total_npv.to_bits());

    // Duplicate trade ID rejection must fail cleanly without corrupting the existing cache.
    let mut dup_trades = trades.clone();
    dup_trades.push(trades[0].clone());
    assert_eq!(
        dag.evaluate_with_quote_hessian(&dup_trades, &base),
        Err(MultiCurvePortfolioError::DuplicateTradeId(1))
    );
    assert_eq!(dag.cached_trade_count(), 8);

    // Invalid market snapshots fail with typed InvalidMarket errors.
    let mut bad_nan = base.clone();
    bad_nan.curve_groups[0].quotes[0] = f64::NAN;
    assert!(matches!(
        dag.evaluate_portfolio(&trades, &bad_nan),
        Err(MultiCurvePortfolioError::InvalidMarket(_))
    ));

    let mut bad_fx = base.clone();
    bad_fx.fx_spots[0] = -1.0;
    assert!(matches!(
        dag.evaluate_portfolio(&trades, &bad_fx),
        Err(MultiCurvePortfolioError::InvalidMarket(_))
    ));

    let mut bad_corr = base.clone();
    bad_corr.correlations[0] = 1.5;
    assert!(matches!(
        dag.evaluate_portfolio(&trades, &bad_corr),
        Err(MultiCurvePortfolioError::InvalidMarket(_))
    ));

    // Out-of-range trade index fails cleanly while preserving prior valid cache.
    let bad_trade = vec![MultiCurveTrade::FxForward {
        id: 99,
        dom_curve_group: 0,
        dom_disc_curve_idx: 0,
        for_curve_group: 9, // invalid group index
        for_disc_curve_idx: 0,
        fx_index: 0,
        foreign_notional: 1.0,
        strike_rate: 1.1,
        maturity_date: base.ref_date.add_period(Period::Years(1), false),
        curve_dc: DayCounter::Act365Fixed,
        long_foreign: true,
    }];
    assert!(matches!(
        dag.evaluate_portfolio(&bad_trade, &base),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 99, .. })
    ));
    assert_eq!(dag.cached_trade_count(), 8);

    // Removing trades evicts them from the cache cleanly.
    let subset = &trades[..3];
    let r_sub = dag.evaluate_with_quote_hessian(subset, &base).unwrap();
    assert_eq!(r_sub.last_curve_groups_rebuilt, 0);
    assert_eq!(r_sub.last_trades_recomputed, 0);
    assert_eq!(dag.cached_trade_count(), 3);
    assert!(dag.cached_trade_valuation(1).is_some());
    assert!(dag.cached_trade_valuation(8).is_none());

    // Deterministic scenarios variant of SavineDslNote: independent of eq_vols, exact FD match,
    // and verify TapeScope cleanup under guard().
    let det_src = r#"
        event 1.0 {
            if (spot(0) >= 100.0) {
                pay_ccy(0.50 + 0.01 * (spot(0) - 95.0), 1, 1.0);
            } else {
                pay_ccy(0.20, 1, 1.0);
            }
        }
    "#;
    let det_compiled = compile_dsl_fuzzy(
        &parse_script_dsl(det_src).unwrap(),
        10.0,
        HistoricalFixings::default(),
    )
    .unwrap();
    let det_trade = vec![MultiCurveTrade::SavineDslNote {
        id: 101,
        compiled: det_compiled,
        currency_curves: vec![(0, 0), (1, 2)],
        currency_fx_indices: vec![None, Some(0)],
        horizon_override: Some(1.0),
        notional: 1.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0],
            scenarios: vec![(0.3, vec![0.92]), (0.4, vec![1.01]), (0.3, vec![1.12])],
        },
    }];
    assert_eq!(det_trade[0].dependency_mask(&base).vol_mask, 0);
    let mut det_dag = MultiCurvePortfolioDag::new();
    let det_r0 = det_dag
        .evaluate_with_quote_hessian(&det_trade, &base)
        .unwrap();
    assert_eq!(det_r0.last_trades_recomputed, 1);

    // Bumping eq_vols must NOT recompute deterministic-scenario DSL note.
    let mut vol_bumped = base.clone();
    vol_bumped.eq_vols[0] += 0.05;
    let det_r1 = det_dag
        .evaluate_with_quote_hessian(&det_trade, &vol_bumped)
        .unwrap();
    assert_eq!(det_r1.last_curve_groups_rebuilt, 0);
    assert_eq!(det_r1.last_trades_recomputed, 0);

    // Verify S_FX x q_EUR_XCCY mixed Hessian on deterministic multi-ccy DSL note matches central FD.
    let fx_i = det_r0.layout.fx_spot_index(0);
    let eur_q = det_r0.layout.curve_quote_index(1, 5);
    let h_fx = 1e-4;
    let h_q = 1e-4;
    let mut eval_det = |sa: f64, sb: f64| -> f64 {
        let s1 = perturb_snapshot_factor(&base, fx_i, sa * h_fx);
        let s2 = perturb_snapshot_factor(&s1, eur_q, sb * h_q);
        det_dag
            .evaluate_portfolio(&det_trade, &s2)
            .unwrap()
            .total_npv
    };
    let fd_mix = (eval_det(1.0, 1.0) - eval_det(1.0, -1.0) - eval_det(-1.0, 1.0)
        + eval_det(-1.0, -1.0))
        / (4.0 * h_fx * h_q);
    assert!(
        (det_r0.quote_hessian[(fx_i, eur_q)] - fd_mix).abs() < 1e-8,
        "deterministic DSL S_FX x q_EUR mismatch: ad={}, fd={}",
        det_r0.quote_hessian[(fx_i, eur_q)],
        fd_mix
    );

    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1.0));
    let _y = x * 2.0;
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn matching_the_swap_pillar_reproduces_its_cash_and_quote_risk_across_february() {
    let start = d(2026, 8, 31);
    let end = d(2027, 8, 31);
    let dc = DayCounter::Act365Fixed;
    let notional = 1e8;
    let mut dag = MultiCurvePortfolioDag::new();
    for (frequency, accrual) in [
        (Frequency::Semiannual, DayCounter::Act365Fixed),
        (Frequency::Quarterly, DayCounter::Act360),
    ] {
        let group = MultiCurveGroupSpec::new("USD", 2)
            .with_instrument(
                MultiCurveInstrument::Deposit {
                    curve_idx: 0,
                    start,
                    end,
                    day_counter: dc.clone(),
                },
                0.04,
            )
            .with_instrument(
                MultiCurveInstrument::DiscountedIrs {
                    proj_idx: 1,
                    disc_idx: 0,
                    pillar_curve_idx: 1,
                    start,
                    end,
                    fixed_frequency: Frequency::Annual,
                    fixed_day_counter: dc.clone(),
                    float_frequency: Some(frequency),
                    float_day_counter: Some(accrual.clone()),
                    curve_day_counter: Some(dc.clone()),
                },
                0.05,
            );
        let mut market = MultiCurveMarketSnapshot {
            ref_date: start,
            curve_groups: vec![group],
            ..build_two_currency_snapshot()
        };
        let trade = MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional,
            fixed_rate: 0.05,
            start,
            end,
            fixed_frequency: Frequency::Annual,
            float_frequency: frequency,
            fixed_dc: dc.clone(),
            float_dc: accrual.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        };
        // The fixed coupon covers one year. Its discount factor is
        // 1/(1+d), so the exact payer NPV is N (swap quote − K)/(1+d).
        for (deposit, quote) in [(0.04, 0.05), (0.03, 0.047)] {
            market.curve_groups[0].quotes = vec![deposit, quote];
            let trades = std::slice::from_ref(&trade);
            let out = dag.evaluate_with_quote_hessian(trades, &market).unwrap();
            let df = 1. / (1. + deposit);
            let pv = notional * (quote - 0.05) * df;
            assert!(
                (out.total_npv - pv).abs() < 1e-5,
                "{frequency:?} {}",
                out.total_npv
            );
            assert!((out.quote_deltas[0] + pv * df).abs() < 1e-5);
            assert!((out.quote_deltas[1] - notional * df).abs() < 1e-5);
            assert!((out.quote_hessian[(0, 1)] + notional * df * df).abs() < 1e-5);
            let fresh = MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(trades, &market)
                .unwrap();
            assert_eq!(out.total_npv, fresh.total_npv);
            assert_eq!(out.quote_deltas, fresh.quote_deltas);
            assert_eq!(out.quote_hessian, fresh.quote_hessian);
            // A floating leg discounted on its own curve with principal
            // exchanges has zero basis, independently of the index clock.
            let curve = &dag.cached_curve_group(0).unwrap().system.curves[0];
            let helper = XccyBasisFloatMultiHelper::new(
                0,
                0,
                start,
                end,
                frequency,
                0.,
                accrual.clone(),
                dc.clone(),
            );
            assert!(helper.par_spread(curve, curve).abs() < 1e-14);
        }
    }
}

#[test]
fn spot_lagged_projection_and_seasoned_swap_floating_projection_annualization() {
    let disc_ref = d(2026, 2, 2);
    let proj_ref = d(2026, 2, 4); // T+2 spot-lagged projection curve
    let dc = DayCounter::Act365Fixed;

    // 1. Direct XccyBasisFloatMultiHelper check on a T+2 spot-lagged flat 5% projection curve:
    //    prev = disc_ref < proj_ref, so projection spans dt_proj = 179/365 and must annualize
    //    to tau_acc = 181/365 rather than dropping 2 days of accrual (+5.59 bps bias).
    let flat_curve = |ref_date: Date, r: f64| {
        DiscountCurve::new(
            ref_date,
            vec![1.0, 2.0, 5.0],
            vec![(-r).exp(), (-2.0 * r).exp(), (-5.0 * r).exp()],
        )
    };
    let r_flat = 0.05;
    let disc_flat = flat_curve(disc_ref, r_flat);
    let proj_flat = flat_curve(proj_ref, r_flat);
    let end_6m = disc_ref.add_period(Period::Months(6), false);
    let helper = XccyBasisFloatMultiHelper::new(
        0,
        1,
        disc_ref,
        end_6m,
        Frequency::Semiannual,
        0.0,
        dc.clone(),
        dc.clone(),
    );
    let tau_acc = dc.year_fraction(disc_ref, end_6m, None, None);
    let dt_proj = dc.year_fraction(proj_ref, end_6m, None, None);
    let p_end_disc = (-r_flat * tau_acc).exp();
    let p_end_proj = (-r_flat * dt_proj).exp();
    let expected_fwd = (1.0 / p_end_proj - 1.0) * (tau_acc / dt_proj);
    let expected_par_spread =
        (1.0 - p_end_disc - expected_fwd * p_end_disc) / (p_end_disc * tau_acc);
    let got_par_spread = helper.par_spread(&proj_flat, &disc_flat);
    assert!(
        (got_par_spread - expected_par_spread).abs() < 1e-14,
        "spot-lagged par_spread mismatch: got={got_par_spread:.15e}, expected={expected_par_spread:.15e}"
    );
    // Pure 2-day compounding convexity is ~0.07 bps (far below the old +5.66 bps truncation bug).
    assert!(
        got_par_spread.abs() < 2e-5,
        "expected ~0.07 bps convexity residual on flat curve, got {got_par_spread:.6e}"
    );

    // Pre-discount-reference-date helper and coupon ending <= proj_ref must return NaN.
    let pre_ref_helper = XccyBasisFloatMultiHelper::new(
        0,
        1,
        d(2026, 1, 15),
        end_6m,
        Frequency::Semiannual,
        0.0,
        dc.clone(),
        dc.clone(),
    );
    assert!(pre_ref_helper.par_spread(&proj_flat, &disc_flat).is_nan());

    let short_helper = XccyBasisFloatMultiHelper::new(
        0,
        1,
        disc_ref,
        proj_ref,
        Frequency::Once,
        0.0,
        dc.clone(),
        dc.clone(),
    );
    assert!(short_helper.par_spread(&proj_flat, &disc_flat).is_nan());

    // 2. End-to-end calibrated group using with_reference_dates([T+0, T+2, T+0]):
    let tight_opts = ql_curves::GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..ql_curves::GlobalBootstrapOptions::default()
    };
    let spot_lag_group = MultiCurveGroupSpec::new("SPOT_LAG_T2", 3)
        .with_options(tight_opts.clone())
        .with_reference_dates(vec![disc_ref, proj_ref, disc_ref])
        // Curve 0 (T+0 discount OIS)
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: disc_ref,
                end: disc_ref.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0400,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: disc_ref,
                end: disc_ref.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0410,
        )
        // Curve 1 (T+2 spot-lagged projection curve)
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 1,
                start: proj_ref,
                end: proj_ref.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0430,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 1,
                start: proj_ref,
                end: proj_ref.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0440,
        )
        // Curve 2 (T+0 CSA discount via XccyBasisFloat against T+2 Curve 1)
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 2,
                proj_curve_idx: 1,
                start: disc_ref,
                end: disc_ref.add_period(Period::Years(1), false),
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0015,
        )
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 2,
                proj_curve_idx: 1,
                start: disc_ref,
                end: disc_ref.add_period(Period::Years(2), false),
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0020,
        );

    let spot_lag_snap = MultiCurveMarketSnapshot {
        ref_date: disc_ref,
        curve_groups: vec![spot_lag_group],
        fx_spots: vec![1.10],
        ir_lgm_alphas: vec![],
        ir_lgm_reversions: vec![],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };

    let spot_lag_irs = MultiCurveTrade::MultiCurveIrsSwap {
        id: 1,
        curve_group: 0,
        disc_curve_idx: 0,
        proj_curve_idx: 1,
        fx_index: None,
        notional: 1.0,
        fixed_rate: 0.0430,
        start: disc_ref,
        end: disc_ref.add_period(Period::Years(1), false),
        fixed_frequency: Frequency::Semiannual,
        float_frequency: Frequency::Semiannual,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: SwapType::Payer,
    };
    let mut dag = MultiCurvePortfolioDag::new();
    let res = dag
        .evaluate_with_quote_hessian(std::slice::from_ref(&spot_lag_irs), &spot_lag_snap)
        .unwrap();
    let curves = &dag.cached_curve_group(0).unwrap().system.curves;
    let disc_c = &curves[0];
    let proj_c = &curves[1];

    // Verify exact closed-form annualized floating projection on [T+0, 6M] and standard on [6M, 1Y].
    let d1 = disc_ref.add_period(Period::Months(6), false);
    let d2 = disc_ref.add_period(Period::Years(1), false);
    let tau1 = dc.year_fraction(disc_ref, d1, None, None);
    let dt1 = dc.year_fraction(proj_ref, d1, None, None);
    let fwd1 = (1.0 / proj_c.discount_factor(dt1) - 1.0) * (tau1 / dt1);
    let t1_2 = dc.year_fraction(proj_ref, d1, None, None);
    let t2_2 = dc.year_fraction(proj_ref, d2, None, None);
    let fwd2 = proj_c.discount_factor(t1_2) / proj_c.discount_factor(t2_2) - 1.0;
    let p1 = disc_c.discount_factor(dc.year_fraction(disc_ref, d1, None, None));
    let p2 = disc_c.discount_factor(dc.year_fraction(disc_ref, d2, None, None));
    let tau2 = dc.year_fraction(d1, d2, None, None);
    let expected_npv = (fwd1 * p1 + fwd2 * p2) - 0.0430 * (tau1 * p1 + tau2 * p2);
    assert!(
        (res.total_npv - expected_npv).abs() < 1e-13,
        "T+2 spot-lagged IRS NPV mismatch: got={}, expected={}",
        res.total_npv,
        expected_npv
    );

    // Verify exact AD quote deltas on the T+2 spot-lagged IRS + XccyBasisFloat group.
    let mut lag_fd_dag = MultiCurvePortfolioDag::new();
    for (i, &ad_delta) in res.quote_deltas.iter().enumerate() {
        let h = 1e-4;
        let fp = lag_fd_dag
            .evaluate_portfolio(
                std::slice::from_ref(&spot_lag_irs),
                &perturb_snapshot_factor(&spot_lag_snap, i, h),
            )
            .unwrap();
        let fm = lag_fd_dag
            .evaluate_portfolio(
                std::slice::from_ref(&spot_lag_irs),
                &perturb_snapshot_factor(&spot_lag_snap, i, -h),
            )
            .unwrap();
        let fd_d = (fp.total_npv - fm.total_npv) / (2.0 * h);
        assert!(
            (ad_delta - fd_d).abs() < 1e-6 * ad_delta.abs().max(1.0),
            "T+2 spot-lagged IRS delta[{i}] mismatch: ad={ad_delta}, fd={fd_d}"
        );
    }

    // Trade whose coupon ends on or before proj_ref (disc_ref < end <= proj_ref) must return InvalidTrade.
    let bad_short_irs = MultiCurveTrade::MultiCurveIrsSwap {
        id: 2,
        curve_group: 0,
        disc_curve_idx: 0,
        proj_curve_idx: 1,
        fx_index: None,
        notional: 1.0,
        fixed_rate: 0.04,
        start: disc_ref,
        end: proj_ref,
        fixed_frequency: Frequency::Once,
        float_frequency: Frequency::Once,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: SwapType::Payer,
    };
    assert!(matches!(
        dag.evaluate_portfolio(&[bad_short_irs], &spot_lag_snap),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 2, .. })
    ));

    let bad_short_xccy = MultiCurveTrade::ConstNotionalXccyFixedFloat {
        id: 3,
        domestic_leg: XccyLegSpec {
            curve_group: 0,
            disc_curve_idx: 0,
            notional: 1.0,
            kind: XccyLegKind::Floating {
                proj_curve_idx: 1,
                spread: 0.0,
            },
            frequency: Frequency::Once,
            accrual_dc: dc.clone(),
            curve_dc: dc.clone(),
            exchange_notionals: false,
        },
        foreign_leg: XccyLegSpec {
            curve_group: 0,
            disc_curve_idx: 2,
            notional: 1.0,
            kind: XccyLegKind::Fixed { fixed_rate: 0.04 },
            frequency: Frequency::Once,
            accrual_dc: dc.clone(),
            curve_dc: dc.clone(),
            exchange_notionals: false,
        },
        fx_index: 0,
        start: disc_ref,
        end: proj_ref,
        receive_foreign: false,
    };
    assert!(matches!(
        dag.evaluate_portfolio(&[bad_short_xccy], &spot_lag_snap),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 3, .. })
    ));

    // 3. Seasoned MultiCurveIrsSwap (start < ref_date < end) with 28/181 days left in first coupon:
    let base_snap = MultiCurveMarketSnapshot {
        ref_date: disc_ref,
        curve_groups: vec![
            MultiCurveGroupSpec::new("FLAT_4PCT", 1)
                .with_options(tight_opts)
                .with_instrument(
                    MultiCurveInstrument::Deposit {
                        curve_idx: 0,
                        start: disc_ref,
                        end: disc_ref.add_period(Period::Months(6), false),
                        day_counter: dc.clone(),
                    },
                    0.04,
                )
                .with_instrument(
                    MultiCurveInstrument::OisSwap {
                        curve_idx: 0,
                        start: disc_ref,
                        end: disc_ref.add_period(Period::Years(1), false),
                        frequency: Frequency::Semiannual,
                        day_counter: dc.clone(),
                    },
                    0.04,
                ),
        ],
        fx_spots: vec![],
        ir_lgm_alphas: vec![],
        ir_lgm_reversions: vec![],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };

    let seasoned_start = d(2025, 9, 2);
    let seasoned_end = d(2026, 9, 2);
    let seasoned_swap = MultiCurveTrade::MultiCurveIrsSwap {
        id: 10,
        curve_group: 0,
        disc_curve_idx: 0,
        proj_curve_idx: 0,
        fx_index: None,
        notional: 100.0,
        fixed_rate: 0.04,
        start: seasoned_start,
        end: seasoned_end,
        fixed_frequency: Frequency::Semiannual,
        float_frequency: Frequency::Semiannual,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: SwapType::Payer,
    };
    let mut s_dag = MultiCurvePortfolioDag::new();
    let s_res = s_dag
        .evaluate_with_quote_hessian(std::slice::from_ref(&seasoned_swap), &base_snap)
        .unwrap();
    let s_curve = &s_dag.cached_curve_group(0).unwrap().system.curves[0];

    let c1_end = seasoned_start.add_period(Period::Months(6), false); // 2026-03-02 (28 days left)
    let tau_s1 = dc.year_fraction(seasoned_start, c1_end, None, None);
    let dt_s1 = dc.year_fraction(disc_ref, c1_end, None, None);
    let p_s1 = s_curve.discount_factor(dt_s1);
    let fwd_s1 = (1.0 / p_s1 - 1.0) * (tau_s1 / dt_s1);
    let tau_s2 = dc.year_fraction(c1_end, seasoned_end, None, None);
    let t_s2 = dc.year_fraction(disc_ref, seasoned_end, None, None);
    let p_s2 = s_curve.discount_factor(t_s2);
    let fwd_s2 = p_s1 / p_s2 - 1.0;
    let expected_seasoned_npv =
        100.0 * ((fwd_s1 * p_s1 + fwd_s2 * p_s2) - 0.04 * (tau_s1 * p_s1 + tau_s2 * p_s2));
    assert!(
        (s_res.total_npv - expected_seasoned_npv).abs() < 1e-11,
        "seasoned swap NPV mismatch: got={}, expected={}",
        s_res.total_npv,
        expected_seasoned_npv
    );
    // Near par on a flat 4% curve (~few bps of convexity, NOT losing ~170 bps of notional!).
    assert!(
        s_res.total_npv.abs() < 0.05,
        "seasoned 4% swap on 4% curve should price near par, got {}",
        s_res.total_npv
    );

    // Verify exact first- and second-order AD sensitivities on seasoned swap match central FD.
    let mut fd_dag = MultiCurvePortfolioDag::new();
    for i in 0..s_res.layout.total_factors {
        let h = 1e-4;
        let fp = fd_dag
            .evaluate_portfolio(
                std::slice::from_ref(&seasoned_swap),
                &perturb_snapshot_factor(&base_snap, i, h),
            )
            .unwrap();
        let fm = fd_dag
            .evaluate_portfolio(
                std::slice::from_ref(&seasoned_swap),
                &perturb_snapshot_factor(&base_snap, i, -h),
            )
            .unwrap();
        let fd_d = (fp.total_npv - fm.total_npv) / (2.0 * h);
        assert!(
            (s_res.quote_deltas[i] - fd_d).abs() < 1e-6 * s_res.quote_deltas[i].abs().max(1.0),
            "seasoned swap delta[{i}] mismatch: ad={}, fd={}",
            s_res.quote_deltas[i],
            fd_d
        );
        for j in 0..s_res.layout.total_factors {
            let fd_h = (fp.quote_deltas[j] - fm.quote_deltas[j]) / (2.0 * h);
            assert!(
                (s_res.quote_hessian[(i, j)] - fd_h).abs()
                    < 1e-5 * s_res.quote_hessian[(i, j)].abs().max(1.0),
                "seasoned swap hessian[({i},{j})] mismatch: ad={}, fd={}",
                s_res.quote_hessian[(i, j)],
                fd_h
            );
        }
    }

    // Also check seasoned ConstNotionalXccyFixedFloat with mixed accrual_dc (Act360) != curve_dc (Act365Fixed).
    let mut xccy_snap = base_snap;
    xccy_snap.fx_spots = vec![1.20];
    let dc360 = DayCounter::Act360;
    let seasoned_xccy = MultiCurveTrade::ConstNotionalXccyFixedFloat {
        id: 11,
        domestic_leg: XccyLegSpec {
            curve_group: 0,
            disc_curve_idx: 0,
            notional: 100.0,
            kind: XccyLegKind::Fixed { fixed_rate: 0.04 },
            frequency: Frequency::Semiannual,
            accrual_dc: dc360.clone(),
            curve_dc: dc.clone(),
            exchange_notionals: true,
        },
        foreign_leg: XccyLegSpec {
            curve_group: 0,
            disc_curve_idx: 0,
            notional: 80.0,
            kind: XccyLegKind::Floating {
                proj_curve_idx: 0,
                spread: 0.001,
            },
            frequency: Frequency::Semiannual,
            accrual_dc: dc360.clone(),
            curve_dc: dc.clone(),
            exchange_notionals: true,
        },
        fx_index: 0,
        start: seasoned_start,
        end: seasoned_end,
        receive_foreign: true,
    };
    let mut sx_dag = MultiCurvePortfolioDag::new();
    let sx_res = sx_dag
        .evaluate_with_quote_hessian(std::slice::from_ref(&seasoned_xccy), &xccy_snap)
        .unwrap();
    let tau360_1 = dc360.year_fraction(seasoned_start, c1_end, None, None);
    let tau360_2 = dc360.year_fraction(c1_end, seasoned_end, None, None);
    // Both the coupon and the remaining reset accrue on ACT/360.
    let remaining = dc360.year_fraction(disc_ref, c1_end, None, None);
    let fwd_x1 = (1.0 / p_s1 - 1.0) * (tau360_1 / remaining);
    let fwd_x2 = p_s1 / p_s2 - 1.0;
    // Initial notional exchange is in the past (start < ref_date), only final notional at end remains.
    let exp_dom = 100.0 * (p_s2 + 0.04 * (tau360_1 * p_s1 + tau360_2 * p_s2));
    let exp_for =
        80.0 * (p_s2 + (fwd_x1 + 0.001 * tau360_1) * p_s1 + (fwd_x2 + 0.001 * tau360_2) * p_s2);
    let exp_xccy_npv = 1.20 * exp_for - exp_dom;
    assert!(
        (sx_res.total_npv - exp_xccy_npv).abs() < 1e-11,
        "seasoned Act360/Act365 XCCY NPV mismatch: got={}, expected={}",
        sx_res.total_npv,
        exp_xccy_npv
    );
}

#[test]
fn savine_dsl_note_rejects_invalid_compiled_dimensions_and_missing_foreign_fx() {
    let base = build_two_currency_snapshot();
    let mut dag = MultiCurvePortfolioDag::new();

    let xccy_src = r#"
        event 1.0 {
            pay_ccy(0.50 + 0.01 * (spot(1) - 100.0), 1, 1.0);
            pay_ccy(0.40 + 0.01 * (spot(0) - 95.0), 0, 1.0);
        }
    "#;
    let valid_compiled = compile_dsl_fuzzy(
        &parse_script_dsl(xccy_src).unwrap(),
        5.0,
        HistoricalFixings::default(),
    )
    .unwrap();
    assert_eq!(valid_compiled.num_currencies, 2);
    assert_eq!(valid_compiled.num_assets, 2);

    // 1. num_currencies == 0 with empty currency vectors must return InvalidTrade (no OOB panic).
    let mut zero_ccy = valid_compiled.clone();
    zero_ccy.num_currencies = 0;
    let trade_zero_ccy = MultiCurveTrade::SavineDslNote {
        id: 201,
        compiled: zero_ccy,
        currency_curves: vec![],
        currency_fx_indices: vec![],
        horizon_override: Some(1.0),
        notional: 1.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0, 1],
            scenarios: vec![(1.0, vec![1.0, 1.0])],
        },
    };
    assert!(matches!(
        dag.evaluate_portfolio(&[trade_zero_ccy], &base),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 201, .. })
    ));

    // 2. compiled.num_currencies < compiled.program.num_currencies() must return InvalidTrade.
    let mut small_ccy = valid_compiled.clone();
    small_ccy.num_currencies = 1;
    let trade_small_ccy = MultiCurveTrade::SavineDslNote {
        id: 202,
        compiled: small_ccy,
        currency_curves: vec![(0, 0)],
        currency_fx_indices: vec![None],
        horizon_override: Some(1.0),
        notional: 1.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0, 1],
            scenarios: vec![(1.0, vec![1.0, 1.0])],
        },
    };
    assert!(matches!(
        dag.evaluate_portfolio(&[trade_small_ccy], &base),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 202, .. })
    ));

    // 3. compiled.num_assets < compiled.program.num_assets() must return InvalidTrade.
    let mut small_assets = valid_compiled.clone();
    small_assets.num_assets = 1;
    let trade_small_assets = MultiCurveTrade::SavineDslNote {
        id: 203,
        compiled: small_assets,
        currency_curves: vec![(0, 0), (1, 2)],
        currency_fx_indices: vec![None, Some(0)],
        horizon_override: Some(1.0),
        notional: 1.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0],
            scenarios: vec![(1.0, vec![1.0])],
        },
    };
    assert!(matches!(
        dag.evaluate_portfolio(&[trade_small_assets], &base),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 203, .. })
    ));

    // 4. Negative or NaN compiled.half_width must return InvalidTrade.
    for (id, bad_hw) in [(204, -0.5), (205, f64::NAN)] {
        let mut bad_compiled = valid_compiled.clone();
        bad_compiled.half_width = bad_hw;
        let trade = MultiCurveTrade::SavineDslNote {
            id,
            compiled: bad_compiled,
            currency_curves: vec![(0, 0), (1, 2)],
            currency_fx_indices: vec![None, Some(0)],
            horizon_override: Some(1.0),
            notional: 1.0,
            scenario: DslScenarioSpec::DeterministicScenarios {
                eq_indices: vec![0, 1],
                scenarios: vec![(1.0, vec![1.0, 1.0])],
            },
        };
        assert!(matches!(
            dag.evaluate_portfolio(&[trade], &base),
            Err(MultiCurvePortfolioError::InvalidTrade { trade_id, .. }) if trade_id == id
        ));
    }

    // 5. Foreign currency c >= 1 with currency_fx_indices[c] == None must return InvalidTrade
    //    (never silently fall back to fx_c = 1.0).
    let trade_missing_foreign_fx = MultiCurveTrade::SavineDslNote {
        id: 206,
        compiled: valid_compiled.clone(),
        currency_curves: vec![(0, 0), (1, 2)],
        currency_fx_indices: vec![None, None],
        horizon_override: Some(1.0),
        notional: 1.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0, 1],
            scenarios: vec![(1.0, vec![1.0, 1.0])],
        },
    };
    assert!(matches!(
        dag.evaluate_portfolio(&[trade_missing_foreign_fx], &base),
        Err(MultiCurvePortfolioError::InvalidTrade { trade_id: 206, .. })
    ));

    // Confirm valid 2-currency configuration prices cleanly and has non-zero FX delta.
    let valid_trade = MultiCurveTrade::SavineDslNote {
        id: 207,
        compiled: valid_compiled,
        currency_curves: vec![(0, 0), (1, 2)],
        currency_fx_indices: vec![None, Some(0)],
        horizon_override: Some(1.0),
        notional: 1.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0, 1],
            scenarios: vec![(1.0, vec![1.0, 1.0])],
        },
    };
    let ok_res = dag.evaluate_portfolio(&[valid_trade], &base).unwrap();
    assert!(ok_res.quote_deltas[ok_res.layout.fx_spot_index(0)].abs() > 0.1);
}

#[test]
fn frequency_once_multi_year_bullet_swap_and_xccy_helper() {
    let as_of = d(2026, 2, 2);
    let end_3y = as_of.add_period(Period::Years(3), false);
    let dc = DayCounter::Act365Fixed;
    let tight_opts = ql_curves::GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..ql_curves::GlobalBootstrapOptions::default()
    };

    let group = MultiCurveGroupSpec::new("CURVE_3Y", 2)
        .with_options(tight_opts)
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.038,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: end_3y,
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.042,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Semiannual),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.041,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: end_3y,
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Semiannual),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.046,
        );

    let snap = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![group],
        fx_spots: vec![1.15],
        ir_lgm_alphas: vec![],
        ir_lgm_reversions: vec![],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };

    // 1. 3Y bullet Frequency::Once multi-curve IRS must have a single bullet payment at 3Y.
    let bullet_irs = MultiCurveTrade::MultiCurveIrsSwap {
        id: 301,
        curve_group: 0,
        disc_curve_idx: 0,
        proj_curve_idx: 1,
        fx_index: None,
        notional: 10.0,
        fixed_rate: 0.045,
        start: as_of,
        end: end_3y,
        fixed_frequency: Frequency::Once,
        float_frequency: Frequency::Once,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: SwapType::Payer,
    };

    // 2. 3Y bullet Frequency::Once XCCY swap (fixed domestic vs floating foreign).
    let bullet_xccy = MultiCurveTrade::ConstNotionalXccyFixedFloat {
        id: 302,
        domestic_leg: XccyLegSpec {
            curve_group: 0,
            disc_curve_idx: 0,
            notional: 10.0,
            kind: XccyLegKind::Fixed { fixed_rate: 0.04 },
            frequency: Frequency::Once,
            accrual_dc: dc.clone(),
            curve_dc: dc.clone(),
            exchange_notionals: true,
        },
        foreign_leg: XccyLegSpec {
            curve_group: 0,
            disc_curve_idx: 0,
            notional: 8.0,
            kind: XccyLegKind::Floating {
                proj_curve_idx: 1,
                spread: 0.0025,
            },
            frequency: Frequency::Once,
            accrual_dc: dc.clone(),
            curve_dc: dc.clone(),
            exchange_notionals: true,
        },
        fx_index: 0,
        start: as_of,
        end: end_3y,
        receive_foreign: true,
    };

    let mut dag = MultiCurvePortfolioDag::new();
    let res = dag
        .evaluate_with_quote_hessian(&[bullet_irs.clone(), bullet_xccy.clone()], &snap)
        .unwrap();
    let curves = &dag.cached_curve_group(0).unwrap().system.curves;
    let disc = &curves[0];
    let proj = &curves[1];

    let tau_3y = dc.year_fraction(as_of, end_3y, None, None);
    let p_disc = disc.discount_factor(tau_3y);
    let p_proj = proj.discount_factor(tau_3y);
    let fwd_3y = 1.0 / p_proj - 1.0;

    let expected_irs = 10.0 * p_disc * (fwd_3y - 0.045 * tau_3y);
    let got_irs = dag.cached_trade_valuation(301).unwrap().npv;
    assert!(
        (got_irs - expected_irs).abs() < 1e-12,
        "3Y Frequency::Once IRS mismatch: got={got_irs}, expected={expected_irs}"
    );

    let expected_dom_leg = 10.0 * (-1.0 + p_disc + 0.04 * tau_3y * p_disc);
    let expected_for_leg = 8.0 * (-1.0 + p_disc + (fwd_3y + 0.0025 * tau_3y) * p_disc);
    let expected_xccy = 1.15 * expected_for_leg - expected_dom_leg;
    let got_xccy = dag.cached_trade_valuation(302).unwrap().npv;
    assert!(
        (got_xccy - expected_xccy).abs() < 1e-12,
        "3Y Frequency::Once XCCY mismatch: got={got_xccy}, expected={expected_xccy}"
    );

    // 3. 3Y bullet Frequency::Once XccyBasisFloatMultiHelper.
    let helper_once = XccyBasisFloatMultiHelper::new(
        0,
        1,
        as_of,
        end_3y,
        Frequency::Once,
        0.0,
        dc.clone(),
        dc.clone(),
    );
    let expected_helper_spread = (1.0 - p_disc - fwd_3y * p_disc) / (p_disc * tau_3y);
    let got_helper_spread = helper_once.par_spread(proj, disc);
    assert!(
        (got_helper_spread - expected_helper_spread).abs() < 1e-14,
        "3Y Frequency::Once helper par_spread mismatch: got={got_helper_spread}, expected={expected_helper_spread}"
    );

    // Verify exact AD quote delta on bullet trades matches finite differences.
    let mut fd_dag = MultiCurvePortfolioDag::new();
    let trades = [bullet_irs, bullet_xccy];
    for (i, &ad_delta) in res.quote_deltas.iter().enumerate() {
        let h = 1e-4;
        let fp = fd_dag
            .evaluate_portfolio(&trades, &perturb_snapshot_factor(&snap, i, h))
            .unwrap()
            .total_npv;
        let fm = fd_dag
            .evaluate_portfolio(&trades, &perturb_snapshot_factor(&snap, i, -h))
            .unwrap()
            .total_npv;
        let fd_d = (fp - fm) / (2.0 * h);
        assert!(
            (ad_delta - fd_d).abs() < 1e-6 * ad_delta.abs().max(1.0),
            "bullet swap delta[{i}] mismatch: ad={ad_delta}, fd={fd_d}"
        );
    }
}

#[test]
fn clean_cache_hit_refreshes_dependency_mask_when_vol_vector_lengths_grow() {
    let base = build_two_currency_snapshot();
    let trades = build_full_portfolio(base.ref_date);
    let mut dag = MultiCurvePortfolioDag::new();
    let r0 = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(r0.last_curve_groups_rebuilt, 2);
    assert_eq!(r0.last_trades_recomputed, 8);

    let base_mask_6 = dag.cached_trade_valuation(6).unwrap().mask;
    let base_mask_7 = dag.cached_trade_valuation(7).unwrap().mask;
    assert_eq!(base_mask_6, trades[5].dependency_mask(&base));
    assert_eq!(base_mask_7, trades[6].dependency_mask(&base));

    // Append unused LGM alpha/reversion and unused FX vol so vol_mask bit offsets shift
    // without dirtying any curve group or cached trade.
    let mut expanded = base.clone();
    expanded.ir_lgm_alphas.push(0.011);
    expanded.ir_lgm_reversions.push(0.04);
    expanded.fx_vols.push(0.14);

    let r1 = dag.evaluate_with_quote_hessian(&trades, &expanded).unwrap();
    assert_eq!(r1.last_curve_groups_rebuilt, 0);
    assert_eq!(r1.last_trades_recomputed, 0);
    assert_eq!(r1.total_npv.to_bits(), r0.total_npv.to_bits());
    assert_eq!(r1.layout.total_factors, r0.layout.total_factors + 2);

    // Every clean cached trade's dependency mask must match trade.dependency_mask(&expanded).
    for trade in &trades {
        let cached_mask = dag.cached_trade_valuation(trade.id()).unwrap().mask;
        let expected_mask = trade.dependency_mask(&expanded);
        assert_eq!(
            cached_mask,
            expected_mask,
            "stale cached dependency mask for trade {}",
            trade.id()
        );
    }
    // Confirm the bit positions actually shifted for Trade 6 (CcLgmFxOption) and Trade 7 (DSL note).
    assert_ne!(
        dag.cached_trade_valuation(6).unwrap().mask.vol_mask,
        base_mask_6.vol_mask
    );
    assert_ne!(
        dag.cached_trade_valuation(7).unwrap().mask.vol_mask,
        base_mask_7.vol_mask
    );
}

#[test]
fn snapshot_validate_rejects_mismatched_reference_dates_inverted_dates_and_no_frequency() {
    let base = build_two_currency_snapshot();
    let as_of = base.ref_date;
    let dc = DayCounter::Act365Fixed;
    let trades = build_full_portfolio(as_of);
    let mut dag = MultiCurvePortfolioDag::new();

    // 1. Mismatched reference_dates length (len 1 != num_curves 2).
    let mut bad_ref_dates = base.clone();
    bad_ref_dates.curve_groups[0].reference_dates = vec![as_of];
    assert!(matches!(
        bad_ref_dates.validate(),
        Err(MultiCurvePortfolioError::InvalidMarket(_))
    ));
    assert!(matches!(
        dag.evaluate_portfolio(&trades, &bad_ref_dates),
        Err(MultiCurvePortfolioError::InvalidMarket(_))
    ));
    let mut oversized = base.clone();
    oversized.curve_groups[0].reference_dates.clear();
    oversized.curve_groups[0].num_curves = usize::MAX;
    assert!(matches!(
        dag.evaluate_portfolio(&trades, &oversized),
        Err(MultiCurvePortfolioError::InvalidMarket(_))
    ));
    assert!(oversized.same_snapshot(&oversized));

    // Helper asserting a mutated instrument fails snapshot.validate() with InvalidMarket.
    let assert_invalid_inst = |inst: MultiCurveInstrument| {
        let snap = MultiCurveMarketSnapshot {
            ref_date: as_of,
            curve_groups: vec![MultiCurveGroupSpec::new("BAD", 2).with_instrument(inst, 0.03)],
            fx_spots: vec![],
            ir_lgm_alphas: vec![],
            ir_lgm_reversions: vec![],
            fx_vols: vec![],
            correlations: vec![],
            eq_spots: vec![],
            eq_vols: vec![],
        };
        assert!(
            matches!(
                snap.validate(),
                Err(MultiCurvePortfolioError::InvalidMarket(_))
            ),
            "expected InvalidMarket for invalid instrument"
        );
    };

    let t_early = as_of.add_period(Period::Months(3), false);
    let t_late = as_of.add_period(Period::Months(9), false);

    // 2. Inverted / equal dates across all dated MultiCurveInstrument variants.
    assert_invalid_inst(MultiCurveInstrument::Deposit {
        curve_idx: 0,
        start: t_late,
        end: t_early, // ref_date < end < start
        day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::Deposit {
        curve_idx: 0,
        start: t_early,
        end: t_early,
        day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::Fra {
        curve_idx: 0,
        fixing_start: t_late,
        fixing_end: t_early,
        day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::OisSwap {
        curve_idx: 0,
        start: t_late,
        end: t_early,
        frequency: Frequency::Annual,
        day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::DiscountedIrs {
        proj_idx: 1,
        disc_idx: 0,
        pillar_curve_idx: 1,
        start: t_late,
        end: t_early,
        fixed_frequency: Frequency::Annual,
        fixed_day_counter: dc.clone(),
        float_frequency: Some(Frequency::Quarterly),
        float_day_counter: Some(dc.clone()),
        curve_day_counter: Some(dc.clone()),
    });
    assert_invalid_inst(MultiCurveInstrument::TenorBasis {
        pillar_curve_idx: 1,
        curve_a: 0,
        curve_b: 1,
        disc_idx: 0,
        start: t_late,
        end: t_early,
        freq_a: Frequency::Quarterly,
        freq_b: Frequency::Semiannual,
        day_counter_a: dc.clone(),
        day_counter_b: dc.clone(),
        curve_day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::XccyBasisFloat {
        pillar_curve_idx: 1,
        proj_curve_idx: 0,
        start: t_late,
        end: t_early,
        frequency: Frequency::Semiannual,
        accrual_dc: dc.clone(),
        curve_dc: dc.clone(),
    });

    // 3. Frequency::NoFrequency rejected across all swap/basis variants.
    assert_invalid_inst(MultiCurveInstrument::OisSwap {
        curve_idx: 0,
        start: as_of,
        end: t_late,
        frequency: Frequency::NoFrequency,
        day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::DiscountedIrs {
        proj_idx: 1,
        disc_idx: 0,
        pillar_curve_idx: 1,
        start: as_of,
        end: t_late,
        fixed_frequency: Frequency::NoFrequency,
        fixed_day_counter: dc.clone(),
        float_frequency: Some(Frequency::Quarterly),
        float_day_counter: Some(dc.clone()),
        curve_day_counter: Some(dc.clone()),
    });
    assert_invalid_inst(MultiCurveInstrument::DiscountedIrs {
        proj_idx: 1,
        disc_idx: 0,
        pillar_curve_idx: 1,
        start: as_of,
        end: t_late,
        fixed_frequency: Frequency::Annual,
        fixed_day_counter: dc.clone(),
        float_frequency: Some(Frequency::NoFrequency),
        float_day_counter: Some(dc.clone()),
        curve_day_counter: Some(dc.clone()),
    });
    assert_invalid_inst(MultiCurveInstrument::TenorBasis {
        pillar_curve_idx: 1,
        curve_a: 0,
        curve_b: 1,
        disc_idx: 0,
        start: as_of,
        end: t_late,
        freq_a: Frequency::NoFrequency,
        freq_b: Frequency::Semiannual,
        day_counter_a: dc.clone(),
        day_counter_b: dc.clone(),
        curve_day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::TenorBasis {
        pillar_curve_idx: 1,
        curve_a: 0,
        curve_b: 1,
        disc_idx: 0,
        start: as_of,
        end: t_late,
        freq_a: Frequency::Quarterly,
        freq_b: Frequency::NoFrequency,
        day_counter_a: dc.clone(),
        day_counter_b: dc.clone(),
        curve_day_counter: dc.clone(),
    });
    assert_invalid_inst(MultiCurveInstrument::XccyBasisFloat {
        pillar_curve_idx: 1,
        proj_curve_idx: 0,
        start: as_of,
        end: t_late,
        frequency: Frequency::NoFrequency,
        accrual_dc: dc.clone(),
        curve_dc: dc,
    });
}

#[test]
fn savine_dsl_note_sloped_and_inverted_curve_bucketed_dv01_and_cross_gamma_match_fd() {
    let mut market = build_two_currency_snapshot();
    // Create a steeply inverted USD OIS term structure across 1M/3M futures + 1Y/2Y OIS.
    market.curve_groups[0].quotes[0] = 94.00; // 1M fut ~ 6.00%
    market.curve_groups[0].quotes[1] = 94.50; // 3M fut ~ 5.50%
    market.curve_groups[0].quotes[2] = 0.048; // 1Y OIS = 4.80%
    market.curve_groups[0].quotes[3] = 0.032; // 2Y OIS = 3.20%

    // Multi-date DSL script paying equity-linked cashflows at 0.25Y, 1.0Y, and 2.0Y.
    let src = r#"
        event 0.25 {
            pay(10.0 + 0.25 * (spot(0) - 90.0) * smooth_step(spot(0), 95.0, 8.0), 0.25);
        }
        event 1.0 {
            pay(25.0 + 0.40 * (spot(0) - 92.0) * smooth_step(spot(0), 98.0, 8.0), 1.0);
        }
        event 2.0 {
            pay(100.0 + 0.60 * (spot(0) - 95.0) * smooth_step(spot(0), 102.0, 8.0), 2.0);
        }
    "#;
    let ast = parse_script_dsl(src).unwrap();
    let compiled = compile_dsl_fuzzy(&ast, 8.0, HistoricalFixings::default()).unwrap();

    let gbm_note = MultiCurveTrade::SavineDslNote {
        id: 101,
        compiled: compiled.clone(),
        currency_curves: vec![(0, 0)],
        currency_fx_indices: vec![None],
        horizon_override: None,
        notional: 1_000.0,
        scenario: DslScenarioSpec::GbmMonteCarlo {
            n_paths: 16,
            seed: 4242,
            eq_indices: vec![0],
            asset_currencies: vec![0],
            dividend_yields: vec![0.01],
        },
    };
    let det_note = MultiCurveTrade::SavineDslNote {
        id: 102,
        compiled,
        currency_curves: vec![(0, 0)],
        currency_fx_indices: vec![None],
        horizon_override: None,
        notional: 1_000.0,
        scenario: DslScenarioSpec::DeterministicScenarios {
            eq_indices: vec![0],
            scenarios: vec![(0.5, vec![0.95, 1.02, 1.08]), (0.5, vec![1.05, 1.10, 1.18])],
        },
    };

    let layout = market.risk_factor_layout();
    let eq0_idx = layout.eq_spot_offset;
    for note in [&gbm_note, &det_note] {
        let res = MultiCurvePortfolioDag::new()
            .evaluate_with_quote_hessian(std::slice::from_ref(note), &market)
            .unwrap();

        // Short (1M/3M futures), intermediate (1Y OIS), and terminal (2Y OIS) pillars must ALL be live.
        for q_idx in 0..4 {
            assert!(
                res.quote_deltas[q_idx].abs() > 1e-1,
                "trade {} expected non-zero USD OIS pillar {q_idx} delta on inverted curve, got {}",
                note.id(),
                res.quote_deltas[q_idx]
            );
            let h = if q_idx < 2 { 1e-4 } else { 1e-6 };
            let mut up = market.clone();
            let mut dn = market.clone();
            up.curve_groups[0].quotes[q_idx] += h;
            dn.curve_groups[0].quotes[q_idx] -= h;
            let pv_up = MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(std::slice::from_ref(note), &up)
                .unwrap()
                .total_npv;
            let pv_dn = MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(std::slice::from_ref(note), &dn)
                .unwrap()
                .total_npv;
            let fd = (pv_up - pv_dn) / (2.0 * h);
            let ad = res.quote_deltas[q_idx];
            assert!(
                (ad - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "trade {} pillar {q_idx} delta mismatch: ad={ad:.12e}, fd={fd:.12e}",
                note.id()
            );
        }

        // Cross-gamma between 1Y OIS (pillar 2) and EQ0 spot must be non-zero and match 4-corner FD.
        let h_r = 1e-5;
        let h_s = 1e-3;
        let eval_at = |dr: f64, ds: f64| {
            let mut m = market.clone();
            m.curve_groups[0].quotes[2] += dr;
            m.eq_spots[0] += ds;
            MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(std::slice::from_ref(note), &m)
                .unwrap()
                .total_npv
        };
        let fd_cross = (eval_at(h_r, h_s) - eval_at(h_r, -h_s) - eval_at(-h_r, h_s)
            + eval_at(-h_r, -h_s))
            / (4.0 * h_r * h_s);
        let ad_cross = res.quote_hessian[(2, eq0_idx)];
        assert!(
            ad_cross.abs() > 1e-2,
            "trade {} expected non-zero (1Y OIS, EQ0) cross-gamma, got {ad_cross:.6e}",
            note.id()
        );
        assert!(
            (ad_cross - fd_cross).abs() <= 1e-4 * fd_cross.abs().max(1.0),
            "trade {} cross-gamma mismatch: ad={ad_cross:.12e}, fd={fd_cross:.12e}",
            note.id()
        );
    }
}

#[test]
fn offsetting_forwards_retain_the_live_quote_hessian_after_reordering() {
    let m = build_two_currency_snapshot();
    let forward = |id, foreign_notional, long_foreign| MultiCurveTrade::FxForward {
        id,
        foreign_notional,
        long_foreign,
        dom_curve_group: 0,
        dom_disc_curve_idx: 0,
        for_curve_group: 1,
        for_disc_curve_idx: 2,
        fx_index: 0,
        strike_rate: 1.1,
        maturity_date: m.ref_date.add_days(365),
        curve_dc: DayCounter::Act365Fixed,
    };
    let mut trades = [
        forward(3, 1e20, true),
        forward(5, 1., true),
        forward(4, 1e20, false),
    ];
    let mut dag = MultiCurvePortfolioDag::new();
    let live = dag.evaluate_with_quote_hessian(&trades[1..2], &m).unwrap();
    assert!(live.quote_hessian.amax() > 0.);
    for _ in 0..3 {
        let r = dag.evaluate_with_quote_hessian(&trades, &m).unwrap();
        assert_eq!(r.total_npv, live.total_npv);
        assert_eq!(r.quote_deltas, live.quote_deltas);
        assert_eq!(r.quote_hessian, live.quote_hessian);
        trades.rotate_right(1);
    }
}

#[test]
fn forward_marks_distinguish_aliased_and_independent_equal_discount_curves() {
    let mut m = build_two_currency_snapshot();
    let mut forward = build_full_portfolio(m.ref_date).remove(4);
    let mut dag = MultiCurvePortfolioDag::new();
    for (n, strike, days, shared) in [
        (1.25, 1.1_f64, 365, true),
        (1.25, 1.1, 365, false),
        (1e308, 2., 182, true),
        (1e308, 2., 182, false),
        (1.5e308, 1., 365, true),
    ] {
        let end = m.ref_date.add_days(days);
        let q = 0.1;
        let tau = days as f64 / 365.;
        let df = 1. / (1. + tau * q);
        let group = MultiCurveGroupSpec::new("discount", 1).with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: m.ref_date,
                end,
                day_counter: DayCounter::Act365Fixed,
            },
            q,
        );
        m.curve_groups = vec![group.clone(), group];
        let foreign = usize::from(!shared);
        if let MultiCurveTrade::FxForward {
            maturity_date,
            strike_rate,
            foreign_notional,
            for_curve_group,
            for_disc_curve_idx,
            ..
        } = &mut forward
        {
            *maturity_date = end;
            *foreign_notional = n;
            *strike_rate = strike;
            *for_curve_group = foreign;
            *for_disc_curve_idx = 0;
        }
        let trades = std::slice::from_ref(&forward);
        for spot in [strike, strike.next_up(), strike.next_down()] {
            m.fx_spots[0] = spot;
            let a = dag.evaluate_with_quote_hessian(trades, &m).unwrap();
            let b = MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(trades, &m)
                .unwrap();
            assert_eq!(a.total_npv, b.total_npv);
            assert_eq!(a.quote_deltas, b.quote_deltas);
            assert_eq!(a.quote_hessian, b.quote_hessian);
            let fx = a.layout.fx_spot_index(0);
            let close =
                |x: f64, y: f64| assert!((x - y).abs() <= 2e-14 * y.abs(), "{x:e} vs {y:e}");
            // P = N (S D_f − K D_d). Independent curves carry opposite deltas at par.
            close(a.total_npv, (spot - strike) * df * n);
            close(a.quote_deltas[fx], df * n);
            close(a.quote_hessian[(foreign, fx)], -tau * df * df * n);
            close(
                a.quote_deltas[0],
                if shared {
                    -(spot - strike) * tau * df * df * n
                } else {
                    strike * tau * df * df * n
                },
            );
        }
    }
}

#[test]
fn same_day_fx_forward_nets_cash_before_notional_scaling_and_cache_updates() {
    let mut m = build_two_currency_snapshot();
    let mut forward = build_full_portfolio(m.ref_date).remove(4);
    if let MultiCurveTrade::FxForward {
        maturity_date,
        strike_rate,
        foreign_notional,
        ..
    } = &mut forward
    {
        *maturity_date = m.ref_date;
        *strike_rate = 2.0;
        *foreign_notional = 1e308;
    }
    let trades = [forward];
    let mut dag = MultiCurvePortfolioDag::new();
    for spot in [2.0_f64, 2.0_f64.next_up(), 2.0_f64.next_down()] {
        m.fx_spots[0] = spot;
        let result = dag.evaluate_with_quote_hessian(&trades, &m).unwrap();
        let fresh = MultiCurvePortfolioDag::new()
            .evaluate_with_quote_hessian(&trades, &m)
            .unwrap();
        assert_eq!(result.total_npv, (spot - 2.0) * 1e308);
        assert_eq!(result.total_npv, fresh.total_npv);
        assert_eq!(result.quote_deltas, fresh.quote_deltas);
        assert_eq!(result.quote_hessian, fresh.quote_hessian);
        assert_eq!(result.quote_deltas[result.layout.total_curve_quotes], 1e308);
        assert!(result.quote_hessian.iter().all(|&x| x == 0.0));

        let mut bad = m.clone();
        bad.fx_spots[0] = 4.0;
        bad.curve_groups[0].quotes[2] += 1e-4;
        assert!(dag.evaluate_with_quote_hessian(&trades, &bad).is_err());
        let hit = dag.evaluate_with_quote_hessian(&trades, &m).unwrap();
        assert_eq!(hit.last_trades_recomputed, 0);
        assert_eq!(hit.last_curve_groups_rebuilt, 0);
        assert_eq!(hit.quote_deltas, result.quote_deltas);
        m.curve_groups[0].quotes[2] += 1e-4;
    }
}

#[test]
fn savine_antithetic_mean_does_not_overflow_on_finite_cash_and_risk() {
    let mut market = build_two_currency_snapshot();
    market.eq_spots[0] = 1e308;
    let compiled = compile_dsl_fuzzy(
        &parse_script_dsl("event 0.0 { pay(spot(0), 0.0); }").unwrap(),
        1.0,
        HistoricalFixings::default(),
    )
    .unwrap();
    let mut trade = build_full_portfolio(market.ref_date).remove(6);
    if let MultiCurveTrade::SavineDslNote {
        compiled: program, ..
    } = &mut trade
    {
        *program = compiled;
    }
    let got = MultiCurvePortfolioDag::new()
        .evaluate_with_quote_hessian(&[trade], &market)
        .unwrap();
    assert!((got.total_npv / 1e308 - 1.0).abs() < 5e-16);
    assert_eq!(got.quote_deltas[got.layout.eq_spot_offset], 1.0);
    assert!(got.quote_hessian.iter().all(|&x| x == 0.0));
}

#[test]
fn failed_multicurve_evaluation_preserves_lifetime_rebuild_counters() {
    let market = build_two_currency_snapshot();
    let trades = build_full_portfolio(market.ref_date);
    let mut dag = MultiCurvePortfolioDag::new();
    let first = dag.evaluate_portfolio(&trades, &market).unwrap();
    let total_groups = dag.total_curve_groups_rebuilt();
    let total_trades = dag.total_trades_recomputed();
    assert_eq!(total_groups, first.last_curve_groups_rebuilt);
    assert_eq!(total_trades, first.last_trades_recomputed);
    assert!(total_groups > 0 && total_trades == trades.len());

    let mut bad = market.clone();
    bad.fx_spots[0] = f64::NAN;
    assert!(dag.evaluate_portfolio(&trades, &bad).is_err());
    assert_eq!(dag.total_curve_groups_rebuilt(), total_groups);
    assert_eq!(dag.total_trades_recomputed(), total_trades);

    let cached = dag.evaluate_portfolio(&trades, &market).unwrap();
    assert_eq!(cached.last_curve_groups_rebuilt, 0);
    assert_eq!(cached.last_trades_recomputed, 0);
    assert_eq!(dag.total_curve_groups_rebuilt(), total_groups);
    assert_eq!(dag.total_trades_recomputed(), total_trades);
}

#[test]
fn staggered_irs_pillars_reprice_the_matching_trade_and_quote_risk() {
    use ql_time::BitsetCalendar;
    let reference = d(2026, 2, 2);
    let end = d(2026, 8, 2);
    let friday = d(2026, 2, 6);
    let mixed = DayCounter::Act365Fixed;
    let mut warm = MultiCurvePortfolioDag::new();
    for (today, start, reset, spot, maturity, fixed_freq, float_freq, index, clock) in [
        (
            reference,
            reference,
            reference,
            reference.add_days(2),
            end,
            Frequency::Once,
            Frequency::Once,
            DayCounter::Act360,
            mixed.clone(),
        ),
        (
            reference,
            reference.add_days(-30),
            reference.add_days(-30),
            reference,
            end,
            Frequency::Once,
            Frequency::Once,
            DayCounter::Act360IncludeLast,
            mixed.clone(),
        ),
        (
            reference,
            d(2025, 8, 2),
            reference,
            reference.add_days(2),
            end,
            Frequency::Semiannual,
            Frequency::Semiannual,
            DayCounter::Act360,
            mixed.clone(),
        ),
        // Weekend deposits still have positive index days on a flat curve-time interval.
        (
            friday,
            friday,
            friday,
            friday,
            friday.add_days(4),
            Frequency::Once,
            Frequency::Daily,
            DayCounter::Act360,
            DayCounter::Business252(Arc::new(BitsetCalendar::weekend_only())),
        ),
    ] {
        let fixed = 0.05;
        let group = MultiCurveGroupSpec::new("lagged", 2)
            .with_reference_dates(vec![today, spot])
            .with_options(ql_curves::GlobalBootstrapOptions {
                accuracy: 1e-14,
                ..Default::default()
            })
            .with_instrument(
                MultiCurveInstrument::Deposit {
                    curve_idx: 0,
                    start: today,
                    end: maturity,
                    day_counter: clock.clone(),
                },
                0.04,
            )
            .with_instrument(
                MultiCurveInstrument::DiscountedIrs {
                    proj_idx: 1,
                    disc_idx: 0,
                    pillar_curve_idx: 1,
                    start,
                    end: maturity,
                    fixed_frequency: fixed_freq,
                    fixed_day_counter: mixed.clone(),
                    float_frequency: Some(float_freq),
                    float_day_counter: Some(index.clone()),
                    curve_day_counter: Some(clock.clone()),
                },
                fixed,
            );
        let mut snap = MultiCurveMarketSnapshot {
            ref_date: today,
            curve_groups: vec![group],
            fx_spots: vec![],
            ir_lgm_alphas: vec![],
            ir_lgm_reversions: vec![],
            fx_vols: vec![],
            correlations: vec![],
            eq_spots: vec![],
            eq_vols: vec![],
        };
        let trades = [MultiCurveTrade::MultiCurveIrsSwap {
            id: 0,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 1e8,
            fixed_rate: fixed,
            start,
            end: maturity,
            fixed_frequency: fixed_freq,
            float_frequency: float_freq,
            fixed_dc: mixed.clone(),
            float_dc: index,
            curve_dc: clock.clone(),
            swap_type: SwapType::Payer,
        }];
        let t = clock.year_fraction(today, maturity, None, None);
        let tau = f64::from(maturity - reset) / 365.;
        for quotes in [[0.04, fixed], [0.033, 0.042]] {
            snap.curve_groups[0].quotes.copy_from_slice(&quotes);
            let mark = warm.evaluate_with_quote_hessian(&trades, &snap).unwrap();
            let cold = MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(&trades, &snap)
                .unwrap();
            assert_eq!(mark.total_npv, cold.total_npv);
            assert_eq!(mark.quote_deltas, cold.quote_deltas);
            assert_eq!(mark.quote_hessian, cold.quote_hessian);
            if float_freq == Frequency::Daily {
                // Saturday is an unpaid coupon end. With projection starting
                // on Saturday this quote has no rate for the first deposit.
                let mut missing = snap.clone();
                missing.curve_groups[0].reference_dates[1] = today.add_days(1);
                assert!(matches!(
                    warm.evaluate_portfolio(&[], &missing),
                    Err(MultiCurvePortfolioError::CurveCalibration { group: 0, .. })
                ));
            }
            let clean = warm.evaluate_with_quote_hessian(&trades, &snap).unwrap();
            assert_eq!(
                (
                    clean.last_curve_groups_rebuilt,
                    clean.last_trades_recomputed
                ),
                (0, 0)
            );
            // One outstanding fixed payment: PV=N*tau*(q-K)/(1+d*t).
            let df = 1. / (1. + quotes[0] * t);
            let ann = 1e8 * tau * df;
            let pv = ann * (quotes[1] - fixed);
            let slope = -t * df;
            for (actual, expected) in [
                (mark.total_npv, pv),
                (mark.quote_deltas[0], slope * pv),
                (mark.quote_deltas[1], ann),
                (mark.quote_hessian[(0, 0)], 2. * slope * slope * pv),
                (mark.quote_hessian[(0, 1)], slope * ann),
                (mark.quote_hessian[(1, 1)], 0.),
            ] {
                assert!(
                    (actual - expected).abs() < 2e-5,
                    "{start} to {maturity} at {spot} {actual} vs {expected}"
                );
            }
        }
    }
}
